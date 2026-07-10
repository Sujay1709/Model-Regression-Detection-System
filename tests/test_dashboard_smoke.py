"""Smoke tests for the dashboard's data access layer.

These tests don't require streamlit - they exercise the read-only
data loaders in `dashboard/data_loader.py`, which are the only
contract the dashboard exposes to the rest of the system. If
these tests pass, the dashboard pages will render with the same
data the CLI sees.

We deliberately don't test the page modules (overview.py, etc.)
because they import streamlit at the top. Testing the pages
would require streamlit to be installed in the test environment,
which is too heavy for what's essentially a thin render layer.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard import data_loader  # noqa: E402


class DataLoader(unittest.TestCase):
    def test_list_runs_returns_run_records(self) -> None:
        runs = data_loader.list_runs()
        # The repo ships committed run records; there should be at
        # least one valid run record available.
        self.assertGreater(len(runs), 0)
        for r in runs:
            self.assertTrue(r.path.exists())
            self.assertGreater(r.n_cases, 0)
            self.assertGreaterEqual(r.accuracy, 0.0)
            self.assertLessEqual(r.accuracy, 1.0)

    def test_list_runs_skips_non_run_files(self) -> None:
        runs = data_loader.list_runs()
        names = {r.path.name for r in runs}
        # The runs/README.md and the drift log are JSON-adjacent
        # files in the runs/ directory that are NOT run records.
        # They should not appear in the list.
        self.assertNotIn("README.md", names)

    def test_get_run_round_trip(self) -> None:
        runs = data_loader.list_runs()
        if not runs:
            self.skipTest("no run records to test against")
        full = data_loader.get_run(runs[-1].path)
        # The full record has rows; the summary doesn't.
        self.assertIn("rows", full)
        self.assertGreater(len(full["rows"]), 0)
        # The summary's accuracy matches the full record's accuracy.
        self.assertAlmostEqual(
            full["aggregate"]["category_accuracy"],
            runs[-1].accuracy,
            places=6,
        )

    def test_list_drift_log_returns_list(self) -> None:
        log = data_loader.list_drift_log()
        # May be empty if no eval has been run since the log was
        # created, but should be a list.
        self.assertIsInstance(log, list)
        for entry in log:
            self.assertIn("timestamp", entry)
            self.assertIn("prompt_version", entry)
            self.assertIn("accuracy", entry)

    def test_list_dataset_returns_cases(self) -> None:
        cases = data_loader.list_dataset()
        # We ship the v0.2.0 dataset (75 cases).
        self.assertEqual(len(cases), 75)
        for c in cases:
            self.assertIn("id", c)
            self.assertIn("input", c)
            self.assertIn("expected_category", c)

    def test_dataset_metadata_excludes_cases(self) -> None:
        meta = data_loader.dataset_metadata()
        self.assertNotIn("cases", meta)
        self.assertIn("dataset_version", meta)

    def test_as_dataframe_returns_dataframe_or_none(self) -> None:
        # We don't assert on the type - pandas may or may not be
        # installed in the test env. Just check the function
        # doesn't crash.
        runs = data_loader.list_runs()
        result = data_loader.as_dataframe(runs)
        # Either a DataFrame (pandas installed) or None (not).
        if result is not None:
            self.assertEqual(len(result), len(runs))
            self.assertIn("accuracy", result.columns)

    def test_run_record_label_is_short(self) -> None:
        runs = data_loader.list_runs()
        if not runs:
            self.skipTest("no run records")
        r = runs[-1]
        # The label is the dropdown text - it should be compact.
        self.assertLessEqual(len(r.label), 30)
        # And it should include the prompt version.
        self.assertIn(r.prompt_version, r.label)


class DataContract(unittest.TestCase):
    """Lock the data shape so the dashboard can't silently break
    if the runner's run-record schema changes."""

    def test_run_record_has_expected_keys(self) -> None:
        runs = data_loader.list_runs()
        if not runs:
            self.skipTest("no run records")
        full = data_loader.get_run(runs[-1].path)
        # Top-level keys
        for key in (
            "run_timestamp", "prompt_version", "model", "dataset_version",
            "n_cases", "aggregate", "per_class", "confusion", "slices",
            "rows",
        ):
            self.assertIn(key, full, f"run record missing {key!r}")
        # Aggregate keys
        for key in (
            "category_accuracy", "macro_f1", "mean_summary_similarity",
            "passed_ids", "failed_ids", "pass_threshold", "n_errors",
        ):
            self.assertIn(key, full["aggregate"], f"aggregate missing {key!r}")
        # Per-row keys
        for row in full["rows"]:
            for key in (
                "id", "input", "expected_category", "predicted_category",
                "ideal_summary", "generated_summary", "difficulty", "tags",
                "error", "summary_similarity", "latency_ms",
                "prompt_tokens", "completion_tokens", "total_tokens",
                "passed",
            ):
                self.assertIn(key, row, f"row {row.get('id', '?')} missing {key!r}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
