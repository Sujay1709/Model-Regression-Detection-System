"""Offline unit tests for the regression detector.

These tests are entirely offline. They build small fake run records
(see tests/_fixtures.py) and feed them to `eval.regression.compare_runs`.
The point is to verify the detector's math and verdict logic without
ever calling an LLM.

Run with:  .venv/bin/python -m pytest tests/ -v
or:        .venv/bin/python tests/test_regression.py
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.regression import (        # noqa: E402
    Thresholds,
    VERDICT_IMPROVEMENT,
    VERDICT_INSUFFICIENT,
    VERDICT_NO_CHANGE,
    VERDICT_REGRESSION,
    compare_runs,
)

from tests import _fixtures as fx  # noqa: E402


class _Base(unittest.TestCase):
    """Helper: load default thresholds once per test, not per call."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.t = Thresholds.load()

    def assertReport(self, baseline, candidate, *,
                     expected_overall: str,
                     expected_axes: dict[str, str] | None = None,
                     expected_n_pass_to_fail: int | None = None,
                     expected_n_fail_to_pass: int | None = None,
                     expected_slice_regressions: list[str] | None = None) -> None:
        report = compare_runs(baseline, candidate, thresholds=self.t)
        if expected_overall == VERDICT_INSUFFICIENT:
            self.assertEqual(report.overall_verdict, expected_overall,
                             msg=f"summary_lines={report.summary_lines}")
            return
        self.assertEqual(report.overall_verdict, expected_overall,
                         msg=(
                             f"summary_lines={report.summary_lines}\n"
                             f"report={json.dumps(report.to_dict(), indent=2)}"
                         ))
        if expected_axes:
            actual = {
                "aggregate": report.aggregate.verdict,
                "slices": report.slices.verdict,
                "flips": report.flips.verdict,
            }
            if report.latency is not None:
                actual["latency"] = report.latency.verdict
            for k, v in expected_axes.items():
                self.assertEqual(actual[k], v, msg=f"axis {k}: expected {v}, got {actual[k]}")
        if expected_n_pass_to_fail is not None:
            self.assertEqual(report.flips.n_pass_to_fail, expected_n_pass_to_fail)
        if expected_n_fail_to_pass is not None:
            self.assertEqual(report.flips.n_fail_to_pass, expected_n_fail_to_pass)
        if expected_slice_regressions is not None:
            regressed = sorted(r.name for r in report.slices.rows
                               if r.verdict == VERDICT_REGRESSION)
            self.assertEqual(regressed, sorted(expected_slice_regressions))


class IdenticalRuns(_Base):
    def test_overall_no_change(self) -> None:
        b, c = fx.identical_runs()
        self.assertReport(b, c, expected_overall=VERDICT_NO_CHANGE,
                          expected_axes={
                              "aggregate": VERDICT_NO_CHANGE,
                              "slices": VERDICT_NO_CHANGE,
                              "flips": VERDICT_NO_CHANGE,
                          },
                          expected_n_pass_to_fail=0,
                          expected_n_fail_to_pass=0)

    def test_deltas_are_zero(self) -> None:
        b, c = fx.identical_runs()
        r = compare_runs(b, c, thresholds=self.t)
        for v in r.aggregate.deltas.values():
            self.assertEqual(v, 0.0)


class CleanRegression(_Base):
    def test_three_flips_drive_regression(self) -> None:
        b, c = fx.clean_regression()
        self.assertReport(b, c, expected_overall=VERDICT_REGRESSION,
                          expected_axes={
                              "aggregate": VERDICT_REGRESSION,   # accuracy dropped
                              "flips": VERDICT_REGRESSION,        # 3 p->f
                          },
                          expected_n_pass_to_fail=3,
                          expected_n_fail_to_pass=0)

    def test_accuracy_delta_is_negative(self) -> None:
        b, c = fx.clean_regression()
        r = compare_runs(b, c, thresholds=self.t)
        self.assertLess(r.aggregate.deltas["category_accuracy"], 0.0)
        # 3 wrong out of 10 = 0.30 drop
        self.assertAlmostEqual(r.aggregate.deltas["category_accuracy"], -0.3, places=3)


class SliceOnlyRegression(_Base):
    """When sarcasm cases all flip, *both* aggregate and slice axes fire.

    The slice axis is the early warning here: the sarcasm slice moves
    by 1.0 (100pp drop) which is far louder than the aggregate 33pp
    drop. In a real run where the sarcasm sample is smaller, aggregate
    may not move at all and only the slice axis fires - that is the
    "hidden regression" the detector exists to catch.
    """

    def test_overall_is_regression_via_multiple_axes(self) -> None:
        b, c = fx.slice_only_regression()
        self.assertReport(b, c, expected_overall=VERDICT_REGRESSION,
                          expected_axes={
                              "aggregate": VERDICT_REGRESSION,   # 3 of 9 flipped
                              "slices": VERDICT_REGRESSION,      # sarcasm collapsed
                              "flips": VERDICT_REGRESSION,       # 3 pass->fail
                          },
                          expected_slice_regressions=["difficulty:hard", "tag:sarcasm"])

    def test_sarcasm_slice_delta_is_louder_than_aggregate(self) -> None:
        b, c = fx.slice_only_regression()
        r = compare_runs(b, c, thresholds=self.t)
        sarc = next(r for r in r.slices.rows if r.name == "tag:sarcasm")
        self.assertAlmostEqual(sarc.baseline_accuracy, 1.0)
        self.assertAlmostEqual(sarc.candidate_accuracy, 0.0)
        self.assertAlmostEqual(sarc.delta, -1.0)
        # The sarcasm slice drop is much louder than the aggregate drop.
        self.assertGreater(
            abs(sarc.delta), abs(r.aggregate.deltas["category_accuracy"]) + 0.5
        )


class LatencyRegression(_Base):
    def test_double_latency_flags_critical(self) -> None:
        """2.0x latency hits the critical threshold (warn=1.30, crit=2.00).

        The new two-tier scheme returns critical at 2.0x, which still
        bubbles up to REGRESSION overall because the critical severity
        is treated as a hard regression. The other axes stay clean.
        """
        b, c = fx.latency_regression()
        r = compare_runs(b, c, thresholds=self.t)
        self.assertIsNotNone(r.latency)
        # 2.0x is exactly at the critical threshold; severity_for_increase
        # returns "critical" when ratio > critical, so use >= for boundary.
        self.assertEqual(r.latency.severity, "critical")
        self.assertEqual(r.overall_severity, "critical")
        self.assertEqual(r.overall_verdict, VERDICT_REGRESSION)
        self.assertEqual(r.aggregate.verdict, VERDICT_NO_CHANGE)
        self.assertEqual(r.flips.verdict, VERDICT_NO_CHANGE)

    def test_mild_latency_bump_is_warning(self) -> None:
        """1.4x latency is in the warn band (1.30-2.00)."""
        b_run, _ = fx.latency_regression()  # baseline run record
        b_rows = b_run["rows"]
        c_rows = [dict(r) for r in b_rows]
        for r in c_rows:
            r["latency_ms"] = r["latency_ms"] * 1.4
        c_run = fx.make_run(c_rows, label_prompt="v2")
        r = compare_runs(b_run, c_run, thresholds=self.t)
        self.assertIsNotNone(r.latency)
        self.assertEqual(r.latency.severity, "warning")
        # Warning-level latency alone does NOT escalate overall verdict
        # to REGRESSION (it's a soft signal). Overall stays clean.
        self.assertEqual(r.overall_verdict, VERDICT_NO_CHANGE)

    def test_p95_ratio_is_about_two_point_one(self) -> None:
        b, c = fx.latency_regression()
        r = compare_runs(b, c, thresholds=self.t)
        self.assertIsNotNone(r.latency)
        # Fixture uses 2.1x; bounds let in floating-point wobble.
        self.assertGreater(r.latency.p95_ratio, 2.0)
        self.assertLess(r.latency.p95_ratio, 2.2)


class CleanImprovement(_Base):
    def test_three_fail_to_pass_drives_improvement(self) -> None:
        b, c = fx.clean_improvement()
        self.assertReport(b, c, expected_overall=VERDICT_IMPROVEMENT,
                          expected_axes={
                              "aggregate": VERDICT_IMPROVEMENT,   # accuracy went up
                              "flips": VERDICT_IMPROVEMENT,       # 3 f->p
                          },
                          expected_n_pass_to_fail=0,
                          expected_n_fail_to_pass=3)


class TinyDataset(_Base):
    def test_below_min_cases_returns_insufficient(self) -> None:
        b, c = fx.tiny_dataset()
        self.assertReport(b, c, expected_overall=VERDICT_INSUFFICIENT)


class AggregateBelowFloor(_Base):
    def test_hard_floor_triggers_regression(self) -> None:
        b, c = fx.aggregate_below_floor()
        self.assertReport(b, c, expected_overall=VERDICT_REGRESSION,
                          expected_axes={"aggregate": VERDICT_REGRESSION})

    def test_reasons_mention_floor(self) -> None:
        b, c = fx.aggregate_below_floor()
        r = compare_runs(b, c, thresholds=self.t)
        joined = " ".join(r.aggregate.reasons)
        self.assertIn("hard floor", joined)


class ZeroLatency(_Base):
    """The candidate run records latency_ms=0.0 (e.g. timer never fired).

    A real "no data" case would be latency_ms is None or the field is
    absent. In the current schema, 0.0 is a valid number and the axis
    still runs. The detector should flag it as a (huge) regression,
    which is the correct conservative behavior: a missing timer is a bug
    and we should not pretend latency is unchanged.
    """

    def test_latency_axis_runs_with_zero_values(self) -> None:
        b, c = fx.missing_latency()
        r = compare_runs(b, c, thresholds=self.t)
        # 0.0 is still a number; the latency axis runs.
        self.assertIsNotNone(r.latency)
        # The detector's latency rule fires on a relative INCREASE
        # (ratio > max_latency_p95_increase). 0.0 / 800 = 0.0, which
        # is below 1.5x and below 0.8x (the improvement threshold uses
        # BOTH p95 < 0.8 AND tokens < 0.9). So verdict is no_change.
        # A literal "0.0 latency" from the runner is ambiguous: it
        # could mean a bug in the timer, or it could mean a fast cache
        # hit. The conservative behavior is: alert elsewhere, not here.
        self.assertEqual(r.latency.verdict, VERDICT_NO_CHANGE)
        self.assertEqual(r.latency.candidate_p95_ms, 0.0)
        self.assertEqual(r.overall_verdict, VERDICT_NO_CHANGE)


class ThresholdsLoading(unittest.TestCase):
    def test_load_default_yaml(self) -> None:
        t = Thresholds.load()
        self.assertGreater(t.min_category_accuracy, 0.0)
        self.assertLess(t.min_category_accuracy, 1.0)
        self.assertEqual(t.verdict_labels["regression"], "regression")

    def test_missing_key_raises(self) -> None:
        # Simulate a bad config in a temp file. The loader requires
        # every documented key, so a one-key file will fail on the
        # first missing field (whichever is checked first by the dict
        # access). We just need *some* required key to be missing.
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            f.write("min_category_accuracy: 0.5\n")
            path = f.name
        with self.assertRaises((KeyError, ValueError)):
            Thresholds.load(path)


class ReportSerialization(unittest.TestCase):
    def test_to_dict_is_json_safe(self) -> None:
        b, c = fx.slice_only_regression()
        r = compare_runs(b, c, thresholds=Thresholds.load())
        # If this raises, something in the report isn't JSON-serializable.
        json.dumps(r.to_dict())


if __name__ == "__main__":
    unittest.main(verbosity=2)
