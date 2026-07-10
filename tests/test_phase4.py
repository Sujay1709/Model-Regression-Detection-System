"""Offline tests for Phase 4: HTML report, Slack alert formatting, and
drift detection. No network, no API calls. All driven by the
hand-crafted fixtures and synthesized run records."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.regression import Thresholds, compare_runs   # noqa: E402
from eval.report import render_html, _load_runs, _trend_svg, TrendPoint   # noqa: E402
from eval.alert import format_slack_message, post_slack_alert   # noqa: E402
from eval.drift import (                                  # noqa: E402
    DriftEntry, detect_drift, record_run,
)
from tests import _fixtures as fx                          # noqa: E402


class ThresholdsTwoTier(unittest.TestCase):
    """The new warn/critical thresholds work as configured."""

    def test_warn_at_three_percent(self) -> None:
        t = Thresholds.load()
        self.assertEqual(t.warn_category_accuracy_drop, 0.03)
        self.assertEqual(t.critical_category_accuracy_drop, 0.08)

    def test_severity_for_drop_classifies(self) -> None:
        t = Thresholds.load()
        # In the warn band
        self.assertEqual(
            t.severity_for_drop(-0.05, t.warn_category_accuracy_drop,
                                t.critical_category_accuracy_drop),
            "warning",
        )
        # In the critical band
        self.assertEqual(
            t.severity_for_drop(-0.10, t.warn_category_accuracy_drop,
                                t.critical_category_accuracy_drop),
            "critical",
        )
        # Above the warn threshold (improvement or small change)
        self.assertEqual(
            t.severity_for_drop(-0.01, t.warn_category_accuracy_drop,
                                t.critical_category_accuracy_drop),
            "ok",
        )
        # Positive delta is improvement, not flagged
        self.assertEqual(
            t.severity_for_drop(+0.05, t.warn_category_accuracy_drop,
                                t.critical_category_accuracy_drop),
            "ok",
        )

    def test_severity_for_increase_uses_multiplicative(self) -> None:
        t = Thresholds.load()
        # 1.4x is in the warn band
        self.assertEqual(
            t.severity_for_increase(1.4, t.warn_latency_p95_increase,
                                    t.critical_latency_p95_increase),
            "warning",
        )
        # 2.5x is critical
        self.assertEqual(
            t.severity_for_increase(2.5, t.warn_latency_p95_increase,
                                    t.critical_latency_p95_increase),
            "critical",
        )
        # 1.2x is fine
        self.assertEqual(
            t.severity_for_increase(1.2, t.warn_latency_p95_increase,
                                    t.critical_latency_p95_increase),
            "ok",
        )


class RegressionSeverity(unittest.TestCase):
    """The detector's per-axis severity is the new field on the report."""

    def test_aggregate_severity_is_ok_for_clean_run(self) -> None:
        b, c = fx.identical_runs()
        r = compare_runs(b, c, thresholds=Thresholds.load())
        self.assertEqual(r.aggregate.severity, "ok")
        self.assertEqual(r.overall_severity, "ok")

    def test_overall_severity_is_worst_of_axes(self) -> None:
        # Use the clean regression fixture: 3 pass->fail flips -> critical on flips.
        b, c = fx.clean_regression()
        r = compare_runs(b, c, thresholds=Thresholds.load())
        self.assertEqual(r.flips.severity, "critical")
        # Overall severity is the worst of the per-axis severities.
        rank = {"ok": 0, "warning": 1, "critical": 2}
        axes = [r.aggregate.severity, r.slices.severity, r.flips.severity]
        worst = max(axes, key=lambda s: rank.get(s, 0))
        self.assertEqual(r.overall_severity, worst)


class HTMLReport(unittest.TestCase):
    def test_render_includes_metadata_and_scorecard(self) -> None:
        b, c = fx.slice_only_regression()
        r = compare_runs(
            b, c, thresholds=Thresholds.load(),
            baseline_path="runs/test_baseline.json",
            candidate_path="runs/test_candidate.json",
        )
        html_doc = render_html(
            r, trend_points=[], baseline_rows=b["rows"], candidate_rows=c["rows"],
        )
        # Required pieces
        self.assertIn("Regression report", html_doc)
        self.assertIn("runs/test_baseline.json", html_doc)
        self.assertIn("runs/test_candidate.json", html_doc)
        self.assertIn(f"<strong>n_cases:</strong> {r.n_cases}", html_doc)
        self.assertIn("severity:", html_doc)
        self.assertIn("verdict:", html_doc)
        # Scorecard
        self.assertIn("Scorecard", html_doc)
        self.assertIn("category accuracy", html_doc.lower())
        # Per-slice table
        self.assertIn("Per-slice accuracy", html_doc)
        # Flip table
        self.assertIn("Regressed cases", html_doc)
        # Trend chart
        self.assertIn("Trend", html_doc)
        self.assertIn("<svg", html_doc)

    def test_trend_svg_renders_three_series(self) -> None:
        pts = [
            TrendPoint(label=f"v{i+1}", timestamp=f"2026-07-0{i+1}",
                       accuracy=0.9 + 0.01*i, macro_f1=0.9, summary_sim=0.85,
                       passed=70, total=75, path=f"v{i+1}.json")
            for i in range(5)
        ]
        svg = _trend_svg(pts)
        # Three polylines (accuracy, F1, sim) plus three circles per point.
        self.assertEqual(svg.count("<polyline"), 3)
        self.assertEqual(svg.count("<circle"), 15)
        # Legend
        self.assertIn("accuracy", svg)
        self.assertIn("macro F1", svg)
        self.assertIn("summary sim", svg)

    def test_trend_svg_handles_empty(self) -> None:
        svg = _trend_svg([])
        self.assertIn("No prior runs", svg)


class SlackAlert(unittest.TestCase):
    def test_message_includes_severity_and_headline(self) -> None:
        # 1.4x latency -> warning severity (warn=1.30, crit=2.00).
        b_run, _ = fx.latency_regression()
        b_rows = b_run["rows"]
        c_rows = [dict(r) for r in b_rows]
        for r in c_rows:
            r["latency_ms"] = r["latency_ms"] * 1.4
        c_run = fx.make_run(c_rows, label_prompt="v2")
        r = compare_runs(b_run, c_run, thresholds=Thresholds.load())
        msg = format_slack_message(r, report_url="file:///report.html")
        text = json.dumps(msg)
        self.assertIn("WARNING", text)
        self.assertIn("category accuracy", text)
        self.assertIn("macro F1", text)
        self.assertIn("View full report", text)
        # The color should be one of our severity colors
        color = msg["attachments"][0]["color"]
        self.assertIn(color, ("#2e7d32", "#ef6c00", "#c62828", "#757575"))

    def test_critical_severity_uses_red(self) -> None:
        b, c = fx.clean_regression()  # 3 pass->fail flips -> critical on flips
        r = compare_runs(b, c, thresholds=Thresholds.load())
        msg = format_slack_message(r)
        # color is critical red
        self.assertEqual(msg["attachments"][0]["color"], "#c62828")
        text = json.dumps(msg)
        self.assertIn("CRITICAL", text)

    def test_no_webhook_is_safe_noop(self) -> None:
        b, c = fx.identical_runs()
        r = compare_runs(b, c, thresholds=Thresholds.load())
        result = post_slack_alert(r, webhook_url=None)
        # No env var set, no explicit URL: returns ok=False with a clear message.
        self.assertFalse(result.ok)
        self.assertIn("not set", result.error or "")


class Drift(unittest.TestCase):
    def test_insufficient_history_is_ok(self) -> None:
        # Below min_runs_for_drift -> ok regardless of data.
        entries = [
            DriftEntry(
                timestamp=f"2026-07-0{i+1}T00:00:00", prompt_version="v1",
                model="m", n_cases=75, accuracy=0.7, macro_f1=0.7,
                summary_sim=0.7, pass_rate=0.7,
            ) for i in range(2)  # only 2 entries
        ]
        t = Thresholds.load()
        d = detect_drift(entries, thresholds=t)
        self.assertEqual(d.severity, "ok")
        self.assertEqual(d.actual_window, 2)

    def test_slow_drift_triggers_warning(self) -> None:
        # 1pp/week drop over 7 weeks, drift window=7 -> cumulative 6pp drop.
        # baseline = first entry's 0.95; rolling avg of [0.95,0.94,...,0.89] = 0.92;
        # delta = 0.92 - 0.95 = -0.03. warn_drift_drop = 0.02 -> warning.
        t = Thresholds.load()
        t = type(t)(**{**t.__dict__, "min_runs_for_drift": 3, "drift_window": 7})
        entries = [
            DriftEntry(
                timestamp=f"2026-06-0{i+1}T00:00:00", prompt_version="v1",
                model="m", n_cases=75,
                accuracy=0.95 - 0.01 * i, macro_f1=0.95,
                summary_sim=0.9, pass_rate=0.95 - 0.01 * i,
            ) for i in range(7)
        ]
        d = detect_drift(entries, thresholds=t)
        self.assertEqual(d.severity, "warning")
        self.assertAlmostEqual(d.rolling_accuracy, 0.92, places=4)
        self.assertAlmostEqual(d.rolling_delta, -0.03, places=4)

    def test_stable_history_is_ok(self) -> None:
        t = Thresholds.load()
        t = type(t)(**{**t.__dict__, "min_runs_for_drift": 3})
        entries = [
            DriftEntry(
                timestamp=f"2026-06-0{i+1}T00:00:00", prompt_version="v1",
                model="m", n_cases=75,
                accuracy=0.95 + 0.001 * (i % 2),  # tiny oscillation
                macro_f1=0.95, summary_sim=0.9, pass_rate=0.95,
            ) for i in range(7)
        ]
        d = detect_drift(entries, thresholds=t)
        self.assertEqual(d.severity, "ok")

    def test_record_run_is_idempotent_on_triple(self) -> None:
        # Calling record_run twice with the same (timestamp, prompt, model)
        # should not create a duplicate entry.
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            path = Path(f.name)
        try:
            e1 = record_run(
                prompt_version="v1", model="m", n_cases=10,
                accuracy=0.9, macro_f1=0.9, summary_sim=0.9, pass_rate=0.9,
                timestamp="2026-07-01T00:00:00", path=path,
            )
            e2 = record_run(
                prompt_version="v1", model="m", n_cases=10,
                accuracy=0.9, macro_f1=0.9, summary_sim=0.9, pass_rate=0.9,
                timestamp="2026-07-01T00:00:00", path=path,
            )
            self.assertEqual(e1.timestamp, e2.timestamp)
            data = json.loads(path.read_text())
            self.assertEqual(len(data), 1)
        finally:
            path.unlink(missing_ok=True)


class ReportCLIIntegration(unittest.TestCase):
    def test_run_eval_skip_eval_produces_report(self) -> None:
        """The orchestrator works in --skip-eval mode against a real record."""
        import contextlib, io
        from eval.run_eval import main
        old_argv = sys.argv
        try:
            sys.argv = [
                "run_eval", "--skip-eval",
                "--prompt", "v3", "--baseline", "runs/BASELINE_v1_2026-07-07.json",
                "--no-alert",
            ]
            # Mute the orchestrator's progress prints so the test
            # runner's output isn't polluted.
            with contextlib.redirect_stdout(io.StringIO()):
                exit_code = main()
        finally:
            sys.argv = old_argv
        # Per-run severity is warning (the v1->v3 token-ratio exceeds the
        # warn band but not the critical band). Combined severity is
        # warning. Exit code is 10.
        self.assertEqual(exit_code, 10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
