"""HTML report generator for the regression detector.

Takes a RegressionReport (or two run records) and emits a single
self-contained HTML file: metadata, scorecard, regressed-case table,
trend chart, and per-slice details. No external assets, no JS, no
network - one file you can email, attach to a PR, or serve from a
static bucket.

Design choices:
  * No JavaScript. The page is dead-simple HTML with inline CSS. This
    makes it copy-paste safe, screenshot-safe, and CI-archival-safe.
  * The trend chart is a server-side-rendered SVG. We have run records
    on disk, so we don't need a chart library. SVG renders in every
    browser, scales to print, and embeds in markdown.
  * Side-by-side old vs new for each regressed case, drawn from the
    baseline and candidate run records' `rows` arrays. We don't need
    to re-derive anything; the per-row provenance is already there.
"""

from __future__ import annotations

import html
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.regression import RegressionReport  # noqa: E402


# Color tokens. Reused across the report so the scorecard, table, and
# chart all speak the same visual language.
SEVERITY_COLORS = {
    "ok": "#2e7d32",          # green
    "warning": "#ef6c00",     # orange
    "critical": "#c62828",    # red
}
SEVERITY_BG = {
    "ok": "#e8f5e9",
    "warning": "#fff3e0",
    "critical": "#ffebee",
}
VERDICT_COLORS = {
    "no_significant_change": "#2e7d32",
    "improvement": "#1565c0",
    "regression": "#c62828",
    "insufficient_data": "#757575",
}


@dataclass
class TrendPoint:
    label: str            # e.g. "v2_2026-07-08"
    timestamp: str
    accuracy: float
    macro_f1: float
    summary_sim: float
    passed: int
    total: int
    path: str             # for the link in the report


def _load_runs(runs_dir: Path, limit: int = 7) -> list[TrendPoint]:
    """Load the most recent N run records from `runs/` for the trend chart.

    Sorted by the `run_timestamp` field, not the filename, so we don't
    depend on the timestamp being in the filename.
    """
    if not runs_dir.exists():
        return []
    points: list[TrendPoint] = []
    for path in runs_dir.glob("*.json"):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        # Skip non-run-record JSONs (e.g. fixtures, config snapshots).
        if "aggregate" not in data or "rows" not in data:
            continue
        agg = data["aggregate"]
        ts = data.get("run_timestamp", "")
        label = f"{data.get('prompt_version', '?')}_{data.get('model', '?').split('-')[0]}"
        points.append(TrendPoint(
            label=label,
            timestamp=ts,
            accuracy=float(agg.get("category_accuracy", 0.0)),
            macro_f1=float(agg.get("macro_f1", 0.0)),
            summary_sim=float(agg.get("mean_summary_similarity", 0.0)),
            passed=len(agg.get("passed_ids", [])),
            total=int(data.get("n_cases", 0)),
            path=path.name,
        ))
    points.sort(key=lambda p: p.timestamp)
    return points[-limit:]


def _format_pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _format_signed(x: float) -> str:
    return f"{x:+.3f}" if abs(x) < 1.0 else f"{x:+.0f}"


def _trend_svg(points: Sequence[TrendPoint], width: int = 720,
               height: int = 220, padding: int = 40) -> str:
    """Render a tiny SVG line chart of accuracy over the last N runs.

    Pure SVG - no JS, no external CSS. Three series (accuracy, macro F1,
    summary similarity) plotted against run order. Accuracy and F1 use
    the y-axis range [0, 1]; summary similarity uses a secondary y-axis
    so the three lines are visually distinct.
    """
    if not points:
        return f'<svg width="{width}" height="{height}"><text x="{width//2}" y="{height//2}" text-anchor="middle" fill="#757575">No prior runs to chart</text></svg>'

    n = len(points)
    # x positions evenly spaced; reverse so oldest is left, newest right.
    xs = [padding + (width - 2 * padding) * i / max(n - 1, 1) for i in range(n)]
    y_at = lambda v: height - padding - (height - 2 * padding) * v  # value in [0,1]

    def polyline(values: list[float], color: str) -> str:
        pts = " ".join(f"{x:.1f},{y_at(v):.1f}" for x, v in zip(xs, values))
        return (
            f'<polyline fill="none" stroke="{color}" stroke-width="2" '
            f'points="{pts}" />'
            + "".join(
                f'<circle cx="{x:.1f}" cy="{y_at(v):.1f}" r="3" fill="{color}" />'
                for x, v in zip(xs, values)
            )
        )

    legend = (
        f'<g transform="translate({padding},{padding - 20})">'
        f'<rect x="0" y="-10" width="12" height="2" fill="#1565c0" />'
        f'<text x="18" y="-5" font-size="11" fill="#424242">accuracy</text>'
        f'<rect x="80" y="-10" width="12" height="2" fill="#6a1b9a" />'
        f'<text x="98" y="-5" font-size="11" fill="#424242">macro F1</text>'
        f'<rect x="170" y="-10" width="12" height="2" fill="#2e7d32" />'
        f'<text x="188" y="-5" font-size="11" fill="#424242">summary sim</text>'
        f'</g>'
    )

    # Y-axis ticks at 0, 0.5, 1.0
    yaxis = "".join(
        f'<line x1="{padding}" y1="{y_at(v):.1f}" x2="{width - padding}" y2="{y_at(v):.1f}" '
        f'stroke="#eeeeee" stroke-dasharray="2,2" />'
        f'<text x="{padding - 6}" y="{y_at(v) + 4:.1f}" font-size="10" fill="#757575" text-anchor="end">{v:.1f}</text>'
        for v in (0.0, 0.5, 1.0)
    )

    # X-axis labels (run labels)
    xlabels = "".join(
        f'<text x="{x:.1f}" y="{height - padding + 14}" font-size="10" fill="#616161" text-anchor="middle">{html.escape(p.label[:18])}</text>'
        for x, p in zip(xs, points)
    )

    return (
        f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 {width} {height}">'
        f'{legend}{yaxis}{xlabels}'
        f'{polyline([p.accuracy for p in points], "#1565c0")}'
        f'{polyline([p.macro_f1 for p in points], "#6a1b9a")}'
        f'{polyline([p.summary_sim for p in points], "#2e7d32")}'
        f'</svg>'
    )


def _build_flip_rows(report: RegressionReport) -> list[dict[str, Any]]:
    """Build a side-by-side table of every pass->fail flip."""
    # We don't have row data on the report directly; we'd need the
    # original run records. The CLI / caller is expected to pass them
    # via `extra_context`. This helper is kept here for callers that
    # have the rows handy.
    return report.flips.examples


def render_html(
    report: RegressionReport,
    trend_points: Sequence[TrendPoint] | None = None,
    baseline_rows: Sequence[Mapping[str, Any]] | None = None,
    candidate_rows: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    """Render a self-contained HTML report. Returns the document as a string."""

    if trend_points is None:
        trend_points = []
    if baseline_rows is None:
        baseline_rows = []
    if candidate_rows is None:
        candidate_rows = []

    # Build a map of rows by id for the flip table.
    b_by_id = {r["id"]: r for r in baseline_rows}
    c_by_id = {r["id"]: r for r in candidate_rows}

    # Scorecard
    sev_color = SEVERITY_COLORS.get(report.overall_severity, "#757575")
    verdict_color = VERDICT_COLORS.get(report.overall_verdict, "#757575")

    scorecard_rows = [
        ("Category accuracy", report.aggregate.baseline["category_accuracy"],
         report.aggregate.candidate["category_accuracy"],
         report.aggregate.deltas["category_accuracy"], False),
        ("Macro F1", report.aggregate.baseline["macro_f1"],
         report.aggregate.candidate["macro_f1"],
         report.aggregate.deltas["macro_f1"], False),
        ("Mean summary similarity", report.aggregate.baseline["mean_summary_similarity"],
         report.aggregate.candidate["mean_summary_similarity"],
         report.aggregate.deltas["mean_summary_similarity"], False),
    ]
    if report.latency is not None:
        scorecard_rows.append((
            f"p95 latency (ms)",
            report.latency.baseline_p95_ms,
            report.latency.candidate_p95_ms,
            (report.latency.candidate_p95_ms - report.latency.baseline_p95_ms),
            True,
        ))
        scorecard_rows.append((
            "Total tokens",
            report.latency.baseline_total_tokens,
            report.latency.candidate_total_tokens,
            (report.latency.candidate_total_tokens - report.latency.baseline_total_tokens),
            True,
        ))

    def _cell(value: float, is_ms: bool = False) -> str:
        if is_ms:
            return f"{value:,.0f}"
        return _format_pct(value)

    def _delta_cell(delta: float, is_ms: bool = False) -> str:
        if delta == 0:
            return '<span style="color:#757575">—</span>'
        # Red for drops / increases depending on the metric sign.
        # Higher is better for accuracy/F1/sim; lower is better for
        # latency/tokens.
        bad = (delta < 0 and not is_ms) or (delta > 0 and is_ms)
        color = "#c62828" if bad else "#2e7d32"
        prefix = "" if delta > 0 else ""
        text = f"{delta:+.0f}" if is_ms else _format_signed(delta)
        return f'<span style="color:{color}; font-weight:600">{text}</span>'

    scorecard_html = "".join(
        f"<tr><td>{name}</td>"
        f"<td>{_cell(b, is_ms)}</td>"
        f"<td>{_cell(c, is_ms)}</td>"
        f"<td>{_delta_cell(d, is_ms)}</td></tr>"
        for name, b, c, d, is_ms in scorecard_rows
    )

    # Flip table: every pass->fail id gets a side-by-side row.
    flip_rows_html = []
    for cid in report.flips.pass_to_fail:
        b = b_by_id.get(cid, {})
        c = c_by_id.get(cid, {})
        flip_rows_html.append(
            f'<tr class="flip">'
            f'<td><code>{html.escape(cid)}</code></td>'
            f'<td>{html.escape(b.get("input", "(input not in run record)")[:120])}</td>'
            f'<td><span class="expected">{html.escape(c.get("expected_category", "?"))}</span></td>'
            f'<td><span class="baseline">{html.escape(str(b.get("predicted_category", "?")))}</span></td>'
            f'<td><span class="candidate bad">{html.escape(str(c.get("predicted_category", "?")))}</span></td>'
            f'<td>{_format_pct(float(c.get("summary_similarity", 0.0)))}</td>'
            f'<td>{html.escape(c.get("error") or "")[:80]}</td>'
            f'</tr>'
        )
    if not flip_rows_html:
        flip_rows_html.append('<tr><td colspan="7" style="text-align:center;color:#757575">No pass&rarr;fail flips.</td></tr>')

    # Slice table
    slice_rows_html = "".join(
        f'<tr><td>{html.escape(r.name)}</td>'
        f'<td>{r.n_cases}</td>'
        f'<td>{_format_pct(r.baseline_accuracy)}</td>'
        f'<td>{_format_pct(r.candidate_accuracy)}</td>'
        f'<td style="color:{"#c62828" if r.delta < 0 else "#2e7d32" if r.delta > 0 else "#757575"}">{_format_signed(r.delta)}</td>'
        f'<td><span class="sev" style="background:{SEVERITY_BG.get(r.severity, "#fff")}; color:{SEVERITY_COLORS.get(r.severity, "#000")}">{r.severity}</span></td>'
        f'</tr>'
        for r in report.slices.rows
    )
    if not slice_rows_html:
        slice_rows_html = '<tr><td colspan="6" style="text-align:center;color:#757575">No slices with sufficient cases.</td></tr>'

    # Trend chart
    trend_svg = _trend_svg(trend_points)

    # Reasons list
    reasons_html = "".join(f"<li>{html.escape(r)}</li>" for r in (
        report.aggregate.reasons + report.slices.reasons + report.flips.reasons
        + (report.latency.reasons if report.latency else [])
    ))
    if not reasons_html:
        reasons_html = "<li style='color:#757575'>No issues detected.</li>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Regression report - {html.escape(report.candidate_label)} vs {html.escape(report.baseline_label)}</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      margin: 32px; max-width: 960px; color: #212121; line-height: 1.5;
    }}
    h1, h2, h3 {{ color: #212121; }}
    .meta {{ color: #616161; font-size: 0.9em; margin-bottom: 16px; }}
    .meta code {{ background: #f5f5f5; padding: 1px 5px; border-radius: 3px; }}
    .badge {{
      display: inline-block; padding: 4px 10px; border-radius: 4px;
      font-weight: 600; font-size: 0.9em; margin-right: 6px;
    }}
    table {{
      border-collapse: collapse; width: 100%; margin: 12px 0 24px 0;
    }}
    th, td {{
      border-bottom: 1px solid #e0e0e0; padding: 8px 10px; text-align: left;
      vertical-align: top;
    }}
    th {{ background: #fafafa; font-weight: 600; font-size: 0.9em; }}
    tr.flip {{ background: #fff8f8; }}
    .sev {{
      display: inline-block; padding: 2px 8px; border-radius: 3px;
      font-size: 0.8em; font-weight: 600; text-transform: uppercase;
    }}
    .expected {{ color: #1565c0; font-weight: 600; }}
    .baseline {{ color: #2e7d32; }}
    .candidate.bad {{ color: #c62828; font-weight: 600; }}
    .reasons {{ background: #fafafa; padding: 12px 24px; border-radius: 4px; }}
    .reasons li {{ margin: 4px 0; }}
    .chart-wrap {{ background: #fff; border: 1px solid #e0e0e0; padding: 12px; border-radius: 4px; }}
    code {{ font-family: "SF Mono", Menlo, monospace; font-size: 0.9em; }}
  </style>
</head>
<body>
  <h1>Regression report</h1>
  <div class="meta">
    <strong>baseline:</strong> <code>{html.escape(report.baseline_path)}</code>
    &middot; <strong>candidate:</strong> <code>{html.escape(report.candidate_path)}</code>
    &middot; <strong>n_cases:</strong> {report.n_cases}
    <br/>
    <span class="badge" style="background:{SEVERITY_BG.get(report.overall_severity, '#fff')}; color:{sev_color}">
      severity: {report.overall_severity}
    </span>
    <span class="badge" style="background:#fff; color:{verdict_color}; border:1px solid {verdict_color}">
      verdict: {report.overall_verdict}
    </span>
  </div>

  <h2>Scorecard</h2>
  <table>
    <thead>
      <tr><th>metric</th><th>baseline</th><th>candidate</th><th>delta</th></tr>
    </thead>
    <tbody>{scorecard_html}</tbody>
  </table>

  <h2>Per-slice accuracy</h2>
  <table>
    <thead>
      <tr><th>slice</th><th>n</th><th>baseline</th><th>candidate</th><th>delta</th><th>severity</th></tr>
    </thead>
    <tbody>{slice_rows_html}</tbody>
  </table>

  <h2>Regressed cases (pass &rarr; fail)</h2>
  <table>
    <thead>
      <tr>
        <th>id</th><th>input (truncated)</th><th>expected</th>
        <th>baseline</th><th>candidate</th><th>sim</th><th>error</th>
      </tr>
    </thead>
    <tbody>{''.join(flip_rows_html)}</tbody>
  </table>

  <h2>Why</h2>
  <ul class="reasons">{reasons_html}</ul>

  <h2>Trend (last {len(trend_points)} runs)</h2>
  <div class="chart-wrap">{trend_svg}</div>
</body>
</html>
"""


def render_from_paths(
    baseline_path: str,
    candidate_path: str,
    *,
    report: RegressionReport | None = None,
    runs_dir: Path | None = None,
    trend_limit: int = 7,
) -> str:
    """Top-level helper: load two run records, build a report, render HTML."""
    if report is None:
        from eval.regression import compare_runs, Thresholds
        with open(baseline_path, "r", encoding="utf-8") as f:
            b = json.load(f)
        with open(candidate_path, "r", encoding="utf-8") as f:
            c = json.load(f)
        report = compare_runs(b, c, baseline_path=baseline_path, candidate_path=candidate_path)

    runs_dir = runs_dir or (PROJECT_ROOT / "runs")
    trend = _load_runs(runs_dir, limit=trend_limit)

    return render_html(
        report,
        trend_points=trend,
        baseline_rows=report_baseline_rows(baseline_path) if report is None else [],
        candidate_rows=report_candidate_rows(candidate_path) if report is None else [],
    )


def report_baseline_rows(baseline_path: str) -> list[dict[str, Any]]:
    with open(baseline_path, "r", encoding="utf-8") as f:
        return json.load(f).get("rows", [])


def report_candidate_rows(candidate_path: str) -> list[dict[str, Any]]:
    with open(candidate_path, "r", encoding="utf-8") as f:
        return json.load(f).get("rows", [])


def write_html_report(
    report: RegressionReport,
    out_path: str | Path,
    *,
    runs_dir: Path | None = None,
    trend_limit: int = 7,
) -> Path:
    """Write the HTML report to disk and return the path."""
    out_path = Path(out_path)
    runs_dir = runs_dir or (PROJECT_ROOT / "runs")
    trend = _load_runs(runs_dir, limit=trend_limit)
    html_doc = render_html(report, trend_points=trend)
    out_path.write_text(html_doc, encoding="utf-8")
    return out_path
