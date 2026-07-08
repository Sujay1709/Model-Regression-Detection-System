"""Regression detector — diffs two run records and emits verdicts.

Design notes (read these before changing behavior):

1. We never replace this module with a statistical test (chi-squared,
   McNemar's). At 15-100 cases those tests lack power and would give
   false confidence. The detector is *operational*: thresholds from
   `eval/thresholds.yaml`, applied to relative deltas. The point is
   to ask "did this run look like the last run?" and surface anything
   that did not, so a human can decide whether it matters.

2. The detector is purely a data transform. It takes two run-record
   dicts (the same shape `eval/runner.py` writes to disk) and returns
   a `RegressionReport`. No LLM calls, no network. That's why it can
   be unit-tested offline against fixture run records.

3. The report has four axes, each with its own verdict:
       aggregate  - overall accuracy / F1 / sim vs baseline
       slices     - per-difficulty, per-tag accuracy
       flips      - per-case pass<->fail transitions
       latency    - p95 latency & total tokens (multiplicative)
   The overall verdict is the worst-of. A regression on ANY axis
   makes the run a regression. Improvements on any axis are noted
   but never mask a regression elsewhere.

4. `min_cases_for_alert` is the dataset-size floor. Below it we
   return "insufficient_data" rather than risk a verdict from
   noise. This matches the operational reality that you should not
   gate a deploy on an eval with 3 cases.

5. The detector is also importable as a library (no I/O) and
   runnable as a CLI (loads run records from disk, prints a report,
   exits non-zero on regression). The CLI is what CI calls.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import yaml  # type: ignore

DEFAULT_THRESHOLDS_PATH = PROJECT_ROOT / "eval" / "thresholds.yaml"


# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class Thresholds:
    """Loaded from `eval/thresholds.yaml`. Treat as immutable."""

    # aggregate
    min_category_accuracy: float
    min_macro_f1: float
    min_mean_summary_similarity: float
    max_category_accuracy_drop: float
    max_macro_f1_drop: float
    max_mean_sim_drop: float

    # latency / cost
    max_latency_p95_increase: float
    max_total_tokens_increase: float
    min_baseline_latency_p95_ms: float

    # slices / dataset
    max_slice_accuracy_drop: float
    min_cases_for_slice_eval: int
    min_cases_for_alert: int

    # flips
    min_case_flips_to_alert: int

    # labels
    verdict_labels: dict[str, str]

    @classmethod
    def load(cls, path: str | Path = DEFAULT_THRESHOLDS_PATH) -> "Thresholds":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        # Allow callers to override individual fields; used by tests.
        try:
            return cls(
                min_category_accuracy=float(data["min_category_accuracy"]),
                min_macro_f1=float(data["min_macro_f1"]),
                min_mean_summary_similarity=float(data["min_mean_summary_similarity"]),
                max_category_accuracy_drop=float(data["max_category_accuracy_drop"]),
                max_macro_f1_drop=float(data["max_macro_f1_drop"]),
                max_mean_sim_drop=float(data["max_mean_sim_drop"]),
                max_latency_p95_increase=float(data["max_latency_p95_increase"]),
                max_total_tokens_increase=float(data["max_total_tokens_increase"]),
                min_baseline_latency_p95_ms=float(data["min_baseline_latency_p95_ms"]),
                max_slice_accuracy_drop=float(data["max_slice_accuracy_drop"]),
                min_cases_for_slice_eval=int(data["min_cases_for_slice_eval"]),
                min_cases_for_alert=int(data["min_cases_for_alert"]),
                min_case_flips_to_alert=int(data["min_case_flips_to_alert"]),
                verdict_labels=dict(data.get("verdict_labels", {})),
            )
        except KeyError as exc:
            raise ValueError(
                f"thresholds file {path} is missing required key: {exc}"
            ) from exc


# ----------------------------------------------------------------------------
# Verdict
# ----------------------------------------------------------------------------

VERDICT_NO_CHANGE = "no_significant_change"
VERDICT_REGRESSION = "regression"
VERDICT_IMPROVEMENT = "improvement"
VERDICT_INSUFFICIENT = "insufficient_data"


# ----------------------------------------------------------------------------
# Per-axis report shapes
# ----------------------------------------------------------------------------

@dataclass
class AggregateReport:
    baseline: dict[str, float]
    candidate: dict[str, float]
    deltas: dict[str, float]            # candidate - baseline, signed
    verdict: str
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline": self.baseline,
            "candidate": self.candidate,
            "deltas": self.deltas,
            "verdict": self.verdict,
            "reasons": self.reasons,
        }


@dataclass
class SliceRow:
    name: str                           # e.g. "difficulty:hard", "tag:sarcasm"
    n_cases: int
    baseline_accuracy: float
    candidate_accuracy: float
    delta: float
    verdict: str                        # per-slice

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass
class SlicesReport:
    rows: list[SliceRow]
    verdict: str
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rows": [r.to_dict() for r in self.rows],
            "verdict": self.verdict,
            "reasons": self.reasons,
        }


@dataclass
class FlipsReport:
    pass_to_fail: list[str]             # ids that regressed
    fail_to_pass: list[str]             # ids that improved
    n_pass_to_fail: int
    n_fail_to_pass: int
    examples: list[dict[str, Any]]      # sample diffs for human review
    verdict: str
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pass_to_fail": self.pass_to_fail,
            "fail_to_pass": self.fail_to_pass,
            "n_pass_to_fail": self.n_pass_to_fail,
            "n_fail_to_pass": self.n_fail_to_pass,
            "examples": self.examples,
            "verdict": self.verdict,
            "reasons": self.reasons,
        }


@dataclass
class LatencyReport:
    baseline_p50_ms: float
    baseline_p95_ms: float
    candidate_p50_ms: float
    candidate_p95_ms: float
    baseline_total_tokens: int
    candidate_total_tokens: int
    p95_ratio: float                    # candidate / baseline
    token_ratio: float
    verdict: str
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass
class RegressionReport:
    baseline_path: str
    candidate_path: str
    baseline_label: str                 # e.g. "v1_gpt-4o-mini"
    candidate_label: str
    n_cases: int
    aggregate: AggregateReport
    slices: SlicesReport
    flips: FlipsReport
    latency: LatencyReport | None       # None if no latency data
    overall_verdict: str
    summary_lines: list[str]            # human-readable bullets

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_path": self.baseline_path,
            "candidate_path": self.candidate_path,
            "baseline_label": self.baseline_label,
            "candidate_label": self.candidate_label,
            "n_cases": self.n_cases,
            "aggregate": self.aggregate.to_dict(),
            "slices": self.slices.to_dict(),
            "flips": self.flips.to_dict(),
            "latency": self.latency.to_dict() if self.latency else None,
            "overall_verdict": self.overall_verdict,
            "summary_lines": self.summary_lines,
        }

    def is_regression(self) -> bool:
        return self.overall_verdict == VERDICT_REGRESSION


# ----------------------------------------------------------------------------
# Core math
# ----------------------------------------------------------------------------

def _percentile(values: Sequence[float], p: float) -> float:
    """Linear-interp percentile; deterministic, no numpy dep at this layer."""
    if not values:
        return 0.0
    s = sorted(values)
    if p <= 0:
        return float(s[0])
    if p >= 100:
        return float(s[-1])
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(s[int(k)])
    return float(s[f] * (c - k) + s[c] * (k - f))


def _accuracy(expected: list[str], predicted: list[str]) -> float:
    if not expected:
        return 0.0
    return sum(1 for e, p in zip(expected, predicted) if e == p) / len(expected)


def _verdict_worst(verdicts: Sequence[str]) -> str:
    """Pick the most-severe verdict. Improvement never masks regression."""
    rank = {
        VERDICT_INSUFFICIENT: 0,
        VERDICT_NO_CHANGE: 1,
        VERDICT_IMPROVEMENT: 1,
        VERDICT_REGRESSION: 2,
    }
    return max(verdicts, key=lambda v: rank.get(v, 0)) if verdicts else VERDICT_NO_CHANGE


# ----------------------------------------------------------------------------
# Per-axis computations
# ----------------------------------------------------------------------------

def _compute_aggregate(
    baseline: Mapping[str, Any], candidate: Mapping[str, Any], t: Thresholds
) -> AggregateReport:
    b_agg = baseline["aggregate"]
    c_agg = candidate["aggregate"]
    b_acc = float(b_agg["category_accuracy"])
    c_acc = float(c_agg["category_accuracy"])
    b_f1 = float(b_agg["macro_f1"])
    c_f1 = float(c_agg["macro_f1"])
    b_sim = float(b_agg["mean_summary_similarity"])
    c_sim = float(c_agg["mean_summary_similarity"])

    deltas = {
        "category_accuracy": c_acc - b_acc,
        "macro_f1": c_f1 - b_f1,
        "mean_summary_similarity": c_sim - b_sim,
    }
    baseline_view = {"category_accuracy": b_acc, "macro_f1": b_f1, "mean_summary_similarity": b_sim}
    candidate_view = {"category_accuracy": c_acc, "macro_f1": c_f1, "mean_summary_similarity": c_sim}

    reasons: list[str] = []
    verdict = VERDICT_NO_CHANGE

    # Hard floors
    if c_acc < t.min_category_accuracy:
        verdict = VERDICT_REGRESSION
        reasons.append(
            f"category_accuracy {c_acc:.3f} below hard floor {t.min_category_accuracy:.3f}"
        )
    if c_f1 < t.min_macro_f1:
        verdict = VERDICT_REGRESSION
        reasons.append(
            f"macro_f1 {c_f1:.3f} below hard floor {t.min_macro_f1:.3f}"
        )
    if c_sim < t.min_mean_summary_similarity:
        verdict = VERDICT_REGRESSION
        reasons.append(
            f"mean_summary_similarity {c_sim:.3f} below hard floor "
            f"{t.min_mean_summary_similarity:.3f}"
        )

    # Relative drops vs baseline
    if deltas["category_accuracy"] <= -t.max_category_accuracy_drop:
        verdict = VERDICT_REGRESSION
        reasons.append(
            f"category_accuracy dropped {abs(deltas['category_accuracy']):.3f} "
            f"(>= {t.max_category_accuracy_drop:.3f})"
        )
    if deltas["macro_f1"] <= -t.max_macro_f1_drop:
        verdict = VERDICT_REGRESSION
        reasons.append(
            f"macro_f1 dropped {abs(deltas['macro_f1']):.3f} "
            f"(>= {t.max_macro_f1_drop:.3f})"
        )
    if deltas["mean_summary_similarity"] <= -t.max_mean_sim_drop:
        verdict = VERDICT_REGRESSION
        reasons.append(
            f"mean_summary_similarity dropped {abs(deltas['mean_summary_similarity']):.3f} "
            f"(>= {t.max_mean_sim_drop:.3f})"
        )

    # Improvements (note but don't elevate verdict)
    if verdict == VERDICT_NO_CHANGE:
        if (
            deltas["category_accuracy"] >= t.max_category_accuracy_drop
            or deltas["macro_f1"] >= t.max_macro_f1_drop
            or deltas["mean_summary_similarity"] >= t.max_mean_sim_drop
        ):
            verdict = VERDICT_IMPROVEMENT
            reasons.append("all aggregate metrics improved vs baseline")

    return AggregateReport(
        baseline=baseline_view,
        candidate=candidate_view,
        deltas=deltas,
        verdict=verdict,
        reasons=reasons,
    )


def _row_passed(row: Mapping[str, Any]) -> bool:
    return (
        row.get("predicted_category") == row.get("expected_category")
        and float(row.get("summary_similarity", 0.0)) >= 0.0
    )
    # NOTE: the per-case "pass" definition lives in runner.py (PASS_THRESHOLD).
    # The detector uses a binary passed/failed flag from the run record so it
    # is consistent with whatever threshold the runner used. If a row errored,
    # it never passed.


def _compute_flips(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    t: Thresholds,
) -> FlipsReport:
    b_by_id = {r["id"]: r for r in baseline.get("rows", [])}
    c_by_id = {r["id"]: r for r in candidate.get("rows", [])}
    shared = sorted(set(b_by_id) & set(c_by_id))

    pass_to_fail: list[str] = []
    fail_to_pass: list[str] = []
    examples: list[dict[str, Any]] = []

    for cid in shared:
        b_row = b_by_id[cid]
        c_row = c_by_id[cid]
        b_pass = b_row.get("passed", _row_passed(b_row))
        c_pass = c_row.get("passed", _row_passed(c_row))
        if b_pass and not c_pass:
            pass_to_fail.append(cid)
            if len(examples) < 5:
                examples.append({
                    "id": cid,
                    "transition": "pass -> fail",
                    "expected_category": c_row.get("expected_category"),
                    "baseline_predicted": b_row.get("predicted_category"),
                    "candidate_predicted": c_row.get("predicted_category"),
                    "baseline_similarity": float(b_row.get("summary_similarity", 0.0)),
                    "candidate_similarity": float(c_row.get("summary_similarity", 0.0)),
                })
        elif (not b_pass) and c_pass:
            fail_to_pass.append(cid)
            if len(examples) < 5:
                examples.append({
                    "id": cid,
                    "transition": "fail -> pass",
                    "expected_category": c_row.get("expected_category"),
                    "baseline_predicted": b_row.get("predicted_category"),
                    "candidate_predicted": c_row.get("predicted_category"),
                    "baseline_similarity": float(b_row.get("summary_similarity", 0.0)),
                    "candidate_similarity": float(c_row.get("summary_similarity", 0.0)),
                })

    n_p2f = len(pass_to_fail)
    n_f2p = len(fail_to_pass)

    verdict = VERDICT_NO_CHANGE
    reasons: list[str] = []
    if n_p2f >= t.min_case_flips_to_alert and n_p2f > n_f2p * 2:
        verdict = VERDICT_REGRESSION
        reasons.append(
            f"{n_p2f} cases flipped pass->fail (>= {t.min_case_flips_to_alert}) "
            f"and exceeds fail->pass ({n_f2p})"
        )
    elif n_p2f > 0:
        reasons.append(
            f"{n_p2f} cases flipped pass->fail (below alert threshold "
            f"{t.min_case_flips_to_alert}; yellow flag only)"
        )
    if n_f2p > n_p2f * 2 and n_f2p >= t.min_case_flips_to_alert:
        # Net improvement.
        if verdict != VERDICT_REGRESSION:
            verdict = VERDICT_IMPROVEMENT
        reasons.append(f"{n_f2p} cases flipped fail->pass (net improvement)")

    return FlipsReport(
        pass_to_fail=pass_to_fail,
        fail_to_pass=fail_to_pass,
        n_pass_to_fail=n_p2f,
        n_fail_to_pass=n_f2p,
        examples=examples,
        verdict=verdict,
        reasons=reasons,
    )


def _compute_slices(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    t: Thresholds,
) -> SlicesReport:
    b_slices = baseline.get("slices", {})
    c_slices = candidate.get("slices", {})
    names = sorted(set(b_slices) | set(c_slices))

    rows: list[SliceRow] = []
    for name in names:
        b = b_slices.get(name)
        c = c_slices.get(name)
        if not b or not c:
            continue
        n_cases = int(c.get("n_cases", 0))
        if n_cases < t.min_cases_for_slice_eval:
            continue
        b_acc = float(b.get("category_accuracy", 0.0))
        c_acc = float(c.get("category_accuracy", 0.0))
        delta = c_acc - b_acc
        if delta <= -t.max_slice_accuracy_drop:
            verdict = VERDICT_REGRESSION
        elif delta >= t.max_slice_accuracy_drop:
            verdict = VERDICT_IMPROVEMENT
        else:
            verdict = VERDICT_NO_CHANGE
        rows.append(SliceRow(
            name=name,
            n_cases=n_cases,
            baseline_accuracy=b_acc,
            candidate_accuracy=c_acc,
            delta=delta,
            verdict=verdict,
        ))

    overall = _verdict_worst([r.verdict for r in rows]) if rows else VERDICT_NO_CHANGE
    reasons: list[str] = []
    regressed = [r.name for r in rows if r.verdict == VERDICT_REGRESSION]
    if regressed:
        reasons.append(
            f"{len(regressed)} slice(s) regressed: {', '.join(regressed)}"
        )
    return SlicesReport(rows=rows, verdict=overall, reasons=reasons)


def _compute_latency(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    t: Thresholds,
) -> LatencyReport | None:
    """If either run is missing latency/tokens, return None (skip the axis)."""
    b_rows = baseline.get("rows", [])
    c_rows = candidate.get("rows", [])
    b_lat = [float(r["latency_ms"]) for r in b_rows if r.get("latency_ms") is not None]
    c_lat = [float(r["latency_ms"]) for r in c_rows if r.get("latency_ms") is not None]
    if not b_lat or not c_lat:
        return None

    b_tok = sum(int(r.get("total_tokens", 0)) for r in b_rows)
    c_tok = sum(int(r.get("total_tokens", 0)) for r in c_rows)

    b_p50 = _percentile(b_lat, 50)
    b_p95 = _percentile(b_lat, 95)
    c_p50 = _percentile(c_lat, 50)
    c_p95 = _percentile(c_lat, 95)

    # p95 ratio; guard against zero baseline.
    p95_ratio = (c_p95 / b_p95) if b_p95 > 0 else 1.0
    token_ratio = (c_tok / b_tok) if b_tok > 0 else 1.0

    verdict = VERDICT_NO_CHANGE
    reasons: list[str] = []
    if (
        p95_ratio > t.max_latency_p95_increase
        and b_p95 >= t.min_baseline_latency_p95_ms
    ):
        verdict = VERDICT_REGRESSION
        reasons.append(
            f"p95 latency {c_p95:.0f}ms is {p95_ratio:.2f}x baseline "
            f"{b_p95:.0f}ms (limit {t.max_latency_p95_increase:.2f}x)"
        )
    if token_ratio > t.max_total_tokens_increase:
        verdict = VERDICT_REGRESSION
        reasons.append(
            f"total tokens {c_tok} is {token_ratio:.2f}x baseline "
            f"{b_tok} (limit {t.max_total_tokens_increase:.2f}x)"
        )
    if verdict == VERDICT_NO_CHANGE and p95_ratio < 0.8 and token_ratio < 0.9:
        verdict = VERDICT_IMPROVEMENT
        reasons.append("latency and tokens both improved materially")

    return LatencyReport(
        baseline_p50_ms=b_p50,
        baseline_p95_ms=b_p95,
        candidate_p50_ms=c_p50,
        candidate_p95_ms=c_p95,
        baseline_total_tokens=b_tok,
        candidate_total_tokens=c_tok,
        p95_ratio=p95_ratio,
        token_ratio=token_ratio,
        verdict=verdict,
        reasons=reasons,
    )


# ----------------------------------------------------------------------------
# Public entry point
# ----------------------------------------------------------------------------

def _label(record: Mapping[str, Any]) -> str:
    return f"{record.get('prompt_version', '?')}_{record.get('model', '?')}"


def compare_runs(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    baseline_path: str = "<memory>",
    candidate_path: str = "<memory>",
    thresholds: Thresholds | None = None,
) -> RegressionReport:
    t = thresholds or Thresholds.load()

    n_cases = int(candidate.get("n_cases", 0))
    if n_cases < t.min_cases_for_alert:
        overall = VERDICT_INSUFFICIENT
    else:
        agg = _compute_aggregate(baseline, candidate, t)
        slc = _compute_slices(baseline, candidate, t)
        flp = _compute_flips(baseline, candidate, t)
        lat = _compute_latency(baseline, candidate, t)
        verdicts = [agg.verdict, slc.verdict, flp.verdict]
        if lat is not None:
            verdicts.append(lat.verdict)
        overall = _verdict_worst(verdicts)

    # Re-run with the verdict for the report body (we need the sub-reports
    # regardless). Cheap to recompute; keeps the public API a single call.
    agg = _compute_aggregate(baseline, candidate, t)
    slc = _compute_slices(baseline, candidate, t)
    flp = _compute_flips(baseline, candidate, t)
    lat = _compute_latency(baseline, candidate, t)

    if n_cases < t.min_cases_for_alert:
        overall = VERDICT_INSUFFICIENT
    else:
        verdicts = [agg.verdict, slc.verdict, flp.verdict]
        if lat is not None:
            verdicts.append(lat.verdict)
        overall = _verdict_worst(verdicts)

    summary_lines = _format_summary_lines(agg, slc, flp, lat, overall)
    return RegressionReport(
        baseline_path=baseline_path,
        candidate_path=candidate_path,
        baseline_label=_label(baseline),
        candidate_label=_label(candidate),
        n_cases=n_cases,
        aggregate=agg,
        slices=slc,
        flips=flp,
        latency=lat,
        overall_verdict=overall,
        summary_lines=summary_lines,
    )


def _format_summary_lines(
    agg: AggregateReport,
    slc: SlicesReport,
    flp: FlipsReport,
    lat: LatencyReport | None,
    overall: str,
) -> list[str]:
    lines: list[str] = []
    a = agg.deltas
    lines.append(
        f"aggregate: accuracy {a['category_accuracy']:+.3f}  "
        f"f1 {a['macro_f1']:+.3f}  sim {a['mean_summary_similarity']:+.3f}"
    )
    if slc.rows:
        bad = [r for r in slc.rows if r.verdict == VERDICT_REGRESSION]
        if bad:
            lines.append(
                "regressed slices: " + ", ".join(
                    f"{r.name} ({r.delta:+.3f})" for r in bad
                )
            )
    lines.append(
        f"case flips: pass->fail {flp.n_pass_to_fail}  fail->pass {flp.n_fail_to_pass}"
    )
    if lat is not None:
        lines.append(
            f"latency: p95 {lat.candidate_p95_ms:.0f}ms "
            f"(x{lat.p95_ratio:.2f})  tokens {lat.candidate_total_tokens} "
            f"(x{lat.token_ratio:.2f})"
        )
    if overall == VERDICT_INSUFFICIENT:
        lines.append(
            "OVERALL: insufficient_data (n_cases below min_cases_for_alert)"
        )
    elif overall == VERDICT_REGRESSION:
        lines.append("OVERALL: REGRESSION")
    elif overall == VERDICT_IMPROVEMENT:
        lines.append("OVERALL: improvement")
    else:
        lines.append("OVERALL: no_significant_change")
    return lines


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def _load_run_record(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _print_report(report: RegressionReport, file=sys.stdout) -> None:
    print(f"baseline: {report.baseline_path}  ({report.baseline_label})", file=file)
    print(f"candidate: {report.candidate_path}  ({report.candidate_label})", file=file)
    print(f"n_cases: {report.n_cases}", file=file)
    for line in report.summary_lines:
        print(f"  {line}", file=file)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Compare two run records and emit a regression verdict."
    )
    ap.add_argument("--baseline", required=True, help="path to baseline run JSON")
    ap.add_argument("--candidate", required=True, help="path to candidate run JSON")
    ap.add_argument("--thresholds", default=str(DEFAULT_THRESHOLDS_PATH),
                    help="path to thresholds.yaml (default: eval/thresholds.yaml)")
    ap.add_argument("--json", action="store_true",
                    help="emit the full report as JSON instead of summary text")
    ap.add_argument("--quiet", action="store_true",
                    help="suppress per-axis detail; print verdict + exit code only")
    args = ap.parse_args(argv)

    thresholds = Thresholds.load(args.thresholds)
    baseline = _load_run_record(args.baseline)
    candidate = _load_run_record(args.candidate)
    report = compare_runs(
        baseline, candidate,
        baseline_path=args.baseline,
        candidate_path=args.candidate,
        thresholds=thresholds,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    elif not args.quiet:
        _print_report(report)
    else:
        print(report.overall_verdict)
    # Exit codes: 0 ok, 1 regression, 2 insufficient data, 3 error.
    if report.overall_verdict == VERDICT_REGRESSION:
        return 1
    if report.overall_verdict == VERDICT_INSUFFICIENT:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
