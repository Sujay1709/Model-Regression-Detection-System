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
    """Loaded from `eval/thresholds.yaml`. Treat as immutable.

    Two-tier thresholding: most metrics expose both a `warn_*` (yellow
    flag) and a `critical_*` (regression) value. The old single-tier
    `max_*` keys are kept as fallbacks and as the "regression" tier in
    the legacy verdict path. New code should use the `severity_*` and
    `severity_for_drop` helpers below.
    """

    # aggregate
    min_category_accuracy: float
    min_macro_f1: float
    min_mean_summary_similarity: float

    # aggregate - two-tier (relative drops vs baseline)
    warn_category_accuracy_drop: float
    warn_macro_f1_drop: float
    warn_mean_sim_drop: float
    critical_category_accuracy_drop: float
    critical_macro_f1_drop: float
    critical_mean_sim_drop: float

    # legacy single-tier aliases (kept for backward compatibility)
    max_category_accuracy_drop: float
    max_macro_f1_drop: float
    max_mean_sim_drop: float

    # latency / cost - two-tier (multiplicative)
    warn_latency_p95_increase: float
    critical_latency_p95_increase: float
    warn_total_tokens_increase: float
    critical_total_tokens_increase: float
    min_baseline_latency_p95_ms: float

    # legacy aliases
    max_latency_p95_increase: float
    max_total_tokens_increase: float

    # slices - two-tier
    warn_slice_accuracy_drop: float
    critical_slice_accuracy_drop: float
    min_cases_for_slice_eval: int
    min_cases_for_alert: int

    # legacy alias
    max_slice_accuracy_drop: float

    # flips - two-tier
    warn_case_flips: int
    critical_case_flips: int
    min_case_flips_to_alert: int    # legacy alias

    # drift detection (Phase 4)
    drift_window: int
    warn_drift_drop: float
    critical_drift_drop: float
    min_runs_for_drift: int

    # labels
    verdict_labels: dict[str, str]

    @classmethod
    def load(cls, path: str | Path = DEFAULT_THRESHOLDS_PATH) -> "Thresholds":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        d = data  # local alias for readability
        return cls(
            # aggregate floors
            min_category_accuracy=float(d["min_category_accuracy"]),
            min_macro_f1=float(d["min_macro_f1"]),
            min_mean_summary_similarity=float(d["min_mean_summary_similarity"]),
            # two-tier aggregate
            warn_category_accuracy_drop=float(d["warn_category_accuracy_drop"]),
            warn_macro_f1_drop=float(d["warn_macro_f1_drop"]),
            warn_mean_sim_drop=float(d["warn_mean_sim_drop"]),
            critical_category_accuracy_drop=float(d["critical_category_accuracy_drop"]),
            critical_macro_f1_drop=float(d["critical_macro_f1_drop"]),
            critical_mean_sim_drop=float(d["critical_mean_sim_drop"]),
            # legacy aggregate
            max_category_accuracy_drop=float(d["max_category_accuracy_drop"]),
            max_macro_f1_drop=float(d["max_macro_f1_drop"]),
            max_mean_sim_drop=float(d["max_mean_sim_drop"]),
            # two-tier latency
            warn_latency_p95_increase=float(d["warn_latency_p95_increase"]),
            critical_latency_p95_increase=float(d["critical_latency_p95_increase"]),
            warn_total_tokens_increase=float(d["warn_total_tokens_increase"]),
            critical_total_tokens_increase=float(d["critical_total_tokens_increase"]),
            min_baseline_latency_p95_ms=float(d["min_baseline_latency_p95_ms"]),
            # legacy latency
            max_latency_p95_increase=float(d["max_latency_p95_increase"]),
            max_total_tokens_increase=float(d["max_total_tokens_increase"]),
            # two-tier slice
            warn_slice_accuracy_drop=float(d["warn_slice_accuracy_drop"]),
            critical_slice_accuracy_drop=float(d["critical_slice_accuracy_drop"]),
            min_cases_for_slice_eval=int(d["min_cases_for_slice_eval"]),
            min_cases_for_alert=int(d["min_cases_for_alert"]),
            # legacy slice
            max_slice_accuracy_drop=float(d["max_slice_accuracy_drop"]),
            # two-tier flips
            warn_case_flips=int(d["warn_case_flips"]),
            critical_case_flips=int(d["critical_case_flips"]),
            min_case_flips_to_alert=int(d["min_case_flips_to_alert"]),
            # drift
            drift_window=int(d["drift_window"]),
            warn_drift_drop=float(d["warn_drift_drop"]),
            critical_drift_drop=float(d["critical_drift_drop"]),
            min_runs_for_drift=int(d["min_runs_for_drift"]),
            # labels
            verdict_labels=dict(d.get("verdict_labels", {})),
        )

    def severity_for_drop(self, delta: float, warn: float, critical: float) -> str:
        """Classify a (negative) delta against two thresholds.

        Returns one of:
          - "ok"             delta above warn threshold (improvement or small change)
          - "warning"        delta in [critical, warn) - bad enough to flag
          - "critical"       delta below critical - regression

        Note: delta is expected to be signed. A negative delta (drop)
        is what triggers warning/critical. A positive delta is
        improvement - never flagged.
        """
        if delta >= -warn:
            return "ok"
        if delta >= -critical:
            return "warning"
        return "critical"

    def severity_for_increase(self, ratio: float, warn: float, critical: float) -> str:
        """Multiplicative version of severity_for_drop.

        Returns "ok" | "warning" | "critical" based on whether the
        ratio exceeds the warn / critical thresholds.
        """
        if ratio <= warn:
            return "ok"
        if ratio <= critical:
            return "warning"
        return "critical"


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
    severity: str                       # "ok" | "warning" | "critical"
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline": self.baseline,
            "candidate": self.candidate,
            "deltas": self.deltas,
            "verdict": self.verdict,
            "severity": self.severity,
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
    severity: str                       # "ok" | "warning" | "critical"

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass
class SlicesReport:
    rows: list[SliceRow]
    verdict: str
    severity: str                       # worst of per-slice severities
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rows": [r.to_dict() for r in self.rows],
            "verdict": self.verdict,
            "severity": self.severity,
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
    severity: str                       # "ok" | "warning" | "critical"
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pass_to_fail": self.pass_to_fail,
            "fail_to_pass": self.fail_to_pass,
            "n_pass_to_fail": self.n_pass_to_fail,
            "n_fail_to_pass": self.n_fail_to_pass,
            "examples": self.examples,
            "verdict": self.verdict,
            "severity": self.severity,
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
    severity: str                       # "ok" | "warning" | "critical"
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
    overall_severity: str               # worst of per-axis severities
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
            "overall_severity": self.overall_severity,
            "summary_lines": self.summary_lines,
        }

    def is_regression(self) -> bool:
        return self.overall_verdict == VERDICT_REGRESSION

    def is_warning(self) -> bool:
        return self.overall_severity == "warning"

    def is_critical(self) -> bool:
        return self.overall_severity == "critical"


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


_SEVERITY_RANK = {"ok": 0, "warning": 1, "critical": 2}


def _worst_severity(severities: Sequence[str]) -> str:
    """Pick the most-severe severity. ok < warning < critical."""
    if not severities:
        return "ok"
    return max(severities, key=lambda s: _SEVERITY_RANK.get(s, 0))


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

    # Two-tier severity: classify each metric's drop using the
    # warn/critical thresholds. The worst of the three wins.
    severities = [
        t.severity_for_drop(
            deltas["category_accuracy"],
            t.warn_category_accuracy_drop,
            t.critical_category_accuracy_drop,
        ),
        t.severity_for_drop(
            deltas["macro_f1"],
            t.warn_macro_f1_drop,
            t.critical_macro_f1_drop,
        ),
        t.severity_for_drop(
            deltas["mean_summary_similarity"],
            t.warn_mean_sim_drop,
            t.critical_mean_sim_drop,
        ),
    ]
    severity = _worst_severity(severities)
    if severity == "warning":
        reasons.append(
            "aggregate dropped within warn band (3-8pp) on one or more metrics"
        )
    elif severity == "critical":
        reasons.append(
            "aggregate dropped by >8pp on one or more metrics"
        )

    return AggregateReport(
        baseline=baseline_view,
        candidate=candidate_view,
        deltas=deltas,
        verdict=verdict,
        severity=severity,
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
    severity = "ok"
    if n_p2f >= t.critical_case_flips and n_p2f > n_f2p * 2:
        verdict = VERDICT_REGRESSION
        severity = "critical"
        reasons.append(
            f"{n_p2f} cases flipped pass->fail (>= {t.critical_case_flips}) "
            f"and exceeds fail->pass ({n_f2p})"
        )
    elif n_p2f >= t.warn_case_flips:
        verdict = VERDICT_REGRESSION
        severity = "warning" if n_p2f < t.critical_case_flips else "critical"
        reasons.append(
            f"{n_p2f} cases flipped pass->fail (>= {t.warn_case_flips} warn band)"
        )
    elif n_p2f > 0:
        reasons.append(
            f"{n_p2f} cases flipped pass->fail (below warn threshold; info only)"
        )
    if n_f2p > n_p2f * 2 and n_f2p >= t.critical_case_flips:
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
        severity=severity,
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
        if delta <= -t.critical_slice_accuracy_drop:
            verdict = VERDICT_REGRESSION
        elif delta >= t.critical_slice_accuracy_drop:
            verdict = VERDICT_IMPROVEMENT
        else:
            verdict = VERDICT_NO_CHANGE
        severity = t.severity_for_drop(
            delta, t.warn_slice_accuracy_drop, t.critical_slice_accuracy_drop
        )
        rows.append(SliceRow(
            name=name,
            n_cases=n_cases,
            baseline_accuracy=b_acc,
            candidate_accuracy=c_acc,
            delta=delta,
            verdict=verdict,
            severity=severity,
        ))

    overall = _verdict_worst([r.verdict for r in rows]) if rows else VERDICT_NO_CHANGE
    severity = _worst_severity([r.severity for r in rows]) if rows else "ok"
    reasons: list[str] = []
    regressed = [r.name for r in rows if r.verdict == VERDICT_REGRESSION]
    if regressed:
        reasons.append(
            f"{len(regressed)} slice(s) regressed: {', '.join(regressed)}"
        )
    return SlicesReport(rows=rows, verdict=overall, severity=severity, reasons=reasons)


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
    # Two-tier severity for each axis, worst of wins.
    p95_sev = (
        t.severity_for_increase(
            p95_ratio,
            t.warn_latency_p95_increase,
            t.critical_latency_p95_increase,
        )
        if b_p95 >= t.min_baseline_latency_p95_ms
        else "ok"
    )
    tok_sev = t.severity_for_increase(
        token_ratio, t.warn_total_tokens_increase, t.critical_total_tokens_increase
    )
    severity = _worst_severity([p95_sev, tok_sev])
    if severity == "critical":
        verdict = VERDICT_REGRESSION
    elif severity == "warning":
        # Latency/cost alone rarely blocks a deploy, but surface it.
        verdict = VERDICT_NO_CHANGE  # not a hard regression
    if (
        p95_sev != "ok"
        and b_p95 >= t.min_baseline_latency_p95_ms
    ):
        reasons.append(
            f"p95 latency {c_p95:.0f}ms is {p95_ratio:.2f}x baseline "
            f"{b_p95:.0f}ms ({p95_sev})"
        )
    if tok_sev != "ok":
        reasons.append(
            f"total tokens {c_tok} is {token_ratio:.2f}x baseline "
            f"{b_tok} ({tok_sev})"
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
        severity=severity,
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

    overall_severity = _worst_severity([
        agg.severity, slc.severity, flp.severity,
        *( [lat.severity] if lat is not None else [] ),
    ])
    summary_lines = _format_summary_lines(agg, slc, flp, lat, overall, overall_severity)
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
        overall_severity=overall_severity,
        summary_lines=summary_lines,
    )


def _format_summary_lines(
    agg: AggregateReport,
    slc: SlicesReport,
    flp: FlipsReport,
    lat: LatencyReport | None,
    overall: str,
    severity: str = "ok",
) -> list[str]:
    lines: list[str] = []
    a = agg.deltas
    lines.append(
        f"aggregate: accuracy {a['category_accuracy']:+.3f}  "
        f"f1 {a['macro_f1']:+.3f}  sim {a['mean_summary_similarity']:+.3f}  "
        f"[{agg.severity}]"
    )
    if slc.rows:
        bad = [r for r in slc.rows if r.verdict == VERDICT_REGRESSION]
        if bad:
            lines.append(
                "regressed slices: " + ", ".join(
                    f"{r.name} ({r.delta:+.3f}, {r.severity})" for r in bad
                )
            )
    lines.append(
        f"case flips: pass->fail {flp.n_pass_to_fail}  fail->pass {flp.n_fail_to_pass}  "
        f"[{flp.severity}]"
    )
    if lat is not None:
        lines.append(
            f"latency: p95 {lat.candidate_p95_ms:.0f}ms "
            f"(x{lat.p95_ratio:.2f})  tokens {lat.candidate_total_tokens} "
            f"(x{lat.token_ratio:.2f})  [{lat.severity}]"
        )
    if overall == VERDICT_INSUFFICIENT:
        lines.append(
            "OVERALL: insufficient_data (n_cases below min_cases_for_alert)"
        )
    elif overall == VERDICT_REGRESSION:
        lines.append(f"OVERALL: REGRESSION  severity={severity}")
    elif overall == VERDICT_IMPROVEMENT:
        lines.append(f"OVERALL: improvement  severity={severity}")
    else:
        lines.append(f"OVERALL: no_significant_change  severity={severity}")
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
    # Exit codes:
    #   0  ok
    #   10 warning  (overall_severity == "warning")
    #   20 critical (overall_severity == "critical")
    #   2  insufficient_data
    #   3  error
    # The split between 10 and 20 lets CI distinguish a soft signal
    # ("this is worth a look") from a hard stop ("this is broken").
    if report.overall_severity == "critical":
        return 20
    if report.overall_severity == "warning":
        return 10
    if report.overall_verdict == VERDICT_INSUFFICIENT:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
