"""Typed functions exposed to the chatbot.

Each function takes primitive arguments, returns a dict, and never
raises on missing data (returns an empty dict or a "not found"
key instead). The LLM layer is responsible for turning the dict
into a sentence; this layer's only job is to return ground truth.

The function signatures are deliberately small. A 5-argument
function would be hard for the LLM to fill correctly, so we cap at
2 arguments per function. The bounded surface also makes the
chatbot auditable: every question maps to at most one function
call, and the answer is the function's return value.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

from dashboard import data_loader  # reuse the dashboard's loader
from eval.regression import Thresholds, compare_runs  # noqa: E402


# ----------------- run queries --------------------------------------------

def get_latest_run() -> dict[str, Any]:
    runs = data_loader.list_runs()
    if not runs:
        return {"found": False, "answer": "No run records yet."}
    r = runs[-1]
    return {
        "found": True,
        "answer": _format_run_summary(r),
        "run": {
            "timestamp": r.run_timestamp,
            "label": r.label,
            "accuracy": r.accuracy,
            "macro_f1": r.macro_f1,
            "summary_sim": r.summary_sim,
            "passed": r.n_passed,
            "total": r.n_cases,
            "errors": r.n_errors,
        },
    }


def get_run_summary(prompt_version: str = "v3") -> dict[str, Any]:
    runs = data_loader.list_runs()
    matches = [r for r in runs if r.prompt_version == prompt_version]
    if not matches:
        return {
            "found": False,
            "answer": f"No run record found for prompt version {prompt_version!r}.",
        }
    r = matches[-1]
    return {
        "found": True,
        "answer": _format_run_summary(r),
        "run": {"timestamp": r.run_timestamp, "label": r.label,
                "accuracy": r.accuracy, "macro_f1": r.macro_f1,
                "summary_sim": r.summary_sim,
                "passed": r.n_passed, "total": r.n_cases},
    }


def list_runs(limit: int = 5) -> dict[str, Any]:
    runs = data_loader.list_runs()
    if not runs:
        return {"answer": "No run records yet.", "runs": []}
    tail = runs[-limit:]
    lines = [
        f"{r.run_timestamp[:19]} {r.label}: acc={r.accuracy*100:.1f}% "
        f"f1={r.macro_f1*100:.1f}% ({r.n_passed}/{r.n_cases} passed)"
        for r in tail
    ]
    return {
        "answer": "Latest runs:\n" + "\n".join(lines),
        "runs": [
            {"timestamp": r.run_timestamp, "label": r.label,
             "accuracy": r.accuracy, "passed": r.n_passed,
             "total": r.n_cases}
            for r in tail
        ],
    }


# ----------------- diff / flip queries ------------------------------------

def compare_two_runs(baseline_label: str = "v1",
                     candidate_label: str = "v3") -> dict[str, Any]:
    runs = data_loader.list_runs()
    b = _find_run(runs, baseline_label)
    c = _find_run(runs, candidate_label)
    if b is None or c is None:
        return {"answer": "Could not find one of the requested runs."}
    report = compare_runs(
        data_loader.get_run(b.path),
        data_loader.get_run(c.path),
        baseline_path=str(b.path),
        candidate_path=str(c.path),
        thresholds=Thresholds.load(),
    )
    return {
        "answer": _format_diff_summary(b.label, c.label, report),
        "diff": report.to_dict(),
    }


def list_regressed_cases(baseline_label: str = "v1",
                         candidate_label: str = "v3") -> dict[str, Any]:
    runs = data_loader.list_runs()
    b = _find_run(runs, baseline_label)
    c = _find_run(runs, candidate_label)
    if b is None or c is None:
        return {"answer": "Could not find one of the requested runs."}
    report = compare_runs(
        data_loader.get_run(b.path),
        data_loader.get_run(c.path),
        baseline_path=str(b.path),
        candidate_path=str(c.path),
        thresholds=Thresholds.load(),
    )
    flips = report.flips.pass_to_fail
    if not flips:
        return {
            "answer": f"No pass\u2192fail flips from {b.label} to {c.label}.",
            "ids": [],
        }
    return {
        "answer": f"{len(flips)} pass\u2192fail flip(s) from {b.label} to {c.label}: "
                  + ", ".join(flips),
        "ids": flips,
    }


# ----------------- case queries --------------------------------------------

def explain_case_failure(case_id: str) -> dict[str, Any]:
    """Explain why a specific case passed or failed in the latest run.

    Returns the case definition, the latest run's row, and the
    verdict (pass/fail/error). If the case isn't in the dataset,
    returns a not-found message.
    """
    cases = {c["id"]: c for c in data_loader.list_dataset()}
    if case_id not in cases:
        return {
            "answer": f"Case {case_id!r} not in the golden dataset.",
            "found": False,
        }
    case_def = cases[case_id]
    runs = data_loader.list_runs()
    if not runs:
        return {"answer": "No run records yet.", "found": True}
    latest = runs[-1]
    full = data_loader.get_run(latest.path)
    row = next((r for r in full.get("rows", []) if r["id"] == case_id), None)
    if row is None:
        return {
            "answer": f"Case {case_id!r} not in the latest run record.",
            "found": True,
            "case": case_def,
        }
    parts = [
        f"Case {case_id} ({case_def['expected_category']}, "
        f"{case_def['expected_difficulty']}, "
        f"tags: {', '.join(case_def['edge_case_tags'])}).",
        f"Latest run ({latest.label}): predicted {row.get('predicted_category')!r}, "
        f"summary similarity {row.get('summary_similarity', 0.0):.3f}.",
    ]
    if row.get("error"):
        parts.append(f"Error: {row['error']}")
    if row.get("predicted_category") == case_def["expected_category"]:
        parts.append("Verdict: PASS.")
    else:
        parts.append(
            f"Verdict: FAIL (expected {case_def['expected_category']!r}, "
            f"got {row.get('predicted_category')!r})."
        )
    return {
        "answer": " ".join(parts),
        "found": True,
        "case": case_def,
        "row": row,
    }


def get_dataset_case(case_id: str) -> dict[str, Any]:
    cases = {c["id"]: c for c in data_loader.list_dataset()}
    if case_id not in cases:
        return {"answer": f"Case {case_id!r} not found."}
    c = cases[case_id]
    return {
        "answer": (
            f"Case {case_id}: expected {c['expected_category']} "
            f"({c['expected_difficulty']}, "
            f"tags: {', '.join(c['edge_case_tags'])}).\n"
            f"Input: {c['input']}\n"
            f"Ideal summary: {c['ideal_summary']}\n"
            f"Notes: {c['notes']}"
        ),
        "case": c,
    }


# ----------------- drift --------------------------------------------------

def get_drift_status() -> dict[str, Any]:
    from eval.drift import detect_drift, Thresholds as _T
    d = detect_drift(thresholds=_T.load())
    return {
        "answer": _format_drift_summary(d),
        "drift": d.to_dict(),
    }


# ----------------- helpers ------------------------------------------------

def _find_run(runs, label: str):
    """Find a run record by prompt version. Falls back to substring
    match in case the user said "v3" and the file is "CANDIDATE_v3"."""
    for r in runs:
        if r.prompt_version == label:
            return r
    for r in runs:
        if label in r.label:
            return r
    return None


def _format_run_summary(r) -> str:
    return (
        f"Latest run: {r.label} at {r.run_timestamp[:19]}. "
        f"Accuracy {r.accuracy*100:.1f}%, macro F1 {r.macro_f1*100:.1f}%, "
        f"summary similarity {r.summary_sim*100:.1f}%. "
        f"{r.n_passed}/{r.n_cases} passed, {r.n_errors} errors."
    )


def _format_diff_summary(b_label: str, c_label: str, report) -> str:
    a = report.aggregate
    deltas = a.deltas
    flips = report.flips
    return (
        f"{b_label} \u2192 {c_label}: verdict={report.overall_verdict} "
        f"severity={report.overall_severity}. "
        f"Accuracy {deltas['category_accuracy']*100:+.1f}pp, "
        f"F1 {deltas['macro_f1']*100:+.1f}pp, "
        f"sim {deltas['mean_summary_similarity']*100:+.1f}pp. "
        f"{flips.n_pass_to_fail} pass\u2192fail, "
        f"{flips.n_fail_to_pass} fail\u2192pass."
    )


def _format_drift_summary(d) -> str:
    return (
        f"Drift: severity={d.severity}, "
        f"window {d.actual_window}/{d.window_size}, "
        f"rolling avg {d.rolling_accuracy:.3f}, "
        f"delta {d.rolling_delta:+.3f}."
    )


# ----------------- registry -----------------------------------------------

# Function name -> (callable, description, arg_schema)
TOOL_REGISTRY: dict[str, tuple] = {
    "get_latest_run": (
        get_latest_run, "Return the most recent run record's summary.", {},
    ),
    "get_run_summary": (
        get_run_summary, "Return the latest run for a given prompt version.",
        {"prompt_version": "str (e.g. 'v1', 'v2', 'v3')"},
    ),
    "list_runs": (
        list_runs, "List the N most recent runs with their headline numbers.",
        {"limit": "int (default 5)"},
    ),
    "compare_two_runs": (
        compare_two_runs,
        "Diff two runs by prompt version. Default: v1 baseline vs v3.",
        {"baseline_label": "str (default 'v1')",
         "candidate_label": "str (default 'v3')"},
    ),
    "list_regressed_cases": (
        list_regressed_cases,
        "List the case IDs that flipped pass\u2192fail between two runs.",
        {"baseline_label": "str (default 'v1')",
         "candidate_label": "str (default 'v3')"},
    ),
    "explain_case_failure": (
        explain_case_failure,
        "Explain why a specific case passed or failed in the latest run.",
        {"case_id": "str (e.g. 'CASE-0056')"},
    ),
    "get_drift_status": (
        get_drift_status, "Return the current rolling-N-run drift signal.", {},
    ),
    "get_dataset_case": (
        get_dataset_case,
        "Return the golden-dataset definition for a case (input, expected label, notes).",
        {"case_id": "str (e.g. 'CASE-0056')"},
    ),
}
