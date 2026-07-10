"""Hand-crafted run-record fixtures for testing the regression detector.

These are *not* real LLM outputs. They are minimal dicts shaped like what
`eval/runner.py` writes to disk, with category labels, similarities, and
latency values chosen so the math is auditable by reading the numbers.

Each `make_*` function returns a (baseline, candidate) pair that exercises
one specific behavior of the detector. Tests then assert the verdict and
the deltas.

Shape reference (see eval/runner.py):
    record = {
        "run_timestamp": "...",
        "prompt_version": "v1",
        "model": "gpt-4o-mini",
        "dataset_version": "0.1.0",
        "n_cases": 10,
        "aggregate": {
            "category_accuracy": 0.8,
            "macro_f1": 0.75,
            "mean_summary_similarity": 0.7,
            "passed_ids": [...],
            "failed_ids": [...],
            "pass_threshold": 0.75,
            "n_errors": 0,
        },
        "per_class": {...},
        "confusion": {...},
        "slices": {
            "difficulty:easy": {"n_cases": 4, "category_accuracy": 1.0,
                                "mean_summary_similarity": 0.8},
            ...
        },
        "rows": [
            {
                "id": "CASE-0001",
                "expected_category": "billing",
                "predicted_category": "billing",
                "ideal_summary": "...",
                "generated_summary": "...",
                "difficulty": "easy",
                "tags": [],
                "error": None,
                "summary_similarity": 0.82,
                "latency_ms": 800,
                "prompt_tokens": 200,
                "completion_tokens": 30,
                "total_tokens": 230,
                "passed": True,
            },
            ...
        ],
    }
"""
from __future__ import annotations

from typing import Any

# Helper: build a row. Keep keyword-only fields explicit.
def _row(
    cid: str,
    expected: str,
    predicted: str | None,
    *,
    difficulty: str = "easy",
    tags: list[str] | None = None,
    sim: float = 0.85,
    latency_ms: float | None = 800.0,
    error: str | None = None,
    generated: str = "ok",
    prompt_version: str = "v1",
    model: str = "test-model",
    pass_threshold: float = 0.75,
) -> dict[str, Any]:
    tags = tags or []
    passed = (
        error is None
        and predicted == expected
        and sim >= pass_threshold
    )
    return {
        "id": cid,
        "expected_category": expected,
        "predicted_category": predicted,
        "ideal_summary": f"ideal {cid}",
        "generated_summary": generated if error is None else "",
        "difficulty": difficulty,
        "tags": tags,
        "error": error,
        "summary_similarity": sim if error is None else 0.0,
        "latency_ms": latency_ms if latency_ms is not None else 0.0,
        "prompt_tokens": 200,
        "completion_tokens": 30,
        "total_tokens": 230,
        "passed": passed,
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "category_accuracy": 0.0, "macro_f1": 0.0,
            "mean_summary_similarity": 0.0,
            "passed_ids": [], "failed_ids": [],
            "pass_threshold": 0.75, "n_errors": 0,
        }
    n = len(rows)
    n_correct = sum(1 for r in rows if r["predicted_category"] == r["expected_category"])
    n_errors = sum(1 for r in rows if r.get("error"))
    mean_sim = sum(r["summary_similarity"] for r in rows) / n
    passed_ids = sorted(r["id"] for r in rows if r["passed"])
    failed_ids = sorted(r["id"] for r in rows if not r["passed"])
    return {
        "category_accuracy": n_correct / n,
        "macro_f1": n_correct / n,    # fixture: equal to accuracy by construction
        "mean_summary_similarity": mean_sim,
        "passed_ids": passed_ids,
        "failed_ids": failed_ids,
        "pass_threshold": 0.75,
        "n_errors": n_errors,
    }


def _slices(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    by_diff: dict[str, list[dict[str, Any]]] = {}
    by_tag: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_diff.setdefault(r["difficulty"], []).append(r)
        for t in r["tags"]:
            by_tag.setdefault(t, []).append(r)
    for d, rs in by_diff.items():
        n = len(rs)
        acc = sum(1 for r in rs if r["predicted_category"] == r["expected_category"]) / n
        ms = sum(r["summary_similarity"] for r in rs) / n
        out[f"difficulty:{d}"] = {
            "n_cases": n, "category_accuracy": acc, "mean_summary_similarity": ms,
        }
    for t, rs in by_tag.items():
        n = len(rs)
        acc = sum(1 for r in rs if r["predicted_category"] == r["expected_category"]) / n
        ms = sum(r["summary_similarity"] for r in rs) / n
        out[f"tag:{t}"] = {
            "n_cases": n, "category_accuracy": acc, "mean_summary_similarity": ms,
        }
    return out


def make_run(rows: list[dict[str, Any]], *, label_prompt: str = "v1",
             label_model: str = "test-model", dataset_version: str = "0.1.0") -> dict[str, Any]:
    return {
        "run_timestamp": "2026-07-07T00:00:00+00:00",
        "prompt_version": label_prompt,
        "model": label_model,
        "dataset_version": dataset_version,
        "n_cases": len(rows),
        "aggregate": _aggregate(rows),
        "per_class": {},
        "confusion": {},
        "slices": _slices(rows),
        "rows": rows,
    }


# ------------------- fixture scenarios -------------------------------------

def identical_runs() -> tuple[dict[str, Any], dict[str, Any]]:
    """Two runs with exactly the same outputs. Detector must say no_change."""
    base = [
        _row("CASE-0001", "billing", "billing", difficulty="easy", sim=0.9),
        _row("CASE-0002", "billing", "billing", difficulty="easy", sim=0.8),
        _row("CASE-0003", "technical", "technical", difficulty="medium", sim=0.82),
        _row("CASE-0004", "account", "account", difficulty="medium", sim=0.78),
        _row("CASE-0005", "general", "general", difficulty="hard", sim=0.77, tags=["sarcasm"]),
        _row("CASE-0006", "billing", "billing", difficulty="medium", sim=0.9),
        _row("CASE-0007", "account", "account", difficulty="hard", sim=0.8),
        _row("CASE-0008", "technical", "technical", difficulty="hard", sim=0.85, tags=["typos"]),
    ]
    cand = [dict(r) for r in base]   # deep enough for our purposes
    return make_run(base, label_prompt="v1"), make_run(cand, label_prompt="v2")


def clean_regression() -> tuple[dict[str, Any], dict[str, Any]]:
    """Candidate flips 3 cases from pass to fail. Should flag regression on flips."""
    base_rows = [
        _row("CASE-0001", "billing", "billing", difficulty="easy", sim=0.9),
        _row("CASE-0002", "billing", "billing", difficulty="easy", sim=0.8),
        _row("CASE-0003", "technical", "technical", difficulty="medium", sim=0.82),
        _row("CASE-0004", "account", "account", difficulty="medium", sim=0.78),
        _row("CASE-0005", "general", "general", difficulty="hard", sim=0.77, tags=["sarcasm"]),
        _row("CASE-0006", "billing", "billing", difficulty="medium", sim=0.9),
        _row("CASE-0007", "account", "account", difficulty="hard", sim=0.8),
        _row("CASE-0008", "technical", "technical", difficulty="hard", sim=0.85, tags=["typos"]),
        _row("CASE-0009", "billing", "billing", difficulty="hard", sim=0.81),
        _row("CASE-0010", "general", "general", difficulty="medium", sim=0.79),
    ]
    # Candidate: same except 3 cases become wrong-category.
    cand_rows = [dict(r) for r in base_rows]
    cand_rows[0] = dict(cand_rows[0]); cand_rows[0]["predicted_category"] = "account"
    cand_rows[2] = dict(cand_rows[2]); cand_rows[2]["predicted_category"] = "account"
    cand_rows[4] = dict(cand_rows[4]); cand_rows[4]["predicted_category"] = "billing"
    # Recompute passed for the 3 changed rows.
    for r in cand_rows:
        r["passed"] = (
            r.get("error") is None
            and r["predicted_category"] == r["expected_category"]
            and r["summary_similarity"] >= 0.75
        )
    return make_run(base_rows, label_prompt="v1"), make_run(cand_rows, label_prompt="v2")


def slice_only_regression() -> tuple[dict[str, Any], dict[str, Any]]:
    """Overall accuracy unchanged, but tag:sarcasm collapses from 1.0 to 0.0.

    The aggregate detector must say no_change; the slices detector must
    say regression. Worst-of => regression.
    """
    base = [
        _row(f"CASE-{i:04d}", "billing", "billing", difficulty="easy", sim=0.9)
        for i in range(1, 7)
    ] + [
        _row("CASE-0007", "general", "general", difficulty="hard", sim=0.8, tags=["sarcasm"]),
        _row("CASE-0008", "general", "general", difficulty="hard", sim=0.82, tags=["sarcasm"]),
        _row("CASE-0009", "general", "general", difficulty="hard", sim=0.81, tags=["sarcasm"]),
    ]
    cand = [dict(r) for r in base]
    # Candidate: sarcasm cases now all misroute to billing. Easy cases unchanged.
    for r in cand:
        if "sarcasm" in r["tags"]:
            r["predicted_category"] = "billing"
    for r in cand:
        r["passed"] = (
            r.get("error") is None
            and r["predicted_category"] == r["expected_category"]
            and r["summary_similarity"] >= 0.75
        )
    return make_run(base, label_prompt="v1"), make_run(cand, label_prompt="v2")


def latency_regression() -> tuple[dict[str, Any], dict[str, Any]]:
    """Accuracy identical, but p95 latency ~2.1x. Should flag critical.

    The detector's critical latency threshold is 2.0x; 2.1x is just
    over the line so the test exercises the critical path rather than
    the boundary. (2.0x exactly is a "warning" in the current
    `severity_for_increase` implementation, which uses strict >.)
    """
    base = [
        _row(f"CASE-{i:04d}", "billing", "billing", difficulty="easy", sim=0.9,
             latency_ms=800 + i) for i in range(1, 11)
    ]
    cand = [dict(r) for r in base]
    for r in cand:
        r["latency_ms"] = r["latency_ms"] * 2.1
    return make_run(base, label_prompt="v1"), make_run(cand, label_prompt="v2")


def clean_improvement() -> tuple[dict[str, Any], dict[str, Any]]:
    """Candidate fixes 3 cases. Flip asymmetry should drive improvement."""
    base_rows = [
        _row("CASE-0001", "billing", "account", difficulty="easy", sim=0.7),  # wrong
        _row("CASE-0002", "billing", "account", difficulty="easy", sim=0.65), # wrong
        _row("CASE-0003", "billing", "account", difficulty="easy", sim=0.6),  # wrong
        _row("CASE-0004", "billing", "billing", difficulty="easy", sim=0.9),
        _row("CASE-0005", "billing", "billing", difficulty="easy", sim=0.9),
        _row("CASE-0006", "billing", "billing", difficulty="easy", sim=0.9),
    ]
    cand = [dict(r) for r in base_rows]
    for i in (0, 1, 2):
        cand[i] = dict(cand[i])
        cand[i]["predicted_category"] = "billing"
        cand[i]["summary_similarity"] = 0.9
    for r in cand:
        r["passed"] = (
            r.get("error") is None
            and r["predicted_category"] == r["expected_category"]
            and r["summary_similarity"] >= 0.75
        )
    return make_run(base_rows, label_prompt="v1"), make_run(cand, label_prompt="v2")


def tiny_dataset() -> tuple[dict[str, Any], dict[str, Any]]:
    """Only 3 cases. Detector must return insufficient_data."""
    base = [
        _row("CASE-0001", "billing", "billing", difficulty="easy", sim=0.9),
        _row("CASE-0002", "billing", "account", difficulty="easy", sim=0.9),  # wrong
        _row("CASE-0003", "billing", "billing", difficulty="easy", sim=0.9),
    ]
    cand = [dict(r) for r in base]
    for r in cand:
        r["passed"] = (
            r.get("error") is None
            and r["predicted_category"] == r["expected_category"]
            and r["summary_similarity"] >= 0.75
        )
    return make_run(base, label_prompt="v1"), make_run(cand, label_prompt="v2")


def aggregate_below_floor() -> tuple[dict[str, Any], dict[str, Any]]:
    """Aggregate accuracy drops from 0.85 to 0.40 (below the hard floor)."""
    base = [
        _row(f"CASE-{i:04d}", "billing", "billing", difficulty="easy", sim=0.9)
        for i in range(1, 11)
    ]  # 10/10 correct
    cand = [dict(r) for r in base]
    # 6 of 10 wrong -> accuracy 0.40, well below the 0.80 floor.
    for i in range(0, 6):
        cand[i] = dict(cand[i])
        cand[i]["predicted_category"] = "general"
    for r in cand:
        r["passed"] = (
            r.get("error") is None
            and r["predicted_category"] == r["expected_category"]
            and r["summary_similarity"] >= 0.75
        )
    return make_run(base, label_prompt="v1"), make_run(cand, label_prompt="v2")


def missing_latency() -> tuple[dict[str, Any], dict[str, Any]]:
    """One of the runs has no latency data. Latency axis must be skipped."""
    base = [
        _row(f"CASE-{i:04d}", "billing", "billing", difficulty="easy", sim=0.9,
             latency_ms=800 + i) for i in range(1, 11)
    ]
    cand = [dict(r) for r in base]
    for r in cand:
        r["latency_ms"] = 0.0  # pretend the new code path doesn't time calls
    return make_run(base, label_prompt="v1"), make_run(cand, label_prompt="v2")
