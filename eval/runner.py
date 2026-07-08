"""Eval runner — SKELETON.

Executes one prompt-version + model against the golden dataset and writes a
timestamped run record. That record is the substrate your regression detector
(next phase) will diff against a baseline run.

Fill in the marked steps. The ordering matters — read the comments top to
bottom before writing anything.

Usage:
    python -m eval.runner --prompt v2 --model gpt-4o-mini
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from classifier import load_prompt, classify_email          # Phase 1 feature
from data.dataset import load_dataset                        # Phase 2 loader
from eval.similarity import summary_similarity               # embedding primitive
from eval.metrics import compute_category_metrics            # your filled-in metrics

RUNS_DIR = PROJECT_ROOT / "runs"
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "golden_dataset_v0.1.0.json"
PASS_THRESHOLD = 0.75


def run_eval(prompt_version: str, model: str, dataset_path: str) -> dict:
    """Run the full eval and return the run record (also written to disk)."""

    # 1. LOAD INPUTS
    prompt = load_prompt(prompt_version)
    dataset = load_dataset(dataset_path)
    # 2. CLASSIFY EVERY CASE
    n_cases = len(dataset.cases)
    print(f"Classifying {n_cases} cases with prompt={prompt_version} model={model}...")
    rows = []
    t0 = time.monotonic()
    for i, case in enumerate(dataset.cases, start=1):
        try:
            result = classify_email(case.input, prompt, model=model)
            predicted = result.category
            generated = result.summary
            latency_ms = float(result.latency_ms)
            prompt_tokens = int(result.prompt_tokens)
            completion_tokens = int(result.completion_tokens)
            total_tokens = int(result.total_tokens)
            error = None
        except Exception as exc:
            # One bad response shouldn't kill a 60-case run. Record the failure
            # on the row and keep going; surface it in the summary later.
            predicted = None
            generated = ""
            latency_ms = 0.0
            prompt_tokens = 0
            completion_tokens = 0
            total_tokens = 0
            error = str(exc)

        rows.append({
            "id": case.id,
            # Keep the original input on the row. Without it, post-hoc
            # diagnostics (e.g. "which case flipped pass->fail?") require
            # re-loading the dataset by id. Cheaper to just record it.
            "input":              case.input,
            "expected_category":  case.expected_category,
            "predicted_category": predicted,
            "ideal_summary":      case.ideal_summary,
            "generated_summary":  generated,
            "difficulty":         case.expected_difficulty,
            "tags":               list(case.edge_case_tags),
            "error":              error,
            # Phase 3 provenance for the regression detector.
            "latency_ms":         latency_ms,
            "prompt_tokens":      prompt_tokens,
            "completion_tokens":  completion_tokens,
            "total_tokens":       total_tokens,
        })
        # Per-case progress line. Flush so it shows up immediately under
        # stdout; without flush=True, line-buffered stdout (a TTY default)
        # would still buffer when the script is piped, which is the case
        # in some CI runners. Print every case at small scale; at 1000+
        # cases you'd switch to a modulo.
        # OK iff classification succeeded AND prediction matches expected.
        # We can do this here because the per-case pass flag is computed
        # later (after similarity is scored). This is a quick "did the
        # model at least route to the right category" check for the
        # progress line; it does not affect the run record's `passed` flag.
        if error is None and predicted is not None and predicted == case.expected_category:
            status = "OK"
        else:
            status = "ERR"
        print(
            f"  [{i:>{len(str(n_cases))}}/{n_cases}] {case.id}  "
            f"expected={case.expected_category}  predicted={predicted!s:9s}  "
            f"sim=---  {status}  ({latency_ms:6.0f}ms)",
            flush=True,
        )


    if rows:
    # Only embed rows with actual content. Empty strings (from failed
    # classifications) make Gemini reject the whole batch.
        scorable = [r for r in rows if r["generated_summary"].strip()]
        if scorable:
            gen_texts = [r["generated_summary"] for r in scorable]
            ide_texts = [r["ideal_summary"]     for r in scorable]
            sims = summary_similarity(gen_texts, ide_texts)
            for r, s in zip(scorable, sims):
                r["summary_similarity"] = float(s)
        for r in rows:
            r.setdefault("summary_similarity", 0.0)  # failed rows score 0
        # Per-row pass flag. The regression detector consumes this directly
        # so flip counts are computed from the same definition the runner
        # uses (PASS_THRESHOLD), not a re-derivation.
        for r in rows:
            r["passed"] = bool(
                r.get("error") is None
                and r["predicted_category"] == r["expected_category"]
                and r["summary_similarity"] >= PASS_THRESHOLD
            )
    
    # 4. AGGREGATE
    cat_metrics = compute_category_metrics(
        [r["expected_category"] for r in rows],
        [r["predicted_category"] for r in rows],
     )
    mean_sim = (
        float(sum(r["summary_similarity"] for r in rows) / len(rows)) if rows else 0.0
    )
    # The pass/fail set is what the regression detector really needs.
    # Per-case pass := category correct AND similarity >= threshold.
    passed = {r["id"] for r in rows
           if r["predicted_category"] == r["expected_category"]
           and r["summary_similarity"] >= PASS_THRESHOLD}
    failed = {r["id"] for r in rows if r["id"] not in passed}
    n_errors = sum(1 for r in rows if r["error"] is not None)

    # Slices surface hidden regressions that aggregate metrics can hide.
    slices: dict[str, dict[str, float | int]] = {}
    for level in sorted({r["difficulty"] for r in rows}):
        subset = [r for r in rows if r["difficulty"] == level]
        if not subset:
            continue
        slices[f"difficulty:{level}"] = {
            "n_cases": len(subset),
            "category_accuracy": float(
                sum(
                    1
                    for r in subset
                    if r["predicted_category"] == r["expected_category"]
                )
                / len(subset)
            ),
            "mean_summary_similarity": float(
                sum(r["summary_similarity"] for r in subset) / len(subset)
            ),
        }
    for tag in sorted({t for r in rows for t in r["tags"]}):
        subset = [r for r in rows if tag in r["tags"]]
        if not subset:
            continue
        slices[f"tag:{tag}"] = {
            "n_cases": len(subset),
            "category_accuracy": float(
                sum(
                    1
                    for r in subset
                    if r["predicted_category"] == r["expected_category"]
                )
                / len(subset)
            ),
            "mean_summary_similarity": float(
                sum(r["summary_similarity"] for r in subset) / len(subset)
            ),
        }

    elapsed = time.monotonic() - t0
    print(f"Done. {n_cases} cases in {elapsed:.1f}s "
          f"({elapsed / max(n_cases, 1):.2f}s/case).")
    # 5. ASSEMBLE THE RUN RECORD  (provenance is the whole point)
    record = {
        "run_timestamp": datetime.now(timezone.utc).isoformat(),
        "prompt_version": prompt_version,
        "model": model,
        "dataset_version": dataset.version,
        "n_cases": len(rows),
        "aggregate": {
            "category_accuracy": cat_metrics.accuracy,
            "macro_f1": cat_metrics.macro_f1,
            "mean_summary_similarity": mean_sim,
            "passed_ids": sorted(passed),
            "failed_ids": sorted(failed),
            "pass_threshold": PASS_THRESHOLD,
            "n_errors": n_errors,
        },
        "per_class": cat_metrics.per_class,
        "confusion": cat_metrics.confusion,
        "slices": slices,
        "rows": rows,
    }

    # 6. PERSIST
    RUNS_DIR.mkdir(exist_ok=True)
    safe_ts = record["run_timestamp"].replace(":", "-")
    fname = f"{safe_ts}_{prompt_version}_{model}.json"
    (RUNS_DIR / fname).write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"wrote runs/{fname}")

    return record


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="v2", help="prompt version id, e.g. v2")
    ap.add_argument("--model", default="gemini-2.5-flash")
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH))
    args = ap.parse_args()
    run_eval(args.prompt, args.model, args.dataset)


if __name__ == "__main__":
    main()