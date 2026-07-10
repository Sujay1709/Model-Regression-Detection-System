"""One-shot orchestrator: run an eval, diff against a baseline, write the
HTML report, post a Slack alert, update the drift log, and exit with
the right code for CI.

The pipeline:
  1. Run the eval (delegates to eval/runner.py - imports only, no
     subprocess). Writes a run record to runs/.
  2. Diff against a baseline run record. Returns a RegressionReport.
  3. Write the HTML report to runs/REPORT_<...>.html.
  4. Post a Slack alert if SLACK_WEBHOOK_URL is set.
  5. Update the drift log.
  6. Exit 0/10/20/2/3 based on the worst of per-run + drift signals.

The orchestrator is the only entry point CI needs. The individual
modules (runner, regression, report, alert, drift) remain
independently usable.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from classifier import classify_email, load_prompt               # noqa: E402
from data.dataset import load_dataset                             # noqa: E402
from eval.regression import Thresholds, compare_runs             # noqa: E402
from eval.report import write_html_report                         # noqa: E402
from eval.alert import post_slack_alert                           # noqa: E402
from eval.drift import detect_drift, record_run                   # noqa: E402


def _load_run(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _run_eval_to_record(
    *,
    prompt_version: str,
    model: str,
    dataset_path: str,
    max_tokens: int = 512,
) -> dict:
    """Run the eval and return the run record dict.

    Mirrors eval/runner.py:run_eval but as a function call (no
    subprocess). Writes a timestamped run record to runs/ and
    returns the dict.
    """
    import time
    prompt = load_prompt(prompt_version)
    dataset = load_dataset(dataset_path)
    n_cases = len(dataset.cases)
    print(f"Classifying {n_cases} cases with prompt={prompt_version} model={model}...")
    rows: list[dict] = []
    t0 = time.monotonic()
    for i, case in enumerate(dataset.cases, start=1):
        try:
            result = classify_email(case.input, prompt, model=model, max_tokens=max_tokens)
            predicted = result.category
            generated = result.summary
            error = None
            lat = float(result.latency_ms)
            pt = int(result.prompt_tokens)
            ct = int(result.completion_tokens)
            tt = int(result.total_tokens)
        except Exception as exc:
            predicted = None
            generated = ""
            error = str(exc)
            lat = pt = ct = tt = 0
        rows.append({
            "id": case.id, "input": case.input,
            "expected_category": case.expected_category,
            "predicted_category": predicted, "ideal_summary": case.ideal_summary,
            "generated_summary": generated, "difficulty": case.expected_difficulty,
            "tags": list(case.edge_case_tags), "error": error,
            "latency_ms": lat, "prompt_tokens": pt,
            "completion_tokens": ct, "total_tokens": tt,
        })
        status = "OK" if (error is None and predicted == case.expected_category) else "ERR"
        print(f"  [{i:>{len(str(n_cases))}}/{n_cases}] {case.id}  "
              f"expected={case.expected_category}  predicted={predicted!s:9s}  "
              f"sim=---  {status}  ({lat:6.0f}ms)", flush=True)

    # Embed summaries for similarity scoring
    from eval.similarity import summary_similarity
    scorable = [r for r in rows if r["generated_summary"].strip()]
    if scorable:
        sims = summary_similarity(
            [r["generated_summary"] for r in scorable],
            [r["ideal_summary"] for r in scorable],
        )
        for r, s in zip(scorable, sims):
            r["summary_similarity"] = float(s)
    for r in rows:
        r.setdefault("summary_similarity", 0.0)
        r["passed"] = bool(
            r.get("error") is None
            and r["predicted_category"] == r["expected_category"]
            and r["summary_similarity"] >= 0.75
        )

    from eval.metrics import compute_category_metrics
    cat_metrics = compute_category_metrics(
        [r["expected_category"] for r in rows],
        [r["predicted_category"] for r in rows],
    )
    mean_sim = (
        float(sum(r["summary_similarity"] for r in rows) / len(rows)) if rows else 0.0
    )
    passed = sorted(r["id"] for r in rows if r["passed"])
    failed = sorted(r["id"] for r in rows if not r["passed"])

    # Per-slice
    slices: dict[str, dict[str, float | int]] = {}
    for level in sorted({r["difficulty"] for r in rows}):
        sub = [r for r in rows if r["difficulty"] == level]
        if not sub: continue
        slices[f"difficulty:{level}"] = {
            "n_cases": len(sub),
            "category_accuracy": sum(1 for r in sub if r["predicted_category"] == r["expected_category"]) / len(sub),
            "mean_summary_similarity": sum(r["summary_similarity"] for r in sub) / len(sub),
        }
    for tag in sorted({t for r in rows for t in r["tags"]}):
        sub = [r for r in rows if tag in r["tags"]]
        if not sub: continue
        slices[f"tag:{tag}"] = {
            "n_cases": len(sub),
            "category_accuracy": sum(1 for r in sub if r["predicted_category"] == r["expected_category"]) / len(sub),
            "mean_summary_similarity": sum(r["summary_similarity"] for r in sub) / len(sub),
        }

    elapsed = time.monotonic() - t0
    print(f"Done. {n_cases} cases in {elapsed:.1f}s ({elapsed / max(n_cases, 1):.2f}s/case).")

    record = {
        "run_timestamp": datetime.now(timezone.utc).isoformat(),
        "prompt_version": prompt_version, "model": model,
        "dataset_version": dataset.version, "n_cases": len(rows),
        "aggregate": {
            "category_accuracy": cat_metrics.accuracy,
            "macro_f1": cat_metrics.macro_f1,
            "mean_summary_similarity": mean_sim,
            "passed_ids": passed, "failed_ids": failed,
            "pass_threshold": 0.75, "n_errors": sum(1 for r in rows if r["error"]),
        },
        "per_class": cat_metrics.per_class,
        "confusion": cat_metrics.confusion,
        "slices": slices,
        "rows": rows,
    }
    runs_dir = PROJECT_ROOT / "runs"
    runs_dir.mkdir(exist_ok=True)
    safe_ts = record["run_timestamp"].replace(":", "-")
    fname = f"{safe_ts}_{prompt_version}_{model}.json"
    (runs_dir / fname).write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"wrote runs/{fname}")
    return record


def _combine_severity(per_run: str, drift: str) -> str:
    rank = {"ok": 0, "warning": 1, "critical": 2}
    return max([per_run, drift], key=lambda s: rank.get(s, 0))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Run an eval, diff vs baseline, write HTML report, "
                    "post Slack alert, update drift log. CI-friendly."
    )
    ap.add_argument("--prompt", default="v3", help="prompt version id")
    ap.add_argument("--model", default="gemini-2.5-flash")
    ap.add_argument("--dataset", default=str(PROJECT_ROOT / "data" / "golden_dataset_v0.2.0.json"))
    ap.add_argument("--baseline", default=str(PROJECT_ROOT / "runs" / "BASELINE_v1_2026-07-07.json"))
    ap.add_argument("--skip-eval", action="store_true",
                    help="reuse the most recent candidate run record for the given prompt")
    ap.add_argument("--report-url", default=None,
                    help="public URL to the HTML report (for the Slack button)")
    ap.add_argument("--no-alert", action="store_true", help="don't post to Slack")
    ap.add_argument("--no-drift", action="store_true", help="don't update the drift log")
    args = ap.parse_args(argv)

    thresholds = Thresholds.load()

    # 1. Run the eval (or reuse the most recent run record).
    if args.skip_eval:
        runs_dir = PROJECT_ROOT / "runs"
        candidates: list[Path] = []
        for p in sorted(runs_dir.glob("*.json")):
            if not p.is_file():
                continue
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if (d.get("prompt_version") == args.prompt
                    and d.get("model") == args.model
                    and "aggregate" in d
                    and "rows" in d):
                candidates.append(p)
        if not candidates:
            print(f"no existing run record for prompt={args.prompt} model={args.model}",
                  file=sys.stderr)
            return 3
        # Sort by run_timestamp to get the most recent.
        candidates.sort(
            key=lambda p: json.loads(p.read_text(encoding="utf-8")).get("run_timestamp", "")
        )
        candidate = _load_run(str(candidates[-1]))
        print(f"reusing runs/{candidates[-1].name}")
    else:
        candidate = _run_eval_to_record(
            prompt_version=args.prompt, model=args.model,
            dataset_path=args.dataset,
        )

    # 2. Diff vs baseline.
    if not Path(args.baseline).exists():
        print(f"baseline not found: {args.baseline}", file=sys.stderr)
        return 3
    baseline = _load_run(args.baseline)
    report = compare_runs(
        baseline, candidate,
        baseline_path=args.baseline,
        candidate_path=f"runs/{args.prompt}_{args.model}",
        thresholds=thresholds,
    )

    # 3. Write the HTML report.
    runs_dir = PROJECT_ROOT / "runs"
    safe_ts = candidate["run_timestamp"].replace(":", "-")
    html_path = runs_dir / f"REPORT_{safe_ts}_{args.prompt}_vs_{baseline.get('prompt_version','?')}.html"
    write_html_report(report, html_path, runs_dir=runs_dir, trend_limit=7)
    print(f"wrote {html_path}")

    # 4. Slack alert (if webhook is configured).
    if not args.no_alert:
        result = post_slack_alert(
            report, report_url=args.report_url or str(html_path),
        )
        if result.error and "not set" not in result.error:
            print(f"slack: {result.error}", file=sys.stderr)
        elif result.ok:
            print(f"slack: posted (HTTP {result.http_status})")
        else:
            print(f"slack: skipped ({result.error})")

    # 5. Drift log.
    drift_report = None
    if not args.no_drift:
        agg = candidate["aggregate"]
        record_run(
            prompt_version=args.prompt, model=args.model,
            n_cases=candidate["n_cases"],
            accuracy=agg["category_accuracy"],
            macro_f1=agg["macro_f1"],
            summary_sim=agg["mean_summary_similarity"],
            pass_rate=len(agg["passed_ids"]) / max(candidate["n_cases"], 1),
            timestamp=candidate["run_timestamp"],
        )
        drift_report = detect_drift(thresholds=thresholds)
        print(f"drift: severity={drift_report.severity} "
              f"rolling_avg={drift_report.rolling_accuracy:.3f} "
              f"delta={drift_report.rolling_delta:+.3f} "
              f"window={drift_report.actual_window}/{drift_report.window_size}")

    # 6. Combined verdict + exit code.
    per_run_sev = report.overall_severity
    drift_sev = drift_report.severity if drift_report else "ok"
    combined = _combine_severity(per_run_sev, drift_sev)
    print(f"\nCOMBINED severity: {combined}  "
          f"(per_run={per_run_sev}, drift={drift_sev})")
    if combined == "critical": return 20
    if combined == "warning": return 10
    if report.overall_verdict == "insufficient_data": return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
