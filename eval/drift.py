"""Drift detection - the rolling-average layer that catches slow
deterioration the per-run detector misses.

The per-run detector asks: "did this run look like the last run?" A
prompt that drifts by 0.5pp per run for 10 weeks won't trip any
single-run alert, but the cumulative drop is 5pp - real, important,
and easy to miss in a sea of "no_significant_change" verdicts.

Drift looks at a rolling window of N runs and fires when the
window's average drops below the baseline by more than the configured
threshold. The window is the `drift_window` field in
`eval/thresholds.yaml` (default: 7). With a weekly cadence, that's
roughly two months of history.

Design notes:

1. **Two severity tiers, same as the per-run detector.** A 2pp drop
   in the rolling average is a warning; 5pp is critical. Tuned from
   `warn_drift_drop` and `critical_drift_drop` in the config.

2. **`min_runs_for_drift` floor.** Drift needs at least N runs in
   the window to mean anything. With 1-2 runs, "the average" is
   just the most recent value; with 7, it's an actual signal. Set
   `min_runs_for_drift: 4` so the detector waits until it has
   enough data to fire.

3. **The drift log is the source of truth.** `eval/drift_log.json`
   in the repo root records one entry per run (timestamp, prompt,
   accuracy, f1, sim). The detector appends on every run and reads
   the last N entries on every check. Append-only, JSON, no
   dependencies. Replace with a SQLite table when it gets too big to
   be readable.

4. **The drift signal is independent of the per-run verdict.** A run
   can pass the per-run check but still fail the drift check. The
   combined "everything fine" verdict requires both.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.regression import Thresholds  # noqa: E402


DRIFT_LOG_PATH = PROJECT_ROOT / "eval" / "drift_log.json"


@dataclass(frozen=True)
class DriftEntry:
    timestamp: str
    prompt_version: str
    model: str
    n_cases: int
    accuracy: float
    macro_f1: float
    summary_sim: float
    pass_rate: float


@dataclass
class DriftReport:
    window_size: int
    actual_window: int
    baseline_accuracy: float
    rolling_accuracy: float
    rolling_delta: float
    severity: str                       # "ok" | "warning" | "critical"
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --- log helpers -----------------------------------------------------------

def list_drift_log(path: Path = DRIFT_LOG_PATH) -> list[DriftEntry]:
    """Public alias for the drift log loader.

    Returns the raw drift log entries as a list of dicts, oldest first.
    Used by the web UI and the chatbot; tests use _load_log internally.
    """
    return [asdict(e) for e in _load_log(path)]


def _load_log(path: Path = DRIFT_LOG_PATH) -> list[DriftEntry]:
    if not path.exists():
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return []
    return [
        DriftEntry(
            timestamp=d["timestamp"],
            prompt_version=d["prompt_version"],
            model=d["model"],
            n_cases=int(d["n_cases"]),
            accuracy=float(d["accuracy"]),
            macro_f1=float(d["macro_f1"]),
            summary_sim=float(d["summary_sim"]),
            pass_rate=float(d["pass_rate"]),
        )
        for d in data
        if all(k in d for k in ("timestamp", "prompt_version", "model",
                                "n_cases", "accuracy", "macro_f1",
                                "summary_sim", "pass_rate"))
    ]


def _save_log(entries: Sequence[DriftEntry], path: Path = DRIFT_LOG_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump([asdict(e) for e in entries], f, indent=2)


def record_run(
    *,
    prompt_version: str,
    model: str,
    n_cases: int,
    accuracy: float,
    macro_f1: float,
    summary_sim: float,
    pass_rate: float,
    timestamp: str | None = None,
    path: Path = DRIFT_LOG_PATH,
) -> DriftEntry:
    """Append a new entry to the drift log. Returns the entry written.

    Idempotent on (timestamp, prompt_version, model): if an entry with
    the same triple already exists, the existing one is kept. This
    makes the log safe to update from CI re-runs.
    """
    ts = timestamp or datetime.now(timezone.utc).isoformat()
    existing = _load_log(path)
    if any(e.timestamp == ts and e.prompt_version == prompt_version
           and e.model == model for e in existing):
        return next(e for e in existing if e.timestamp == ts
                    and e.prompt_version == prompt_version
                    and e.model == model)
    entry = DriftEntry(
        timestamp=ts, prompt_version=prompt_version, model=model,
        n_cases=n_cases, accuracy=accuracy, macro_f1=macro_f1,
        summary_sim=summary_sim, pass_rate=pass_rate,
    )
    existing.append(entry)
    _save_log(existing, path)
    return entry


# --- detection -------------------------------------------------------------

def detect_drift(
    log: Sequence[DriftEntry] | None = None,
    *,
    thresholds: Thresholds | None = None,
    log_path: Path = DRIFT_LOG_PATH,
) -> DriftReport:
    """Compute the drift signal from the last N log entries.

    Returns a DriftReport with the window size, baseline (first
    entry in the window), rolling average, delta, and severity.
    The baseline is the oldest entry in the window, not the global
    baseline - that way drift is "vs where we were N runs ago", not
    "vs the first run we ever did".
    """
    t = thresholds or Thresholds.load()
    entries = list(log) if log is not None else _load_log(log_path)
    entries.sort(key=lambda e: e.timestamp)

    window = entries[-t.drift_window:]
    actual = len(window)
    if actual < t.min_runs_for_drift:
        return DriftReport(
            window_size=t.drift_window, actual_window=actual,
            baseline_accuracy=0.0, rolling_accuracy=0.0, rolling_delta=0.0,
            severity="ok",
            reasons=[
                f"only {actual} run(s) in drift log; need {t.min_runs_for_drift} "
                f"to evaluate drift"
            ],
        )

    baseline = window[0]
    rolling = sum(e.accuracy for e in window) / actual
    delta = rolling - baseline.accuracy

    severity = t.severity_for_drop(
        delta, t.warn_drift_drop, t.critical_drift_drop
    )
    reasons: list[str] = []
    if severity == "warning":
        reasons.append(
            f"rolling {actual}-run accuracy avg {rolling:.3f} dropped "
            f"{abs(delta):.3f} vs {baseline.timestamp[:10]} (>= "
            f"{t.warn_drift_drop:.3f})"
        )
    elif severity == "critical":
        reasons.append(
            f"rolling {actual}-run accuracy avg {rolling:.3f} dropped "
            f"{abs(delta):.3f} vs {baseline.timestamp[:10]} (>= "
            f"{t.critical_drift_drop:.3f})"
        )
    return DriftReport(
        window_size=t.drift_window, actual_window=actual,
        baseline_accuracy=baseline.accuracy,
        rolling_accuracy=rolling,
        rolling_delta=delta,
        severity=severity, reasons=reasons,
    )


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(
        description="Check the rolling-N-run drift signal."
    )
    ap.add_argument("--log", default=str(DRIFT_LOG_PATH),
                    help="path to the drift log JSON")
    ap.add_argument("--thresholds", default=str(PROJECT_ROOT / "eval" / "thresholds.yaml"))
    ap.add_argument("--record", action="store_true",
                    help="record a new entry from a run record")
    ap.add_argument("--from-run", default=None,
                    help="path to a run record to record (with --record)")
    args = ap.parse_args(argv)

    t = Thresholds.load(args.thresholds)

    if args.record:
        if not args.from_run:
            print("--record requires --from-run", file=sys.stderr)
            return 3
        with open(args.from_run, "r", encoding="utf-8") as f:
            run = json.load(f)
        agg = run["aggregate"]
        n = int(run.get("n_cases", 0))
        passed = len(agg.get("passed_ids", []))
        entry = record_run(
            prompt_version=run.get("prompt_version", "?"),
            model=run.get("model", "?"),
            n_cases=n,
            accuracy=float(agg["category_accuracy"]),
            macro_f1=float(agg["macro_f1"]),
            summary_sim=float(agg["mean_summary_similarity"]),
            pass_rate=(passed / n) if n else 0.0,
            timestamp=run.get("run_timestamp"),
            path=Path(args.log),
        )
        print(f"recorded: {entry}")

    report = detect_drift(thresholds=t, log_path=Path(args.log))
    print(json.dumps(report.to_dict(), indent=2))
    if report.severity == "critical":
        return 20
    if report.severity == "warning":
        return 10
    return 0


if __name__ == "__main__":
    sys.exit(main())
