"""Read-only data access layer for the dashboard.

The dashboard is a window onto files in `runs/` and `data/`. Every
read goes through this module so the rest of the dashboard code is
not coupled to the filesystem layout. If we move run records to S3
or a database later, only this file changes.

Design notes:

1. **Lazy load on every call.** Run records are small JSON files;
   no need to cache. The drift log is also small (< 1KB even at
   100 entries). Caching here would create a consistency hazard:
   a fresh eval run wouldn't show up until the cache expired.

2. **No writes.** There is no `save_*` function in this module.
   The dashboard is read-only by design.

3. **Tolerant of missing files.** Every function returns an empty
   list / empty DataFrame when the file is missing, not an
   exception. The dashboard renders an "no data yet" state instead
   of crashing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = PROJECT_ROOT / "runs"
DATA_DIR = PROJECT_ROOT / "data"
DRIFT_LOG = PROJECT_ROOT / "eval" / "drift_log.json"


@dataclass
class RunRecord:
    """A summary of a run record file. The full record is loaded on demand."""

    path: Path
    run_timestamp: str
    prompt_version: str
    model: str
    dataset_version: str
    n_cases: int
    accuracy: float
    macro_f1: float
    summary_sim: float
    n_errors: int
    n_passed: int

    @property
    def label(self) -> str:
        # Short label for the dropdown: "v3_gemini" instead of the
        # full timestamp. The full path is still available on the
        # record for the URL.
        return f"{self.prompt_version}_{self.model.split('-')[0]}"

    @property
    def passed_ids(self) -> list[str]:
        # Lazy: read the file only if the summary view needs it.
        return list(_load(self.path).get("aggregate", {}).get("passed_ids", []))

    @property
    def failed_ids(self) -> list[str]:
        return list(_load(self.path).get("aggregate", {}).get("failed_ids", []))


def _load(path: Path) -> dict[str, Any]:
    """Load a single run record. Empty dict on error."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def list_runs() -> list[RunRecord]:
    """List every valid run record in `runs/`, oldest first.

    Skips files that don't have the expected schema (the README,
    HTML reports, drift log) and skips files with bad JSON. Sorted
    by `run_timestamp`, not by filename, so a manually-renamed file
    still ends up in the right place in the timeline.
    """
    out: list[RunRecord] = []
    if not RUNS_DIR.exists():
        return out
    for p in sorted(RUNS_DIR.glob("*.json")):
        d = _load(p)
        if not d or "aggregate" not in d or "rows" not in d:
            continue
        agg = d.get("aggregate", {})
        n_cases = int(d.get("n_cases", 0))
        out.append(RunRecord(
            path=p,
            run_timestamp=d.get("run_timestamp", ""),
            prompt_version=d.get("prompt_version", "?"),
            model=d.get("model", "?"),
            dataset_version=d.get("dataset_version", "?"),
            n_cases=n_cases,
            accuracy=float(agg.get("category_accuracy", 0.0)),
            macro_f1=float(agg.get("macro_f1", 0.0)),
            summary_sim=float(agg.get("mean_summary_similarity", 0.0)),
            n_errors=int(agg.get("n_errors", 0)),
            n_passed=len(agg.get("passed_ids", [])),
        ))
    out.sort(key=lambda r: r.run_timestamp)
    return out


def get_run(path: str | Path) -> dict[str, Any]:
    """Load the full run record (with rows) from disk."""
    return _load(Path(path))


def list_drift_log() -> list[dict[str, Any]]:
    """Return the raw drift log entries, oldest first."""
    if not DRIFT_LOG.exists():
        return []
    try:
        with open(DRIFT_LOG, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return []


def list_dataset() -> list[dict[str, Any]]:
    """Return the golden dataset as a list of case dicts.

    Reads the latest committed `golden_dataset_v*.json`. Hard-coded
    to v0.2.0 because that's what the eval currently runs against;
    if the dataset version bumps, the dashboard picks the new one
    up automatically by glob.
    """
    files = sorted(DATA_DIR.glob("golden_dataset_v*.json"))
    if not files:
        return []
    latest = files[-1]
    try:
        with open(latest, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return []
    return list(data.get("cases", []))


def dataset_metadata() -> dict[str, Any]:
    """Return the dataset's header (version, created, description)."""
    files = sorted(DATA_DIR.glob("golden_dataset_v*.json"))
    if not files:
        return {}
    try:
        with open(files[-1], "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    return {k: v for k, v in data.items() if k != "cases"}


def as_dataframe(records: Iterable[RunRecord]) -> "Any":
    """Convert run records into a pandas DataFrame for plotting.

    Lazy import: pandas is only required for the dashboard, not for
    the eval pipeline. If pandas isn't installed, returns None and
    the dashboard shows a "install requirements-dashboard.txt"
    hint instead of a traceback.
    """
    try:
        import pandas as pd  # type: ignore
    except ImportError:
        return None
    rows = [
        {
            "timestamp": r.run_timestamp,
            "prompt": r.prompt_version,
            "model": r.model,
            "accuracy": r.accuracy,
            "macro_f1": r.macro_f1,
            "summary_sim": r.summary_sim,
            "passed": r.n_passed,
            "total": r.n_cases,
            "errors": r.n_errors,
        }
        for r in records
    ]
    return pd.DataFrame(rows)
