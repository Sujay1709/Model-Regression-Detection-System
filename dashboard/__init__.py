"""Streamlit dashboard for the model-regression-detection eval system.

A read-only web UI that surfaces what's already on disk:
  - The list of run records in `runs/`
  - Side-by-side diff between any two runs
  - The drift log and rolling-N-run trend
  - The golden dataset (with filter by category / difficulty / tag)

Design choices:

1. **Read-only.** The dashboard never writes to `runs/`, never posts
   to Slack, never calls the LLM. It's a window onto existing data,
   not a control surface. To run an eval, use `make eval`.

2. **No background work.** The dashboard loads run records lazily on
   each interaction; it doesn't pre-build an in-memory database or
   start a long-running watcher. This means a fresh dashboard
   instance is always consistent with the filesystem.

3. **No new abstractions on top of `eval/`.** Every number the
   dashboard shows comes from the same `compare_runs` and
   `detect_drift` calls the CLI uses. If a number is wrong here,
   it's wrong in the CLI too.
"""
