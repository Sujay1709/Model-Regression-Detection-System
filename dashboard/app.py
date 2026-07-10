"""Streamlit entry point for the model-regression-detection dashboard.

Run with:
    streamlit run dashboard/app.py

The dashboard is organized as a single-file Streamlit app with a
sidebar for navigation between pages. Each page is a function that
returns when done; Streamlit reruns the script on every interaction,
which is fine because the data loaders are cheap (small JSON files).

Pages:
  1. Overview       - Headline numbers for the latest run.
  2. Runs           - Table of every run record, sortable, filterable.
  3. Diff           - Side-by-side comparison of two runs.
  4. Drift          - Rolling-N-run accuracy over time.
  5. Dataset        - The golden dataset, with filters.

Why no `st.experimental_set_query_params` or any URL-routing? Because
the dashboard is local (a developer tool, not a public site). Page
state is held in `st.session_state`, not the URL. If we later need
shareable URLs (e.g. "send me the link to the v1 vs v3 diff"), we
can add it then.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Streamlit is a hard dep of the dashboard but not of the eval
# pipeline. If it's missing, we want a clean error message, not
# a stack trace from a missing module.
try:
    import streamlit as st  # type: ignore
except ImportError as exc:
    sys.stderr.write(
        "streamlit is not installed. Run: pip install -r requirements-dashboard.txt\n"
        f"Original error: {exc}\n"
    )
    raise SystemExit(1)

# Page config has to be the first Streamlit call.
st.set_page_config(
    page_title="Model Regression Detection",
    page_icon=":bar_chart:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Local imports after Streamlit so the import error above is the
# one the user sees if Streamlit is missing.
from dashboard import data_loader  # noqa: E402
from dashboard.pages import overview, runs, diff, drift, dataset  # noqa: E402


# ---- sidebar navigation --------------------------------------------------

PAGES = {
    "Overview": overview,
    "Runs": runs,
    "Diff": diff,
    "Drift": drift,
    "Dataset": dataset,
}

with st.sidebar:
    st.title("model-regression-detection")
    st.caption("Eval pipeline + regression detector for the email classifier.")
    page = st.radio("Page", list(PAGES.keys()), label_visibility="collapsed")

    st.divider()
    st.caption("Data sources")
    runs_n = len(data_loader.list_runs())
    drift_n = len(data_loader.list_drift_log())
    ds = data_loader.list_dataset()
    st.write(f"- run records: {runs_n}")
    st.write(f"- drift log entries: {drift_n}")
    st.write(f"- dataset cases: {len(ds)}")
    st.caption("Refresh by changing the page or reloading.")


# ---- dispatch ------------------------------------------------------------

PAGES[page].render()
