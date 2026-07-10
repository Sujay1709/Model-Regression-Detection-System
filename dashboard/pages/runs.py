"""Runs page - the timeline of every eval run with sortable columns
and a click-through detail view. This is the page a developer hits
when they want to know "what runs do we have?"."""

from __future__ import annotations

import streamlit as st  # type: ignore


from dashboard import data_loader  # noqa: E402
from dashboard.pages._common import load_run, severity_badge  # noqa: E402


def render() -> None:
    st.title("Runs")
    st.caption("Every eval run that has a valid run record on disk.")

    runs = data_loader.list_runs()
    if not runs:
        st.info("No run records yet.")
        return

    df = data_loader.as_dataframe(runs)
    if df is None:
        # pandas not installed - render a simple markdown table
        # instead. Streamlit's st.dataframe requires pandas.
        st.warning(
            "pandas is not installed. Run "
            "`pip install -r requirements-dashboard.txt` for the full "
            "table view. Showing a reduced view:"
        )
        for r in runs:
            st.write(
                f"- `{r.run_timestamp}`  {r.label}  "
                f"acc={r.accuracy*100:.1f}%  f1={r.macro_f1*100:.1f}%  "
                f"sim={r.summary_sim*100:.1f}%  "
                f"({r.n_passed}/{r.n_cases} passed)"
            )
        return

    # Use Streamlit's built-in dataframe for sort + filter. We
    # present the timestamp as a sortable string (ISO 8601 sorts
    # correctly as a string, so no parsing needed).
    st.dataframe(
        df[["timestamp", "prompt", "model", "accuracy", "macro_f1",
            "summary_sim", "passed", "total", "errors"]],
        use_container_width=True,
        hide_index=True,
        column_config={
            "accuracy": st.column_config.ProgressColumn(
                "accuracy", min_value=0.0, max_value=1.0, format="%.1f%%",
            ),
            "macro_f1": st.column_config.ProgressColumn(
                "macro F1", min_value=0.0, max_value=1.0, format="%.1f%%",
            ),
            "summary_sim": st.column_config.ProgressColumn(
                "summary sim", min_value=0.0, max_value=1.0, format="%.1f%%",
            ),
            "passed": st.column_config.ProgressColumn(
                "passed", min_value=0, max_value=df["total"].max(),
            ),
        },
    )

    # Detail view: pick a run from the dropdown, see the per-row
    # breakdown. We don't show every row in the main table because
    # 75+ rows is too much to scan; the dropdown is a focused way
    # to drill in.
    st.divider()
    st.subheader("Detail")
    options = {f"{r.label}  ({r.run_timestamp[:19]})": r for r in runs}
    choice = st.selectbox("Run", list(options.keys()))
    selected = options[choice]

    cols = st.columns(4)
    cols[0].metric("Accuracy", f"{selected.accuracy*100:.1f}%")
    cols[1].metric("Macro F1", f"{selected.macro_f1*100:.1f}%")
    cols[2].metric("Summary sim", f"{selected.summary_sim*100:.1f}%")
    cols[3].metric("Errors", selected.n_errors)

    # Per-slice table from the run record's slices.
    full = load_run(str(selected.path))
    slices = full.get("slices", {})
    if slices:
        st.subheader("Slices")
        rows = [
            {
                "slice": name,
                "n": v.get("n_cases", 0),
                "accuracy": v.get("category_accuracy", 0.0),
                "summary sim": v.get("mean_summary_similarity", 0.0),
            }
            for name, v in slices.items()
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)

    # Confusion matrix
    confusion = full.get("confusion", {})
    if confusion:
        st.subheader("Confusion matrix")
        # Render as a table with the expected category on the rows
        # and the predicted category on the columns.
        cats = sorted({c for c in confusion})
        rows = []
        for exp in cats:
            row = {"expected": exp}
            for pred in cats:
                row[pred] = confusion.get(exp, {}).get(pred, 0)
            rows.append(row)
        st.dataframe(rows, use_container_width=True, hide_index=True)
