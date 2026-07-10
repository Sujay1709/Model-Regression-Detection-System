"""Drift page - the rolling-N-run accuracy over time, plus a table
of the underlying drift log entries. The chart is the headline
visual; the table is for inspecting the raw data.

Why a line chart and not a candlestick? Because we're plotting
accuracy over time, not price. A line is the right primitive; a
candlestick would add open/close/high/low that we don't have.
"""

from __future__ import annotations

import streamlit as st  # type: ignore


from dashboard import data_loader  # noqa: E402
from dashboard.pages._common import severity_badge  # noqa: E402


def render() -> None:
    st.title("Drift")
    st.caption(
        "Rolling-N-run category accuracy. Catches gradual drift that "
        "per-run diffs miss."
    )

    log = data_loader.list_drift_log()
    if not log:
        st.info(
            "No drift log entries yet. Drift entries are recorded "
            "automatically by `make eval`. Run an eval to populate it."
        )
        return

    # Summary card
    from eval.drift import detect_drift, Thresholds
    d = detect_drift(thresholds=Thresholds.load())
    cols = st.columns(4)
    cols[0].metric("Window size", d.window_size)
    cols[1].metric("Runs in window", d.actual_window)
    cols[2].metric("Rolling accuracy", f"{d.rolling_accuracy*100:.1f}%")
    cols[3].markdown(
        f"Severity: {severity_badge(d.severity)}",
        unsafe_allow_html=True,
    )
    st.caption(
        f"baseline={d.baseline_accuracy:.3f}  "
        f"delta={d.rolling_delta:+.3f}"
    )

    if d.reasons:
        st.write("Reasons:")
        for r in d.reasons:
            st.write(f"- {r}")

    # Time series of all log entries
    st.divider()
    st.subheader("Drift log over time")

    df = data_loader.as_dataframe([
        type("E", (), {
            "run_timestamp": e.get("timestamp", ""),
            "prompt_version": e.get("prompt_version", "?"),
            "model": e.get("model", "?"),
            "n_cases": e.get("n_cases", 0),
            "accuracy": e.get("accuracy", 0.0),
            "macro_f1": e.get("macro_f1", 0.0),
            "summary_sim": e.get("summary_sim", 0.0),
            "n_errors": 0,
            "n_passed": int(e.get("pass_rate", 0.0) * e.get("n_cases", 0)),
            "path": None,
            "dataset_version": "",
            "label": e.get("prompt_version", "?"),
        }) for e in log
    ])
    if df is None:
        st.warning("pandas not installed. Cannot render chart.")
        for e in log:
            st.write(
                f"- `{e.get('timestamp','')}` {e.get('prompt_version','?')}  "
                f"acc={e.get('accuracy', 0.0):.3f}"
            )
        return

    # Plot accuracy, macro F1, summary sim over time. Use
    # st.line_chart because it's the simplest one-liner. If we
    # needed annotations or thresholds, we'd switch to Altair.
    chart_df = df[["timestamp", "accuracy", "macro_f1", "summary_sim"]].copy()
    chart_df = chart_df.set_index("timestamp")
    st.line_chart(chart_df, height=320)

    # The underlying table
    st.divider()
    st.subheader("Raw entries")
    st.dataframe(
        df[["timestamp", "prompt", "model", "accuracy", "macro_f1",
            "summary_sim", "passed", "total"]],
        use_container_width=True, hide_index=True,
    )
