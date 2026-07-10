"""Overview page - one screen with the headline numbers for the
most recent run. If no runs exist yet, render a 'get started'
placeholder. This page is what an engineer sees when they open
the dashboard cold, so it has to be informative without context."""

from __future__ import annotations

import streamlit as st  # type: ignore


from dashboard import data_loader  # noqa: E402
from dashboard.pages._common import severity_badge, show_diff  # noqa: E402


def render() -> None:
    runs = data_loader.list_runs()
    drift_log = data_loader.list_drift_log()
    dataset = data_loader.list_dataset()
    ds_meta = data_loader.dataset_metadata()

    st.title("Overview")
    st.caption("Headline numbers for the most recent run.")

    if not runs:
        st.info(
            "No run records yet. Run `make eval` to generate one, "
            "or `make report BASELINE=runs/X.json CANDIDATE=runs/Y.json` "
            "to render a diff against existing records."
        )
        return

    latest = runs[-1]
    st.subheader(f"Latest run: {latest.label}")
    cols = st.columns([2, 1, 1])
    with cols[0]:
        st.write(f"**Timestamp:** `{latest.run_timestamp}`")
        st.write(f"**Model:** `{latest.model}`")
        st.write(f"**Dataset:** `{latest.dataset_version}` ({latest.n_cases} cases)")
    with cols[1]:
        st.metric("Passed", f"{latest.n_passed}/{latest.n_cases}",
                  delta=f"{latest.accuracy*100:.1f}%")
    with cols[2]:
        st.metric("Errors", latest.n_errors)

    cols = st.columns(3)
    cols[0].metric("Category accuracy", f"{latest.accuracy*100:.1f}%")
    cols[1].metric("Macro F1", f"{latest.macro_f1*100:.1f}%")
    cols[2].metric("Summary similarity", f"{latest.summary_sim*100:.1f}%")

    # Diff against v1 baseline, if both exist. The user is
    # implicitly interested in the v1 -> latest arc, which is the
    # default story for the dashboard.
    baseline = next(
        (r for r in runs if r.prompt_version == "v1" and r.path.name.startswith("BASELINE")),
        None,
    )
    if baseline and baseline.path != latest.path:
        st.divider()
        st.subheader(f"Diff: {baseline.label} \u2192 {latest.label}")
        from eval.regression import compare_runs, Thresholds  # local import keeps dashboard startup fast
        report = compare_runs(
            data_loader.get_run(baseline.path),
            data_loader.get_run(latest.path),
            baseline_path=str(baseline.path),
            candidate_path=str(latest.path),
            thresholds=Thresholds.load(),
        )
        st.markdown(
            f"Verdict: {severity_badge(report['overall_verdict'])}  "
            f"Severity: {severity_badge(report['overall_severity'])}",
            unsafe_allow_html=True,
        )
        show_diff(report)

    # Dataset summary
    st.divider()
    st.subheader("Dataset")
    if dataset:
        from collections import Counter
        c1, c2, c3 = st.columns(3)
        c1.metric("Cases", len(dataset))
        cats = Counter(c.get("expected_category", "?") for c in dataset)
        c2.metric("Categories", len(cats))
        diffs = Counter(c.get("expected_difficulty", "?") for c in dataset)
        c3.metric("Difficulty tiers", len(diffs))
        st.caption(
            f"by category: {dict(cats)}  "
            f"by difficulty: {dict(diffs)}"
        )
    else:
        st.caption("No dataset found in `data/`.")

    # Drift summary
    if drift_log:
        st.divider()
        st.subheader("Drift")
        st.write(f"Drift log has **{len(drift_log)} entries**.")
        from eval.drift import detect_drift, Thresholds as _T
        d = detect_drift(thresholds=_T.load())
        st.markdown(
            f"Rolling severity: {severity_badge(d.severity)}",
            unsafe_allow_html=True,
        )
        st.caption(
            f"window={d.actual_window}/{d.window_size}  "
            f"rolling avg={d.rolling_accuracy:.3f}  "
            f"delta={d.rolling_delta:+.3f}"
        )
