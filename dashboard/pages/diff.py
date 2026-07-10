"""Diff page - pick any two runs and see the full diff. Uses
`eval.regression.compare_runs` directly so the dashboard never
diverges from the CLI's verdict.

The page layout mirrors the HTML report: header (severity + verdict),
scorecard, per-slice table, regressed cases table, and a list of
reasons. The HTML report is the archival artifact; the dashboard
view is the live one.
"""

from __future__ import annotations

import streamlit as st  # type: ignore


from dashboard import data_loader  # noqa: E402
from dashboard.pages._common import load_run, severity_badge, show_diff  # noqa: E402


def render() -> None:
    st.title("Diff")
    st.caption("Compare any two run records. The verdict is computed by the same `compare_runs` the CLI uses.")

    runs = data_loader.list_runs()
    if len(runs) < 2:
        st.info("Need at least two run records to diff.")
        return

    options = {f"{r.label}  ({r.run_timestamp[:19]})": r for r in runs}

    # Default selection: the v1 baseline as the baseline (if present)
    # and the most recent run as the candidate. That's the typical
    # "v1 -> v3 evolution" story the user opens the dashboard for.
    baseline_default = next(
        (i for i, r in enumerate(runs) if r.prompt_version == "v1" and r.path.name.startswith("BASELINE")),
        0,
    )
    candidate_default = len(runs) - 1

    cols = st.columns(2)
    with cols[0]:
        baseline_choice = st.selectbox(
            "Baseline", list(options.keys()), index=baseline_default,
            key="diff_baseline",
        )
    with cols[1]:
        candidate_choice = st.selectbox(
            "Candidate", list(options.keys()), index=candidate_default,
            key="diff_candidate",
        )

    baseline = options[baseline_choice]
    candidate = options[candidate_choice]

    if baseline.path == candidate.path:
        st.warning("Baseline and candidate are the same run. Pick a different pair.")
        return

    # Run the same compare_runs the CLI uses. We import lazily so
    # the dashboard's import time stays fast on the other pages.
    from eval.regression import compare_runs, Thresholds
    report = compare_runs(
        data_loader.get_run(baseline.path),
        data_loader.get_run(candidate.path),
        baseline_path=str(baseline.path),
        candidate_path=str(candidate.path),
        thresholds=Thresholds.load(),
    )

    # Header
    st.subheader(f"{baseline.label} \u2192 {candidate.label}")
    st.markdown(
        f"Verdict: {severity_badge(report['overall_verdict'])}  "
        f"Severity: {severity_badge(report['overall_severity'])}",
        unsafe_allow_html=True,
    )

    # Scorecard
    st.divider()
    show_diff(report)

    # Per-slice table
    slices = report.get("slices", {}).get("rows", [])
    if slices:
        st.divider()
        st.subheader("Per-slice accuracy")
        st.dataframe(
            [
                {
                    "slice": r["name"],
                    "n": r["n_cases"],
                    "baseline": f"{r['baseline_accuracy']*100:.1f}%",
                    "candidate": f"{r['candidate_accuracy']*100:.1f}%",
                    "delta": f"{r['delta']*100:+.1f}pp",
                    "verdict": r["verdict"],
                    "severity": r["severity"],
                }
                for r in slices
            ],
            use_container_width=True, hide_index=True,
        )

    # Regressed cases
    flips = report.get("flips", {})
    pass_to_fail = flips.get("pass_to_fail", [])
    fail_to_pass = flips.get("fail_to_pass", [])
    examples = flips.get("examples", [])
    if pass_to_fail or fail_to_pass:
        st.divider()
        st.subheader(
            f"Case flips: {len(pass_to_fail)} pass\u2192fail, "
            f"{len(fail_to_pass)} fail\u2192pass"
        )
        if examples:
            rows = [
                {
                    "id": e["id"],
                    "expected": e["expected_category"],
                    "baseline": str(e.get("baseline_predicted", "?")),
                    "candidate": str(e.get("candidate_predicted", "?")),
                    "transition": e.get("transition", ""),
                    "sim": f"{e.get('candidate_similarity', 0.0):.3f}",
                }
                for e in examples
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)

        # Show the full pass->fail list (not just examples)
        if pass_to_fail:
            st.write(
                "All pass\u2192fail ids: " + ", ".join(f"`{cid}`" for cid in pass_to_fail)
            )

    # Reasons
    reasons = (
        report["aggregate"].get("reasons", [])
        + report["slices"].get("reasons", [])
        + report["flips"].get("reasons", [])
        + (report.get("latency", {}) or {}).get("reasons", [])
    )
    if reasons:
        st.divider()
        st.subheader("Why")
        for r in reasons:
            st.write(f"- {r}")
