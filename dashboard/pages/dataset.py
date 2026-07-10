"""Dataset page - the golden dataset, with filters. Read-only; the
dataset is a code change (you add cases by editing the JSON file
and bumping the version). The dashboard just shows you what's in
the file.

The filters are category, difficulty, and edge-case tag. They
compose with AND. The default view shows every case; the user
narrows from there.
"""

from __future__ import annotations

import streamlit as st  # type: ignore

from collections import Counter


from dashboard import data_loader  # noqa: E402


def render() -> None:
    st.title("Golden dataset")
    st.caption(
        "Hand-curated ground truth. Read-only here; edit the JSON "
        "file in `data/` to add cases."
    )

    cases = data_loader.list_dataset()
    meta = data_loader.dataset_metadata()

    if not cases:
        st.info("No dataset found in `data/`.")
        return

    # Header metadata
    cols = st.columns(3)
    cols[0].metric("Cases", len(cases))
    cols[1].metric("Version", meta.get("dataset_version", "?"))
    cols[2].metric("Created", (meta.get("created", "") or "")[:10])

    # Distribution callouts
    cats = Counter(c.get("expected_category", "?") for c in cases)
    diffs = Counter(c.get("expected_difficulty", "?") for c in cases)
    tags = Counter(t for c in cases for t in c.get("edge_case_tags", []))
    st.caption(
        f"by category: {dict(cats)}  "
        f"by difficulty: {dict(diffs)}  "
        f"by edge tag: {dict(tags)}"
    )

    st.divider()
    st.subheader("Filter and browse")

    # Filter widgets. `st.multiselect` returns the full list by
    # default, which is what we want for the unfiltered case.
    fcols = st.columns(3)
    cat_filter = fcols[0].multiselect(
        "Category", sorted(cats), default=list(cats),
    )
    diff_filter = fcols[1].multiselect(
        "Difficulty", sorted(diffs), default=list(diffs),
    )
    tag_filter = fcols[2].multiselect(
        "Edge tag", sorted(tags), default=list(tags),
    )

    # Apply filters. AND across the three dimensions.
    def keep(c: dict) -> bool:
        return (
            c.get("expected_category") in cat_filter
            and c.get("expected_difficulty") in diff_filter
            and any(t in tag_filter for t in c.get("edge_case_tags", []))
        )

    filtered = [c for c in cases if keep(c)]
    st.caption(f"Showing {len(filtered)} of {len(cases)} cases.")

    # Render as a table. Notes are too long to fit in a column, so
    # we collapse them; users can click an expander to see them.
    rows = [
        {
            "id": c.get("id", ""),
            "input": (c.get("input", "") or "")[:120],
            "expected": c.get("expected_category", ""),
            "difficulty": c.get("expected_difficulty", ""),
            "tags": ", ".join(c.get("edge_case_tags", []) or []),
        }
        for c in filtered
    ]
    st.dataframe(rows, use_container_width=True, hide_index=True)

    # Per-case detail expander. Streamlit's expander is the right
    # primitive here - it keeps the main table compact while
    # letting the user dig into any one case.
    if filtered:
        st.divider()
        st.subheader("Per-case detail")
        choice = st.selectbox(
            "Case",
            [f"{c.get('id', '?')}  {c.get('expected_category', '?')}"
             for c in filtered],
        )
        if choice:
            cid = choice.split("  ")[0]
            c = next((x for x in filtered if x.get("id") == cid), None)
            if c:
                st.write(f"**Input:**")
                st.code(c.get("input", ""))
                st.write(f"**Ideal summary:** {c.get('ideal_summary', '')}")
                st.write(f"**Notes:** {c.get('notes', '')}")
