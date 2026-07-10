"""Shared helpers for dashboard pages. Kept small on purpose - the
dashboard is supposed to be a thin read-only window onto data, not
a place for new logic. If a function grows past ~30 lines, push it
into `eval/` instead and call it from here."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import streamlit as st  # type: ignore

from dashboard import data_loader  # noqa: E402


SEVERITY_COLORS = {
    "ok": "#2e7d32",
    "warning": "#ef6c00",
    "critical": "#c62828",
}
SEVERITY_BG = {
    "ok": "#e8f5e9",
    "warning": "#fff3e0",
    "critical": "#ffebee",
}


def severity_badge(severity: str) -> str:
    color = SEVERITY_COLORS.get(severity, "#757575")
    bg = SEVERITY_BG.get(severity, "#f5f5f5")
    return (
        f'<span style="background:{bg}; color:{color}; padding:2px 10px; '
        f'border-radius:12px; font-weight:600; font-size:0.85em; '
        f'text-transform:uppercase; letter-spacing:0.04em;">{severity}</span>'
    )


def show_diff(report: Mapping[str, Any]) -> None:
    a = report["aggregate"]
    deltas = a["deltas"]
    cols = st.columns(4)
    metrics = [
        ("Category accuracy", a["candidate"]["category_accuracy"],
         deltas["category_accuracy"], False),
        ("Macro F1", a["candidate"]["macro_f1"], deltas["macro_f1"], False),
        ("Mean summary similarity", a["candidate"]["mean_summary_similarity"],
         deltas["mean_summary_similarity"], False),
    ]
    if report.get("latency"):
        l = report["latency"]
        metrics.append(("p95 latency (ms)", l["candidate_p95_ms"],
                       l["candidate_p95_ms"] - l["baseline_p95_ms"], True))
    for col, (name, value, delta, is_ms) in zip(cols, metrics):
        with col:
            if is_ms:
                st.metric(name, f"{value:,.0f}", delta=f"{delta:+,.0f} ms")
            else:
                st.metric(name, f"{value*100:.1f}%", delta=f"{delta*100:+.1f}pp")


@st.cache_data(show_spinner=False)
def _cached_run(path_str: str) -> dict[str, Any]:
    path = Path(path_str)
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def load_run(path_str: str) -> dict[str, Any]:
    return _cached_run(path_str)
