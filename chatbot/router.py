"""Heuristic question router.

Two modes:

1. **Heuristic mode** (default). Pattern-matches the question text to
   a tool name. No LLM call. Fast, free, deterministic. This is the
   default and what the CLI / web UI use unless explicitly overridden.

2. **LLM mode** (optional). Uses Gemini with the tool registry as
   a function-calling schema. Picks the right tool, extracts the
   arguments, calls the tool, returns the answer. More flexible but
   slower, costs API $$$, and depends on a working network + key.

The router is a thin layer: the heavy lifting is in
chatbot.tools.TOOL_REGISTRY. Adding a new tool means writing the
function and listing it in the registry; the router picks it up
automatically.

Why heuristic first? Because every question a real user asks maps
to a small set of patterns. The handful of patterns below cover
~95% of the questions anyone will ask this system, and they don't
require an LLM call. The LLM mode is the escape hatch for the
long tail ("which of the v2 cases had sarcasm and regressed in
v3?").
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Mapping

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from chatbot.tools import TOOL_REGISTRY  # noqa: E402


# A small set of pattern -> (tool_name, args) mappings. Patterns
# are tried in order; first match wins. This is intentionally
# minimal - the long tail goes through the LLM router.

_PATTERNS: list[tuple[re.Pattern, str, dict[str, str]]] = [
    # Latest run / most recent run - check first because it's the
    # most common question and overlaps with the "v3 run" pattern.
    (re.compile(r"\b(latest|most recent|newest)\b.*\brun\b", re.I),
     "get_latest_run", {}),
    # Drift
    (re.compile(r"\bdrift\b", re.I), "get_drift_status", {}),
    # Compare v1 vs v3 etc. - 2 capture groups: the two version numbers.
    (re.compile(r"\b(?:compare|diff|vs\.?|versus)\b.*?\b(v\d+)\b.*?\b(v\d+)", re.I),
     "compare_two_runs", {"baseline_label": "_g1", "candidate_label": "_g2"}),
    (re.compile(r"\b(v\d+)\b.*?\bvs\.?\b.*?\b(v\d+)", re.I),
     "compare_two_runs", {"baseline_label": "_g1", "candidate_label": "_g2"}),
    (re.compile(r"\bcompare\b.*?\b(v\d+)", re.I),
     "compare_two_runs", {"baseline_label": "v1", "candidate_label": "_g1"}),
    # Regressed cases
    (re.compile(r"\bregress|regression\b", re.I), "list_regressed_cases", {}),
    # List runs
    (re.compile(r"\b(list|show)\b.*\bruns?\b", re.I), "list_runs", {}),
    # Case ID lookups. Full "CASE-0056" comes first; the short
    # "case 56" form is the fallback. _g1 is the captured number;
    # the value template "CASE-{0>4}" pads it to 4 digits.
    (re.compile(r"\bCASE-(\d+)\b", re.I),
     "explain_case_failure", {"case_id": "CASE-{_g1:0>4}"}),
    (re.compile(r"\bcase\s+(\d+)\b", re.I),
     "explain_case_failure", {"case_id": "CASE-{_g1:0>4}"}),
    # Run summary for a specific prompt version. Check this AFTER
    # the latest-run pattern so "v3 run summary" doesn't get
    # caught by the latest-run regex.
    (re.compile(r"\b(v\d+)\b.*?\b(?:run|prompt)\b.*\b(?:summary|results?|details?)\b", re.I),
     "get_run_summary", {"prompt_version": "_g1"}),
]


def _fill_args(arg_spec: Mapping[str, str], groups: tuple, question: str) -> dict[str, Any]:
    """Turn a regex-grouped spec into a concrete args dict.

    Placeholder values:
      "_g1", "_g2"           captured group from the regex match
      "literal"              the literal string value
      "TEMPLATE{g1:0>4}"     format-string template; the placeholder
                             refers to the captured group
    """
    out: dict[str, Any] = {}
    for k, v in arg_spec.items():
        if v.startswith("_g"):
            idx = int(v[2:]) - 1
            if idx < len(groups) and groups[idx] is not None:
                out[k] = groups[idx]
        elif "{" in v:
            # Format-string template. The captured group is
            # substituted into the format string.
            try:
                out[k] = v.format(_g1=groups[0] if groups else "")
            except (IndexError, KeyError):
                out[k] = v
        else:
            out[k] = v
    return out


def _heuristic_route(question: str) -> tuple[str, dict[str, Any]] | None:
    """Try to match the question against the pattern table. Returns
    (tool_name, args) or None if no pattern matched.
    """
    for pattern, tool, arg_spec in _PATTERNS:
        m = pattern.search(question)
        if m:
            args = _fill_args(arg_spec, m.groups(), question)
            # Special handling for the case_id pattern.
            if tool == "explain_case_failure" and "case_id" in args:
                # The regex captures just the number, format it.
                if args["case_id"].startswith("CASE-"):
                    pass  # already formatted
                else:
                    args["case_id"] = f"CASE-{args['case_id'].zfill(4)}"
            return tool, args
    return None


def _llm_route(question: str) -> tuple[str, dict[str, Any]] | None:
    """Ask Gemini to pick the right tool. Optional path - only used
    when heuristic routing fails and an LLM is configured.

    We use Gemini's JSON output mode with a constrained prompt that
    forces the model to return {"tool": ..., "args": {...}} or
    {"tool": null}. This is a small, well-defined task - the LLM
    is acting as a classifier, not a free-form agent.
    """
    if not os.environ.get("GEMINI_API_KEY"):
        return None
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        return None

    # Build the tool list for the prompt. We hand-describe each
    # function so the LLM has the signatures available.
    tool_descriptions = "\n".join(
        f"- {name}({', '.join(spec[2].keys()) or 'no args'}): {spec[1]}"
        for name, spec in TOOL_REGISTRY.items()
    )

    prompt = (
        "You are a routing assistant. The user will ask a question "
        "about an LLM eval system. Pick the right tool to call and "
        "extract its arguments. Respond with ONLY a JSON object:\n"
        '{"tool": "<name or null>", "args": {<arg dict>}}\n\n'
        f"Available tools:\n{tool_descriptions}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )

    try:
        client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0,
                response_mime_type="application/json",
            ),
        )
        text = response.text or ""
        parsed = json.loads(text)
        tool = parsed.get("tool")
        args = parsed.get("args", {})
        if not tool or tool not in TOOL_REGISTRY:
            return None
        return tool, args
    except Exception:
        return None


def route(question: str) -> tuple[str, dict[str, Any]]:
    """Route a question to a (tool_name, args) pair.

    Heuristic first; fall back to LLM routing if the question
    doesn't match any pattern. Returns ("none", {}) if neither
    path produces a match.
    """
    h = _heuristic_route(question)
    if h is not None:
        return h
    l = _llm_route(question)
    if l is not None:
        return l
    return "none", {}


def answer(question: str) -> dict[str, Any]:
    """Top-level entry point. Returns a JSON-serializable dict with
    the answer text and the tool that produced it.
    """
    tool, args = route(question)
    if tool == "none" or tool not in TOOL_REGISTRY:
        return {
            "answer": (
                "I couldn't match that to a known query. Try: "
                "'latest run', 'compare v1 and v3', 'which cases regressed', "
                "'CASE-0056', 'drift status', or 'list runs'."
            ),
            "tool": None,
            "args": {},
        }
    try:
        fn = TOOL_REGISTRY[tool][0]
        result = fn(**args)
    except Exception as exc:
        return {
            "answer": f"Tool {tool!r} failed: {exc}",
            "tool": tool,
            "args": args,
        }
    return {
        "answer": result.get("answer", "(no answer)"),
        "tool": tool,
        "args": args,
    }
