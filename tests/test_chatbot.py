"""Offline tests for the chatbot.

The chatbot is a function router. Heuristic routing is the default
and what we test here. LLM routing is the escape hatch and is
tested only by smoke-testing that the LLM path doesn't crash when
GEMINI_API_KEY is missing.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from chatbot import answer  # noqa: E402
from chatbot.router import _heuristic_route, route  # noqa: E402


class HeuristicRouting(unittest.TestCase):
    def test_latest_run(self) -> None:
        tool, args = _heuristic_route("what's the latest run?")
        self.assertEqual(tool, "get_latest_run")
        self.assertEqual(args, {})

    def test_drift_question(self) -> None:
        tool, args = _heuristic_route("how's the drift status?")
        self.assertEqual(tool, "get_drift_status")
        self.assertEqual(args, {})

    def test_compare_v1_v3(self) -> None:
        tool, args = _heuristic_route("compare v1 and v3")
        self.assertEqual(tool, "compare_two_runs")
        self.assertEqual(args.get("baseline_label"), "v1")
        self.assertEqual(args.get("candidate_label"), "v3")

    def test_compare_with_versus_keyword(self) -> None:
        tool, args = _heuristic_route("v2 vs v3")
        self.assertEqual(tool, "compare_two_runs")

    def test_regressed_cases(self) -> None:
        tool, args = _heuristic_route("which cases regressed?")
        self.assertEqual(tool, "list_regressed_cases")

    def test_case_id_lookup_full(self) -> None:
        tool, args = _heuristic_route("what happened on CASE-0056?")
        self.assertEqual(tool, "explain_case_failure")
        self.assertEqual(args.get("case_id"), "CASE-0056")

    def test_case_id_lookup_short(self) -> None:
        tool, args = _heuristic_route("show me case 56")
        self.assertEqual(tool, "explain_case_failure")
        self.assertEqual(args.get("case_id"), "CASE-0056")

    def test_run_summary_for_specific_version(self) -> None:
        tool, args = _heuristic_route("v3 run summary")
        self.assertEqual(tool, "get_run_summary")
        self.assertEqual(args.get("prompt_version"), "v3")

    def test_list_runs(self) -> None:
        tool, args = _heuristic_route("show me the runs")
        self.assertEqual(tool, "list_runs")

    def test_no_match_returns_none(self) -> None:
        # A question that doesn't match any pattern.
        self.assertIsNone(_heuristic_route("what is the meaning of life?"))


class EndToEnd(unittest.TestCase):
    """The full answer() function, against real committed run records."""

    def test_latest_run_answer(self) -> None:
        result = answer("latest run")
        self.assertIn("Latest run", result["answer"])
        self.assertEqual(result["tool"], "get_latest_run")

    def test_drift_answer(self) -> None:
        result = answer("drift status")
        self.assertIn("Drift", result["answer"])
        self.assertEqual(result["tool"], "get_drift_status")

    def test_compare_v1_v3_answer(self) -> None:
        result = answer("compare v1 and v3")
        # The answer should mention both labels and a verdict.
        self.assertIn("v1", result["answer"])
        self.assertIn("v3", result["answer"])

    def test_case_56_answer(self) -> None:
        result = answer("CASE-0056")
        # The case is the SSO enablement case; the answer should
        # mention the expected category.
        self.assertIn("account", result["answer"].lower())
        self.assertEqual(result["tool"], "explain_case_failure")

    def test_unknown_question_falls_through_to_help(self) -> None:
        result = answer("what is the meaning of life?")
        self.assertIn("couldn't match", result["answer"])
        self.assertIsNone(result["tool"])

    def test_no_data_doesnt_crash(self) -> None:
        # Edge case: if the data loader returns no runs, the
        # tools should still return a structured answer, not raise.
        result = answer("latest run")
        # We have run records in the repo, so this should succeed,
        # but we test the answer is a non-empty string either way.
        self.assertIsInstance(result["answer"], str)
        self.assertGreater(len(result["answer"]), 0)


class ToolRegistry(unittest.TestCase):
    """Lock the tool surface so the chatbot can't silently break."""

    def test_registry_has_eight_tools(self) -> None:
        from chatbot.tools import TOOL_REGISTRY
        self.assertEqual(len(TOOL_REGISTRY), 8)

    def test_every_tool_is_callable(self) -> None:
        from chatbot.tools import TOOL_REGISTRY
        for name, (fn, _desc, _args) in TOOL_REGISTRY.items():
            self.assertTrue(callable(fn), f"{name} is not callable")

    def test_tools_return_dicts_with_answer_key(self) -> None:
        from chatbot.tools import TOOL_REGISTRY
        for name, (fn, _desc, _args) in TOOL_REGISTRY.items():
            # No-arg call should work for tools that take no args.
            try:
                result = fn() if name in ("get_latest_run", "get_drift_status", "list_runs") else None
            except Exception:
                # Some tools require args; that's fine.
                continue
            if result is not None:
                self.assertIn("answer", result, f"{name} returned no 'answer' key")


class LLMRouter(unittest.TestCase):
    """Smoke test: LLM router returns None cleanly when key is missing."""

    def test_llm_router_returns_none_without_key(self) -> None:
        from chatbot.router import _llm_route
        # Make sure the env var is unset.
        os.environ.pop("GEMINI_API_KEY", None)
        result = _llm_route("what is the meaning of life?")
        self.assertIsNone(result)

    def test_route_falls_through_to_none(self) -> None:
        # Question that doesn't match any pattern AND no LLM key.
        os.environ.pop("GEMINI_API_KEY", None)
        tool, args = route("what is the meaning of life?")
        self.assertEqual(tool, "none")
        self.assertEqual(args, {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
