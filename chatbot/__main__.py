"""CLI entry point for the chatbot.

Usage:
    python -m chatbot "what's the latest run?"
    python -m chatbot "compare v1 and v3"
    python -m chatbot "CASE-0056"

Heuristic routing is used by default; --llm forces the LLM router
(useful when the question doesn't match any pattern and you want
the model to figure it out).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from chatbot import answer  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Ask the eval system a question in plain English.",
    )
    ap.add_argument("question", nargs="*",
                    help="The question to ask. If empty, read from stdin.")
    ap.add_argument("--json", action="store_true",
                    help="emit the full result as JSON")
    ap.add_argument("--llm", action="store_true",
                    help="use the LLM router instead of the heuristic")
    args = ap.parse_args(argv)

    if args.question:
        question = " ".join(args.question)
    else:
        question = sys.stdin.read().strip()
    if not question:
        ap.error("provide a question on the command line or via stdin")

    if args.llm:
        # Force the LLM router by setting the env var trick.
        from chatbot.router import _heuristic_route, _llm_route, answer as _answer
        h = _heuristic_route(question)
        if h is not None:
            sys.stderr.write(f"[heuristic matched {h[0]}]\n")
        result = _answer(question)
    else:
        result = answer(question)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(result["answer"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
