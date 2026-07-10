"""Function-calling chatbot over the eval system.

A small natural-language interface that maps questions to typed
function calls against the existing data layer. The LLM's job is to
pick the right function and extract the arguments; the functions
themselves return structured data; the LLM turns the structured
data into a one-paragraph answer.

This is intentionally NOT a free-form Q&A agent. The point is that
every answer is a real query against the system's data, not a
hallucination. The bounded function surface is what makes the
chatbot trustworthy in production.

Available functions (see chatbot.tools for the registry):
  get_latest_run
  get_run_summary
  list_runs
  list_regressed_cases
  compare_two_runs
  explain_case_failure
  get_drift_status
  get_dataset_case
"""

from chatbot.router import answer, route  # noqa: E402, F401
__all__ = ["answer", "route"]
