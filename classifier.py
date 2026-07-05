"""Customer support email classifier — feature under test.

Phase 1 of the Model Regression Detection System.

The classifier is a single configurable function, `classify_email`, whose
behavior is fully determined by:
  - the email text, and
  - a versioned Prompt loaded from /prompts/*.yaml.

Keeping the prompt external and versioned is what makes regression detection
possible later: you re-run the same emails against different prompt versions
(or different models) and diff the outputs.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING:
    from anthropic import Anthropic

# Directory that holds the versioned prompt YAML files.
PROMPTS_DIR = Path(__file__).parent / "prompts"

# The label space the system is built around. Also declared in each prompt
# YAML; validated against it at load time so code and prompt can't silently
# drift apart.
VALID_CATEGORIES = ("billing", "technical", "account", "general")

DEFAULT_MODEL = "claude-sonnet-4-6"


@dataclass(frozen=True)
class FewShotExample:
    email: str
    category: str
    summary: str


@dataclass(frozen=True)
class Prompt:
    """A single versioned prompt, parsed from a YAML file."""

    version: str
    timestamp: str
    system_prompt: str
    categories: tuple[str, ...]
    few_shot_examples: tuple[FewShotExample, ...] = field(default_factory=tuple)
    description: str = ""
    source_path: str = ""

    def as_messages(self, email: str) -> list[dict[str, Any]]:
        """Render this prompt + a new email into the messages array.

        Few-shot examples are replayed as prior user/assistant turns so the
        model treats them as demonstrations rather than instructions.
        """
        messages: list[dict[str, Any]] = []
        for ex in self.few_shot_examples:
            messages.append({"role": "user", "content": ex.email})
            messages.append(
                {
                    "role": "assistant",
                    "content": json.dumps(
                        {"category": ex.category, "summary": ex.summary}
                    ),
                }
            )
        messages.append({"role": "user", "content": email})
        return messages


@dataclass(frozen=True)
class Classification:
    """Structured result of classifying one email."""

    category: str
    summary: str
    # Provenance — which prompt/model produced this. Essential for regression
    # reports so every result is traceable to its inputs.
    prompt_version: str
    model: str
    raw_response: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "summary": self.summary,
            "prompt_version": self.prompt_version,
            "model": self.model,
        }


def load_prompt(version: str, prompts_dir: Path | str = PROMPTS_DIR) -> Prompt:
    """Load a prompt by version id, e.g. load_prompt("v1").

    Looks for `<prompts_dir>/classifier_<version>.yaml`.
    """
    prompts_dir = Path(prompts_dir)
    path = prompts_dir / f"classifier_{version}.yaml"
    if not path.exists():
        available = sorted(p.stem for p in prompts_dir.glob("classifier_*.yaml"))
        raise FileNotFoundError(
            f"No prompt file for version {version!r} at {path}. "
            f"Available: {available}"
        )
    return _parse_prompt_file(path)


def load_all_prompts(prompts_dir: Path | str = PROMPTS_DIR) -> list[Prompt]:
    """Load every prompt version, sorted by version id. Useful for sweeps."""
    prompts_dir = Path(prompts_dir)
    prompts = [_parse_prompt_file(p) for p in prompts_dir.glob("classifier_*.yaml")]
    return sorted(prompts, key=lambda p: p.version)


def _parse_prompt_file(path: Path) -> Prompt:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    required = {"version", "timestamp", "system_prompt"}
    missing = required - data.keys()
    if missing:
        raise ValueError(f"{path} is missing required keys: {sorted(missing)}")

    categories = tuple(data.get("categories", VALID_CATEGORIES))
    unknown = set(categories) - set(VALID_CATEGORIES)
    if unknown:
        raise ValueError(
            f"{path} declares categories not known to the code: {sorted(unknown)}. "
            f"Update VALID_CATEGORIES or fix the prompt."
        )

    examples = tuple(
        FewShotExample(
            email=ex["email"], category=ex["category"], summary=ex["summary"]
        )
        for ex in (data.get("few_shot_examples") or [])
    )

    return Prompt(
        version=str(data["version"]),
        timestamp=str(data["timestamp"]),
        system_prompt=data["system_prompt"],
        categories=categories,
        few_shot_examples=examples,
        description=data.get("description", "").strip(),
        source_path=str(path),
    )


def _coerce_result(text: str, prompt: Prompt) -> tuple[str, str]:
    """Parse the model's JSON response, tolerating stray markdown fences."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        # Drop a leading ```json / ``` fence and its closing counterpart.
        cleaned = cleaned.split("\n", 1)[-1]
        cleaned = cleaned.rsplit("```", 1)[0].strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Model did not return valid JSON: {text!r}") from exc

    category = str(parsed.get("category", "")).strip().lower()
    summary = str(parsed.get("summary", "")).strip()

    if category not in prompt.categories:
        # Don't silently accept an out-of-space label — that would mask a
        # regression rather than surface it.
        raise ValueError(
            f"Model returned category {category!r} outside allowed "
            f"{list(prompt.categories)}"
        )
    return category, summary


def classify_email(
    email: str,
    prompt: Prompt,
    *,
    client: "Anthropic | None" = None,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 256,
) -> Classification:
    """Classify a single support email.

    Args:
        email: Raw email body.
        prompt: A loaded, versioned Prompt (see `load_prompt`).
        client: Optional Anthropic client (injected for testing / reuse).
        model: Model id — configurable so the same prompt can be run across
            models for cross-model regression checks.
        max_tokens: Cap on the response length.

    Returns:
        A Classification carrying the category, summary, and full provenance.
    """
    if client is None:
        from anthropic import Anthropic

        client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=prompt.system_prompt,
        messages=prompt.as_messages(email),
    )
    text = "".join(block.text for block in response.content if block.type == "text")

    category, summary = _coerce_result(text, prompt)
    return Classification(
        category=category,
        summary=summary,
        prompt_version=prompt.version,
        model=model,
        raw_response=text,
    )


if __name__ == "__main__":
    # Tiny smoke test. Requires ANTHROPIC_API_KEY to be set.
    sample = "Hi, I've been charged $40 but I cancelled last month. Can you refund me?"
    p = load_prompt("v2")
    print(f"Using prompt {p.version} ({len(p.few_shot_examples)} examples)")
    result = classify_email(sample, p)
    print(json.dumps(result.to_dict(), indent=2))