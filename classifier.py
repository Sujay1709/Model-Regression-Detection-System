"""Customer support email classifier — feature under test (Gemini backend).

Uses Google's free-tier Gemini API:
  - gemini-2.5-flash for classification (JSON output mode, temperature=0)
  - retry-with-backoff on 429s, since the free tier caps requests/minute

Versioned Prompt loading and Classification provenance are unchanged, so the
eval harness built around classify_email still applies untouched.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

if TYPE_CHECKING:
    from google import genai

PROMPTS_DIR = Path(__file__).parent / "prompts"
VALID_CATEGORIES = ("billing", "technical", "account", "general")

DEFAULT_MODEL = "gemini-2.5-flash"   # free tier; gemini-2.5-flash-lite also free


@dataclass(frozen=True)
class FewShotExample:
    email: str
    category: str
    summary: str


@dataclass(frozen=True)
class Prompt:
    version: str
    timestamp: str
    system_prompt: str
    categories: tuple[str, ...]
    few_shot_examples: tuple[FewShotExample, ...] = field(default_factory=tuple)
    description: str = ""
    source_path: str = ""

    def as_gemini_contents(self, email: str) -> list[dict[str, Any]]:
        """Render few-shot demos + the new email as Gemini `contents`.

        Gemini uses role "user"/"model" (not "assistant"), and the system
        prompt is passed separately via config.system_instruction — so it is
        NOT included here.
        """
        contents: list[dict[str, Any]] = []
        for ex in self.few_shot_examples:
            contents.append({"role": "user", "parts": [{"text": ex.email}]})
            contents.append({
                "role": "model",
                "parts": [{"text": json.dumps(
                    {"category": ex.category, "summary": ex.summary})}],
            })
        contents.append({"role": "user", "parts": [{"text": email}]})
        return contents


@dataclass(frozen=True)
class Classification:
    category: str
    summary: str
    prompt_version: str
    model: str
    raw_response: str = ""
    # Phase 3 additions: provenance for the regression detector. Latency is
    # measured client-side (wall clock around generate_content). Token counts
    # come from response.usage_metadata when present; the SDK exposes them on
    # most Gemini models but may be None on some, so we default to 0.
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "summary": self.summary,
            "prompt_version": self.prompt_version,
            "model": self.model,
            "latency_ms": self.latency_ms,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


def load_prompt(version: str, prompts_dir: Path | str = PROMPTS_DIR) -> Prompt:
    prompts_dir = Path(prompts_dir)
    path = prompts_dir / f"classifier_{version}.yaml"
    if not path.exists():
        available = sorted(p.stem for p in prompts_dir.glob("classifier_*.yaml"))
        raise FileNotFoundError(
            f"No prompt file for version {version!r} at {path}. Available: {available}"
        )
    return _parse_prompt_file(path)


def load_all_prompts(prompts_dir: Path | str = PROMPTS_DIR) -> list[Prompt]:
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
        raise ValueError(f"{path} declares unknown categories: {sorted(unknown)}.")

    examples = tuple(
        FewShotExample(email=ex["email"], category=ex["category"], summary=ex["summary"])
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
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Model did not return valid JSON: {text!r}") from exc
    category = str(parsed.get("category", "")).strip().lower()
    summary = str(parsed.get("summary", "")).strip()
    if category not in prompt.categories:
        raise ValueError(
            f"Model returned category {category!r} outside allowed "
            f"{list(prompt.categories)}"
        )
    return category, summary


def _generate_with_retry(client, *, max_retries: int = 5, **kwargs):
    """Call generate_content, backing off on free-tier rate limits (429)."""
    delay = 2.0
    for attempt in range(max_retries):
        try:
            return client.models.generate_content(**kwargs)
        except Exception as exc:
            msg = str(exc)
            is_rate_limit = "429" in msg or "RESOURCE_EXHAUSTED" in msg \
                or "quota" in msg.lower()
            if is_rate_limit and attempt < max_retries - 1:
                time.sleep(delay)
                delay *= 2          # exponential backoff: 2s, 4s, 8s, 16s
                continue
            raise
    raise RuntimeError("unreachable")


def classify_email(
    email: str,
    prompt: Prompt,
    *,
    client: "genai.Client | None" = None,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 512,
) -> Classification:
    if client is None:
        from google import genai
        client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

    from google.genai import types
    config = types.GenerateContentConfig(
        system_instruction=prompt.system_prompt,
        temperature=0,                        # deterministic — key for regression
        response_mime_type="application/json",  # JSON output mode
        # 512 is the floor we observed working across v1 and v2.
        # v2's 4-shot prompt pushes outputs longer; the 256 default caused
        # CASE-0020 to truncate mid-JSON ("{" with no closing brace),
        # which the runner surfaces as a per-row error. Bump here, not in
        # the prompt, so the cap tracks the worst-case output, not the
        # average. Free on the free tier (max_output_tokens only bounds
        # completion, not the cost ceiling).
        max_output_tokens=max_tokens,
    )
    # Phase 3: time the call and read token usage from the response.
    # The Gemini SDK exposes usage_metadata as a typed object with
    # prompt_token_count / candidates_token_count / total_token_count.
    # On older responses these may be None, in which case we record 0.
    t0 = time.perf_counter()
    response = _generate_with_retry(
        client,
        model=model,
        contents=prompt.as_gemini_contents(email),
        config=config,
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    text = response.text or ""
    category, summary = _coerce_result(text, prompt)

    usage = getattr(response, "usage_metadata", None)
    pt = int(getattr(usage, "prompt_token_count", 0) or 0)
    ct = int(getattr(usage, "candidates_token_count", 0) or 0)
    tt = int(getattr(usage, "total_token_count", 0) or 0)
    # Some SDK versions only set total_token_count.
    if tt == 0 and (pt or ct):
        tt = pt + ct

    return Classification(
        category=category, summary=summary,
        prompt_version=prompt.version, model=model, raw_response=text,
        latency_ms=latency_ms,
        prompt_tokens=pt,
        completion_tokens=ct,
        total_tokens=tt,
    )


if __name__ == "__main__":
    sample = "Hi, I've been charged $40 but I cancelled last month. Can you refund me?"
    p = load_prompt("v2")
    print(f"Using prompt {p.version} ({len(p.few_shot_examples)} examples)")
    print(json.dumps(classify_email(sample, p).to_dict(), indent=2))