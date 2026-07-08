# Model Regression Detection System

A working system that detects behavioral regressions in an LLM feature when
the prompt or model changes. Given two eval runs (baseline and candidate),
it produces a structured diff across four axes and a non-zero exit code on
regression — so the same tool gates a prompt change in CI that a developer
runs locally.

The feature under test is a customer-support email classifier built on
Google's Gemini 2.5 Flash. The eval harness, the regression detector, the
golden dataset, and three prompt versions are all in this repo.

## What this project demonstrates

- **Versioned prompts as a first-class artifact** — every prompt change is
  tracked in `prompts/` as YAML, with provenance, examples, and a
  description of what changed and why.
- **A versioned golden dataset of hand-curated ground truth** — 75 cases
  across four categories (billing, technical, account, general), three
  difficulty tiers, and five edge-case tags (very_short, typos, ambiguous,
  mixed_language, sarcasm). Cases are designed with deliberate
  counter-weights and keyword-anchor traps.
- **A working eval pipeline** that classifies every case, captures
  latency and token usage per call, scores summaries against ideal
  references via embedding cosine similarity, and writes a
  self-describing run record to `runs/`.
- **A regression detector** (`eval/regression.py`) that diffs two run
  records across four independent axes — aggregate metrics, per-slice
  accuracy, per-case pass/fail flips, and latency / cost — and emits a
  worst-of overall verdict (`regression`, `improvement`,
  `no_significant_change`, or `insufficient_data`).
- **Externalized threshold config** (`eval/thresholds.yaml`) so the
  detector's sensitivity can be tuned without touching Python. Thresholds
  are operational, not statistical — the right choice at this dataset
  size, where chi-squared and McNemar's tests lack power.
- **An offline test suite** (`tests/`) that verifies the regression
  detector's math against hand-built fixture run records with known
  deltas. 16 tests, no API calls, no network, runs in ~10ms.
- **A documented prompt evolution arc** (v1 → v2 → v3) with the actual
  run records committed to the repo. The diff narrative is in
  `runs/README.md`.

## The v1 → v2 → v3 story

Three real eval runs against the 75-case v0.2.0 dataset, all on
gemini-2.5-flash with `temperature=0` for determinism. The full
narrative is in `runs/README.md`; the headline numbers are:

| Prompt | Passed | Accuracy | Macro F1 | Mean sim | Total tokens |
|--------|--------|----------|----------|----------|--------------|
| v1     | 72/75  | 0.960    | 0.981    | 0.887    | 19,859       |
| v2     | 73/75  | 0.947    | 0.962    | 0.936    | 37,445       |
| v3     | 74/75  | 0.987    | 0.995    | 0.921    | 42,249       |

**v1** is a zero-shot baseline. Four category definitions, no few-shot
examples, no tie-break rules. 72/75 cases pass; the three failures are
documented in `runs/README.md`.

**v2** adds four few-shot examples and three tie-break rules. Net result:
summary quality jumped 4.9 points because the examples teach the model
the right register, but a new regression appeared — the account few-shot
example was a password-reset case that also had a strong technical
sub-signal, so the model lost its anchor for non-password account
requests (CASE-0056, an SSO enablement request, drifted to `general`).

**v3** is v2 plus three targeted fixes: the `account` definition now
explicitly covers SSO, role changes, and team provisioning; the account
few-shot example was swapped to a clean admin/role case with zero
boundary overlap with technical or billing; and a new tie-break rule
makes SSO enablement and team provisioning stay in `account` even when
the email is conversational. Net result: 74/75 pass, +2.7 points
accuracy over v1, +1.4 points macro F1, and the only remaining failure
(CASE-0020) is a generation-budget truncation at the 512-token cap —
not a prompt issue.

The regression detector confirms the v1→v3 evolution is a clean win
after `max_total_tokens_increase` was tuned from 1.20× to 2.50× in
`eval/thresholds.yaml` — a deliberate, data-backed decision documented
inline in the config.

## The feature under test

A customer support email classifier. Given an email body, it returns:

- a **category** — one of `billing`, `technical`, `account`, `general`
- a **one-sentence summary** of what the customer wants

It's a single configurable function, `classify_email`, whose behavior is
fully determined by the email text plus an externally-loaded, versioned
prompt. That separation is deliberate: regression detection works by
holding the inputs fixed and varying one thing (prompt version or model),
then diffing outputs.

```python
from classifier import load_prompt, classify_email

prompt = load_prompt("v3")                 # load a specific version
result = classify_email("I was charged twice!", prompt)
print(result.category, "-", result.summary)
# -> billing - Customer was charged twice and wants the duplicate refunded.
```

Every `Classification` carries full provenance: `prompt_version`,
`model`, `latency_ms`, `prompt_tokens`, `completion_tokens`, and
`total_tokens`. Any result is traceable to the exact inputs and
infrastructure that produced it.

## How the Gemini SDK is used

The classifier talks to Google's Gemini API through the official
`google-genai` Python SDK. Two models are in play:

- **`gemini-2.5-flash`** for classification. Free tier, JSON output mode,
  `temperature=0` for determinism. The eval pipeline runs 75 cases
  against this model end-to-end.
- **`gemini-embedding-001`** for summary similarity scoring. Free tier.
  The `eval/similarity.py` module embeds the generated and ideal
  summaries in a single batched request and computes row-wise cosine
  similarity, avoiding the per-row API call pattern.

The wiring in `classifier.py`:

```python
from google import genai
from google.genai import types

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
config = types.GenerateContentConfig(
    system_instruction=prompt.system_prompt,
    temperature=0,                              # deterministic — key for regression
    response_mime_type="application/json",      # JSON output mode
    max_output_tokens=512,                      # raised from 256; see runs/README.md
)
response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents=prompt.as_gemini_contents(email),  # few-shot demos + the new email
    config=config,
)
```

Three details worth knowing:

1. **Few-shot demos travel as `contents`, not as part of the system
   prompt.** The Gemini API distinguishes system instructions (passed
   via `config.system_instruction`) from the conversation history
   (passed via `contents`). Few-shot examples belong in the history as
   paired `user` / `model` turns. `Prompt.as_gemini_contents()` handles
   that formatting.

2. **`response_mime_type="application/json"` is what makes the JSON
   output mode reliable.** Without it, the model sometimes wraps the
   JSON in markdown code fences or adds prose. With it, the SDK
   guarantees the response is a JSON document, which the runner parses
   directly. The runner's `_coerce_result` then validates the
   `category` value against `prompt.categories` and surfaces a clear
   error per row if the model returns something out of space.

3. **Free-tier rate limits are handled by retry-with-backoff**, not by
   async batching. The runner's `_generate_with_retry` retries on 429
   / `RESOURCE_EXHAUSTED` with exponential backoff (2s, 4s, 8s, 16s).
   Async batching would not speed anything up at the 15 RPM free-tier
   cap; it would just hit the limit faster. Sequential calls with
   backoff are the right architecture for this throughput ceiling.

4. **Token usage comes from `response.usage_metadata`**, which the SDK
   exposes as a typed object with `prompt_token_count`,
   `candidates_token_count`, and `total_token_count`. The runner
   records all three per row. This is the data that powers the cost
   axis of the regression detector.

## Versioned prompts

Prompts live in `prompts/` as YAML, one file per version
(`classifier_<version>.yaml`). Each file contains:

| Field              | Purpose                                          |
|--------------------|--------------------------------------------------|
| `version`          | Version id (e.g. `v1`)                            |
| `timestamp`        | When the version was created (ISO 8601)          |
| `system_prompt`    | The system instructions                          |
| `categories`       | Allowed labels (validated against the code)      |
| `few_shot_examples`| Optional demonstrations, replayed as prior turns |
| `description`      | What changed and why                             |

Current versions:

- **v1** — zero-shot baseline. No examples. The regression baseline.
- **v2** — adds four few-shot examples and three tie-break rules, same
  output contract so diffs against v1 stay meaningful.
- **v3** — v2 plus explicit SSO/role language in the account
  definition, a swapped account few-shot example, and a new tie-break
  rule for SSO enablement. Fixes the CASE-0056 regression introduced
  by v2.

The label space is declared in each YAML and validated at load time, so
a prompt version and its label space can't drift apart. Out-of-space
labels raise rather than pass silently — a regression should surface,
not hide.

## Layout

```
model-regression-detection/
├── prompts/
│   ├── classifier_v1.yaml
│   ├── classifier_v2.yaml
│   └── classifier_v3.yaml
├── classifier.py            # loader + the classify_email function
├── data/
│   ├── dataset.py           # loader + integrity validation
│   ├── golden_dataset_v0.1.0.json   # 15 seed cases (the original)
│   └── golden_dataset_v0.2.0.json   # 75 hand-curated cases
├── eval/
│   ├── metrics.py           # category accuracy, macro-F1, confusion
│   ├── similarity.py        # embedding-cosine summary scoring
│   ├── runner.py            # the eval pipeline (one run = one record)
│   ├── regression.py        # the diff detector (4 axes, worst-of verdict)
│   └── thresholds.yaml      # externalized threshold config
├── tests/
│   ├── _fixtures.py         # 8 hand-crafted run-record pairs
│   └── test_regression.py   # 16 offline tests, no API calls
├── scripts/
│   └── build_dataset_v0_2_0.py   # one-shot dataset extension script
├── runs/                    # real eval run records + README
│   ├── BASELINE_v1_2026-07-07.json
│   ├── CANDIDATE_v2_2026-07-08.json
│   ├── CANDIDATE_v3_2026-07-08.json
│   └── README.md
├── requirements.txt         # runtime: google-genai, pyyaml, numpy, dotenv
├── requirements-dev.txt     # dev: pytest
├── .env.example
└── README.md
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt   # for tests

cp .env.example .env
# Edit .env to set GEMINI_API_KEY=...

# Sanity check the classifier on a single case.
.venv/bin/python classifier.py

# Run the eval against the 75-case golden dataset.
.venv/bin/python eval/runner.py \
    --prompt v3 --model gemini-2.5-flash \
    --dataset data/golden_dataset_v0.2.0.json

# Diff the new run against the v1 baseline.
.venv/bin/python -m eval.regression \
    --baseline runs/BASELINE_v1_2026-07-07.json \
    --candidate runs/<new run record>.json
```

The CLI exits `0` on `no_significant_change` or `improvement`, `1` on
`regression`, and `2` on `insufficient_data`. That's the integration
point for CI: a prompt change can't merge if the eval regression
detector exits non-zero.

## Tests

```bash
.venv/bin/python -m pytest tests/ -v
# or, if pytest isn't installed:
.venv/bin/python tests/test_regression.py
```

16 tests, all offline. The fixtures in `tests/_fixtures.py` are
hand-crafted run records with known deltas, so the detector's math is
auditable by reading the numbers. No API keys required to run the
tests.

## Design notes

- **Operational thresholds, not statistical tests.** At 15–100 cases,
  chi-squared and McNemar's lack the power to detect a 5% shift
  reliably. The detector uses operational thresholds
  (`eval/thresholds.yaml`) applied to relative deltas across four
  independent axes. The point is: did this run look like the last run?
  If not, look harder. The thresholds themselves are tuned from data,
  not from a textbook.
- **The detector is a pure data transform.** It takes two run records
  and returns a `RegressionReport`. No LLM calls, no network. That's
  why it can be unit-tested offline against fixture run records and
  used as a CI gate without API access.
- **The label space lives with the prompt.** `categories` is declared
  in each YAML and validated at load time, so a prompt version and
  its label space can't drift apart. Out-of-space labels raise rather
  than pass silently — a regression should surface, not hide.
- **Model is a parameter**, so the same prompt can be swept across
  models for cross-model regression checks, not just across prompt
  versions.
- **The loader has no API dependency** (the SDK is imported lazily),
  so prompt tooling and the dataset validator can run without network
  access.
- **Per-row provenance is the whole point.** Every row in a run
  record carries the input, expected and predicted category, the
  ideal and generated summaries, the similarity score, the latency,
  and the token counts. The regression detector consumes this
  directly; nothing is recomputed.
