# Model Regression Detection System

Detects behavioral regressions in an LLM feature when the prompt or model
changes. **Phase 1** defines the feature under test and the versioned-prompt
infrastructure everything else will diff against.

## The feature under test

A customer support email classifier. Given an email, it returns:

- a **category** — one of `billing`, `technical`, `account`, `general`
- a **one-sentence summary** of what the customer wants

It's a single configurable function, `classify_email`, whose behavior is fully
determined by the email text plus an externally-loaded, versioned prompt. That
separation is deliberate: regression detection works by holding the inputs
fixed and varying one thing (prompt version or model), then diffing outputs.

```python
from classifier import load_prompt, classify_email

prompt = load_prompt("v2")                  # load a specific version
result = classify_email("I was charged twice!", prompt)
print(result.category, "-", result.summary)
```

Every `Classification` carries provenance (`prompt_version`, `model`) so any
result is traceable to the exact inputs that produced it.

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

- **v1** — zero-shot baseline, no examples. The regression baseline.
- **v2** — adds four few-shot examples and tie-breaking rules, same output
  contract so diffs against v1 stay meaningful.

## Layout

```
model-regression-detection/
├── prompts/
│   ├── classifier_v1.yaml
│   └── classifier_v2.yaml
├── classifier.py        # loader + the classify_email function
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-...
python classifier.py     # runs a smoke test against prompt v2
```

## Design notes for later phases

- **Label space lives with the prompt.** `categories` is declared in each YAML
  and validated at load time, so a prompt version and its label space can't
  drift apart. Out-of-space labels raise rather than pass silently — a
  regression should surface, not hide.
- **Model is a parameter**, so the same prompt can be swept across models for
  cross-model regression checks, not just across prompt versions.
- **Loader has no API dependency** (the SDK is imported lazily), so prompt
  tooling and future diffing scripts can run without network access.