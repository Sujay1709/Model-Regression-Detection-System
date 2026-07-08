"""Golden dataset loader + integrity validation.

The dataset is human-authored ground truth. This module only *reads and
validates* it — it never generates cases. Run `python dataset.py` to lint the
file before every eval run so a malformed or drifting dataset fails loudly.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).parent

VALID_CATEGORIES = ("billing", "technical", "account", "general")
VALID_DIFFICULTIES = ("easy", "medium", "hard")
VALID_EDGE_TAGS = (
    "none", "ambiguous", "very_short", "typos", "mixed_language", "sarcasm",
)


@dataclass(frozen=True)
class TestCase:
    id: str
    input: str
    expected_category: str
    ideal_summary: str
    expected_difficulty: str
    edge_case_tags: tuple[str, ...]
    notes: str


@dataclass(frozen=True)
class GoldenDataset:
    version: str
    created: str
    cases: tuple[TestCase, ...]

    def by_difficulty(self, level: str) -> list[TestCase]:
        return [c for c in self.cases if c.expected_difficulty == level]

    def with_tag(self, tag: str) -> list[TestCase]:
        return [c for c in self.cases if tag in c.edge_case_tags]


def load_dataset(path: str | Path) -> GoldenDataset:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    cases, seen_ids = [], set()
    errors = []
    for i, raw in enumerate(data.get("cases", [])):
        cid = raw.get("id", f"<index {i}>")
        if cid in seen_ids:
            errors.append(f"{cid}: duplicate id")
        seen_ids.add(cid)
        if raw.get("expected_category") not in VALID_CATEGORIES:
            errors.append(f"{cid}: bad category {raw.get('expected_category')!r}")
        if raw.get("expected_difficulty") not in VALID_DIFFICULTIES:
            errors.append(f"{cid}: bad difficulty {raw.get('expected_difficulty')!r}")
        for t in raw.get("edge_case_tags", []):
            if t not in VALID_EDGE_TAGS:
                errors.append(f"{cid}: unknown edge tag {t!r}")
        if not raw.get("ideal_summary", "").strip():
            errors.append(f"{cid}: empty ideal_summary")
        if not raw.get("notes", "").strip():
            errors.append(f"{cid}: empty notes (every case must justify itself)")
        cases.append(
            TestCase(
                id=cid,
                input=raw["input"],
                expected_category=raw["expected_category"],
                ideal_summary=raw["ideal_summary"],
                expected_difficulty=raw["expected_difficulty"],
                edge_case_tags=tuple(raw.get("edge_case_tags", [])),
                notes=raw.get("notes", ""),
            )
        )

    if errors:
        raise ValueError("Dataset validation failed:\n  - " + "\n  - ".join(errors))

    return GoldenDataset(
        version=data["dataset_version"], created=data["created"], cases=tuple(cases)
    )


if __name__ == "__main__":
    files = sorted(DATA_DIR.glob("golden_dataset_*.json"))
    if not files:
        raise SystemExit("No dataset file found in data/")
    ds = load_dataset(files[-1])
    print(f"Loaded {files[-1].name}  (v{ds.version})")
    print(f"  cases: {len(ds.cases)}")
    print(f"  by category:   {dict(Counter(c.expected_category for c in ds.cases))}")
    print(f"  by difficulty: {dict(Counter(c.expected_difficulty for c in ds.cases))}")
    tags = Counter(t for c in ds.cases for t in c.edge_case_tags)
    print(f"  edge tags:     {dict(tags)}")
    print("Validation: OK")