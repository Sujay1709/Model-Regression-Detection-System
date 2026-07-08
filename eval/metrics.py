"""Category classification metrics.

Plain arithmetic over (expected, predicted) label pairs — no API calls, so it's
fully unit-testable offline. Hand-rolled (no sklearn dependency) so the F1 math
is visible; swap in sklearn.metrics later if you want the standard report.
"""

from __future__ import annotations

from dataclasses import dataclass

CATEGORIES = ("billing", "technical", "account", "general")


@dataclass(frozen=True)
class CategoryMetrics:
    accuracy: float
    macro_f1: float                          # mean of per-class f1; headline number
    per_class: dict[str, dict[str, float]]   # {cat: {precision, recall, f1, support}}
    confusion: dict[str, dict[str, int]]     # confusion[expected][predicted] = count

    def to_dict(self) -> dict:
        return {
            "accuracy": self.accuracy,
            "macro_f1": self.macro_f1,
            "per_class": self.per_class,
            "confusion": self.confusion,
        }


def accuracy(expected: list[str], predicted: list[str]) -> float:
    """Fraction of exact category matches."""
    if len(expected) != len(predicted):
        raise ValueError("expected and predicted must be the same length")
    if not expected:
        return 0.0
    correct = sum(1 for e, p in zip(expected, predicted) if e == p)
    return correct / len(expected)


def confusion_matrix(
    expected: list[str], predicted: list[str]
) -> dict[str, dict[str, int]]:
    """confusion[true_label][predicted_label] = count.

    The single most useful diagnostic: shows WHICH boundary leaks (e.g. billing
    rows landing in account), not just that accuracy fell.
    """
    if len(expected) != len(predicted):
        raise ValueError("expected and predicted must be the same length")
    matrix = {c: {c2: 0 for c2 in CATEGORIES} for c in CATEGORIES}
    for e, p in zip(expected, predicted):
        # Tolerate an out-of-space label by bucketing it so it still shows up as
        # an error rather than crashing the run.
        if e not in matrix:
            matrix[e] = {c2: 0 for c2 in CATEGORIES}
        if p not in matrix[e]:
            matrix[e][p] = 0
        matrix[e][p] += 1
    return matrix


def precision_recall_f1(
    matrix: dict[str, dict[str, int]], cat: str
) -> dict[str, float]:
    """One-vs-rest precision/recall/F1 for a single category."""
    tp = matrix.get(cat, {}).get(cat, 0)
    # predicted `cat` but the true label was something else
    fp = sum(row.get(cat, 0) for true_lbl, row in matrix.items() if true_lbl != cat)
    # true label was `cat` but predicted something else
    fn = sum(count for pred, count in matrix.get(cat, {}).items() if pred != cat)
    support = tp + fn

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {"precision": precision, "recall": recall, "f1": f1, "support": support}


def compute_category_metrics(
    expected: list[str], predicted: list[str]
) -> CategoryMetrics:
    """Assemble accuracy + macro-F1 + per-class P/R/F1 + confusion matrix."""
    matrix = confusion_matrix(expected, predicted)
    per_class = {cat: precision_recall_f1(matrix, cat) for cat in CATEGORIES}
    macro_f1 = sum(m["f1"] for m in per_class.values()) / len(CATEGORIES)
    return CategoryMetrics(
        accuracy=accuracy(expected, predicted),
        macro_f1=macro_f1,
        per_class=per_class,
        confusion=matrix,
    )


# --- how the runner consumes this ---------------------------------------------
# expected  = [case.expected_category for case in dataset.cases]
# predicted = [result.category        for result in results]
# metrics   = compute_category_metrics(expected, predicted)
# metrics.accuracy, metrics.macro_f1, metrics.per_class["billing"]["f1"]