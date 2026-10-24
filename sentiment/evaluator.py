"""Sentiment evaluation: precision, recall, F1, confusion matrix on a gold set.

All metrics are computed by hand with no extra dependencies.
"""
from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

from core.contracts import Sentiment

logger = logging.getLogger(__name__)

# Row/column order for the confusion matrix (the extra column is ``unknown``).
_CLASSES: List[Sentiment] = [
    Sentiment.POSITIVE,
    Sentiment.NEUTRAL,
    Sentiment.NEGATIVE,
]
_CLASS_NAMES: List[str] = ["positive", "neutral", "negative"]
_VALID_GOLD_LABELS = frozenset(_CLASS_NAMES)


def evaluate_sentiment(
    gold_path: Path,
    predict_fn: Callable[[List[str]], List[Tuple[Sentiment, float]]],
) -> Dict[str, Any]:
    """Evaluate sentiment predictions against a hand-labelled gold dataset.

    The gold CSV must contain at least the columns
    ``review_id``, ``review_text``, ``gold_sentiment``.

    Gold rows whose label is not exactly ``positive / neutral / negative``
    (after trimming and lower-casing) or whose text is empty are excluded and
    counted in ``skipped_invalid_gold``.

    Predictions of ``UNKNOWN`` count as wrong (recall drops) but are never
    counted as a predicted class (precision is not affected).

    Returns a single plain dict.
    """
    gold_path = Path(gold_path)

    # ---- read gold data ----
    review_ids: List[str] = []
    texts: List[str] = []
    gold_labels: List[Sentiment] = []
    skipped_ids: List[str] = []

    with open(gold_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rid = row["review_id"].strip()
            text = (row.get("review_text") or "").strip()
            raw_label = (row.get("gold_sentiment") or "").strip().lower()

            if raw_label not in _VALID_GOLD_LABELS or not text:
                skipped_ids.append(rid)
                continue

            review_ids.append(rid)
            texts.append(text)
            gold_labels.append(Sentiment(raw_label))

    # ---- predict ----
    predictions = predict_fn(texts)
    pred_labels = [p[0] for p in predictions]

    # ---- confusion matrix: 3 rows × 4 cols (pos, neu, neg, unknown) ----
    confusion: List[List[int]] = [[0, 0, 0, 0] for _ in range(3)]

    for gold, pred in zip(gold_labels, pred_labels):
        row_idx = _CLASSES.index(gold)
        if pred == Sentiment.UNKNOWN:
            confusion[row_idx][3] += 1
        else:
            col_idx = _CLASSES.index(pred)
            confusion[row_idx][col_idx] += 1

    # ---- per-class metrics ----
    per_class: Dict[str, Dict[str, float]] = {}
    f1_values: List[float] = []
    total_correct = 0
    total_count = len(gold_labels)

    for i, cls_name in enumerate(_CLASS_NAMES):
        tp = confusion[i][i]
        support = sum(confusion[i])  # includes unknowns

        # FP: other-class golds predicted as this class (UNKNOWN never counted)
        fp = sum(confusion[j][i] for j in range(3) if j != i)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / support if support > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        per_class[cls_name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
        f1_values.append(f1)
        total_correct += tp

    accuracy = total_correct / total_count if total_count > 0 else 0.0
    macro_f1 = sum(f1_values) / len(f1_values) if f1_values else 0.0
    unknown_count = sum(row[3] for row in confusion)

    return {
        "per_class": per_class,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "confusion_matrix": confusion,
        "unknown_count": unknown_count,
        "total_evaluated": total_count,
        "skipped_invalid_gold": {
            "count": len(skipped_ids),
            "review_ids": skipped_ids,
        },
    }


def print_evaluation_report(result: Dict[str, Any]) -> str:
    """Format the evaluation result as a human-readable table.

    Prints the report and returns the formatted string.
    """
    lines: List[str] = []
    lines.append("=" * 64)
    lines.append("  Sentiment Evaluation Report")
    lines.append("=" * 64)
    lines.append("")

    # per-class table
    lines.append(
        f"{'Class':<12} {'Precision':>10} {'Recall':>10} "
        f"{'F1':>10} {'Support':>10}"
    )
    lines.append("-" * 54)
    for cls_name in _CLASS_NAMES:
        m = result["per_class"][cls_name]
        lines.append(
            f"{cls_name:<12} {m['precision']:>10.4f} {m['recall']:>10.4f} "
            f"{m['f1']:>10.4f} {int(m['support']):>10}"
        )
    lines.append("-" * 54)
    lines.append(
        f"{'Accuracy':<12} {'':>10} {'':>10} "
        f"{result['accuracy']:>10.4f} {result['total_evaluated']:>10}"
    )
    lines.append(
        f"{'Macro F1':<12} {'':>10} {'':>10} "
        f"{result['macro_f1']:>10.4f}"
    )
    lines.append("")

    # confusion matrix
    col_labels = _CLASS_NAMES + ["unknown"]
    lines.append("Confusion Matrix (rows = gold, cols = predicted):")
    header = f"{'':>12}" + "".join(f"{c:>10}" for c in col_labels)
    lines.append(header)
    for i, cls_name in enumerate(_CLASS_NAMES):
        row_str = f"{cls_name:>12}" + "".join(
            f"{v:>10}" for v in result["confusion_matrix"][i]
        )
        lines.append(row_str)
    lines.append("")

    lines.append(f"Unknown predictions: {result['unknown_count']}")

    skipped = result["skipped_invalid_gold"]
    lines.append(f"Skipped invalid gold rows: {skipped['count']}")
    if skipped["review_ids"]:
        lines.append(f"  IDs: {', '.join(skipped['review_ids'])}")

    lines.append("=" * 64)

    report = "\n".join(lines)
    print(report)
    return report
