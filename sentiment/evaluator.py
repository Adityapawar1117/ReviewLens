"""Model evaluation producing precision, recall, F1, and confusion matrix on gold set."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

from core.contracts import Sentiment


def evaluate_sentiment(
    gold_path: Path,
    predict_fn: Callable[[List[str]], List[Tuple[Sentiment, float]]],
) -> Dict[str, Any]:
    """Evaluate sentiment predictions against a hand-labelled gold dataset."""
    raise NotImplementedError("Sentiment evaluator will be implemented in Phase 3")
