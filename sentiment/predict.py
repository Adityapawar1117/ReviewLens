"""Sentiment prediction interface supporting transformers, VADER, and test stubs."""
from __future__ import annotations

from typing import Callable, List, Optional, Tuple

from core.contracts import Sentiment


def predict_sentiment(
    texts: List[str],
    backend: Optional[str] = None,
    stub_fn: Optional[Callable[[List[str]], List[Tuple[Sentiment, float]]]] = None,
    batch_size: int = 32,
) -> List[Tuple[Sentiment, float]]:
    """Predict sentiment labels and confidence scores strictly from review texts.

    Ratings must NEVER be used as a feature or label source.
    """
    raise NotImplementedError("Sentiment prediction will be implemented in Phase 3")
