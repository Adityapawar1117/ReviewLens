"""Aspect-level sentiment analysis via lexicon keyword matching and clause splitting."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Tuple

from core.contracts import AspectStat, ReviewRecord, Sentiment


def extract_aspect_sentiment(
    records: List[ReviewRecord],
    lexicon_path: Path,
    sentiment_fn: Callable[[List[str]], List[Tuple[Sentiment, float]]],
) -> List[AspectStat]:
    """Extract aspect mentions and calculate aspect-level sentiment stats."""
    raise NotImplementedError("Aspect extraction will be implemented in Phase 4")
