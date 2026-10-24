"""Rating vs. sentiment cross-tabulation and association metrics.

Ratings and sentiment are independently produced signals. Their comparison
is strictly an association, never a causal link.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List

from core.contracts import KPIValue, ProcessingStatus, ReviewRecord, Sentiment


def _round_half_up(val: float) -> int:
    return int(math.floor(val + 0.5))


def compute_comparison_kpis(records: List[ReviewRecord]) -> Dict[str, KPIValue]:
    """Compute comparison KPIs: mean rating per sentiment class.

    Omitted when a sentiment class is empty.
    """
    valid_records = [
        r
        for r in records
        if r.processing_status == ProcessingStatus.VALID and r.rating is not None
    ]

    ratings_by_sentiment: Dict[Sentiment, List[float]] = {
        Sentiment.POSITIVE: [],
        Sentiment.NEUTRAL: [],
        Sentiment.NEGATIVE: [],
    }

    for r in valid_records:
        if r.sentiment in ratings_by_sentiment:
            ratings_by_sentiment[r.sentiment].append(r.rating)

    kpis: Dict[str, KPIValue] = {}
    for s_name in ("positive", "neutral", "negative"):
        s_enum = Sentiment(s_name)
        vals = ratings_by_sentiment[s_enum]
        if vals:
            mean_val = sum(vals) / len(vals)
            kpis[f"comparison.mean_rating.{s_name}"] = KPIValue(
                key=f"comparison.mean_rating.{s_name}",
                label=f"Mean Rating for {s_name.capitalize()} Sentiment",
                value=mean_val,
                unit="rating",
                n=len(vals),
            )

    return kpis


def compute_rating_sentiment_crosstab(
    records: List[ReviewRecord],
) -> Dict[str, Any]:
    """Compute cross-tabulation of ratings (1-5) vs predicted sentiment (pos/neu/neg),
    and mean rating per sentiment class.

    Returns a dict with:
      - 'crosstab': 5x3 table {star: {'positive': cnt, 'neutral': cnt, 'negative': cnt}}
      - 'mean_ratings': {class: mean_val} (omitted if class has no ratings)
      - 'kpis': Dict[str, KPIValue] containing comparison.mean_rating.*
    """
    valid_records = [
        r
        for r in records
        if r.processing_status == ProcessingStatus.VALID and r.rating is not None
    ]

    crosstab: Dict[int, Dict[str, int]] = {
        star: {"positive": 0, "neutral": 0, "negative": 0}
        for star in range(1, 6)
    }

    ratings_by_sentiment: Dict[str, List[float]] = {
        "positive": [],
        "neutral": [],
        "negative": [],
    }

    for r in valid_records:
        star = min(5, max(1, _round_half_up(r.rating)))
        if r.sentiment == Sentiment.POSITIVE:
            crosstab[star]["positive"] += 1
            ratings_by_sentiment["positive"].append(r.rating)
        elif r.sentiment == Sentiment.NEUTRAL:
            crosstab[star]["neutral"] += 1
            ratings_by_sentiment["neutral"].append(r.rating)
        elif r.sentiment == Sentiment.NEGATIVE:
            crosstab[star]["negative"] += 1
            ratings_by_sentiment["negative"].append(r.rating)

    mean_ratings: Dict[str, float] = {}
    for s_name, vals in ratings_by_sentiment.items():
        if vals:
            mean_ratings[s_name] = sum(vals) / len(vals)

    kpis = compute_comparison_kpis(records)

    return {
        "crosstab": crosstab,
        "mean_ratings": mean_ratings,
        "kpis": kpis,
    }
