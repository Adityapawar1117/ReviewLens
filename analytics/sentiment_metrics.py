"""Deterministic sentiment distribution and KPI computations."""
from __future__ import annotations

from typing import Dict, List

from core.contracts import KPIValue, ProcessingStatus, ReviewRecord, Sentiment


def compute_sentiment_kpis(records: List[ReviewRecord]) -> Dict[str, KPIValue]:
    """Compute overall sentiment distribution counts and percentage KPIs.

    Uses accepted records (status VALID). Percentages use the known-sentiment
    count (excluding UNKNOWN) as denominator, while UNKNOWN is counted separately.
    """
    accepted = [r for r in records if r.processing_status == ProcessingStatus.VALID]
    n_accepted = len(accepted)

    counts = {
        Sentiment.POSITIVE: 0,
        Sentiment.NEUTRAL: 0,
        Sentiment.NEGATIVE: 0,
        Sentiment.UNKNOWN: 0,
    }

    for r in accepted:
        s = r.sentiment if r.sentiment in counts else Sentiment.UNKNOWN
        counts[s] += 1

    n_known = (
        counts[Sentiment.POSITIVE]
        + counts[Sentiment.NEUTRAL]
        + counts[Sentiment.NEGATIVE]
    )

    kpis: Dict[str, KPIValue] = {}

    for s_name in ("positive", "neutral", "negative", "unknown"):
        sentiment_enum = Sentiment(s_name)
        cnt = counts[sentiment_enum]
        kpis[f"sentiment.count.{s_name}"] = KPIValue(
            key=f"sentiment.count.{s_name}",
            label=f"{s_name.capitalize()} Reviews",
            value=cnt,
            unit="count",
            n=n_accepted,
        )

    for s_name in ("positive", "neutral", "negative"):
        sentiment_enum = Sentiment(s_name)
        cnt = counts[sentiment_enum]
        pct = (cnt * 100.0 / n_known) if n_known > 0 else 0.0
        kpis[f"sentiment.pct.{s_name}"] = KPIValue(
            key=f"sentiment.pct.{s_name}",
            label=f"{s_name.capitalize()} Share",
            value=pct,
            unit="percent",
            n=n_known,
        )

    return kpis
