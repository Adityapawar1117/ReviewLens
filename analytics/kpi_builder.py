"""Consolidates all dataset, rating, sentiment, and aspect metrics into a single KPIStore."""
from __future__ import annotations

from typing import List

from analytics.correlation import compute_comparison_kpis
from analytics.dataset_metrics import compute_dataset_kpis
from analytics.ratings import compute_rating_kpis
from analytics.sentiment_metrics import compute_sentiment_kpis
from core.contracts import AspectStat, KPIStore, KPIValue, ProcessingStatus, ReviewRecord


def build_kpi_store(
    records: List[ReviewRecord],
    aspects: List[AspectStat],
    min_support_count: int,
) -> KPIStore:
    """Build and return a unified KPIStore from review records and aspect statistics.

    Includes Phase 4A KPIs (dataset, rating, sentiment, comparison) and Phase 4B
    aspect KPIs (`aspect.<id>.*`) and `method.min_support`.

    Duplicate keys will fail loudly. Optional aspect rating/quadrant fields are
    omitted when None.
    """
    store = KPIStore()
    accepted_count = sum(
        1 for r in records if r.processing_status == ProcessingStatus.VALID
    )

    # 1. Dataset KPIs
    for kpi in compute_dataset_kpis(records).values():
        store.add(kpi)

    # 2. Rating KPIs
    for kpi in compute_rating_kpis(records).values():
        store.add(kpi)

    # 3. Sentiment KPIs
    for kpi in compute_sentiment_kpis(records).values():
        store.add(kpi)

    # 4. Rating vs Sentiment Comparison KPIs
    for kpi in compute_comparison_kpis(records).values():
        store.add(kpi)

    # 5. Method Minimum Support KPI
    store.add(
        KPIValue(
            key="method.min_support",
            label="Minimum Support Mentions",
            value=min_support_count,
            unit="count",
            n=accepted_count,
        )
    )

    # 6. Aspect-level KPIs
    for a in aspects:
        aid = a.aspect_id

        store.add(
            KPIValue(
                key=f"aspect.{aid}.mentions",
                label=f"{a.label} Mentions",
                value=a.mentions,
                unit="count",
                n=a.mentions,
            )
        )
        store.add(
            KPIValue(
                key=f"aspect.{aid}.mention_pct",
                label=f"{a.label} Mention Share",
                value=a.mention_pct,
                unit="percent",
                n=accepted_count,
            )
        )
        store.add(
            KPIValue(
                key=f"aspect.{aid}.positive_pct",
                label=f"{a.label} Positive Share",
                value=a.positive_pct,
                unit="percent",
                n=a.mentions,
            )
        )
        store.add(
            KPIValue(
                key=f"aspect.{aid}.neutral_pct",
                label=f"{a.label} Neutral Share",
                value=a.neutral_pct,
                unit="percent",
                n=a.mentions,
            )
        )
        store.add(
            KPIValue(
                key=f"aspect.{aid}.negative_pct",
                label=f"{a.label} Negative Share",
                value=a.negative_pct,
                unit="percent",
                n=a.mentions,
            )
        )
        if a.negative_ci_low is not None:
            store.add(
                KPIValue(
                    key=f"aspect.{aid}.negative_ci_low",
                    label=f"{a.label} Negative Share CI Low",
                    value=a.negative_ci_low,
                    unit="percent",
                    n=a.mentions,
                )
            )
        if a.negative_ci_high is not None:
            store.add(
                KPIValue(
                    key=f"aspect.{aid}.negative_ci_high",
                    label=f"{a.label} Negative Share CI High",
                    value=a.negative_ci_high,
                    unit="percent",
                    n=a.mentions,
                )
            )
        store.add(
            KPIValue(
                key=f"aspect.{aid}.priority_pct",
                label=f"{a.label} Priority Score",
                value=a.priority_pct,
                unit="percent",
                n=accepted_count,
            )
        )

        if a.avg_rating_with is not None:
            store.add(
                KPIValue(
                    key=f"aspect.{aid}.avg_rating_with",
                    label=f"{a.label} Average Rating (With)",
                    value=a.avg_rating_with,
                    unit="rating",
                    n=a.mentions,
                )
            )
        if a.avg_rating_without is not None:
            store.add(
                KPIValue(
                    key=f"aspect.{aid}.avg_rating_without",
                    label=f"{a.label} Average Rating (Without)",
                    value=a.avg_rating_without,
                    unit="rating",
                    n=accepted_count - a.mentions,
                )
            )
        if a.rating_impact is not None:
            store.add(
                KPIValue(
                    key=f"aspect.{aid}.rating_impact",
                    label=f"{a.label} Rating Impact",
                    value=a.rating_impact,
                    unit="rating",
                    n=accepted_count,
                )
            )
        if a.quadrant is not None:
            store.add(
                KPIValue(
                    key=f"aspect.{aid}.quadrant",
                    label=f"{a.label} Quadrant",
                    value=a.quadrant.value,
                    unit="text",
                )
            )
        store.add(
            KPIValue(
                key=f"aspect.{aid}.low_support",
                label=f"{a.label} Low Support",
                value="yes" if a.low_support else "no",
                unit="text",
            )
        )

    return store

