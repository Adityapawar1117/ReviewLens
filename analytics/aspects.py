"""Aspect-level sentiment analysis via lexicon keyword matching and clause splitting.

Ratings must NEVER be used to determine aspect sentiment. They are used only
for association metrics (avg_rating_with, avg_rating_without, rating_impact).
"""
from __future__ import annotations

import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

import yaml

from analytics.stats import is_low_support, wilson_score_interval
from core.contracts import AspectStat, ProcessingStatus, ReviewRecord, Sentiment

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AspectMention:
    """Per-review mention details for an aspect.

    A review has at most one mention per aspect, corresponding to its winning polarity
    and the highest-confidence clause supporting that polarity (earliest on ties).
    """

    review_id: str
    aspect_id: str
    polarity: Sentiment
    confidence: float
    clause_text: str


# Regex for clause splitting per DECISIONS.md:
# Splits on . ! ? ; : \n, spaced dashes (" - ", " – ", " -- "),
# and contrast words (but, however, although, though, whereas).
# Does NOT split on decimal points like 4.5 or hyphens inside words like well-made.
_CLAUSE_SPLIT_PATTERN = re.compile(
    r"(?<!\d)\.|\.(?!\d)|[!?;:\n\r]+|\s+--?\s+|\s+–\s+|\b(?:but|however|although|though|whereas)\b",
    flags=re.IGNORECASE,
)


def split_review_clauses(text: str) -> List[str]:
    """Split review text into clauses at punctuation, spaced dashes, and contrast words.

    Preserves decimal points (e.g. 4.5) and hyphenated words (e.g. well-made).
    Whitespace is trimmed and empty clauses are dropped.
    """
    if not text:
        return []
    raw_clauses = _CLAUSE_SPLIT_PATTERN.split(text)
    clauses: List[str] = []
    for c in raw_clauses:
        cleaned = c.strip(" \t\r\n,\"'")
        if cleaned:
            clauses.append(cleaned)
    return clauses


def load_and_validate_lexicon(lexicon_path: Union[str, Path]) -> Dict[str, Any]:
    """Load and validate the YAML aspect lexicon.

    Ensures aspect IDs are unique and each aspect contains a label and a
    non-empty list of keywords.
    """
    path = Path(lexicon_path)
    if not path.is_file():
        raise FileNotFoundError(f"Aspect lexicon not found: {path}")

    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    if not isinstance(data, dict) or "aspects" not in data:
        raise ValueError("Aspect lexicon YAML must have top-level 'aspects' key")

    aspects_spec = data["aspects"]
    if not isinstance(aspects_spec, dict):
        raise ValueError("'aspects' must be a mapping of aspect_id to configuration")

    validated: Dict[str, Any] = {}
    for aspect_id, spec in aspects_spec.items():
        if not aspect_id or not isinstance(aspect_id, str):
            raise ValueError(f"Invalid aspect_id: {aspect_id!r}")
        if aspect_id in validated:
            raise ValueError(f"Duplicate aspect_id in lexicon: {aspect_id}")

        if not isinstance(spec, dict):
            raise ValueError(f"Spec for aspect {aspect_id!r} must be a dictionary")

        label = spec.get("label")
        if not label or not isinstance(label, str):
            raise ValueError(f"Aspect {aspect_id!r} must have a non-empty string label")

        keywords = spec.get("keywords")
        if not isinstance(keywords, list) or not keywords:
            raise ValueError(
                f"Aspect {aspect_id!r} must have a non-empty list of keywords"
            )

        clean_keywords: List[str] = []
        for kw in keywords:
            if not isinstance(kw, str) or not kw.strip():
                raise ValueError(
                    f"Keyword in aspect {aspect_id!r} must be a non-empty string: {kw!r}"
                )
            clean_keywords.append(kw.strip().lower())

        validated[aspect_id] = {
            "label": label.strip(),
            "keywords": clean_keywords,
        }

    return validated


def _match_aspects_in_clause(
    clause: str, lexicon: Dict[str, Any]
) -> Set[str]:
    """Find all aspects mentioned in a clause using whole-word/phrase regex."""
    c_lower = clause.lower()
    matched = set()
    for aspect_id, spec in lexicon.items():
        for kw in spec["keywords"]:
            if re.search(rf"\b{re.escape(kw)}\b", c_lower):
                matched.add(aspect_id)
                break
    return matched


def _resolve_majority_sentiment(sentiments: List[Sentiment]) -> Sentiment:
    """Resolve multiple sentiments for an aspect within a single review.

    The majority polarity wins; ties become NEUTRAL.
    """
    pos = sentiments.count(Sentiment.POSITIVE)
    neu = sentiments.count(Sentiment.NEUTRAL)
    neg = sentiments.count(Sentiment.NEGATIVE)

    counts = {
        Sentiment.POSITIVE: pos,
        Sentiment.NEUTRAL: neu,
        Sentiment.NEGATIVE: neg,
    }
    max_count = max(counts.values())
    top_sentiments = [s for s, count in counts.items() if count == max_count]

    if len(top_sentiments) > 1:
        return Sentiment.NEUTRAL
    return top_sentiments[0]


def analyze_aspects(
    records: List[ReviewRecord],
    lexicon_path: Union[str, Path],
    sentiment_fn: Callable[[List[str]], List[Tuple[Sentiment, float]]],
    min_mentions: Optional[int] = None,
    min_share: Optional[float] = None,
) -> Tuple[List[AspectStat], List[AspectMention]]:
    """Perform a single-pass extraction of aspect stats and per-review mentions.

    Executes exactly ONE batched call to `sentiment_fn`.
    """
    lexicon = load_and_validate_lexicon(lexicon_path)

    accepted_records = [
        r for r in records if r.processing_status == ProcessingStatus.VALID
    ]
    accepted_count = len(accepted_records)
    if accepted_count == 0:
        return [], []

    record_by_id = {r.review_id: r for r in accepted_records}

    # 1. Clause splitting and aspect matching across all accepted records
    batched_clauses: List[str] = []
    clause_metadata: List[Tuple[str, Set[str], str, int]] = []  # (review_id, matched_aspects, clause_text, clause_order_index)
    clause_counter = 0

    for rec in accepted_records:
        review_text = rec.review_text or ""
        logger.debug("Splitting review %s: %s", rec.review_id, review_text)
        clauses = split_review_clauses(review_text)

        for clause in clauses:
            matched_aspects = _match_aspects_in_clause(clause, lexicon)
            if matched_aspects:
                batched_clauses.append(clause)
                clause_metadata.append((rec.review_id, matched_aspects, clause, clause_counter))
                clause_counter += 1

    logger.info(
        "Extracted %d aspect-mentioning clauses from %d accepted reviews",
        len(batched_clauses),
        accepted_count,
    )

    # 2. Exactly ONE batched call to sentiment_fn
    if batched_clauses:
        predictions = sentiment_fn(batched_clauses)
    else:
        predictions = []

    # 3. Aggregate polarities and candidate clauses per review per aspect
    # record_aspect_clauses: review_id -> aspect_id -> list of (Sentiment, confidence, clause_text, clause_order_index)
    record_aspect_clauses: Dict[str, Dict[str, List[Tuple[Sentiment, float, str, int]]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for (review_id, matched_aspects, clause_text, order_idx), (sent, conf) in zip(
        clause_metadata, predictions
    ):
        if sent == Sentiment.UNKNOWN:
            continue
        c_val = conf if conf is not None else 0.0
        for aspect_id in matched_aspects:
            record_aspect_clauses[review_id][aspect_id].append((sent, c_val, clause_text, order_idx))

    # 4. Resolve majority polarity and best clause per review per aspect
    # aspect_review_polarities: aspect_id -> review_id -> final Sentiment
    aspect_review_polarities: Dict[str, Dict[str, Sentiment]] = defaultdict(dict)
    all_mentions: List[AspectMention] = []

    for review_id, asp_dict in record_aspect_clauses.items():
        for aspect_id, clause_items in asp_dict.items():
            if not clause_items:
                continue
            sents = [item[0] for item in clause_items]
            final_polarity = _resolve_majority_sentiment(sents)
            aspect_review_polarities[aspect_id][review_id] = final_polarity

            # Select highest-confidence clause matching the winning polarity (earliest on ties)           
            winning_clauses = [item for item in clause_items if item[0] == final_polarity]
            if not winning_clauses:
                # Tie resolved to NEUTRAL but no clause is neutral:
                # use the highest-confidence clause overall as the evidence snippet.
                winning_clauses = clause_items
            best_item = max(winning_clauses, key=lambda item: (item[1], -item[3]))
            
            all_mentions.append(
                AspectMention(
                    review_id=review_id,
                    aspect_id=aspect_id,
                    polarity=final_polarity,
                    confidence=best_item[1],
                    clause_text=best_item[2],
                )
            )

    # 5. Build AspectStat objects
    aspect_stats: List[AspectStat] = []

    for aspect_id, spec in lexicon.items():
        rev_polarities = aspect_review_polarities.get(aspect_id, {})
        mentions = len(rev_polarities)

        # Aspects with zero mentions are omitted
        if mentions == 0:
            continue

        positive = sum(
            1 for s in rev_polarities.values() if s == Sentiment.POSITIVE
        )
        neutral = sum(
            1 for s in rev_polarities.values() if s == Sentiment.NEUTRAL
        )
        negative = sum(
            1 for s in rev_polarities.values() if s == Sentiment.NEGATIVE
        )

        mention_pct = (mentions * 100.0) / accepted_count
        positive_pct = (positive * 100.0) / mentions
        neutral_pct = (neutral * 100.0) / mentions
        negative_pct = (negative * 100.0) / mentions

        ci_low, ci_high = wilson_score_interval(negative, mentions)
        priority_pct = (negative * 100.0) / accepted_count

        low_support = is_low_support(
            mentions=mentions,
            accepted_count=accepted_count,
            min_mentions=min_mentions,
            min_share=min_share,
        )

        # Ratings with / without this aspect
        mentioned_rids = set(rev_polarities.keys())
        ratings_with = [
            record_by_id[rid].rating
            for rid in mentioned_rids
            if record_by_id[rid].rating is not None
        ]
        ratings_without = [
            r.rating
            for r in accepted_records
            if r.review_id not in mentioned_rids and r.rating is not None
        ]

        avg_with = (
            sum(ratings_with) / len(ratings_with) if ratings_with else None
        )
        avg_without = (
            sum(ratings_without) / len(ratings_without)
            if ratings_without
            else None
        )

        rating_impact = (
            (avg_with - avg_without)
            if (avg_with is not None and avg_without is not None)
            else None
        )

        stat = AspectStat(
            aspect_id=aspect_id,
            label=spec["label"],
            mentions=mentions,
            positive=positive,
            neutral=neutral,
            negative=negative,
            mention_pct=mention_pct,
            positive_pct=positive_pct,
            neutral_pct=neutral_pct,
            negative_pct=negative_pct,
            negative_ci_low=ci_low,
            negative_ci_high=ci_high,
            priority_pct=priority_pct,
            avg_rating_with=avg_with,
            avg_rating_without=avg_without,
            rating_impact=rating_impact,
            low_support=low_support,
            quadrant=None,
            example_evidence_ids=[],
        )
        aspect_stats.append(stat)

    return aspect_stats, all_mentions


def extract_aspect_sentiment(
    records: List[ReviewRecord],
    lexicon_path: Union[str, Path],
    sentiment_fn: Callable[[List[str]], List[Tuple[Sentiment, float]]],
    min_mentions: Optional[int] = None,
    min_share: Optional[float] = None,
) -> List[AspectStat]:
    """Extract aspect mentions and calculate aspect-level sentiment stats.

    Only VALID records are evaluated. Wraps `analyze_aspects`.
    """
    stats, _ = analyze_aspects(
        records=records,
        lexicon_path=lexicon_path,
        sentiment_fn=sentiment_fn,
        min_mentions=min_mentions,
        min_share=min_share,
    )
    return stats


def extract_aspect_mentions(
    records: List[ReviewRecord],
    lexicon_path: Union[str, Path],
    sentiment_fn: Callable[[List[str]], List[Tuple[Sentiment, float]]],
    min_mentions: Optional[int] = None,
    min_share: Optional[float] = None,
) -> List[AspectMention]:
    """Extract per-review aspect mentions. Wraps `analyze_aspects`."""
    _, mentions = analyze_aspects(
        records=records,
        lexicon_path=lexicon_path,
        sentiment_fn=sentiment_fn,
        min_mentions=min_mentions,
        min_share=min_share,
    )
    return mentions
