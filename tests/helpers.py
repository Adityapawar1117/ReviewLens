"""Test helpers and fixture loaders for tests."""
from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Tuple

from core.contracts import ProcessingStatus, ReviewRecord, Sentiment

FIXTURES_DIR = Path(__file__).parent / "fixtures"
MINI_REVIEWS_CSV = FIXTURES_DIR / "mini_reviews.csv"


def _normalize_text(s: str) -> str:
    """Normalize whitespace and lower-case text."""
    return " ".join(s.split()).lower()


def mini_records() -> List[ReviewRecord]:
    """Load tests/fixtures/mini_reviews.csv into ReviewRecord objects.

    Sets processing_status=VALID, sentiment from gold_sentiment,
    and sentiment_confidence=1.0.
    """
    records: List[ReviewRecord] = []
    with open(MINI_REVIEWS_CSV, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            review_date = None
            if row.get("review_date") and row["review_date"].strip():
                review_date = datetime.strptime(
                    row["review_date"].strip(), "%Y-%m-%d"
                ).date()

            gold_sent = row["gold_sentiment"].strip().lower()
            sentiment = Sentiment(gold_sent)

            rating_val = None
            if row.get("rating") and row["rating"].strip():
                rating_val = float(row["rating"].strip())

            rec = ReviewRecord(
                review_id=row["review_id"].strip(),
                review_text=row["review_text"],
                review_text_original=row["review_text"],
                rating=rating_val,
                product_id=row.get("product_id", "").strip() or None,
                review_date=review_date,
                sentiment=sentiment,
                sentiment_confidence=1.0,
                processing_status=ProcessingStatus.VALID,
            )
            records.append(rec)
    return records


def gold_clause_sentiment_fn() -> Callable[[List[str]], List[Tuple[Sentiment, float]]]:
    """Return a predict function for clauses based on the mini fixture.

    Takes a list of clause strings and returns one (Sentiment, 1.0) per clause,
    found by locating the single mini review whose text contains that clause
    (case-insensitive, whitespace normalized) and using its gold sentiment.

    Raises ValueError if a clause matches 0 or more than 1 review.
    """
    records = mini_records()
    norm_reviews = [
        (r, _normalize_text(r.review_text or "")) for r in records
    ]

    def predict_clauses(
        clauses: List[str],
    ) -> List[Tuple[Sentiment, float]]:
        results: List[Tuple[Sentiment, float]] = []
        for clause in clauses:
            norm_clause = _normalize_text(clause)
            matches = [
                rec for rec, norm_text in norm_reviews if norm_clause in norm_text
            ]
            if len(matches) == 0:
                raise ValueError(
                    f"Clause {clause!r} matched 0 reviews in mini_reviews fixture"
                )
            if len(matches) > 1:
                matched_ids = [m.review_id for m in matches]
                raise ValueError(
                    f"Clause {clause!r} matched {len(matches)} reviews "
                    f"({matched_ids}) in mini_reviews fixture; expected exactly 1"
                )
            results.append((matches[0].sentiment, 1.0))
        return results

    return predict_clauses

