"""Tests for sentiment prediction and evaluation (Phase 3).

Unit tests use stubs and VADER only — no model downloads.
"""
from __future__ import annotations

import csv
import inspect
import os
from pathlib import Path
from typing import List, Tuple

import pytest

from core.contracts import ProcessingStatus, ReviewRecord, Sentiment
from sentiment.predict import (
    SentimentError,
    _map_label,
    _prepare_for_transformers,
    apply_sentiment,
    predict_sentiment,
)
from sentiment.evaluator import evaluate_sentiment


# ---------------------------------------------------------------------------
# Fixtures & helpers
# ---------------------------------------------------------------------------
FIXTURES = Path(__file__).parent / "fixtures"
EVAL_GOLD_PATH = FIXTURES / "eval_gold.csv"


def _simple_stub(texts: List[str]) -> List[Tuple[Sentiment, float]]:
    """Stub that maps a few known words to sentiments."""
    mapping = {
        "good": (Sentiment.POSITIVE, 0.90),
        "bad": (Sentiment.NEGATIVE, 0.85),
        "okay": (Sentiment.NEUTRAL, 0.50),
    }
    return [mapping.get(t.strip().lower(), (Sentiment.NEUTRAL, 0.5)) for t in texts]


# ---------------------------------------------------------------------------
# _map_label
# ---------------------------------------------------------------------------
class TestMapLabel:
    """Test the pure _map_label function."""

    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("positive", Sentiment.POSITIVE),
            ("Positive", Sentiment.POSITIVE),
            ("POSITIVE", Sentiment.POSITIVE),
            ("neutral", Sentiment.NEUTRAL),
            ("NEUTRAL", Sentiment.NEUTRAL),
            ("negative", Sentiment.NEGATIVE),
            ("Negative", Sentiment.NEGATIVE),
            ("LABEL_0", Sentiment.NEGATIVE),
            ("LABEL_1", Sentiment.NEUTRAL),
            ("LABEL_2", Sentiment.POSITIVE),
            ("label_0", Sentiment.NEGATIVE),
            ("  positive  ", Sentiment.POSITIVE),
        ],
    )
    def test_valid_labels(self, raw: str, expected: Sentiment) -> None:
        assert _map_label(raw) == expected

    @pytest.mark.parametrize("bad", ["unknown", "LABEL_3", "", "pos", "neg"])
    def test_invalid_labels_raise(self, bad: str) -> None:
        with pytest.raises(SentimentError) as exc_info:
            _map_label(bad)
        assert exc_info.value.stage == "label"


# ---------------------------------------------------------------------------
# _prepare_for_transformers
# ---------------------------------------------------------------------------
class TestPrepareForTransformers:
    """Test the PII-token replacement helper."""

    def test_handle_replaced(self) -> None:
        assert _prepare_for_transformers("Hi [HANDLE]!") == "Hi @user!"

    def test_url_replaced(self) -> None:
        assert _prepare_for_transformers("Visit [URL]") == "Visit http"

    def test_email_removed(self) -> None:
        assert _prepare_for_transformers("Mail [EMAIL] now") == "Mail  now"

    def test_phone_removed(self) -> None:
        assert _prepare_for_transformers("Call [PHONE]") == "Call "

    def test_all_tokens(self) -> None:
        text = "[HANDLE] sent [EMAIL] from [URL] call [PHONE]"
        result = _prepare_for_transformers(text)
        assert result == "@user sent  from http call "

    def test_no_tokens_unchanged(self) -> None:
        text = "A perfectly normal review"
        assert _prepare_for_transformers(text) == text

    def test_multiple_occurrences(self) -> None:
        text = "[HANDLE] and [HANDLE] on [URL] and [URL]"
        assert _prepare_for_transformers(text) == "@user and @user on http and http"


# ---------------------------------------------------------------------------
# predict_sentiment — signature
# ---------------------------------------------------------------------------
def test_no_rating_parameter() -> None:
    """The predict_sentiment signature must never include a rating parameter."""
    sig = inspect.signature(predict_sentiment)
    for name in sig.parameters:
        assert "rating" not in name.lower(), (
            f"predict_sentiment has a parameter related to ratings: {name!r}. "
            "Ratings must NEVER be used for sentiment."
        )


# ---------------------------------------------------------------------------
# predict_sentiment — stub backend
# ---------------------------------------------------------------------------
class TestPredictStub:
    """Test predict_sentiment with a stub function."""

    def test_basic_stub(self) -> None:
        texts = ["good", "bad", "okay"]
        results = predict_sentiment(texts, stub_fn=_simple_stub)
        assert len(results) == 3
        assert results[0] == (Sentiment.POSITIVE, 0.90)
        assert results[1] == (Sentiment.NEGATIVE, 0.85)
        assert results[2] == (Sentiment.NEUTRAL, 0.50)

    def test_mixed_empty_stub(self) -> None:
        """Empty / None texts yield UNKNOWN at the correct positions."""
        texts = ["good", "", "bad", None, "okay"]
        results = predict_sentiment(texts, stub_fn=_simple_stub)

        assert len(results) == 5
        # Valid positions get real predictions
        assert results[0] == (Sentiment.POSITIVE, 0.90)
        assert results[2] == (Sentiment.NEGATIVE, 0.85)
        assert results[4] == (Sentiment.NEUTRAL, 0.50)
        # Empty / None positions are UNKNOWN
        assert results[1] == (Sentiment.UNKNOWN, 0.0)
        assert results[3] == (Sentiment.UNKNOWN, 0.0)


# ---------------------------------------------------------------------------
# predict_sentiment — VADER backend
# ---------------------------------------------------------------------------
class TestPredictVader:
    """Test predict_sentiment with the VADER backend."""

    def test_clearly_positive(self) -> None:
        results = predict_sentiment(
            ["I love this, it is excellent"], backend="vader"
        )
        assert len(results) == 1
        sentiment, confidence = results[0]
        assert sentiment == Sentiment.POSITIVE
        assert 0.0 < confidence <= 1.0

    def test_clearly_negative(self) -> None:
        results = predict_sentiment(
            ["This is terrible, I hate it"], backend="vader"
        )
        assert len(results) == 1
        sentiment, confidence = results[0]
        assert sentiment == Sentiment.NEGATIVE
        assert 0.0 < confidence <= 1.0

    def test_neutral_no_sentiment_words(self) -> None:
        results = predict_sentiment(
            ["The package arrived on Tuesday"], backend="vader"
        )
        assert len(results) == 1
        sentiment, _ = results[0]
        assert sentiment == Sentiment.NEUTRAL

    def test_mixed_empty_vader(self) -> None:
        """Empty / None texts yield UNKNOWN at the correct positions."""
        texts = ["good", "", "bad", None, "okay"]
        results = predict_sentiment(texts, backend="vader")

        assert len(results) == 5
        # Empty / None positions must be UNKNOWN
        assert results[1] == (Sentiment.UNKNOWN, 0.0)
        assert results[3] == (Sentiment.UNKNOWN, 0.0)
        # Valid positions must have a real prediction
        for idx in (0, 2, 4):
            assert results[idx][0] != Sentiment.UNKNOWN
            assert 0.0 <= results[idx][1] <= 1.0

    def test_confidence_range(self) -> None:
        texts = [
            "I love this, it is excellent",
            "This is terrible, I hate it",
            "The package arrived on Tuesday",
        ]
        results = predict_sentiment(texts, backend="vader")
        for _, confidence in results:
            assert 0.0 <= confidence <= 1.0


# ---------------------------------------------------------------------------
# predict_sentiment — empty / None
# ---------------------------------------------------------------------------
class TestEmptyTexts:
    """Verify that empty and None inputs never crash."""

    def test_all_empty(self) -> None:
        results = predict_sentiment(["", "   ", None], backend="vader")
        assert len(results) == 3
        for sentiment, confidence in results:
            assert sentiment == Sentiment.UNKNOWN
            assert confidence == 0.0

    def test_empty_list(self) -> None:
        results = predict_sentiment([], backend="vader")
        assert results == []


# ---------------------------------------------------------------------------
# predict_sentiment — input immutability
# ---------------------------------------------------------------------------
def test_predict_does_not_modify_input() -> None:
    """predict_sentiment must never mutate the input list or its strings."""
    texts = ["Good product [HANDLE] [URL]", "", None, "Bad [EMAIL]"]
    originals = list(texts)  # shallow copy
    predict_sentiment(texts, backend="vader")
    assert texts == originals, "predict_sentiment mutated the input list"
    for i in range(len(texts)):
        assert texts[i] is originals[i], f"String at position {i} was replaced"


# ---------------------------------------------------------------------------
# predict_sentiment — bad backend
# ---------------------------------------------------------------------------
def test_unknown_backend_raises() -> None:
    with pytest.raises(SentimentError) as exc_info:
        predict_sentiment(["hello"], backend="nonexistent")
    assert exc_info.value.stage == "backend"


# ---------------------------------------------------------------------------
# apply_sentiment
# ---------------------------------------------------------------------------
class TestApplySentiment:
    """apply_sentiment sets labels only on VALID records."""

    @staticmethod
    def _make_records() -> List[ReviewRecord]:
        return [
            ReviewRecord(
                review_id="1",
                review_text="Great product",
                processing_status=ProcessingStatus.VALID,
            ),
            ReviewRecord(
                review_id="2",
                review_text="Duplicate row",
                processing_status=ProcessingStatus.DUPLICATE,
            ),
            ReviewRecord(
                review_id="3",
                review_text="Bad quality",
                processing_status=ProcessingStatus.VALID,
            ),
            ReviewRecord(
                review_id="4",
                review_text="",
                processing_status=ProcessingStatus.INVALID,
            ),
            ReviewRecord(
                review_id="5",
                review_text="Skipped",
                processing_status=ProcessingStatus.SKIPPED,
            ),
        ]

    def test_valid_only(self) -> None:
        records = self._make_records()

        def stub(texts: List[str]) -> List[Tuple[Sentiment, float]]:
            return [(Sentiment.POSITIVE, 0.9), (Sentiment.NEGATIVE, 0.8)]

        apply_sentiment(records, stub)

        # VALID records got predictions
        assert records[0].sentiment == Sentiment.POSITIVE
        assert records[0].sentiment_confidence == 0.9
        assert records[2].sentiment == Sentiment.NEGATIVE
        assert records[2].sentiment_confidence == 0.8

        # Non-VALID records stay UNKNOWN
        assert records[1].sentiment == Sentiment.UNKNOWN
        assert records[3].sentiment == Sentiment.UNKNOWN
        assert records[4].sentiment == Sentiment.UNKNOWN

    def test_does_not_change_review_text(self) -> None:
        """apply_sentiment must not modify review_text."""
        records = [
            ReviewRecord(
                review_id="1",
                review_text="Good [HANDLE] [URL]",
                processing_status=ProcessingStatus.VALID,
            ),
        ]
        original_text = records[0].review_text

        def stub(texts):
            return [(Sentiment.POSITIVE, 0.9)]

        apply_sentiment(records, stub)
        assert records[0].review_text == original_text


# ---------------------------------------------------------------------------
# Evaluator — 9-row hand-computed test
# ---------------------------------------------------------------------------
class TestEvaluatorHandComputed:
    """Verify the evaluator against a hand-computed 9-row example.

    Fixture: ``tests/fixtures/eval_gold.csv``

    Stub predictions keyed by review_id::

        G001 (gold=positive) → positive  ✓
        G002 (gold=positive) → positive  ✓
        G003 (gold=positive) → neutral   ✗
        G004 (gold=neutral)  → neutral   ✓
        G005 (gold=neutral)  → neutral   ✓
        G006 (gold=neutral)  → negative  ✗
        G007 (gold=negative) → negative  ✓
        G008 (gold=negative) → negative  ✓
        G009 (gold=negative) → negative  ✓

    Confusion matrix (positive / neutral / negative)::

              pred_pos  pred_neu  pred_neg  unknown
        pos        2         1         0        0
        neu        0         2         1        0
        neg        0         0         3        0

    Positive : P = 2/2 = 1.0000    R = 2/3 = 0.6667    F1 = 0.8000
    Neutral  : P = 2/3 = 0.6667    R = 2/3 = 0.6667    F1 = 0.6667
    Negative : P = 3/4 = 0.7500    R = 3/3 = 1.0000    F1 = 0.8571
    Accuracy : 7/9 = 0.7778
    Macro F1 : (0.8000 + 0.6667 + 0.8571) / 3 = 0.7746
    """

    PREDICTIONS_BY_ID = {
        "G001": (Sentiment.POSITIVE, 0.90),
        "G002": (Sentiment.POSITIVE, 0.85),
        "G003": (Sentiment.NEUTRAL, 0.60),
        "G004": (Sentiment.NEUTRAL, 0.70),
        "G005": (Sentiment.NEUTRAL, 0.55),
        "G006": (Sentiment.NEGATIVE, 0.80),
        "G007": (Sentiment.NEGATIVE, 0.90),
        "G008": (Sentiment.NEGATIVE, 0.95),
        "G009": (Sentiment.NEGATIVE, 0.85),
    }

    def _build_stub(self):
        """Build a text→prediction mapping from the fixture CSV."""
        text_to_id: dict[str, str] = {}
        with open(EVAL_GOLD_PATH, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                text_to_id[row["review_text"].strip()] = row["review_id"].strip()

        preds = self.PREDICTIONS_BY_ID

        def stub_fn(texts: List[str]) -> List[Tuple[Sentiment, float]]:
            return [preds[text_to_id[t]] for t in texts]

        return stub_fn

    def test_confusion_matrix(self) -> None:
        result = evaluate_sentiment(EVAL_GOLD_PATH, self._build_stub())

        expected_cm = [
            [2, 1, 0, 0],  # gold=positive
            [0, 2, 1, 0],  # gold=neutral
            [0, 0, 3, 0],  # gold=negative
        ]
        assert result["confusion_matrix"] == expected_cm

    def test_per_class_metrics(self) -> None:
        result = evaluate_sentiment(EVAL_GOLD_PATH, self._build_stub())

        pos = result["per_class"]["positive"]
        assert pos["precision"] == pytest.approx(1.0)
        assert pos["recall"] == pytest.approx(2 / 3)
        assert pos["f1"] == pytest.approx(0.8)
        assert pos["support"] == 3

        neu = result["per_class"]["neutral"]
        assert neu["precision"] == pytest.approx(2 / 3)
        assert neu["recall"] == pytest.approx(2 / 3)
        assert neu["f1"] == pytest.approx(2 / 3)
        assert neu["support"] == 3

        neg = result["per_class"]["negative"]
        assert neg["precision"] == pytest.approx(3 / 4)
        assert neg["recall"] == pytest.approx(1.0)
        assert neg["f1"] == pytest.approx(6 / 7)
        assert neg["support"] == 3

    def test_aggregate_metrics(self) -> None:
        result = evaluate_sentiment(EVAL_GOLD_PATH, self._build_stub())

        assert result["accuracy"] == pytest.approx(7 / 9)
        assert result["macro_f1"] == pytest.approx(
            (0.8 + 2 / 3 + 6 / 7) / 3
        )
        assert result["unknown_count"] == 0
        assert result["total_evaluated"] == 9
        assert result["skipped_invalid_gold"]["count"] == 0


# ---------------------------------------------------------------------------
# Evaluator — UNKNOWN rule
# ---------------------------------------------------------------------------
class TestEvaluatorUnknownRule:
    """Verify that UNKNOWN predictions hurt recall but not precision.

    Six gold rows, two UNKNOWN predictions::

        U001 (gold=positive) → positive  ✓
        U002 (gold=positive) → UNKNOWN   (wrong, hurts recall)
        U003 (gold=neutral)  → neutral   ✓
        U004 (gold=neutral)  → UNKNOWN   (wrong, hurts recall)
        U005 (gold=negative) → negative  ✓
        U006 (gold=negative) → negative  ✓

    Confusion matrix::

              pred_pos  pred_neu  pred_neg  unknown
        pos        1         0         0        1
        neu        0         1         0        1
        neg        0         0         2        0

    Positive : P = 1/1 = 1.0    R = 1/2 = 0.5    F1 = 2/3
    Neutral  : P = 1/1 = 1.0    R = 1/2 = 0.5    F1 = 2/3
    Negative : P = 2/2 = 1.0    R = 2/2 = 1.0    F1 = 1.0
    Accuracy : 4/6 = 2/3
    Macro F1 : (2/3 + 2/3 + 1.0) / 3 = 7/9
    """

    def test_unknown_rule(self, tmp_path: Path) -> None:
        gold_csv = tmp_path / "unknown_gold.csv"
        gold_csv.write_text(
            "review_id,review_text,gold_sentiment\n"
            "U001,Great product,positive\n"
            "U002,Pretty good stuff,positive\n"
            "U003,It was okay,neutral\n"
            "U004,Nothing special really,neutral\n"
            "U005,Terrible product,negative\n"
            "U006,Worst thing ever made,negative\n",
            encoding="utf-8",
        )

        predictions_by_text = {
            "Great product": (Sentiment.POSITIVE, 0.90),
            "Pretty good stuff": (Sentiment.UNKNOWN, 0.0),
            "It was okay": (Sentiment.NEUTRAL, 0.70),
            "Nothing special really": (Sentiment.UNKNOWN, 0.0),
            "Terrible product": (Sentiment.NEGATIVE, 0.80),
            "Worst thing ever made": (Sentiment.NEGATIVE, 0.90),
        }

        def stub_fn(texts):
            return [predictions_by_text[t] for t in texts]

        result = evaluate_sentiment(gold_csv, stub_fn)

        # Confusion matrix
        expected_cm = [
            [1, 0, 0, 1],  # gold=positive
            [0, 1, 0, 1],  # gold=neutral
            [0, 0, 2, 0],  # gold=negative
        ]
        assert result["confusion_matrix"] == expected_cm

        # Precision is NOT affected by UNKNOWN (all 1.0)
        for cls in ("positive", "neutral", "negative"):
            assert result["per_class"][cls]["precision"] == pytest.approx(1.0)

        # Recall drops for positive and neutral
        assert result["per_class"]["positive"]["recall"] == pytest.approx(0.5)
        assert result["per_class"]["neutral"]["recall"] == pytest.approx(0.5)
        assert result["per_class"]["negative"]["recall"] == pytest.approx(1.0)

        # F1
        assert result["per_class"]["positive"]["f1"] == pytest.approx(2 / 3)
        assert result["per_class"]["neutral"]["f1"] == pytest.approx(2 / 3)
        assert result["per_class"]["negative"]["f1"] == pytest.approx(1.0)

        # Aggregates
        assert result["accuracy"] == pytest.approx(4 / 6)
        assert result["macro_f1"] == pytest.approx(7 / 9)
        assert result["unknown_count"] == 2


# ---------------------------------------------------------------------------
# Evaluator — skipped invalid gold rows
# ---------------------------------------------------------------------------
def test_evaluator_skips_invalid_gold(tmp_path: Path) -> None:
    """Gold rows with invalid labels or empty text are excluded."""
    gold_csv = tmp_path / "bad_gold.csv"
    gold_csv.write_text(
        "review_id,review_text,gold_sentiment\n"
        "OK1,Good review,positive\n"
        "BAD1,Some text,maybe\n"
        "BAD2,,positive\n"
        "BAD3,Another text,\n",
        encoding="utf-8",
    )

    def stub_fn(texts):
        return [(Sentiment.POSITIVE, 0.9)] * len(texts)

    result = evaluate_sentiment(gold_csv, stub_fn)

    assert result["total_evaluated"] == 1
    skipped = result["skipped_invalid_gold"]
    assert skipped["count"] == 3
    assert set(skipped["review_ids"]) == {"BAD1", "BAD2", "BAD3"}


# ---------------------------------------------------------------------------
# Slow test — real transformers model
# ---------------------------------------------------------------------------
@pytest.mark.slow
def test_slow_transformers_model() -> None:
    """Run the real transformers model on 5 short sentences.

    Requires ``RUN_SLOW=1`` and the ``transformers`` package to be installed.
    """
    if os.environ.get("RUN_SLOW") != "1":
        pytest.skip(
            "Skipping slow transformer test: set RUN_SLOW=1 to run"
        )

    try:
        import transformers  # noqa: F401
    except ImportError:
        pytest.skip(
            "Skipping slow transformer test: "
            "transformers package is not importable"
        )

    texts = [
        "I absolutely love this product!",
        "This is the worst thing I have ever bought.",
        "It works as expected, nothing special.",
        "Amazing quality and fast shipping!",
        "Terrible customer service, never buying again.",
    ]

    results = predict_sentiment(texts, backend="transformers")

    assert len(results) == 5
    for sentiment, confidence in results:
        assert isinstance(sentiment, Sentiment)
        assert sentiment != Sentiment.UNKNOWN
        assert 0.0 <= confidence <= 1.0

