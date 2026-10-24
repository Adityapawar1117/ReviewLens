"""Tests for Phase 4B: aspects, priority matrix, and KPI store."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import List, Tuple

import pytest

from analytics.aspects import (
    _match_aspects_in_clause,
    _resolve_majority_sentiment,
    extract_aspect_sentiment,
    load_and_validate_lexicon,
    split_review_clauses,
)
from analytics.kpi_builder import build_kpi_store
from analytics.priority import calculate_priority_matrix, priority_note
from core.contracts import AspectStat, ProcessingStatus, Quadrant, ReviewRecord, Sentiment
from tests.helpers import gold_clause_sentiment_fn, mini_records

LEXICON_PATH = Path(__file__).resolve().parents[1] / "config" / "aspect_lexicon.yaml"
EXPECTED_JSON = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "expected_kpis.json"


# ---------------------------------------------------------------------------
# Clause splitter tests
# ---------------------------------------------------------------------------
class TestClauseSplitter:
    def test_basic_punctuation_splitting(self):
        text = "Sound is good. Battery is fine! Is it comfortable? Price is okay; delivery was fast: 5 stars\nSecond line."
        clauses = split_review_clauses(text)
        assert clauses == [
            "Sound is good",
            "Battery is fine",
            "Is it comfortable",
            "Price is okay",
            "delivery was fast",
            "5 stars",
            "Second line",
        ]

    def test_spaced_dashes(self):
        text = "Great sound - battery is poor – comfortable -- cheap"
        clauses = split_review_clauses(text)
        assert clauses == [
            "Great sound",
            "battery is poor",
            "comfortable",
            "cheap",
        ]

    def test_contrast_words(self):
        text = "Sound is great but battery is bad however delivery was on time although expensive though fine whereas okay"
        clauses = split_review_clauses(text)
        assert clauses == [
            "Sound is great",
            "battery is bad",
            "delivery was on time",
            "expensive",
            "fine",
            "okay",
        ]

    def test_preserves_decimals_and_hyphens(self):
        text = "Lasts 4.5 hours and rate 3.2. Well-made and high-quality build."
        clauses = split_review_clauses(text)
        assert clauses == [
            "Lasts 4.5 hours and rate 3.2",
            "Well-made and high-quality build",
        ]

    def test_empty_and_whitespace(self):
        assert split_review_clauses("") == []
        assert split_review_clauses("   \n\t   ") == []


# ---------------------------------------------------------------------------
# Lexicon matching and validation
# ---------------------------------------------------------------------------
class TestLexicon:
    def test_load_and_validate_lexicon(self):
        lex = load_and_validate_lexicon(LEXICON_PATH)
        assert "sound" in lex
        assert "label" in lex["sound"]
        assert "keywords" in lex["sound"]
        assert isinstance(lex["sound"]["keywords"], list)

    def test_whole_word_matching(self):
        lex = {"comfort": {"keywords": ["fit"]}}
        assert _match_aspects_in_clause("good fit", lex) == {"comfort"}
        # Must not match outfit or benefit
        assert _match_aspects_in_clause("great outfit", lex) == set()
        assert _match_aspects_in_clause("great benefit", lex) == set()

    def test_invalid_lexicon_raises(self, tmp_path):
        bad_file = tmp_path / "bad_lexicon.yaml"
        bad_file.write_text("aspects:\n  sound:\n    label: Sound\n    keywords: []\n")
        with pytest.raises(ValueError, match="non-empty list of keywords"):
            load_and_validate_lexicon(bad_file)


# ---------------------------------------------------------------------------
# Majority rule and tie breaking
# ---------------------------------------------------------------------------
class TestMajorityResolution:
    def test_majority_positive(self):
        res = _resolve_majority_sentiment([Sentiment.POSITIVE, Sentiment.POSITIVE, Sentiment.NEGATIVE])
        assert res == Sentiment.POSITIVE

    def test_tie_becomes_neutral(self):
        # 1 pos, 1 neg -> tie -> neutral
        assert _resolve_majority_sentiment([Sentiment.POSITIVE, Sentiment.NEGATIVE]) == Sentiment.NEUTRAL
        # 1 pos, 1 neu -> tie for top count -> neutral
        assert _resolve_majority_sentiment([Sentiment.POSITIVE, Sentiment.NEUTRAL]) == Sentiment.NEUTRAL
        # 3-way tie -> neutral
        assert _resolve_majority_sentiment([Sentiment.POSITIVE, Sentiment.NEUTRAL, Sentiment.NEGATIVE]) == Sentiment.NEUTRAL


# ---------------------------------------------------------------------------
# Single batched call and UNKNOWN handling
# ---------------------------------------------------------------------------
class TestSentimentBatchedAndUnknown:
    def test_single_batched_call(self):
        records = mini_records()
        call_count = 0

        underlying_fn = gold_clause_sentiment_fn()

        def tracked_sentiment_fn(clauses: List[str]) -> List[Tuple[Sentiment, float]]:
            nonlocal call_count
            call_count += 1
            return underlying_fn(clauses)

        stats = extract_aspect_sentiment(records, LEXICON_PATH, tracked_sentiment_fn)
        assert call_count == 1
        assert len(stats) > 0

    def test_unknown_clause_ignored(self):
        # Review with two clauses mentioning battery: one unknown, one positive
        records = [
            ReviewRecord(
                review_id="R1",
                review_text="Battery was replaced. Battery lasts long.",
                processing_status=ProcessingStatus.VALID,
                rating=5.0,
            )
        ]

        def stub_sentiment_fn(clauses: List[str]):
            # First clause returns UNKNOWN, second returns POSITIVE
            return [
                (Sentiment.UNKNOWN, 0.0),
                (Sentiment.POSITIVE, 0.9),
            ]

        stats = extract_aspect_sentiment(records, LEXICON_PATH, stub_sentiment_fn)
        battery_stat = next(s for s in stats if s.aspect_id == "battery")
        assert battery_stat.mentions == 1
        assert battery_stat.positive == 1
        assert battery_stat.negative == 0

    def test_review_with_only_unknown_not_counted(self):
        records = [
            ReviewRecord(
                review_id="R1",
                review_text="Battery was tested.",
                processing_status=ProcessingStatus.VALID,
                rating=5.0,
            )
        ]

        def stub_sentiment_fn(clauses: List[str]):
            return [(Sentiment.UNKNOWN, 0.0)]

        stats = extract_aspect_sentiment(records, LEXICON_PATH, stub_sentiment_fn)
        # battery has 0 valid mentions, so omitted
        assert all(s.aspect_id != "battery" for s in stats)


# ---------------------------------------------------------------------------
# Non-VALID records ignored & rating shuffling
# ---------------------------------------------------------------------------
class TestRecordFilteringAndRatingInvariance:
    def test_non_valid_records_ignored(self):
        records = [
            ReviewRecord(
                review_id="R1",
                review_text="Sound is excellent.",
                processing_status=ProcessingStatus.VALID,
                rating=5.0,
            ),
            ReviewRecord(
                review_id="R2",
                review_text="Sound is terrible.",
                processing_status=ProcessingStatus.INVALID,
                rating=1.0,
            ),
            ReviewRecord(
                review_id="R3",
                review_text="Sound is terrible.",
                processing_status=ProcessingStatus.DUPLICATE,
                rating=1.0,
            ),
        ]

        def stub_fn(clauses):
            return [(Sentiment.POSITIVE, 1.0) if "excellent" in c else (Sentiment.NEGATIVE, 1.0) for c in clauses]

        stats = extract_aspect_sentiment(records, LEXICON_PATH, stub_fn)
        sound_stat = next(s for s in stats if s.aspect_id == "sound")
        assert sound_stat.mentions == 1
        assert sound_stat.positive == 1
        assert sound_stat.negative == 0

    def test_shuffling_ratings_does_not_change_polarities(self):
        records = mini_records()
        sentiment_fn = gold_clause_sentiment_fn()

        stats_original = extract_aspect_sentiment(records, LEXICON_PATH, sentiment_fn)

        # Shuffle ratings among records
        ratings = [r.rating for r in records]
        random.seed(42)
        random.shuffle(ratings)
        for r, new_rating in zip(records, ratings):
            r.rating = new_rating

        stats_shuffled = extract_aspect_sentiment(records, LEXICON_PATH, sentiment_fn)

        for s_orig, s_shuf in zip(stats_original, stats_shuffled):
            assert s_orig.aspect_id == s_shuf.aspect_id
            assert s_orig.mentions == s_shuf.mentions
            assert s_orig.positive == s_shuf.positive
            assert s_orig.neutral == s_shuf.neutral
            assert s_orig.negative == s_shuf.negative


# ---------------------------------------------------------------------------
# Mini fixture exact match against expected_kpis.json
# ---------------------------------------------------------------------------
class TestMiniFixtureAspectExpectations:
    def test_mini_fixture_aspect_stats_and_priority(self):
        records = mini_records()
        sentiment_fn = gold_clause_sentiment_fn()
        raw_stats = extract_aspect_sentiment(records, LEXICON_PATH, sentiment_fn, min_mentions=5, min_share=0.01)

        # calculate priority matrix
        stats = calculate_priority_matrix(raw_stats, accepted_count=len(records), threshold_pct=25.0)
        by_id = {s.aspect_id: s for s in stats}

        expected = json.loads(EXPECTED_JSON.read_text())["aspects"]

        # sound 11 mentions, battery 6, comfort 4, price 5, delivery 3
        assert by_id["sound"].mentions == 11
        assert by_id["battery"].mentions == 6
        assert by_id["comfort"].mentions == 4
        assert by_id["price"].mentions == 5
        assert by_id["delivery"].mentions == 3

        # comfort and delivery low_support with no quadrant
        assert by_id["comfort"].low_support is True
        assert by_id["comfort"].quadrant is None
        assert by_id["delivery"].low_support is True
        assert by_id["delivery"].quadrant is None

        # battery fix_first, sound protect_strength, price low_priority
        assert by_id["battery"].low_support is False
        assert by_id["battery"].quadrant == Quadrant.FIX_FIRST

        assert by_id["sound"].low_support is False
        assert by_id["sound"].quadrant == Quadrant.PROTECT_STRENGTH

        assert by_id["price"].low_support is False
        assert by_id["price"].quadrant == Quadrant.LOW_PRIORITY

        # Compare detailed values against expected JSON (tolerance 0.01 for pct, 0.05 for CI)
        for asp_id, exp in expected.items():
            act = by_id[asp_id]
            assert act.mentions == exp["mentions"]
            assert act.positive == exp["positive"]
            assert act.neutral == exp["neutral"]
            assert act.negative == exp["negative"]
            assert act.mention_pct == pytest.approx(exp["mention_pct"], abs=0.01)
            assert act.negative_pct == pytest.approx(exp["negative_pct"], abs=0.01)
            assert act.negative_ci_low == pytest.approx(exp["negative_ci_low"], abs=0.05)
            assert act.negative_ci_high == pytest.approx(exp["negative_ci_high"], abs=0.05)
            assert act.priority_pct == pytest.approx(exp["priority_pct"], abs=0.01)
            assert act.avg_rating_with == pytest.approx(exp["avg_rating_with"], abs=0.001)
            assert act.avg_rating_without == pytest.approx(exp["avg_rating_without"], abs=0.001)
            assert act.rating_impact == pytest.approx(exp["rating_impact"], abs=0.001)


# ---------------------------------------------------------------------------
# Priority matrix edge cases
# ---------------------------------------------------------------------------
class TestPriorityMatrixEdgeCases:
    def test_even_number_of_eligible_aspects(self):
        # 4 eligible aspects with mention_pct: 10, 20, 30, 40 -> median is (20 + 30)/2 = 25.0
        aspects = [
            AspectStat(
                aspect_id="a1", label="A1", mentions=10, positive=5, neutral=3, negative=2,
                mention_pct=10.0, positive_pct=50.0, neutral_pct=30.0, negative_pct=20.0,
                priority_pct=2.0, low_support=False,
            ),
            AspectStat(
                aspect_id="a2", label="A2", mentions=20, positive=10, neutral=4, negative=6,
                mention_pct=20.0, positive_pct=50.0, neutral_pct=20.0, negative_pct=30.0,
                priority_pct=6.0, low_support=False,
            ),
            AspectStat(
                aspect_id="a3", label="A3", mentions=30, positive=15, neutral=5, negative=10,
                mention_pct=30.0, positive_pct=50.0, neutral_pct=16.67, negative_pct=33.33,
                priority_pct=10.0, low_support=False,
            ),
            AspectStat(
                aspect_id="a4", label="A4", mentions=40, positive=30, neutral=6, negative=4,
                mention_pct=40.0, positive_pct=75.0, neutral_pct=15.0, negative_pct=10.0,
                priority_pct=4.0, low_support=False,
            ),
        ]
        calculate_priority_matrix(aspects, accepted_count=100, threshold_pct=25.0)

        # Median = 25.0
        # a1: freq 10 < 25 (low), neg 20 < 25 (low) -> low_priority
        assert aspects[0].quadrant == Quadrant.LOW_PRIORITY
        # a2: freq 20 < 25 (low), neg 30 >= 25 (high) -> monitor
        assert aspects[1].quadrant == Quadrant.MONITOR
        # a3: freq 30 >= 25 (high), neg 33.33 >= 25 (high) -> fix_first
        assert aspects[2].quadrant == Quadrant.FIX_FIRST
        # a4: freq 40 >= 25 (high), neg 10 < 25 (low) -> protect_strength
        assert aspects[3].quadrant == Quadrant.PROTECT_STRENGTH

        assert priority_note(aspects) is None

    def test_all_equal_mention_pct(self):
        # All eligible aspects have the same mention_pct -> all count as high frequency
        aspects = [
            AspectStat(
                aspect_id="a1", label="A1", mentions=10, positive=5, neutral=2, negative=3,
                mention_pct=20.0, positive_pct=50.0, neutral_pct=20.0, negative_pct=30.0,
                priority_pct=3.0, low_support=False,
            ),
            AspectStat(
                aspect_id="a2", label="A2", mentions=10, positive=8, neutral=1, negative=1,
                mention_pct=20.0, positive_pct=80.0, neutral_pct=10.0, negative_pct=10.0,
                priority_pct=1.0, low_support=False,
            ),
        ]
        calculate_priority_matrix(aspects, accepted_count=50, threshold_pct=25.0)
        # Both are high frequency:
        # a1: high freq, high neg (30 >= 25) -> fix_first
        assert aspects[0].quadrant == Quadrant.FIX_FIRST
        # a2: high freq, low neg (10 < 25) -> protect_strength
        assert aspects[1].quadrant == Quadrant.PROTECT_STRENGTH

    def test_fewer_than_two_eligible_aspects(self):
        aspects = [
            AspectStat(
                aspect_id="a1", label="A1", mentions=2, positive=1, neutral=0, negative=1,
                mention_pct=10.0, positive_pct=50.0, neutral_pct=0.0, negative_pct=50.0,
                priority_pct=5.0, low_support=True,
            ),
            AspectStat(
                aspect_id="a2", label="A2", mentions=20, positive=10, neutral=5, negative=5,
                mention_pct=50.0, positive_pct=50.0, neutral_pct=25.0, negative_pct=25.0,
                priority_pct=10.0, low_support=False,
            ),
        ]
        calculate_priority_matrix(aspects, accepted_count=20, threshold_pct=25.0)
        assert aspects[0].quadrant is None
        assert aspects[1].quadrant is None

        note = priority_note(aspects)
        assert note is not None
        assert "Fewer than two eligible aspects" in note


# ---------------------------------------------------------------------------
# KPI Store Builder tests
# ---------------------------------------------------------------------------
class TestKPIBuilder:
    def test_build_kpi_store(self):
        records = mini_records()
        sentiment_fn = gold_clause_sentiment_fn()
        raw_stats = extract_aspect_sentiment(records, LEXICON_PATH, sentiment_fn, min_mentions=5, min_share=0.01)
        stats = calculate_priority_matrix(raw_stats, accepted_count=len(records), threshold_pct=25.0)

        store = build_kpi_store(records, stats, min_support_count=5)

        # Check method KPI
        assert store.has("method.min_support")
        assert store.get("method.min_support").value == 5
        assert store.get("method.min_support").unit == "count"

        # Check Phase 4A keys present
        assert store.has("dataset.total_rows")
        assert store.has("rating.average")
        assert store.has("sentiment.pct.positive")
        assert store.has("comparison.mean_rating.positive")

        # Check aspect keys for sound
        expected_sound_keys = [
            "aspect.sound.mentions",
            "aspect.sound.mention_pct",
            "aspect.sound.positive_pct",
            "aspect.sound.neutral_pct",
            "aspect.sound.negative_pct",
            "aspect.sound.negative_ci_low",
            "aspect.sound.negative_ci_high",
            "aspect.sound.priority_pct",
            "aspect.sound.avg_rating_with",
            "aspect.sound.avg_rating_without",
            "aspect.sound.rating_impact",
            "aspect.sound.quadrant",
            "aspect.sound.low_support",
        ]
        for key in expected_sound_keys:
            assert store.has(key), f"Missing key: {key}"

        assert store.get("aspect.sound.mentions").value == 11
        assert store.get("aspect.sound.quadrant").value == "protect_strength"
        assert store.get("aspect.sound.low_support").value == "no"

        # Comfort has low_support and no quadrant
        assert store.get("aspect.comfort.low_support").value == "yes"
        assert not store.has("aspect.comfort.quadrant")  # omitted when None

    def test_empty_input(self):
        store = build_kpi_store([], [], min_support_count=5)
        assert store.has("method.min_support")
        assert store.get("dataset.total_rows").value == 0
