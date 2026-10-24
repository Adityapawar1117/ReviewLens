"""Tests for Phase 4A analytics: ratings, sentiment, dataset, correlation, and stats."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from analytics.correlation import (
    compute_comparison_kpis,
    compute_rating_sentiment_crosstab,
)
from analytics.dataset_metrics import compute_dataset_kpis
from analytics.ratings import compute_rating_kpis
from analytics.sentiment_metrics import compute_sentiment_kpis
from analytics.stats import is_low_support, min_support, wilson_score_interval
from core.contracts import ProcessingStatus, ReviewRecord, Sentiment
from tests.helpers import gold_clause_sentiment_fn, mini_records


@pytest.fixture
def expected_fixture_kpis():
    path = Path(__file__).parent / "fixtures" / "expected_kpis.json"
    return json.loads(path.read_text())["kpis"]


# ---------------------------------------------------------------------------
# Mini fixture tests
# ---------------------------------------------------------------------------
def test_mini_fixture_ratings(expected_fixture_kpis):
    records = mini_records()
    kpis = compute_rating_kpis(records)

    assert kpis["rating.average"].value == 3.5
    assert kpis["rating.average"].unit == "rating"
    assert kpis["rating.average"].n == 20
    assert kpis["rating.average"].value == expected_fixture_kpis["average_rating"]

    expected_counts = {5: 8, 4: 4, 3: 2, 2: 2, 1: 4}
    expected_pcts = {5: 40.0, 4: 20.0, 3: 10.0, 2: 10.0, 1: 20.0}

    for star in range(1, 6):
        cnt_kpi = kpis[f"rating.count.{star}"]
        pct_kpi = kpis[f"rating.pct.{star}"]

        assert cnt_kpi.value == expected_counts[star]
        assert cnt_kpi.unit == "count"
        assert cnt_kpi.n == 20
        assert cnt_kpi.value == expected_fixture_kpis["rating_counts"][str(star)]

        assert pct_kpi.value == expected_pcts[star]
        assert pct_kpi.unit == "percent"
        assert pct_kpi.n == 20
        assert pct_kpi.value == expected_fixture_kpis["rating_pct"][str(star)]


def test_mini_fixture_sentiment(expected_fixture_kpis):
    records = mini_records()
    kpis = compute_sentiment_kpis(records)

    expected_counts = {"positive": 11, "neutral": 3, "negative": 6, "unknown": 0}
    expected_pcts = {"positive": 55.0, "neutral": 15.0, "negative": 30.0}

    for s_name, exp_cnt in expected_counts.items():
        cnt_kpi = kpis[f"sentiment.count.{s_name}"]
        assert cnt_kpi.value == exp_cnt
        assert cnt_kpi.unit == "count"
        assert cnt_kpi.n == 20
        if s_name != "unknown":
            assert cnt_kpi.value == expected_fixture_kpis["sentiment_counts"][s_name]

    for s_name, exp_pct in expected_pcts.items():
        pct_kpi = kpis[f"sentiment.pct.{s_name}"]
        assert pct_kpi.value == exp_pct
        assert pct_kpi.unit == "percent"
        assert pct_kpi.n == 20
        assert pct_kpi.value == expected_fixture_kpis["sentiment_pct"][s_name]


def test_mini_fixture_dataset():
    records = mini_records()
    kpis = compute_dataset_kpis(records)

    assert kpis["dataset.total_rows"].value == 20
    assert kpis["dataset.total_rows"].unit == "count"
    assert kpis["dataset.accepted_rows"].value == 20
    assert kpis["dataset.accepted_rows"].unit == "count"
    assert kpis["dataset.excluded_rows"].value == 0
    assert kpis["dataset.excluded_rows"].unit == "count"
    assert kpis["dataset.duplicate_rows"].value == 0
    assert kpis["dataset.duplicate_rows"].unit == "count"
    assert kpis["dataset.skipped_rows"].value == 0
    assert kpis["dataset.skipped_rows"].unit == "count"

    assert kpis["dataset.date_start"].value == "2026-01-05"
    assert kpis["dataset.date_start"].unit == "text"
    assert kpis["dataset.date_end"].value == "2026-07-05"
    assert kpis["dataset.date_end"].unit == "text"


def test_mini_fixture_correlation():
    records = mini_records()
    res = compute_rating_sentiment_crosstab(records)
    crosstab = res["crosstab"]

    # 5 stars positive 8
    assert crosstab[5]["positive"] == 8
    assert crosstab[5]["neutral"] == 0
    assert crosstab[5]["negative"] == 0

    # 4 stars positive 3 and neutral 1
    assert crosstab[4]["positive"] == 3
    assert crosstab[4]["neutral"] == 1
    assert crosstab[4]["negative"] == 0

    # 3 stars neutral 2
    assert crosstab[3]["positive"] == 0
    assert crosstab[3]["neutral"] == 2
    assert crosstab[3]["negative"] == 0

    # 2 stars negative 2
    assert crosstab[2]["positive"] == 0
    assert crosstab[2]["neutral"] == 0
    assert crosstab[2]["negative"] == 2

    # 1 star negative 4
    assert crosstab[1]["positive"] == 0
    assert crosstab[1]["neutral"] == 0
    assert crosstab[1]["negative"] == 4

    # mean ratings: positive 52/11, neutral 10/3, negative 4/3
    mean_ratings = res["mean_ratings"]
    assert mean_ratings["positive"] == pytest.approx(52 / 11)
    assert mean_ratings["neutral"] == pytest.approx(10 / 3)
    assert mean_ratings["negative"] == pytest.approx(4 / 3)

    comp_kpis = compute_comparison_kpis(records)
    assert comp_kpis["comparison.mean_rating.positive"].value == pytest.approx(52 / 11)
    assert comp_kpis["comparison.mean_rating.neutral"].value == pytest.approx(10 / 3)
    assert comp_kpis["comparison.mean_rating.negative"].value == pytest.approx(4 / 3)


# ---------------------------------------------------------------------------
# Stats tests
# ---------------------------------------------------------------------------
def test_wilson_score_interval_values():
    low, high = wilson_score_interval(0, 10)
    assert low == pytest.approx(0.0, abs=0.05)
    assert high == pytest.approx(27.75, abs=0.05)

    low, high = wilson_score_interval(10, 10)
    assert low == pytest.approx(72.25, abs=0.05)
    assert high == pytest.approx(100.0, abs=0.05)

    low, high = wilson_score_interval(4, 6)
    assert low == pytest.approx(30.0, abs=0.05)
    assert high == pytest.approx(90.3, abs=0.05)


def test_wilson_score_interval_validation():
    with pytest.raises(ValueError, match="total must be greater than 0"):
        wilson_score_interval(0, 0)

    with pytest.raises(ValueError, match="successes must be between 0 and total"):
        wilson_score_interval(-1, 10)

    with pytest.raises(ValueError, match="successes must be between 0 and total"):
        wilson_score_interval(11, 10)


def test_support_rules():
    assert min_support(20, min_mentions=5, min_share=0.01) == 5
    assert min_support(316, min_mentions=5, min_share=0.01) == 5
    assert min_support(1000, min_mentions=5, min_share=0.01) == 10

    # Settings defaults
    assert min_support(20) == 5
    assert min_support(316) == 5
    assert min_support(1000) == 10

    assert is_low_support(4, 20) is True
    assert is_low_support(5, 20) is False
    assert is_low_support(9, 1000) is True
    assert is_low_support(10, 1000) is False


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------
def test_empty_records():
    r_kpis = compute_rating_kpis([])
    assert r_kpis["rating.average"].value == 0.0
    assert r_kpis["rating.count.1"].value == 0
    assert r_kpis["rating.pct.1"].value == 0.0

    s_kpis = compute_sentiment_kpis([])
    assert s_kpis["sentiment.count.positive"].value == 0
    assert s_kpis["sentiment.count.unknown"].value == 0
    assert s_kpis["sentiment.pct.positive"].value == 0.0

    d_kpis = compute_dataset_kpis([])
    assert d_kpis["dataset.total_rows"].value == 0
    assert d_kpis["dataset.accepted_rows"].value == 0
    assert d_kpis["dataset.excluded_rows"].value == 0
    assert "dataset.date_start" not in d_kpis
    assert "dataset.date_end" not in d_kpis

    c_res = compute_rating_sentiment_crosstab([])
    assert c_res["mean_ratings"] == {}
    assert c_res["kpis"] == {}
    assert c_res["crosstab"][5]["positive"] == 0


def test_non_valid_records_ignored():
    records = [
        ReviewRecord(
            review_id="R1",
            rating=5.0,
            sentiment=Sentiment.POSITIVE,
            processing_status=ProcessingStatus.VALID,
        ),
        ReviewRecord(
            review_id="R2",
            rating=1.0,
            sentiment=Sentiment.NEGATIVE,
            processing_status=ProcessingStatus.INVALID,
        ),
        ReviewRecord(
            review_id="R3",
            rating=1.0,
            sentiment=Sentiment.NEGATIVE,
            processing_status=ProcessingStatus.DUPLICATE,
        ),
        ReviewRecord(
            review_id="R4",
            rating=1.0,
            sentiment=Sentiment.NEGATIVE,
            processing_status=ProcessingStatus.SKIPPED,
        ),
    ]

    r_kpis = compute_rating_kpis(records)
    # Only R1 is accepted
    assert r_kpis["rating.average"].value == 5.0
    assert r_kpis["rating.average"].n == 1
    assert r_kpis["rating.count.5"].value == 1
    assert r_kpis["rating.count.1"].value == 0

    s_kpis = compute_sentiment_kpis(records)
    assert s_kpis["sentiment.count.positive"].value == 1
    assert s_kpis["sentiment.count.negative"].value == 0

    d_kpis = compute_dataset_kpis(records)
    assert d_kpis["dataset.total_rows"].value == 4
    assert d_kpis["dataset.accepted_rows"].value == 1
    assert d_kpis["dataset.excluded_rows"].value == 3
    assert d_kpis["dataset.duplicate_rows"].value == 1
    assert d_kpis["dataset.skipped_rows"].value == 1


def test_all_unknown_sentiment():
    records = [
        ReviewRecord(
            review_id="R1",
            sentiment=Sentiment.UNKNOWN,
            processing_status=ProcessingStatus.VALID,
        ),
        ReviewRecord(
            review_id="R2",
            sentiment=Sentiment.UNKNOWN,
            processing_status=ProcessingStatus.VALID,
        ),
    ]
    s_kpis = compute_sentiment_kpis(records)
    assert s_kpis["sentiment.count.unknown"].value == 2
    assert s_kpis["sentiment.count.positive"].value == 0
    assert s_kpis["sentiment.pct.positive"].value == 0.0
    assert s_kpis["sentiment.pct.positive"].n == 0


def test_decimal_ratings_rounding():
    records = [
        ReviewRecord(
            review_id="R1",
            rating=4.5,
            processing_status=ProcessingStatus.VALID,
        ),
        ReviewRecord(
            review_id="R2",
            rating=4.4,
            processing_status=ProcessingStatus.VALID,
        ),
    ]
    r_kpis = compute_rating_kpis(records)
    # Average uses raw: (4.5 + 4.4) / 2 = 4.45
    assert r_kpis["rating.average"].value == pytest.approx(4.45)
    # 4.5 rounds half up to 5 stars
    assert r_kpis["rating.count.5"].value == 1
    # 4.4 rounds to 4 stars
    assert r_kpis["rating.count.4"].value == 1


def test_missing_ratings_ignored():
    records = [
        ReviewRecord(
            review_id="R1",
            rating=4.0,
            processing_status=ProcessingStatus.VALID,
        ),
        ReviewRecord(
            review_id="R2",
            rating=None,
            processing_status=ProcessingStatus.VALID,
        ),
    ]
    r_kpis = compute_rating_kpis(records)
    assert r_kpis["rating.average"].value == 4.0
    assert r_kpis["rating.average"].n == 1


def test_empty_class_omitted_in_comparison():
    records = [
        ReviewRecord(
            review_id="R1",
            rating=5.0,
            sentiment=Sentiment.POSITIVE,
            processing_status=ProcessingStatus.VALID,
        )
    ]
    comp = compute_comparison_kpis(records)
    assert "comparison.mean_rating.positive" in comp
    assert "comparison.mean_rating.neutral" not in comp
    assert "comparison.mean_rating.negative" not in comp


# ---------------------------------------------------------------------------
# Helper tests
# ---------------------------------------------------------------------------
def test_helpers_mini_records_and_clauses():
    records = mini_records()
    assert len(records) == 20
    assert all(r.processing_status == ProcessingStatus.VALID for r in records)
    assert all(r.sentiment != Sentiment.UNKNOWN for r in records)

    clause_fn = gold_clause_sentiment_fn()
    res = clause_fn(["Battery lasts for days"])
    assert res == [(Sentiment.POSITIVE, 1.0)]

    # 0 match raises
    with pytest.raises(ValueError, match="matched 0 reviews"):
        clause_fn(["Non-existent clause not found anywhere in mini reviews"])

    # Multiple matches raises
    with pytest.raises(ValueError, match="matched .* reviews"):
        clause_fn(["sound"])  # appears in multiple reviews

