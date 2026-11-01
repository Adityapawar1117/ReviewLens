"""Tests for Phase 5: evidence builder and payload construction."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import pytest

from aggregation.evidence_builder import (
    build_evidence_items,
    build_evidence_payload,
    format_snippet,
    payload_prompt_parts,
    slice_payload,
)
from analytics.aspects import (
    AspectMention,
    analyze_aspects,
    extract_aspect_mentions,
    extract_aspect_sentiment,
)
from analytics.kpi_builder import build_kpi_store
from analytics.priority import calculate_priority_matrix
from config.settings import get_settings
from core.contracts import (
    AspectStat,
    BusinessContext,
    EvidencePayload,
    KPIStore,
    ProcessingStatus,
    ReviewRecord,
    Sentiment,
)
from tests.helpers import gold_clause_sentiment_fn, mini_records

LEXICON_PATH = Path(__file__).resolve().parents[1] / "config" / "aspect_lexicon.yaml"


# ---------------------------------------------------------------------------
# 1. Single pass and permanent consistency tests for analytics/aspects.py
# ---------------------------------------------------------------------------
def test_analyze_aspects_single_batched_sentiment_call():
    """Verify that analyze_aspects makes exactly ONE batched call to sentiment_fn."""
    records = mini_records()
    call_count = 0
    base_fn = gold_clause_sentiment_fn()

    def counting_sentiment_fn(clauses: List[str]) -> List[Tuple[Sentiment, float]]:
        nonlocal call_count
        call_count += 1
        return base_fn(clauses)

    stats, mentions = analyze_aspects(records, LEXICON_PATH, counting_sentiment_fn)
    assert call_count == 1, f"sentiment_fn called {call_count} times; expected exactly 1"
    assert len(stats) > 0
    assert len(mentions) > 0


def test_aspects_mentions_permanent_consistency():
    """Verify for every aspect:
    - Exactly one mention per review per aspect.
    - Mentions per polarity match positive, neutral, negative counts in AspectStat.
    """
    records = mini_records()
    sentiment_fn = gold_clause_sentiment_fn()
    stats, mentions = analyze_aspects(records, LEXICON_PATH, sentiment_fn, min_mentions=5, min_share=0.01)

    # 1. Exactly one mention per review per aspect
    seen_pairs = set()
    for m in mentions:
        pair = (m.review_id, m.aspect_id)
        assert pair not in seen_pairs, f"Duplicate mention for (review, aspect): {pair}"
        seen_pairs.add(pair)

    # 2. Counts per polarity equal AspectStat counts
    by_aspect_stat = {s.aspect_id: s for s in stats}
    for asp_id, stat in by_aspect_stat.items():
        asp_mentions = [m for m in mentions if m.aspect_id == asp_id]
        assert len(asp_mentions) == stat.mentions
        pos_cnt = sum(1 for m in asp_mentions if m.polarity == Sentiment.POSITIVE)
        neu_cnt = sum(1 for m in asp_mentions if m.polarity == Sentiment.NEUTRAL)
        neg_cnt = sum(1 for m in asp_mentions if m.polarity == Sentiment.NEGATIVE)

        assert pos_cnt == stat.positive
        assert neu_cnt == stat.neutral
        assert neg_cnt == stat.negative


def test_aspects_wrappers_consistency():
    """Verify extract_aspect_sentiment and extract_aspect_mentions match analyze_aspects."""
    records = mini_records()
    sentiment_fn = gold_clause_sentiment_fn()

    stats_both, mentions_both = analyze_aspects(records, LEXICON_PATH, sentiment_fn, min_mentions=5, min_share=0.01)
    stats_wrap = extract_aspect_sentiment(records, LEXICON_PATH, sentiment_fn, min_mentions=5, min_share=0.01)
    mentions_wrap = extract_aspect_mentions(records, LEXICON_PATH, sentiment_fn, min_mentions=5, min_share=0.01)

    assert [s.model_dump() for s in stats_wrap] == [s.model_dump() for s in stats_both]
    assert mentions_wrap == mentions_both


# ---------------------------------------------------------------------------
# 2. Rule 10 Mini Fixture Exact Assertions
# ---------------------------------------------------------------------------
@pytest.fixture
def mini_payload_setup():
    records = mini_records()
    sentiment_fn = gold_clause_sentiment_fn()
    stats, mentions = analyze_aspects(records, LEXICON_PATH, sentiment_fn, min_mentions=5, min_share=0.01)
    aspects = calculate_priority_matrix(stats, accepted_count=len(records), threshold_pct=25.0)
    kpi_store = build_kpi_store(records, aspects, min_support_count=5)
    dataset_counts = {
        "total_rows": 20,
        "accepted_rows": 20,
        "excluded_rows": 0,
        "duplicate_rows": 0,
        "invalid_by_reason": {},
        "language_counts": {"en": 20},
        "pii_redactions": {},
    }
    settings = get_settings()
    payload = build_evidence_payload(
        records=records,
        aspects=aspects,
        mentions=mentions,
        kpi_store=kpi_store,
        dataset_counts=dataset_counts,
        business_context=BusinessContext(product_name="Aura X1", report_type="executive"),
        settings=settings,
        max_items=150,
    )
    return records, aspects, mentions, kpi_store, dataset_counts, payload


def test_mini_fixture_rule_10(mini_payload_setup):
    records, aspects, mentions, kpi_store, dataset_counts, payload = mini_payload_setup

    # Exactly 23 evidence items in total
    assert len(payload.evidence_items) == 23

    # Counts per aspect: sound 6, battery 5, comfort 4, delivery 3, price 5
    by_aspect = {a.aspect_id: a for a in payload.aspects}
    assert len(by_aspect["sound"].example_evidence_ids) == 6
    assert len(by_aspect["battery"].example_evidence_ids) == 5
    assert len(by_aspect["comfort"].example_evidence_ids) == 4
    assert len(by_aspect["delivery"].example_evidence_ids) == 3
    assert len(by_aspect["price"].example_evidence_ids) == 5

    ev_by_id = {e.evidence_id: e for e in payload.evidence_items}

    # Battery negative evidence is exactly reviews R015, R016, R017 in that order, and R019 is not included
    battery_items = [ev_by_id[eid] for eid in by_aspect["battery"].example_evidence_ids]
    battery_neg_rids = [item.review_id for item in battery_items if item.polarity == Sentiment.NEGATIVE]
    assert battery_neg_rids == ["R015", "R016", "R017"]
    assert "R019" not in [item.review_id for item in battery_items]

    # Sound positive evidence is exactly R001, R002, R004
    sound_items = [ev_by_id[eid] for eid in by_aspect["sound"].example_evidence_ids]
    sound_pos_rids = [item.review_id for item in sound_items if item.polarity == Sentiment.POSITIVE]
    assert sound_pos_rids == ["R001", "R002", "R004"]

    # Sound breakdown: 3 positive, 1 negative, 2 neutral
    assert sum(1 for item in sound_items if item.polarity == Sentiment.POSITIVE) == 3
    assert sum(1 for item in sound_items if item.polarity == Sentiment.NEGATIVE) == 1
    assert sum(1 for item in sound_items if item.polarity == Sentiment.NEUTRAL) == 2

    # Every example_evidence_id resolves
    known_ids = payload.evidence_id_set()
    for a in payload.aspects:
        for eid in a.example_evidence_ids:
            assert eid in known_ids

    # IDs are unique and run from EV0001 without gaps
    ev_ids = [e.evidence_id for e in payload.evidence_items]
    assert len(ev_ids) == len(set(ev_ids))
    assert ev_ids == [f"EV{i:04d}" for i in range(1, 24)]

    # Running twice on the same input gives byte-identical payload JSON
    payload2 = build_evidence_payload(
        records=records,
        aspects=aspects,
        mentions=mentions,
        kpi_store=kpi_store,
        dataset_counts=dataset_counts,
        business_context=BusinessContext(product_name="Aura X1", report_type="executive"),
        settings=get_settings(),
        max_items=150,
    )
    dump1 = json.dumps(payload.model_dump(mode="json"), sort_keys=True)
    dump2 = json.dumps(payload2.model_dump(mode="json"), sort_keys=True)
    assert dump1 == dump2

    # Every snippet is a substring of its review's review_text (ignoring case and extra whitespace)
    record_text_map = {r.review_id: " ".join((r.review_text or "").lower().split()) for r in records}
    for e in payload.evidence_items:
        full_review_clean = record_text_map[e.review_id]
        if e.snippet.endswith("..."):
            prefix = " ".join(e.snippet[:-3].lower().split())
            assert prefix in full_review_clean, f"Prefix {prefix!r} not in review {full_review_clean!r}"
        else:
            clean_snip = " ".join(e.snippet.lower().split())
            assert clean_snip in full_review_clean, f"Snippet {clean_snip!r} not in review {full_review_clean!r}"


# ---------------------------------------------------------------------------
# 3. Privacy: No Leak of review_text_original or PII
# ---------------------------------------------------------------------------
def test_privacy_no_leak_of_original_or_email():
    """Verify that review_text_original (e.g. personal email) never leaks into payload JSON."""
    records = [
        ReviewRecord(
            review_id="P1",
            review_text="Sound quality is great [EMAIL]",
            review_text_original="Sound quality is great alice@secretcompany.com",
            rating=5.0,
            processing_status=ProcessingStatus.VALID,
        )
    ]
    mentions = [
        AspectMention(
            review_id="P1",
            aspect_id="sound",
            polarity=Sentiment.POSITIVE,
            confidence=0.95,
            clause_text="Sound quality is great [EMAIL]",
        )
    ]
    aspects = [
        AspectStat(
            aspect_id="sound",
            label="Sound quality",
            mentions=1,
            positive=1,
            neutral=0,
            negative=0,
            mention_pct=100.0,
            positive_pct=100.0,
            neutral_pct=0.0,
            negative_pct=0.0,
            priority_pct=0.0,
            low_support=False,
        )
    ]
    kpi_store = build_kpi_store(records, aspects, min_support_count=5)
    dataset_counts = {
        "total_rows": 1,
        "accepted_rows": 1,
        "excluded_rows": 0,
        "duplicate_rows": 0,
        "invalid_by_reason": {},
        "language_counts": {"en": 1},
        "pii_redactions": {"EMAIL": 1},
    }

    payload = build_evidence_payload(
        records=records,
        aspects=aspects,
        mentions=mentions,
        kpi_store=kpi_store,
        dataset_counts=dataset_counts,
        business_context=BusinessContext(),
        settings=get_settings(),
    )
    payload_json = json.dumps(payload.model_dump(mode="json"))

    assert "alice@secretcompany.com" not in payload_json
    assert "secretcompany" not in payload_json


# ---------------------------------------------------------------------------
# 4. Snippet Formatting and Truncation
# ---------------------------------------------------------------------------
def test_format_snippet_word_boundary_truncation():
    # <= 200 chars: returned intact
    short_text = "This is a clean short clause about the headphones."
    assert format_snippet(short_text) == short_text

    # > 200 chars: cut on word boundary with ellipsis
    long_words = ["word"] * 50  # 50 words * 5 chars = ~250 chars
    long_text = " ".join(long_words)
    snip = format_snippet(long_text, max_chars=200)

    assert snip.endswith("...")
    assert len(snip) <= 203  # 200 chars prefix + "..."
    prefix = snip[:-3]
    # Prefix must be at word boundary (not cut inside a word)
    assert not prefix.endswith("wor")
    assert prefix.endswith("word")
    assert long_text.startswith(prefix)


# ---------------------------------------------------------------------------
# 5. Duplicate ID Validation
# ---------------------------------------------------------------------------
def test_duplicate_review_ids_raise_value_error():
    records = [
        ReviewRecord(review_id="R001", review_text="Good sound", processing_status=ProcessingStatus.VALID),
        ReviewRecord(review_id="R001", review_text="Another sound", processing_status=ProcessingStatus.VALID),
        ReviewRecord(review_id="R002", review_text="More sound", processing_status=ProcessingStatus.VALID),
        ReviewRecord(review_id="R002", review_text="Duplicate sound", processing_status=ProcessingStatus.VALID),
    ]
    with pytest.raises(ValueError, match="Duplicate review_id values found in valid records"):
        build_evidence_payload(
            records=records,
            aspects=[],
            mentions=[],
            kpi_store=KPIStore(),
            dataset_counts={"total_rows": 4, "accepted_rows": 4},
            business_context=BusinessContext(),
            settings=get_settings(),
        )


# ---------------------------------------------------------------------------
# 6. Evidence Trimming and Aspect Preservation
# ---------------------------------------------------------------------------
def test_evidence_trimming_preserves_aspects():
    """Verify that when max_items forces trimming:
    - Aspects are NEVER removed from payload.aspects.
    - Dropped aspects have example_evidence_ids empty.
    - A plain-English dataset warning is appended.
    """
    aspects = [
        AspectStat(
            aspect_id="sound", label="Sound", mentions=10, positive=10, neutral=0, negative=0,
            mention_pct=50.0, positive_pct=100.0, neutral_pct=0.0, negative_pct=0.0, priority_pct=10.0, low_support=False,
        ),
        AspectStat(
            aspect_id="battery", label="Battery", mentions=10, positive=10, neutral=0, negative=0,
            mention_pct=50.0, positive_pct=100.0, neutral_pct=0.0, negative_pct=0.0, priority_pct=5.0, low_support=False,
        ),
    ]
    mentions = [
        AspectMention(review_id=f"RS{i}", aspect_id="sound", polarity=Sentiment.POSITIVE, confidence=1.0, clause_text="Sound")
        for i in range(10)
    ] + [
        AspectMention(review_id=f"RB{i}", aspect_id="battery", polarity=Sentiment.POSITIVE, confidence=1.0, clause_text="Battery")
        for i in range(10)
    ]
    records = [
        ReviewRecord(review_id=m.review_id, review_text=m.clause_text, processing_status=ProcessingStatus.VALID)
        for m in mentions
    ]

    # max_items=2: k=3 gives 6, k=2 gives 4, k=1 gives 2 -> fits at k=1
    ev_items, updated_asps, warning = build_evidence_items(records, aspects, mentions, max_items=2)
    assert len(ev_items) == 2
    assert "reduced to 1 example" in warning

    # max_items=1: k=1 gives 2 -> exceeds max_items, so aspect with lowest priority_pct (battery: 5.0 vs sound: 10.0) is dropped from evidence
    ev_items, updated_asps, warning = build_evidence_items(records, aspects, mentions, max_items=1)
    assert len(ev_items) == 1
    # Both aspects must still be present in updated_asps!
    assert [a.aspect_id for a in updated_asps] == ["sound", "battery"]
    by_id = {a.aspect_id: a for a in updated_asps}
    assert len(by_id["sound"].example_evidence_ids) == 1
    assert len(by_id["battery"].example_evidence_ids) == 0  # dropped aspect has empty example_evidence_ids
    assert "dropped evidence for lowest priority aspect(s): Battery" in warning


# ---------------------------------------------------------------------------
# 7. Dataset Warnings Check
# ---------------------------------------------------------------------------
def test_dataset_warnings_rules():
    records = [
        ReviewRecord(review_id="R1", review_text="Great", sentiment=Sentiment.UNKNOWN, processing_status=ProcessingStatus.VALID),
        ReviewRecord(review_id="R2", review_text="Hola", processing_status=ProcessingStatus.SKIPPED, status_reason="non-English (es, 0.99)"),
    ]
    aspects = [
        AspectStat(
            aspect_id="comfort", label="Comfort", mentions=2, positive=2, neutral=0, negative=0,
            mention_pct=5.0, positive_pct=100.0, neutral_pct=0.0, negative_pct=0.0, priority_pct=0.0, low_support=True,
        )
    ]
    kpi_store = build_kpi_store(records, aspects, min_support_count=5)
    counts = {
        "total_rows": 2,
        "accepted_rows": 1,
        "excluded_rows": 1,  # 50% > 10%
        "duplicate_rows": 0,
        "invalid_by_reason": {},
        "language_counts": {"en": 1, "es": 1},
        "pii_redactions": {},
    }
    payload = build_evidence_payload(
        records=records,
        aspects=aspects,
        mentions=[],
        kpi_store=kpi_store,
        dataset_counts=counts,
        business_context=BusinessContext(),
        settings=get_settings(),
    )
    warnings = payload.dataset_summary.warnings
    w_text = " ".join(warnings)

    assert "Small sample size" in w_text
    assert "High exclusion rate" in w_text
    assert "Non-English reviews were excluded" in w_text
    assert "low support" in w_text
    assert "Fewer than two eligible aspects" in w_text
    assert "unknown sentiment" in w_text


# ---------------------------------------------------------------------------
# 8. Slicing and Unknown IDs
# ---------------------------------------------------------------------------
def test_slice_payload_success_and_unknown_ids(mini_payload_setup):
    _, _, _, _, _, payload = mini_payload_setup

    # Valid slice
    sliced = slice_payload(
        payload=payload,
        kpi_refs=["rating.average", "dataset.total_rows"],
        aspect_ids=["sound"],
        evidence_ids=["EV0001"],  # from battery
    )
    assert len(sliced["kpi_catalog"]) == 2
    assert [a.aspect_id for a in sliced["aspects"]] == ["sound"]
    # evidence_items must contain EV0001 plus sound's examples
    item_ids = [e.evidence_id for e in sliced["evidence_items"]]
    assert "EV0001" in item_ids
    sound_aspect = next(a for a in payload.aspects if a.aspect_id == "sound")
    for eid in sound_aspect.example_evidence_ids:
        assert eid in item_ids

    # Unknown IDs raise ValueError listing all unknowns
    with pytest.raises(ValueError) as exc:
        slice_payload(
            payload=payload,
            kpi_refs=["unknown.kpi.one", "rating.average", "unknown.kpi.two"],
            aspect_ids=["sound", "unknown_aspect"],
            evidence_ids=["EV9999"],
        )
    err = str(exc.value)
    assert "unknown.kpi.one" in err and "unknown.kpi.two" in err
    assert "unknown_aspect" in err
    assert "EV9999" in err


# ---------------------------------------------------------------------------
# 9. Prompt Parts JSON Formatting
# ---------------------------------------------------------------------------
def test_payload_prompt_parts_no_raw_numbers(mini_payload_setup):
    _, _, _, _, _, payload = mini_payload_setup
    parts = payload_prompt_parts(payload)

    for k in [
        "business_context_json",
        "dataset_summary_json",
        "kpi_catalog_json",
        "aspects_json",
        "evidence_catalog_json",
    ]:
        assert k in parts
        assert isinstance(parts[k], str)
        # Parseable JSON
        json.loads(parts[k])

    aspects_json = parts["aspects_json"]
    # Must NOT contain raw aspect stats like mention_pct, negative_pct, etc.
    assert '"mention_pct":' not in aspects_json
    assert '"negative_pct":' not in aspects_json
    assert '"positive_pct":' not in aspects_json
    assert '"priority_pct":' not in aspects_json
    assert '"rating_impact":' not in aspects_json

    # Must contain placeholder kpi_keys
    parsed_asps = json.loads(aspects_json)
    sound_item = next(item for item in parsed_asps if item["aspect_id"] == "sound")
    assert "aspect.sound.mentions" in sound_item["kpi_keys"]
    assert "aspect.sound.mention_pct" in sound_item["kpi_keys"]
    assert sound_item["quadrant"] == "protect_strength"
    assert sound_item["low_support"] is False

    # evidence_catalog_json must contain compact metadata and no raw review text
    parsed_ev = json.loads(parts["evidence_catalog_json"])
    assert len(parsed_ev) == len(payload.evidence_items)
    for ev_entry in parsed_ev:
        assert set(ev_entry.keys()) == {"evidence_id", "aspect_id", "polarity"}
        assert ev_entry["evidence_id"].startswith("EV")
        assert "snippet" not in ev_entry
        assert "review_text" not in ev_entry


def test_payload_registers_pii_redactions_kpi(mini_payload_setup):
    """Verify build_evidence_payload registers dataset.pii_redactions in kpi_store if absent."""
    records, aspects, mentions, _, _, _ = mini_payload_setup
    fresh_kpi_store = build_kpi_store(records, aspects, min_support_count=5)
    dataset_counts = {
        "total_rows": 20,
        "accepted_rows": 20,
        "pii_redactions": {"EMAIL": 2, "PHONE": 1, "IP_ADDRESS": 1},
    }

    # Fresh store without dataset.pii_redactions
    assert not fresh_kpi_store.has("dataset.pii_redactions")
    payload = build_evidence_payload(
        records=records,
        aspects=aspects,
        mentions=mentions,
        kpi_store=fresh_kpi_store,
        dataset_counts=dataset_counts,
        business_context=BusinessContext(),
        settings=get_settings(),
    )

    assert payload.kpis.has("dataset.pii_redactions")
    pii_kpi = payload.kpis.get("dataset.pii_redactions")
    assert pii_kpi.value == 4
    assert pii_kpi.unit == "count"
    assert pii_kpi.n == 20
    assert pii_kpi.display() == "4"


def test_payload_preserves_existing_pii_redactions_kpi(mini_payload_setup):
    """Verify build_evidence_payload does not overwrite existing dataset.pii_redactions."""
    from core.contracts import KPIValue

    records, aspects, mentions, _, _, _ = mini_payload_setup
    fresh_kpi_store = build_kpi_store(records, aspects, min_support_count=5)
    fresh_kpi_store.add(
        KPIValue(
            key="dataset.pii_redactions",
            label="Custom PII Redactions",
            value=99,
            unit="count",
        )
    )
    dataset_counts = {"total_rows": 20, "accepted_rows": 20, "pii_redactions": {"EMAIL": 2}}

    payload = build_evidence_payload(
        records=records,
        aspects=aspects,
        mentions=mentions,
        kpi_store=fresh_kpi_store,
        dataset_counts=dataset_counts,
        business_context=BusinessContext(),
        settings=get_settings(),
    )

    assert payload.kpis.get("dataset.pii_redactions").value == 99


# ---------------------------------------------------------------------------
# 10. Non-VALID Records and Empty Input
# ---------------------------------------------------------------------------
def test_non_valid_records_never_appear_as_evidence():
    records = [
        ReviewRecord(review_id="R_VALID", review_text="Good sound", processing_status=ProcessingStatus.VALID),
        ReviewRecord(review_id="R_INVALID", review_text="Bad sound", processing_status=ProcessingStatus.INVALID),
    ]
    mentions = [
        AspectMention(review_id="R_VALID", aspect_id="sound", polarity=Sentiment.POSITIVE, confidence=1.0, clause_text="Good sound"),
        AspectMention(review_id="R_INVALID", aspect_id="sound", polarity=Sentiment.NEGATIVE, confidence=1.0, clause_text="Bad sound"),
    ]
    aspects = [
        AspectStat(
            aspect_id="sound", label="Sound", mentions=1, positive=1, neutral=0, negative=0,
            mention_pct=100.0, positive_pct=100.0, neutral_pct=0.0, negative_pct=0.0, priority_pct=0.0, low_support=False,
        )
    ]
    kpi_store = build_kpi_store([records[0]], aspects, min_support_count=5)
    counts = {"total_rows": 2, "accepted_rows": 1, "excluded_rows": 1}

    payload = build_evidence_payload(
        records=records,
        aspects=aspects,
        mentions=mentions,
        kpi_store=kpi_store,
        dataset_counts=counts,
        business_context=BusinessContext(),
        settings=get_settings(),
    )
    evidence_rids = [e.review_id for e in payload.evidence_items]
    assert "R_VALID" in evidence_rids
    assert "R_INVALID" not in evidence_rids


def test_empty_input():
    payload = build_evidence_payload(
        records=[],
        aspects=[],
        mentions=[],
        kpi_store=KPIStore(),
        dataset_counts={},
        business_context=BusinessContext(),
        settings=get_settings(),
    )
    assert len(payload.evidence_items) == 0
    assert len(payload.aspects) == 0
    assert payload.dataset_summary.total_rows == 0
