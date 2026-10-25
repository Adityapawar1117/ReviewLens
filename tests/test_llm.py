"""Tests for Phase 6: LLM orchestration layer, chains, generators, and caching."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from aggregation.evidence_builder import build_evidence_payload
from analytics.aspects import analyze_aspects
from analytics.kpi_builder import build_kpi_store
from analytics.priority import calculate_priority_matrix
from config.settings import get_settings
from core.contracts import BusinessContext, EvidencePayload
from llm.factory import get_llm
from llm.outline_generator import generate_outline, validate_outline_references
from llm.prompts import PROMPT_VERSION
from llm.report_generator import (
    generate_full_report,
    generate_section,
    validate_section_references,
)
from llm.schemas import (
    REQUIRED_SECTIONS,
    Claim,
    ClaimType,
    OutlineSection,
    ReportOutline,
    ReportSection,
    SectionId,
)
from pipeline.cache import (
    compute_prompt_hash,
    get_cached_llm_response,
    set_cached_llm_response,
)
from tests.helpers import gold_clause_sentiment_fn, mini_records

LEXICON_PATH = Path(__file__).resolve().parents[1] / "config" / "aspect_lexicon.yaml"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def sample_payload() -> EvidencePayload:
    """Build a fully validated EvidencePayload from the mini fixture."""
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
    return build_evidence_payload(
        records=records,
        aspects=aspects,
        mentions=mentions,
        kpi_store=kpi_store,
        dataset_counts=dataset_counts,
        business_context=BusinessContext(product_name="Aura X1", report_type="executive"),
        settings=settings,
        max_items=150,
    )


def make_valid_outline_json(payload: EvidencePayload) -> str:
    """Construct a valid ReportOutline JSON referencing real payload keys."""
    sound_examples = next(a.example_evidence_ids for a in payload.aspects if a.aspect_id == "sound")
    outline_data = {
        "sections": [
            {
                "section_id": s.value,
                "title": f"Title for {s.value}",
                "purpose": f"Purpose for section {s.value}",
                "kpi_refs": ["rating.average"] if s == SectionId.RATING_ANALYSIS else [],
                "aspect_ids": ["sound"] if s in (SectionId.POSITIVE_THEMES, SectionId.ASPECT_PRIORITY) else [],
                "evidence_ids": sound_examples[:1] if s == SectionId.POSITIVE_THEMES else [],
            }
            for s in REQUIRED_SECTIONS
        ]
    }
    return json.dumps(outline_data)


def make_valid_section_json(section_id: SectionId, payload: EvidencePayload) -> str:
    """Construct a valid ReportSection JSON with placeholders and valid refs."""
    sec_name = section_id.value
    sound_ev = next(e.evidence_id for e in payload.evidence_items if e.aspect_id == "sound")
    section_data = {
        "section_id": sec_name,
        "title": f"Title for {sec_name}",
        "claims": [
            {
                "claim_id": f"{sec_name}-01",
                "text": "The overall average rating was [[kpi:rating.average]] stars across the dataset.",
                "claim_type": "observation",
                "kpi_refs": ["rating.average"],
                "evidence_ids": [],
            },
            {
                "claim_id": f"{sec_name}-02",
                "text": "Customers expressed strong positive feedback regarding sound quality as shown in [[kpi:aspect.sound.mentions]] mentions.",
                "claim_type": "observation",
                "kpi_refs": ["aspect.sound.mentions"],
                "evidence_ids": [sound_ev],
            },
        ],
    }
    return json.dumps(section_data)


# ---------------------------------------------------------------------------
# 1. Factory Tests
# ---------------------------------------------------------------------------
def test_factory_provider_validation_and_errors(monkeypatch):
    # Invalid provider
    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        get_llm(provider="unsupported_provider")

    # Groq without API key
    monkeypatch.setenv("GROQ_API_KEY", "")
    with pytest.raises(ValueError, match="Groq API key not configured"):
        get_llm(provider="groq")

    # Gemini without API key
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    with pytest.raises(ValueError, match="Google Gemini API key not configured"):
        get_llm(provider="gemini")


# ---------------------------------------------------------------------------
# 2. Cache Tests
# ---------------------------------------------------------------------------
def test_cache_hashing_and_lifecycle(tmp_path):
    p_hash_1 = compute_prompt_hash(
        provider="ollama",
        model="llama3.1:8b",
        prompt_version=PROMPT_VERSION,
        prompt_text="hello",
        schema_version="v1",
        payload_data={"rows": 10},
    )
    p_hash_2 = compute_prompt_hash(
        provider="ollama",
        model="llama3.1:8b",
        prompt_version=PROMPT_VERSION,
        prompt_text="hello",
        schema_version="v1",
        payload_data={"rows": 10},
    )
    # Deterministic
    assert p_hash_1 == p_hash_2

    # Invalidation when inputs change
    p_hash_diff_model = compute_prompt_hash("groq", "llama3.1:8b", PROMPT_VERSION, "hello", "v1", {"rows": 10})
    p_hash_diff_ver = compute_prompt_hash("ollama", "llama3.1:8b", "2026-v2", "hello", "v1", {"rows": 10})
    p_hash_diff_schema = compute_prompt_hash("ollama", "llama3.1:8b", PROMPT_VERSION, "hello", "v2", {"rows": 10})
    p_hash_diff_payload = compute_prompt_hash("ollama", "llama3.1:8b", PROMPT_VERSION, "hello", "v1", {"rows": 20})

    assert len({p_hash_1, p_hash_diff_model, p_hash_diff_ver, p_hash_diff_schema, p_hash_diff_payload}) == 5

    # Cache hit / miss
    assert get_cached_llm_response(tmp_path, "missing_key") is None

    # Cache write and read
    set_cached_llm_response(tmp_path, p_hash_1, '{"result": "success"}')
    cached = get_cached_llm_response(tmp_path, p_hash_1)
    assert cached == '{"result": "success"}'

    # Corrupt cache entry safely becomes cache miss
    corrupt_file = tmp_path / "corrupt_key.json"
    corrupt_file.write_text("{invalid json structure", encoding="utf-8")
    assert get_cached_llm_response(tmp_path, "corrupt_key") is None

    # Empty text is never cached
    set_cached_llm_response(tmp_path, "empty_key", "   ")
    assert not (tmp_path / "empty_key.json").exists()


# ---------------------------------------------------------------------------
# 3. Stage 1 Outline Generation Tests
# ---------------------------------------------------------------------------
def test_outline_valid_generation(sample_payload):
    valid_json = make_valid_outline_json(sample_payload)
    llm = FakeListChatModel(responses=[valid_json])

    outline = generate_outline(sample_payload, llm, max_retries=1)
    assert isinstance(outline, ReportOutline)
    assert len(outline.sections) == 10
    assert [s.section_id for s in outline.sections] == REQUIRED_SECTIONS


def test_outline_malformed_json_retries_and_succeeds(sample_payload):
    valid_json = make_valid_outline_json(sample_payload)
    llm = FakeListChatModel(responses=["Not valid json at all", valid_json])

    outline = generate_outline(sample_payload, llm, max_retries=2)
    assert isinstance(outline, ReportOutline)
    assert len(outline.sections) == 10


def test_outline_retry_exhaustion_raises(sample_payload):
    llm = FakeListChatModel(responses=["bad 1", "bad 2", "bad 3"])

    with pytest.raises(ValueError, match="Outline generation failed"):
        generate_outline(sample_payload, llm, max_retries=2)


def test_outline_missing_required_sections_retries_and_succeeds(sample_payload):
    # Missing executive_summary
    incomplete_data = {
        "sections": [
            {
                "section_id": s.value,
                "title": s.value,
                "purpose": f"Purpose {s.value}",
                "kpi_refs": [],
                "aspect_ids": [],
                "evidence_ids": [],
            }
            for s in REQUIRED_SECTIONS
            if s != SectionId.EXECUTIVE_SUMMARY
        ]
    }
    incomplete_json = json.dumps(incomplete_data)
    valid_json = make_valid_outline_json(sample_payload)

    llm = FakeListChatModel(responses=[incomplete_json, valid_json])
    outline = generate_outline(sample_payload, llm, max_retries=1)
    assert len(outline.sections) == 10


def test_outline_unknown_references_retries_and_fails(sample_payload):
    bad_data = {
        "sections": [
            {
                "section_id": s.value,
                "title": s.value,
                "purpose": f"Purpose {s.value}",
                "kpi_refs": ["unknown.fake.kpi"] if s == SectionId.RATING_ANALYSIS else [],
                "aspect_ids": ["unknown_aspect"] if s == SectionId.POSITIVE_THEMES else [],
                "evidence_ids": ["EV9999"] if s == SectionId.NEGATIVE_THEMES else [],
            }
            for s in REQUIRED_SECTIONS
        ]
    }
    bad_json = json.dumps(bad_data)
    valid_json = make_valid_outline_json(sample_payload)

    # 1. Retry and succeed
    llm = FakeListChatModel(responses=[bad_json, valid_json])
    outline = generate_outline(sample_payload, llm, max_retries=1)
    assert len(outline.sections) == 10

    # 2. Retry exhaustion on bad references
    llm_fail = FakeListChatModel(responses=[bad_json, bad_json])
    with pytest.raises(ValueError, match="failed reference validation"):
        generate_outline(sample_payload, llm_fail, max_retries=1)


# ---------------------------------------------------------------------------
# 4. Stage 2 Section Generation Tests
# ---------------------------------------------------------------------------
def test_section_valid_generation(sample_payload):
    sound_ev = next(e.evidence_id for e in sample_payload.evidence_items if e.aspect_id == "sound")
    sec_spec = OutlineSection(
        section_id=SectionId.POSITIVE_THEMES,
        title="Positive Themes",
        purpose="Analyze strengths",
        kpi_refs=["rating.average", "aspect.sound.mentions"],
        aspect_ids=["sound"],
        evidence_ids=[sound_ev],
    )
    valid_json = make_valid_section_json(SectionId.POSITIVE_THEMES, sample_payload)
    llm = FakeListChatModel(responses=[valid_json])

    sec = generate_section(sec_spec, sample_payload, llm, max_retries=1)
    assert isinstance(sec, ReportSection)
    assert sec.section_id == SectionId.POSITIVE_THEMES
    assert len(sec.claims) == 2


def test_section_unknown_references_retries_and_recovers(sample_payload):
    sound_ev = next(e.evidence_id for e in sample_payload.evidence_items if e.aspect_id == "sound")
    sec_spec = OutlineSection(
        section_id=SectionId.POSITIVE_THEMES,
        title="Positive Themes",
        purpose="Analyze strengths",
        kpi_refs=["rating.average", "aspect.sound.mentions"],
        aspect_ids=["sound"],
        evidence_ids=[sound_ev],
    )
    # Bad section: unknown KPI ref, unknown evidence ID, and unknown placeholder
    bad_data = {
        "section_id": "positive_themes",
        "title": "Positive Themes",
        "claims": [
            {
                "claim_id": "positive_themes-01",
                "text": "The rating was [[kpi:fake.kpi.ref]] with strong claims.",
                "claim_type": "observation",
                "kpi_refs": ["nonexistent.kpi"],
                "evidence_ids": ["EV9999"],
            }
        ],
    }
    bad_json = json.dumps(bad_data)
    valid_json = make_valid_section_json(SectionId.POSITIVE_THEMES, sample_payload)

    llm = FakeListChatModel(responses=[bad_json, valid_json])
    sec = generate_section(sec_spec, sample_payload, llm, max_retries=1)
    assert sec.section_id == SectionId.POSITIVE_THEMES
    assert len(sec.claims) == 2


def test_section_retry_exhaustion_raises(sample_payload):
    sec_spec = OutlineSection(
        section_id=SectionId.POSITIVE_THEMES,
        title="Positive Themes",
        purpose="Analyze strengths",
    )
    llm = FakeListChatModel(responses=["invalid json 1", "invalid json 2"])
    with pytest.raises(ValueError, match="retry limit reached"):
        generate_section(sec_spec, sample_payload, llm, max_retries=1)


# ---------------------------------------------------------------------------
# 5. Caching Integration Tests for Outline and Section
# ---------------------------------------------------------------------------
def test_caching_outline_and_section(tmp_path, sample_payload):
    valid_outline_json = make_valid_outline_json(sample_payload)
    llm1 = FakeListChatModel(responses=[valid_outline_json])

    # 1. First call writes cache
    outline_1 = generate_outline(sample_payload, llm1, max_retries=0, cache_dir=tmp_path)

    # 2. Second call with empty LLM (would error if called) hits cache
    empty_llm = FakeListChatModel(responses=[])
    outline_2 = generate_outline(sample_payload, empty_llm, max_retries=0, cache_dir=tmp_path)
    assert outline_1.model_dump() == outline_2.model_dump()

    # 3. Section cache write and hit
    sound_ev = next(e.evidence_id for e in sample_payload.evidence_items if e.aspect_id == "sound")
    sec_spec = OutlineSection(
        section_id=SectionId.RATING_ANALYSIS,
        title="Rating Analysis",
        purpose="Analyze ratings",
        kpi_refs=["rating.average"],
    )
    valid_sec_json = make_valid_section_json(SectionId.RATING_ANALYSIS, sample_payload)
    llm_sec = FakeListChatModel(responses=[valid_sec_json])

    sec_1 = generate_section(sec_spec, sample_payload, llm_sec, max_retries=0, cache_dir=tmp_path)
    sec_2 = generate_section(sec_spec, sample_payload, empty_llm, max_retries=0, cache_dir=tmp_path)
    assert sec_1.model_dump() == sec_2.model_dump()


# ---------------------------------------------------------------------------
# 6. Full Report Generation Test
# ---------------------------------------------------------------------------
def test_full_report_generation(sample_payload):
    valid_outline_json = make_valid_outline_json(sample_payload)
    outline = ReportOutline.model_validate_json(valid_outline_json)

    # Provide 10 section responses
    section_responses = [
        make_valid_section_json(s.section_id, sample_payload)
        for s in outline.sections
    ]
    llm = FakeListChatModel(responses=section_responses)

    report = generate_full_report(outline, sample_payload, llm, max_retries=0)
    assert len(report.sections) == 10
    assert report.prompt_version == PROMPT_VERSION

