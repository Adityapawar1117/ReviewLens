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
from guardrails.factuality_checker import verify_report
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
    IssueCode,
    OutlineSection,
    Report,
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
                "kpi_refs": ["rating.average", "aspect.sound.mentions"],
                "aspect_ids": ["sound"] if s in (SectionId.POSITIVE_THEMES, SectionId.ASPECT_PRIORITY) else [],
                "evidence_ids": sound_examples[:1] if s == SectionId.POSITIVE_THEMES else [],
            }
            for s in REQUIRED_SECTIONS
        ]
    }
    return json.dumps(outline_data)


def make_valid_section_json(
    section_id: SectionId,
    payload: EvidencePayload,
    permitted_ev_ids: Optional[List[str]] = None,
) -> str:
    """Construct a valid ReportSection JSON with placeholders and valid refs."""
    sec_name = section_id.value
    if permitted_ev_ids is not None:
        ev_list = permitted_ev_ids
    elif section_id in (SectionId.POSITIVE_THEMES, SectionId.ASPECT_PRIORITY):
        sound_ev = next((e.evidence_id for e in payload.evidence_items if e.aspect_id == "sound"), None)
        ev_list = [sound_ev] if sound_ev else []
    else:
        ev_list = []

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
                "evidence_ids": ev_list,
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
    monkeypatch.setattr("config.settings._GLOBAL_SETTINGS", None)
    monkeypatch.setenv("GROQ_API_KEY", "")
    with pytest.raises(ValueError, match="Groq API key not configured"):
        get_llm(provider="groq")

    # Gemini without API key
    monkeypatch.setattr("config.settings._GLOBAL_SETTINGS", None)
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


def test_outline_rejects_bare_dataset_kpi_keys_and_unsupplied_evidence(sample_payload):
    """Verify that bare summary field names (e.g. accepted_rows, date_range) and unsupplied evidence IDs are rejected."""
    bad_outline_data = {
        "sections": [
            {
                "section_id": s.value,
                "title": f"Title {s.value}",
                "purpose": f"Purpose {s.value}",
                "kpi_refs": (
                    ["accepted_rows", "total_rows", "date_range", "pii_redactions"]
                    if s == SectionId.DATASET_OVERVIEW
                    else []
                ),
                "aspect_ids": [],
                "evidence_ids": ["EV9999", "EV-FAKE-01"] if s == SectionId.DATASET_OVERVIEW else [],
            }
            for s in REQUIRED_SECTIONS
        ]
    }
    outline = ReportOutline.model_validate(bad_outline_data)
    errors = validate_outline_references(outline, sample_payload)

    assert len(errors) >= 2
    # Check KPI error contains hints for canonical dataset. keys
    kpi_err = next(e for e in errors if "unknown KPI keys" in e)
    assert "accepted_rows" in kpi_err
    assert "total_rows" in kpi_err
    assert "date_range" in kpi_err
    assert "dataset.accepted_rows" in kpi_err
    assert "dataset.total_rows" in kpi_err
    assert "dataset.date_start" in kpi_err

    # Check evidence error mentions unsupplied evidence IDs
    ev_err = next(e for e in errors if "unknown evidence IDs" in e)
    assert "EV9999" in ev_err
    assert "EV-FAKE-01" in ev_err


def test_outline_retry_feedback_recovers_from_bare_keys_and_bad_evidence(sample_payload):
    """Verify retry loop successfully recovers when given targeted feedback on bare keys."""
    sound_examples = next(a.example_evidence_ids for a in sample_payload.aspects if a.aspect_id == "sound")

    # Attempt 0: Model outputs bare summary keys and hallucinates evidence IDs for dataset_overview
    attempt_0_data = {
        "sections": [
            {
                "section_id": s.value,
                "title": f"Title for {s.value}",
                "purpose": f"Purpose for {s.value}",
                "kpi_refs": ["accepted_rows", "total_rows"] if s == SectionId.DATASET_OVERVIEW else [],
                "aspect_ids": ["sound"] if s == SectionId.POSITIVE_THEMES else [],
                "evidence_ids": ["EV-HALLUCINATED"] if s == SectionId.DATASET_OVERVIEW else [],
            }
            for s in REQUIRED_SECTIONS
        ]
    }

    # Attempt 1: Model corrects bare keys to canonical dataset.* and clears evidence_ids for dataset_overview
    attempt_1_data = {
        "sections": [
            {
                "section_id": s.value,
                "title": f"Title for {s.value}",
                "purpose": f"Purpose for {s.value}",
                "kpi_refs": ["dataset.accepted_rows", "dataset.total_rows"] if s == SectionId.DATASET_OVERVIEW else [],
                "aspect_ids": ["sound"] if s == SectionId.POSITIVE_THEMES else [],
                "evidence_ids": sound_examples[:1] if s == SectionId.POSITIVE_THEMES else [],
            }
            for s in REQUIRED_SECTIONS
        ]
    }

    llm = FakeListChatModel(responses=[json.dumps(attempt_0_data), json.dumps(attempt_1_data)])
    outline = generate_outline(sample_payload, llm, max_retries=1)

    assert isinstance(outline, ReportOutline)
    assert len(outline.sections) == 10
    sec_dataset = next(s for s in outline.sections if s.section_id == SectionId.DATASET_OVERVIEW)
    assert sec_dataset.kpi_refs == ["dataset.accepted_rows", "dataset.total_rows"]
    assert sec_dataset.evidence_ids == []


def test_outline_dataset_summary_metrics_resolve_to_trusted_kpis(sample_payload):
    """Verify that dataset metrics in DatasetSummary resolve only to verified keys in KPIStore."""
    # Canonical dataset metrics must exist in KPIStore
    assert sample_payload.kpis.has("dataset.total_rows")
    assert sample_payload.kpis.has("dataset.accepted_rows")
    assert sample_payload.kpis.has("dataset.excluded_rows")
    assert sample_payload.kpis.has("dataset.duplicate_rows")
    assert sample_payload.kpis.has("dataset.pii_redactions")

    # Bare names must NEVER exist in KPIStore
    bare_names = [
        "total_rows",
        "accepted_rows",
        "excluded_rows",
        "duplicate_rows",
        "date_range",
        "language_counts",
        "pii_redactions",
        "excluded_reasons",
    ]
    for b in bare_names:
        assert not sample_payload.kpis.has(b), f"Bare name '{b}' must not exist in KPIStore"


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


def test_section_receives_compact_evidence_catalog(sample_payload):
    """Verify Stage 2 prompt receives compact evidence_catalog_json matching sliced evidence."""
    sound_ev = next(e.evidence_id for e in sample_payload.evidence_items if e.aspect_id == "sound")
    sec_spec = OutlineSection(
        section_id=SectionId.POSITIVE_THEMES,
        title="Positive Themes",
        purpose="Analyze strengths",
        kpi_refs=["rating.average", "aspect.sound.mentions"],
        aspect_ids=["sound"],
        evidence_ids=[sound_ev],
    )

    captured_prompt = ""

    class CapturingFakeChatModel(FakeListChatModel):
        def invoke(self, input, *args, **kwargs):
            nonlocal captured_prompt
            captured_prompt = input.to_string() if hasattr(input, "to_string") else str(input)
            return super().invoke(input, *args, **kwargs)

    valid_json = make_valid_section_json(SectionId.POSITIVE_THEMES, sample_payload, permitted_ev_ids=[sound_ev])
    llm = CapturingFakeChatModel(responses=[valid_json])

    sec = generate_section(sec_spec, sample_payload, llm, max_retries=0)
    assert isinstance(sec, ReportSection)

    # Verify evidence_catalog_json was injected into prompt and is compact
    assert "Permitted evidence catalog for this section" in captured_prompt
    catalog_part = captured_prompt.split("Permitted evidence catalog for this section")[1].split("Rules for references")[0]
    assert sound_ev in catalog_part
    assert '"aspect_id":"sound"' in catalog_part or '"aspect_id": "sound"' in catalog_part
    assert '"polarity":"positive"' in catalog_part or '"polarity": "positive"' in catalog_part
    assert "snippet" not in catalog_part
    assert "review_text" not in catalog_part

    # Also test an aggregate section with no evidence items in spec
    exec_spec = OutlineSection(
        section_id=SectionId.EXECUTIVE_SUMMARY,
        title="Executive Summary",
        purpose="High-level summary",
        kpi_refs=["rating.average", "aspect.sound.mentions"],
    )
    captured_exec_prompt = ""

    class CapturingExecFakeChatModel(FakeListChatModel):
        def invoke(self, input, *args, **kwargs):
            nonlocal captured_exec_prompt
            captured_exec_prompt = input.to_string() if hasattr(input, "to_string") else str(input)
            return super().invoke(input, *args, **kwargs)

    valid_exec_json = make_valid_section_json(SectionId.EXECUTIVE_SUMMARY, sample_payload, permitted_ev_ids=[])
    llm_exec = CapturingExecFakeChatModel(responses=[valid_exec_json])

    sec_exec = generate_section(exec_spec, sample_payload, llm_exec, max_retries=0)
    assert isinstance(sec_exec, ReportSection)
    assert "Permitted evidence catalog for this section (evidence_id, aspect_id, polarity):\n[]" in captured_exec_prompt


def test_section_rejects_invented_and_unpermitted_evidence_ids(sample_payload):
    """Verify that invented IDs like evidence_001 and unpermitted IDs are rejected with actionable hints."""
    # 1. Aggregate section (EXECUTIVE_SUMMARY) has no permitted evidence
    exec_spec = OutlineSection(
        section_id=SectionId.EXECUTIVE_SUMMARY,
        title="Executive Summary",
        purpose="Summary",
        kpi_refs=["rating.average", "aspect.sound.mentions"],
    )
    bad_exec_section = ReportSection(
        section_id=SectionId.EXECUTIVE_SUMMARY,
        title="Executive Summary",
        claims=[
            Claim(
                claim_id="executive_summary-01",
                text="The average rating was [[kpi:rating.average]] with strong claims.",
                claim_type=ClaimType.OBSERVATION,
                kpi_refs=["rating.average", "aspect.sound.mentions"],
                evidence_ids=["evidence_001", "evidence_002"],
            )
        ],
    )
    errors = validate_section_references(bad_exec_section, sample_payload, exec_spec)
    assert len(errors) == 1
    assert "evidence_001" in errors[0]
    assert "evidence_002" in errors[0]
    assert "No review evidence is permitted for section 'executive_summary'" in errors[0]
    assert "set evidence_ids to []" in errors[0]

    # 2. Section with permitted evidence (POSITIVE_THEMES) rejects unpermitted IDs
    sound_ev = next(e.evidence_id for e in sample_payload.evidence_items if e.aspect_id == "sound")
    pos_spec = OutlineSection(
        section_id=SectionId.POSITIVE_THEMES,
        title="Positive Themes",
        purpose="Strengths",
        kpi_refs=["rating.average", "aspect.sound.mentions"],
        aspect_ids=["sound"],
        evidence_ids=[sound_ev],
    )
    bad_pos_section = ReportSection(
        section_id=SectionId.POSITIVE_THEMES,
        title="Positive Themes",
        claims=[
            Claim(
                claim_id="positive_themes-01",
                text="Sound had [[kpi:aspect.sound.mentions]] mentions.",
                claim_type=ClaimType.OBSERVATION,
                kpi_refs=["aspect.sound.mentions"],
                evidence_ids=["EV9999", "evidence_001"],
            )
        ],
    )
    pos_errors = validate_section_references(bad_pos_section, sample_payload, pos_spec)
    assert len(pos_errors) == 1
    assert "EV9999" in pos_errors[0]
    assert "evidence_001" in pos_errors[0]
    assert "Permitted evidence IDs for section 'positive_themes'" in pos_errors[0]
    assert sound_ev in pos_errors[0]


def test_section_retry_feedback_recovers_from_invented_evidence_ids(sample_payload):
    """Verify retry loop successfully recovers when given targeted feedback to clear evidence_ids on aggregate sections."""
    exec_spec = OutlineSection(
        section_id=SectionId.EXECUTIVE_SUMMARY,
        title="Executive Summary",
        purpose="Summary",
        kpi_refs=["rating.average", "aspect.sound.mentions"],
    )

    # Attempt 0: Model invents evidence_001, evidence_002
    attempt_0_data = {
        "section_id": "executive_summary",
        "title": "Executive Summary",
        "claims": [
            {
                "claim_id": "executive_summary-01",
                "text": "The overall average rating was [[kpi:rating.average]] across reviews.",
                "claim_type": "observation",
                "kpi_refs": ["rating.average"],
                "evidence_ids": ["evidence_001", "evidence_002"],
            }
        ],
    }

    # Attempt 1: Model corrects evidence_ids to []
    attempt_1_data = {
        "section_id": "executive_summary",
        "title": "Executive Summary",
        "claims": [
            {
                "claim_id": "executive_summary-01",
                "text": "The overall average rating was [[kpi:rating.average]] across reviews.",
                "claim_type": "observation",
                "kpi_refs": ["rating.average"],
                "evidence_ids": [],
            }
        ],
    }

    llm = FakeListChatModel(responses=[json.dumps(attempt_0_data), json.dumps(attempt_1_data)])
    sec = generate_section(exec_spec, sample_payload, llm, max_retries=1)

    assert isinstance(sec, ReportSection)
    assert sec.section_id == SectionId.EXECUTIVE_SUMMARY
    assert sec.claims[0].evidence_ids == []
    assert sec.claims[0].kpi_refs == ["rating.average"]


def test_section_valid_evidence_survives_and_passes_verification(sample_payload):
    """Verify valid evidence citations survive generation and pass complete guardrail verification."""
    sound_ev = next(e.evidence_id for e in sample_payload.evidence_items if e.aspect_id == "sound")
    sec_spec = OutlineSection(
        section_id=SectionId.POSITIVE_THEMES,
        title="Positive Themes",
        purpose="Strengths",
        kpi_refs=["rating.average", "aspect.sound.mentions"],
        aspect_ids=["sound"],
        evidence_ids=[sound_ev],
    )
    valid_json = make_valid_section_json(SectionId.POSITIVE_THEMES, sample_payload, permitted_ev_ids=[sound_ev])
    llm = FakeListChatModel(responses=[valid_json])

    sec = generate_section(sec_spec, sample_payload, llm, max_retries=0)
    assert sec.claims[1].evidence_ids == [sound_ev]

    # Verify with guardrails verify_report
    report = Report(sections=[sec], prompt_version=PROMPT_VERSION, llm_model="fake-model")
    summary, structural_issues = verify_report(report, sample_payload)
    assert summary.verified == 2
    assert summary.flagged == 0
    # The claim check should have 0 issues for evidence
    claim_check = next(c for c in summary.checks if c.claim_id == "positive_themes-02")
    assert not any("evidence" in i.lower() for i in claim_check.issues)


def test_section_receives_allowed_kpi_keys(sample_payload):
    """Verify Stage 2 prompt receives the exact list of permitted KPI keys."""
    sec_spec = OutlineSection(
        section_id=SectionId.EXECUTIVE_SUMMARY,
        title="Executive Summary",
        purpose="Summary",
        kpi_refs=["dataset.total_rows", "rating.average"],
    )

    captured_prompt = ""

    class CapturingChatModel(FakeListChatModel):
        def invoke(self, input, *args, **kwargs):
            nonlocal captured_prompt
            captured_prompt = input.to_string() if hasattr(input, "to_string") else str(input)
            return super().invoke(input, *args, **kwargs)

    valid_json = json.dumps({
        "section_id": "executive_summary",
        "title": "Executive Summary",
        "claims": [
            {
                "claim_id": "executive_summary-01",
                "text": "Total reviews: [[kpi:dataset.total_rows]] with rating [[kpi:rating.average]].",
                "claim_type": "observation",
                "kpi_refs": ["dataset.total_rows", "rating.average"],
                "evidence_ids": [],
            }
        ],
    })
    llm = CapturingChatModel(responses=[valid_json])
    sec = generate_section(sec_spec, sample_payload, llm, max_retries=0)
    assert isinstance(sec, ReportSection)

    # Check exact permitted KPI keys section
    assert "Exact permitted KPI keys for this section:" in captured_prompt
    assert '"dataset.total_rows"' in captured_prompt
    assert '"rating.average"' in captured_prompt
    allowed_block = captured_prompt.split("Exact permitted KPI keys for this section:")[1].split("Aspect statistics")[0]
    assert "review_count" not in allowed_block
    assert "aspect_count" not in allowed_block


def test_section_rejects_unknown_and_invented_kpi_keys(sample_payload):
    """Verify that unknown/invented KPI keys and placeholders (review_count, aspect_count, rating_impact) are rejected."""
    exec_spec = OutlineSection(
        section_id=SectionId.EXECUTIVE_SUMMARY,
        title="Executive Summary",
        purpose="Summary",
        kpi_refs=["dataset.total_rows", "rating.average"],
    )

    # 1. Unknown kpi_refs and unknown placeholders in text
    bad_section = ReportSection(
        section_id=SectionId.EXECUTIVE_SUMMARY,
        title="Executive Summary",
        claims=[
            Claim(
                claim_id="executive_summary-01",
                text="Analyzed [[kpi:review_count]] reviews across [[kpi:aspect_count]] aspects with impact [[kpi:rating_impact]].",
                claim_type=ClaimType.OBSERVATION,
                kpi_refs=["review_count", "aspect_count", "rating_impact"],
                evidence_ids=[],
            )
        ],
    )
    errors = validate_section_references(bad_section, sample_payload, exec_spec)
    assert len(errors) >= 2
    kpi_err = next(e for e in errors if "unknown or unpermitted KPI keys" in e)
    assert "review_count" in kpi_err
    assert "aspect_count" in kpi_err
    assert "rating_impact" in kpi_err
    assert "dataset.total_rows" in kpi_err
    assert "Exact permitted KPI keys for section 'executive_summary'" in kpi_err

    ph_err = next(e for e in errors if "unknown placeholder KPI keys in text" in e)
    assert "review_count" in ph_err
    assert "aspect_count" in ph_err
    assert "rating_impact" in ph_err

    # 2. Undeclared placeholder: used in text but omitted from kpi_refs
    undeclared_section = ReportSection(
        section_id=SectionId.EXECUTIVE_SUMMARY,
        title="Executive Summary",
        claims=[
            Claim(
                claim_id="executive_summary-01",
                text="The average rating was [[kpi:rating.average]] stars across the dataset.",
                claim_type=ClaimType.OBSERVATION,
                kpi_refs=["dataset.total_rows"],  # misses rating.average
                evidence_ids=[],
            )
        ],
    )
    und_errors = validate_section_references(undeclared_section, sample_payload, exec_spec)
    assert any("did not list them in kpi_refs" in e for e in und_errors)


def test_section_retry_recovers_from_invented_kpis(sample_payload):
    """Verify retry loop successfully recovers when attempt 0 invents review_count / aspect_count and attempt 1 uses permitted keys."""
    exec_spec = OutlineSection(
        section_id=SectionId.EXECUTIVE_SUMMARY,
        title="Executive Summary",
        purpose="Summary",
        kpi_refs=["dataset.total_rows", "rating.average"],
    )

    # Attempt 0: Model invents review_count, aspect_count, and cites EV0001
    attempt_0_data = {
        "section_id": "executive_summary",
        "title": "Executive Summary",
        "claims": [
            {
                "claim_id": "executive_summary-01",
                "text": "We analyzed [[kpi:review_count]] reviews with average rating [[kpi:rating.average]].",
                "claim_type": "observation",
                "kpi_refs": ["review_count", "rating.average"],
                "evidence_ids": ["EV0001"],
            }
        ],
    }

    # Attempt 1: Model fixes to dataset.total_rows and evidence_ids: []
    attempt_1_data = {
        "section_id": "executive_summary",
        "title": "Executive Summary",
        "claims": [
            {
                "claim_id": "executive_summary-01",
                "text": "We analyzed [[kpi:dataset.total_rows]] reviews with average rating [[kpi:rating.average]].",
                "claim_type": "observation",
                "kpi_refs": ["dataset.total_rows", "rating.average"],
                "evidence_ids": [],
            }
        ],
    }

    llm = FakeListChatModel(responses=[json.dumps(attempt_0_data), json.dumps(attempt_1_data)])
    sec = generate_section(exec_spec, sample_payload, llm, max_retries=1)

    assert isinstance(sec, ReportSection)
    assert sec.section_id == SectionId.EXECUTIVE_SUMMARY
    assert sec.claims[0].kpi_refs == ["dataset.total_rows", "rating.average"]
    assert sec.claims[0].evidence_ids == []
    assert "[[kpi:dataset.total_rows]]" in sec.claims[0].text


def test_aggregate_section_claims_omit_evidence_when_none_permitted(sample_payload):
    """Verify that aggregate sections with no permitted evidence reject citations to EV0001/EV0002 with explicit directives."""
    exec_spec = OutlineSection(
        section_id=SectionId.EXECUTIVE_SUMMARY,
        title="Executive Summary",
        purpose="Summary",
        kpi_refs=["dataset.total_rows"],
        aspect_ids=[],
        evidence_ids=[],
    )
    bad_section = ReportSection(
        section_id=SectionId.EXECUTIVE_SUMMARY,
        title="Executive Summary",
        claims=[
            Claim(
                claim_id="executive_summary-01",
                text="The dataset contains [[kpi:dataset.total_rows]] reviews.",
                claim_type=ClaimType.OBSERVATION,
                kpi_refs=["dataset.total_rows"],
                evidence_ids=["EV0001", "EV0002"],
            )
        ],
    )
    errors = validate_section_references(bad_section, sample_payload, exec_spec)
    assert len(errors) == 1
    assert "EV0001" in errors[0]
    assert "EV0002" in errors[0]
    assert "No review evidence is permitted for section 'executive_summary'" in errors[0]
    assert "Do NOT cite EV0001, EV0002, or any other ID." in errors[0]


def test_existing_evidence_counts_and_stable_ids_unchanged(sample_payload):
    """Verify that evidence items remain deterministic with stable EV#### IDs and correct counts."""
    assert len(sample_payload.evidence_items) > 0
    for e in sample_payload.evidence_items:
        assert e.evidence_id.startswith("EV")
        assert len(e.evidence_id) == 6  # EV####
    # Check that known aspects have stable example evidence IDs
    sound_aspect = next(a for a in sample_payload.aspects if a.aspect_id == "sound")
    assert len(sound_aspect.example_evidence_ids) > 0
    assert all(eid.startswith("EV") for eid in sound_aspect.example_evidence_ids)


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
        kpi_refs=["rating.average", "aspect.sound.mentions"],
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


# ---------------------------------------------------------------------------
# 7. Robustness, Reference Validation, and Retry Tests (a-g)
# ---------------------------------------------------------------------------
def test_retry_feedback_contains_validator_error_and_permitted_keys(sample_payload, monkeypatch):
    """(a) When a section fails validation, retry feedback contains validator error and permitted keys."""
    sound_ev = next(e.evidence_id for e in sample_payload.evidence_items if e.aspect_id == "sound")
    sec_spec = OutlineSection(
        section_id=SectionId.POSITIVE_THEMES,
        title="Positive Themes",
        purpose="Cover positive aspects",
        aspect_ids=["sound"],
        evidence_ids=[sound_ev],
    )

    invalid_resp = json.dumps({
        "section_id": "positive_themes",
        "title": "Positive Themes",
        "claims": [
            {
                "claim_id": "positive_themes-01",
                "text": "Customers praise the audio output.",
                "claim_type": "observation",
                "kpi_refs": ["invalid.hallucinated.key"],
                "evidence_ids": [sound_ev],
            }
        ]
    })
    valid_resp = json.dumps({
        "section_id": "positive_themes",
        "title": "Positive Themes",
        "claims": [
            {
                "claim_id": "positive_themes-01",
                "text": "Customers praise the audio output.",
                "claim_type": "observation",
                "kpi_refs": ["sentiment.pct.positive"],
                "evidence_ids": [sound_ev],
            }
        ]
    })

    captured_inputs = []
    from llm import report_generator
    orig_create_chain = report_generator.create_section_chain

    class TrackingChain:
        def __init__(self, inner):
            self.inner = inner

        def invoke(self, inputs):
            captured_inputs.append(dict(inputs))
            return self.inner.invoke(inputs)

    def mock_create_chain(llm):
        return TrackingChain(orig_create_chain(llm))

    monkeypatch.setattr(report_generator, "create_section_chain", mock_create_chain)

    llm = FakeListChatModel(responses=[invalid_resp, valid_resp])
    sec = generate_section(sec_spec, sample_payload, llm, max_retries=1)

    assert sec.section_id == SectionId.POSITIVE_THEMES
    assert len(captured_inputs) == 2
    # First attempt: error_feedback is empty
    assert captured_inputs[0]["error_feedback"] == ""
    # Second attempt: error_feedback contains validator error and permitted keys
    feedback = captured_inputs[1]["error_feedback"]
    assert "invalid.hallucinated.key" in feedback
    assert "Exact permitted KPI keys for section 'positive_themes'" in feedback
    assert "sentiment.pct.positive" in feedback


def test_schema_level_failure_still_raises_after_retries_exhausted(sample_payload):
    """(Task 5d) Schema-level failure (malformed JSON, missing section_id) still raises after retries exhausted (no degradation)."""
    sound_ev = next(e.evidence_id for e in sample_payload.evidence_items if e.aspect_id == "sound")
    sec_spec = OutlineSection(
        section_id=SectionId.POSITIVE_THEMES,
        title="Positive Themes",
        purpose="Cover positive aspects",
        aspect_ids=["sound"],
        evidence_ids=[sound_ev],
    )
    invalid_resp = "This is completely invalid and not JSON."

    llm = FakeListChatModel(responses=[invalid_resp, invalid_resp, invalid_resp])
    with pytest.raises((ValueError, RuntimeError), match="retry limit reached after 3 attempts"):
        generate_section(sec_spec, sample_payload, llm, max_retries=2)


def test_claim_with_valid_evidence_and_empty_kpi_refs_passes(sample_payload):
    """(c) Validator accepts empty kpi_refs when valid evidence_ids are present, and fails when neither is valid."""
    sound_ev = next(e.evidence_id for e in sample_payload.evidence_items if e.aspect_id == "sound")
    sec_spec = OutlineSection(
        section_id=SectionId.POSITIVE_THEMES,
        title="Positive Themes",
        purpose="Cover positive aspects",
        aspect_ids=["sound"],
        evidence_ids=[sound_ev],
    )

    # 1. Valid claim with empty kpi_refs and valid evidence_id
    claim_valid = Claim(
        claim_id="positive_themes-01",
        text="Reviewers frequently note that sound clarity is excellent across frequencies.",
        claim_type=ClaimType.OBSERVATION,
        kpi_refs=[],
        evidence_ids=[sound_ev],
    )
    sec_valid = ReportSection(
        section_id=SectionId.POSITIVE_THEMES,
        title="Positive Themes",
        claims=[claim_valid],
    )
    errs = validate_section_references(sec_valid, sample_payload, sec_spec)
    assert errs == []

    # 2. Non-method claim with both kpi_refs and evidence_ids empty fails Pydantic schema validation
    with pytest.raises(ValueError, match="needs at least one kpi_ref or evidence_id"):
        Claim(
            claim_id="positive_themes-02",
            text="Reviewers note that battery life is very long.",
            claim_type=ClaimType.OBSERVATION,
            kpi_refs=[],
            evidence_ids=[],
        )


def test_unknown_or_unpermitted_kpi_key_is_rejected(sample_payload):
    """(d) Unknown or unpermitted KPI key is rejected (e.g. 'KPI:POSITIVE_SENTIMENT')."""
    sound_ev = next(e.evidence_id for e in sample_payload.evidence_items if e.aspect_id == "sound")
    sec_spec = OutlineSection(
        section_id=SectionId.POSITIVE_THEMES,
        title="Positive Themes",
        purpose="Cover positive aspects",
        aspect_ids=["sound"],
        evidence_ids=[sound_ev],
    )

    claim_bad = Claim(
        claim_id="positive_themes-01",
        text="Reviewers express strong [[kpi:aspect.sound.positive_pct]] sentiment.",
        claim_type=ClaimType.OBSERVATION,
        kpi_refs=["KPI:POSITIVE_SENTIMENT", "aspect.sound.positive_pct"],
        evidence_ids=[sound_ev],
    )
    sec_bad = ReportSection(
        section_id=SectionId.POSITIVE_THEMES,
        title="Positive Themes",
        claims=[claim_bad],
    )
    errs = validate_section_references(sec_bad, sample_payload, sec_spec)
    assert len(errs) >= 1
    assert any("KPI:POSITIVE_SENTIMENT" in e for e in errs)


def test_connection_error_fails_fast_without_retrying(sample_payload):
    """(e) Connection error fails fast without retrying."""
    import httpx

    sec_spec = OutlineSection(
        section_id=SectionId.POSITIVE_THEMES,
        title="Positive Themes",
        purpose="Cover positive aspects",
    )

    call_count = 0

    class FailingChatModel(FakeListChatModel):
        def _generate(self, *args, **kwargs):
            nonlocal call_count
            call_count += 1
            raise httpx.ConnectError("Connection refused by target machine")

    failing_llm = FailingChatModel(responses=[])

    with pytest.raises(ConnectionError, match="LLM endpoint unreachable"):
        generate_section(sec_spec, sample_payload, failing_llm, max_retries=2)

    # Must fail fast on attempt 0 without retrying
    assert call_count == 1


def test_health_check_passes_and_fails(monkeypatch):
    """(f) Health check passes when model is present, fails when endpoint unreachable or model missing."""
    import httpx
    from unittest.mock import MagicMock
    from config.settings import AppSettings
    from llm.factory import check_llm_health

    cfg = AppSettings(
        llm_provider="ollama",
        ollama_base_url="http://127.0.0.1:11434",
        ollama_model="llama3.1:8b",
    )

    # 1. Successful health check
    mock_resp_ok = MagicMock()
    mock_resp_ok.status_code = 200
    mock_resp_ok.json.return_value = {"models": [{"name": "llama3.1:8b"}]}
    monkeypatch.setattr(httpx, "get", lambda url, timeout: mock_resp_ok)

    check_llm_health(cfg)  # Does not raise

    # 2. Configured model missing from Ollama
    mock_resp_missing = MagicMock()
    mock_resp_missing.status_code = 200
    mock_resp_missing.json.return_value = {"models": [{"name": "mistral:latest"}]}
    monkeypatch.setattr(httpx, "get", lambda url, timeout: mock_resp_missing)

    with pytest.raises(ValueError, match="Configured model 'llama3.1:8b' not found in Ollama"):
        check_llm_health(cfg)

    # 3. Endpoint unreachable
    def mock_get_fail(url, timeout):
        raise httpx.ConnectError("Connection refused")

    monkeypatch.setattr(httpx, "get", mock_get_fail)
    with pytest.raises(ConnectionError, match="LLM endpoint unreachable at http://127.0.0.1:11434"):
        check_llm_health(cfg)


def test_ollama_num_ctx_passed_to_chatollama(monkeypatch):
    """(g) ollama_num_ctx setting exists and is passed to ChatOllama."""
    from unittest.mock import MagicMock
    import sys
    from config.settings import AppSettings
    from llm.factory import get_llm

    cfg = AppSettings(ollama_num_ctx=4096)
    assert cfg.ollama_num_ctx == 4096

    mock_chat_ollama = MagicMock()
    mock_langchain_ollama = MagicMock()
    mock_langchain_ollama.ChatOllama = mock_chat_ollama
    monkeypatch.setitem(sys.modules, "langchain_ollama", mock_langchain_ollama)

    monkeypatch.setattr("llm.factory.get_settings", lambda: cfg)
    get_llm(provider="ollama")

    assert mock_chat_ollama.called
    kwargs = mock_chat_ollama.call_args.kwargs
    assert kwargs.get("num_ctx") == 4096


# ---------------------------------------------------------------------------
# 8. Graceful Degradation and Priority Consistency Tests (Tasks 5a-d & Cond 8)
# ---------------------------------------------------------------------------
def test_graceful_degradation_drops_invalid_claim_keeps_valid(sample_payload):
    """(Task 5a) When retries are exhausted for claim support errors, drop invalid claim, keep valid, record warning."""
    sound_ev = next(e.evidence_id for e in sample_payload.evidence_items if e.aspect_id == "sound")
    sec_spec = OutlineSection(
        section_id=SectionId.RECOMMENDATIONS,
        title="Recommendations",
        purpose="Actionable recommendations",
        aspect_ids=["sound"],
        evidence_ids=[sound_ev],
    )

    # 1 valid claim, 1 invalid claim (non-method claim with no support)
    raw_completion = json.dumps({
        "section_id": "recommendations",
        "title": "Recommendations",
        "claims": [
            {
                "claim_id": "recommendations-01",
                "text": "Consider maintaining the sound quality based on [[kpi:aspect.sound.avg_rating_with]].",
                "claim_type": "recommendation",
                "kpi_refs": ["aspect.sound.avg_rating_with"],
                "evidence_ids": [sound_ev],
            },
            {
                "claim_id": "recommendations-02",
                "text": "Consider redesigning packaging completely without any evidence.",
                "claim_type": "recommendation",
                "kpi_refs": [],
                "evidence_ids": [],
            },
        ]
    })

    llm = FakeListChatModel(responses=[raw_completion, raw_completion])
    sec = generate_section(sec_spec, sample_payload, llm, max_retries=1)

    assert len(sec.claims) == 1
    assert sec.claims[0].claim_id == "recommendations-01"
    assert sec.dropped_claims_count == 1
    assert any("1 unsupported claim(s) removed from 'recommendations'" in w for w in sec.warnings)


def test_zero_valid_claims_flags_section_and_continues(sample_payload):
    """(Task 5b) When all claims in a section are unsupported, section is flagged for review without crashing."""
    sec_spec = OutlineSection(
        section_id=SectionId.RECOMMENDATIONS,
        title="Recommendations",
        purpose="Actionable recommendations",
        kpi_refs=["rating.average"],
    )

    # All claims unsupported
    raw_completion = json.dumps({
        "section_id": "recommendations",
        "title": "Recommendations",
        "claims": [
            {
                "claim_id": "recommendations-01",
                "text": "Consider adding new colors.",
                "claim_type": "recommendation",
                "kpi_refs": [],
                "evidence_ids": [],
            },
            {
                "claim_id": "recommendations-02",
                "text": "Consider lowering retail prices.",
                "claim_type": "recommendation",
                "kpi_refs": [],
                "evidence_ids": [],
            },
        ]
    })

    llm = FakeListChatModel(responses=[raw_completion, raw_completion])
    sec = generate_section(sec_spec, sample_payload, llm, max_retries=1)

    assert len(sec.claims) == 1
    assert sec.claims[0].claim_id == "recommendations-01"
    assert "[REVIEW REQUIRED]" in sec.claims[0].text
    assert sec.dropped_claims_count == 2
    assert any("zero valid claims" in w for w in sec.warnings)

    # When verified, placeholder claim must be flagged, not verified
    from guardrails.factuality_checker import verify_report
    rep = Report(
        sections=[sec],
        prompt_version=PROMPT_VERSION,
        llm_model="fake",
    )
    summary, _ = verify_report(rep, sample_payload)
    assert summary.verified == 0
    assert summary.flagged == 1
    assert summary.checks[0].status == "flagged"


def test_dropped_claim_never_appears_in_exports(sample_payload):
    """(Task 5c) Dropped claim text never appears in exports; only counts and section names appear in methodology."""
    import sys
    from reporting.markdown import generate_markdown_report
    from reporting.docx import generate_docx_report
    from reporting.pdf import generate_pdf_report
    from guardrails.factuality_checker import verify_report

    sec_spec = OutlineSection(
        section_id=SectionId.RECOMMENDATIONS,
        title="Recommendations",
        purpose="Actionable recommendations",
        kpi_refs=["rating.average"],
    )
    secret_dropped_text = "SECRET_UNSUPPORTED_TEXT_THAT_MUST_NEVER_APPEAR"
    raw_completion = json.dumps({
        "section_id": "recommendations",
        "title": "Recommendations",
        "claims": [
            {
                "claim_id": "recommendations-01",
                "text": "Consider keeping sound profile based on [[kpi:rating.average]].",
                "claim_type": "recommendation",
                "kpi_refs": ["rating.average"],
                "evidence_ids": [],
            },
            {
                "claim_id": "recommendations-02",
                "text": secret_dropped_text,
                "claim_type": "recommendation",
                "kpi_refs": [],
                "evidence_ids": [],
            },
        ]
    })

    llm = FakeListChatModel(responses=[raw_completion])
    sec = generate_section(sec_spec, sample_payload, llm, max_retries=0)

    # Construct report containing this degraded section and methodology
    method_sec = ReportSection(
        section_id=SectionId.METHODOLOGY,
        title="Methodology and Limitations",
        claims=[
            Claim(
                claim_id="methodology_and_limitations-01",
                text="Method statement.",
                claim_type=ClaimType.METHOD,
                kpi_refs=[],
                evidence_ids=[],
            )
        ]
    )
    rep = Report(
        sections=[sec, method_sec],
        prompt_version=PROMPT_VERSION,
        llm_model="fake",
        warnings=list(sec.warnings),
        dropped_claims_count=sec.dropped_claims_count,
    )
    summary, _ = verify_report(rep, sample_payload)

    # 1. Markdown export
    md_text = generate_markdown_report(rep, sample_payload.kpis, sample_payload, summary)
    assert secret_dropped_text not in md_text
    assert "1 unsupported claim(s) removed from 'recommendations'" in md_text

    # 2. DOCX export
    docx_bytes = generate_docx_report(rep, sample_payload.kpis, sample_payload, summary)
    assert secret_dropped_text.encode() not in docx_bytes

    # 3. PDF export
    pdf_bytes = generate_pdf_report(rep, sample_payload.kpis, sample_payload, summary)
    assert secret_dropped_text.encode() not in pdf_bytes

    # Unload heavy export libraries after export test execution so scaffold imports remain isolated
    for pkg in ["reportlab", "docx", "matplotlib"]:
        for k in list(sys.modules.keys()):
            if k == pkg or k.startswith(pkg + "."):
                sys.modules.pop(k, None)


def test_retry_prompt_contains_specific_error_and_allowed_evidence_ids(sample_payload, monkeypatch):
    """(Task 5d) Retry feedback contains specific claim error and allowed evidence IDs without echoing completion dump."""
    sound_ev = next(e.evidence_id for e in sample_payload.evidence_items if e.aspect_id == "sound")
    sec_spec = OutlineSection(
        section_id=SectionId.RECOMMENDATIONS,
        title="Recommendations",
        purpose="Actionable recommendations",
        aspect_ids=["sound"],
        evidence_ids=[sound_ev],
    )

    invalid_completion = json.dumps({
        "section_id": "recommendations",
        "title": "Recommendations",
        "claims": [
            {
                "claim_id": "recommendations-01",
                "text": "Consider improving battery life.",
                "claim_type": "recommendation",
                "kpi_refs": [],
                "evidence_ids": [],
            }
        ]
    })
    valid_completion = json.dumps({
        "section_id": "recommendations",
        "title": "Recommendations",
        "claims": [
            {
                "claim_id": "recommendations-01",
                "text": "Consider improving battery life.",
                "claim_type": "recommendation",
                "kpi_refs": ["aspect.sound.avg_rating_with"],
                "evidence_ids": [sound_ev],
            }
        ]
    })

    captured_feedback = ""
    from llm import report_generator
    orig_create_chain = report_generator.create_section_chain

    class TrackingChain:
        def __init__(self, inner):
            self.inner = inner

        def invoke(self, inputs):
            nonlocal captured_feedback
            if inputs.get("error_feedback"):
                captured_feedback = inputs["error_feedback"]
            return self.inner.invoke(inputs)

    def mock_create_chain(llm):
        return TrackingChain(orig_create_chain(llm))

    monkeypatch.setattr(report_generator, "create_section_chain", mock_create_chain)

    llm = FakeListChatModel(responses=[invalid_completion, valid_completion])
    sec = generate_section(sec_spec, sample_payload, llm, max_retries=1)

    assert sec.section_id == SectionId.RECOMMENDATIONS
    assert "recommendations-01" in captured_feedback
    assert "lacks supporting kpi_refs or evidence_ids" in captured_feedback
    assert sound_ev in captured_feedback
    # Must NOT echo raw completion JSON or LangChain doc URLs
    assert "https://docs.langchain.com" not in captured_feedback
    assert "Failed to parse ReportSection from completion" not in captured_feedback


def test_recommendation_priority_consistency_flagged(sample_payload):
    """(Condition 8) A recommendation describing a fix_first aspect as 'positive' is flagged for review."""
    from guardrails.factuality_checker import verify_claim
    from core.contracts import Quadrant

    # Ensure we have an aspect in FIX_FIRST
    fix_first_aspect = next((a for a in sample_payload.aspects if a.quadrant == Quadrant.FIX_FIRST), None)
    if not fix_first_aspect:
        # Update first aspect to fix_first for test
        fix_first_aspect = sample_payload.aspects[0].model_copy(update={"quadrant": Quadrant.FIX_FIRST})
        sample_payload.aspects[0] = fix_first_aspect

    asp_id = fix_first_aspect.aspect_id

    # 1. Contradictory recommendation: mentions fix_first aspect and says "positive"
    claim_contradictory = Claim(
        claim_id="recommendations-01",
        text=f"The positive reception of {fix_first_aspect.label} indicates we should continue current strategy.",
        claim_type=ClaimType.RECOMMENDATION,
        kpi_refs=[f"aspect.{asp_id}.mentions"],
        evidence_ids=[],
    )
    chk_bad = verify_claim(claim_contradictory, sample_payload, section_id=SectionId.RECOMMENDATIONS)
    assert chk_bad.status == "flagged"
    assert any(iss.code == IssueCode.CONTRADICTORY_RECOMMENDATION for iss in chk_bad.issues)

    # 2. Consistent recommendation: mentions fix_first aspect to fix or investigate
    claim_consistent = Claim(
        claim_id="recommendations-02",
        text=f"Investigate high negative sentiment on {fix_first_aspect.label} and consider quality improvements.",
        claim_type=ClaimType.RECOMMENDATION,
        kpi_refs=[f"aspect.{asp_id}.mentions"],
        evidence_ids=[],
    )
    chk_good = verify_claim(claim_consistent, sample_payload, section_id=SectionId.RECOMMENDATIONS)
    assert not any(iss.code == IssueCode.CONTRADICTORY_RECOMMENDATION for iss in chk_good.issues)

