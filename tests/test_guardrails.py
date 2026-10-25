"""Tests for Phase 7: deterministic guardrails verifying placeholders, numbers, evidence, and claims."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

import pytest

from aggregation.evidence_builder import build_evidence_payload
from analytics.aspects import analyze_aspects
from analytics.kpi_builder import build_kpi_store
from analytics.priority import calculate_priority_matrix
from config.settings import get_settings
from core.contracts import BusinessContext, EvidencePayload, KPIStore, KPIValue
from guardrails.factuality_checker import (
    check_causal_language,
    check_claim_support,
    check_evidence_ids,
    check_low_support_aspects,
    compile_verification_summary,
    verify_claim,
    verify_report,
)
from guardrails.metric_validator import check_kpi_references, check_numeric_integrity
from guardrails.placeholders import (
    check_placeholders,
    extract_placeholders,
    find_malformed_placeholders,
    render_claim,
    substitute_placeholders,
)
from guardrails.schema_validator import validate_report_structure
from llm.schemas import (
    REQUIRED_SECTIONS,
    Claim,
    ClaimCheck,
    ClaimType,
    GuardrailIssue,
    IssueCode,
    Report,
    ReportSection,
    SectionId,
    VerificationSummary,
)
from tests.helpers import gold_clause_sentiment_fn, mini_records

LEXICON_PATH = Path(__file__).resolve().parents[1] / "config" / "aspect_lexicon.yaml"


@pytest.fixture
def sample_payload() -> EvidencePayload:
    """Build fully validated EvidencePayload from the mini fixture."""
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


# ---------------------------------------------------------------------------
# 1. Placeholder Tests (placeholders.py)
# ---------------------------------------------------------------------------
def test_placeholder_extraction_and_malformed():
    text = (
        "Valid [[kpi:rating.average]] and [[kpi:aspect.sound.mention_pct]]. "
        "Malformed: [[kpi:BAD_KEY]], [kpi:rating.average], [[kpi:no_close"
    )
    extracted = extract_placeholders(text)
    assert extracted == ["rating.average", "aspect.sound.mention_pct"]

    malformed = find_malformed_placeholders(text)
    assert any("[[kpi:BAD_KEY]]" in m for m in malformed)
    assert any("[kpi:rating.average]" in m for m in malformed)
    assert any("[[kpi:no_close" in m for m in malformed)


def test_placeholder_substitution(sample_payload):
    text = "Average rating is [[kpi:rating.average]] with [[kpi:sentiment.pct.positive]] positive reviews."
    rendered, issues = substitute_placeholders(text, sample_payload.kpis)
    assert len(issues) == 0
    # Expected display strings: rating.average is 3.50, sentiment.pct.positive is 55.0%
    assert "3.50" in rendered
    assert "55.0%" in rendered
    assert "[[kpi:" not in rendered


def test_placeholder_unknown_and_unresolved_substitution(sample_payload):
    text = "Value is [[kpi:unknown.metric.key]]."
    rendered, issues = substitute_placeholders(text, sample_payload.kpis)
    assert len(issues) == 1
    assert issues[0].code == IssueCode.UNKNOWN_KPI
    # Placeholder must be preserved, not silently swallowed
    assert "[[kpi:unknown.metric.key]]" in rendered


def test_placeholder_claim_consistency(sample_payload):
    # Claim uses a placeholder not declared in kpi_refs
    claim = Claim(
        claim_id="rating_analysis-01",
        text="The average rating is [[kpi:rating.average]].",
        claim_type=ClaimType.OBSERVATION,
        kpi_refs=["rating.count"],  # rating.average is missing here!
    )
    issues = check_placeholders(claim, sample_payload.kpis)
    assert any(i.code == IssueCode.UNKNOWN_KPI and "not declared in kpi_refs" in i.message for i in issues)


# ---------------------------------------------------------------------------
# 2. Metric Validator Tests (metric_validator.py)
# ---------------------------------------------------------------------------
def test_numeric_integrity_flags_literal_digits():
    # Literal number in text outside placeholder
    bad_claim = Claim(
        claim_id="rating_analysis-01",
        text="The average rating was 4.5 stars across reviews.",
        claim_type=ClaimType.OBSERVATION,
        kpi_refs=["rating.average"],
    )
    issues = check_numeric_integrity(bad_claim)
    assert len(issues) == 1
    assert issues[0].code == IssueCode.NUMBER_OUTSIDE_PLACEHOLDER
    assert "4" in issues[0].message or "5" in issues[0].message


def test_numeric_integrity_passes_raw_placeholders():
    # Only placeholders present in raw text
    good_claim = Claim(
        claim_id="rating_analysis-01",
        text="The average rating was [[kpi:rating.average]] stars across reviews.",
        claim_type=ClaimType.OBSERVATION,
        kpi_refs=["rating.average"],
    )
    issues = check_numeric_integrity(good_claim)
    assert len(issues) == 0


def test_rendered_claims_do_not_falsely_flag_numeric_integrity(sample_payload):
    # Valid claim rendered with trusted numbers does not flag when checked in raw form
    claim = Claim(
        claim_id="rating_analysis-01",
        text="Average rating is [[kpi:rating.average]] stars.",
        claim_type=ClaimType.OBSERVATION,
        kpi_refs=["rating.average"],
    )
    # 1. Raw check has no issues
    assert len(check_numeric_integrity(claim)) == 0

    # 2. Render produces substituted text with numbers
    rendered, sub_issues = render_claim(claim, sample_payload.kpis)
    assert len(sub_issues) == 0
    assert "3.50" in rendered


def test_kpi_references_check(sample_payload):
    bad_claim = Claim(
        claim_id="rating_analysis-01",
        text="This is a valid observation without placeholders.",
        claim_type=ClaimType.OBSERVATION,
        kpi_refs=["totally.bogus.kpi"],
    )
    issues = check_kpi_references(bad_claim, sample_payload.kpis)
    assert len(issues) == 1
    assert issues[0].code == IssueCode.UNKNOWN_KPI
    assert "totally.bogus.kpi" in issues[0].message


# ---------------------------------------------------------------------------
# 3. Schema Validator Tests (schema_validator.py)
# ---------------------------------------------------------------------------
def test_schema_validator_valid_structure(sample_payload):
    # Construct complete 10-section report
    sections = [
        ReportSection(
            section_id=s,
            title=f"Title {s.value}",
            claims=[
                Claim(
                    claim_id=f"{s.value}-01",
                    text="This is a valid claim text with [[kpi:rating.average]].",
                    claim_type=ClaimType.OBSERVATION,
                    kpi_refs=["rating.average"],
                )
            ],
        )
        for s in REQUIRED_SECTIONS
    ]
    report = Report(sections=sections, prompt_version="2026-10-v1", llm_model="fake-model")
    issues = validate_report_structure(report)
    assert len(issues) == 0


def test_schema_validator_missing_and_duplicate_sections():
    # Report missing recommendations and executive_summary, and having duplicate rating_analysis
    sections = [
        ReportSection(
            section_id=SectionId.RATING_ANALYSIS,
            title="Rating 1",
            claims=[Claim(claim_id="rating_analysis-01", text="Valid claim text 1 for section.", claim_type=ClaimType.METHOD)],
        ),
        ReportSection(
            section_id=SectionId.RATING_ANALYSIS,
            title="Rating 2",
            claims=[Claim(claim_id="rating_analysis-02", text="Valid claim text 2 for section.", claim_type=ClaimType.METHOD)],
        ),
    ]
    report = Report(sections=sections, prompt_version="2026-10-v1", llm_model="fake-model")
    issues = validate_report_structure(report)

    missing = [i for i in issues if "missing from report" in i.message]
    duplicates = [i for i in issues if "Duplicate section" in i.message]

    assert len(missing) == 9  # 10 - 1 unique present section
    assert any("executive_summary" in i.message for i in missing)
    assert len(duplicates) == 1


# ---------------------------------------------------------------------------
# 4. Factuality Checker Tests (factuality_checker.py)
# ---------------------------------------------------------------------------
def test_evidence_id_validity(sample_payload):
    real_ev = next(e.evidence_id for e in sample_payload.evidence_items)

    good_claim = Claim(
        claim_id="positive_themes-01",
        text="A positive theme observation.",
        claim_type=ClaimType.OBSERVATION,
        evidence_ids=[real_ev],
    )
    assert len(check_evidence_ids(good_claim, sample_payload)) == 0

    bad_claim = Claim(
        claim_id="positive_themes-02",
        text="A positive theme observation.",
        claim_type=ClaimType.OBSERVATION,
        evidence_ids=["EV9999"],
    )
    issues = check_evidence_ids(bad_claim, sample_payload)
    assert len(issues) == 1
    assert issues[0].code == IssueCode.UNKNOWN_EVIDENCE
    assert "EV9999" in issues[0].message


def test_claim_support_requirements():
    method_claim = Claim(
        claim_id="methodology_and_limitations-01",
        text="Methods were evaluated strictly using the gold set.",
        claim_type=ClaimType.METHOD,
    )
    assert len(check_claim_support(method_claim)) == 0

    # Observation without support
    unsupported_claim = Claim.model_construct(
        claim_id="rating_analysis-01",
        text="An observation with no support cited.",
        claim_type=ClaimType.OBSERVATION,
        kpi_refs=[],
        evidence_ids=[],
    )
    issues = check_claim_support(unsupported_claim)
    assert len(issues) == 1
    assert issues[0].code == IssueCode.NO_SUPPORT


def test_causal_language_detection():
    causal_phrases = [
        "Quality issues because the material was cheap.",
        "Delays were due to bad shipping.",
        "Poor customer service leads to negative sentiment.",
        "The battery life causes immense user frustration.",
        "This flaw results in product returns.",
        "The sound profile drives satisfaction ratings.",
    ]
    for phrase in causal_phrases:
        claim = Claim(
            claim_id="negative_themes-01",
            text=phrase,
            claim_type=ClaimType.INTERPRETATION,
            kpi_refs=["rating.average"],
        )
        issues = check_causal_language(claim)
        assert len(issues) >= 1, f"Failed to detect causal phrasing in: '{phrase}'"
        assert issues[0].code == IssueCode.CAUSAL_LANGUAGE

    # Neutral associational text
    non_causal = Claim(
        claim_id="negative_themes-02",
        text="Negative mentions are associated with lower average ratings across reviews.",
        claim_type=ClaimType.INTERPRETATION,
        kpi_refs=["rating.average"],
    )
    assert len(check_causal_language(non_causal)) == 0


def test_low_support_aspect_rules(sample_payload):
    # In mini_records fixture, delivery has 3 mentions < min_support (5), so low_support == True
    delivery_aspect = next((a for a in sample_payload.aspects if a.aspect_id == "delivery"), None)
    assert delivery_aspect is not None
    assert delivery_aspect.low_support is True

    # 1. Low support aspect headlined in top themes section -> flagged
    bad_theme_claim = Claim(
        claim_id="negative_themes-01",
        text="Delivery is a recurring complaint among dissatisfied buyers.",
        claim_type=ClaimType.OBSERVATION,
        kpi_refs=["aspect.delivery.mentions"],
    )
    issues = check_low_support_aspects(bad_theme_claim, sample_payload, section_id=SectionId.NEGATIVE_THEMES)
    assert len(issues) == 1
    assert issues[0].code == IssueCode.LOW_SUPPORT_ASPECT

    # 2. Outside top themes, mentioning low-support with caution -> passes
    caution_claim = Claim(
        claim_id="risks_and_investigation-01",
        text="Delivery showed few mentions, representing limited evidence requiring further monitoring.",
        claim_type=ClaimType.OBSERVATION,
        kpi_refs=["aspect.delivery.mentions"],
    )
    issues_caution = check_low_support_aspects(caution_claim, sample_payload, section_id=SectionId.RISKS)
    assert len(issues_caution) == 0


# ---------------------------------------------------------------------------
# 5. Multiple Violations and Comprehensive Claim Verification
# ---------------------------------------------------------------------------
def test_verify_claim_accumulates_all_violations(sample_payload):
    # Claim with literal number, causal phrasing, unknown KPI, and unknown evidence
    multi_bad_claim = Claim(
        claim_id="negative_themes-01",
        text="Product returns increased to 50 items because battery defects caused complaints.",
        claim_type=ClaimType.OBSERVATION,
        kpi_refs=["unknown.kpi.key"],
        evidence_ids=["EV9999"],
    )
    check = verify_claim(multi_bad_claim, sample_payload, section_id=SectionId.NEGATIVE_THEMES)
    assert check.status == "flagged"
    codes = {issue.code for issue in check.issues}
    assert IssueCode.NUMBER_OUTSIDE_PLACEHOLDER in codes
    assert IssueCode.CAUSAL_LANGUAGE in codes
    assert IssueCode.UNKNOWN_KPI in codes
    assert IssueCode.UNKNOWN_EVIDENCE in codes
    assert len(check.issues) >= 4


# ---------------------------------------------------------------------------
# 6. Verification Summary and Report Verification (verify_report)
# ---------------------------------------------------------------------------
def test_compile_verification_summary_invariants():
    checks = [
        ClaimCheck(claim_id="c-01", status="verified", issues=[]),
        ClaimCheck(claim_id="c-02", status="flagged", issues=[GuardrailIssue(code=IssueCode.NO_SUPPORT, message="err")]),
        ClaimCheck(claim_id="c-03", status="verified", issues=[]),
    ]
    summary = compile_verification_summary(checks)
    assert summary.total_claims == 3
    assert summary.verified == 2
    assert summary.flagged == 1
    assert summary.verified + summary.flagged == summary.total_claims


def test_verify_report_preserves_claim_counts_and_structural_issues(sample_payload):
    # Build report with 9 sections (missing recommendations)
    real_ev = next(e.evidence_id for e in sample_payload.evidence_items if e.aspect_id == "sound")
    sections = [
        ReportSection(
            section_id=s,
            title=f"Title {s.value}",
            claims=[
                Claim(
                    claim_id=f"{s.value}-01",
                    text="The rating is [[kpi:rating.average]] with strong satisfaction.",
                    claim_type=ClaimType.OBSERVATION,
                    kpi_refs=["rating.average"],
                    evidence_ids=[real_ev],
                )
            ],
        )
        for s in REQUIRED_SECTIONS
        if s != SectionId.RECOMMENDATIONS
    ]
    report = Report(sections=sections, prompt_version="2026-10-v1", llm_model="fake-model")

    summary, structural_issues = verify_report(report, sample_payload)

    # 1. Structural issues report missing section
    assert len(structural_issues) == 1
    assert structural_issues[0].code == IssueCode.SECTION_MISSING
    assert "recommendations" in structural_issues[0].message

    # 2. VerificationSummary counts ONLY genuine claims (9 claims across 9 sections)
    # Strictly adheres to user adjustment 1: does NOT create fake claim for missing section
    assert summary.total_claims == 9
    assert summary.verified == 9
    assert summary.flagged == 0
    assert len(summary.checks) == 9
