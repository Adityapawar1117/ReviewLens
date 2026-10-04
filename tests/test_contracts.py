"""Sanity tests for the typed contracts. Keep these green when you change core/ or llm/schemas.py."""
import pytest
from pydantic import ValidationError

from core.contracts import (
    AspectStat, DatasetSummary, EvidenceItem, EvidencePayload, KPIStore, KPIValue,
    MethodNotes, Quadrant, Sentiment,
)
from llm.schemas import (
    REQUIRED_SECTIONS, Claim, ClaimCheck, ClaimType, OutlineSection, ReportOutline,
    ReportSection, SectionId, VerificationSummary,
)


def _outline(sections):
    return ReportOutline(sections=[
        OutlineSection(section_id=s, title=f"Title {s.value}", purpose="Explain this part") for s in sections
    ])


def test_kpi_display_formats():
    assert KPIValue(key="rating.average", label="Avg", value=3.5, unit="rating").display() == "3.50"
    assert KPIValue(key="sentiment.pct.negative", label="Neg", value=30, unit="percent").display() == "30.0%"
    assert KPIValue(key="dataset.total_rows", label="Rows", value=12345, unit="count").display() == "12,345"


def test_kpi_store_rejects_duplicates_and_unknown_keys():
    store = KPIStore()
    store.add(KPIValue(key="a.b", label="x", value=1))
    with pytest.raises(ValueError):
        store.add(KPIValue(key="a.b", label="x", value=2))
    with pytest.raises(KeyError):
        store.get("missing.key")
    with pytest.raises(ValidationError):
        KPIValue(key="Bad Key", label="x", value=1)


def test_outline_requires_all_sections_and_normalizes_order():
    shuffled = list(reversed(REQUIRED_SECTIONS))
    outline = _outline(shuffled)
    assert [s.section_id for s in outline.sections] == REQUIRED_SECTIONS
    with pytest.raises(ValidationError):
        _outline(REQUIRED_SECTIONS[:-1])
    with pytest.raises(ValidationError):
        _outline(REQUIRED_SECTIONS + [REQUIRED_SECTIONS[0]])


def test_claim_needs_support_unless_method():
    with pytest.raises(ValidationError):
        Claim(claim_id="negative_themes-01", text="Battery is a recurring complaint.", claim_type=ClaimType.OBSERVATION)
    Claim(claim_id="methodology_and_limitations-01", text="Sentiment comes from a pretrained model.", claim_type=ClaimType.METHOD)
    Claim(claim_id="negative_themes-01", text="Battery is a recurring complaint.",
          claim_type=ClaimType.OBSERVATION, evidence_ids=["EV0001"])


def test_section_rejects_duplicate_claim_ids():
    c = Claim(claim_id="negative_themes-01", text="Battery is a recurring complaint.",
              claim_type=ClaimType.OBSERVATION, kpi_refs=["aspect.battery.mentions"])
    with pytest.raises(ValidationError):
        ReportSection(section_id=SectionId.NEGATIVE_THEMES, title="Negative themes", claims=[c, c])


def test_aspect_counts_must_add_up():
    base = dict(aspect_id="battery", label="Battery", mentions=6, positive=1, neutral=1, negative=4,
                mention_pct=30, positive_pct=16.7, neutral_pct=16.7, negative_pct=66.7, priority_pct=20)
    AspectStat(**base)
    with pytest.raises(ValidationError):
        AspectStat(**{**base, "negative": 5})


def test_evidence_payload_enforces_traceability():
    def payload(example_ids, items):
        return EvidencePayload(
            dataset_summary=DatasetSummary(total_rows=20, accepted_rows=20, excluded_rows=0),
            kpis=KPIStore(),
            aspects=[AspectStat(aspect_id="battery", label="Battery", mentions=1, positive=0, neutral=0, negative=1,
                                mention_pct=5, positive_pct=0, neutral_pct=0, negative_pct=100, priority_pct=5,
                                quadrant=Quadrant.MONITOR, example_evidence_ids=example_ids)],
            evidence_items=items,
            method_notes=MethodNotes(sentiment_backend="vader", sentiment_model="vader", min_support=5),
        )
    item = EvidenceItem(evidence_id="EV0001", review_id="R017", aspect_id="battery",
                        polarity=Sentiment.NEGATIVE, rating=1, snippet="Battery died after two weeks.")
    payload(["EV0001"], [item])
    with pytest.raises(ValidationError):
        payload(["EV0099"], [item])           # cites an id that does not exist
    with pytest.raises(ValidationError):
        payload(["EV0001"], [item, item])     # duplicate evidence ids
    with pytest.raises(ValidationError):
        EvidenceItem(evidence_id="X1", review_id="R1", snippet="x")


def test_verification_summary_totals():
    checks = [ClaimCheck(claim_id="a-01", status="verified"), ClaimCheck(claim_id="a-02", status="flagged")]
    VerificationSummary(total_claims=2, verified=1, flagged=1, checks=checks)
    with pytest.raises(ValidationError):
        VerificationSummary(total_claims=3, verified=1, flagged=1, checks=checks)
