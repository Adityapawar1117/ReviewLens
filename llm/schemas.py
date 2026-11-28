"""Structured-output schemas for the two-stage LLM workflow and for guardrail results.

Design: a report section is an ordered list of CLAIMS. Each claim carries the KPI keys and
evidence ids that support it, so traceability is structural, not aspirational. Numbers appear in
claim text only as placeholders like [[kpi:rating.average]]; the app substitutes the real values.
"""
from __future__ import annotations

from enum import Enum
from typing import List

from pydantic import BaseModel, Field, field_validator, model_validator


class SectionId(str, Enum):
    EXECUTIVE_SUMMARY = "executive_summary"
    DATASET_OVERVIEW = "dataset_overview"
    SENTIMENT_DISTRIBUTION = "sentiment_distribution"
    RATING_ANALYSIS = "rating_analysis"
    POSITIVE_THEMES = "positive_themes"
    NEGATIVE_THEMES = "negative_themes"
    ASPECT_PRIORITY = "aspect_priority"          # narrates the priority matrix (feature F3)
    RISKS = "risks_and_investigation"
    RECOMMENDATIONS = "recommendations"
    METHODOLOGY = "methodology_and_limitations"


REQUIRED_SECTIONS: List[SectionId] = list(SectionId)  # enum order is the report order
_ORDER = {s: i for i, s in enumerate(REQUIRED_SECTIONS)}


# --------------------------------------------------------------------------- stage 1
class OutlineSection(BaseModel):
    section_id: SectionId
    title: str = Field(min_length=3, max_length=120)
    purpose: str = Field(min_length=5, max_length=400)
    kpi_refs: List[str] = Field(default_factory=list)
    aspect_ids: List[str] = Field(default_factory=list)
    evidence_ids: List[str] = Field(default_factory=list)


class ReportOutline(BaseModel):
    sections: List[OutlineSection]

    @model_validator(mode="after")
    def _all_sections_exactly_once(self) -> "ReportOutline":
        ids = [s.section_id for s in self.sections]
        if len(ids) != len(set(ids)):
            raise ValueError("each section_id may appear only once")
        missing = [s.value for s in REQUIRED_SECTIONS if s not in ids]
        if missing:
            raise ValueError(f"outline is missing required sections: {missing}")
        # Normalize order instead of rejecting: fewer retries with small local models.
        self.sections = sorted(self.sections, key=lambda s: _ORDER[s.section_id])
        return self


# --------------------------------------------------------------------------- stage 2
class ClaimType(str, Enum):
    OBSERVATION = "observation"            # directly measured (needs kpi_refs and/or evidence_ids)
    INTERPRETATION = "interpretation"      # cautious reading of observations; no causal certainty
    RECOMMENDATION = "recommendation"      # "consider ..." tied to evidence
    METHOD = "method"                      # methodology/limitations statement (support optional)


class Claim(BaseModel):
    claim_id: str = Field(pattern=r"^[a-z_]+-\d{2}$")   # e.g. negative_themes-01
    text: str = Field(min_length=10, max_length=600)    # may contain [[kpi:key]] placeholders
    claim_type: ClaimType
    kpi_refs: List[str] = Field(default_factory=list)
    evidence_ids: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _needs_support(self) -> "Claim":
        if self.claim_type != ClaimType.METHOD and not (self.kpi_refs or self.evidence_ids):
            raise ValueError("every non-method claim needs at least one kpi_ref or evidence_id")
        return self


class ReportSection(BaseModel):
    section_id: SectionId
    title: str
    claims: List[Claim] = Field(min_length=1, max_length=8)
    dropped_claims_count: int = 0
    warnings: List[str] = Field(default_factory=list)

    @field_validator("claims")
    @classmethod
    def _unique_claim_ids(cls, v: List[Claim]) -> List[Claim]:
        ids = [c.claim_id for c in v]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate claim_id inside a section")
        return v


class Report(BaseModel):
    sections: List[ReportSection]
    prompt_version: str
    llm_model: str
    warnings: List[str] = Field(default_factory=list)
    dropped_claims_count: int = 0
    needs_human_review: bool = False


# --------------------------------------------------------------------------- guardrail results
class IssueCode(str, Enum):
    UNKNOWN_KPI = "unknown_kpi"
    NUMBER_OUTSIDE_PLACEHOLDER = "number_outside_placeholder"
    UNKNOWN_EVIDENCE = "unknown_evidence"
    NO_SUPPORT = "no_support"
    LOW_SUPPORT_ASPECT = "low_support_aspect"
    CAUSAL_LANGUAGE = "causal_language"
    SECTION_MISSING = "section_missing"
    CONTRADICTORY_RECOMMENDATION = "contradictory_recommendation"
    REVIEW_REQUIRED = "review_required"


class GuardrailIssue(BaseModel):
    code: IssueCode
    message: str


class ClaimCheck(BaseModel):
    claim_id: str
    status: str = Field(pattern=r"^(verified|flagged)$")
    issues: List[GuardrailIssue] = Field(default_factory=list)


class VerificationSummary(BaseModel):
    """Powers the 'N of M claims verified' panel and the export appendix."""

    total_claims: int
    verified: int
    flagged: int
    checks: List[ClaimCheck]

    @model_validator(mode="after")
    def _totals(self) -> "VerificationSummary":
        if self.verified + self.flagged != self.total_claims or len(self.checks) != self.total_claims:
            raise ValueError("verified + flagged must equal total_claims and match checks")
        return self
