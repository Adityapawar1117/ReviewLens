"""Evidence support, citation validity, and causal language checking."""
from __future__ import annotations

import logging
import re
from typing import List, Optional, Set, Tuple

from core.contracts import EvidencePayload
from guardrails.metric_validator import check_kpi_references, check_numeric_integrity
from guardrails.placeholders import check_placeholders
from guardrails.schema_validator import validate_report_structure
from llm.schemas import (
    Claim,
    ClaimCheck,
    ClaimType,
    GuardrailIssue,
    IssueCode,
    Report,
    SectionId,
    VerificationSummary,
)

logger = logging.getLogger(__name__)

# Configured forbidden causal language patterns (case-insensitive, whole-word/phrase)
# Reviews provide customer observations and statistical associations, not proven causes.
_CAUSAL_PATTERNS = [
    re.compile(r"\bbecause\b", re.IGNORECASE),
    re.compile(r"\bdue to\b", re.IGNORECASE),
    re.compile(r"\bcaused by\b", re.IGNORECASE),
    re.compile(r"\bcauses\b", re.IGNORECASE),
    re.compile(r"\bleads to\b", re.IGNORECASE),
    re.compile(r"\blead to\b", re.IGNORECASE),
    re.compile(r"\bleading to\b", re.IGNORECASE),
    re.compile(r"\bresults in\b", re.IGNORECASE),
    re.compile(r"\bresulted in\b", re.IGNORECASE),
    re.compile(r"\bresulting in\b", re.IGNORECASE),
    re.compile(r"\bdrives\b", re.IGNORECASE),
    re.compile(r"\bdriving\b", re.IGNORECASE),
    re.compile(r"\bdriven by\b", re.IGNORECASE),
]


def check_evidence_ids(claim: Claim, payload: EvidencePayload) -> List[GuardrailIssue]:
    """Verify that every cited evidence_id exists in the EvidencePayload."""
    issues: List[GuardrailIssue] = []
    known_ids = payload.evidence_id_set()

    for eid in claim.evidence_ids:
        if eid not in known_ids:
            issues.append(
                GuardrailIssue(
                    code=IssueCode.UNKNOWN_EVIDENCE,
                    message=f"Claim '{claim.claim_id}' cites unknown evidence ID '{eid}'",
                )
            )

    return issues


def check_claim_support(claim: Claim) -> List[GuardrailIssue]:
    """Verify that non-method claims carry supporting kpi_refs and/or evidence_ids."""
    issues: List[GuardrailIssue] = []

    if claim.claim_type != ClaimType.METHOD:
        if not claim.kpi_refs and not claim.evidence_ids:
            issues.append(
                GuardrailIssue(
                    code=IssueCode.NO_SUPPORT,
                    message=f"Non-method claim '{claim.claim_id}' ({claim.claim_type.value}) lacks supporting kpi_refs or evidence_ids",
                )
            )

    return issues


def check_causal_language(claim: Claim) -> List[GuardrailIssue]:
    """Flag assertions of direct causality in claim text using explicit rules.

    Deterministic limitation:
    This check deterministically identifies explicitly configured causal trigger phrases.
    It does not claim to understand deep semantic truth or detect subtle implicit framing.
    """
    issues: List[GuardrailIssue] = []
    matched_phrases: Set[str] = set()

    for pattern in _CAUSAL_PATTERNS:
        match = pattern.search(claim.text)
        if match:
            matched_phrases.add(match.group(0).lower())

    if matched_phrases:
        issues.append(
            GuardrailIssue(
                code=IssueCode.CAUSAL_LANGUAGE,
                message=(
                    f"Claim '{claim.claim_id}' contains forbidden causal wording: "
                    f"{sorted(matched_phrases)}. Reviews reflect customer feedback and "
                    f"statistical associations, not proven root causes."
                ),
            )
        )

    return issues


def check_low_support_aspects(
    claim: Claim,
    payload: EvidencePayload,
    section_id: Optional[SectionId] = None,
) -> List[GuardrailIssue]:
    """Flag claims that present low-support aspects as top themes or major findings.

    Aspects with low support must never appear as top themes.
    """
    issues: List[GuardrailIssue] = []

    low_support_aspects = {a.aspect_id: a for a in payload.aspects if a.low_support}
    if not low_support_aspects:
        return issues

    # Collect low support aspect IDs cited via kpi_refs or evidence items
    cited_low_support: Set[str] = set()

    for ref in claim.kpi_refs:
        if ref.startswith("aspect."):
            parts = ref.split(".")
            if len(parts) >= 2 and parts[1] in low_support_aspects:
                cited_low_support.add(parts[1])

    # Check evidence items
    if claim.evidence_ids:
        ev_map = {e.evidence_id: e.aspect_id for e in payload.evidence_items}
        for eid in claim.evidence_ids:
            asp = ev_map.get(eid)
            if asp and asp in low_support_aspects:
                cited_low_support.add(asp)

    # Check text mention if in top themes
    if section_id in (SectionId.POSITIVE_THEMES, SectionId.NEGATIVE_THEMES):
        for asp_id, asp_stat in low_support_aspects.items():
            pattern = re.compile(rf"\b{re.escape(asp_stat.label)}\b", re.IGNORECASE)
            if pattern.search(claim.text):
                cited_low_support.add(asp_id)

    for asp_id in sorted(cited_low_support):
        asp_label = low_support_aspects[asp_id].label
        if section_id in (SectionId.POSITIVE_THEMES, SectionId.NEGATIVE_THEMES):
            issues.append(
                GuardrailIssue(
                    code=IssueCode.LOW_SUPPORT_ASPECT,
                    message=(
                        f"Claim '{claim.claim_id}' in top-theme section '{section_id.value}' "
                        f"headlines low-support aspect '{asp_label}'. Aspects below minimum "
                        f"support must never be presented as top themes."
                    ),
                )
            )
        else:
            # Outside top themes, if presented as major finding without acknowledging limited evidence
            text_lower = claim.text.lower()
            caution_indicators = ("limited", "low support", "few", "small sample", "insufficient")
            if not any(c in text_lower for c in caution_indicators):
                issues.append(
                    GuardrailIssue(
                        code=IssueCode.LOW_SUPPORT_ASPECT,
                        message=(
                            f"Claim '{claim.claim_id}' presents low-support aspect '{asp_label}' "
                            f"without stating that evidence is limited."
                        ),
                    )
                )

    return issues


def check_recommendation_priority_consistency(
    claim: Claim,
    payload: EvidencePayload,
    section_id: Optional[SectionId] = None,
) -> List[GuardrailIssue]:
    """Flag recommendation claims that describe fix_first aspects as positive."""
    issues: List[GuardrailIssue] = []
    is_rec = claim.claim_type == ClaimType.RECOMMENDATION or section_id == SectionId.RECOMMENDATIONS
    if not is_rec:
        return issues

    text_lower = claim.text.lower()
    if "positive" not in text_lower:
        return issues

    # Identify fix_first aspects from payload
    from core.contracts import Quadrant
    fix_first_aspect_ids = {a.aspect_id for a in payload.aspects if a.quadrant == Quadrant.FIX_FIRST}

    # Find aspects cited by this claim (via kpi_refs, evidence_ids, or aspect label mention)
    cited_aspects: Set[str] = set()
    for k in claim.kpi_refs:
        if k.startswith("aspect."):
            parts = k.split(".")
            if len(parts) >= 2:
                cited_aspects.add(parts[1])

    ev_map = {e.evidence_id: e.aspect_id for e in payload.evidence_items}
    for eid in claim.evidence_ids:
        asp = ev_map.get(eid)
        if asp:
            cited_aspects.add(asp)

    for a in payload.aspects:
        pattern = re.compile(rf"\b{re.escape(a.label)}\b", re.IGNORECASE)
        if pattern.search(claim.text):
            cited_aspects.add(a.aspect_id)

    contradictory = cited_aspects & fix_first_aspect_ids
    for asp_id in sorted(contradictory):
        asp_label = next(a.label for a in payload.aspects if a.aspect_id == asp_id)
        issues.append(
            GuardrailIssue(
                code=IssueCode.CONTRADICTORY_RECOMMENDATION,
                message=(
                    f"Recommendation claim '{claim.claim_id}' cites fix_first aspect '{asp_label}' "
                    "but describes it as 'positive', contradicting priority analysis."
                ),
            )
        )
    return issues


def verify_claim(
    claim: Claim,
    payload: EvidencePayload,
    section_id: Optional[SectionId] = None,
) -> ClaimCheck:
    """Verify a single claim against all deterministic guardrails.

    Runs in strict deterministic order:
    1. Numeric integrity (raw text literal digits outside placeholders)
    2. Placeholder syntax, KPIStore existence, and kpi_refs consistency
    3. Declared kpi_refs existence in KPIStore
    4. Evidence ID validity against EvidencePayload
    5. Support presence for non-method claims
    6. Causal language assertions
    7. Low-support aspect rules
    """
    issues: List[GuardrailIssue] = []

    # 1. Numeric integrity
    issues.extend(check_numeric_integrity(claim))

    # 2. Placeholder checks & kpi_refs consistency
    issues.extend(check_placeholders(claim, payload.kpis))

    # 3. Declared KPI references
    issues.extend(check_kpi_references(claim, payload.kpis))

    # 4. Evidence IDs
    issues.extend(check_evidence_ids(claim, payload))

    # 5. Claim support
    issues.extend(check_claim_support(claim))

    # 6. Causal language
    issues.extend(check_causal_language(claim))

    # 7. Low support aspects
    issues.extend(check_low_support_aspects(claim, payload, section_id=section_id))

    # 8. Recommendation priority consistency
    issues.extend(check_recommendation_priority_consistency(claim, payload, section_id=section_id))

    # 9. Review required placeholder check
    if claim.text.startswith("[REVIEW REQUIRED]") or claim.claim_id.endswith("-placeholder"):
        issues.append(
            GuardrailIssue(
                code=IssueCode.REVIEW_REQUIRED,
                message="Section had zero valid claims and was flagged for human review.",
            )
        )

    status = "flagged" if issues else "verified"
    return ClaimCheck(claim_id=claim.claim_id, status=status, issues=issues)


def compile_verification_summary(checks: List[ClaimCheck]) -> VerificationSummary:
    """Aggregate individual claim check results into a VerificationSummary.

    Maintains the strict contract invariant:
    verified + flagged == total_claims == len(checks).
    """
    total = len(checks)
    verified = sum(1 for c in checks if c.status == "verified")
    flagged = sum(1 for c in checks if c.status == "flagged")

    return VerificationSummary(
        total_claims=total,
        verified=verified,
        flagged=flagged,
        checks=checks,
    )


def verify_report(
    report: Report,
    payload: EvidencePayload,
) -> Tuple[VerificationSummary, List[GuardrailIssue]]:
    """Verify an entire report against schema, reference, and factuality guardrails.

    Returns:
      (VerificationSummary over actual claims, List of structural GuardrailIssues)
    Preserves truthful claim counts without synthesizing fake claims for missing sections.
    """
    # 1. Structural schema validation
    structural_issues = validate_report_structure(report)

    # 2. Claim-by-claim verification
    checks: List[ClaimCheck] = []
    if report and report.sections:
        for sec in report.sections:
            for claim in sec.claims:
                chk = verify_claim(claim, payload, section_id=sec.section_id)
                checks.append(chk)

    summary = compile_verification_summary(checks)
    return summary, structural_issues
