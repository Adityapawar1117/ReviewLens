"""Deterministic guardrails verifying placeholders, numbers, evidence, and claims."""
from __future__ import annotations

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

__all__ = [
    "extract_placeholders",
    "find_malformed_placeholders",
    "check_placeholders",
    "substitute_placeholders",
    "render_claim",
    "check_numeric_integrity",
    "check_kpi_references",
    "validate_report_structure",
    "check_evidence_ids",
    "check_claim_support",
    "check_causal_language",
    "check_low_support_aspects",
    "verify_claim",
    "compile_verification_summary",
    "verify_report",
]
