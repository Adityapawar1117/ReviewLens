"""Report schema and required sections completeness validation."""
from __future__ import annotations

from typing import List

from llm.schemas import GuardrailIssue, Report


def validate_report_structure(report: Report) -> List[GuardrailIssue]:
    """Verify that all required sections are present and claims conform to schema."""
    raise NotImplementedError("Schema validator will be implemented in Phase 7")
