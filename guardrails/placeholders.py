"""Verification that all [[kpi:KEY]] placeholders exist in the KPIStore."""
from __future__ import annotations

from typing import List

from core.contracts import KPIStore
from llm.schemas import Claim, GuardrailIssue


def extract_placeholders(text: str) -> List[str]:
    """Extract all placeholder keys from text matching [[kpi:KEY]]."""
    raise NotImplementedError("Placeholder extractor will be implemented in Phase 7")


def check_placeholders(claim: Claim, kpi_store: KPIStore) -> List[GuardrailIssue]:
    """Verify that every placeholder key in the claim exists in the KPIStore."""
    raise NotImplementedError("Placeholder checker will be implemented in Phase 7")
