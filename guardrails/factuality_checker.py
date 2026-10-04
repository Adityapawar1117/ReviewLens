"""Evidence support, citation validity, and causal language checking."""
from __future__ import annotations

from typing import List

from core.contracts import EvidencePayload
from llm.schemas import Claim, ClaimCheck, VerificationSummary


def verify_claim(claim: Claim, payload: EvidencePayload) -> ClaimCheck:
    """Check a single claim against evidence payload, support rules, and causal wording."""
    raise NotImplementedError("Factuality checker will be implemented in Phase 7")


def compile_verification_summary(checks: List[ClaimCheck]) -> VerificationSummary:
    """Aggregate individual claim check results into a VerificationSummary."""
    raise NotImplementedError("Verification summary compiler will be implemented in Phase 7")
