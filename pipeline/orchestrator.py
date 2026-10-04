"""End-to-end pipeline orchestrator connecting ingestion to report rendering."""
from __future__ import annotations

from typing import Callable, Dict, Optional

import pandas as pd
from pydantic import BaseModel

from config.settings import AppSettings
from core.contracts import BusinessContext, EvidencePayload, RunManifest
from llm.schemas import Report, ReportOutline, VerificationSummary


class PipelineResult(BaseModel):
    """Result of a completed pipeline run."""

    payload: EvidencePayload
    outline: ReportOutline
    report: Report
    verification: VerificationSummary
    manifest: RunManifest


def run_pipeline(
    df: pd.DataFrame,
    mapping: Dict[str, str],
    config: AppSettings,
    business_context: BusinessContext,
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> PipelineResult:
    """Run the complete review analysis and report generation workflow."""
    raise NotImplementedError("Pipeline orchestration will be implemented in Phase 8")
