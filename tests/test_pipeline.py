"""Integration tests for Phase 8: pipeline orchestrator and reproducibility manifest."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List

import pandas as pd
import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from config.settings import get_settings
from core.contracts import BusinessContext, EvidencePayload
from llm.prompts import PROMPT_VERSION
from llm.schemas import REQUIRED_SECTIONS, IssueCode, SectionId
from pipeline.manifest import build_run_manifest, compute_dataset_hash
from pipeline.orchestrator import PipelineResult, run_pipeline
from tests.helpers import MINI_REVIEWS_CSV, gold_clause_sentiment_fn

LEXICON_PATH = Path(__file__).resolve().parents[1] / "config" / "aspect_lexicon.yaml"


def make_valid_outline_json() -> str:
    """Generate a valid ReportOutline JSON covering all 10 required sections."""
    data = {
        "sections": [
            {
                "section_id": s.value,
                "title": f"Title for {s.value}",
                "purpose": f"Purpose for {s.value}",
                "kpi_refs": ["rating.average", "aspect.sound.mentions"],
                "aspect_ids": ["sound"] if s in (SectionId.POSITIVE_THEMES, SectionId.ASPECT_PRIORITY) else [],
                "evidence_ids": ["EV0001"] if s == SectionId.POSITIVE_THEMES else [],
            }
            for s in REQUIRED_SECTIONS
        ]
    }
    return json.dumps(data)


def make_valid_section_json(section_id: SectionId, extra_text: str = "") -> str:
    """Generate a valid ReportSection JSON with 2 valid observation claims."""
    sec_name = section_id.value
    ev_ids = ["EV0001"] if section_id == SectionId.POSITIVE_THEMES else []
    data = {
        "section_id": sec_name,
        "title": f"Title for {sec_name}",
        "claims": [
            {
                "claim_id": f"{sec_name}-01",
                "text": f"The overall rating was [[kpi:rating.average]] stars across reviews. {extra_text}".strip(),
                "claim_type": "observation",
                "kpi_refs": ["rating.average"],
                "evidence_ids": [],
            },
            {
                "claim_id": f"{sec_name}-02",
                "text": "Mentions were recorded for sound quality with high positive feedback.",
                "claim_type": "observation",
                "kpi_refs": ["aspect.sound.mentions"],
                "evidence_ids": ev_ids,
            },
        ],
    }
    return json.dumps(data)


# ---------------------------------------------------------------------------
# 1. End-to-End Successful Pipeline Run
# ---------------------------------------------------------------------------
def test_pipeline_e2e_successful_run(tmp_path):
    df = pd.read_csv(MINI_REVIEWS_CSV)
    mapping = {
        "review_id": "review_id",
        "review_text": "review_text",
        "rating": "rating",
        "product_id": "product_id",
        "review_date": "review_date",
    }
    config = get_settings().model_copy(update={"cache_dir": str(tmp_path)})
    bcontext = BusinessContext(
        product_name="Aura Pro X",
        category="Audio",
        report_type="executive",
    )
    sentiment_fn = gold_clause_sentiment_fn()

    # Prepare LLM responses: 1 outline response + 10 section responses
    llm_responses = [make_valid_outline_json()] + [
        make_valid_section_json(s) for s in REQUIRED_SECTIONS
    ]
    fake_llm = FakeListChatModel(responses=llm_responses)

    progress_log = []

    def progress_cb(stage: str, fraction: float):
        progress_log.append((stage, fraction))

    result = run_pipeline(
        df=df,
        mapping=mapping,
        config=config,
        business_context=bcontext,
        progress_cb=progress_cb,
        sentiment_fn=sentiment_fn,
        llm=fake_llm,
        lexicon_path=LEXICON_PATH,
    )

    # 1. Output Type and Fields
    assert isinstance(result, PipelineResult)
    assert result.payload is not None
    assert result.outline is not None
    assert result.report is not None
    assert result.verification is not None
    assert result.manifest is not None
    assert result.structural_issues == []

    # 2. Payload assertions
    assert result.payload.dataset_summary.total_rows == 20
    assert result.payload.dataset_summary.accepted_rows == 20
    assert result.payload.business_context.product_name == "Aura Pro X"
    assert result.payload.business_context.report_type == "executive"
    assert len(result.payload.evidence_items) == 23

    # 3. Outline and Report assertions
    assert len(result.outline.sections) == 10
    assert len(result.report.sections) == 10

    # 4. Verification summary
    # 10 sections with 2 claims each = 20 claims
    assert result.verification.total_claims == 20
    assert result.verification.verified == 20
    assert result.verification.flagged == 0

    # 5. Manifest assertions
    assert result.manifest.row_count == 20
    assert result.manifest.column_mapping == mapping
    assert len(result.manifest.dataset_sha256) == 64
    assert result.manifest.prompt_version == PROMPT_VERSION
    assert "pandas" in result.manifest.package_versions

    # 6. Progress callback assertions
    assert len(progress_log) >= 8
    fractions = [p[1] for p in progress_log]
    # Strictly monotonic
    assert fractions == sorted(fractions)
    # Reaches 1.0 at completion
    assert fractions[-1] == 1.00


# ---------------------------------------------------------------------------
# 2. Propagation of Guardrail Flagged Violations
# ---------------------------------------------------------------------------
def test_pipeline_propagates_verification_flags(tmp_path):
    df = pd.read_csv(MINI_REVIEWS_CSV)
    mapping = {
        "review_id": "review_id",
        "review_text": "review_text",
        "rating": "rating",
    }
    config = get_settings().model_copy(update={"cache_dir": str(tmp_path)})
    bcontext = BusinessContext(product_name="Aura Pro X")
    sentiment_fn = gold_clause_sentiment_fn()

    # Outline + 9 valid sections + 1 section containing forbidden causal wording ("because")
    llm_responses = [make_valid_outline_json()]
    for s in REQUIRED_SECTIONS:
        if s == SectionId.NEGATIVE_THEMES:
            # Inject causal phrase into claim
            causal_json = json.dumps({
                "section_id": "negative_themes",
                "title": "Negative Themes",
                "claims": [
                    {
                        "claim_id": "negative_themes-01",
                        "text": "Dissatisfaction rose because battery performance was poor.",
                        "claim_type": "observation",
                        "kpi_refs": ["rating.average"],
                        "evidence_ids": [],
                    }
                ],
            })
            llm_responses.append(causal_json)
        else:
            llm_responses.append(make_valid_section_json(s))

    fake_llm = FakeListChatModel(responses=llm_responses)

    result = run_pipeline(
        df=df,
        mapping=mapping,
        config=config,
        business_context=bcontext,
        sentiment_fn=sentiment_fn,
        llm=fake_llm,
        lexicon_path=LEXICON_PATH,
    )

    # Verification summary must truthfully reflect flagged claims
    assert result.verification.flagged >= 1
    flagged_claims = [c for c in result.verification.checks if c.status == "flagged"]
    assert len(flagged_claims) >= 1
    issue_codes = {issue.code for c in flagged_claims for issue in c.issues}
    assert IssueCode.CAUSAL_LANGUAGE in issue_codes


# ---------------------------------------------------------------------------
# 3. Safe Failure Handling on Empty and Invalid Datasets
# ---------------------------------------------------------------------------
def test_pipeline_empty_dataframe_raises():
    empty_df = pd.DataFrame()
    with pytest.raises(ValueError, match="Input DataFrame is empty"):
        run_pipeline(
            df=empty_df,
            mapping={"review_text": "review_text", "rating": "rating"},
            config=get_settings(),
            business_context=BusinessContext(),
        )


def test_pipeline_missing_mapping_column_raises():
    df = pd.DataFrame([{"text_col": "Great product"}])
    # Mapping missing rating column
    with pytest.raises(ValueError, match="Missing required 'rating' column"):
        run_pipeline(
            df=df,
            mapping={"review_text": "text_col"},
            config=get_settings(),
            business_context=BusinessContext(),
        )


def test_pipeline_zero_valid_records_raises():
    # DataFrame where all ratings are 0 (invalid)
    df = pd.DataFrame([
        {"review_text": "Bad", "rating": 0},
        {"review_text": "Worse", "rating": 0},
    ])
    mapping = {"review_text": "review_text", "rating": "rating"}
    with pytest.raises(ValueError, match="zero valid records"):
        run_pipeline(
            df=df,
            mapping=mapping,
            config=get_settings(),
            business_context=BusinessContext(),
        )


# ---------------------------------------------------------------------------
# 4. Manifest Determinism and Security
# ---------------------------------------------------------------------------
def test_manifest_determinism_and_column_order_invariance():
    df1 = pd.DataFrame({
        "a": [1, 2, None],
        "b": ["x", "y", "z"],
        "c": [3.14, 2.71, 1.0],
    })
    # Same content, different column order
    df2 = pd.DataFrame({
        "c": [3.14, 2.71, 1.0],
        "a": [1, 2, None],
        "b": ["x", "y", "z"],
    })

    hash1 = compute_dataset_hash(df1)
    hash2 = compute_dataset_hash(df2)
    assert hash1 == hash2, "Dataset hash must be column-order invariant"

    # Changed content changes hash
    df3 = df1.copy()
    df3.iloc[0, 0] = 999
    assert compute_dataset_hash(df3) != hash1


def test_manifest_security_no_api_keys_or_raw_text():
    config = get_settings()
    manifest = build_run_manifest(
        dataset_bytes=b"raw review text containing secrets",
        row_count=10,
        column_mapping={"r": "review_text", "s": "rating"},
        config=config,
    )
    manifest_dict = manifest.model_dump(mode="json")
    manifest_json = json.dumps(manifest_dict)

    # Secrets and raw review text must NEVER appear in the manifest
    assert "raw review text" not in manifest_json
    assert "groq_api_key" not in manifest_dict
    assert "google_api_key" not in manifest_dict
    assert "secrets" not in manifest_json


# ---------------------------------------------------------------------------
# 5. Isolation: No Streamlit Imports in Pipeline Modules
# ---------------------------------------------------------------------------
def test_no_streamlit_imports_in_pipeline():
    assert "streamlit" not in sys.modules
    import pipeline.manifest
    import pipeline.orchestrator
    assert "streamlit" not in sys.modules
