"""Tests for Phase 9: Streamlit UI components, evidence viewer, priority matrix, and preview."""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import List
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from aggregation.evidence_builder import build_evidence_payload
from analytics.aspects import analyze_aspects
from analytics.kpi_builder import build_kpi_store
from analytics.priority import calculate_priority_matrix, priority_note
from app import (
    CUSTOM_CSS,
    handle_pipeline_error,
    init_session_state,
    invalidate_results,
    sanitize_error_message,
)
from config.settings import get_settings
from core.contracts import AspectStat, BusinessContext, EvidenceItem, EvidencePayload, KPIStore, KPIValue, Quadrant, Sentiment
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
from reporting.evidence_viewer import render_claim_evidence, render_verification_header
from reporting.preview import generate_simple_markdown, render_report_preview
from reporting.priority_chart import MANDATORY_FOOTNOTE, create_priority_chart, render_priority_section, render_priority_table
from tests.helpers import gold_clause_sentiment_fn, mini_records

LEXICON_PATH = Path(__file__).resolve().parents[1] / "config" / "aspect_lexicon.yaml"


@pytest.fixture
def ui_payload() -> EvidencePayload:
    """Construct EvidencePayload from mini fixture for UI tests."""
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
        business_context=BusinessContext(product_name="Aura X1", category="Audio", report_type="executive"),
        settings=settings,
        max_items=150,
    )


# ---------------------------------------------------------------------------
# 1. Feature F1: Claim-to-Evidence Viewer Tests
# ---------------------------------------------------------------------------
def test_evidence_viewer_header(monkeypatch):
    mock_markdown = MagicMock()
    monkeypatch.setattr("streamlit.markdown", mock_markdown)
    monkeypatch.setattr("streamlit.columns", lambda spec: [MagicMock(), MagicMock(), MagicMock()])

    summary = VerificationSummary(
        total_claims=10,
        verified=8,
        flagged=2,
        checks=[
            ClaimCheck(claim_id=f"c-{i}", status="verified" if i < 8 else "flagged")
            for i in range(10)
        ],
    )
    structural_issues = [GuardrailIssue(code=IssueCode.SECTION_MISSING, message="Section recommendations missing")]

    render_verification_header(summary, structural_issues=structural_issues)

    # Verify that header card received "8 of 10 claims verified"
    rendered_html = "".join(call[0][0] for call in mock_markdown.call_args_list if call[0])
    assert "8 of 10 claims verified" in rendered_html
    assert "2 Flagged Claims" in rendered_html
    assert "1 Structural Issue(s)" in rendered_html


def test_evidence_viewer_claim_card_rendering(monkeypatch, ui_payload):
    mock_markdown = MagicMock()
    mock_expander = MagicMock()
    monkeypatch.setattr("streamlit.markdown", mock_markdown)
    monkeypatch.setattr("streamlit.expander", mock_expander)
    monkeypatch.setattr("streamlit.columns", lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))])

    sound_ev = next(e.evidence_id for e in ui_payload.evidence_items if e.aspect_id == "sound")

    # 1. Verified Claim
    verified_claim = Claim(
        claim_id="positive_themes-01",
        text="Sound quality is [[kpi:aspect.sound.mention_pct]] with high satisfaction.",
        claim_type=ClaimType.OBSERVATION,
        kpi_refs=["aspect.sound.mention_pct"],
        evidence_ids=[sound_ev],
    )
    v_check = ClaimCheck(claim_id="positive_themes-01", status="verified", issues=[])

    render_claim_evidence(verified_claim, ui_payload, ui_payload.kpis, claim_check=v_check)

    v_html = "".join(call[0][0] for call in mock_markdown.call_args_list if call[0])
    assert "Verified" in v_html
    assert "positive_themes-01" in v_html

    # 2. Flagged Claim with issues
    mock_markdown.reset_mock()
    flagged_claim = Claim(
        claim_id="negative_themes-01",
        text="Issues occurred because the battery died.",
        claim_type=ClaimType.INTERPRETATION,
        kpi_refs=["rating.average"],
    )
    f_check = ClaimCheck(
        claim_id="negative_themes-01",
        status="flagged",
        issues=[
            GuardrailIssue(code=IssueCode.CAUSAL_LANGUAGE, message="Forbidden causal phrasing detected: 'because'")
        ],
    )

    render_claim_evidence(flagged_claim, ui_payload, ui_payload.kpis, claim_check=f_check)
    f_html = "".join(call[0][0] for call in mock_markdown.call_args_list if call[0])
    assert "Flagged" in f_html
    assert "causal_language" in f_html
    assert "Forbidden causal phrasing" in f_html


def test_evidence_viewer_html_escaping_and_security(monkeypatch, ui_payload):
    mock_markdown = MagicMock()
    monkeypatch.setattr("streamlit.markdown", mock_markdown)
    monkeypatch.setattr("streamlit.expander", MagicMock())
    monkeypatch.setattr("streamlit.columns", lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))])

    # Inject snippet with dangerous HTML characters into payload
    evil_snippet = '<script>alert("xss")</script> & "quotes"'
    evil_item = EvidenceItem(
        evidence_id="EV0099",
        review_id="R_EVIL",
        aspect_id="sound",
        polarity=Sentiment.POSITIVE,
        rating=5.0,
        snippet=evil_snippet,
    )
    payload_with_evil = ui_payload.model_copy(update={"evidence_items": ui_payload.evidence_items + [evil_item]})

    claim = Claim(
        claim_id="positive_themes-01",
        text="Sound feedback was positive.",
        claim_type=ClaimType.OBSERVATION,
        evidence_ids=["EV0099"],
    )

    render_claim_evidence(claim, payload_with_evil, payload_with_evil.kpis)
    rendered_text = "".join(call[0][0] for call in mock_markdown.call_args_list if call[0])

    # Raw script tag must NOT be present unescaped
    assert "<script>" not in rendered_text
    assert "&lt;script&gt;" in rendered_text
    assert "&quot;quotes&quot;" in rendered_text or '"quotes"' in rendered_text


def test_evidence_viewer_unresolved_references(monkeypatch, ui_payload):
    mock_markdown = MagicMock()
    monkeypatch.setattr("streamlit.markdown", mock_markdown)
    monkeypatch.setattr("streamlit.expander", MagicMock())
    monkeypatch.setattr("streamlit.columns", lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))])

    claim_with_bad_refs = Claim(
        claim_id="risks-01",
        text="Observation with unresolvable citations.",
        claim_type=ClaimType.OBSERVATION,
        kpi_refs=["unknown.metric.key"],
        evidence_ids=["EV9999"],
    )

    render_claim_evidence(claim_with_bad_refs, ui_payload, ui_payload.kpis)
    rendered = "".join(call[0][0] for call in mock_markdown.call_args_list if call[0])
    assert "Unknown KPI Key" in rendered
    assert "unknown.metric.key" in rendered
    assert "Unresolved Evidence ID" in rendered
    assert "EV9999" in rendered


# ---------------------------------------------------------------------------
# 2. Feature F3: Aspect Priority Matrix Tests
# ---------------------------------------------------------------------------
def test_priority_chart_creation(ui_payload):
    # Has sound, battery, comfort, delivery, price (delivery is low support)
    fig = create_priority_chart(ui_payload.aspects, interactive=True, negative_threshold=25.0)
    assert fig is not None

    trace_names = [t.name for t in fig.data]
    # Check that quadrants and low support are present
    assert any("Low Support" in name for name in trace_names)

    # Check low support marker styling (diamond and grey border)
    low_sup_trace = next(t for t in fig.data if "Low Support" in t.name)
    assert low_sup_trace.marker.symbol == "diamond"
    assert low_sup_trace.marker.color == "#303036"


def test_priority_chart_empty_aspects():
    fig = create_priority_chart([])
    assert fig is not None
    assert len(fig.data) == 0


def test_priority_table_and_mandatory_footnote(monkeypatch, ui_payload):
    mock_df = MagicMock()
    mock_markdown = MagicMock()
    mock_plotly = MagicMock()
    monkeypatch.setattr("streamlit.dataframe", mock_df)
    monkeypatch.setattr("streamlit.markdown", mock_markdown)
    monkeypatch.setattr("streamlit.plotly_chart", mock_plotly)

    render_priority_section(ui_payload.aspects)

    # 1. Exact mandatory footnote assertion
    assert MANDATORY_FOOTNOTE == "Rating impact reflects association, not causation."
    rendered_text = "".join(call[0][0] for call in mock_markdown.call_args_list if call[0])
    assert MANDATORY_FOOTNOTE in rendered_text

    # 2. DataFrame table called with expected columns
    assert mock_df.called
    df_arg = mock_df.call_args[0][0]
    assert isinstance(df_arg, pd.DataFrame)
    expected_cols = {"Aspect", "Mentions", "Mention %", "Positive %", "Negative %", "Priority %", "Quadrant", "Low Support", "Rating Impact"}
    assert expected_cols.issubset(set(df_arg.columns))


def test_priority_chart_configured_threshold(ui_payload):
    # Default uses get_settings().priority_negative_pct_threshold (25.0)
    fig_default = create_priority_chart(ui_payload.aspects)
    h_shapes_default = [s for s in fig_default.layout.shapes if s.y0 is not None and s.y0 == s.y1]
    assert len(h_shapes_default) == 1
    assert h_shapes_default[0].y0 == get_settings().priority_negative_pct_threshold

    # Custom threshold overrides default faithfully without hardcoding
    fig_custom = create_priority_chart(ui_payload.aspects, negative_threshold=35.0)
    h_shapes_custom = [s for s in fig_custom.layout.shapes if s.y0 is not None and s.y0 == s.y1]
    assert len(h_shapes_custom) == 1
    assert h_shapes_custom[0].y0 == 35.0


def test_priority_chart_even_sized_median():
    # 4 eligible aspects with mention_pct: 10, 20, 30, 40 -> median is (20 + 30)/2 = 25.0
    aspects = [
        AspectStat(
            aspect_id="a1", label="A1", mentions=10, positive=5, neutral=3, negative=2,
            mention_pct=10.0, positive_pct=50.0, neutral_pct=30.0, negative_pct=20.0,
            priority_pct=2.0, low_support=False,
        ),
        AspectStat(
            aspect_id="a2", label="A2", mentions=20, positive=10, neutral=4, negative=6,
            mention_pct=20.0, positive_pct=50.0, neutral_pct=20.0, negative_pct=30.0,
            priority_pct=6.0, low_support=False,
        ),
        AspectStat(
            aspect_id="a3", label="A3", mentions=30, positive=15, neutral=5, negative=10,
            mention_pct=30.0, positive_pct=50.0, neutral_pct=16.67, negative_pct=33.33,
            priority_pct=10.0, low_support=False,
        ),
        AspectStat(
            aspect_id="a4", label="A4", mentions=40, positive=30, neutral=6, negative=4,
            mention_pct=40.0, positive_pct=75.0, neutral_pct=15.0, negative_pct=10.0,
            priority_pct=4.0, low_support=False,
        ),
    ]
    calculate_priority_matrix(aspects, accepted_count=100, threshold_pct=25.0)

    fig = create_priority_chart(aspects)
    # Check vertical line placed at even median = 25.0
    v_shapes = [s for s in fig.layout.shapes if s.x0 is not None and s.x0 == s.x1]
    assert len(v_shapes) == 1
    assert v_shapes[0].x0 == 25.0

    # Ensure traces strictly match backend-assigned quadrants
    names = {t.name for t in fig.data}
    assert names == {"Low Priority", "Monitor", "Fix First", "Protect Strength"}


def test_priority_chart_all_equal_values():
    # All eligible aspects have the exact same mention_pct -> all are high frequency
    aspects = [
        AspectStat(
            aspect_id="a1", label="A1", mentions=10, positive=5, neutral=2, negative=3,
            mention_pct=20.0, positive_pct=50.0, neutral_pct=20.0, negative_pct=30.0,
            priority_pct=3.0, low_support=False,
        ),
        AspectStat(
            aspect_id="a2", label="A2", mentions=10, positive=8, neutral=1, negative=1,
            mention_pct=20.0, positive_pct=80.0, neutral_pct=10.0, negative_pct=10.0,
            priority_pct=1.0, low_support=False,
        ),
    ]
    calculate_priority_matrix(aspects, accepted_count=50, threshold_pct=25.0)

    fig = create_priority_chart(aspects)
    v_shapes = [s for s in fig.layout.shapes if s.x0 is not None and s.x0 == s.x1]
    assert len(v_shapes) == 1
    assert v_shapes[0].x0 == 20.0

    # Backend sets a1 to FIX_FIRST and a2 to PROTECT_STRENGTH
    names = {t.name for t in fig.data}
    assert names == {"Fix First", "Protect Strength"}


def test_priority_chart_fewer_than_two_eligible_aspects(monkeypatch):
    # 1 eligible aspect, 1 low-support aspect
    aspects = [
        AspectStat(
            aspect_id="a1", label="A1", mentions=2, positive=1, neutral=0, negative=1,
            mention_pct=10.0, positive_pct=50.0, neutral_pct=0.0, negative_pct=50.0,
            priority_pct=5.0, low_support=True,
        ),
        AspectStat(
            aspect_id="a2", label="A2", mentions=20, positive=10, neutral=5, negative=5,
            mention_pct=50.0, positive_pct=50.0, neutral_pct=25.0, negative_pct=25.0,
            priority_pct=10.0, low_support=False,
        ),
    ]
    calculate_priority_matrix(aspects, accepted_count=20, threshold_pct=25.0)
    assert aspects[0].quadrant is None
    assert aspects[1].quadrant is None

    # Chart must NOT invent quadrant lines or quadrant labels
    fig = create_priority_chart(aspects)
    assert len(fig.layout.shapes) == 0  # No quadrant lines
    trace_names = [t.name for t in fig.data]
    assert "Fix First" not in trace_names
    assert "Monitor" not in trace_names
    assert "Protect Strength" not in trace_names
    assert "Low Priority" not in trace_names
    assert "Aspects" in trace_names
    assert "Low Support" in trace_names

    # Section must display explanatory note and table with "Unassigned"
    mock_df = MagicMock()
    mock_markdown = MagicMock()
    mock_plotly = MagicMock()
    mock_info = MagicMock()
    monkeypatch.setattr("streamlit.dataframe", mock_df)
    monkeypatch.setattr("streamlit.markdown", mock_markdown)
    monkeypatch.setattr("streamlit.plotly_chart", mock_plotly)
    monkeypatch.setattr("streamlit.info", mock_info)

    render_priority_section(aspects)

    # Explanatory note was displayed
    assert mock_info.called
    info_msg = mock_info.call_args[0][0]
    assert "Fewer than two eligible aspects" in info_msg

    # Table contains "Unassigned" for the eligible aspect (not mislabeled as "Low Support")
    assert mock_df.called
    df_arg = mock_df.call_args[0][0]
    row_a2 = df_arg[df_arg["Aspect"] == "A2"].iloc[0]
    assert row_a2["Quadrant"] == "Unassigned"
    assert row_a2["Low Support"] == "No"

    row_a1 = df_arg[df_arg["Aspect"] == "A1"].iloc[0]
    assert row_a1["Quadrant"] == "Low Support"
    assert row_a1["Low Support"] == "Yes"


# ---------------------------------------------------------------------------
# 3. Report Preview & Markdown Export Tests
# ---------------------------------------------------------------------------
def test_generate_simple_markdown(ui_payload):
    sections = [
        ReportSection(
            section_id=SectionId.EXECUTIVE_SUMMARY,
            title="Executive Summary",
            claims=[
                Claim(
                    claim_id="executive_summary-01",
                    text="The dataset average rating was [[kpi:rating.average]] stars.",
                    claim_type=ClaimType.OBSERVATION,
                    kpi_refs=["rating.average"],
                )
            ],
        )
    ]
    report = Report(sections=sections, prompt_version="2026-10-v1", llm_model="test-llm")
    summary = VerificationSummary(total_claims=1, verified=1, flagged=0, checks=[ClaimCheck(claim_id="executive_summary-01", status="verified")])

    md = generate_simple_markdown(report, ui_payload.kpis, summary)
    assert "# Customer Review Analysis Report" in md
    assert "## Executive Summary" in md
    # Placeholder replaced with verified display value
    assert "[[kpi:rating.average]]" not in md
    assert "3.50 stars" in md


def test_render_report_preview_calls_evidence_and_substitutes(monkeypatch, ui_payload):
    mock_markdown = MagicMock()
    monkeypatch.setattr("streamlit.markdown", mock_markdown)
    monkeypatch.setattr("streamlit.columns", lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))])
    monkeypatch.setattr("streamlit.expander", MagicMock())
    monkeypatch.setattr("streamlit.download_button", MagicMock())
    monkeypatch.setattr("streamlit.button", MagicMock())

    sections = [
        ReportSection(
            section_id=SectionId.RATING_ANALYSIS,
            title="Rating Analysis",
            claims=[
                Claim(
                    claim_id="rating_analysis-01",
                    text="Rating is [[kpi:rating.average]] stars.",
                    claim_type=ClaimType.OBSERVATION,
                    kpi_refs=["rating.average"],
                )
            ],
        )
    ]
    report = Report(sections=sections, prompt_version="2026-10-v1", llm_model="test-llm")
    summary = VerificationSummary(total_claims=1, verified=1, flagged=0, checks=[ClaimCheck(claim_id="rating_analysis-01", status="verified")])

    render_report_preview(report, ui_payload.kpis, ui_payload, summary)

    rendered_text = "".join(call[0][0] for call in mock_markdown.call_args_list if call[0])
    assert "Rating Analysis" in rendered_text
    assert "3.50 stars" in rendered_text
    assert "[[kpi:rating.average]]" not in rendered_text


# ---------------------------------------------------------------------------
# 4. App Session State and Theme CSS Tests
# ---------------------------------------------------------------------------
def test_app_session_state_and_invalidation(monkeypatch):
    mock_state = {}
    monkeypatch.setattr("streamlit.session_state", mock_state)

    init_session_state()
    assert "df_raw" in mock_state
    assert "dataset_signature" in mock_state
    assert "pipeline_result" in mock_state
    assert "run_error" in mock_state
    assert "run_exception" in mock_state

    # Set mock result
    mock_state["pipeline_result"] = "dummy_result"
    mock_state["run_error"] = "dummy_error"
    mock_state["run_exception"] = ValueError("dummy_exception")

    # Invalidate results clears them
    invalidate_results()
    assert mock_state["pipeline_result"] is None
    assert mock_state["run_error"] is None
    assert mock_state["run_exception"] is None


def test_app_custom_css_red_and_black_palette():
    # Verify exact required red and black colors in CUSTOM_CSS
    assert "#0B0B0D" in CUSTOM_CSS  # Main canvas background
    assert "#141416" in CUSTOM_CSS  # Panels / secondary
    assert "#19191C" in CUSTOM_CSS  # Card background
    assert "#E53935" in CUSTOM_CSS  # Primary accent red
    assert "#FF4D4D" in CUSTOM_CSS  # Brighter red hover
    assert "#F5F5F5" in CUSTOM_CSS  # Primary text
    assert "#A1A1AA" in CUSTOM_CSS  # Secondary text
    assert "#303036" in CUSTOM_CSS  # Borders and dividers


def test_app_module_level_logger_defined():
    """Verify app.py defines proper module-level logger using standard logging."""
    import logging
    import app

    assert hasattr(app, "logger")
    assert isinstance(app.logger, logging.Logger)
    assert app.logger.name == "app"


def test_sanitize_error_message_redaction():
    """Verify sanitize_error_message strips API keys, secrets, and raw review text."""
    from config.settings import AppSettings

    cfg = AppSettings(
        groq_api_key="gsk_1234567890abcdef1234567890abcdef",
        google_api_key="AIzaSyA1234567890abcdef1234567890abc",
    )

    # 1. Configured keys
    err1 = ValueError("Connection to Groq failed with key gsk_1234567890abcdef1234567890abcdef")
    safe1 = sanitize_error_message(err1, cfg)
    assert "gsk_1234567890abcdef1234567890abcdef" not in safe1
    assert "[REDACTED_API_KEY]" in safe1

    # 2. Known regex key patterns & Bearer tokens
    err2 = RuntimeError("Auth failed: Bearer secret_token_value_12345 and password='super_secret_password_123'")
    safe2 = sanitize_error_message(err2, cfg)
    assert "secret_token_value_12345" not in safe2
    assert "super_secret_password_123" not in safe2

    # 3. Raw review text dump redaction & truncation
    raw_text = "This product broke within 2 hours of unboxing and customer support was completely unreachable!"
    err3 = ValueError(f"Failed parsing row with review_text='{raw_text}'")
    safe3 = sanitize_error_message(err3, cfg)
    assert raw_text not in safe3
    assert "[REDACTED_REVIEW_TEXT]" in safe3

    # 4. Long dump truncation
    long_msg = "X" * 6000
    safe4 = sanitize_error_message(Exception(long_msg), cfg)
    assert len(safe4) < 5100
    assert "... [truncated]" in safe4


def test_handle_pipeline_error_behavior(monkeypatch):
    """Verify handle_pipeline_error logs safely, saves state, and never raises secondary errors."""
    import app

    mock_state = {}
    monkeypatch.setattr("streamlit.session_state", mock_state)

    mock_logger = MagicMock()
    monkeypatch.setattr(app, "logger", mock_logger)

    mock_status = MagicMock()

    test_exc = ImportError("Package 'langchain-ollama' is required for the ollama provider. Install it with: pip install langchain-ollama")

    handle_pipeline_error(test_exc, config=None, status_container=mock_status)

    # Verify logging occurred without secondary crash
    mock_logger.error.assert_called_once()
    log_args = mock_logger.error.call_args[0]
    assert "Pipeline run failed:" in log_args[0]
    assert "ImportError" in log_args[1]
    assert "Package 'langchain-ollama' is required" in log_args[1]

    # Verify session state preserves original exception and user-friendly error
    assert mock_state["run_exception"] is test_exc
    assert "ImportError: Package 'langchain-ollama' is required" in mock_state["run_error"]

    # Verify status container updated with error
    mock_status.update.assert_called_once_with(
        label="Pipeline failed: ImportError",
        state="error",
        expanded=True,
    )

    # Verify failsafe: if status_container.update raises an exception, handle_pipeline_error does NOT re-raise
    mock_status_broken = MagicMock()
    mock_status_broken.update.side_effect = RuntimeError("Status container widget destroyed")

    # This call must not raise any exception
    handle_pipeline_error(ValueError("Second failure"), config=None, status_container=mock_status_broken)

