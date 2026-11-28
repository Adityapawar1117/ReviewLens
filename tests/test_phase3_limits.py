"""Tests for Phase 3: public-deployment limits, sampling, truncation, privacy consent, and cache TTL."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app import can_generate_report, external_privacy_notice, requires_external_consent
from config.settings import AppSettings, get_settings
from core.contracts import BusinessContext, Sentiment
from ingestion.loader import load_file
from llm.schemas import REQUIRED_SECTIONS, SectionId
from pipeline.cache import get_cached_llm_response, purge_expired_cache, set_cached_llm_response
from pipeline.orchestrator import run_pipeline
from tests.helpers import MINI_REVIEWS_CSV, gold_clause_sentiment_fn

LEXICON_PATH = Path(__file__).resolve().parents[1] / "config" / "aspect_lexicon.yaml"


def _make_outline_json() -> str:
    return json.dumps(
        {
            "sections": [
                {
                    "section_id": s.value,
                    "title": f"Title {s.value}",
                    "purpose": f"Purpose {s.value}",
                    "kpi_refs": ["rating.average", "dataset.accepted_rows"],
                    "aspect_ids": [],
                    "evidence_ids": [],
                }
                for s in REQUIRED_SECTIONS
            ]
        }
    )


def _make_section_json(section_id: SectionId) -> str:
    sec_name = section_id.value
    return json.dumps(
        {
            "section_id": sec_name,
            "title": f"Title {sec_name}",
            "claims": [
                {
                    "claim_id": f"{sec_name}-01",
                    "text": "Average rating was [[kpi:rating.average]] across [[kpi:dataset.accepted_rows]] reviews.",
                    "claim_type": "observation",
                    "kpi_refs": ["rating.average", "dataset.accepted_rows"],
                    "evidence_ids": [],
                }
            ],
        }
    )


def test_deterministic_sampling_after_filter_and_warnings(tmp_path):
    """(P1) Sampling is deterministic (seed 42) and warns in DatasetSummary and Report."""
    rows = [
        {
            "review_id": f"R{i:04d}",
            "review_text": f"Sound quality is great and battery lasts long for review {i}.",
            "rating": 5 if i % 2 == 0 else 2,
        }
        for i in range(15)
    ]
    df = pd.DataFrame(rows)
    mapping = {"review_id": "review_id", "review_text": "review_text", "rating": "rating"}
    cfg = get_settings().model_copy(update={"max_rows": 5, "cache_dir": str(tmp_path), "cache_enabled": False})
    bctx = BusinessContext(product_name="Aura", report_type="executive")

    stub_sentiment = lambda texts: [(Sentiment.POSITIVE, 0.9) for _ in texts]
    res1 = run_pipeline(
        df=df,
        mapping=mapping,
        config=cfg,
        business_context=bctx,
        sentiment_fn=stub_sentiment,
        llm=FakeListChatModel(responses=[_make_outline_json()] + [_make_section_json(s) for s in REQUIRED_SECTIONS]),
        lexicon_path=LEXICON_PATH,
    )
    res2 = run_pipeline(
        df=df,
        mapping=mapping,
        config=cfg,
        business_context=bctx,
        sentiment_fn=stub_sentiment,
        llm=FakeListChatModel(responses=[_make_outline_json()] + [_make_section_json(s) for s in REQUIRED_SECTIONS]),
        lexicon_path=LEXICON_PATH,
    )

    assert res1.payload.dataset_summary.accepted_rows == 5
    assert res1.payload.kpis.get("rating.average").value == res2.payload.kpis.get("rating.average").value
    assert any("Sampled 5 of 15 rows (seed 42)" in w for w in res1.payload.dataset_summary.warnings)
    assert any("Sampled 5 of 15 rows (seed 42)" in w for w in res1.report.warnings)


def test_files_within_limits_produce_identical_kpis(tmp_path):
    """(P1/P2) Files within MAX_ROWS and MAX_REVIEW_CHARS give identical KPIs."""
    df = pd.read_csv(MINI_REVIEWS_CSV)
    mapping = {
        "review_id": "review_id",
        "review_text": "review_text",
        "rating": "rating",
        "product_id": "product_id",
        "review_date": "review_date",
    }
    cfg_new = get_settings().model_copy(update={"max_rows": 3000, "max_review_chars": 2000, "cache_enabled": False})
    cfg_old = get_settings().model_copy(update={"max_rows": 20000, "max_review_chars": 100000, "cache_enabled": False})
    bctx = BusinessContext(product_name="Aura", report_type="executive")

    r_new = run_pipeline(
        df=df,
        mapping=mapping,
        config=cfg_new,
        business_context=bctx,
        sentiment_fn=gold_clause_sentiment_fn(),
        llm=FakeListChatModel(responses=[_make_outline_json()] + [_make_section_json(s) for s in REQUIRED_SECTIONS]),
        lexicon_path=LEXICON_PATH,
    )
    r_old = run_pipeline(
        df=df,
        mapping=mapping,
        config=cfg_old,
        business_context=bctx,
        sentiment_fn=gold_clause_sentiment_fn(),
        llm=FakeListChatModel(responses=[_make_outline_json()] + [_make_section_json(s) for s in REQUIRED_SECTIONS]),
        lexicon_path=LEXICON_PATH,
    )

    assert r_new.payload.kpis.values == r_old.payload.kpis.values


def test_review_truncation_reports_count_and_preserves_denominators(tmp_path):
    """(P2) Truncates long review text for aspect/model input, reports count, preserves rating/row KPIs."""
    long_tail = " battery" * 400
    df = pd.DataFrame(
        [
            {"review_id": "R1", "review_text": "Sound is great." + long_tail, "rating": 5},
            {"review_id": "R2", "review_text": "Good comfort and price.", "rating": 3},
        ]
    )
    mapping = {"review_id": "review_id", "review_text": "review_text", "rating": "rating"}
    cfg = get_settings().model_copy(update={"max_review_chars": 50, "cache_enabled": False})
    bctx = BusinessContext(product_name="Aura", report_type="executive")

    seen_texts = []

    def stub_sentiment(texts):
        seen_texts.extend(texts)
        return [(Sentiment.POSITIVE, 0.9) for _ in texts]

    res = run_pipeline(
        df=df,
        mapping=mapping,
        config=cfg,
        business_context=bctx,
        sentiment_fn=stub_sentiment,
        llm=FakeListChatModel(responses=[_make_outline_json()] + [_make_section_json(s) for s in REQUIRED_SECTIONS]),
        lexicon_path=LEXICON_PATH,
    )

    assert all(len(t) <= 50 for t in seen_texts)

    assert res.payload.kpis.get("dataset.accepted_rows").value == 2
    assert res.payload.kpis.get("rating.average").value == 4.0
    assert any("Truncated 1 review(s) to 50 characters" in w for w in res.payload.dataset_summary.warnings)
    assert any("Truncated 1 review(s) to 50 characters" in w for w in res.report.warnings)


def test_consent_gate_for_cloud_vs_ollama(tmp_path):
    """(P3) Consent checkbox gates Generate Report for groq/gemini, not for ollama; disclosure set."""
    assert requires_external_consent("ollama") is False
    assert can_generate_report("ollama", False) is True

    for prov in ("groq", "gemini"):
        assert requires_external_consent(prov) is True
        assert can_generate_report(prov, False) is False
        assert can_generate_report(prov, True, visitor_api_key="gsk_test_123") is True
        notice = external_privacy_notice(prov)
        assert prov in notice
        assert "names, addresses and order numbers are not" in notice


def test_oversized_upload_rejected_without_full_read():
    """(P4) Oversized uploads are rejected via size/bounded read without reading full stream."""

    class GuardedStream:
        name = "huge.csv"

        def __init__(self):
            self.bytes_requested = []

        def read(self, n=-1):
            self.bytes_requested.append(n)
            if n == -1:
                raise AssertionError("Should not call read(-1) without size limit")
            return b"a" * n

    stream = GuardedStream()
    with pytest.raises(ValueError, match="File size exceeds the maximum limit of 1 MB"):
        load_file(stream, filename="huge.csv", max_mb=1)
    assert stream.bytes_requested == [1024 * 1024 + 1]


def test_cache_ttl_expiration_and_purge(tmp_path):
    """(Extra) Expired cache entries are ignored and purged; fresh entries hit."""
    t0 = datetime(2026, 11, 29, 12, 0, tzinfo=timezone.utc)
    set_cached_llm_response(tmp_path, "key1", '{"ok":true}')

    # Fresh at t0 + 1h
    assert get_cached_llm_response(tmp_path, "key1", ttl_hours=24, now_fn=lambda: t0 + timedelta(hours=1)) == '{"ok":true}'

    # Expired at t0 + 48h -> returns None and unlinks
    assert get_cached_llm_response(tmp_path, "key1", ttl_hours=24, now_fn=lambda: t0 + timedelta(hours=48)) is None
    assert not (tmp_path / "key1.json").exists()

    # purge_expired_cache removes old entries and keeps daily_token_usage.json
    set_cached_llm_response(tmp_path, "key2", '{"ok":true}')
    (tmp_path / "daily_token_usage.json").write_text('{"2026-11-29|groq|m": 100}', encoding="utf-8")
    removed = purge_expired_cache(tmp_path, ttl_hours=24, now_fn=lambda: datetime.now(timezone.utc) + timedelta(hours=30))
    assert removed == 1
    assert (tmp_path / "daily_token_usage.json").exists()


# ---------------------------------------------------------------------------
# Phase 3 Final Patch Regression Tests (P1, P2, P3, P4)
# ---------------------------------------------------------------------------
def test_privacy_notice_shown_on_initial_upload_screen_before_upload(monkeypatch):
    """(P1) External-provider privacy notice appears before any file is uploaded (and not for ollama)."""
    from unittest.mock import MagicMock
    import app

    for provider, expect_notice in [("groq", True), ("ollama", False)]:
        warnings_shown = []
        mock_st = MagicMock()
        mock_st.session_state = {}
        mock_st.file_uploader.return_value = None
        mock_st.button.return_value = False
        mock_st.warning.side_effect = lambda msg, **kw: warnings_shown.append(msg)
        mock_st.sidebar.__enter__ = MagicMock(return_value=None)
        mock_st.sidebar.__exit__ = MagicMock(return_value=False)

        monkeypatch.setattr("config.settings._GLOBAL_SETTINGS", None)
        monkeypatch.setenv("LLM_PROVIDER", provider)
        monkeypatch.setitem(__import__("sys").modules, "streamlit", mock_st)

        app.main()

        if expect_notice:
            assert any("names, addresses and order numbers are not" in w for w in warnings_shown)
        else:
            assert not any("names, addresses and order numbers are not" in w for w in warnings_shown)


def test_hard_row_ceiling_cannot_be_bypassed(monkeypatch):
    """(P2) Explicit max_rows is capped at settings.max_rows * 10."""
    import io

    monkeypatch.setenv("MAX_ROWS", "2")  # hard_limit = 20
    monkeypatch.setattr("config.settings._GLOBAL_SETTINGS", None)

    csv_25 = ("review_id,review_text,rating\n" + "".join(f"R{i},Good sound,{5}\n" for i in range(25))).encode("utf-8")
    csv_15 = ("review_id,review_text,rating\n" + "".join(f"R{i},Good sound,{5}\n" for i in range(15))).encode("utf-8")

    # Explicit max_rows=100000 is capped at hard_limit=20, so 25 rows is rejected
    with pytest.raises(ValueError, match="exceeds the maximum limit of 20 rows"):
        load_file(io.BytesIO(csv_25), filename="big.csv", max_rows=100000)

    # Explicit max_rows=1000 allows 15 rows (below hard_limit=20)
    df_ok = load_file(io.BytesIO(csv_15), filename="ok.csv", max_rows=1000)
    assert len(df_ok) == 15


def test_cache_enabled_false_ignores_existing_and_writes_no_new_entries(tmp_path):
    """(P3) With cache_enabled=False, prepopulated cache entries are ignored, LLM is invoked, and no cache is written."""
    df = pd.read_csv(MINI_REVIEWS_CSV)
    mapping = {
        "review_id": "review_id",
        "review_text": "review_text",
        "rating": "rating",
        "product_id": "product_id",
        "review_date": "review_date",
    }
    bctx = BusinessContext(product_name="Aura", report_type="executive")

    # 1. Prepopulate cache via a cache_enabled=True run
    cfg_on = get_settings().model_copy(update={"cache_dir": str(tmp_path), "cache_enabled": True})
    run_pipeline(
        df=df,
        mapping=mapping,
        config=cfg_on,
        business_context=bctx,
        sentiment_fn=gold_clause_sentiment_fn(),
        llm=FakeListChatModel(responses=[_make_outline_json()] + [_make_section_json(s) for s in REQUIRED_SECTIONS]),
        lexicon_path=LEXICON_PATH,
    )
    cached_files = sorted(tmp_path.glob("*.json"))
    assert len(cached_files) == 11  # 1 outline + 10 sections
    snapshot_before = {p.name: p.read_text(encoding="utf-8") for p in cached_files}

    # 2. Mutate one cached section title to a sentinel so we detect if cache is read
    for p in cached_files:
        raw = p.read_text(encoding="utf-8")
        if '"executive_summary"' in raw and '"claims"' in raw:
            p.write_text(raw.replace("Title executive_summary", "CACHED_SENTINEL_TITLE"), encoding="utf-8")
            snapshot_before[p.name] = p.read_text(encoding="utf-8")

    # 3. Run with cache_enabled=False and a counting FakeListChatModel
    invoke_count = 0

    class CountingFakeModel(FakeListChatModel):
        def _generate(self, *args, **kwargs):
            nonlocal invoke_count
            invoke_count += 1
            return super()._generate(*args, **kwargs)

    cfg_off = get_settings().model_copy(update={"cache_dir": str(tmp_path), "cache_enabled": False})
    fresh_llm = CountingFakeModel(
        responses=[_make_outline_json()] + [_make_section_json(s) for s in REQUIRED_SECTIONS]
    )
    res_off = run_pipeline(
        df=df,
        mapping=mapping,
        config=cfg_off,
        business_context=bctx,
        sentiment_fn=gold_clause_sentiment_fn(),
        llm=fresh_llm,
        lexicon_path=LEXICON_PATH,
    )

    assert invoke_count == 11
    exec_sec = next(s for s in res_off.report.sections if s.section_id == SectionId.EXECUTIVE_SUMMARY)
    assert exec_sec.title == "Title executive_summary"
    assert [p.name for p in sorted(tmp_path.glob("*.json"))] == list(snapshot_before.keys())
    for p in tmp_path.glob("*.json"):
        assert p.read_text(encoding="utf-8") == snapshot_before[p.name]


def test_exports_include_warnings_and_disclosure_when_methodology_missing(tmp_path):
    """(P4) Sampling, truncation, and llm_disclosure appear in MD, PDF, and DOCX even if Methodology is absent."""
    import io
    import sys

    try:
        import docx
        from analytics.aspects import analyze_aspects
        from analytics.kpi_builder import build_kpi_store
        from analytics.priority import calculate_priority_matrix
        from aggregation.evidence_builder import build_evidence_payload
        from llm.prompts import PROMPT_VERSION
        from llm.schemas import Claim, ClaimCheck, ClaimType, Report, ReportSection, VerificationSummary
        from reporting.docx import generate_docx_report
        from reporting.markdown import generate_markdown_report
        from reporting.pdf import build_pdf_story
        from tests.helpers import mini_records

        records = mini_records()
        stats, mentions = analyze_aspects(records, LEXICON_PATH, gold_clause_sentiment_fn(), min_mentions=5, min_share=0.01)
        aspects = calculate_priority_matrix(stats, accepted_count=len(records), threshold_pct=25.0)
        kpi_store = build_kpi_store(records, aspects, min_support_count=5)
        payload = build_evidence_payload(
            records=records,
            aspects=aspects,
            mentions=mentions,
            kpi_store=kpi_store,
            dataset_counts={"total_rows": 20, "accepted_rows": 20, "excluded_rows": 0, "duplicate_rows": 0, "invalid_by_reason": {}, "language_counts": {"en": 20}, "pii_redactions": {}},
            business_context=BusinessContext(product_name="Aura", report_type="executive"),
            settings=get_settings(),
        )
        payload.method_notes.llm_disclosure = "Report generated using groq (llama-3.3-70b-versatile)."

        sections = [
            ReportSection(
                section_id=s,
                title=s.value,
                claims=[
                    Claim(
                        claim_id=f"{s.value}-01",
                        text="Rating was [[kpi:rating.average]].",
                        claim_type=ClaimType.OBSERVATION,
                        kpi_refs=["rating.average"],
                    )
                ],
            )
            for s in REQUIRED_SECTIONS
            if s != SectionId.METHODOLOGY
        ]
        report = Report(
            sections=sections,
            prompt_version=PROMPT_VERSION,
            llm_model="llama-3.3-70b-versatile",
            warnings=[
                "Sampled 5 of 15 rows (seed 42); results describe the sample.",
                "Truncated 2 review(s) to 2000 characters for aspect/model input.",
            ],
        )
        verif = VerificationSummary(
            total_claims=len(sections),
            verified=len(sections),
            flagged=0,
            checks=[ClaimCheck(claim_id=f"{s.section_id.value}-01", status="verified") for s in sections],
        )

        md = generate_markdown_report(report, kpi_store, payload, verif)
        assert "Sampled 5 of 15 rows (seed 42)" in md
        assert "Truncated 2 review(s)" in md
        assert "Report generated using groq" in md

        story = build_pdf_story(report, kpi_store, payload, verif)
        pdf_text = "\n".join(getattr(f, "text", "") for f in story)
        assert "Sampled 5 of 15 rows (seed 42)" in pdf_text
        assert "Truncated 2 review(s)" in pdf_text
        assert "Report generated using groq" in pdf_text

        doc = docx.Document(io.BytesIO(generate_docx_report(report, kpi_store, payload, verif)))
        docx_text = "\n".join(p.text for p in doc.paragraphs)
        assert "Sampled 5 of 15 rows (seed 42)" in docx_text
        assert "Truncated 2 review(s)" in docx_text
        assert "Report generated using groq" in docx_text
    finally:
        for pkg in ["reportlab", "docx", "matplotlib"]:
            for k in list(sys.modules.keys()):
                if k == pkg or k.startswith(pkg + "."):
                    sys.modules.pop(k, None)

