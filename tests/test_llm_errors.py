"""Unit tests for Phase 1 LLM error classification, network retries, call budget, inter-call delay, and partial results."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List
from unittest.mock import MagicMock

import httpx
import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from aggregation.evidence_builder import build_evidence_payload
from analytics.aspects import analyze_aspects
from analytics.kpi_builder import build_kpi_store
from analytics.priority import calculate_priority_matrix
from config.settings import AppSettings, get_settings
from core.contracts import BusinessContext, EvidencePayload
from llm.errors import (
    CallBudgetTracker,
    LLMAuthError,
    LLMCallBudgetExceeded,
    LLMInvalidModelError,
    LLMOutputError,
    LLMRateLimitError,
    LLMServerError,
    LLMTimeoutError,
    classify_exception,
    estimate_prompt_tokens,
)
from llm.outline_generator import generate_outline
from llm.report_generator import generate_full_report, generate_section
from llm.schemas import REQUIRED_SECTIONS, OutlineSection, ReportOutline, SectionId
from pipeline.orchestrator import run_pipeline
from tests.helpers import MINI_REVIEWS_CSV, gold_clause_sentiment_fn, mini_records

LEXICON_PATH = Path(__file__).resolve().parents[1] / "config" / "aspect_lexicon.yaml"


@pytest.fixture
def sample_payload() -> EvidencePayload:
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
    return build_evidence_payload(
        records=records,
        aspects=aspects,
        mentions=mentions,
        kpi_store=kpi_store,
        dataset_counts=dataset_counts,
        business_context=BusinessContext(product_name="Aura X1", report_type="executive"),
        settings=get_settings(),
        max_items=150,
    )


def _make_outline_obj(payload: EvidencePayload) -> ReportOutline:
    sound_ev = next(a.example_evidence_ids for a in payload.aspects if a.aspect_id == "sound")
    return ReportOutline(
        sections=[
            OutlineSection(
                section_id=s,
                title=f"Title {s.value}",
                purpose=f"Purpose {s.value}",
                kpi_refs=["rating.average", "aspect.sound.mentions"],
                aspect_ids=["sound"] if s in (SectionId.POSITIVE_THEMES, SectionId.ASPECT_PRIORITY) else [],
                evidence_ids=sound_ev[:1] if s == SectionId.POSITIVE_THEMES else [],
            )
            for s in REQUIRED_SECTIONS
        ]
    )


def _make_valid_section_json(section_id: SectionId) -> str:
    sec_name = section_id.value
    return json.dumps(
        {
            "section_id": sec_name,
            "title": f"Title {sec_name}",
            "claims": [
                {
                    "claim_id": f"{sec_name}-01",
                    "text": "Average rating was [[kpi:rating.average]] stars.",
                    "claim_type": "observation",
                    "kpi_refs": ["rating.average"],
                    "evidence_ids": [],
                }
            ],
        }
    )


class _FakeHTTPExc(Exception):
    def __init__(self, message: str, status_code: int | None = None, headers: dict | None = None):
        super().__init__(message)
        self.status_code = status_code
        if headers is not None:
            resp = MagicMock()
            resp.status_code = status_code
            resp.headers = headers
            self.response = resp


# ---------------------------------------------------------------------------
# G1: Settings & Config Wiring
# ---------------------------------------------------------------------------
def test_settings_removed_temperature_and_defaults():
    s_ollama = AppSettings(llm_provider="ollama")
    assert not hasattr(s_ollama, "llm_temperature")
    assert s_ollama.effective_inter_call_delay() == 0.0
    assert s_ollama.llm_max_calls_per_report == 40

    s_groq = AppSettings(llm_provider="groq")
    assert s_groq.effective_inter_call_delay() == 2.0

    s_gemini = AppSettings(llm_provider="gemini", llm_inter_call_delay_seconds=0.5)
    assert s_gemini.effective_inter_call_delay() == 0.5


# ---------------------------------------------------------------------------
# G2 & G3: Error Classification
# ---------------------------------------------------------------------------
def test_classify_exception_all_shapes():
    # 429 with Retry-After header
    e429 = _FakeHTTPExc("Too many requests", status_code=429, headers={"Retry-After": "12"})
    c429 = classify_exception(e429, provider="groq")
    assert isinstance(c429, LLMRateLimitError)
    assert c429.retry_after == 12.0

    # 429 Gemini ResourceExhausted message
    c_gem_429 = classify_exception(Exception("429 RESOURCE_EXHAUSTED: retry in 7.5s"), provider="gemini")
    assert isinstance(c_gem_429, LLMRateLimitError)
    assert c_gem_429.retry_after == 7.5

    # 5xx
    assert isinstance(classify_exception(_FakeHTTPExc("bad gateway", status_code=502), provider="groq"), LLMServerError)

    # 401/403 Auth fail-fast
    c_auth = classify_exception(_FakeHTTPExc("invalid api key gsk_secret", status_code=401), provider="groq")
    assert isinstance(c_auth, LLMAuthError)
    assert "groq" in str(c_auth).lower()
    assert "GROQ_API_KEY" in str(c_auth)
    assert "gsk_secret" not in str(c_auth)

    # 404 / 400 invalid model fail-fast
    c_model = classify_exception(_FakeHTTPExc("model 'bad-model' not found", status_code=404), provider="ollama")
    assert isinstance(c_model, LLMInvalidModelError)
    assert "OLLAMA_MODEL" in str(c_model)

    # Timeouts
    assert isinstance(classify_exception(httpx.ReadTimeout("timed out"), provider="gemini"), LLMTimeoutError)
    assert isinstance(classify_exception(TimeoutError("deadline exceeded"), provider="groq"), LLMTimeoutError)

    # ConnectionError preserved
    assert isinstance(classify_exception(httpx.ConnectError("refused"), provider="ollama"), ConnectionError)

    # JSONDecodeError -> LLMOutputError
    assert isinstance(classify_exception(json.JSONDecodeError("bad", "x", 0)), LLMOutputError)


# ---------------------------------------------------------------------------
# G2 & G3 & G6: Network Retries, Fail-Fast, and Progress Messages
# ---------------------------------------------------------------------------
def test_network_retry_with_backoff_and_retry_after(sample_payload):
    sec_spec = OutlineSection(section_id=SectionId.EXECUTIVE_SUMMARY, title="Exec", purpose="Summary")
    valid_json = _make_valid_section_json(SectionId.EXECUTIVE_SUMMARY)

    calls = 0

    class FlakyChatModel(FakeListChatModel):
        def _generate(self, *args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise _FakeHTTPExc("Rate limit", status_code=429, headers={"Retry-After": "9"})
            if calls == 2:
                raise httpx.ReadTimeout("read timeout")
            return super()._generate(*args, **kwargs)

    llm = FlakyChatModel(responses=[valid_json])
    sleeps: List[float] = []
    progress_msgs: List[str] = []

    sec = generate_section(
        sec_spec,
        sample_payload,
        llm,
        max_retries=2,
        progress_cb=lambda msg, frac: progress_msgs.append(msg),
        sleep_fn=sleeps.append,
    )
    assert sec.section_id == SectionId.EXECUTIVE_SUMMARY
    assert calls == 3
    assert len(sleeps) == 2
    assert sleeps[0] >= 9.0 and sleeps[0] <= 60.0
    assert any("Model is busy, retrying" in m for m in progress_msgs)


def test_auth_and_invalid_model_fail_fast(sample_payload):
    sec_spec = OutlineSection(section_id=SectionId.EXECUTIVE_SUMMARY, title="Exec", purpose="Summary")

    for exc_to_raise, expected_type in [
        (_FakeHTTPExc("Unauthorized", status_code=401), LLMAuthError),
        (_FakeHTTPExc("model not found", status_code=404), LLMInvalidModelError),
    ]:
        calls = 0

        class FailFastModel(FakeListChatModel):
            def _generate(self, *args, **kwargs):
                nonlocal calls
                calls += 1
                raise exc_to_raise

        llm = FailFastModel(responses=[])
        sleeps: List[float] = []
        with pytest.raises(expected_type):
            generate_section(sec_spec, sample_payload, llm, max_retries=3, sleep_fn=sleeps.append)
        assert calls == 1
        assert sleeps == []


# ---------------------------------------------------------------------------
# G4 & G5 & G6: Inter-Call Delay, Global Budget Cap, and Partial Results
# ---------------------------------------------------------------------------
def test_inter_call_delay_skips_first_and_cache_hits(sample_payload, tmp_path):
    outline = _make_outline_obj(sample_payload)
    responses = [_make_valid_section_json(s) for s in REQUIRED_SECTIONS]
    llm = FakeListChatModel(responses=responses)

    sleeps: List[float] = []
    progress_msgs: List[str] = []

    report = generate_full_report(
        outline,
        sample_payload,
        llm,
        max_retries=0,
        cache_dir=tmp_path,
        inter_call_delay_seconds=2.0,
        progress_cb=lambda msg, frac: progress_msgs.append(msg),
        sleep_fn=sleeps.append,
    )
    assert len(report.sections) == 10
    # 10 real calls => 9 inter-call delays (not before first call)
    assert sleeps == [2.0] * 9
    assert any("rate-limit protection" in m for m in progress_msgs)

    # Second run hits cache for all 10 sections => 0 sleeps, 0 budget calls
    sleeps.clear()
    budget = CallBudgetTracker(max_calls=1)
    empty_llm = FakeListChatModel(responses=[])
    report_cached = generate_full_report(
        outline,
        sample_payload,
        empty_llm,
        max_retries=0,
        cache_dir=tmp_path,
        budget=budget,
        inter_call_delay_seconds=2.0,
        sleep_fn=sleeps.append,
    )
    assert len(report_cached.sections) == 10
    assert sleeps == []
    assert budget.calls_made == 0


def test_call_budget_exceeded_preserves_partial_report(sample_payload):
    outline = _make_outline_obj(sample_payload)
    responses = [_make_valid_section_json(s) for s in REQUIRED_SECTIONS]
    llm = FakeListChatModel(responses=responses)
    budget = CallBudgetTracker(max_calls=3)

    with pytest.raises(LLMCallBudgetExceeded) as exc_info:
        generate_full_report(
            outline,
            sample_payload,
            llm,
            max_retries=0,
            budget=budget,
        )

    exc = exc_info.value
    assert exc.partial_report is not None
    assert len(exc.partial_report.sections) == 10
    assert exc.partial_report.needs_human_review is True
    # First 3 sections generated, remaining 7 flagged [NOT GENERATED]
    generated = [s for s in exc.partial_report.sections if not s.claims[0].text.startswith("[NOT GENERATED]")]
    not_gen = [s for s in exc.partial_report.sections if s.claims[0].text.startswith("[NOT GENERATED]")]
    assert len(generated) == 3
    assert len(not_gen) == 7
    assert exc.failed_stage == "section_generation"
    assert exc.failed_section_id == REQUIRED_SECTIONS[3].value


def test_orchestrator_wires_config_and_attaches_partial_result(tmp_path):
    import pandas as pd

    df = pd.read_csv(MINI_REVIEWS_CSV)
    mapping = {
        "review_id": "review_id",
        "review_text": "review_text",
        "rating": "rating",
        "product_id": "product_id",
        "review_date": "review_date",
    }
    config = get_settings().model_copy(
        update={"cache_dir": str(tmp_path), "llm_max_calls_per_report": 3, "llm_max_retries": 0}
    )
    bcontext = BusinessContext(product_name="Aura X1", category="Audio", report_type="executive")

    outline_json = json.dumps(
        {
            "sections": [
                {
                    "section_id": s.value,
                    "title": f"Title {s.value}",
                    "purpose": f"Purpose {s.value}",
                    "kpi_refs": ["rating.average"],
                    "aspect_ids": [],
                    "evidence_ids": [],
                }
                for s in REQUIRED_SECTIONS
            ]
        }
    )
    responses = [outline_json] + [_make_valid_section_json(s) for s in REQUIRED_SECTIONS]
    fake_llm = FakeListChatModel(responses=responses)

    with pytest.raises(LLMCallBudgetExceeded) as exc_info:
        run_pipeline(
            df=df,
            mapping=mapping,
            config=config,
            business_context=bcontext,
            sentiment_fn=gold_clause_sentiment_fn(),
            llm=fake_llm,
            lexicon_path=LEXICON_PATH,
        )

    partial_result = getattr(exc_info.value, "partial_result", None)
    assert partial_result is not None
    assert len(partial_result.report.sections) == 10


def test_estimate_prompt_tokens():
    assert estimate_prompt_tokens("") == 0
    assert estimate_prompt_tokens({"a": "x" * 400}) >= 100


# ---------------------------------------------------------------------------
# Additional tests for Scenarios 2, 3, 4 (403 + no-key), 5, and 9
# ---------------------------------------------------------------------------
def test_retry_after_capped_at_60_seconds(sample_payload):
    """Scenario 2: Retry-After > 60s is respected but capped at 60.0s."""
    sec_spec = OutlineSection(section_id=SectionId.EXECUTIVE_SUMMARY, title="Exec", purpose="Summary")
    valid_json = _make_valid_section_json(SectionId.EXECUTIVE_SUMMARY)

    calls = 0

    class HighRetryAfterModel(FakeListChatModel):
        def _generate(self, *args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise _FakeHTTPExc("Rate limit", status_code=429, headers={"Retry-After": "180"})
            return super()._generate(*args, **kwargs)

    llm = HighRetryAfterModel(responses=[valid_json])
    sleeps: List[float] = []
    sec = generate_section(sec_spec, sample_payload, llm, max_retries=1, sleep_fn=sleeps.append)
    assert sec.section_id == SectionId.EXECUTIVE_SUMMARY
    assert sleeps == [60.0]


@pytest.mark.parametrize(
    "exc_factory, expected_type",
    [
        (lambda: _FakeHTTPExc("Rate limit", status_code=429), LLMRateLimitError),
        (lambda: _FakeHTTPExc("Server error", status_code=503), LLMServerError),
        (lambda: httpx.ReadTimeout("timed out"), LLMTimeoutError),
    ],
)
def test_persistent_transient_errors_stop_after_max_retries(sample_payload, exc_factory, expected_type):
    """Scenario 3: Persistent 429/5xx/timeout stops after llm_max_retries with the right exception."""
    sec_spec = OutlineSection(section_id=SectionId.EXECUTIVE_SUMMARY, title="Exec", purpose="Summary")
    calls = 0

    class AlwaysFailingModel(FakeListChatModel):
        def _generate(self, *args, **kwargs):
            nonlocal calls
            calls += 1
            raise exc_factory()

    llm = AlwaysFailingModel(responses=[])
    sleeps: List[float] = []
    with pytest.raises(expected_type):
        generate_section(sec_spec, sample_payload, llm, max_retries=2, sleep_fn=sleeps.append)

    # 1 initial call + 2 retries = 3 total calls, 2 backoff sleeps
    assert calls == 3
    assert len(sleeps) == 2
    assert 1.0 <= sleeps[0] <= 2.0
    assert 2.0 <= sleeps[1] <= 3.0


def test_auth_403_fails_fast_and_never_leaks_key(sample_payload):
    """Scenario 4: 403 fails fast with zero retries and never leaks secret key values."""
    sec_spec = OutlineSection(section_id=SectionId.EXECUTIVE_SUMMARY, title="Exec", purpose="Summary")
    secret_key = "gsk_supersecretkeyvalue1234567890"
    calls = 0

    class ForbiddenModel(FakeListChatModel):
        def _generate(self, *args, **kwargs):
            nonlocal calls
            calls += 1
            raise _FakeHTTPExc(f"Forbidden for key {secret_key}", status_code=403)

    llm = ForbiddenModel(responses=[])
    sleeps: List[float] = []
    with pytest.raises(LLMAuthError) as exc_info:
        generate_section(sec_spec, sample_payload, llm, max_retries=3, sleep_fn=sleeps.append)

    assert calls == 1
    assert sleeps == []
    assert secret_key not in str(exc_info.value)


def test_validation_and_network_retries_do_not_multiply(sample_payload):
    """Scenario 5: Validation retries and network retries are independent (additive, not multiplicative)."""
    sec_spec = OutlineSection(section_id=SectionId.EXECUTIVE_SUMMARY, title="Exec", purpose="Summary")
    valid_json = _make_valid_section_json(SectionId.EXECUTIVE_SUMMARY)

    # max_retries=1:
    # - Validation attempt 0: network attempt 0 fails (429), network attempt 1 returns malformed JSON
    # - Validation attempt 1: network attempt 0 fails (503), network attempt 1 returns valid JSON
    # Total calls = 4 (NOT (1+1)*(1+1) = 4? Wait: with max_retries=2, worst-case would be 3*3=9 if multiplied,
    # whereas here 1 network retry on val_0 + 1 network retry on val_1 + 2 completions = 4 calls, and
    # if val_0 exhausts network retries, it stops immediately instead of continuing validation retries!)
    calls = 0

    class MixedFlakyModel(FakeListChatModel):
        def _generate(self, *args, **kwargs):
            nonlocal calls
            calls += 1
            if calls in (1, 3):
                raise _FakeHTTPExc("Transient", status_code=429)
            return super()._generate(*args, **kwargs)

    llm = MixedFlakyModel(responses=["not valid json", valid_json])
    budget = CallBudgetTracker(max_calls=10)
    sleeps: List[float] = []

    sec = generate_section(
        sec_spec,
        sample_payload,
        llm,
        max_retries=1,
        budget=budget,
        sleep_fn=sleeps.append,
    )
    assert sec.section_id == SectionId.EXECUTIVE_SUMMARY
    assert calls == 4
    assert budget.calls_made == 4
    assert len(sleeps) == 2

    # Exhausting network retries on validation attempt 0 must NOT trigger validation attempt 1
    net_exhaust_calls = 0

    class Always429Model(FakeListChatModel):
        def _generate(self, *args, **kwargs):
            nonlocal net_exhaust_calls
            net_exhaust_calls += 1
            raise _FakeHTTPExc("Rate limit", status_code=429)

    with pytest.raises(LLMRateLimitError):
        generate_section(
            sec_spec,
            sample_payload,
            Always429Model(responses=[]),
            max_retries=2,
            sleep_fn=lambda _: None,
        )
    assert net_exhaust_calls == 3  # 1 + 2 network retries only; no outer validation retries


def test_orchestrator_passes_timeout_max_retries_and_budget_to_factory_and_generators(tmp_path, monkeypatch):
    """Scenario 9: Config values (timeout, max_retries, call cap) reach get_llm() and the generators."""
    import pandas as pd

    df = pd.read_csv(MINI_REVIEWS_CSV)
    mapping = {
        "review_id": "review_id",
        "review_text": "review_text",
        "rating": "rating",
        "product_id": "product_id",
        "review_date": "review_date",
    }
    config = get_settings().model_copy(
        update={
            "llm_provider": "groq",
            "groq_api_key": "gsk_test_only",
            "llm_timeout_seconds": 77,
            "llm_max_retries": 4,
            "llm_max_calls_per_report": 25,
            "cache_dir": str(tmp_path),
        }
    )

    captured_get_llm = {}
    captured_outline = {}
    captured_report = {}

    outline_obj = ReportOutline(
        sections=[
            OutlineSection(
                section_id=s,
                title=f"Title {s.value}",
                purpose=f"Purpose {s.value}",
                kpi_refs=["rating.average"],
            )
            for s in REQUIRED_SECTIONS
        ]
    )

    def fake_get_llm(**kwargs):
        captured_get_llm.update(kwargs)
        return FakeListChatModel(responses=[])

    def fake_generate_outline(payload, llm, max_retries=2, cache_dir=None, **kwargs):
        captured_outline["max_retries"] = max_retries
        captured_outline["budget"] = kwargs.get("budget")
        return outline_obj

    def fake_generate_full_report(outline, payload, llm, max_retries=2, cache_dir=None, settings=None, **kwargs):
        captured_report["max_retries"] = max_retries
        captured_report["budget"] = kwargs.get("budget")
        from llm.schemas import Claim, ClaimType, Report, ReportSection
        from llm.prompts import PROMPT_VERSION
        secs = [
            ReportSection(
                section_id=s,
                title=f"Title {s.value}",
                claims=[
                    Claim(
                        claim_id=f"{s.value}-01",
                        text="Rating was [[kpi:rating.average]] stars.",
                        claim_type=ClaimType.OBSERVATION,
                        kpi_refs=["rating.average"],
                    )
                ],
            )
            for s in REQUIRED_SECTIONS
        ]
        return Report(sections=secs, prompt_version=PROMPT_VERSION, llm_model="fake")

    monkeypatch.setattr("pipeline.orchestrator.get_llm", fake_get_llm)
    monkeypatch.setattr("pipeline.orchestrator.generate_outline", fake_generate_outline)
    monkeypatch.setattr("pipeline.orchestrator.generate_full_report", fake_generate_full_report)

    run_pipeline(
        df=df,
        mapping=mapping,
        config=config,
        business_context=BusinessContext(product_name="Aura X1", report_type="executive"),
        sentiment_fn=gold_clause_sentiment_fn(),
        lexicon_path=LEXICON_PATH,
    )

    assert captured_get_llm["timeout"] == 77
    assert captured_outline["max_retries"] == 4
    assert captured_report["max_retries"] == 4
    assert captured_outline["budget"].max_calls == 25
    assert captured_report["budget"] is captured_outline["budget"]


@pytest.mark.parametrize("llm_type", ["groq-chat", "google_gemini"])
def test_cloud_connection_errors_retry_with_backoff(sample_payload, llm_type):
    """Cloud providers (groq, gemini) treat ConnectError / ConnectTimeout / ConnectionResetError as transient and retry."""
    sec_spec = OutlineSection(section_id=SectionId.EXECUTIVE_SUMMARY, title="Exec", purpose="Summary")
    valid_json = _make_valid_section_json(SectionId.EXECUTIVE_SUMMARY)
    calls = 0

    class CloudFlakyModel(FakeListChatModel):
        @property
        def _llm_type(self) -> str:
            return llm_type

        def _generate(self, *args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise httpx.ConnectError("Temporary DNS/socket failure")
            if calls == 2:
                raise ConnectionResetError("Connection reset by peer")
            if calls == 3:
                raise httpx.ConnectTimeout("Connect timed out")
            return super()._generate(*args, **kwargs)

    llm = CloudFlakyModel(responses=[valid_json])
    sleeps: List[float] = []
    sec = generate_section(sec_spec, sample_payload, llm, max_retries=3, sleep_fn=sleeps.append)
    assert sec.section_id == SectionId.EXECUTIVE_SUMMARY
    assert calls == 4
    assert len(sleeps) == 3


def test_ollama_connection_error_fails_fast_with_helpful_message(sample_payload):
    """Ollama ConnectError fails fast with zero retries and 'Is Ollama running?' message."""
    sec_spec = OutlineSection(section_id=SectionId.EXECUTIVE_SUMMARY, title="Exec", purpose="Summary")
    calls = 0

    class OllamaDownModel(FakeListChatModel):
        @property
        def _llm_type(self) -> str:
            return "ollama-chat"

        def _generate(self, *args, **kwargs):
            nonlocal calls
            calls += 1
            raise httpx.ConnectError("Connection refused")

    llm = OllamaDownModel(responses=[])
    sleeps: List[float] = []
    with pytest.raises(ConnectionError, match="Is Ollama running\\?"):
        generate_section(sec_spec, sample_payload, llm, max_retries=3, sleep_fn=sleeps.append)

    assert calls == 1
    assert sleeps == []


# ---------------------------------------------------------------------------
# Phase 1 Token Optimization & Pacing Tests (A-F)
# ---------------------------------------------------------------------------
def test_outline_validation_still_uses_full_catalogs(sample_payload):
    """(A) Even though Stage 1 prompt sends compact catalogs, validation checks full payload catalogs."""
    from llm.outline_generator import validate_outline_references

    # Pick an evidence_id NOT in example_evidence_ids[:3] if available, or any real evidence_id
    all_ev_ids = sorted(sample_payload.evidence_id_set())
    compact_ids = {eid for a in sample_payload.aspects for eid in a.example_evidence_ids[:3]}
    non_compact_ev = next((eid for eid in all_ev_ids if eid not in compact_ids), all_ev_ids[-1])

    outline = ReportOutline(
        sections=[
            OutlineSection(
                section_id=s,
                title=f"Title {s.value}",
                purpose=f"Purpose {s.value}",
                kpi_refs=["dataset.accepted_rows", "rating.average"],
                aspect_ids=["sound"] if s == SectionId.POSITIVE_THEMES else [],
                evidence_ids=[non_compact_ev] if s == SectionId.POSITIVE_THEMES else [],
            )
            for s in REQUIRED_SECTIONS
        ]
    )
    assert validate_outline_references(outline, sample_payload) == []


def test_section_evidence_cap_balanced_and_validation_uses_capped_set(sample_payload):
    """(B) Evidence is capped to max_evidence_items with balanced polarity, and validation rejects omitted IDs."""
    from llm.report_generator import cap_section_evidence

    sound_items = [e for e in sample_payload.evidence_items if e.aspect_id == "sound"]
    battery_items = [e for e in sample_payload.evidence_items if e.aspect_id == "battery"]
    combined = sound_items + battery_items
    assert len(combined) > 4

    capped = cap_section_evidence(combined, priority_ids=[combined[0].evidence_id], max_items=4)
    assert len(capped) == 4
    assert capped[0].evidence_id == combined[0].evidence_id

    # Now test generate_section: citing an aspect evidence_id excluded by the cap must fail validation
    sec_spec = OutlineSection(
        section_id=SectionId.POSITIVE_THEMES,
        title="Positive Themes",
        purpose="Cover strengths",
        kpi_refs=["rating.average"],
        aspect_ids=["sound", "battery"],
        evidence_ids=[combined[0].evidence_id],
    )
    excluded_id = next(e.evidence_id for e in combined if e.evidence_id not in {c.evidence_id for c in capped})

    bad_claim_json = json.dumps(
        {
            "section_id": "positive_themes",
            "title": "Positive Themes",
            "claims": [
                {
                    "claim_id": "positive_themes-01",
                    "text": "Sound was praised.",
                    "claim_type": "observation",
                    "kpi_refs": [],
                    "evidence_ids": [excluded_id],
                }
            ],
        }
    )
    llm = FakeListChatModel(responses=[bad_claim_json])
    sec = generate_section(sec_spec, sample_payload, llm, max_retries=0, max_evidence_items=4)
    # Claim citing excluded_id was dropped, leaving 0 valid claims -> flagged for review
    assert sec.dropped_claims_count == 1
    assert "[REVIEW REQUIRED]" in sec.claims[0].text


def test_section_and_outline_prompts_use_compact_json(sample_payload):
    """(A/B) Prompts serialize JSON compactly without indent=2."""
    captured_msgs: List[str] = []

    class CaptureModel(FakeListChatModel):
        def _generate(self, messages, *args, **kwargs):
            captured_msgs.append("".join(str(m.content) for m in messages))
            return super()._generate(messages, *args, **kwargs)

    sec_spec = OutlineSection(
        section_id=SectionId.EXECUTIVE_SUMMARY,
        title="Exec",
        purpose="Summary",
        kpi_refs=["rating.average"],
    )
    llm = CaptureModel(responses=[_make_valid_section_json(SectionId.EXECUTIVE_SUMMARY)])
    generate_section(sec_spec, sample_payload, llm, max_retries=0)
    assert '"key":"rating.average"' in captured_msgs[0]
    assert '\n  "key":' not in captured_msgs[0]


def test_tpm_window_waits_with_mocked_clock_and_sleep(sample_payload):
    """(E) TPM sliding 60s window waits until headroom exists and reports progress_cb."""
    now = [100.0]
    sleeps: List[float] = []
    msgs: List[str] = []

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(sec: float) -> None:
        sleeps.append(sec)
        now[0] += sec

    budget = CallBudgetTracker(max_calls=10, tpm_limit=5000, max_output_tokens=1000, clock_fn=fake_clock)
    budget.record_token_usage(4000)  # at t=100s, 4000/5000 used

    # Next call needs 2000 -> 4000 + 2000 > 5000 => must wait 60s until t=160s
    budget.wait_for_tpm_headroom(
        2000,
        progress_cb=lambda m, f: msgs.append(m),
        sleep_fn=fake_sleep,
    )
    assert sleeps == [60.0]
    assert any("per-minute token limit" in m for m in msgs)


def test_tpm_single_oversized_call_raises_clear_error():
    """(E) A single call exceeding LLM_TPM_LIMIT raises ValueError immediately instead of waiting forever."""
    budget = CallBudgetTracker(max_calls=10, tpm_limit=2000, max_output_tokens=500)
    with pytest.raises(ValueError, match="exceeds LLM_TPM_LIMIT"):
        budget.wait_for_tpm_headroom(2500)


def test_retry_after_parses_ratelimit_reset_headers():
    """(F) Parses x-ratelimit-reset-tokens and x-ratelimit-reset-requests ('14.2s', '1m5s')."""
    exc1 = _FakeHTTPExc(
        "Rate limit",
        status_code=429,
        headers={"x-ratelimit-reset-tokens": "14.2s"},
    )
    c1 = classify_exception(exc1, provider="groq")
    assert isinstance(c1, LLMRateLimitError)
    assert c1.retry_after == pytest.approx(14.2)

    exc2 = _FakeHTTPExc(
        "Rate limit",
        status_code=429,
        headers={"x-ratelimit-reset-requests": "1m5s"},
    )
    c2 = classify_exception(exc2, provider="groq")
    assert isinstance(c2, LLMRateLimitError)
    assert c2.retry_after == pytest.approx(65.0)


def test_cache_key_changes_with_prompt_version():
    """(C) Bumping prompt_version changes the deterministic cache key."""
    from pipeline.cache import compute_prompt_hash

    h_old = compute_prompt_hash("groq", "llama-3.3-70b-versatile", "2026-10-v8", "p", "v1", {"a": 1})
    h_new = compute_prompt_hash("groq", "llama-3.3-70b-versatile", "2026-11-v9", "p", "v1", {"a": 1})
    assert h_old != h_new


# ---------------------------------------------------------------------------
# Phase 1B Hardening Tests (Items 3, 4, 5)
# ---------------------------------------------------------------------------
def test_daily_token_budget_persists_blocks_and_resets_by_date(tmp_path):
    """(Item 3) DailyTokenBudget persists under CACHE_DIR, blocks when remaining < estimated, resets next day."""
    from datetime import date
    from llm.errors import DailyTokenBudget

    current_day = [date(2026, 11, 29)]
    db = DailyTokenBudget(tmp_path, date_fn=lambda: current_day[0])

    assert db.get_used("groq", "llama-3.3-70b-versatile") == 0
    db.add_usage("groq", "llama-3.3-70b-versatile", 185_000)
    assert db.get_used("groq", "llama-3.3-70b-versatile") == 185_000

    # Reload from disk to verify persistence
    db_reloaded = DailyTokenBudget(tmp_path, date_fn=lambda: current_day[0])
    assert db_reloaded.get_used("groq", "llama-3.3-70b-versatile") == 185_000

    # Remaining is 15,000 < estimated 20,000 -> raises before starting
    with pytest.raises(LLMCallBudgetExceeded, match="Daily token limit"):
        db_reloaded.check_before_report("groq", "llama-3.3-70b-versatile", 20_000, tpd_limit=200_000)

    # Next day resets counter
    current_day[0] = date(2026, 11, 30)
    assert db_reloaded.get_used("groq", "llama-3.3-70b-versatile") == 0
    db_reloaded.check_before_report("groq", "llama-3.3-70b-versatile", 20_000, tpd_limit=200_000)

    # Disabled for ollama
    s_ollama = AppSettings(llm_provider="ollama", llm_tpd_limit=1000)
    assert s_ollama.effective_tpd_limit() is None


def test_default_max_output_tokens_and_truncation_raises_output_error(sample_payload):
    """(Item 5) Default LLM_MAX_OUTPUT_TOKENS is 2000; truncated output raises LLMOutputError without blind retry."""
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    assert AppSettings().llm_max_output_tokens == 2000

    sec_spec = OutlineSection(section_id=SectionId.EXECUTIVE_SUMMARY, title="Exec", purpose="Summary")
    calls = 0

    class TruncatedModel(FakeListChatModel):
        def _generate(self, *args, **kwargs):
            nonlocal calls
            calls += 1
            msg = AIMessage(
                content='{"section_id":"executive_summary","title":"Exec","claims":[{"claim_id":"exec',
                response_metadata={
                    "finish_reason": "length",
                    "token_usage": {
                        "prompt_tokens": 500,
                        "completion_tokens": 2000,
                        "total_tokens": 2500,
                        "completion_tokens_details": {"reasoning_tokens": 300},
                    },
                },
            )
            return ChatResult(generations=[ChatGeneration(message=msg)])

    budget = CallBudgetTracker(max_calls=10, max_output_tokens=2000)
    with pytest.raises(LLMOutputError, match="LLM_MAX_OUTPUT_TOKENS=2000"):
        generate_section(sec_spec, sample_payload, TruncatedModel(responses=[]), max_retries=2, budget=budget)

    # Must fail fast instead of retrying blindly
    assert calls == 1


def test_actual_token_usage_logged_and_tracked_in_budget(sample_payload, caplog):
    """(Item 4) Extracts actual prompt, completion, and reasoning tokens from response metadata."""
    import logging
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    sec_spec = OutlineSection(section_id=SectionId.EXECUTIVE_SUMMARY, title="Exec", purpose="Summary")
    valid_json = _make_valid_section_json(SectionId.EXECUTIVE_SUMMARY)

    class UsageModel(FakeListChatModel):
        def _generate(self, *args, **kwargs):
            msg = AIMessage(
                content=valid_json,
                usage_metadata={
                    "input_tokens": 420,
                    "output_tokens": 180,
                    "total_tokens": 600,
                    "output_token_details": {"reasoning": 45},
                },
            )
            return ChatResult(generations=[ChatGeneration(message=msg)])

    budget = CallBudgetTracker(max_calls=10, max_output_tokens=2000)
    with caplog.at_level(logging.INFO, logger="llm.errors"):
        generate_section(sec_spec, sample_payload, UsageModel(responses=[]), max_retries=0, budget=budget)

    assert budget.total_prompt_tokens == 420
    assert budget.total_completion_tokens == 180
    assert budget.total_reasoning_tokens == 45
    assert budget.total_tokens_used == 600
    assert any("prompt_tokens=420 completion_tokens=180 reasoning_tokens=45 total_tokens=600" in r.message for r in caplog.records)




