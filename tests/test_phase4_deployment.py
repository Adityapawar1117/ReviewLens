"""Phase 4 regression tests: Streamlit Community Cloud secrets, CPU deps, caching, demo mode, and BYOK isolation."""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app import (
    build_visitor_llm,
    can_generate_report,
    handle_pipeline_error,
    load_sample_demo_result,
    sanitize_error_message,
)
from config.settings import AppSettings, load_settings


# ---------------------------------------------------------------------------
# 1 & 2. Streamlit secrets loading, precedence, and env_dict/env_file isolation
# ---------------------------------------------------------------------------
def test_streamlit_secrets_loading_and_env_precedence(monkeypatch, tmp_path):
    """Root-level st.secrets populates settings, while os.environ overrides st.secrets."""
    fake_secrets = {
        "LLM_PROVIDER": "groq",
        "GROQ_MODEL": "openai/gpt-oss-120b",
        "CACHE_ENABLED": "false",
        "SENTIMENT_BATCH_SIZE": 16,
        "MAX_UPLOAD_MB": 5,
        "MAX_ROWS": 3000,
    }
    fake_st = SimpleNamespace(secrets=fake_secrets)
    monkeypatch.setitem(sys.modules, "streamlit", fake_st)

    s1 = load_settings()
    assert s1.llm_provider == "groq"
    assert s1.groq_model == "openai/gpt-oss-120b"
    assert s1.cache_enabled is False
    assert s1.sentiment_batch_size == 16
    assert s1.max_upload_mb == 5
    assert s1.max_rows == 3000

    # os.environ takes precedence over st.secrets
    monkeypatch.setenv("SENTIMENT_BATCH_SIZE", "8")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    s2 = load_settings()
    assert s2.sentiment_batch_size == 8
    assert s2.llm_provider == "gemini"

    # Explicit env_dict and env_file remain isolated from st.secrets
    s_dict = load_settings(env_dict={"LLM_PROVIDER": "ollama"})
    assert s_dict.llm_provider == "ollama"
    env_file = tmp_path / "test.env"
    env_file.write_text("LLM_PROVIDER=ollama\n", encoding="utf-8")
    s_file = load_settings(env_file=env_file)
    assert s_file.llm_provider == "ollama"


# ---------------------------------------------------------------------------
# 3. CPU-compatible dependency configuration
# ---------------------------------------------------------------------------
def test_requirements_cpu_torch_and_dev_split():
    root = Path(__file__).resolve().parents[1]
    prod = (root / "requirements.txt").read_text(encoding="utf-8")
    dev = (root / "requirements-dev.txt").read_text(encoding="utf-8")

    assert "--extra-index-url https://download.pytorch.org/whl/cpu" in prod
    assert "torch==2.14.1+cpu" in prod
    assert "safetensors>=" in prod
    assert "langchain-groq" in prod
    assert "pytest" not in prod
    assert "-r requirements.txt" in dev
    assert "pytest" in dev


# ---------------------------------------------------------------------------
# 4. Sentiment model loads once (both standalone and with st.cache_resource)
# ---------------------------------------------------------------------------
def test_sentiment_model_loads_once_and_uses_st_cache_resource(monkeypatch):
    import sentiment.predict as sp

    load_calls = 0
    fake_pipe = object()

    def fake_builder(model_name: str):
        nonlocal load_calls
        load_calls += 1
        return fake_pipe

    monkeypatch.setattr(sp, "_hf_pipe", None)
    monkeypatch.setattr(sp, "_hf_model_name", "")
    monkeypatch.setattr(sp, "_st_cached_loader", None)
    monkeypatch.setattr(sp, "_build_transformers_pipeline", fake_builder)

    # Simulate active Streamlit runtime with cache_resource
    st_cache_calls = 0

    def fake_cache_resource(**kwargs):
        def decorator(fn):
            nonlocal st_cache_calls
            cached_val = {}

            def wrapper(name):
                nonlocal st_cache_calls
                if name not in cached_val:
                    st_cache_calls += 1
                    cached_val[name] = fn(name)
                return cached_val[name]

            return wrapper

        return decorator

    fake_st = SimpleNamespace(
        runtime=SimpleNamespace(exists=lambda: True),
        cache_resource=fake_cache_resource,
    )
    monkeypatch.setitem(sys.modules, "streamlit", fake_st)

    p1 = sp._load_transformers_pipeline("cardiffnlp/twitter-roberta-base-sentiment-latest")
    p2 = sp._load_transformers_pipeline("cardiffnlp/twitter-roberta-base-sentiment-latest")
    assert p1 is fake_pipe
    assert p2 is fake_pipe
    assert load_calls == 1
    assert st_cache_calls == 1


# ---------------------------------------------------------------------------
# 5. Pre-generated sample report loads with ZERO LLM calls
# ---------------------------------------------------------------------------
def test_sample_demo_report_loads_without_llm_calls(monkeypatch):
    def fail_if_called(*args, **kwargs):
        raise AssertionError("LLM / run_pipeline must not be called in Demo Mode")

    monkeypatch.setattr("llm.factory.get_llm", fail_if_called)
    monkeypatch.setattr("pipeline.orchestrator.run_pipeline", fail_if_called)

    res = load_sample_demo_result()
    assert res.verification.total_claims >= 10
    assert res.verification.flagged == 0
    assert res.structural_issues == []
    assert len(res.report.sections) == 10


# ---------------------------------------------------------------------------
# 6, 7, 8, 9, 10, 11. BYOK isolation, no owner fallback, consent gate, and key redaction
# ---------------------------------------------------------------------------
def test_byok_passes_visitor_key_without_mutating_globals_or_env(monkeypatch):
    captured = {}

    def fake_get_llm(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(model="openai/gpt-oss-120b")

    monkeypatch.setattr("app.get_llm", fake_get_llm)

    cfg = AppSettings(llm_provider="groq", groq_api_key="owner_key_must_not_be_used")
    visitor_key = "gsk_visitor_session_key_1234567890abcdef"
    llm = build_visitor_llm("groq", visitor_key, cfg)

    assert llm is not None
    assert captured["provider"] == "groq"
    assert captured["api_key"] == visitor_key
    assert cfg.groq_api_key == "owner_key_must_not_be_used"
    assert "GROQ_API_KEY" not in os.environ


def test_byok_never_falls_back_to_owner_key_and_missing_key_disables_generation():
    cfg = AppSettings(llm_provider="groq", groq_api_key="gsk_owner_secret_key_1234567890")

    # Missing visitor key disables Generate Report even when consent is checked
    assert can_generate_report("groq", consent_checked=True, visitor_api_key="") is False
    assert can_generate_report("groq", consent_checked=True, visitor_api_key="   ") is False

    # Consent unchecked also disables Generate Report even with a visitor key
    assert can_generate_report("groq", consent_checked=False, visitor_api_key="gsk_visitor_123") is False

    # Valid consent + visitor key enables Generate Report
    assert can_generate_report("groq", consent_checked=True, visitor_api_key="gsk_visitor_123") is True

    # build_visitor_llm refuses empty key even if owner key is in cfg
    with pytest.raises(ValueError, match="Owner API keys are never used"):
        build_visitor_llm("groq", "", cfg)


def test_visitor_key_redacted_in_errors_and_logs(monkeypatch, caplog):
    visitor_key = "gsk_visitortopsecretkey9876543210abcd"
    mock_st = MagicMock()
    mock_st.session_state = {"visitor_api_key": visitor_key}
    monkeypatch.setitem(sys.modules, "streamlit", mock_st)

    exc = RuntimeError(f"Groq rejected request with key={visitor_key}")
    sanitized = sanitize_error_message(exc, extra_secrets=[visitor_key])
    assert visitor_key not in sanitized
    assert "[REDACTED_API_KEY]" in sanitized

    with caplog.at_level(logging.ERROR, logger="app"):
        handle_pipeline_error(exc)
    assert visitor_key not in mock_st.session_state["run_error"]
    assert all(visitor_key not in r.message for r in caplog.records)


def test_different_visitor_sessions_cannot_share_keys(monkeypatch):
    """Two separate session_state dicts yield isolated keys with no cross-session leakage."""
    captured_keys = []
    monkeypatch.setattr("app.get_llm", lambda **kw: captured_keys.append(kw["api_key"]) or object())
    cfg = AppSettings(llm_provider="groq")

    session_a = {"visitor_api_key": "gsk_visitor_A_1234567890"}
    session_b = {"visitor_api_key": ""}

    build_visitor_llm("groq", session_a["visitor_api_key"], cfg)
    assert captured_keys == ["gsk_visitor_A_1234567890"]
    assert can_generate_report("groq", True, session_b["visitor_api_key"]) is False


# ---------------------------------------------------------------------------
# 12. CACHE_ENABLED=false disables both disk LLM cache and DailyTokenBudget
# ---------------------------------------------------------------------------
def test_cache_enabled_false_disables_daily_token_counter_and_disk_cache(tmp_path):
    import pandas as pd
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from core.contracts import BusinessContext
    from llm.schemas import REQUIRED_SECTIONS
    from pipeline.orchestrator import run_pipeline
    from tests.helpers import MINI_REVIEWS_CSV, gold_clause_sentiment_fn
    from tests.test_phase3_limits import _make_outline_json, _make_section_json

    df = pd.read_csv(MINI_REVIEWS_CSV)
    mapping = {"review_id": "review_id", "review_text": "review_text", "rating": "rating"}
    cfg = AppSettings(
        llm_provider="groq",
        groq_model="openai/gpt-oss-120b",
        cache_dir=str(tmp_path),
        cache_enabled=False,
        llm_tpd_limit=200000,
    )
    run_pipeline(
        df=df,
        mapping=mapping,
        config=cfg,
        business_context=BusinessContext(product_name="Aura", report_type="executive"),
        sentiment_fn=gold_clause_sentiment_fn(),
        llm=FakeListChatModel(responses=[_make_outline_json()] + [_make_section_json(s) for s in REQUIRED_SECTIONS]),
        lexicon_path=Path(__file__).resolve().parents[1] / "config" / "aspect_lexicon.yaml",
    )
    assert list(tmp_path.glob("*.json")) == []
