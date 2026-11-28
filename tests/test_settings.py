"""Tests for application settings and logging configuration."""
from __future__ import annotations

import logging
from pathlib import Path

import pytest

from config.logging_config import setup_logging
from config.settings import AppSettings, get_settings, load_settings


def test_env_example_loads_and_strips_comments(monkeypatch):
    """Verify that every key in .env.example loads with trailing comments stripped (hermetic)."""
    import os

    for key in list(os.environ.keys()):
        if key.startswith((
            "LLM_", "OLLAMA_", "GROQ_", "GOOGLE_", "GEMINI_", "SENTIMENT_",
            "MIN_ASPECT_", "PRIORITY_", "DROPPED_", "EXCLUDE_", "MAX_",
        )) or key in ("CACHE_DIR", "LOG_LEVEL"):
            monkeypatch.delenv(key, raising=False)

    env_example_path = Path(__file__).resolve().parents[1] / ".env.example"
    assert env_example_path.is_file(), ".env.example must exist"

    settings = load_settings(env_file=env_example_path)

    # Verify expected values from .env.example
    assert settings.llm_provider == "ollama"
    assert settings.llm_max_retries == 2
    assert settings.llm_timeout_seconds == 120
    assert settings.llm_inter_call_delay_seconds is None
    assert settings.effective_inter_call_delay() == 0.0
    assert settings.llm_max_calls_per_report == 40
    assert settings.ollama_base_url == "http://localhost:11434"
    assert settings.ollama_model == "llama3.1:8b"
    assert settings.groq_api_key is None
    assert settings.groq_model == "llama-3.3-70b-versatile"
    assert settings.google_api_key is None
    assert settings.gemini_model == "gemini-2.5-flash"
    assert settings.sentiment_backend == "transformers"
    assert settings.sentiment_model == "cardiffnlp/twitter-roberta-base-sentiment-latest"
    assert settings.sentiment_batch_size == 32
    assert settings.min_aspect_mentions == 5
    assert settings.min_aspect_share == 0.01
    assert settings.priority_negative_pct_threshold == 25.0
    assert settings.exclude_non_english is True
    assert settings.max_upload_mb == 5
    assert settings.max_rows == 3000
    assert settings.max_review_chars == 2000
    assert settings.cache_dir == ".cache"
    assert settings.cache_ttl_hours == 24
    assert settings.cache_enabled is True
    assert settings.log_level == "INFO"

    # Verify that none of the string fields retain trailing '#' comments
    for field_name, value in settings.model_dump().items():
        if isinstance(value, str):
            assert "#" not in value, f"Field {field_name} contains unstripped comment: {value!r}"


def test_settings_isolation_from_real_env(tmp_path):
    """Verify settings loading does not depend on a real .env file."""
    custom_env = tmp_path / "custom.env"
    custom_env.write_text(
        "LLM_PROVIDER=gemini\n"
        "OLLAMA_MODEL=llama3.2:3b # custom comment\n"
        "EXCLUDE_NON_ENGLISH=false\n"
        "MAX_ROWS=500\n",
        encoding="utf-8",
    )

    settings = load_settings(env_file=custom_env)
    assert settings.llm_provider == "gemini"
    assert settings.effective_inter_call_delay() == 2.0
    assert settings.ollama_model == "llama3.2:3b"
    assert settings.exclude_non_english is False
    assert settings.max_rows == 500


def test_settings_load_from_dict():
    """Verify settings can be loaded from an explicit dictionary."""
    data = {
        "LLM_PROVIDER": "groq",
        "GROQ_API_KEY": "gsk_test123",
        "GROQ_MODEL": "llama-3.3-70b-versatile # test comment",
        "MIN_ASPECT_MENTIONS": "10",
    }
    settings = load_settings(env_dict=data)
    assert settings.llm_provider == "groq"
    assert settings.groq_api_key == "gsk_test123"
    assert settings.groq_model == "llama-3.3-70b-versatile"
    assert settings.min_aspect_mentions == 10


def test_setup_logging():
    """Verify logging configuration functions correctly."""
    logger = setup_logging("DEBUG")
    assert logger.level == logging.DEBUG
    logger = setup_logging("INFO")
    assert logger.level == logging.INFO


def test_env_example_has_no_secrets_and_empty_api_keys():
    """Verify .env.example contains no real secret values and all *_API_KEY lines are empty."""
    import re

    env_example_path = Path(__file__).resolve().parents[1] / ".env.example"
    content = env_example_path.read_text(encoding="utf-8")

    # No secret-like tokens anywhere in .env.example
    assert not re.search(r"gsk_[A-Za-z0-9_-]{30,}", content)
    assert not re.search(r"AIza[A-Za-z0-9_-]{30,}", content)
    assert not re.search(r"hf_[A-Za-z0-9_-]{30,}", content)

    for line in content.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        k, v = stripped.split("=", 1)
        if k.strip().endswith("_API_KEY"):
            val = v.split("#", 1)[0].strip()
            assert val == "", f"{k.strip()} in .env.example must be empty, got {val!r}"

