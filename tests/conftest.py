"""Pytest configuration and environment setup for test execution."""
from __future__ import annotations

import os
from pathlib import Path

import dotenv
import pytest

# Prevent Hugging Face Transformers from spawning background safetensors
# auto-conversion threads during pytest test runs.
os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "1"

_SETTINGS_ENV_PREFIXES = (
    "LLM_",
    "OLLAMA_",
    "GROQ_",
    "GOOGLE_",
    "GEMINI_",
    "SENTIMENT_",
    "MIN_ASPECT_",
    "PRIORITY_",
    "DROPPED_",
    "EXCLUDE_",
    "MAX_",
)
_SETTINGS_ENV_EXACT = ("CACHE_DIR", "LOG_LEVEL")


@pytest.fixture(autouse=True)
def _isolate_settings_and_env(monkeypatch):
    """Ensure tests never read the project's real .env or inherit host settings env vars."""
    import config.settings as settings_mod

    for key in list(os.environ.keys()):
        if key.startswith(_SETTINGS_ENV_PREFIXES) or key in _SETTINGS_ENV_EXACT:
            monkeypatch.delenv(key, raising=False)

    monkeypatch.setattr(settings_mod, "_GLOBAL_SETTINGS", None)

    orig_dotenv_values = dotenv.dotenv_values

    def _isolated_dotenv_values(dotenv_path=None, *args, **kwargs):
        if dotenv_path is not None and Path(dotenv_path) == Path(".env"):
            return {}
        return orig_dotenv_values(dotenv_path, *args, **kwargs)

    monkeypatch.setattr(dotenv, "dotenv_values", _isolated_dotenv_values)
    yield
    settings_mod._GLOBAL_SETTINGS = None
