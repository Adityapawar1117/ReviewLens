"""Configuration settings loaded from environment or .env file."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Union

import dotenv
from pydantic import BaseModel, model_validator

# ---------------------------------------------------------------------------
# Branding constants — single source of truth for the product name
# ---------------------------------------------------------------------------
APP_NAME: str = "ReviewLens"
APP_TAGLINE: str = "Turn customer reviews into evidence-backed business reports."


def _strip_comment(val: Any) -> Any:
    if isinstance(val, str):
        # Strip trailing unquoted inline comments if present
        if " #" in val:
            val = val.split(" #", 1)[0]
        val = val.strip()
    return val


class AppSettings(BaseModel):
    """Typed application configuration matching .env.example keys."""

    # --- LLM ---
    llm_provider: str = "ollama"
    llm_temperature: float = 0.0
    llm_max_retries: int = 2
    llm_timeout_seconds: int = 120

    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.1:8b"
    ollama_num_ctx: int = 8192

    groq_api_key: Optional[str] = None
    groq_model: str = "llama-3.3-70b-versatile"

    google_api_key: Optional[str] = None
    gemini_model: str = "gemini-2.5-flash"

    # --- Sentiment ---
    sentiment_backend: str = "transformers"
    sentiment_model: str = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    sentiment_batch_size: int = 32

    # --- Analysis rules ---
    min_aspect_mentions: int = 5
    min_aspect_share: float = 0.01
    priority_negative_pct_threshold: float = 25.0
    dropped_claims_review_threshold_pct: float = 30.0
    exclude_non_english: bool = True

    # --- Limits and housekeeping ---
    max_upload_mb: int = 10
    max_rows: int = 20000
    cache_dir: str = ".cache"
    log_level: str = "INFO"

    @model_validator(mode="before")
    @classmethod
    def _preprocess_env_dict(cls, data: Any) -> Any:
        if isinstance(data, dict):
            cleaned = {}
            for k, v in data.items():
                norm_k = str(k).lower()
                cleaned_v = _strip_comment(v)
                if cleaned_v == "" and norm_k in (
                    "groq_api_key",
                    "google_api_key",
                ):
                    cleaned_v = None
                cleaned[norm_k] = cleaned_v
            return cleaned
        return data


_GLOBAL_SETTINGS: Optional[AppSettings] = None


def load_settings(
    env_file: Optional[Union[str, Path]] = None,
    env_dict: Optional[Dict[str, Any]] = None,
) -> AppSettings:
    """Load settings from a dictionary, explicit file, or default .env / os.environ."""
    data: Dict[str, Any] = {}
    if env_dict is not None:
        data.update(env_dict)
    elif env_file is not None:
        file_path = Path(env_file)
        if file_path.is_file():
            loaded = dotenv.dotenv_values(file_path)
            data.update(loaded)
    else:
        default_env = Path(".env")
        if default_env.is_file():
            data.update(dotenv.dotenv_values(default_env))
        data.update(os.environ)

    return AppSettings(**data)


def get_settings(
    env_file: Optional[Union[str, Path]] = None,
    reload: bool = False,
) -> AppSettings:
    """Get the cached settings singleton or reload if requested."""
    global _GLOBAL_SETTINGS
    if _GLOBAL_SETTINGS is None or reload or env_file is not None:
        settings = load_settings(env_file=env_file)
        if env_file is None:
            _GLOBAL_SETTINGS = settings
        return settings
    return _GLOBAL_SETTINGS
