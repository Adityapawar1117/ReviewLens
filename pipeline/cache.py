"""LLM response disk cache for stability and reproducibility."""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Union

logger = logging.getLogger(__name__)


def compute_prompt_hash(
    provider: str,
    model: str,
    prompt_version: str,
    prompt_text: str,
    schema_version: Optional[str] = None,
    payload_data: Optional[Any] = None,
) -> str:
    """Compute a deterministic SHA-256 hash key for caching LLM outputs.

    Accounts for provider, model, prompt_version, schema_version, relevant
    payload data, and prompt text. Assumes temperature is fixed at 0.0.
    """
    hasher = hashlib.sha256()
    hasher.update(provider.strip().lower().encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(model.strip().encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(prompt_version.strip().encode("utf-8"))
    hasher.update(b"\x00")

    if schema_version:
        hasher.update(schema_version.strip().encode("utf-8"))
    hasher.update(b"\x00")

    if payload_data is not None:
        if hasattr(payload_data, "model_dump_json"):
            payload_str = payload_data.model_dump_json()
        elif isinstance(payload_data, (dict, list)):
            payload_str = json.dumps(payload_data, sort_keys=True)
        else:
            payload_str = str(payload_data)
        hasher.update(payload_str.encode("utf-8"))
    hasher.update(b"\x00")

    hasher.update(prompt_text.encode("utf-8"))
    return hasher.hexdigest()


def get_cached_llm_response(
    cache_dir: Union[str, Path],
    cache_key: str,
) -> Optional[str]:
    """Retrieve a cached LLM response if present on disk.

    Corrupted or unparseable entries safely return None (cache miss).
    Uses pure JSON deserialization only (no pickle/eval).
    """
    path = Path(cache_dir) / f"{cache_key}.json"
    if not path.is_file():
        return None

    try:
        content = path.read_text(encoding="utf-8")
        data = json.loads(content)
        if isinstance(data, dict) and "response_text" in data:
            return data["response_text"]
        elif isinstance(data, str):
            return data
        logger.warning("Cache entry %s has unexpected structure; treating as miss", cache_key)
        return None
    except Exception as exc:
        logger.warning("Failed to read cache entry %s: %s; treating as miss", cache_key, exc)
        return None


def set_cached_llm_response(
    cache_dir: Union[str, Path],
    cache_key: str,
    response_text: str,
) -> None:
    """Persist a valid LLM response to disk.

    Never persists empty or non-string responses. Writes pure JSON.
    """
    if not response_text or not isinstance(response_text, str) or not response_text.strip():
        logger.warning("Refusing to cache empty or non-string response for key %s", cache_key)
        return

    target_dir = Path(cache_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / f"{cache_key}.json"

    entry = {
        "cache_key": cache_key,
        "cached_at": datetime.now(timezone.utc).isoformat(),
        "response_text": response_text,
    }

    try:
        # Write to temporary file in the same directory then replace atomically
        tmp_path = path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(entry, indent=2), encoding="utf-8")
        tmp_path.replace(path)
        logger.debug("Cached LLM response written to %s", path)
    except Exception as exc:
        logger.warning("Failed to write cache entry %s: %s", cache_key, exc)
