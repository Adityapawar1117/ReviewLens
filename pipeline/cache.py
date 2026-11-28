"""LLM response disk cache for stability and reproducibility."""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Union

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


def _is_entry_expired(
    path: Path,
    data: Optional[dict],
    ttl_hours: Optional[int],
    now: datetime,
) -> bool:
    if ttl_hours is None or ttl_hours <= 0:
        return False
    entry_dt: Optional[datetime] = None
    if isinstance(data, dict) and isinstance(data.get("cached_at"), str):
        try:
            entry_dt = datetime.fromisoformat(data["cached_at"])
            if entry_dt.tzinfo is None:
                entry_dt = entry_dt.replace(tzinfo=timezone.utc)
        except ValueError:
            entry_dt = None
    if entry_dt is None:
        entry_dt = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    return (now - entry_dt) > timedelta(hours=ttl_hours)


def get_cached_llm_response(
    cache_dir: Union[str, Path],
    cache_key: str,
    *,
    ttl_hours: Optional[int] = None,
    now_fn: Optional[Callable[[], datetime]] = None,
) -> Optional[str]:
    """Retrieve a cached LLM response if present on disk and not expired.

    Corrupted, expired, or unparseable entries safely return None (cache miss).
    Uses pure JSON deserialization only (no pickle/eval).
    """
    path = Path(cache_dir) / f"{cache_key}.json"
    if not path.is_file():
        return None

    try:
        content = path.read_text(encoding="utf-8")
        data = json.loads(content)
        now = now_fn() if now_fn is not None else datetime.now(timezone.utc)
        if _is_entry_expired(path, data if isinstance(data, dict) else None, ttl_hours, now):
            logger.debug("Cache entry %s expired (ttl_hours=%s); removing", cache_key, ttl_hours)
            try:
                path.unlink()
            except OSError:
                pass
            return None
        if isinstance(data, dict) and "response_text" in data:
            return data["response_text"]
        elif isinstance(data, str):
            return data
        logger.warning("Cache entry %s has unexpected structure; treating as miss", cache_key)
        return None
    except Exception as exc:
        logger.warning("Failed to read cache entry %s: %s; treating as miss", cache_key, exc)
        return None


def purge_expired_cache(
    cache_dir: Union[str, Path],
    ttl_hours: int = 24,
    *,
    now_fn: Optional[Callable[[], datetime]] = None,
) -> int:
    """Delete LLM cache files older than `ttl_hours`. Returns number of files removed."""
    if ttl_hours <= 0:
        return 0
    target_dir = Path(cache_dir)
    if not target_dir.is_dir():
        return 0
    now = now_fn() if now_fn is not None else datetime.now(timezone.utc)
    removed = 0
    for path in target_dir.glob("*.json"):
        if path.name == "daily_token_usage.json":
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            data = None
        if _is_entry_expired(path, data if isinstance(data, dict) else None, ttl_hours, now):
            try:
                path.unlink()
                removed += 1
            except OSError:
                pass
    return removed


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
