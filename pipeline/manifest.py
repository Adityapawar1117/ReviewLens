"""Reproducibility run manifest generation."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from config.settings import AppSettings
from core.contracts import RunManifest
from llm.prompts import PROMPT_VERSION

logger = logging.getLogger(__name__)


def compute_dataset_hash(dataset: Union[pd.DataFrame, bytes, str]) -> str:
    """Compute deterministic SHA-256 hash of dataset content without exposing raw text.

    For DataFrames, uses canonical serialization:
    - Normalizes column names and sorts columns alphabetically.
    - Normalizes missing values (NaN, None) to null.
    - Serializes rows into canonical sorted JSON.
    """
    hasher = hashlib.sha256()

    if isinstance(dataset, pd.DataFrame):
        clean_rows: List[Dict[str, Any]] = []
        # Sort columns to ensure column-order invariance
        sorted_cols = sorted(dataset.columns)
        for _, row in dataset[sorted_cols].iterrows():
            clean_row: Dict[str, Any] = {}
            for col in sorted_cols:
                val = row[col]
                # Canonicalize NA / NaN to None
                if pd.isna(val):
                    clean_row[col] = None
                elif isinstance(val, (int, float)):
                    clean_row[col] = float(val) if isinstance(val, float) else int(val)
                else:
                    clean_row[col] = str(val)
            clean_rows.append(clean_row)

        canonical_json = json.dumps(
            clean_rows,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        hasher.update(canonical_json.encode("utf-8"))

    elif isinstance(dataset, bytes):
        hasher.update(dataset)

    elif isinstance(dataset, str):
        hasher.update(dataset.encode("utf-8"))

    else:
        raise TypeError(f"Unsupported dataset type for hashing: {type(dataset)}")

    return hasher.hexdigest()


def get_package_versions() -> Dict[str, str]:
    """Collect installed versions of key packages for the run manifest."""
    packages = ["pandas", "pydantic", "langchain-core", "transformers", "torch"]
    versions: Dict[str, str] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except Exception:
            versions[pkg] = "not-installed"
    return versions


def build_run_manifest(
    dataset_bytes: Union[bytes, pd.DataFrame, str],
    row_count: int,
    column_mapping: Dict[str, str],
    config: AppSettings,
    filters: Optional[Dict[str, str]] = None,
    llm_model: Optional[str] = None,
) -> RunManifest:
    """Build a RunManifest recording all run parameters and data fingerprint.

    Strictly excludes API keys, secrets, and raw review text.
    """
    # Resolve LLM model name from provider
    if llm_model:
        model_name = llm_model
    else:
        provider = config.llm_provider.lower().strip()
        if provider == "ollama":
            model_name = config.ollama_model
        elif provider == "groq":
            model_name = config.groq_model
        elif provider == "gemini":
            model_name = config.gemini_model
        else:
            model_name = "unknown"

    dataset_sha256 = compute_dataset_hash(dataset_bytes)

    thresholds: Dict[str, float] = {
        "min_aspect_mentions": float(config.min_aspect_mentions),
        "min_aspect_share": float(config.min_aspect_share),
        "priority_negative_pct_threshold": float(config.priority_negative_pct_threshold),
    }

    manifest = RunManifest(
        run_id=f"run_{uuid.uuid4().hex[:12]}",
        created_at=datetime.now(timezone.utc),
        dataset_sha256=dataset_sha256,
        row_count=row_count,
        column_mapping=dict(column_mapping),
        filters=dict(filters or {}),
        sentiment_backend=config.sentiment_backend,
        sentiment_model=config.sentiment_model,
        llm_provider=config.llm_provider,
        llm_model=model_name,
        prompt_version=PROMPT_VERSION,
        thresholds=thresholds,
        seeds={"langdetect": 0},
        package_versions=get_package_versions(),
    )

    return manifest
