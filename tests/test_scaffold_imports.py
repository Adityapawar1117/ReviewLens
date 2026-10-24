"""Verify that all scaffold modules can be imported without heavy dependencies."""
from __future__ import annotations

import sys


def test_no_heavy_imports_at_module_level():
    """Ensure modules do not import torch, transformers, langchain, streamlit, etc. at import time."""
    modules = [
        "config.settings",
        "config.logging_config",
        "pipeline.orchestrator",
        "pipeline.manifest",
        "pipeline.cache",
        "ingestion.loader",
        "ingestion.validator",
        "ingestion.schema_mapper",
        "ingestion.language",
        "preprocessing.cleaner",
        "preprocessing.deduplicator",
        "preprocessing.pii",
        "preprocessing.status_tracker",
        "sentiment.predict",
        "sentiment.evaluator",
        "analytics.ratings",
        "analytics.sentiment_metrics",
        "analytics.dataset_metrics",
        "analytics.correlation",
        "analytics.aspects",
        "analytics.stats",
        "analytics.priority",
        "analytics.kpi_builder",
        "aggregation.evidence_builder",
        "llm.factory",
        "llm.chains",
        "llm.outline_generator",
        "llm.report_generator",
        "guardrails.placeholders",
        "guardrails.metric_validator",
        "guardrails.schema_validator",
        "guardrails.factuality_checker",
        "reporting.preview",
        "reporting.evidence_viewer",
        "reporting.priority_chart",
        "reporting.pdf",
        "reporting.docx",
        "reporting.markdown",
        "app",
    ]

    for m in modules:
        __import__(m)

    forbidden = [
        "torch",
        "transformers",
        "langchain",
        "streamlit",
        "reportlab",
        "docx",
        "plotly",
        "matplotlib",
    ]
    loaded = [
        pkg
        for pkg in forbidden
        if any(k == pkg or k.startswith(pkg + ".") for k in sys.modules)
    ]
    assert not loaded, f"Forbidden heavy modules loaded at import time: {loaded}"
