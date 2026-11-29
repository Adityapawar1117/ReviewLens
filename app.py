"""ReviewLens: Streamlit UI entry point."""
from __future__ import annotations

import io
import logging
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

import pandas as pd

from config.settings import APP_NAME, APP_TAGLINE, AppSettings, get_settings
from core.contracts import BusinessContext
from ingestion.loader import load_file
from ingestion.schema_mapper import suggest_column_mapping
from llm.factory import get_llm
from pipeline.cache import purge_expired_cache
from pipeline.orchestrator import PipelineResult, run_pipeline
from reporting.preview import render_report_preview
from reporting.priority_chart import render_priority_section

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Styling and Theme Injection (Red & Black aesthetic inspired by lexsi.ai)
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
    /* Dark near-black canvas */
    .stApp {
        background-color: #0B0B0D !important;
        color: #F5F5F5 !important;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }

    /* Top header area */
    header[data-testid="stHeader"] {
        background-color: #0B0B0D !important;
    }

    /* Cards and container panels */
    div[data-testid="stVerticalBlock"] > div[style*="background-color"] {
        border-radius: 8px;
    }

    /* Primary Red Buttons */
    button[kind="primary"] {
        background-color: #E53935 !important;
        color: #FFFFFF !important;
        border: 1px solid #E53935 !important;
        font-weight: 600 !important;
        border-radius: 6px !important;
        padding: 0.5rem 1.25rem !important;
        transition: all 0.2s ease-in-out;
    }
    button[kind="primary"]:hover {
        background-color: #FF4D4D !important;
        border-color: #FF4D4D !important;
        box-shadow: 0 0 12px rgba(229, 57, 53, 0.4);
    }

    /* Secondary buttons */
    button[kind="secondary"] {
        background-color: #19191C !important;
        color: #F5F5F5 !important;
        border: 1px solid #303036 !important;
        border-radius: 6px !important;
    }
    button[kind="secondary"]:hover {
        border-color: #E53935 !important;
        color: #FF4D4D !important;
    }

    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        background-color: #141416;
        border-radius: 8px;
        padding: 4px;
        border: 1px solid #303036;
        gap: 6px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent !important;
        color: #A1A1AA !important;
        font-weight: 500 !important;
        border-radius: 6px !important;
        padding: 8px 16px !important;
        border: none !important;
    }
    .stTabs [aria-selected="true"] {
        background-color: #19191C !important;
        color: #F5F5F5 !important;
        border-bottom: 2px solid #E53935 !important;
        font-weight: 600 !important;
    }

    /* Expanders */
    div[data-testid="stExpander"] {
        background-color: #141416 !important;
        border: 1px solid #303036 !important;
        border-radius: 8px !important;
        margin-bottom: 10px !important;
    }

    /* Metric cards */
    div[data-testid="stMetricValue"] {
        color: #F5F5F5 !important;
        font-weight: 700 !important;
    }
    div[data-testid="stMetricLabel"] {
        color: #A1A1AA !important;
    }

    /* Dataframe styling */
    div[data-testid="stDataFrame"] {
        border: 1px solid #303036;
        border-radius: 8px;
    }
</style>
"""


def sanitize_error_message(
    exc: BaseException,
    settings: Optional[AppSettings] = None,
    extra_secrets: Optional[List[Optional[str]]] = None,
) -> str:
    """Sanitize error messages to prevent exposing API keys, secrets, or raw review text."""
    msg = str(exc)
    if not msg:
        msg = exc.__class__.__name__

    # 1. Redact configured API keys and session BYOK keys if present
    secrets_to_redact: List[Optional[str]] = []
    if settings is not None:
        secrets_to_redact.extend([settings.groq_api_key, settings.google_api_key])
    if extra_secrets:
        secrets_to_redact.extend(extra_secrets)
    for secret in secrets_to_redact:
        if secret and len(secret) > 4:
            msg = msg.replace(secret, "[REDACTED_API_KEY]")

    # Check environment variables for potential API keys/secrets
    for env_k, env_v in os.environ.items():
        if any(term in env_k.lower() for term in ("key", "secret", "token", "password")):
            if env_v and len(env_v) > 5 and env_v in msg:
                msg = msg.replace(env_v, "[REDACTED_SECRET]")

    # 2. Redact common API key/token patterns
    msg = re.sub(r"gsk_[A-Za-z0-9_-]{20,}", "[REDACTED_API_KEY]", msg)
    msg = re.sub(r"AIza[0-9A-Za-z-_]{35}", "[REDACTED_API_KEY]", msg)
    msg = re.sub(r"sk-[A-Za-z0-9_-]{20,}", "[REDACTED_API_KEY]", msg)
    msg = re.sub(r"Bearer\s+[A-Za-z0-9._~+/-]{10,}", "Bearer [REDACTED_TOKEN]", msg, flags=re.IGNORECASE)
    msg = re.sub(
        r"(?i)\b(api_key|apikey|secret|token|password)\s*[:=]\s*['\"]?([A-Za-z0-9_\-\.]{8,})['\"]?",
        r"\1=[REDACTED_SECRET]",
        msg,
    )

    # 3. Redact potential raw review text dumps
    msg = re.sub(
        r"(?i)\b(review_text|review|text)\s*[:=]\s*['\"][^'\"]{40,}['\"]",
        r"\1='[REDACTED_REVIEW_TEXT]'",
        msg,
    )

    # Prevent massive dumps: truncate gracefully if length exceeds 5000 chars
    if len(msg) > 5000:
        msg = msg[:5000] + "... [truncated]"

    return msg


def handle_pipeline_error(
    exc: Exception,
    config: Optional[AppSettings] = None,
    status_container: Optional[Any] = None,
) -> None:
    """Handle pipeline execution failures safely without raising secondary exceptions.

    Logs sanitized error information via standard logging, saves user-friendly
    error message and original exception for debugging into session state, and updates UI status.
    """
    import streamlit as st

    try:
        # Preserve original exception for debugging
        st.session_state["run_exception"] = exc

        # Sanitize message to strictly prevent exposing keys, secrets, or raw review text
        safe_msg = sanitize_error_message(
            exc,
            config,
            extra_secrets=[st.session_state.get("visitor_api_key")],
        )
        stage = getattr(exc, "failed_stage", None)
        sec_id = getattr(exc, "failed_section_id", None)
        loc_parts = []
        if stage:
            loc_parts.append(f"stage={stage}")
        if sec_id:
            loc_parts.append(f"section={sec_id}")
        loc_prefix = f"[{', '.join(loc_parts)}] " if loc_parts else ""
        user_error = f"{loc_prefix}{type(exc).__name__}: {safe_msg}"

        # Standard logging via module-level logger
        logger.error("Pipeline run failed: %s", user_error)

        st.session_state["run_error"] = user_error

        if status_container is not None:
            status_container.update(
                label=f"Pipeline failed: {type(exc).__name__}",
                state="error",
                expanded=True,
            )
    except Exception as secondary_exc:
        # Failsafe: the exception handler must never raise another exception
        try:
            logger.critical("Exception handler encountered secondary failure: %s", secondary_exc)
            st.session_state["run_exception"] = exc
            st.session_state["run_error"] = f"Pipeline execution failed: {type(exc).__name__}"
            if status_container is not None:
                status_container.update(label="Pipeline execution failed", state="error", expanded=True)
        except Exception:
            pass


def init_session_state() -> None:
    """Initialize persistent Streamlit session state keys."""
    import streamlit as st

    if "df_raw" not in st.session_state:
        st.session_state["df_raw"] = None
    if "dataset_signature" not in st.session_state:
        st.session_state["dataset_signature"] = None
    if "pipeline_result" not in st.session_state:
        st.session_state["pipeline_result"] = None
    if "run_error" not in st.session_state:
        st.session_state["run_error"] = None
    if "run_exception" not in st.session_state:
        st.session_state["run_exception"] = None
    if "visitor_api_key" not in st.session_state:
        st.session_state["visitor_api_key"] = ""
    if "is_demo_mode" not in st.session_state:
        st.session_state["is_demo_mode"] = False


SAMPLE_REPORT_PATH = Path(__file__).resolve().parent / "data" / "sample_report_artifact.json"


def load_sample_demo_result(artifact_path: Optional[Path] = None) -> PipelineResult:
    """Load the pre-generated sample demonstration report without invoking any LLM."""
    path = artifact_path or SAMPLE_REPORT_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Pre-generated sample report not found at: {path}")
    return PipelineResult.model_validate_json(path.read_text(encoding="utf-8"))


def requires_external_consent(provider: str) -> bool:
    """Return True when the configured LLM provider sends data to an external host."""
    return provider.strip().lower() != "ollama"


def requires_byok(provider: str) -> bool:
    """Return True when live generation requires a visitor-supplied API key (BYOK)."""
    return provider.strip().lower() != "ollama"


def external_privacy_notice(provider: str) -> str:
    """Return the mandatory privacy notice for external hosted LLM providers."""
    prov = provider.strip().lower()
    return (
        f"Redacted review snippets are sent to {prov} to write the report. "
        "Redaction is partial: emails, URLs, handles and phone numbers are masked; "
        "names, addresses and order numbers are not. Do not upload personal or confidential data."
    )


def can_generate_report(
    provider: str,
    consent_checked: bool,
    visitor_api_key: str = "",
) -> bool:
    """Gate live report generation on consent and visitor BYOK when provider != ollama."""
    if not requires_external_consent(provider):
        return True
    if not consent_checked:
        return False
    if requires_byok(provider):
        return bool(visitor_api_key and visitor_api_key.strip())
    return True


def build_visitor_llm(
    provider: str,
    visitor_api_key: str,
    config: AppSettings,
) -> Any:
    """Construct an isolated LLM client for this visitor's session key (no global mutation/fallback)."""
    clean_key = (visitor_api_key or "").strip()
    if not clean_key:
        raise ValueError(
            f"A visitor-supplied API key is required for provider '{provider}'. "
            "Owner API keys are never used as a fallback."
        )
    return get_llm(
        provider=provider,
        api_key=clean_key,
        temperature=0.0,
        timeout=config.llm_timeout_seconds,
    )


def invalidate_results() -> None:
    """Clear stale results when dataset or inputs change."""
    import streamlit as st

    st.session_state["pipeline_result"] = None
    st.session_state["run_error"] = None
    st.session_state["run_exception"] = None
    st.session_state["is_demo_mode"] = False


def main() -> None:
    """Streamlit application main entry point."""
    import streamlit as st

    st.set_page_config(
        page_title=f"{APP_NAME} | Customer Review Intelligence",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_session_state()

    config = get_settings()
    if config.cache_enabled and not st.session_state.get("_cache_purged"):
        purge_expired_cache(config.cache_dir, ttl_hours=config.cache_ttl_hours)
        st.session_state["_cache_purged"] = True

    # ---------------------------------------------------------------------------
    # Header & Hero Area
    # ---------------------------------------------------------------------------
    st.markdown(
        """
        <div style="background-color: #141416; border-bottom: 1px solid #303036; padding: 24px 32px; border-radius: 10px; margin-bottom: 24px;">
            <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 6px;">
                <span style="background-color: #E53935; color: #FFFFFF; font-size: 0.75rem; font-weight: 700; padding: 3px 8px; border-radius: 4px; letter-spacing: 0.05em;">AI ANALYTICS</span>
                <span style="color: #71717A; font-size: 0.85rem;">FREE-STACK EDITION</span>
            </div>
            <h1 style="color: #F5F5F5; font-size: 2.2rem; font-weight: 800; margin: 0; letter-spacing: -0.02em;">
                Review<span style="color: #E53935;">Lens</span>
            </h1>
            <p style="color: #A1A1AA; font-size: 1.05rem; margin-top: 8px; margin-bottom: 0; max-width: 820px; line-height: 1.5;">
                Turn customer reviews into evidence-backed business reports. Powered by deterministic NLP, verified KPI substitution, and strict guardrails.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------------------------------------------------------------------------
    # Sidebar: Upload, Mapping, & Configuration
    # ---------------------------------------------------------------------------
    with st.sidebar:
        st.markdown("<h3 style='color: #F5F5F5;'>1. Dataset Input</h3>", unsafe_allow_html=True)

        _default_prov = config.llm_provider.strip().lower()
        _provider_options = ["groq", "gemini"]
        if _default_prov == "ollama":
            _provider_options.insert(0, "ollama")
        if st.session_state.get("llm_provider_choice") not in _provider_options:
            st.session_state["llm_provider_choice"] = (
                _default_prov if _default_prov in _provider_options else _provider_options[0]
            )

        def _on_provider_change() -> None:
            # A key for one provider must never be sent to another.
            st.session_state["visitor_api_key"] = ""

        st.selectbox(
            "LLM provider",
            _provider_options,
            key="llm_provider_choice",
            on_change=_on_provider_change,
            format_func=lambda p: {"groq": "Groq", "gemini": "Google Gemini", "ollama": "Ollama (local)"}.get(p, p),
        )
        prov = str(st.session_state["llm_provider_choice"]).strip().lower()
        # Everything downstream (pipeline, manifest, disclosure, rate limits) reads config.llm_provider.
        config = config.model_copy(update={"llm_provider": prov})
        if requires_external_consent(prov):
            st.warning(external_privacy_notice(prov), icon="🔒")

        if requires_byok(prov):
            st.text_input(
                f"Your {prov.title()} API Key (BYOK — session only)",
                type="password",
                key="visitor_api_key",
                help="Stored only in your browser session. Never saved to disk, logs, or shared.",
            )
            if st.session_state.get("visitor_api_key"):
                if st.button("Clear Key", use_container_width=True):
                    st.session_state["visitor_api_key"] = ""

        uploaded_file = st.file_uploader(
            "Upload Review CSV / JSON",
            type=["csv", "json"],
            help="Upload raw reviews containing at least review text and a numeric rating (1-5).",
        )

        sample_btn = st.button("Load Sample Demo Report (325 rows)", use_container_width=True)

        if sample_btn:
            sample_path = Path(__file__).resolve().parent / "data" / "sample_reviews.csv"
            if sample_path.is_file():
                st.session_state["df_raw"] = pd.read_csv(sample_path)
                st.session_state["dataset_signature"] = f"sample_{sample_path.stat().st_size}"
                invalidate_results()
                try:
                    st.session_state["pipeline_result"] = load_sample_demo_result()
                    st.session_state["is_demo_mode"] = True
                    st.success("Loaded pre-generated sample demonstration report (0 live API calls).")
                except Exception as exc:
                    st.error(f"Failed to load pre-generated sample report: {exc}")
            else:
                st.error("data/sample_reviews.csv not found.")

        elif uploaded_file is not None:
            # Detect file change
            sig = f"{uploaded_file.name}_{uploaded_file.size}"
            if st.session_state["dataset_signature"] != sig:
                try:
                    df = load_file(uploaded_file, filename=uploaded_file.name)
                    st.session_state["df_raw"] = df
                    st.session_state["dataset_signature"] = sig
                    invalidate_results()
                except Exception as exc:
                    st.error(f"Failed to load file: {exc}")
                    st.session_state["df_raw"] = None

        df_raw = st.session_state["df_raw"]

        # Column Mapping Area
        mapping: Dict[str, str] = {}
        if df_raw is not None and len(df_raw) > 0:
            st.markdown("---")
            st.markdown("<h3 style='color: #F5F5F5;'>2. Column Mapping</h3>", unsafe_allow_html=True)
            cols = [""] + list(df_raw.columns)
            suggested = suggest_column_mapping(list(df_raw.columns))

            def _get_default_idx(field_name: str) -> int:
                val = suggested.get(field_name)
                return cols.index(val) if val in cols else 0

            # Required columns
            c_text = st.selectbox(
                "Review Text * (Required)",
                options=cols,
                index=_get_default_idx("review_text"),
                help="Column containing review comments or customer feedback.",
            )
            c_rating = st.selectbox(
                "Rating * (Required)",
                options=cols,
                index=_get_default_idx("rating"),
                help="Numeric rating score between 1 and 5.",
            )

            # Optional columns
            c_id = st.selectbox("Review ID (Optional)", options=cols, index=_get_default_idx("review_id"))
            c_pname = st.selectbox("Product Name (Optional)", options=cols, index=_get_default_idx("product_name"))
            c_date = st.selectbox("Review Date (Optional)", options=cols, index=_get_default_idx("review_date"))

            if c_text:
                mapping["review_text"] = c_text
            if c_rating:
                mapping["rating"] = c_rating
            if c_id:
                mapping["review_id"] = c_id
            if c_pname:
                mapping["product_name"] = c_pname
            if c_date:
                mapping["review_date"] = c_date

            # Business context & Filters
            st.markdown("---")
            st.markdown("<h3 style='color: #F5F5F5;'>3. Context & Filters</h3>", unsafe_allow_html=True)
            p_name_input = st.text_input("Product Name", value="Aura Sound X1")
            cat_input = st.text_input("Category", value="Wireless Headphones")
            rep_type = st.selectbox("Report Audience", options=["executive", "product_team", "support_team"], index=0)

            # Optional product filter
            product_filter = None
            if c_pname and c_pname in df_raw.columns:
                unique_prods = ["All Products"] + sorted([str(p) for p in df_raw[c_pname].dropna().unique()])
                selected_prod = st.selectbox("Filter by Product", options=unique_prods, index=0)
                if selected_prod != "All Products":
                    product_filter = selected_prod

            bcontext = BusinessContext(
                product_name=p_name_input or None,
                category=cat_input or None,
                report_type=rep_type,  # type: ignore[arg-type]
            )

            # Explicit consent gate for external providers (P3; privacy notice shown above before upload)
            consent_checked = True
            if requires_external_consent(prov):
                sig_key = str(st.session_state.get("dataset_signature") or "")
                consent_checked = st.checkbox(
                    f"I understand redacted review snippets will be sent to {prov}",
                    value=False,
                    key=f"consent_{prov}_{sig_key}",
                )

            # Primary Action Button
            st.markdown("<div style='margin-top: 20px;'></div>", unsafe_allow_html=True)
            visitor_key = str(st.session_state.get("visitor_api_key") or "")
            run_clicked = st.button(
                "⚡ Generate Report",
                type="primary",
                use_container_width=True,
                disabled=not can_generate_report(prov, consent_checked, visitor_key),
            )
        else:
            run_clicked = False
            bcontext = BusinessContext()

    # ---------------------------------------------------------------------------
    # Main Workspace Area
    # ---------------------------------------------------------------------------
    if df_raw is None or len(df_raw) == 0:
        st.markdown(
            """
            <div style="background-color: #19191C; border: 1px dashed #303036; border-radius: 8px; padding: 48px; text-align: center; margin-top: 16px;">
                <div style="font-size: 2.5rem; margin-bottom: 12px;">📁</div>
                <h3 style="color: #F5F5F5; margin-bottom: 8px;">No Dataset Loaded</h3>
                <p style="color: #A1A1AA; max-width: 480px; margin: 0 auto 20px auto; font-size: 0.95rem;">
                    Upload a review CSV or JSON file from the sidebar, or click <strong>"Load Sample Dataset"</strong> to explore the workflow.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # Dataset Preview Card
    with st.expander("Dataset Inspection & Raw Preview", expanded=(st.session_state["pipeline_result"] is None)):
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Rows", f"{len(df_raw):,}")
        col2.metric("Columns", len(df_raw.columns))
        col3.metric("Data Source", "sample_reviews.csv" if "sample" in str(st.session_state["dataset_signature"]) else "Uploaded File")

        st.dataframe(df_raw.head(5), use_container_width=True)

    # ---------------------------------------------------------------------------
    # Pipeline Execution Trigger
    # ---------------------------------------------------------------------------
    if run_clicked:
        if "review_text" not in mapping or "rating" not in mapping:
            st.error("Please map both required columns ('Review Text' and 'Rating') before running the pipeline.")
        else:
            # Invalidate stale results before starting
            invalidate_results()

            # Apply product filter if selected
            active_df = df_raw.copy()
            if product_filter and c_pname and c_pname in active_df.columns:
                active_df = active_df[active_df[c_pname].astype(str) == product_filter]
                st.info(f"Filtering dataset to product '{product_filter}': {len(active_df)} rows.")
            if len(active_df) > config.max_rows:
                st.info(
                    f"Sampled {config.max_rows} of {len(active_df)} rows (seed 42); results describe the sample."
                )

            # Run with st.status progress indicator
            status_container = st.status("Executing review analysis pipeline...", expanded=True)
            prog_bar = status_container.progress(0.0)

            def _pipeline_progress(stage: str, frac: float) -> None:
                status_container.write(f"**Stage:** {stage} ({int(frac * 100)}%)")
                prog_bar.progress(frac)

            try:
                visitor_llm = (
                    build_visitor_llm(prov, st.session_state.get("visitor_api_key", ""), config)
                    if requires_byok(prov)
                    else None
                )
                result = run_pipeline(
                    df=active_df,
                    mapping=mapping,
                    config=config,
                    business_context=bcontext,
                    progress_cb=_pipeline_progress,
                    llm=visitor_llm,
                )
                st.session_state["pipeline_result"] = result
                st.session_state["run_error"] = None
                st.session_state["run_exception"] = None
                status_container.update(
                    label="Pipeline execution completed successfully!",
                    state="complete",
                    expanded=False,
                )
            except Exception as exc:
                partial_res = getattr(exc, "partial_result", None)
                if partial_res is not None:
                    st.session_state["pipeline_result"] = partial_res
                handle_pipeline_error(exc, config=config, status_container=status_container)

    # Display error banner if failed
    if st.session_state["run_error"]:
        st.error(f"Pipeline Execution Failed: {st.session_state['run_error']}", icon="🚨")
        orig_exc = st.session_state.get("run_exception")
        if orig_exc is not None:
            with st.expander("Technical Error Details (Debug)", expanded=False):
                st.markdown(f"**Error Type:** `{type(orig_exc).__name__}`")
                st.code(st.session_state["run_error"], language="text")

    # ---------------------------------------------------------------------------
    # Results Workspace Tabs
    # ---------------------------------------------------------------------------
    result: Optional[PipelineResult] = st.session_state["pipeline_result"]
    if result is not None:
        st.markdown("<div style='margin-top: 24px;'></div>", unsafe_allow_html=True)

        tab_overview, tab_report, tab_priority, tab_quality, tab_manifest = st.tabs(
            [
                "📊 Executive Overview",
                "📄 Report & Evidence (F1)",
                "🎯 Priority Matrix (F3)",
                "🛡️ Verification & Quality",
                "🔍 Run Manifest & Export",
            ]
        )

        # Tab 1: Executive Overview
        with tab_overview:
            st.markdown("<h3 style='color: #F5F5F5; margin-bottom: 16px;'>Executive Metric Highlights</h3>", unsafe_allow_html=True)

            kpis = result.payload.kpis
            avg_rating = kpis.display("rating.average") if kpis.has("rating.average") else "N/A"
            rating_n = kpis.get("rating.average").n if kpis.has("rating.average") else None
            pos_pct = kpis.display("sentiment.pct.positive") if kpis.has("sentiment.pct.positive") else "N/A"
            neg_pct = kpis.display("sentiment.pct.negative") if kpis.has("sentiment.pct.negative") else "N/A"

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Average Rating", avg_rating, help=f"Denominator: {rating_n} reviews" if rating_n else None)
            m2.metric("Positive Sentiment", pos_pct)
            m3.metric("Negative Sentiment", neg_pct)
            m4.metric("Verified Claims", f"{result.verification.verified}/{result.verification.total_claims}")

            st.markdown("<div style='margin-top: 24px;'></div>", unsafe_allow_html=True)

            # Top themes summary cards
            col_pos, col_neg = st.columns(2)
            with col_pos:
                st.markdown(
                    """
                    <div style="background-color: #19191C; border: 1px solid #303036; border-radius: 8px; padding: 16px 20px;">
                        <h4 style="color: #10B981; margin: 0 0 10px 0;">Top Strengths (Protect)</h4>
                    """,
                    unsafe_allow_html=True,
                )
                strengths = [a for a in result.payload.aspects if a.quadrant and a.quadrant.value == "protect_strength"]
                if strengths:
                    for a in strengths:
                        st.markdown(f"- **{a.label}**: {a.mention_pct:.1f}% mentions ({a.positive_pct:.1f}% positive)")
                else:
                    st.caption("No aspects in protect_strength quadrant.")
                st.markdown("</div>", unsafe_allow_html=True)

            with col_neg:
                st.markdown(
                    """
                    <div style="background-color: #19191C; border: 1px solid #303036; border-radius: 8px; padding: 16px 20px;">
                        <h4 style="color: #E53935; margin: 0 0 10px 0;">Top Complaints (Fix First)</h4>
                    """,
                    unsafe_allow_html=True,
                )
                fix_first = [a for a in result.payload.aspects if a.quadrant and a.quadrant.value == "fix_first"]
                if fix_first:
                    for a in fix_first:
                        st.markdown(f"- **{a.label}**: {a.negative_pct:.1f}% negative ({a.priority_pct:.1f}% priority score)")
                else:
                    st.caption("No aspects currently classified in fix_first quadrant.")
                st.markdown("</div>", unsafe_allow_html=True)

        # Tab 2: Report Preview & Evidence Viewer (Feature F1)
        with tab_report:
            render_report_preview(
                report=result.report,
                kpi_store=result.payload.kpis,
                payload=result.payload,
                verification=result.verification,
                structural_issues=result.structural_issues,
            )

        # Tab 3: Aspect Priority Matrix (Feature F3)
        with tab_priority:
            render_priority_section(result.payload.aspects)

        # Tab 4: Verification & Quality
        with tab_quality:
            st.markdown("<h3 style='color: #F5F5F5; margin-bottom: 12px;'>Guardrail Audit & Data Quality</h3>", unsafe_allow_html=True)
            ds = result.payload.dataset_summary

            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Accepted Rows", f"{ds.accepted_rows:,}")
            q2.metric("Excluded Rows", f"{ds.excluded_rows:,}")
            q3.metric("Duplicate Rows", f"{ds.duplicate_rows:,}")
            q4.metric("Dropped Claims", f"{result.report.dropped_claims_count}")

            if result.report.warnings:
                st.markdown("<div style='margin-top: 16px;'></div>", unsafe_allow_html=True)
                st.markdown("<h4 style='color: #F5F5F5;'>Data Hygiene & Unsupported Claim Removal Warnings</h4>", unsafe_allow_html=True)
                for w in result.report.warnings:
                    st.info(w, icon="ℹ️")

            if ds.warnings:
                st.markdown("<div style='margin-top: 16px;'></div>", unsafe_allow_html=True)
                st.markdown("<h4 style='color: #F5F5F5;'>Dataset Quality Warnings</h4>", unsafe_allow_html=True)
                for w in ds.warnings:
                    st.warning(w, icon="⚠️")

            st.markdown("<div style='margin-top: 16px;'></div>", unsafe_allow_html=True)
            st.markdown("<h4 style='color: #F5F5F5;'>Language & PII Redaction Summary</h4>", unsafe_allow_html=True)
            c_l, c_p = st.columns(2)
            with c_l:
                st.write("**Detected Languages:**", ds.language_counts)
            with c_p:
                st.write("**Redacted PII Items:**", ds.pii_redactions)

        # Tab 5: Run Manifest & Export
        with tab_manifest:
            st.markdown("<h3 style='color: #F5F5F5; margin-bottom: 12px;'>Run Reproducibility Manifest</h3>", unsafe_allow_html=True)
            m_dict = result.manifest.model_dump(mode="json")
            st.json(m_dict)


if __name__ == "__main__":
    main()
