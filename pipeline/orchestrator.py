"""End-to-end pipeline orchestrator connecting ingestion to report rendering."""
from __future__ import annotations

import datetime as dt
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import pandas as pd
from pydantic import BaseModel, Field

from aggregation.evidence_builder import build_evidence_payload
from analytics.aspects import analyze_aspects
from analytics.kpi_builder import build_kpi_store
from analytics.priority import calculate_priority_matrix
from config.settings import AppSettings
from core.contracts import (
    BusinessContext,
    EvidencePayload,
    ProcessingStatus,
    ReviewRecord,
    RunManifest,
    Sentiment,
)
from guardrails.factuality_checker import verify_report
from ingestion.schema_mapper import apply_column_mapping
from ingestion.validator import validate_raw_dataframe
from llm.errors import CallBudgetTracker, DailyTokenBudget
from llm.factory import get_llm
from llm.outline_generator import generate_outline
from llm.report_generator import generate_full_report
from llm.schemas import GuardrailIssue, Report, ReportOutline, VerificationSummary
from pipeline.cache import purge_expired_cache
from pipeline.manifest import build_run_manifest
from preprocessing.status_tracker import process_records
from sentiment.predict import predict_sentiment

logger = logging.getLogger(__name__)


class PipelineResult(BaseModel):
    """Result of a completed pipeline run."""

    payload: EvidencePayload
    outline: ReportOutline
    report: Report
    verification: VerificationSummary
    manifest: RunManifest
    structural_issues: List[GuardrailIssue] = Field(default_factory=list)


def dataframe_to_review_records(
    df_validated: pd.DataFrame,
    business_context: Optional[BusinessContext] = None,
) -> List[ReviewRecord]:
    """Convert a validated DataFrame into a list of ReviewRecord domain contracts."""
    records: List[ReviewRecord] = []

    for idx, row in df_validated.iterrows():
        # Review ID: use column or sequential fallback
        raw_id = row.get("review_id")
        rid = str(raw_id).strip() if (pd.notna(raw_id) and str(raw_id).strip()) else f"R{idx+1:04d}"

        # Review Text
        raw_text = row.get("review_text")
        text = str(raw_text) if pd.notna(raw_text) else None

        # Rating numeric
        rating = row.get("rating_numeric")

        # Product name / id
        pid_raw = row.get("product_id")
        pid = str(pid_raw).strip() if (pd.notna(pid_raw) and str(pid_raw).strip()) else None

        pname_raw = row.get("product_name")
        if pd.notna(pname_raw) and str(pname_raw).strip():
            pname = str(pname_raw).strip()
        elif business_context and business_context.product_name:
            pname = business_context.product_name
        else:
            pname = None

        # Review date
        date_val: Optional[dt.date] = None
        raw_date = row.get("review_date")
        if pd.notna(raw_date):
            if isinstance(raw_date, dt.date):
                date_val = raw_date
            elif isinstance(raw_date, dt.datetime):
                date_val = raw_date.date()
            else:
                date_str = str(raw_date).strip()
                try:
                    date_val = dt.date.fromisoformat(date_str)
                except ValueError:
                    pass

        status = ProcessingStatus(row.get("processing_status", ProcessingStatus.VALID.value))
        reason = row.get("status_reason")
        status_reason = str(reason) if (pd.notna(reason) and str(reason).strip()) else None

        records.append(
            ReviewRecord(
                review_id=rid,
                review_text=text,
                rating=rating,
                product_id=pid,
                product_name=pname,
                review_date=date_val,
                processing_status=status,
                status_reason=status_reason,
            )
        )

    return records


def run_pipeline(
    df: pd.DataFrame,
    mapping: Dict[str, str],
    config: AppSettings,
    business_context: BusinessContext,
    progress_cb: Optional[Callable[[str, float], None]] = None,
    *,
    sentiment_fn: Optional[Callable[[List[str]], List[Tuple[Sentiment, float]]]] = None,
    llm: Optional[Any] = None,
    lexicon_path: Optional[Union[str, Path]] = None,
) -> PipelineResult:
    """Run the complete review analysis and report generation workflow.

    Coordinates:
    1. Ingestion: column mapping and DataFrame row validation.
    2. Preprocessing: cleaning, language detection, deduplication, and PII redaction.
    3. Sentiment: predictions on valid records.
    4. Analytics: aspect extraction, priority matrix, and KPI calculation.
    5. Evidence: compact payload construction.
    6. LLM: Stage 1 outline and Stage 2 section generation.
    7. Guardrails: schema, numeric, evidence, and factuality verification.
    8. Manifest: reproducibility manifest generation.

    Returns:
      PipelineResult containing all typed outputs and verification details.
    """
    if df is None or len(df) == 0:
        raise ValueError("Input DataFrame is empty; cannot run pipeline.")

    def _notify(stage_name: str, fraction: float) -> None:
        if progress_cb:
            progress_cb(stage_name, fraction)

    # 1. Ingestion & Column Mapping
    _notify("Mapping and validating columns", 0.10)
    try:
        df_mapped = apply_column_mapping(df, mapping)
    except Exception as exc:
        logger.error("Column mapping failed: %s", exc)
        raise ValueError(f"Column mapping failed: {exc}") from exc

    sampled_warning: Optional[str] = None
    if len(df_mapped) > config.max_rows:
        orig_rows = len(df_mapped)
        df_mapped = df_mapped.sample(n=config.max_rows, random_state=42).reset_index(drop=True)
        sampled_warning = (
            f"Sampled {config.max_rows} of {orig_rows} rows (seed 42); results describe the sample."
        )
        logger.info(sampled_warning)

    df_validated, _ = validate_raw_dataframe(df_mapped)
    raw_records = dataframe_to_review_records(df_validated, business_context=business_context)

    # 2. Preprocessing & PII Redaction
    _notify("Preprocessing and redacting PII", 0.25)
    processed_records, prep_summary = process_records(raw_records, config=config)

    # P2: Truncate review text for aspect/model input only (KPI counts/denominators unchanged)
    truncation_warning: Optional[str] = None
    truncated_count = 0
    max_chars = getattr(config, "max_review_chars", 2000)
    if max_chars and max_chars > 0:
        for idx, rec in enumerate(processed_records):
            if rec.processing_status == ProcessingStatus.VALID and rec.review_text and len(rec.review_text) > max_chars:
                processed_records[idx] = rec.model_copy(
                    update={"review_text": rec.review_text[:max_chars]}
                )
                truncated_count += 1
    if truncated_count > 0:
        truncation_warning = (
            f"Truncated {truncated_count} review(s) to {max_chars} characters for aspect/model input; "
            "rating and review-count KPIs use full counts."
        )
        logger.info(truncation_warning)

    accepted_rows = prep_summary.get("accepted_rows", 0)
    if accepted_rows == 0:
        raise ValueError(
            "Dataset contains zero valid records after validation and preprocessing; "
            "cannot proceed with sentiment analysis and report generation."
        )

    # 3. Sentiment Classification
    _notify("Classifying review sentiment", 0.40)
    valid_indices = [
        i for i, r in enumerate(processed_records)
        if r.processing_status == ProcessingStatus.VALID
    ]
    valid_texts = [processed_records[i].review_text or "" for i in valid_indices]

    if sentiment_fn is not None:
        predictions = sentiment_fn(valid_texts)
    else:
        predictions = predict_sentiment(
            valid_texts,
            backend=config.sentiment_backend,
            model_name=config.sentiment_model,
            batch_size=config.sentiment_batch_size,
        )

    if len(predictions) != len(valid_indices):
        raise RuntimeError(
            f"Sentiment predictor returned {len(predictions)} results for {len(valid_indices)} texts."
        )

    for idx, (sent, conf) in zip(valid_indices, predictions):
        processed_records[idx] = processed_records[idx].model_copy(
            update={"sentiment": sent, "sentiment_confidence": conf}
        )

    # 4. Aspect Sentiment & Priority Matrix
    _notify("Extracting aspects and priority matrix", 0.55)
    effective_lexicon = (
        Path(lexicon_path)
        if lexicon_path is not None
        else Path(__file__).resolve().parents[1] / "config" / "aspect_lexicon.yaml"
    )

    if not effective_lexicon.is_file():
        raise FileNotFoundError(f"Aspect lexicon file not found at: {effective_lexicon}")

    def _clause_sentiment_fn(clauses: List[str]) -> List[Tuple[Sentiment, float]]:
        if sentiment_fn is not None:
            return sentiment_fn(clauses)
        return predict_sentiment(
            clauses,
            backend=config.sentiment_backend,
            model_name=config.sentiment_model,
            batch_size=config.sentiment_batch_size,
        )

    aspect_stats, mentions = analyze_aspects(
        records=processed_records,
        lexicon_path=effective_lexicon,
        sentiment_fn=_clause_sentiment_fn,
        min_mentions=config.min_aspect_mentions,
        min_share=config.min_aspect_share,
    )

    aspects = calculate_priority_matrix(
        aspects=aspect_stats,
        accepted_count=accepted_rows,
        threshold_pct=config.priority_negative_pct_threshold,
    )

    # 5. KPI Store & Evidence Building
    _notify("Assembling KPI store and evidence payload", 0.65)
    kpi_store = build_kpi_store(
        records=processed_records,
        aspects=aspects,
        min_support_count=config.min_aspect_mentions,
    )

    payload = build_evidence_payload(
        records=processed_records,
        aspects=aspects,
        mentions=mentions,
        kpi_store=kpi_store,
        dataset_counts=prep_summary,
        business_context=business_context,
        settings=config,
        max_items=150,
    )
    extra_warnings = [w for w in (sampled_warning, truncation_warning) if w]
    if extra_warnings:
        payload.dataset_summary.warnings.extend(extra_warnings)

    # 6. Stage 1 LLM Outline Generation
    _notify("Generating report outline", 0.75)
    if llm is None and config.llm_provider.lower() == "ollama":
        from llm.factory import check_llm_health
        check_llm_health(config)
    target_llm = (
        llm
        if llm is not None
        else get_llm(
            provider=config.llm_provider,
            temperature=0.0,
            timeout=config.llm_timeout_seconds,
        )
    )

    prov_name = config.llm_provider.strip().lower()
    model_name = str(
        getattr(
            target_llm,
            "model",
            getattr(target_llm, "model_name", getattr(config, f"{prov_name}_model", "unknown")),
        )
    )
    if prov_name == "ollama":
        payload.method_notes.llm_disclosure = f"Report generated locally using Ollama ({model_name})."
    else:
        payload.method_notes.llm_disclosure = (
            f"Report generated using {prov_name} ({model_name}). Redacted review snippets are sent to "
            f"{prov_name} to write the report. Redaction is partial: emails, URLs, handles and phone "
            "numbers are masked; names, addresses and order numbers are not. Do not upload personal or confidential data."
        )

    effective_cache_dir = config.cache_dir if config.cache_enabled else None
    if effective_cache_dir is not None:
        purge_expired_cache(effective_cache_dir, ttl_hours=config.cache_ttl_hours)

    budget = CallBudgetTracker(
        max_calls=config.llm_max_calls_per_report,
        tpm_limit=config.effective_tpm_limit(),
        max_output_tokens=config.llm_max_output_tokens,
    )
    inter_call_delay = config.effective_inter_call_delay()

    tpd_limit = config.effective_tpd_limit() if config.cache_enabled else None
    daily_budget = DailyTokenBudget(config.cache_dir) if tpd_limit is not None else None
    if daily_budget is not None:
        estimated_report_tokens = 15000 + 11 * min(config.llm_max_output_tokens, 1000)
        daily_budget.check_before_report(
            prov_name,
            model_name,
            estimated_report_tokens,
            tpd_limit,
        )

    try:
        try:
            outline = generate_outline(
                payload=payload,
                llm=target_llm,
                max_retries=config.llm_max_retries,
                cache_dir=effective_cache_dir,
                budget=budget,
                inter_call_delay_seconds=inter_call_delay,
                progress_cb=progress_cb,
                cache_ttl_hours=config.cache_ttl_hours,
            )
        except Exception as exc:
            logger.error("Report outline generation failed: %s", exc)
            try:
                setattr(exc, "failed_stage", "outline_generation")
            except Exception:
                pass
            raise

        # 7. Stage 2 LLM Section Writing
        _notify("Writing report sections", 0.85)
        try:
            report = generate_full_report(
                outline=outline,
                payload=payload,
                llm=target_llm,
                max_retries=config.llm_max_retries,
                cache_dir=effective_cache_dir,
                settings=config,
                budget=budget,
                inter_call_delay_seconds=inter_call_delay,
                progress_cb=progress_cb,
            )
            if extra_warnings:
                report.warnings.extend(extra_warnings)
        except Exception as exc:
            logger.error("Report section writing failed: %s", exc)
            partial_rep = getattr(exc, "partial_report", None)
            if partial_rep is not None:
                try:
                    p_verif, p_struct = verify_report(partial_rep, payload)
                    p_manifest = build_run_manifest(
                        dataset_bytes=df,
                        row_count=len(df),
                        column_mapping=mapping,
                        config=config,
                        llm_model=partial_rep.llm_model,
                    )
                    setattr(
                        exc,
                        "partial_result",
                        PipelineResult(
                            payload=payload,
                            outline=outline,
                            report=partial_rep,
                            verification=p_verif,
                            manifest=p_manifest,
                            structural_issues=p_struct,
                        ),
                    )
                except Exception as partial_exc:
                    logger.warning("Failed to assemble partial result: %s", partial_exc)
            raise
    finally:
        logger.info(
            "Report LLM token total: provider=%s model=%s calls=%d prompt_tokens=%d "
            "completion_tokens=%d reasoning_tokens=%d total_tokens=%d",
            prov_name,
            model_name,
            budget.calls_made,
            budget.total_prompt_tokens,
            budget.total_completion_tokens,
            budget.total_reasoning_tokens,
            budget.total_tokens_used,
        )
        if daily_budget is not None and budget.total_tokens_used > 0:
            daily_budget.add_usage(prov_name, model_name, budget.total_tokens_used)

    # 8. Guardrail Verification
    _notify("Verifying guardrails and claims", 0.95)
    verification_summary, structural_issues = verify_report(report, payload)

    # 9. Run Manifest
    manifest = build_run_manifest(
        dataset_bytes=df,
        row_count=len(df),
        column_mapping=mapping,
        config=config,
        llm_model=report.llm_model,
    )

    # 10. Pipeline Complete
    _notify("Pipeline completed successfully", 1.00)

    return PipelineResult(
        payload=payload,
        outline=outline,
        report=report,
        verification=verification_summary,
        manifest=manifest,
        structural_issues=structural_issues,
    )
