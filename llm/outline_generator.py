"""Stage 1 report outline generation and retry loop."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, List, Optional, Union

from aggregation.evidence_builder import payload_prompt_parts
from core.contracts import EvidencePayload
from llm.chains import create_outline_chain, get_outline_parser
from llm.prompts import OUTLINE_PROMPT, PROMPT_VERSION, RETRY_FEEDBACK_TEMPLATE
from llm.report_generator import _is_connection_error
from llm.schemas import REQUIRED_SECTIONS, ReportOutline
from pipeline.cache import compute_prompt_hash, get_cached_llm_response, set_cached_llm_response

logger = logging.getLogger(__name__)


def validate_outline_references(outline: ReportOutline, payload: EvidencePayload) -> List[str]:
    """Validate that all KPI keys, aspect IDs, and evidence IDs cited in the outline exist in the payload.

    Returns a list of error strings; empty if all references are valid.
    """
    errors: List[str] = []
    known_aspects = {a.aspect_id for a in payload.aspects}
    known_evidence = payload.evidence_id_set()

    for sec in outline.sections:
        sec_name = sec.section_id.value
        # 1. Check KPI refs
        unknown_kpis = [k for k in sec.kpi_refs if not payload.kpis.has(k)]
        if unknown_kpis:
            hints: List[str] = []
            for k in unknown_kpis:
                prefixed = f"dataset.{k}"
                if payload.kpis.has(prefixed):
                    hints.append(f"did you mean '{prefixed}'?")
                elif k in ("date_range", "dataset.date_range"):
                    hints.append("use 'dataset.date_start' and/or 'dataset.date_end'")
            hint_str = f" (Hint: {', '.join(hints)})" if hints else ""
            errors.append(
                f"Section '{sec_name}' references unknown KPI keys: {unknown_kpis}. "
                f"KPI keys must match the exact 'key' in the KPI catalog (e.g. 'dataset.total_rows', 'rating.average').{hint_str}"
            )

        # 2. Check Aspect IDs
        unknown_asps = [aid for aid in sec.aspect_ids if aid not in known_aspects]
        if unknown_asps:
            errors.append(
                f"Section '{sec_name}' references unknown aspect IDs: {unknown_asps}. "
                f"Allowed aspect IDs: {sorted(known_aspects)}"
            )

        # 3. Check Evidence IDs
        unknown_evs = [eid for eid in sec.evidence_ids if eid not in known_evidence]
        if unknown_evs:
            empty_hint = ""
            from llm.schemas import SectionId
            if sec.section_id in (SectionId.DATASET_OVERVIEW, SectionId.METHODOLOGY, SectionId.EXECUTIVE_SUMMARY):
                empty_hint = " For non-theme/methodology sections, set evidence_ids to []."
            errors.append(
                f"Section '{sec_name}' references unknown evidence IDs: {unknown_evs}. "
                f"Evidence IDs must only be chosen from the Available evidence catalog.{empty_hint}"
            )

    return errors


def generate_outline(
    payload: EvidencePayload,
    llm: Any,
    max_retries: int = 2,
    cache_dir: Optional[Union[str, Path]] = None,
) -> ReportOutline:
    """Generate and validate a ReportOutline using Stage 1 LLM chain.

    Retries on parsing or reference validation errors up to `max_retries`.
    Caches valid outlines if `cache_dir` is provided.
    """
    prompt_parts = payload_prompt_parts(payload)
    required_sections_str = json.dumps([s.value for s in REQUIRED_SECTIONS], indent=2)
    format_instructions = get_outline_parser().get_format_instructions()

    inputs = {
        "required_sections": required_sections_str,
        "business_context_json": prompt_parts["business_context_json"],
        "kpi_catalog_json": prompt_parts["kpi_catalog_json"],
        "aspects_json": prompt_parts["aspects_json"],
        "evidence_catalog_json": prompt_parts["evidence_catalog_json"],
        "dataset_summary_json": prompt_parts["dataset_summary_json"],
        "format_instructions": format_instructions,
    }

    # Model and provider identification for cache key
    provider = getattr(llm, "_llm_type", getattr(llm, "name", "unknown"))
    model = getattr(llm, "model", getattr(llm, "model_name", "unknown"))

    cache_key = compute_prompt_hash(
        provider=str(provider),
        model=str(model),
        prompt_version=PROMPT_VERSION,
        prompt_text=OUTLINE_PROMPT,
        schema_version="ReportOutline-v1",
        payload_data=payload.dataset_summary.model_dump(mode="json"),
    )

    if cache_dir:
        cached_str = get_cached_llm_response(cache_dir, cache_key)
        if cached_str is not None:
            try:
                cached_outline = ReportOutline.model_validate_json(cached_str)
                ref_errors = validate_outline_references(cached_outline, payload)
                if not ref_errors:
                    logger.info("Cache hit for outline (key=%s)", cache_key)
                    return cached_outline
                logger.warning("Cached outline failed validation: %s; treating as miss", ref_errors)
            except Exception as exc:
                logger.warning("Failed to validate cached outline: %s; treating as miss", exc)

    problems_str = ""
    for attempt in range(max_retries + 1):
        if attempt == 0:
            current_prompt_template = OUTLINE_PROMPT
        else:
            logger.info("Retrying outline generation (attempt %d of %d)", attempt, max_retries)
            feedback = RETRY_FEEDBACK_TEMPLATE.format(problems=problems_str).strip()
            # Escape curly braces so LangChain template parser does not treat them as variables
            feedback_escaped = feedback.replace("{", "{{").replace("}", "}}")
            current_prompt_template = f"{OUTLINE_PROMPT}\n\n{feedback_escaped}"

        chain = create_outline_chain(llm, prompt_template=current_prompt_template)

        try:
            outline: ReportOutline = chain.invoke(inputs)
            ref_errors = validate_outline_references(outline, payload)
            if ref_errors:
                problems_str = "\n".join(ref_errors)
                logger.warning(
                    "Outline reference validation failed on attempt %d: %s",
                    attempt,
                    problems_str,
                )
                if attempt == max_retries:
                    raise ValueError(
                        f"Outline generation failed reference validation after {max_retries + 1} attempts:\n{problems_str}"
                    )
                continue

            # Success: persist to cache and return
            if cache_dir:
                set_cached_llm_response(
                    cache_dir, cache_key, outline.model_dump_json(indent=2)
                )
            return outline

        except Exception as exc:
            if _is_connection_error(exc):
                logger.error("LLM connection error during outline generation: %s", exc)
                raise ConnectionError(f"LLM endpoint unreachable during outline generation: {exc}") from exc
            # If exc was already our ValueError from retry exhaustion, re-raise it
            if attempt == max_retries:
                logger.error("Outline generation retry limit reached: %s", exc)
                raise ValueError(
                    f"Outline generation failed after {max_retries + 1} attempts: {exc}"
                ) from exc
            problems_str = str(exc)
            logger.warning(
                "Outline parsing/generation error on attempt %d: %s", attempt, problems_str
            )

    raise RuntimeError("Unexpected exit from outline generation retry loop")
