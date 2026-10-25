"""Stage 2 section-by-section report generation with retry loops and validation."""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, List, Optional, Union

from aggregation.evidence_builder import slice_payload
from core.contracts import EvidencePayload
from llm.chains import create_section_chain, get_section_parser
from llm.prompts import PROMPT_VERSION, RETRY_FEEDBACK_TEMPLATE, SECTION_PROMPT
from llm.schemas import OutlineSection, Report, ReportOutline, ReportSection
from pipeline.cache import compute_prompt_hash, get_cached_llm_response, set_cached_llm_response

logger = logging.getLogger(__name__)

_PLACEHOLDER_REGEX = re.compile(r"\[\[kpi:([a-z0-9_.]+)\]\]")


def validate_section_references(
    section: ReportSection,
    payload: EvidencePayload,
    section_spec: Optional[OutlineSection] = None,
) -> List[str]:
    """Validate that all KPI keys, placeholders, and evidence IDs cited in the section exist in the payload.

    Returns a list of error strings; empty if all references are valid.
    """
    errors: List[str] = []

    if section_spec is not None and section.section_id != section_spec.section_id:
        errors.append(
            f"Generated section_id '{section.section_id.value}' does not match expected '{section_spec.section_id.value}'"
        )

    known_evidence = payload.evidence_id_set()

    for claim in section.claims:
        cid = claim.claim_id

        # 1. Check KPI refs
        unknown_kpis = [k for k in claim.kpi_refs if not payload.kpis.has(k)]
        if unknown_kpis:
            errors.append(f"Claim '{cid}' references unknown KPI keys: {unknown_kpis}")

        # 2. Check Evidence IDs
        unknown_evs = [eid for eid in claim.evidence_ids if eid not in known_evidence]
        if unknown_evs:
            errors.append(f"Claim '{cid}' references unknown evidence IDs: {unknown_evs}")

        # 3. Check [[kpi:key]] placeholders in text
        placeholders = _PLACEHOLDER_REGEX.findall(claim.text)
        unknown_placeholders = [pk for pk in placeholders if not payload.kpis.has(pk)]
        if unknown_placeholders:
            errors.append(
                f"Claim '{cid}' contains unknown placeholder KPI keys in text: {unknown_placeholders}"
            )

    return errors


def generate_section(
    section_spec: OutlineSection,
    payload: EvidencePayload,
    llm: Any,
    max_retries: int = 2,
    cache_dir: Optional[Union[str, Path]] = None,
) -> ReportSection:
    """Generate a single report section with structured claims and placeholders.

    Retries on parsing or reference validation errors up to `max_retries`.
    Caches valid sections if `cache_dir` is provided.
    """
    sliced = slice_payload(
        payload=payload,
        kpi_refs=section_spec.kpi_refs,
        aspect_ids=section_spec.aspect_ids,
        evidence_ids=section_spec.evidence_ids,
    )

    # Format aspects JSON without raw numbers (same contract as payload_prompt_parts)
    aspects_data: List[dict] = []
    for a in sliced["aspects"]:
        prefix = f"aspect.{a.aspect_id}."
        kpi_keys = [k for k in sorted(payload.kpis.values.keys()) if k.startswith(prefix)]
        aspects_data.append(
            {
                "aspect_id": a.aspect_id,
                "label": a.label,
                "quadrant": a.quadrant.value if a.quadrant else None,
                "low_support": a.low_support,
                "kpi_keys": kpi_keys,
            }
        )

    format_instructions = get_section_parser().get_format_instructions()

    inputs = {
        "section_spec_json": json.dumps(section_spec.model_dump(), indent=2),
        "kpi_catalog_json": json.dumps(sliced["kpi_catalog"], indent=2),
        "aspects_json": json.dumps(aspects_data, indent=2),
        "evidence_json": json.dumps([e.model_dump() for e in sliced["evidence_items"]], indent=2),
        "error_feedback": "",
        "format_instructions": format_instructions,
    }

    # Model and provider identification for cache key
    provider = getattr(llm, "_llm_type", getattr(llm, "name", "unknown"))
    model = getattr(llm, "model", getattr(llm, "model_name", "unknown"))

    cache_payload_data = {
        "section_id": section_spec.section_id.value,
        "kpi_refs": sorted(section_spec.kpi_refs),
        "aspect_ids": sorted(section_spec.aspect_ids),
        "evidence_ids": sorted(section_spec.evidence_ids),
    }

    cache_key = compute_prompt_hash(
        provider=str(provider),
        model=str(model),
        prompt_version=PROMPT_VERSION,
        prompt_text=SECTION_PROMPT,
        schema_version="ReportSection-v1",
        payload_data=cache_payload_data,
    )

    if cache_dir:
        cached_str = get_cached_llm_response(cache_dir, cache_key)
        if cached_str is not None:
            try:
                cached_section = ReportSection.model_validate_json(cached_str)
                ref_errors = validate_section_references(cached_section, payload, section_spec)
                if not ref_errors:
                    logger.info(
                        "Cache hit for section '%s' (key=%s)",
                        section_spec.section_id.value,
                        cache_key,
                    )
                    return cached_section
                logger.warning(
                    "Cached section '%s' failed validation: %s; treating as miss",
                    section_spec.section_id.value,
                    ref_errors,
                )
            except Exception as exc:
                logger.warning(
                    "Failed to validate cached section '%s': %s; treating as miss",
                    section_spec.section_id.value,
                    exc,
                )

    problems_str = ""
    for attempt in range(max_retries + 1):
        if attempt == 0:
            inputs["error_feedback"] = ""
        else:
            logger.info(
                "Retrying section '%s' generation (attempt %d of %d)",
                section_spec.section_id.value,
                attempt,
                max_retries,
            )
            inputs["error_feedback"] = RETRY_FEEDBACK_TEMPLATE.format(problems=problems_str)

        chain = create_section_chain(llm)

        try:
            section: ReportSection = chain.invoke(inputs)
            ref_errors = validate_section_references(section, payload, section_spec)
            if ref_errors:
                problems_str = "\n".join(ref_errors)
                logger.warning(
                    "Section '%s' reference validation failed on attempt %d: %s",
                    section_spec.section_id.value,
                    attempt,
                    problems_str,
                )
                if attempt == max_retries:
                    raise ValueError(
                        f"Section '{section_spec.section_id.value}' failed reference validation after {max_retries + 1} attempts:\n{problems_str}"
                    )
                continue

            # Success: persist to cache and return
            if cache_dir:
                set_cached_llm_response(
                    cache_dir, cache_key, section.model_dump_json(indent=2)
                )
            return section

        except Exception as exc:
            if attempt == max_retries:
                logger.error(
                    "Section '%s' retry limit reached: %s",
                    section_spec.section_id.value,
                    exc,
                )
                raise ValueError(
                    f"Section '{section_spec.section_id.value}' retry limit reached after {max_retries + 1} attempts: {exc}"
                ) from exc
            problems_str = str(exc)
            logger.warning(
                "Section '%s' parsing/generation error on attempt %d: %s",
                section_spec.section_id.value,
                attempt,
                problems_str,
            )

    raise RuntimeError(
        f"Unexpected exit from section '{section_spec.section_id.value}' retry loop"
    )


def generate_full_report(
    outline: ReportOutline,
    payload: EvidencePayload,
    llm: Any,
    max_retries: int = 2,
    cache_dir: Optional[Union[str, Path]] = None,
) -> Report:
    """Iterate through all outline sections to assemble the complete Report."""
    sections: List[ReportSection] = []
    for sec_spec in outline.sections:
        sec = generate_section(
            section_spec=sec_spec,
            payload=payload,
            llm=llm,
            max_retries=max_retries,
            cache_dir=cache_dir,
        )
        sections.append(sec)

    model_name = getattr(llm, "model", getattr(llm, "model_name", "unknown"))
    return Report(
        sections=sections,
        prompt_version=PROMPT_VERSION,
        llm_model=str(model_name),
    )
