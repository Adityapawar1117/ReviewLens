"""Stage 2 section-by-section report generation with retry loops and validation."""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from aggregation.evidence_builder import slice_payload
from core.contracts import EvidencePayload
from llm.chains import create_section_chain, get_section_parser
from llm.prompts import PROMPT_VERSION, RETRY_FEEDBACK_TEMPLATE, SECTION_PROMPT
from llm.schemas import OutlineSection, Report, ReportOutline, ReportSection, SectionId
from pipeline.cache import compute_prompt_hash, get_cached_llm_response, set_cached_llm_response

logger = logging.getLogger(__name__)

_PLACEHOLDER_REGEX = re.compile(r"\[\[kpi:([a-z0-9_.]+)\]\]")


def _is_connection_error(exc: BaseException) -> bool:
    """Return True if exc or its causes indicate an unreachable network/endpoint."""
    try:
        import httpx
        httpx_connect = (httpx.ConnectError, httpx.ConnectTimeout)
    except ImportError:
        httpx_connect = ()

    conn_types = (ConnectionError, ConnectionRefusedError) + httpx_connect
    cur: Optional[BaseException] = exc
    while cur is not None:
        if isinstance(cur, conn_types):
            return True
        cur = cur.__cause__ or cur.__context__

    exc_str = str(exc).lower()
    return any(sig in exc_str for sig in ("connection refused", "winerror 10013", "connecterror"))


def get_effective_section_kpi_refs(
    section_spec: OutlineSection,
    payload: EvidencePayload,
) -> List[str]:
    """Return effective KPI keys permitted for a section, including section-specific canonical defaults.

    Only adds keys that already exist in the KPI store.
    """
    refs = list(section_spec.kpi_refs)
    if section_spec.section_id == SectionId.EXECUTIVE_SUMMARY and not refs:
        defaults = [
            "dataset.total_rows",
            "dataset.accepted_rows",
            "rating.average",
            "sentiment.pct.positive",
            "sentiment.pct.negative",
        ]
        refs.extend(k for k in defaults if payload.kpis.has(k))
    elif section_spec.section_id == SectionId.POSITIVE_THEMES:
        for k in ("sentiment.pct.positive", "rating.average"):
            if payload.kpis.has(k) and k not in refs:
                refs.append(k)
    elif section_spec.section_id == SectionId.NEGATIVE_THEMES:
        if payload.kpis.has("sentiment.pct.negative") and "sentiment.pct.negative" not in refs:
            refs.append("sentiment.pct.negative")
    elif section_spec.section_id == SectionId.METHODOLOGY:
        for k in ("dataset.total_rows", "dataset.accepted_rows"):
            if payload.kpis.has(k) and k not in refs:
                refs.append(k)
    return refs


def validate_section_references(
    section: ReportSection,
    payload: EvidencePayload,
    section_spec: Optional[OutlineSection] = None,
) -> List[str]:
    """Validate that all KPI keys, placeholders, and evidence IDs cited in the section exist in the payload and are permitted for this section.

    Returns a list of error strings; empty if all references are valid.
    """
    errors: List[str] = []

    if section_spec is not None and section.section_id != section_spec.section_id:
        errors.append(
            f"Generated section_id '{section.section_id.value}' does not match expected '{section_spec.section_id.value}'"
        )

    # Determine permitted evidence IDs for this section
    known_payload_evidence = payload.evidence_id_set()
    if section_spec is not None:
        aspect_set = set(section_spec.aspect_ids)
        aspect_ev_ids = {
            eid
            for a in payload.aspects
            if a.aspect_id in aspect_set
            for eid in a.example_evidence_ids
        }
        permitted_evidence = (set(section_spec.evidence_ids) | aspect_ev_ids) & known_payload_evidence
    else:
        permitted_evidence = known_payload_evidence

    # Determine permitted KPI keys for this section
    if section_spec is not None:
        effective_sec_kpi_refs = get_effective_section_kpi_refs(section_spec, payload)
        aspect_set = set(section_spec.aspect_ids)
        aspect_kpi_keys = {
            k
            for a in payload.aspects
            if a.aspect_id in aspect_set
            for k in payload.kpis.values.keys()
            if k.startswith(f"aspect.{a.aspect_id}.")
        }
        permitted_kpis = (set(effective_sec_kpi_refs) | aspect_kpi_keys) & set(payload.kpis.values.keys())
    else:
        permitted_kpis = set(payload.kpis.values.keys())

    sec_name = section.section_id.value

    for claim in section.claims:
        cid = claim.claim_id

        # 1. Check KPI refs against permitted_kpis
        unknown_kpis = [k for k in claim.kpi_refs if k not in permitted_kpis]
        if unknown_kpis:
            hints: List[str] = []
            for k in unknown_kpis:
                if k in ("review_count", "total_reviews"):
                    if "dataset.total_rows" in permitted_kpis:
                        hints.append("for review count, use 'dataset.total_rows'")
                    else:
                        hints.append("'review_count' does not exist; use 'dataset.total_rows' if available or omit")
                elif k == "rating_impact":
                    hints.append(
                        "bare 'rating_impact' does not exist; use full dotted form like "
                        "'aspect.<aspect_id>.rating_impact' if permitted for this section, or leave kpi_refs empty"
                    )
                elif k in ("aspect_count", "aspect_impact"):
                    hints.append(f"'{k}' does not exist in the KPI catalog; omit this unsupported claim")
                elif f"dataset.{k}" in permitted_kpis:
                    hints.append(f"did you mean 'dataset.{k}'?")
                elif k in ("date_range", "dataset.date_range"):
                    hints.append("use 'dataset.date_start' and/or 'dataset.date_end'")
            hint_str = f" (Hint: {', '.join(hints)})" if hints else ""
            errors.append(
                f"Claim '{cid}' references unknown or unpermitted KPI keys: {unknown_kpis}. "
                f"Exact permitted KPI keys for section '{sec_name}': {sorted(permitted_kpis)}. "
                "Copy keys exactly from this list; if none fit a claim, cite valid evidence IDs and leave kpi_refs empty ([]). "
                f"Never invent bare keys like 'review_count', 'aspect_count', 'aspect_impact', or unprefixed 'rating_impact' (use the full dotted form 'aspect.<aspect_id>.rating_impact' if permitted).{hint_str}"
            )

        # 2. Check Evidence IDs against permitted evidence for this section
        unknown_evs = [eid for eid in claim.evidence_ids if eid not in permitted_evidence]
        if unknown_evs:
            if not permitted_evidence:
                hint = (
                    f"No review evidence is permitted for section '{sec_name}'; "
                    "set evidence_ids to [] for all claims in this section (supporting kpi_refs is sufficient). "
                    "Do NOT cite EV0001, EV0002, or any other ID."
                )
            else:
                hint = (
                    f"Permitted evidence IDs for section '{sec_name}': {sorted(permitted_evidence)}. "
                    "Choose only from these permitted IDs, or set evidence_ids to [] if the claim "
                    "is an aggregate observation. Never invent placeholder IDs like 'evidence_001'."
                )
            errors.append(
                f"Claim '{cid}' references unknown or unpermitted evidence IDs: {unknown_evs}. {hint}"
            )

        # 3. Check [[kpi:key]] placeholders in text
        placeholders = _PLACEHOLDER_REGEX.findall(claim.text)
        unknown_placeholders = [pk for pk in placeholders if pk not in permitted_kpis]
        if unknown_placeholders:
            hints = []
            for pk in unknown_placeholders:
                if pk in ("review_count", "total_reviews"):
                    if "dataset.total_rows" in permitted_kpis:
                        hints.append("for review count, use [[kpi:dataset.total_rows]]")
                    else:
                        hints.append("'review_count' does not exist; omit placeholder")
                elif pk == "rating_impact":
                    hints.append(
                        "bare 'rating_impact' does not exist; use full dotted form like "
                        "'[[kpi:aspect.<aspect_id>.rating_impact]]' if permitted for this section"
                    )
                elif pk in ("aspect_count", "aspect_impact"):
                    hints.append(f"'{pk}' does not exist in the KPI catalog; omit placeholder")
                elif f"dataset.{pk}" in permitted_kpis:
                    hints.append(f"did you mean '[[kpi:dataset.{pk}]]'?")
                elif pk in ("date_range", "dataset.date_range"):
                    hints.append("use '[[kpi:dataset.date_start]]' and/or '[[kpi:dataset.date_end]]'")
            hint_str = f" (Hint: {', '.join(hints)})" if hints else ""
            errors.append(
                f"Claim '{cid}' contains unknown placeholder KPI keys in text: {unknown_placeholders}. "
                f"Exact permitted KPI keys for section '{sec_name}': {sorted(permitted_kpis)}.{hint_str}"
            )

        # 4. Consistency: every placeholder in text must also be declared in claim.kpi_refs
        undeclared_placeholders = [pk for pk in placeholders if pk in permitted_kpis and pk not in claim.kpi_refs]
        if undeclared_placeholders:
            errors.append(
                f"Claim '{cid}' uses placeholder(s) {sorted(undeclared_placeholders)} in text but did not list them in kpi_refs. "
                "Every placeholder key used in text must also appear in the claim's kpi_refs."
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
    effective_kpi_refs = get_effective_section_kpi_refs(section_spec, payload)

    sliced = slice_payload(
        payload=payload,
        kpi_refs=effective_kpi_refs,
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

    allowed_kpi_keys = sorted(
        set(entry["key"] for entry in sliced["kpi_catalog"])
        | {
            k
            for a in sliced["aspects"]
            for k in payload.kpis.values.keys()
            if k.startswith(f"aspect.{a.aspect_id}.")
        }
    )

    evidence_catalog_data: List[Dict[str, Any]] = [
        {
            "evidence_id": e.evidence_id,
            "aspect_id": e.aspect_id,
            "polarity": e.polarity.value if e.polarity else None,
        }
        for e in sorted(sliced["evidence_items"], key=lambda x: x.evidence_id)
    ]

    inputs = {
        "section_spec_json": json.dumps(section_spec.model_dump(), indent=2),
        "current_section_id": section_spec.section_id.value,
        "kpi_catalog_json": json.dumps(sliced["kpi_catalog"], indent=2),
        "allowed_kpi_keys_json": json.dumps(allowed_kpi_keys),
        "aspects_json": json.dumps(aspects_data, indent=2),
        "evidence_json": json.dumps([e.model_dump() for e in sliced["evidence_items"]], indent=2),
        "evidence_catalog_json": json.dumps(
            evidence_catalog_data,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ),
        "error_feedback": "",
        "format_instructions": format_instructions,
    }

    # Model and provider identification for cache key
    provider = getattr(llm, "_llm_type", getattr(llm, "name", "unknown"))
    model = getattr(llm, "model", getattr(llm, "model_name", "unknown"))

    cache_payload_data = {
        "section_id": section_spec.section_id.value,
        "kpi_refs": sorted(effective_kpi_refs),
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
            if _is_connection_error(exc):
                logger.error(
                    "LLM connection error generating section '%s': %s",
                    section_spec.section_id.value,
                    exc,
                )
                raise ConnectionError(
                    f"LLM endpoint unreachable while generating section '{section_spec.section_id.value}': {exc}"
                ) from exc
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
