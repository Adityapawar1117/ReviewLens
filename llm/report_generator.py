"""Stage 2 section-by-section report generation with retry loops and validation."""
from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from aggregation.evidence_builder import slice_payload
from core.contracts import EvidenceItem, EvidencePayload
from llm.chains import create_section_chain
from llm.errors import (
    FATAL_OR_NETWORK_ERRORS,
    CallBudgetTracker,
    invoke_with_retry,
)
from llm.prompts import (
    COMPACT_SECTION_FORMAT,
    PROMPT_VERSION,
    RETRY_FEEDBACK_TEMPLATE,
    SECTION_PROMPT,
)
from llm.schemas import (
    Claim,
    ClaimType,
    OutlineSection,
    Report,
    ReportOutline,
    ReportSection,
    SectionId,
)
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


def _extract_json_dict(text: str) -> Optional[Dict[str, Any]]:
    """Attempt to extract and parse a JSON dictionary from a model completion string."""
    text_clean = text.strip()
    if text_clean.startswith("```json"):
        text_clean = text_clean[7:]
    elif text_clean.startswith("```"):
        text_clean = text_clean[3:]
    if text_clean.endswith("```"):
        text_clean = text_clean[:-3]
    text_clean = text_clean.strip()

    try:
        data = json.loads(text_clean)
        if isinstance(data, dict):
            return data
    except Exception:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            data = json.loads(text[start : end + 1])
            if isinstance(data, dict):
                return data
        except Exception:
            pass

    return None


def format_clean_retry_feedback(
    claim_errors: List[str],
    allowed_kpis: List[str],
    allowed_evidence: List[str],
    sec_name: str,
) -> str:
    """Format clean retry feedback containing only claim errors and allowed references (no completion dumps or URLs)."""
    lines = [
        "Your previous answer was rejected for these specific claim errors:",
    ]
    for err in claim_errors:
        lines.append(f"- {err}")
    lines.append("")
    lines.append(f"Permitted KPI keys for section '{sec_name}': {sorted(allowed_kpis)}")
    if allowed_evidence:
        lines.append(f"Permitted evidence IDs for section '{sec_name}': {sorted(allowed_evidence)}")
    else:
        lines.append(f"No review evidence IDs are permitted for section '{sec_name}' (evidence_ids must be []).")
    lines.append("")
    lines.append("Instructions to fix:")
    lines.append("1. Non-method claims must cite at least one permitted KPI key or permitted evidence ID.")
    lines.append("2. Copy permitted KPI keys and evidence IDs exactly; do not invent references.")
    lines.append("3. If a claim cannot be supported by permitted keys/evidence, omit it.")
    return "\n".join(lines)


def get_permitted_keys_and_evidence(
    payload: EvidencePayload,
    section_spec: Optional[OutlineSection],
) -> Tuple[set[str], set[str]]:
    """Determine permitted KPI keys and evidence IDs for a section."""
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
        effective_sec_kpi_refs = get_effective_section_kpi_refs(section_spec, payload)
        aspect_kpi_keys = {
            k
            for a in payload.aspects
            if a.aspect_id in aspect_set
            for k in payload.kpis.values.keys()
            if k.startswith(f"aspect.{a.aspect_id}.")
        }
        permitted_kpis = (set(effective_sec_kpi_refs) | aspect_kpi_keys) & set(payload.kpis.values.keys())
    else:
        permitted_evidence = known_payload_evidence
        permitted_kpis = set(payload.kpis.values.keys())
    return permitted_kpis, permitted_evidence


def validate_single_claim_references(
    claim: Claim,
    permitted_kpis: set[str],
    permitted_evidence: set[str],
    sec_name: str,
) -> List[str]:
    """Validate references for a single claim, returning list of error strings."""
    errors: List[str] = []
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


def cap_section_evidence(
    evidence_items: List[EvidenceItem],
    priority_ids: List[str],
    max_items: int,
) -> List[EvidenceItem]:
    """Cap evidence items to `max_items`, prioritizing `priority_ids` and balanced polarity per aspect."""
    if max_items <= 0 or not evidence_items:
        return []
    if len(evidence_items) <= max_items:
        return list(evidence_items)

    by_id = {e.evidence_id: e for e in evidence_items}
    selected: List[EvidenceItem] = []
    seen: set[str] = set()

    for eid in priority_ids:
        if eid in by_id and eid not in seen:
            selected.append(by_id[eid])
            seen.add(eid)
            if len(selected) >= max_items:
                return selected

    # Group remaining items by (aspect_id, polarity) and round-robin for balanced coverage
    buckets: Dict[Tuple[str, str], List[EvidenceItem]] = {}
    for item in sorted(evidence_items, key=lambda x: x.evidence_id):
        if item.evidence_id in seen:
            continue
        key = (item.aspect_id, item.polarity.value)
        buckets.setdefault(key, []).append(item)

    bucket_keys = sorted(buckets.keys())
    while len(selected) < max_items and bucket_keys:
        next_keys: List[Tuple[str, str]] = []
        for k in bucket_keys:
            if len(selected) >= max_items:
                break
            q = buckets[k]
            if q:
                item = q.pop(0)
                selected.append(item)
                seen.add(item.evidence_id)
                if q:
                    next_keys.append(k)
        bucket_keys = next_keys

    return selected


def validate_section_references(
    section: ReportSection,
    payload: EvidencePayload,
    section_spec: Optional[OutlineSection] = None,
    permitted_evidence_override: Optional[set[str]] = None,
) -> List[str]:
    """Validate that all KPI keys, placeholders, and evidence IDs cited in the section exist in the payload and are permitted for this section.

    Returns a list of error strings; empty if all references are valid.
    """
    errors: List[str] = []

    if section_spec is not None and section.section_id != section_spec.section_id:
        errors.append(
            f"Generated section_id '{section.section_id.value}' does not match expected '{section_spec.section_id.value}'"
        )

    permitted_kpis, permitted_evidence = get_permitted_keys_and_evidence(payload, section_spec)
    if permitted_evidence_override is not None:
        permitted_evidence = permitted_evidence_override
    sec_name = section.section_id.value

    for claim in section.claims:
        errors.extend(
            validate_single_claim_references(
                claim=claim,
                permitted_kpis=permitted_kpis,
                permitted_evidence=permitted_evidence,
                sec_name=sec_name,
            )
        )

    return errors


def generate_section(
    section_spec: OutlineSection,
    payload: EvidencePayload,
    llm: Any,
    max_retries: int = 2,
    cache_dir: Optional[Union[str, Path]] = None,
    *,
    budget: Optional[CallBudgetTracker] = None,
    inter_call_delay_seconds: float = 0.0,
    progress_cb: Optional[Callable[[str, float], None]] = None,
    progress_fraction: float = 0.85,
    sleep_fn: Callable[[float], None] = time.sleep,
    max_evidence_items: int = 8,
    cache_ttl_hours: Optional[int] = None,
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

    capped_evidence = cap_section_evidence(
        sliced["evidence_items"],
        section_spec.evidence_ids,
        max_evidence_items,
    )
    capped_evidence_ids = {e.evidence_id for e in capped_evidence}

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
        for e in sorted(capped_evidence, key=lambda x: x.evidence_id)
    ]

    inputs = {
        "section_spec_json": json.dumps(section_spec.model_dump(), ensure_ascii=False, separators=(",", ":")),
        "current_section_id": section_spec.section_id.value,
        "kpi_catalog_json": json.dumps(sliced["kpi_catalog"], ensure_ascii=False, separators=(",", ":")),
        "allowed_kpi_keys_json": json.dumps(allowed_kpi_keys, separators=(",", ":")),
        "aspects_json": json.dumps(aspects_data, ensure_ascii=False, separators=(",", ":")),
        "evidence_json": json.dumps([e.model_dump() for e in capped_evidence], ensure_ascii=False, separators=(",", ":")),
        "evidence_catalog_json": json.dumps(
            evidence_catalog_data,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ),
        "error_feedback": "",
        "format_instructions": COMPACT_SECTION_FORMAT,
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
        cached_str = get_cached_llm_response(cache_dir, cache_key, ttl_hours=cache_ttl_hours)
        if cached_str is not None:
            try:
                cached_section = ReportSection.model_validate_json(cached_str)
                ref_errors = validate_section_references(
                    cached_section,
                    payload,
                    section_spec,
                    permitted_evidence_override=capped_evidence_ids,
                )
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
    sec_name = section_spec.section_id.value
    permitted_kpis, _ = get_permitted_keys_and_evidence(payload, section_spec)
    permitted_evidence = capped_evidence_ids

    for attempt in range(max_retries + 1):
        if attempt == 0:
            inputs["error_feedback"] = ""
        else:
            logger.info(
                "Retrying section '%s' generation (attempt %d of %d)",
                sec_name,
                attempt,
                max_retries,
            )
            inputs["error_feedback"] = RETRY_FEEDBACK_TEMPLATE.format(problems=problems_str)

        chain = create_section_chain(llm)

        try:
            section: ReportSection = invoke_with_retry(
                chain,
                inputs,
                stage="section_generation",
                section_id=sec_name,
                provider=str(provider),
                model=str(model),
                max_retries=max_retries,
                budget=budget,
                inter_call_delay_seconds=inter_call_delay_seconds,
                progress_cb=progress_cb,
                progress_fraction=progress_fraction,
                sleep_fn=sleep_fn,
            )
            ref_errors = validate_section_references(
                section,
                payload,
                section_spec,
                permitted_evidence_override=capped_evidence_ids,
            )
            if not ref_errors:
                if cache_dir:
                    set_cached_llm_response(
                        cache_dir, cache_key, section.model_dump_json(indent=2)
                    )
                return section

            # Reference validation failed on a parsed ReportSection
            if attempt < max_retries:
                problems_str = format_clean_retry_feedback(
                    claim_errors=ref_errors,
                    allowed_kpis=allowed_kpi_keys,
                    allowed_evidence=sorted(permitted_evidence),
                    sec_name=sec_name,
                )
                logger.warning(
                    "Section '%s' reference validation failed on attempt %d: %s",
                    sec_name,
                    attempt,
                    problems_str,
                )
                continue

            # attempt == max_retries: Graceful degradation for claim-level reference errors
            valid_claims: List[Claim] = []
            dropped_count = 0
            for cl in section.claims:
                cl_errs = validate_single_claim_references(cl, permitted_kpis, permitted_evidence, sec_name)
                if not cl_errs:
                    valid_claims.append(cl)
                else:
                    dropped_count += 1
                    logger.debug("Dropped unsupported claim '%s' from section '%s'", cl.claim_id, sec_name)

            warnings: List[str] = []
            if valid_claims:
                warnings.append(f"{dropped_count} unsupported claim(s) removed from '{sec_name}'.")
                return ReportSection(
                    section_id=section_spec.section_id,
                    title=section.title,
                    claims=valid_claims,
                    dropped_claims_count=dropped_count,
                    warnings=warnings,
                )
            else:
                warnings.append(f"Section '{sec_name}' had zero valid claims and has been flagged for human review.")
                placeholder_claim = Claim(
                    claim_id=f"{sec_name}-01",
                    text=f"[REVIEW REQUIRED] All proposed claims in section '{sec_name}' lacked verified evidence or KPI support and were removed; this section is flagged for review.",
                    claim_type=ClaimType.METHOD,
                    kpi_refs=[],
                    evidence_ids=[],
                )
                return ReportSection(
                    section_id=section_spec.section_id,
                    title=section.title,
                    claims=[placeholder_claim],
                    dropped_claims_count=dropped_count,
                    warnings=warnings,
                )

        except Exception as exc:
            if isinstance(exc, FATAL_OR_NETWORK_ERRORS):
                raise
            if _is_connection_error(exc):
                logger.error(
                    "LLM connection error generating section '%s': %s",
                    sec_name,
                    exc,
                )
                raise ConnectionError(
                    f"LLM endpoint unreachable while generating section '{sec_name}': {exc}"
                ) from exc

            raw_text = getattr(exc, "llm_output", None) or str(exc)
            parsed_dict = _extract_json_dict(raw_text)

            # Condition 1: Malformed JSON, missing section_id or wrong types must still retry, then fail
            if parsed_dict is None or not isinstance(parsed_dict, dict):
                if attempt == max_retries:
                    logger.error("Section '%s' retry limit reached: malformed JSON (%s)", sec_name, exc)
                    raise ValueError(
                        f"Section '{sec_name}' retry limit reached after {max_retries + 1} attempts: malformed JSON ({exc})"
                    ) from exc
                problems_str = format_clean_retry_feedback(
                    claim_errors=["Malformed JSON: output could not be parsed as valid JSON."],
                    allowed_kpis=allowed_kpi_keys,
                    allowed_evidence=sorted(permitted_evidence),
                    sec_name=sec_name,
                )
                continue

            sec_id_val = parsed_dict.get("section_id")
            if sec_id_val != sec_name:
                if attempt == max_retries:
                    logger.error("Section '%s' retry limit reached: invalid section_id '%s'", sec_name, sec_id_val)
                    raise ValueError(
                        f"Section '{sec_name}' retry limit reached after {max_retries + 1} attempts: invalid section_id '{sec_id_val}'"
                    ) from exc
                problems_str = format_clean_retry_feedback(
                    claim_errors=[f"Invalid section_id: expected '{sec_name}', got '{sec_id_val}'."],
                    allowed_kpis=allowed_kpi_keys,
                    allowed_evidence=sorted(permitted_evidence),
                    sec_name=sec_name,
                )
                continue

            raw_claims = parsed_dict.get("claims")
            if not isinstance(raw_claims, list):
                if attempt == max_retries:
                    logger.error("Section '%s' retry limit reached: 'claims' is not a list", sec_name)
                    raise ValueError(
                        f"Section '{sec_name}' retry limit reached after {max_retries + 1} attempts: 'claims' is not a list"
                    ) from exc
                problems_str = format_clean_retry_feedback(
                    claim_errors=["'claims' must be a JSON array of claim objects."],
                    allowed_kpis=allowed_kpi_keys,
                    allowed_evidence=sorted(permitted_evidence),
                    sec_name=sec_name,
                )
                continue

            # Validate each claim individually using Claim model and reference checker
            valid_claims: List[Claim] = []
            claim_errors: List[str] = []
            dropped_count = 0

            for idx, c_data in enumerate(raw_claims):
                cid = c_data.get("claim_id", f"{sec_name}-{idx+1:02d}") if isinstance(c_data, dict) else f"{sec_name}-{idx+1:02d}"
                if not isinstance(c_data, dict):
                    claim_errors.append(f"Claim #{idx+1} is not a valid JSON object.")
                    dropped_count += 1
                    continue
                try:
                    c_obj = Claim.model_validate(c_data)
                    c_ref_errs = validate_single_claim_references(c_obj, permitted_kpis, permitted_evidence, sec_name)
                    if c_ref_errs:
                        claim_errors.extend(c_ref_errs)
                        dropped_count += 1
                        logger.debug("Dropped unsupported claim '%s' from section '%s'", cid, sec_name)
                    else:
                        valid_claims.append(c_obj)
                except Exception as c_val_exc:
                    err_msg = str(c_val_exc)
                    if "needs at least one kpi_ref or evidence_id" in err_msg:
                        claim_errors.append(f"Claim '{cid}': non-method claim lacks supporting kpi_refs or evidence_ids.")
                    else:
                        claim_errors.append(f"Claim '{cid}': {err_msg}")
                    dropped_count += 1
                    logger.debug("Dropped unsupported claim '%s' from section '%s'", cid, sec_name)

            if attempt < max_retries:
                problems_str = format_clean_retry_feedback(
                    claim_errors=claim_errors if claim_errors else [str(exc)],
                    allowed_kpis=allowed_kpi_keys,
                    allowed_evidence=sorted(permitted_evidence),
                    sec_name=sec_name,
                )
                logger.warning(
                    "Section '%s' parsing/claim validation failed on attempt %d: %s",
                    sec_name,
                    attempt,
                    problems_str,
                )
                continue

            # attempt == max_retries: Graceful degradation for claim-level support failures
            title = str(parsed_dict.get("title", section_spec.title))
            warnings: List[str] = []
            if valid_claims:
                warnings.append(f"{dropped_count} unsupported claim(s) removed from '{sec_name}'.")
                degraded_section = ReportSection(
                    section_id=section_spec.section_id,
                    title=title,
                    claims=valid_claims,
                    dropped_claims_count=dropped_count,
                    warnings=warnings,
                )
                logger.warning(
                    "Section '%s' degraded after %d attempts: kept %d valid claims, dropped %d",
                    sec_name,
                    max_retries + 1,
                    len(valid_claims),
                    dropped_count,
                )
                return degraded_section
            else:
                warnings.append(f"Section '{sec_name}' had zero valid claims and has been flagged for human review.")
                placeholder_claim = Claim(
                    claim_id=f"{sec_name}-01",
                    text=f"[REVIEW REQUIRED] All proposed claims in section '{sec_name}' lacked verified evidence or KPI support and were removed; this section is flagged for review.",
                    claim_type=ClaimType.METHOD,
                    kpi_refs=[],
                    evidence_ids=[],
                )
                placeholder_section = ReportSection(
                    section_id=section_spec.section_id,
                    title=title,
                    claims=[placeholder_claim],
                    dropped_claims_count=dropped_count,
                    warnings=warnings,
                )
                logger.warning(
                    "Section '%s' had 0 valid claims after %d attempts; flagged for review",
                    sec_name,
                    max_retries + 1,
                )
                return placeholder_section

    raise RuntimeError(
        f"Unexpected exit from section '{section_spec.section_id.value}' retry loop"
    )


def _build_partial_report(
    completed_sections: List[ReportSection],
    remaining_specs: List[OutlineSection],
    model_name: str,
    total_dropped: int,
    warnings: List[str],
    failure_reason: str,
) -> Report:
    """Build a partial Report preserving completed sections and flagging un-generated ones."""
    all_sections = list(completed_sections)
    for spec in remaining_specs:
        sec_name = spec.section_id.value
        placeholder = Claim(
            claim_id=f"{sec_name}-01",
            text=f"[NOT GENERATED] Section '{sec_name}' was not generated ({failure_reason}).",
            claim_type=ClaimType.METHOD,
            kpi_refs=[],
            evidence_ids=[],
        )
        all_sections.append(
            ReportSection(
                section_id=spec.section_id,
                title=spec.title,
                claims=[placeholder],
                dropped_claims_count=0,
                warnings=[f"Section '{sec_name}' was not generated: {failure_reason}"],
            )
        )
    all_warnings = list(warnings) + [
        f"Partial report: {len(completed_sections)} of {len(completed_sections) + len(remaining_specs)} sections generated ({failure_reason})."
    ]
    return Report(
        sections=all_sections,
        prompt_version=PROMPT_VERSION,
        llm_model=str(model_name),
        warnings=all_warnings,
        dropped_claims_count=total_dropped,
        needs_human_review=True,
    )


def generate_full_report(
    outline: ReportOutline,
    payload: EvidencePayload,
    llm: Any,
    max_retries: int = 2,
    cache_dir: Optional[Union[str, Path]] = None,
    settings: Optional[Any] = None,
    *,
    budget: Optional[CallBudgetTracker] = None,
    inter_call_delay_seconds: Optional[float] = None,
    progress_cb: Optional[Callable[[str, float], None]] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Report:
    """Iterate through all outline sections to assemble the complete Report."""
    if settings is None:
        from config.settings import get_settings
        settings = get_settings()

    if budget is None:
        budget = CallBudgetTracker(max_calls=getattr(settings, "llm_max_calls_per_report", 40))

    if inter_call_delay_seconds is not None:
        effective_delay = max(0.0, float(inter_call_delay_seconds))
    elif hasattr(settings, "effective_inter_call_delay"):
        effective_delay = settings.effective_inter_call_delay()
    else:
        effective_delay = 0.0

    model_name = getattr(llm, "model", getattr(llm, "model_name", "unknown"))

    sections: List[ReportSection] = []
    total_dropped = 0
    all_warnings: List[str] = []
    total_secs = max(1, len(outline.sections))

    max_ev = getattr(settings, "llm_max_evidence_per_section", 8)
    ttl_hours = getattr(settings, "cache_ttl_hours", None)
    for idx, sec_spec in enumerate(outline.sections):
        frac = 0.85 + 0.09 * (idx / total_secs)
        try:
            sec = generate_section(
                section_spec=sec_spec,
                payload=payload,
                llm=llm,
                max_retries=max_retries,
                cache_dir=cache_dir,
                budget=budget,
                inter_call_delay_seconds=effective_delay,
                progress_cb=progress_cb,
                progress_fraction=frac,
                sleep_fn=sleep_fn,
                max_evidence_items=max_ev,
                cache_ttl_hours=ttl_hours,
            )
        except Exception as exc:
            partial_rep = _build_partial_report(
                completed_sections=sections,
                remaining_specs=outline.sections[idx:],
                model_name=str(model_name),
                total_dropped=total_dropped,
                warnings=all_warnings,
                failure_reason=f"{type(exc).__name__}: {exc}",
            )
            try:
                setattr(exc, "partial_report", partial_rep)
                setattr(exc, "failed_stage", "section_generation")
                setattr(exc, "failed_section_id", sec_spec.section_id.value)
            except Exception:
                pass
            raise
        sections.append(sec)
        total_dropped += sec.dropped_claims_count
        all_warnings.extend(sec.warnings)

    total_valid = sum(
        len([c for c in s.claims if not c.text.startswith("[REVIEW REQUIRED]")])
        for s in sections
    )
    total_proposed = total_valid + total_dropped
    drop_pct = (total_dropped / total_proposed * 100.0) if total_proposed > 0 else 0.0

    has_zero_valid_section = any(
        any(c.text.startswith("[REVIEW REQUIRED]") for c in s.claims)
        for s in sections
    )
    threshold_pct = getattr(settings, "dropped_claims_review_threshold_pct", 30.0)
    needs_review = has_zero_valid_section or (drop_pct > threshold_pct)

    if has_zero_valid_section:
        all_warnings.append("Report flagged for human review: one or more sections had zero valid claims.")
    if drop_pct > threshold_pct:
        all_warnings.append(
            f"Report flagged for human review: {total_dropped} of {total_proposed} claims ({drop_pct:.1f}%) were dropped, exceeding the {threshold_pct:.1f}% threshold."
        )

    return Report(
        sections=sections,
        prompt_version=PROMPT_VERSION,
        llm_model=str(model_name),
        warnings=all_warnings,
        dropped_claims_count=total_dropped,
        needs_human_review=needs_review,
    )
