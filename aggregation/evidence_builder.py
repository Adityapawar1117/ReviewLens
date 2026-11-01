"""Traceable evidence collection and EvidencePayload creation."""
from __future__ import annotations

import json
from collections import defaultdict
from datetime import date
from typing import Any, Dict, List, Optional, Set, Tuple

from analytics.aspects import AspectMention
from analytics.priority import priority_note
from config.settings import AppSettings
from core.contracts import (
    AspectStat,
    BusinessContext,
    DatasetSummary,
    EvidenceItem,
    EvidencePayload,
    KPIStore,
    KPIValue,
    MethodNotes,
    ProcessingStatus,
    ReviewRecord,
    Sentiment,
)

_POLARITY_ORDER: List[Sentiment] = [
    Sentiment.POSITIVE,
    Sentiment.NEGATIVE,
    Sentiment.NEUTRAL,
]


def format_snippet(clause: str, max_chars: int = 200) -> str:
    """Normalize whitespace and truncate clause at max_chars on a word boundary with an ellipsis."""
    normalized = " ".join(clause.split())
    if len(normalized) <= max_chars:
        return normalized

    truncated = normalized[:max_chars]
    last_space = truncated.rfind(" ")
    if last_space > 0:
        return truncated[:last_space] + "..."
    return truncated + "..."


def build_evidence_items(
    records: List[ReviewRecord],
    aspects: List[AspectStat],
    mentions: List[AspectMention],
    max_items: int = 150,
) -> Tuple[List[EvidenceItem], List[AspectStat], Optional[str]]:
    """Select evidence items, assign deterministic EV#### IDs, and link to AspectStat examples.

    If total items exceed max_items:
      1. Deterministically reduce examples per polarity from 3 -> 2 -> 1.
      2. If still exceeding, drop evidence items for aspects with the lowest priority_pct
         (ties broken by aspect_id ascending). Dropped aspects remain in the returned
         AspectStat list with example_evidence_ids empty.

    Returns:
      (evidence_items, updated_aspects, trim_warning_message_or_None)
    """
    record_by_id = {
        r.review_id: r
        for r in records
        if r.processing_status == ProcessingStatus.VALID
    }

    # Group mentions by aspect_id and polarity
    # mentions_map[aspect_id][polarity] = List[AspectMention]
    mentions_map: Dict[str, Dict[Sentiment, List[AspectMention]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for m in mentions:
        if m.review_id not in record_by_id:
            continue
        mentions_map[m.aspect_id][m.polarity].append(m)

    # Sort each candidate list by confidence descending, then review_id ascending
    for asp_id, pol_map in mentions_map.items():
        for pol, candidate_list in pol_map.items():
            candidate_list.sort(
                key=lambda item: (
                    -(item.confidence if item.confidence is not None else 0.0),
                    item.review_id,
                )
            )

    sorted_aspects = sorted(aspects, key=lambda a: a.aspect_id)

    # Determine max examples per polarity (k: 3 -> 2 -> 1)
    k = 3
    trim_warning: Optional[str] = None

    def count_total(limit_k: int, active_aspect_ids: Set[str]) -> int:
        total = 0
        for a in sorted_aspects:
            if a.aspect_id in active_aspect_ids:
                for pol in _POLARITY_ORDER:
                    total += min(limit_k, len(mentions_map[a.aspect_id][pol]))
        return total

    active_aspect_ids = {a.aspect_id for a in sorted_aspects}

    if count_total(3, active_aspect_ids) > max_items:
        if count_total(2, active_aspect_ids) <= max_items:
            k = 2
            trim_warning = f"Evidence items reduced to 2 examples per polarity to fit max_items ({max_items})."
        elif count_total(1, active_aspect_ids) <= max_items:
            k = 1
            trim_warning = f"Evidence items reduced to 1 example per polarity to fit max_items ({max_items})."
        else:
            k = 1
            # Drop aspects with lowest priority_pct (ties broken by aspect_id ascending)
            drop_candidates = sorted(
                sorted_aspects,
                key=lambda a: (a.priority_pct, a.aspect_id),
            )
            dropped_names = []
            for a in drop_candidates:
                active_aspect_ids.remove(a.aspect_id)
                dropped_names.append(a.label)
                if count_total(1, active_aspect_ids) <= max_items:
                    break
            trim_warning = (
                f"Evidence items capped at {max_items}; reduced to 1 example per polarity "
                f"and dropped evidence for lowest priority aspect(s): {', '.join(dropped_names)}."
            )

    # Collect selected mentions in deterministic order:
    # 1. aspects sorted alphabetically by aspect_id
    # 2. polarities in order: positive, negative, neutral
    # 3. ranked candidates
    evidence_items: List[EvidenceItem] = []
    aspect_example_ids: Dict[str, List[str]] = defaultdict(list)
    counter = 1

    for a in sorted_aspects:
        if a.aspect_id not in active_aspect_ids:
            continue
        for pol in _POLARITY_ORDER:
            candidates = mentions_map[a.aspect_id][pol][:k]
            for m in candidates:
                ev_id = f"EV{counter:04d}"
                counter += 1

                rec = record_by_id[m.review_id]
                clean_snippet = format_snippet(m.clause_text, max_chars=200)

                item = EvidenceItem(
                    evidence_id=ev_id,
                    review_id=m.review_id,
                    aspect_id=m.aspect_id,
                    polarity=m.polarity,
                    rating=rec.rating,
                    snippet=clean_snippet,
                )
                evidence_items.append(item)
                aspect_example_ids[a.aspect_id].append(ev_id)

    # Update AspectStat example_evidence_ids using model_copy (immutable)
    updated_aspects = [
        a.model_copy(
            update={"example_evidence_ids": aspect_example_ids.get(a.aspect_id, [])}
        )
        for a in aspects
    ]

    return evidence_items, updated_aspects, trim_warning


def build_dataset_summary(
    records: List[ReviewRecord],
    dataset_counts: Dict[str, Any],
    kpi_store: KPIStore,
    aspects: List[AspectStat],
    trim_warning: Optional[str] = None,
) -> DatasetSummary:
    """Construct DatasetSummary with validated counts, date range, and plain-English warnings."""
    total_rows = dataset_counts.get("total_rows", len(records))
    accepted_rows = dataset_counts.get(
        "accepted_rows",
        sum(1 for r in records if r.processing_status == ProcessingStatus.VALID),
    )
    excluded_rows = dataset_counts.get("excluded_rows", total_rows - accepted_rows)
    duplicate_rows = dataset_counts.get("duplicate_rows", 0)
    excluded_reasons = dataset_counts.get("invalid_by_reason", {})
    language_counts = dataset_counts.get("language_counts", {})
    pii_redactions = dataset_counts.get("pii_redactions", {})

    # Extract date range from KPIStore if available
    date_range: Optional[Tuple[date, date]] = None
    if kpi_store.has("dataset.date_start") and kpi_store.has("dataset.date_end"):
        try:
            d_start = date.fromisoformat(str(kpi_store.get("dataset.date_start").value))
            d_end = date.fromisoformat(str(kpi_store.get("dataset.date_end").value))
            date_range = (d_start, d_end)
        except (ValueError, TypeError):
            date_range = None

    warnings: List[str] = []

    # Warning 1: Fewer than 100 accepted reviews
    if accepted_rows < 100:
        warnings.append(
            f"Small sample size: dataset contains {accepted_rows} accepted reviews (fewer than 100)."
        )

    # Warning 2: More than 10% of rows excluded
    if total_rows > 0 and (excluded_rows / total_rows) > 0.10:
        pct = (excluded_rows * 100.0) / total_rows
        warnings.append(
            f"High exclusion rate: {excluded_rows} of {total_rows} reviews ({pct:.1f}%) were excluded (more than 10%)."
        )

    # Warning 3: Non-English rows excluded
    has_non_english_skipped = any(
        r.processing_status == ProcessingStatus.SKIPPED
        and r.status_reason
        and "non-English" in r.status_reason
        for r in records
    )
    if has_non_english_skipped:
        warnings.append("Non-English reviews were excluded from sentiment and aspect analysis.")

    # Warning 4: Low-support aspects
    low_support_aspects = [a for a in aspects if a.low_support]
    if low_support_aspects:
        labels = ", ".join(sorted(a.label for a in low_support_aspects))
        warnings.append(
            f"{len(low_support_aspects)} aspect(s) have low support (fewer than required mentions) "
            f"and are excluded from priority quadrants: {labels}."
        )

    # Warning 5: Fewer than two eligible aspects
    p_note = priority_note(aspects)
    if p_note:
        warnings.append(p_note)

    # Warning 6: Any UNKNOWN sentiment rows among accepted records
    unknown_count = sum(
        1
        for r in records
        if r.processing_status == ProcessingStatus.VALID
        and r.sentiment == Sentiment.UNKNOWN
    )
    if unknown_count > 0:
        warnings.append(f"{unknown_count} accepted review(s) have unknown sentiment.")

    # Warning 7: Evidence trimming warning
    if trim_warning:
        warnings.append(trim_warning)

    return DatasetSummary(
        total_rows=total_rows,
        accepted_rows=accepted_rows,
        excluded_rows=excluded_rows,
        duplicate_rows=duplicate_rows,
        excluded_reasons=excluded_reasons,
        language_counts=language_counts,
        pii_redactions=pii_redactions,
        date_range=date_range,
        warnings=warnings,
    )


def build_evidence_payload(
    records: List[ReviewRecord],
    aspects: List[AspectStat],
    mentions: List[AspectMention],
    kpi_store: KPIStore,
    dataset_counts: Dict[str, Any],
    business_context: BusinessContext,
    settings: AppSettings,
    max_items: int = 150,
) -> EvidencePayload:
    """Assemble a validated, compact EvidencePayload for the report generation layer.

    - Uses only VALID records.
    - Validates no duplicate review_ids exist among VALID records.
    - Evidence snippets are formatted strictly from cleaned review_text.
    - Adds method.sentiment_backend and method.sentiment_model to kpi_store if missing.
    """
    valid_records = [
        r for r in records if r.processing_status == ProcessingStatus.VALID
    ]

    # Validate duplicate review_id among VALID records
    seen_ids: Set[str] = set()
    dup_ids: List[str] = []
    for r in valid_records:
        if r.review_id in seen_ids:
            if r.review_id not in dup_ids:
                dup_ids.append(r.review_id)
        else:
            seen_ids.add(r.review_id)

    if dup_ids:
        sample = dup_ids[:5]
        raise ValueError(
            f"Duplicate review_id values found in valid records: {sample}"
        )

    # Build evidence items and update aspects
    evidence_items, updated_aspects, trim_warning = build_evidence_items(
        records=valid_records,
        aspects=aspects,
        mentions=mentions,
        max_items=max_items,
    )

    # Ensure method text KPIs exist in kpi_store
    backend = settings.sentiment_backend
    model_name = "vader" if backend.lower() == "vader" else settings.sentiment_model

    if not kpi_store.has("method.sentiment_backend"):
        kpi_store.add(
            KPIValue(
                key="method.sentiment_backend",
                label="Sentiment Backend",
                value=backend,
                unit="text",
            )
        )
    if not kpi_store.has("method.sentiment_model"):
        kpi_store.add(
            KPIValue(
                key="method.sentiment_model",
                label="Sentiment Model",
                value=model_name,
                unit="text",
            )
        )

    # Build MethodNotes
    min_sup_val = settings.min_aspect_mentions
    if kpi_store.has("method.min_support"):
        try:
            min_sup_val = int(kpi_store.get("method.min_support").value)
        except (ValueError, TypeError):
            pass

    method_notes = MethodNotes(
        sentiment_backend=backend,
        sentiment_model=model_name,
        sentiment_labels_source="pretrained model applied to review text only",
        aspect_method="keyword lexicon + clause-level sentiment",
        min_support=min_sup_val,
        ci_method="Wilson 95%",
    )

    # Build DatasetSummary
    summary = build_dataset_summary(
        records=records,
        dataset_counts=dataset_counts,
        kpi_store=kpi_store,
        aspects=updated_aspects,
        trim_warning=trim_warning,
    )

    # Ensure dataset PII redactions KPI exists in kpi_store
    if not kpi_store.has("dataset.pii_redactions"):
        pii_total = sum(summary.pii_redactions.values()) if summary.pii_redactions else 0
        kpi_store.add(
            KPIValue(
                key="dataset.pii_redactions",
                label="PII Redactions",
                value=pii_total,
                unit="count",
                n=summary.total_rows,
            )
        )

    return EvidencePayload(
        dataset_summary=summary,
        kpis=kpi_store,
        aspects=updated_aspects,
        evidence_items=evidence_items,
        business_context=business_context,
        method_notes=method_notes,
    )


def slice_payload(
    payload: EvidencePayload,
    kpi_refs: List[str],
    aspect_ids: List[str],
    evidence_ids: List[str],
) -> Dict[str, Any]:
    """Slice EvidencePayload down to only the requested KPIs, aspects, and evidence items.

    Raises ValueError listing every unknown kpi_ref, aspect_id, or evidence_id.
    """
    unknown_kpis = [k for k in kpi_refs if not payload.kpis.has(k)]

    known_aspect_ids = {a.aspect_id for a in payload.aspects}
    unknown_aspects = [aid for aid in aspect_ids if aid not in known_aspect_ids]

    known_evidence_ids = {e.evidence_id for e in payload.evidence_items}
    unknown_evidence = [eid for eid in evidence_ids if eid not in known_evidence_ids]

    errors: List[str] = []
    if unknown_kpis:
        errors.append(f"Unknown kpi_refs: {unknown_kpis}")
    if unknown_aspects:
        errors.append(f"Unknown aspect_ids: {unknown_aspects}")
    if unknown_evidence:
        errors.append(f"Unknown evidence_ids: {unknown_evidence}")

    if errors:
        raise ValueError("; ".join(errors))

    aspect_id_set = set(aspect_ids)
    selected_aspects = [a for a in payload.aspects if a.aspect_id in aspect_id_set]

    # Include requested evidence items plus example items from selected aspects
    needed_ev_ids = set(evidence_ids) | {
        eid for a in selected_aspects for eid in a.example_evidence_ids
    }
    selected_evidence = [
        e for e in payload.evidence_items if e.evidence_id in needed_ev_ids
    ]

    kpi_catalog_entries = [
        {
            "key": k,
            "label": payload.kpis.get(k).label,
            "value": payload.kpis.display(k),
        }
        for k in kpi_refs
    ]

    return {
        "kpi_catalog": kpi_catalog_entries,
        "aspects": selected_aspects,
        "evidence_items": selected_evidence,
    }


def payload_prompt_parts(payload: EvidencePayload) -> Dict[str, str]:
    """Return compact JSON strings matching the prompt template placeholders in llm/prompts.py.

    aspects_json contains only aspect_id, label, quadrant, low_support, and existing kpi_keys
    (no raw numbers), preventing the LLM from copying or inventing raw metrics.
    """
    aspects_data: List[Dict[str, Any]] = []
    for a in payload.aspects:
        prefix = f"aspect.{a.aspect_id}."
        kpi_keys = [
            k for k in sorted(payload.kpis.values.keys()) if k.startswith(prefix)
        ]
        aspects_data.append(
            {
                "aspect_id": a.aspect_id,
                "label": a.label,
                "quadrant": a.quadrant.value if a.quadrant else None,
                "low_support": a.low_support,
                "kpi_keys": kpi_keys,
            }
        )

    evidence_catalog_data: List[Dict[str, str]] = [
        {
            "evidence_id": e.evidence_id,
            "aspect_id": e.aspect_id,
            "polarity": e.polarity.value,
        }
        for e in sorted(payload.evidence_items, key=lambda x: x.evidence_id)
    ]

    return {
        "business_context_json": json.dumps(
            payload.business_context.model_dump(),
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ),
        "dataset_summary_json": json.dumps(
            payload.dataset_summary.model_dump(mode="json"),
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ),
        "kpi_catalog_json": json.dumps(
            payload.kpis.catalog(),
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ),
        "aspects_json": json.dumps(
            aspects_data,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ),
        "evidence_catalog_json": json.dumps(
            evidence_catalog_data,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ),
    }
