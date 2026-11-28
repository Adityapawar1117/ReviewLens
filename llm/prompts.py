"""Prompt templates and business rules for the two-stage workflow.

Plain strings with {named} fields so they work with LangChain's PromptTemplate/ChatPromptTemplate
or plain str.format. The templates contain no literal curly braces except the named fields.
Bump PROMPT_VERSION whenever any text here changes (it is part of the cache key and run manifest).
"""

PROMPT_VERSION = "2026-10-v8"

SYSTEM_RULES = """You are a careful business analyst writing a customer-review report.
You only work from the evidence supplied by the application. Follow these rules exactly.

1. NUMBERS. Never type a computed number (count, percentage, average, rating, date range) in digits
   or words. Refer to every quantity only through a placeholder written as [[kpi:KEY]], where KEY is
   copied exactly from the KPI catalog. The application replaces placeholders with verified values.
2. EVIDENCE. Every claim must list the kpi_refs and evidence_ids that support it. Use only keys and
   ids that appear in the supplied input. Never invent a key, an id, a review, or a quote.
3. NO UNSUPPORTED CAUSES. Reviews show what customers say, not why things happen. Do not use causal
   wording such as because, due to, caused by, leads to. Describe patterns and label explanations as
   possibilities worth investigating.
4. COMPARISONS. Only state comparisons that appear in the supplied aspect statistics. A rating_impact
   value is an association between mentioning an aspect and the rating, not proof of cause.
5. LOW SUPPORT. Aspects marked low_support must not be presented as top themes or major findings.
   You may mention them once as having limited evidence.
6. RECOMMENDATIONS. Be practical and specific, phrase them as options to consider, and tie each to
   evidence. Prefer aspects whose quadrant is fix_first, then monitor.
7. PRIVACY. Do not repeat personal data. Do not guess who the reviewers are.
8. FORMAT. Reply with the requested JSON only. No markdown fences, no commentary.
"""

OUTLINE_PROMPT = """Stage 1: propose the report outline.

Required section ids, in this order:
{required_sections}

Business context and report type:
{business_context_json}

KPI catalog (key, label, value):
{kpi_catalog_json}

Aspect statistics (includes low_support flags and quadrants):
{aspects_json}

Available evidence catalog (evidence_id, aspect_id, polarity):
{evidence_catalog_json}

Dataset summary and data-quality warnings:
{dataset_summary_json}

Rules for references in the outline:
1. kpi_refs: Choose ONLY exact canonical keys from the KPI catalog above (e.g. "dataset.total_rows", "dataset.accepted_rows", "dataset.date_start", "dataset.date_end", "rating.average", "sentiment.pct.positive", "aspect.sound.mentions").
   - For "executive_summary", you must select core overview KPI keys from the catalog (such as "dataset.total_rows", "rating.average", "sentiment.pct.positive", "sentiment.pct.negative").
   - For "positive_themes", include "sentiment.pct.positive" and "rating.average" if present in the KPI catalog.
   - For "negative_themes", include "sentiment.pct.negative" if present in the KPI catalog.
   - NEVER use bare summary field names like "total_rows", "accepted_rows", "date_range", "duplicate_rows", "excluded_rows", "language_counts", or "pii_redactions". Note: for date boundaries, the catalog keys are "dataset.date_start" and "dataset.date_end" (there is no "dataset.date_range").
2. evidence_ids: Choose ONLY from the Available evidence catalog above (e.g. "EV0001"). Purely aggregate or methodological sections that do not quote customer reviews (such as "dataset_overview", "methodology_and_limitations", and "executive_summary") must use an empty list []. Sections discussing customer themes or aspects (such as "positive_themes", "negative_themes", "aspect_priority", "risks_and_investigation", "recommendations") must cite relevant available evidence IDs.
3. aspect_ids: Choose ONLY from the aspect_id values in the Aspect statistics above.
   - For "positive_themes", select only 2 to 4 top positive/strength aspects (highest positive_pct).
   - For "negative_themes", select only 2 to 4 top concern/fix_first aspects (highest negative_pct).
   - Do NOT assign all aspects to theme sections.

Task: produce an outline containing every required section id exactly once. For each section give a
clear title, a one-sentence purpose, and the kpi_refs, aspect_ids and evidence_ids that section should
draw on. Choose only from the canonical keys and IDs supplied above. Tailor emphasis to the report type.

{format_instructions}
"""

SECTION_PROMPT = """Stage 2: write one report section.

Section to write (from the approved outline):
{section_spec_json}

Exact section_id for this section: "{current_section_id}"

KPI catalog entries relevant to this section (key, label, value):
{kpi_catalog_json}

Exact permitted KPI keys for this section:
{allowed_kpi_keys_json}

Aspect statistics relevant to this section:
{aspects_json}

Available evidence items relevant to this section (evidence_id, review_id, aspect, polarity, rating, snippet):
{evidence_json}

Permitted evidence catalog for this section (evidence_id, aspect_id, polarity):
{evidence_catalog_json}

Rules for references in section claims:
1. section_id & claim_id:
   - "section_id" MUST be exactly "{current_section_id}".
   - Claim IDs MUST match the pattern "{current_section_id}-01", "{current_section_id}-02", etc.
2. kpi_refs & placeholders:
   - You MUST choose ONLY exact keys from the "Exact permitted KPI keys for this section" list above. Copy keys exactly; if no permitted key fits a claim, leave kpi_refs empty ([]).
   - Every placeholder [[kpi:KEY]] in claim text MUST use an exact key from that list AND that same key MUST also be listed in the claim's kpi_refs.
   - Category labels (*.quadrant keys): Keys like "[[kpi:aspect.<id>.quadrant]]" evaluate to category labels such as "fix_first", "monitor", "maintain", or "low_priority". Describe them in words (e.g. "classified in the [[kpi:aspect.<id>.quadrant]] quadrant") and NEVER write scalar phrases like "high [[kpi:aspect.<id>.quadrant]]", "low [[kpi:...]]", or "average [[kpi:...]]".
   - STRICTLY FORBIDDEN: Do NOT use bare, unprefixed keys such as "rating_impact" (use the full dotted form "aspect.<aspect_id>.rating_impact" if permitted for this section), "review_count" or "total_reviews" (use "dataset.total_rows" if permitted), or invented keys such as "aspect_count" or "aspect_impact".
   - Never create [[kpi:KEY]] placeholders for unavailable metrics. If a desired metric is not in the permitted list, omit that metric claim or make a supported statement using available keys. Never fabricate keys or numbers.
3. evidence_ids:
   - If the Permitted evidence catalog above is empty ([]), this section has NO permitted review evidence. ALL claims in this section MUST set "evidence_ids": []. Do NOT cite EV0001, EV0002, or any other evidence ID.
   - For customer-theme claims where permitted evidence is available, cite ONLY valid evidence_ids from the Permitted evidence catalog above.
   - NEVER invent placeholder IDs (such as "evidence_001", "evidence_002", or "EV9999"). Any unlisted ID is strictly rejected.
4. Claim support & consistency:
   - Every non-method claim (observation, interpretation, recommendation) MUST have at least one supporting kpi_ref or evidence_id. (A claim supported by valid evidence_ids can have an empty list [] for kpi_refs).
   - ONLY method claims can have empty lists [] for both kpi_refs and evidence_ids. In "methodology_and_limitations", general methodology/limitations statements MUST set "claim_type": "method" with "kpi_refs": [] and "evidence_ids": [].
   - Recommendations: For section "recommendations", every recommendation MUST cite at least one allowed evidence ID or permitted KPI key that justifies it; if a recommendation cannot be supported by the permitted evidence or KPIs, omit it.
   - Consistency: A recommendation about an aspect must NEVER describe it as "positive" or a strength if that aspect is classified in the fix_first quadrant or listed under negative_themes in the outline.

Task: write between two and six claims for section "{current_section_id}". Each claim is one or two plain sentences.
Put every quantity in a [[kpi:KEY]] placeholder. For each claim set claim_type to observation,
interpretation, recommendation or method, and list the kpi_refs and evidence_ids it relies on.
{error_feedback}
{format_instructions}
"""

# Appended to SECTION_PROMPT as error_feedback on a retry; empty string on the first attempt.
RETRY_FEEDBACK_TEMPLATE = """
Your previous answer was rejected for these reasons:
{problems}

Instructions to fix:
1. Copy keys EXACTLY from the permitted KPI keys list. If no permitted key fits a claim, cite valid evidence IDs and leave kpi_refs empty ([]).
2. For review-specific claims, cite ONLY valid IDs from the permitted evidence catalog; if no permitted evidence is available, leave evidence_ids empty ([]).
3. Do not invent keys, prefixes, or evidence IDs.
"""
