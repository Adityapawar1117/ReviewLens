"""Prompt templates and business rules for the two-stage workflow.

Plain strings with {named} fields so they work with LangChain's PromptTemplate/ChatPromptTemplate
or plain str.format. The templates contain no literal curly braces except the named fields.
Bump PROMPT_VERSION whenever any text here changes (it is part of the cache key and run manifest).
"""

PROMPT_VERSION = "2026-11-v9"

SYSTEM_RULES = """You are a careful business analyst writing a customer-review report from supplied evidence only.
1. NUMBERS: Never write a computed number (count, percentage, average, rating, date range) in digits or words; use [[kpi:KEY]] placeholders copied from the KPI catalog.
2. EVIDENCE: Every non-method claim must cite supporting kpi_refs and/or evidence_ids from the input. Never invent keys, IDs, reviews, or quotes.
3. NO CAUSALITY: Never use causal phrasing (because, due to, caused by, leads to); frame explanations as possibilities to investigate.
4. COMPARISONS: State only comparisons in aspect stats; rating_impact is association, not cause.
5. LOW SUPPORT: Do not present low_support aspects as top themes or major findings (mention at most once as limited evidence).
6. RECOMMENDATIONS: Be specific, phrase as options to consider, tie to evidence, and prefer fix_first then monitor aspects.
7. PRIVACY & FORMAT: Never repeat PII or guess identities. Reply with valid JSON only (no markdown fences or commentary).
"""

COMPACT_OUTLINE_FORMAT = (
    'Return JSON: {"sections":[{"section_id":"<id>","title":"<str>","purpose":"<1 sentence>",'
    '"kpi_refs":["<key>"],"aspect_ids":["<id>"],"evidence_ids":["<id>"]}]}. '
    "Include all 10 required section_ids once."
)

COMPACT_SECTION_FORMAT = (
    'Return JSON: {"section_id":"<id>","title":"<str>","claims":[{"claim_id":"<section_id>-01",'
    '"text":"<1-2 sentences>","claim_type":"observation|interpretation|recommendation|method",'
    '"kpi_refs":["<key>"],"evidence_ids":["<id>"]}]}.'
)

OUTLINE_PROMPT = """Stage 1: propose the report outline for required section_ids in order: {required_sections}
Context: {business_context_json}
KPI catalog (key, label, unit): {kpi_catalog_json}
Aspects (id, label, mentions, quadrant, low_support, sample evidence_ids): {aspects_json}
Sample evidence catalog (evidence_id, aspect_id, polarity): {evidence_catalog_json}
Dataset summary: {dataset_summary_json}

Rules:
- kpi_refs: Exact keys from KPI catalog only (e.g. "dataset.total_rows", "dataset.date_start", "dataset.date_end", "rating.average", "sentiment.pct.positive", "aspect.sound.mentions"). Include core overview KPIs in "executive_summary", "sentiment.pct.positive"+"rating.average" in "positive_themes", and "sentiment.pct.negative" in "negative_themes". Never use bare names ("total_rows", "accepted_rows", "date_range", "duplicate_rows", "excluded_rows", "language_counts", "pii_redactions").
- evidence_ids: Exact IDs from the evidence catalog above. Use [] for aggregate/method sections ("dataset_overview", "methodology_and_limitations", "executive_summary"); cite relevant IDs for theme/aspect/risk/recommendation sections.
- aspect_ids: Exact aspect_ids above. Pick only 2-4 top strengths for "positive_themes" and 2-4 top fix_first/concern aspects for "negative_themes" (never assign all aspects).
{format_instructions}
"""

SECTION_PROMPT = """Stage 2: write 2-6 claims (1-2 plain sentences each) for section "{current_section_id}".
Outline spec: {section_spec_json}
KPI values: {kpi_catalog_json}
Exact permitted KPI keys for this section:
{allowed_kpi_keys_json}
Aspect statistics relevant to this section:
{aspects_json}
Evidence items: {evidence_json}
Permitted evidence catalog for this section (evidence_id, aspect_id, polarity):
{evidence_catalog_json}

Rules:
- section_id must equal "{current_section_id}"; claim_id must follow "{current_section_id}-01", "{current_section_id}-02", etc.
- Use ONLY keys in Permitted KPI keys. Every [[kpi:KEY]] in text must also be in kpi_refs. Never invent bare keys ("rating_impact", "review_count", "total_reviews", "aspect_count", "aspect_impact") or unavailable metrics. Describe *.quadrant keys in words (e.g. "in the [[kpi:aspect.<id>.quadrant]] quadrant"), never as "high/low/average [[kpi:...]]".
- Use ONLY IDs in Permitted evidence catalog. If it is [], set "evidence_ids": [] on all claims. Never invent IDs (e.g. "evidence_001", "EV9999").
- Non-method claims need >=1 kpi_ref or evidence_id. Only "method" claims (including general statements in "methodology_and_limitations") may have both empty. Recommendations must cite supporting evidence/KPIs and never describe a fix_first/negative_themes aspect as positive.
{error_feedback}
{format_instructions}
"""

# Appended to SECTION_PROMPT as error_feedback on a retry; empty string on the first attempt.
RETRY_FEEDBACK_TEMPLATE = """
Your previous answer was rejected for these reasons:
{problems}

Fix:
1. Copy keys EXACTLY from Permitted KPI keys (or leave kpi_refs [] if supported by valid evidence_ids).
2. Cite ONLY IDs from Permitted evidence catalog (or [] if none permitted). Never invent keys or IDs.
"""
