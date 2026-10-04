"""Prompt templates and business rules for the two-stage workflow.

Plain strings with {named} fields so they work with LangChain's PromptTemplate/ChatPromptTemplate
or plain str.format. The templates contain no literal curly braces except the named fields.
Bump PROMPT_VERSION whenever any text here changes (it is part of the cache key and run manifest).
"""

PROMPT_VERSION = "2026-10-v1"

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

Dataset summary and data-quality warnings:
{dataset_summary_json}

Task: produce an outline containing every required section id exactly once. For each section give a
clear title, a one-sentence purpose, and the kpi_refs, aspect_ids and evidence_ids that section should
draw on. Choose only from the keys and ids supplied above. Tailor emphasis to the report type.

{format_instructions}
"""

SECTION_PROMPT = """Stage 2: write one report section.

Section to write (from the approved outline):
{section_spec_json}

KPI catalog entries relevant to this section (key, label, value):
{kpi_catalog_json}

Aspect statistics relevant to this section:
{aspects_json}

Evidence items relevant to this section (evidence_id, review_id, aspect, polarity, rating, snippet):
{evidence_json}

Task: write between two and six claims for this section. Each claim is one or two plain sentences.
Put every quantity in a [[kpi:KEY]] placeholder. For each claim set claim_type to observation,
interpretation, recommendation or method, and list the kpi_refs and evidence_ids it relies on.
Claim ids look like SECTIONID-01, SECTIONID-02 and so on, for example negative_themes-01.
{error_feedback}
{format_instructions}
"""

# Appended to SECTION_PROMPT as error_feedback on a retry; empty string on the first attempt.
RETRY_FEEDBACK_TEMPLATE = """
Your previous answer was rejected for these reasons. Fix them and answer again:
{problems}
"""
