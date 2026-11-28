# AGENTS.md: rules for AI coding agents (Antigravity or any other)

Read this file first in every session. Then read `docs/ARCHITECTURE.md` and `docs/DECISIONS.md`
before changing any code.

## The project in one paragraph
ReviewLens. A user uploads CSV/JSON reviews. The app validates, cleans and
PII-redacts them, predicts sentiment with a free pretrained model, computes aspect-level sentiment and
deterministic KPIs, builds a compact evidence payload, and runs a two-stage LangChain workflow
(outline, then grounded sections) on a free LLM. Guardrails verify every claim. The UI shows a
claim-to-evidence viewer and an aspect priority matrix, and exports PDF/DOCX/Markdown.

## Golden rules
1. **Python computes, the LLM writes, guardrails verify.** The LLM never calculates, recalculates or
   invents a number.
2. **Numbers reach the report only as placeholders** `[[kpi:<key>]]`, substituted by the app from the
   `KPIStore`. Any digit in LLM text outside a placeholder is a guardrail failure.
3. **Every claim carries `kpi_refs` and/or `evidence_ids`.** Guardrails check that each cited key and id
   exists. Do not weaken `llm/schemas.py` validators to make output pass.
4. **Typed contracts.** Cross-module data uses the Pydantic models in `core/contracts.py` and
   `llm/schemas.py`. Do not rename fields without updating docs and tests. Percentages are 0-100 and
   end in `_pct`.
5. **Sentiment must never use star ratings** as an input, feature or label source (avoids circular
   rating-vs-sentiment results). Rating-vs-sentiment comparisons must stay meaningful.
6. **Minimum support.** Aspects below the support rule are `low_support`: no quadrant, never listed as
   top themes. Show Wilson 95% intervals for proportions.
7. **Privacy.** PII is redacted before text can reach the LLM. Never log raw review text above DEBUG.
   Never commit `.env`, API keys, or real datasets. Never write real API keys, tokens or passwords into any tracked file (including `.env.example`, tests, docs, README, logs). Real keys live only in `.env`, which is gitignored. `.env.example` holds empty placeholders.
8. **Free stack only.** No paid APIs or paid services as dependencies. The LLM provider is chosen by
   `LLM_PROVIDER` (ollama, groq, gemini) through one factory in `llm/factory.py`.
9. **Thin UI.** `app.py` and Streamlit code call `pipeline/orchestrator.py` only. No business logic in
   the UI. Keep results in `st.session_state`; cache loaded data with `st.cache_data`.
10. **LangChain.** Check the current docs before using any API (they change often). Use
    `prompt | model | parser` composition. Parse with `PydanticOutputParser` plus a bounded retry
    (max `LLM_MAX_RETRIES`), because small local models may not support tool calling. Temperature 0.
11. **Tests.** pytest only. No network and no real model downloads in unit tests. LLM tests use
    LangChain fake chat models. Sentiment tests inject a stub. KPI tests use `tests/fixtures/` with
    exact expected values. Never edit an expected value to make a test pass without telling me why.
12. **Scope discipline.** Implement only the phase I name. Ideas go to `BACKLOG.md`. No autonomous
    agents, no scraping, no extra features.
13. **Guarded areas.** Do not modify `analytics/`, `guardrails/` or `core/contracts.py` outside the phase
    that owns them. If a change there is unavoidable, stop and tell me first.

## Working agreement
- Start every phase with a short plan and wait for my approval.
- Small commits. Run `pytest -q` before saying a phase is done, and list the files you changed.
- Python 3.11+, type hints on public functions, short docstrings, `logging` instead of `print`.
- If something in the docs is ambiguous or contradicts the code, ask instead of guessing.
