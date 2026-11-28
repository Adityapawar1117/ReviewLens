# ReviewLens — Customer Review Intelligence

> Turn customer reviews into evidence-backed business reports.

A production-grade, privacy-first customer review analytics platform. The application cleans and PII-redacts customer reviews, predicts clause-level sentiment, computes aspect-level sentiment and deterministic KPIs, builds a compact evidence payload, and executes a two-stage LangChain workflow (outline generation, then grounded section generation) with free LLMs. Deterministic guardrails independently verify every claim before presentation, rendering an interactive Streamlit UI and exporting polished **PDF**, **Word (.docx)**, and **Markdown (.md / .zip)** reports.

---

## 1. Project Overview & Architecture

### Core Design Philosophy
1. **Python computes, the LLM writes, guardrails verify:** The LLM never calculates, recalculates, or invents a number.
2. **Deterministic KPI Placeholders:** Numbers enter reports exclusively as placeholders (`[[kpi:KEY]]`), substituted deterministically from the trusted `KPIStore`.
3. **Complete Evidence Traceability:** Every observation claim cites `kpi_refs` and/or `evidence_ids`. An evidence appendix maps every claim to verbatim PII-redacted snippets and review IDs.
4. **Scaffold Isolation & Free Stack:** Free, open-source stack (local Ollama with Groq/Gemini fallbacks). Heavy packages (`reportlab`, `python-docx`, `matplotlib`, `plotly`, `streamlit`) are loaded lazily so core modules remain lightweight and fast.

### Pipeline Stages
```text
Raw Upload (CSV/JSON)
  │
  ▼
Ingestion & Schema Mapping (Column auto-detection & synonym priority)
  │
  ▼
Preprocessing & PII Redaction (HTML stripping, regex PII masking, language filtering)
  │
  ▼
Clause-Level Sentiment Analysis (Pretrained CardiffNLP RoBERTa or VADER)
  │
  ▼
Aspect Analytics & Priority Matrix (Frequency vs. Negative Share quadrant classification)
  │
  ▼
KPI Store & Evidence Payload Assembly (Deterministic calculations & Wilson 95% CIs)
  │
  ▼
Two-Stage LLM Generation (Stage 1: Outline -> Stage 2: Sliced Section Generation)
  │
  ▼
Deterministic Guardrails Verification (Placeholders, digit checks, reference existence, causal language)
  │
  ▼
Multi-Format Export & UI (Streamlit, Interactive Plotly Chart, Evidence Viewer, PDF/DOCX/MD)
```

---

## 2. Windows Setup & Virtual Environment

The application is tested on Windows 11 with Python 3.11+.

### 1. Create and Activate Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies
Install dependencies from `requirements.txt`:
```powershell
pip install -r requirements.txt
```
*Note for CPU-only PyTorch (recommended to avoid large CUDA downloads):*
```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

---

## 3. LLM Setup & Provider Configuration

Configure your environment by copying `.env.example` to `.env`:
```powershell
cp .env.example .env
```

### Supported Free Providers

1. **Ollama (Default & Recommended - Local Free LLM)**
   - Download and install Ollama from [ollama.com](https://ollama.com).
   - Pull the recommended model:
     ```powershell
     ollama pull llama3.1:8b
     ```
   - Ensure Ollama is running (`ollama serve`). In `.env`:
     ```env
     LLM_PROVIDER=ollama
     OLLAMA_BASE_URL=http://localhost:11434
     OLLAMA_MODEL=llama3.1:8b
     ```

2. **Groq (Free Cloud Fallback)**
   - Obtain a free API key at [console.groq.com](https://console.groq.com).
   - In `.env`:
     ```env
     LLM_PROVIDER=groq
     GROQ_API_KEY=gsk_your_api_key_here
     GROQ_MODEL=llama-3.3-70b-versatile
     ```

3. **Google Gemini (Free Cloud Fallback)**
   - Obtain a free API key at [aistudio.google.com](https://aistudio.google.com).
   - In `.env`:
     ```env
     LLM_PROVIDER=gemini
     GOOGLE_API_KEY=your_gemini_api_key_here
     GEMINI_MODEL=gemini-2.5-flash
     ```

---

## 4. Running the Streamlit Application

Start the Streamlit application:
```powershell
streamlit run app.py
```
The application opens in your browser at `http://localhost:8501`.

### User Workflow
1. **Upload Dataset or Load Sample:** Click **"Load Sample Dataset (323 rows)"** or upload a CSV/JSON review export.
2. **Column Mapping:** Verify or adjust the auto-mapped columns (`Review Text`, `Rating`, `Review ID`, `Product Name`, `Review Date`).
3. **Context & Filters:** Specify the product name, category, report audience, or filter by specific product.
4. **Generate Report:** Click **"Generate Report"**. An expandable `st.status` widget reports real-time progress across all stages.
5. **Inspect & Verify:**
   - **Executive Highlights:** Key metrics and top strength/risk aspects.
   - **Report Preview:** Formatted report with substituted KPI values, verified claim badges, and expandable review evidence drawers.
   - **Aspect Priority Matrix:** Interactive Plotly scatter plot with median frequency and negative share quadrant thresholds.
   - **Guardrail Audit:** Review dataset quality warnings, PII redactions, and claim check results.
   - **Run Manifest:** Inspect the cryptographic run signature and dataset hash.
6. **Export:** Download verified reports in **PDF**, **Word (.docx)**, or **Markdown (.zip bundle / .md)**.

---

## 5. Export Formats & Content Parity

All three export formats guarantee 100% content parity and represent the identical verified data:

1. **Ten Canonical Sections (in strict order):**
   - Executive Summary
   - Dataset Overview
   - Sentiment Distribution
   - Rating Analysis
   - Positive Themes
   - Negative Themes
   - Aspect Priority & Themes
   - Risks & Investigation
   - Actionable Recommendations
   - Methodology & Limitations
2. **Substituted Placeholder KPIs:** All `[[kpi:KEY]]` tags are replaced with formatted values from the trusted `KPIStore`.
3. **Aspect Priority Matrix Visualizer:** Static 300 DPI image embedded in the canonical Aspect Priority section (Section 7), with the mandatory footnote: `* Rating impact reflects association, not causation.`
4. **Verification Summary:** Explicit total, verified, and flagged claim counts, along with any structural warnings.
5. **Claim-to-Evidence Traceability Appendix:** Full structured matrix mapping each `Claim ID` $\to$ `Verification Status` $\to$ `Cited KPIs` $\to$ `Cited Evidence IDs` $\to$ `Resolved Review IDs` $\to$ `Guardrail Issues`.

### Available Export Downloads:
- **PDF Document (`.pdf`):** Produced via ReportLab with two-pass dynamic page numbering (`Page X of Y`), running headers/footers, and styled callout tables.
- **Word Document (`.docx`):** Produced via python-docx with custom heading styles, callout blocks, and structured appendix tables.
- **Markdown Bundle (`.zip`):** Contains `ReviewLens_Report.md` and `assets/priority_matrix.png` with relative image links that render immediately in standard Markdown viewers.
- **Direct Markdown (`.md`):** Plain-text Markdown file for immediate text inspection.

---

## 6. Test Suite & Validation

The project is tested using `pytest` without network dependencies or paid services. Unit tests use LangChain fake chat models and mock fixtures.

### Run All Tests
```powershell
pytest -q
```

### Latest Verified Test Results
```text
271 passed, 1 skipped in 18.26s
```
*(The 1 skipped test is `test_ollama_fallback_to_groq_when_unreachable`, which is properly skipped when a local Ollama daemon is offline).*

### Focused Export Tests
```powershell
pytest tests/test_exports.py
```
```text
6 passed in 9.73s
```

---

## 7. Measured Results & Empirical Benchmarks

### 1. Sentiment Accuracy (Gold Set F1)
- **Status:** **Not Yet Available**
- **Explanation:** In strict adherence to evaluation integrity, sentiment F1 is only reported against a human-labeled gold set where ratings are hidden during labeling to prevent circular rating-vs-sentiment bias (`data/gold/README.md`). Because `data/gold/gold_reviews.csv` is not yet present in the repository, measured F1 is not reported.
- **Evaluation Command:** Once you create `data/gold/gold_reviews.csv`, run:
  ```powershell
  python -m sentiment.evaluator --gold-path data/gold/gold_reviews.csv
  ```

### 2. Sample Dataset Runtime
- **Dataset:** `data/sample_reviews.csv` (323 synthetic reviews; dirty rows, PII, and rising battery complaint trend).
- **Offline Pipeline Runtime:** **2.06 seconds** wall-clock time.
  - *Included Stages:* CSV parsing, schema validation, cleaning, deduplication, regex PII redaction, language detection, clause-level sentiment analysis, aspect mention extraction, KPI store construction, evidence payload slicing, and deterministic guardrail verification.
  - *Dataset Counts:* 323 total rows $\to$ 309 accepted clean rows (14 excluded / duplicate / non-English rows).
- **End-to-End LLM Runtime:** Dependent on the active provider and local hardware (typically 15–45 seconds with local Ollama `llama3.1:8b` or 5–10 seconds with Groq cloud).

### 3. LLM Call Counts on Sample Dataset
- **Architecture:** Two-stage generation workflow:
  - **Stage 1 (Outline):** Exactly 1 model invocation (`OUTLINE_PROMPT`).
  - **Stage 2 (Sections):** 10 section generation invocations (`SECTION_PROMPT`), one per canonical section.
  - **Retries:** Bounded retries (max `LLM_MAX_RETRIES = 2`) occur only on Pydantic JSON parsing errors or schema reference validation errors (unknown `kpi_refs`, unknown `evidence_ids`). Factuality validation occurs independently in the guardrails layer post-generation.
  - **Caching:** Disk-backed LLM cache (`.cache/llm/`) stores deterministic responses keyed by prompt version, model, and payload hash.
- **Live Call Count:** Unmeasured for the current test run because the local Ollama daemon was offline; mock-test calls are strictly excluded from benchmark claims.

---

## 8. Known Limitations

1. **Local LLM Hardware Requirements:** Running `llama3.1:8b` via Ollama requires at least 8 GB of RAM (16 GB recommended) or an NVIDIA GPU with 6+ GB VRAM for optimal response latency. Cloud providers (Groq, Gemini) can be configured if local resources are constrained.
2. **Language Support:** Ingestion language filtering defaults to English reviews (`exclude_non_english: bool = True`). Reviews in other languages are tracked in `dataset_summary.language_counts` and safely excluded.
3. **Deterministic Guardrails Scope:** Guardrails deterministically verify literal digits, placeholder resolutions, reference existence, and causal claims. They verify reference grounding and prevent hallucinated numbers, but cannot replace human domain judgment for nuanced strategic recommendations.
4. **Synthetic Sample Data:** `data/sample_reviews.csv` is synthetic data created strictly for functional development and test coverage; it does not represent real-world product performance.
