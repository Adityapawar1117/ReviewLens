# 📊 ReviewLens — Customer Review Intelligence Platform

[![Live App](https://img.shields.io/badge/Live%20App-Streamlit%20Cloud-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://reviewlens-aditya.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-2%20Stage%20Workflow-1C3C3C?style=for-the-badge)](https://www.langchain.com/)
[![Groq](https://img.shields.io/badge/Groq-gpt--oss--120b-F55036?style=for-the-badge)](https://console.groq.com)
[![Gemini](https://img.shields.io/badge/Google%20Gemini-Supported-4285F4?style=for-the-badge&logo=googlegemini&logoColor=white)](https://aistudio.google.com)

**ReviewLens** turns raw customer-review exports into evidence-backed business reports. It combines **PII redaction**, **clause-level sentiment analysis (CardiffNLP RoBERTa / VADER)**, **aspect-level analytics with a priority matrix**, **deterministic KPIs with Wilson 95% confidence intervals**, and a **two-stage LangChain workflow** (outline, then grounded section writing). Every claim in the generated report is independently checked by **deterministic guardrails** before it is shown, and the verified report exports to **PDF, Word (.docx) and Markdown**.

> **Core principle:** *Python computes, the LLM writes, guardrails verify.* The LLM never calculates or invents a number.

---

## 🌐 Live Deployment

| Service | Platform | URL |
| :--- | :--- | :--- |
| **Web Application** | Streamlit Community Cloud | https://reviewlens-aditya.streamlit.app |
| **Source Code** | GitHub | https://github.com/Adityapawar1117/ReviewLens |

> **Note on hosted use (BYOK):** The live app uses a **bring-your-own-key** model. Paste your own Groq or Google Gemini API key in the sidebar (stored only in your browser session, never written to disk or logs). The app owner's keys are never used as a fallback. Redacted review snippets are sent to the provider you select, so do not upload personal or confidential data.
>
> **Free-tier hosting:** The app may take a few seconds to wake after being idle, and free LLM tiers have rate limits, so a report can occasionally retry or fail with a temporary provider error (for example HTTP 429 or 503). Wait a minute and run it again.

---

## ✨ Key Features

* **Flexible Ingestion:** Upload CSV or JSON review exports. Columns are auto-detected with synonym matching and can be remapped in the sidebar (`Review Text`, `Rating`, `Review ID`, `Product Name`, `Review Date`).
* **Data-Quality Handling:** Surfaces missing text, invalid or missing ratings, duplicates and non-English reviews instead of hiding them. Excluded rows are counted and reported.
* **PII Redaction:** HTML stripping and regex masking of emails, URLs, handles and phone numbers before any text reaches an LLM. Redaction is partial: names, addresses and order numbers are not masked.
* **Clause-Level Sentiment:** Splits reviews into clauses and classifies each with `cardiffnlp/twitter-roberta-base-sentiment-latest` (Transformers) or VADER as a fast baseline.
* **Aspect Analytics & Priority Matrix:** Lexicon-based aspect extraction (battery, sound, comfort, connectivity and more), resolves mixed polarity per review, and plots aspects by mention frequency vs. negative share to flag priority issues.
* **Deterministic KPI Store:** Rating distribution, sentiment mix and aspect statistics are computed in Python with Wilson 95% confidence intervals. These values are the single source of truth.
* **KPI Placeholders:** Numbers enter the report only as `[[kpi:KEY]]` placeholders, substituted from the trusted store after generation.
* **Two-Stage LLM Workflow:** Stage 1 produces a structured outline; Stage 2 writes each section from only its relevant slice of evidence, with bounded retries and a per-report call budget.
* **Guardrail Verification:** Checks placeholder resolution, stray digits, KPI and evidence reference existence, required structure and unsupported causal language. Each claim is marked **Verified** or **Flagged**.
* **Evidence Traceability:** Every observation cites KPIs and/or review evidence. The appendix maps each claim to its verbatim redacted snippets and source review IDs.
* **Multi-Provider LLMs:** Choose **Ollama (local)**, **Groq** or **Google Gemini** from a dropdown, with typed error handling, rate-limit backoff and optional token-budget limits.
* **Multi-Format Export:** Download PDF (ReportLab), Word (python-docx), or Markdown (`.md` / `.zip` bundle). All formats carry identical verified content.
* **Run Manifest:** Records dataset hash, settings, provider and model for reproducibility, plus a disk cache for repeat runs.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    UI["Streamlit UI<br/>Upload, Mapping, Filters, Preview"]
    ING["Ingestion & Validation<br/>Pandas, Schema Mapper"]
    PRE["Preprocessing<br/>Cleaning, Dedup, PII Redaction, Language Filter"]
    SENT["Sentiment<br/>CardiffNLP RoBERTa / VADER"]
    ANA["Analytics<br/>Aspects, Priority Matrix, KPI Store"]
    EVD["Evidence Builder<br/>Compact, Traceable Payload"]
    LLM["LLM Orchestration (LangChain)<br/>Outline, Sections"]
    PROV["Providers<br/>Ollama, Groq, Gemini"]
    GRD["Guardrails<br/>Placeholders, Digits, References, Causality"]
    EXP["Export<br/>PDF, DOCX, Markdown"]

    UI --> ING --> PRE --> SENT --> ANA --> EVD --> LLM
    LLM <--> PROV
    LLM --> GRD --> EXP
    GRD --> UI
```

### Pipeline Stages

The UI streams live progress through each stage:

```text
Mapping and validating columns (10%)
  → Preprocessing and redacting PII (25%)
  → Classifying review sentiment (40%)
  → Extracting aspects and priority matrix (55%)
  → Assembling KPI store and evidence payload (65%)
  → Generating report outline (75%)
  → Writing report sections (85%)
  → Verifying guardrails and claims (95%)
  → Pipeline completed (100%)
```

Only the outline and section-writing stages (75% onward) call an LLM. Everything before that runs locally.

---

## 🛠️ Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend / App** | Streamlit, Plotly (interactive priority matrix) |
| **Data & Analytics** | Python, Pandas, NumPy, Pydantic v2, PyYAML |
| **Sentiment & NLP** | Hugging Face Transformers + PyTorch (CPU), `cardiffnlp/twitter-roberta-base-sentiment-latest`, VADER, `langdetect` |
| **LLM Orchestration** | LangChain Core (LCEL prompt, model and parser chains) |
| **LLM Providers** | Ollama (`llama3.1:8b`), Groq (`openai/gpt-oss-120b`), Google Gemini (`langchain-google-genai`) |
| **Reporting** | ReportLab (PDF), python-docx (Word), Matplotlib (static chart), Markdown |
| **Quality** | `pytest`, LangChain fake chat models, GitHub Actions dependency smoke test |
| **Deployment** | Streamlit Community Cloud (Python 3.11, CPU-only PyTorch) |

---

## 📂 Repository Structure

```text
ReviewLens/
├── app.py                  # Streamlit entry point (sidebar, provider selector, tabs, exports)
├── config/                 # Settings (.env / st.secrets), logging, aspect lexicon (YAML)
├── core/                   # Typed data contracts shared across modules
├── ingestion/              # CSV/JSON loading, schema mapping, validation, language detection
├── preprocessing/          # Cleaning, deduplication, PII redaction, status tracking
├── sentiment/              # Sentiment prediction and gold-set evaluator
├── analytics/              # Ratings, sentiment metrics, aspects, priority matrix, KPI builder, stats
├── aggregation/            # Compact, traceable evidence payload builder
├── llm/                    # Provider factory, prompts, schemas, chains, outline/report generators, error handling
├── guardrails/             # Placeholder, metric, schema and factuality checks
├── pipeline/               # Orchestrator, run manifest, disk cache
├── reporting/              # Preview, evidence viewer, priority chart, PDF / DOCX / Markdown renderers
├── data/                   # Synthetic sample dataset and pre-generated demo report
├── scripts/                # Sample-data generator, sample flow, sentiment evaluation, reliability check
├── tests/                  # Unit and integration tests with fixtures
├── docs/                   # Architecture, project context, decisions
├── requirements.txt        # Production dependencies (CPU-only PyTorch)
└── .env.example            # Configuration template
```

---

## 💻 Local Development Setup

### Prerequisites

* **Python 3.11+**
* An API key for **Groq** and/or **Google Gemini**, or **Ollama** installed locally for a fully private run

### 1. Clone the Repository

```bash
git clone https://github.com/Adityapawar1117/ReviewLens.git
cd ReviewLens
```

### 2. Create a Virtual Environment and Install Dependencies

```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

```bash
# macOS / Linux
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure the LLM Provider

Copy the template and edit it (see [Environment Variables](#-environment-variables)):

```bash
cp .env.example .env
```

**Ollama (local, private):**

```bash
ollama pull llama3.1:8b
```

```env
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3.1:8b
```

**Groq (free cloud):** get a key at [console.groq.com](https://console.groq.com).

```env
LLM_PROVIDER=groq
GROQ_MODEL=openai/gpt-oss-120b
```

**Google Gemini (free cloud):** get a key at [aistudio.google.com](https://aistudio.google.com).

```env
LLM_PROVIDER=gemini
GEMINI_MODEL=gemini-2.5-flash
```

> **Model availability changes.** Google restricts older models for newer keys, so `gemini-2.5-flash` may return an "invalid or unavailable model" error. Check which models your key can access in Google AI Studio and set `GEMINI_MODEL` to one of them (for example `gemini-3.5-flash-lite`). Verify current Groq model names on Groq's site as well.

For hosted providers, enter your API key in the app sidebar (BYOK). The provider can also be switched from the **LLM provider** dropdown without editing `.env`.

### 4. Run the App

```bash
streamlit run app.py
```

Open `http://localhost:8501`.

### User Workflow

1. **Upload or load sample:** Upload a CSV/JSON file or click **Load Sample Demo Report**.
2. **Map columns:** Check the auto-mapped `Review Text` and `Rating` columns (required) and the optional ID, product and date columns.
3. **Set context:** Enter product name, category and report audience, and optionally filter to one product.
4. **Pick a provider and add your key**, tick the consent checkbox, then click **Generate Report**.
5. **Inspect the results:**
   * **Executive Overview:** headline metrics, top strengths and risks.
   * **Report & Evidence:** the verified report with claim badges and expandable evidence drawers.
   * **Priority Matrix:** interactive Plotly chart of aspect frequency vs. negative share.
   * **Verification & Quality:** data-quality warnings, PII redactions and claim-check results.
   * **Run Manifest & Export:** run signature and downloads.
6. **Export** as PDF, Word or Markdown.

---

## 🔐 Environment Variables

Settings load from `.env`, Streamlit Secrets and process environment variables. See `.env.example` for the full list.

### LLM

| Variable | Default | Description |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | `ollama` | Default provider: `ollama`, `groq` or `gemini` (the sidebar dropdown can override it) |
| `GROQ_API_KEY` | none | Groq key for local runs (hosted users enter theirs in the sidebar) |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Groq model name |
| `GROQ_REASONING_EFFORT` | `low` | Reasoning effort for `gpt-oss` models |
| `GOOGLE_API_KEY` | none | Gemini key for local runs |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model name (set one your key can access) |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Local Ollama endpoint |
| `OLLAMA_MODEL` | `llama3.1:8b` | Local model |
| `LLM_MAX_RETRIES` | `2` | Bounded retries for transient errors and parse failures |
| `LLM_TIMEOUT_SECONDS` | `120` | Per-call timeout |
| `LLM_INTER_CALL_DELAY_SECONDS` | unset | Pause between section calls (0 for Ollama, 2 for cloud if unset) |
| `LLM_MAX_CALLS_PER_REPORT` | `40` | Hard cap on real LLM calls per report |
| `LLM_MAX_EVIDENCE_PER_SECTION` | `8` | Evidence items sent per section |
| `LLM_MAX_OUTPUT_TOKENS` | `2000` | Output token limit (raise if Gemini output is cut off) |
| `LLM_TPM_LIMIT` / `LLM_TPD_LIMIT` | unset | Optional tokens-per-minute and per-day budgets |

### Analysis, Limits and Housekeeping

| Variable | Default | Description |
| :--- | :--- | :--- |
| `SENTIMENT_BACKEND` | `transformers` | `transformers` or `vader` (fast baseline, no model download) |
| `SENTIMENT_MODEL` | `cardiffnlp/twitter-roberta-base-sentiment-latest` | Hugging Face sentiment model |
| `SENTIMENT_BATCH_SIZE` | `32` | Inference batch size |
| `MIN_ASPECT_MENTIONS` | `5` | Minimum mentions for an aspect to be reported |
| `MIN_ASPECT_SHARE` | `0.01` | Minimum share of reviews for an aspect |
| `EXCLUDE_NON_ENGLISH` | `true` | Exclude non-English reviews (counted in the dataset summary) |
| `MAX_UPLOAD_MB` | `5` | Upload size limit (keep in sync with `.streamlit/config.toml`) |
| `MAX_ROWS` | `3000` | Larger datasets are sampled (seed 42) and the report says so |
| `CACHE_ENABLED` / `CACHE_DIR` / `CACHE_TTL_HOURS` | `true` / `.cache` / `24` | Disk cache for LLM responses |

---

## 🚀 Deployment (Streamlit Community Cloud)

1. Push the repository to GitHub and create an app on [Streamlit Community Cloud](https://streamlit.io/cloud) pointing at `app.py` on `main`.
2. Dependencies come from `requirements.txt`, which uses CPU-only PyTorch for Python 3.11.
3. Add settings under **App settings → Secrets** (TOML format), for example:

```toml
LLM_PROVIDER = "groq"
GROQ_MODEL = "openai/gpt-oss-120b"
GEMINI_MODEL = "gemini-3.5-flash-lite"
CACHE_ENABLED = false
SENTIMENT_BACKEND = "transformers"
MAX_UPLOAD_MB = 5
MAX_ROWS = 3000
```

4. **Do not put API keys in Secrets for a public app.** Visitors enter their own keys (BYOK), and owner keys are never used as a fallback.
5. After changing Secrets, **reboot the app**. Settings are read once at startup.
6. A GitHub Actions workflow (`.github/workflows/deploy-smoke.yml`) installs the dependencies on Linux with Python 3.11 and verifies the CPU-only PyTorch build and core imports.

---

## 🧪 Testing

Tests run without network access or paid services, using LangChain fake chat models and mock fixtures.

```bash
pytest -q
```

Coverage includes ingestion, preprocessing and PII redaction, aspects and KPI calculations, evidence building, LLM error handling and retries, guardrails, exports, settings, the Streamlit UI helpers, and the full pipeline.

Last recorded run (before the provider-selector change): `271 passed, 1 skipped`. The skipped test needs a local Ollama daemon. Re-run `pytest -q` to refresh this before relying on it.

---

## 📈 Measured Results

| Item | Result |
| :--- | :--- |
| **Sentiment F1 (human-labelled gold set)** | **Not yet available.** F1 is only reported against a gold set labelled with ratings hidden, to avoid circular rating-vs-sentiment bias (see `data/gold/README.md`). Add `data/gold/gold_reviews.csv` and run `python -m sentiment.evaluator --gold-path data/gold/gold_reviews.csv`. |
| **Offline pipeline runtime (sample data)** | 2.06 s for 323 synthetic reviews (323 rows → 309 accepted), covering parsing through guardrail verification, without the LLM stages. |
| **LLM calls per report** | 1 outline call + 1 call per canonical section (10 sections), plus bounded retries only on parse or reference-validation errors. |

---

## ⚠️ Known Limitations

1. **Automatic checks are imperfect.** Guardrails verify numbers, placeholders, reference existence and causal wording. They cannot prove that every interpretation is true, so use the evidence appendix and human review for consequential decisions.
2. **Association, not causation.** Rating impact and aspect statistics describe patterns in the data and do not establish root causes.
3. **Partial PII redaction.** Emails, URLs, handles and phone numbers are masked; names, addresses and order numbers are not.
4. **English-focused.** Non-English reviews are excluded by default and counted in the dataset summary.
5. **Free-tier constraints.** Hosted LLM providers enforce rate limits and may return temporary overload errors; model names and access change over time.
6. **Local LLM hardware.** `llama3.1:8b` via Ollama needs about 8 GB of RAM (16 GB recommended) or a GPU with 6+ GB VRAM.
7. **Synthetic sample data.** `data/sample_reviews.csv` is synthetic and does not represent real product performance.

---

## 👤 Author

**Aditya** — [@Adityapawar1117](https://github.com/Adityapawar1117)
