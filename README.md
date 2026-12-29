# PDF AI Assistant

### AI-Based PDF Question Answering System

**PDF AI Assistant** is an AI-powered document intelligence workspace designed to ingest complex technical PDFs, extract both printed and handwritten mathematical content through Vision OCR, index text per document in isolated vector stores, and deliver grounded, page-cited answers and full-document summaries.

Its long-term goal is to provide a reliable, commercial-grade document workspace where users can inspect technical PDFs side by side with an AI assistant without sacrificing citation accuracy or full-document coverage.

**Current development stage:** Hybrid RAG, Hierarchical Map-Reduce Summarization, Validated Citations, and SaaS Workspace UI (`v1.0.0`).

---

## Project Vision

PDF AI Assistant aims to simplify technical and academic PDF analysis through:

- Multimodal extraction for printed text, handwritten lecture notes, and LaTeX mathematical notation.
- Per-document isolated semantic vector indexing for accurate retrieval without cross-document leakage.
- Hybrid question answering that separates targeted concept queries from full-document structural questions.
- Hierarchical Map-Reduce summarization capable of covering 100–500+ page documents without truncating sections.
- Validated, clickable PDF page citations synchronized with an interactive document viewer.
- Clean separation between modular backend pipelines and a responsive Streamlit SaaS interface.

The platform is built around a document-isolated storage and retrieval pipeline so every uploaded PDF maintains its own extracted text, FAISS index, summary cache, and conversation history.

---

## Current Implementation

### 1. Multimodal PDF Ingestion & Vision OCR

The ingestion pipeline (`full_pdf_ocr.py`, `document_manager.py`) converts PDF pages into high-resolution images and extracts structured content using multimodal Vision OCR.

Key capabilities:

- Renders each PDF page at **250 DPI** via **PyMuPDF**.
- Uses **Google Gemini Vision** (`gemini-3.5-flash-lite`) to extract printed headings, paragraphs, handwritten notes, calculations, and mathematical expressions.
- Processes pages in configurable batches (`BATCH_SIZE = 3`, `BATCH_DELAY = 3` seconds) with rate-limit retry handling.
- Records extraction status and failed pages in `extraction_report.txt` alongside `extracted_text.txt`.
- Isolates failed OCR page markers (`PAGE N` / `[EXTRACTION FAILED: ...]`) inside `text_processor.py` so extraction errors never leak into adjacent pages or vector chunks.

### 2. Text Preprocessing & Page-Aware Chunking

Before embedding, `text_processor.py` cleans and segments extracted content while preserving exact source page boundaries:

- Normalizes whitespace and line breaks without stripping LaTeX math symbols.
- Separates valid pages cleanly from failed OCR markers via regex boundary parsing (`extract_pages()` and `extract_failed_pages()`).
- Splits each page into overlapping chunks (`180` words per chunk, `40`-word overlap) tagged with their original 1-based PDF page number.
- Guarantees zero FAISS chunks are generated from OCR failure placeholders.

### 3. Semantic Embeddings & Per-Document Vector Storage

Each uploaded PDF receives its own isolated embedding index under `document_data/<document_id>/` (`embedding_generator.py`, `vector_database.py`):

- Embedding model: `sentence-transformers/all-MiniLM-L6-v2` (**384 dimensions**).
- Vectors are L2-normalized (`faiss.normalize_L2`) and indexed using FAISS **`IndexFlatIP`** for exact cosine similarity scoring.
- Metadata and chunk text mappings are persisted in `chunks.json` and `metadata.json`.
- Supports standard Top-K similarity search (`search_similar_chunks()`), greedy multi-concept diversity search (`search_diverse_focused_chunks()`), and stratified page-range search (`search_document_wide_chunks()`).

### 4. Hybrid Retrieval-Augmented Generation (QA Engine)

`qa_engine.py` classifies incoming questions (`classify_question_intent()`) and routes them through two specialized retrieval modes without extra LLM routing calls:

| Mode | Trigger Examples | Retrieval Strategy | Default Context |
| :--- | :--- | :--- | :--- |
| **Focused RAG** | *"What is absolute convergence?"*, *"Explain open and closed sets."* | `search_similar_chunks()` or `search_diverse_focused_chunks()` (for multi-concept queries) | Top-4 chunks |
| **Document-Wide RAG** | *"What are all the main topics covered?"*, *"Give a chapter-wise overview."* | Verified `summary_cache.json` + batch section outline + page-diverse chunks (or fallback multi-range retrieval) | Summary + outline + 6 page-diverse chunks |

Answer generation properties:

- Primary LLM: **Google Gemini** (`gemini-3.5-flash-lite`) via `ai_provider.py`.
- Automatic Fallback LLM: **OpenRouter** (`openrouter/free`) if Gemini raises an error or becomes unavailable.
- Enforces mathematical notation verification (summation indices, finite vs. infinite partial sums, domain conditions) and explicit disclosure of any OCR-failed pages.
- Refuses to invent unsupported claims when evidence is absent from the PDF.

### 5. Hierarchical Map-Reduce Full-Document Summarization

To overcome Top-K retrieval blind spots on long textbooks and notes (`document_summarizer.py`), full-document summarization runs a dedicated Map-Reduce pipeline:

- Reuses existing `extracted_text.txt` directly without re-running Gemini Vision OCR.
- Validates page coverage against the PDF's actual PyMuPDF page count and reports failed/empty pages transparently.
- Groups covered pages into word-bounded Map batches (`DEFAULT_MAX_BATCH_WORDS = 2800`, `DEFAULT_MAX_PAGES_PER_BATCH = 10`).
- Persists every completed Map batch to `summary_cache.json` so interrupted runs can resume without repeating finished API calls.
- Runs multi-level hierarchical reduction (`MAX_REDUCE_LEVELS = 6`, `DEFAULT_MAX_REDUCE_WORDS = 4200`) with automatic oversized-segment condensation (`_condense_oversized_item()`) and retry-only recovery (`reduce_failed` state preserves all Map batches).
- Generates a structured 9-section final summary (`DEFAULT_MAX_FINAL_SUMMARY_WORDS = 3000`) validated against a document identity (`size:mtime_ns:sha256`) and extracted-text fingerprint.

### 6. Citation Validation & Interactive PDF Navigation

Citations and viewer navigation (`qa_engine.py`, `ui/services.py`, `ui/state.py`, `ui/views/workspace.py`) enforce strict document and page safety:

- Attaches `document_id`, validated 1-based page number, normalized cosine similarity score (clamped `0–100%`), `source_type` (`retrieved` vs. `summary`), and winning chunk `excerpt` to source references.
- Rejects cross-document sources, legacy entries without matching `document_id`, failed OCR pages, and out-of-range page numbers (`page < 1` or `page > total_pages`).
- Clicking any retrieved or summary citation automatically switches `workspace_layout_mode` from `Chat` to `Split` if needed and navigates directly to the cited PDF page while preserving state across Streamlit reruns.
- Switching documents or opening saved conversations clears stale transient flags (`pending_question`, `pending_retry_question`, `trigger_full_summary`, `force_refresh_summary`) and restores the chat panel cleanly.

### 7. Application Views (`ui/`)

| Page | Module | Capabilities |
| :--- | :--- | :--- |
| **Dashboard** | `ui/views/dashboard.py` | Hero landing, drag-and-drop PDF upload with progress tracking, live telemetry cards (Total Documents, Questions Asked, Conversations, Vector DB Status), recent documents |
| **Workspace** | `ui/views/workspace.py` | Split / PDF-only / Chat-only layouts, interactive PyMuPDF page viewer with Prev/Next/Jump/Zoom controls, OCR Text mode, AI chat with suggested prompts, copy button, clickable citations, and Full-Document Summary tab |
| **My Documents** | `ui/views/documents.py` | Searchable document library cards displaying upload date, size, pages, chunk count, processing status, open-in-workspace, and confirmed delete |
| **Chat History** | `ui/views/history.py` | Persistent conversation management (`_chat_history.json`) with search, document association, message counts, reopen, and delete |
| **Settings** | `ui/views/settings.py` | Live provider reachability verification, embedding/chunking specs, FAISS vector index totals, Top-K slider (`2–8`), default viewer zoom (`75%–200%`), and safe history clearing |
| **About Project** | `ui/views/about.py` | Visual breakdown of the 9-stage RAG pipeline, complementary Map-Reduce summarization flow, and 8 core technologies |

### 8. Local Storage & Data Isolation

Uploaded PDFs and generated artifacts are isolated locally per document ID and excluded from Git:

```text
documents/
└── <document_id>_<original_filename>.pdf

document_data/
├── _chat_history.json
└── <document_id>/
    ├── metadata.json
    ├── extracted_text.txt
    ├── extraction_report.txt
    ├── index.faiss
    ├── chunks.json
    └── summary_cache.json
```

---

## Technology Stack

| Technology | Purpose |
| :--- | :--- |
| **Python 3.12** | Core runtime and backend orchestration |
| **Streamlit** | Multi-page SaaS UI, session state, and split-pane workspace |
| **PyMuPDF (`pymupdf`)** | High-DPI page rendering for OCR and interactive PDF viewing |
| **Google Gemini Vision & LLM** | Multimodal page OCR (`gemini-3.5-flash-lite`) and primary answer/summary generation |
| **OpenRouter** | Automatic fallback LLM integration (`openrouter/free`) |
| **Sentence Transformers** | 384-d semantic embeddings (`sentence-transformers/all-MiniLM-L6-v2`) |
| **FAISS (`faiss-cpu`)** | L2-normalized `IndexFlatIP` per-document vector similarity search |
| **NumPy** | Embedding array handling and normalization |
| **python-dotenv & Requests** | Environment configuration and OpenRouter HTTP API requests |
| **Git & GitHub** | Version control |

---

## Repository Structure

```text
pdf-ai-assistant/
├── .streamlit/
│   ├── config.toml                # Light SaaS theme, minimal toolbar, client config
│   └── secrets.toml.example       # Safe Auth0 / OIDC secrets template
├── extracted_results/             # Sample/CLI OCR output folder
├── sample_pdfs/                   # Sample PDF directory (PDF binaries gitignored)
├── ui/
│   ├── __init__.py
│   ├── state.py                   # Session state, persistence & workspace navigation hooks
│   ├── services.py                # Backend bridge, PyMuPDF rendering & citation validation
│   ├── theme.py                   # Custom SaaS CSS & Lucide SVG icon helper library
│   ├── components/
│   │   ├── __init__.py
│   │   ├── common.py              # Shared headers, empty states & PDF upload component
│   │   └── sidebar.py             # Collapsible dark sidebar, recent chats & health status
│   └── views/
│       ├── __init__.py
│       ├── dashboard.py           # Landing dashboard, telemetry cards & upload workflow
│       ├── workspace.py           # Split PDF viewer, RAG chat & Map-Reduce summary panel
│       ├── documents.py           # Document library & deletion workflow
│       ├── history.py             # Conversation history search & restore
│       ├── settings.py            # Provider status, RAG configuration & history reset
│       └── about.py               # Architecture & stack documentation page
├── ai_provider.py                 # Gemini primary + OpenRouter fallback text generation
├── app.py                         # Streamlit application entry point
├── document_manager.py            # Upload lifecycle, OCR orchestration & vector DB setup
├── document_summarizer.py         # Resumable hierarchical Map-Reduce summarizer & cache
├── embedding_generator.py         # SentenceTransformer model & batch embedding encoder
├── full_pdf_ocr.py                # PyMuPDF rendering + Gemini Vision OCR batch processor
├── pdf_extractor.py               # Direct embedded PDF text extraction helper
├── qa_engine.py                   # Intent classification, Focused/Document-Wide RAG & citations
├── text_processor.py              # OCR page boundary parser, cleaner & overlapping chunker
├── vector_database.py             # FAISS index serialization, search & diversity ranking
├── .env.example                   # Environment template
├── .gitignore                     # Excludes venv, .env, documents/, document_data/, vector_store/
├── alembic.ini                    # Alembic migration configuration
├── db/                            # PostgreSQL SQLAlchemy foundation (Stage 5A)
│   ├── config.py                  # Storage mode, engine pooling, session lifecycle
│   ├── models.py                  # Multi-tenant ORM models and composite constraints
│   └── repositories.py            # Tenant-scoped database repository functions
├── migrations/                    # Alembic schema migrations
├── requirements.txt               # Project dependencies file
└── README.md
```

---

## Running Locally

### Prerequisites

- **Python 3.12**
- **Git**
- A **Google Gemini API key** (and optionally an **OpenRouter API key** for automatic fallback)

### 1. Clone the Repository

```bash
git clone https://github.com/Amit94083/AI-Based-PDF-Question-Answering-System.git
cd AI-Based-PDF-Question-Answering-System
```

*(If your workspace root contains the `pdf-ai-assistant/` subdirectory as the Git root, run commands from inside that folder.)*

### 2. Create a Virtual Environment & Install Dependencies

**Windows (PowerShell):**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**

```bash
python -m venv venv
source venv/bin/activate
pip install streamlit pymupdf sentence-transformers faiss-cpu numpy google-genai python-dotenv requests
```

*(Note: `app.py` automatically sets `KMP_DUPLICATE_LIB_OK=TRUE`, `OPENBLAS_NUM_THREADS=1`, and `OMP_NUM_THREADS=1` before importing Streamlit/FAISS/PyTorch to prevent OpenMP initialization conflicts on Windows.)*

### 3. Configure Environment Variables

Create a `.env` file in the repository root with your API credentials:

```env
GEMINI_API_KEY=your_gemini_api_key_here
OPENROUTER_API_KEY=your_openrouter_api_key_here
```

- `GEMINI_API_KEY` powers page-by-page Vision OCR, primary question answering, and Map-Reduce summarization.
- `OPENROUTER_API_KEY` enables automatic failover if Gemini returns an error during QA or summarization.
- Never commit `.env` or expose real API keys.

### 4. Start the Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal (by default `http://localhost:8501`).

### 5. Standalone Pipeline Utilities (Optional)

Backend modules can also be invoked independently for testing or CLI verification:

```powershell
python ai_provider.py
python embedding_generator.py
```

---

## PostgreSQL Database & Migrations (Stage 5A Foundation)

Stage 5A introduces a PostgreSQL + SQLAlchemy 2.x + `psycopg` 3 + Alembic database foundation alongside the existing local persistence layer.

### 1. Storage Mode (`APP_STORAGE_MODE`)

- **`APP_STORAGE_MODE=local` (default)**: Keeps all runtime behavior on the existing local filesystem and JSON persistence (`documents/`, `document_data/`, `index.faiss`, `chunks.json`, `metadata.json`, `summary_cache.json`, and `_chat_history.json`). No database connection is opened during application startup.
- **`APP_STORAGE_MODE=postgres`**: Reserved for upcoming multi-user SaaS stages. When enabled, `DATABASE_URL` must be configured or `db.config` raises `DatabaseConfigError`.

> **Current Stage 5A Scope:** Document management, FAISS vector search, full-document summarization caches, and conversation history continue running on `local` storage while authentication and migration cutovers are built in subsequent stages.

### 2. Environment Configuration

Copy `.env.example` to `.env` and set your PostgreSQL connection string when preparing a database environment:

```env
APP_STORAGE_MODE=local
DATABASE_URL=postgresql+psycopg://postgres:your_db_password_here@localhost:5432/pdf_ai_assistant
```

Optional pooling variables (`DB_POOL_SIZE`, `DB_MAX_OVERFLOW`, `DB_POOL_TIMEOUT`, `DB_POOL_RECYCLE`) are documented in `.env.example`.

### 3. Alembic Setup & Migrations

Alembic is already initialized via `alembic.ini` and `migrations/env.py`, reading `DATABASE_URL` from the environment against `db.models.Base.metadata`:

```powershell
# Inspect generated PostgreSQL DDL offline (no database server required)
alembic upgrade head --sql

# Apply migrations to a configured PostgreSQL database
alembic upgrade head

# Create a new migration after model changes (development)
alembic revision --autogenerate -m "describe_change"
```

---

## Auth0 OIDC Configuration (Stage 5B Preparation)

Streamlit (`1.69.0`) supports native OpenID Connect (`st.login()`, `st.user`, `st.logout()`) powered by `Authlib`.

### 1. Local Auth0 Setup

1. Create `.streamlit/secrets.toml` from the checked-in template (never commit `.streamlit/secrets.toml` — it is excluded in `.gitignore`):

   ```powershell
   Copy-Item .streamlit/secrets.toml.example .streamlit/secrets.toml
   ```

2. Generate a strong random `cookie_secret` (for example using Python):

   ```powershell
   python -c "import secrets; print(secrets.token_urlsafe(32))"
   ```

3. Populate `.streamlit/secrets.toml` with your Auth0 **PDF AI Assistant** application credentials:

   - `redirect_uri`: `"http://localhost:8501/oauth2callback"`
   - `cookie_secret`: the generated random secret
   - `client_id`: your Auth0 Application Client ID
   - `client_secret`: your Auth0 Application Client Secret
   - `server_metadata_url`: `"https://<YOUR_AUTH0_DOMAIN>/.well-known/openid-configuration"`

4. Ensure your Auth0 application settings include:
   - **Allowed Callback URLs**: `http://localhost:8501/oauth2callback`
   - **Allowed Logout URLs**: `http://localhost:8501`
   - **Allowed Web Origins**: `http://localhost:8501`

### 2. Local Mode Compatibility

- Keeping `APP_STORAGE_MODE=local` in `.env` preserves full single-user local RAG behavior without requiring Auth0 login guards during Stage 5B setup.

---

## Verification & Testing

The application and pipeline behavior have been verified across multiple automated test scripts (using Streamlit `AppTest`, mocked LLM checks for deterministic runs, and real processed 118-page PDF index/cache checks):

- **Syntax & Git integrity**: `py_compile` across all Python modules and `git diff --check` pass cleanly.
- **OCR Boundary Isolation**: Failed OCR markers (`PAGE N` / `[EXTRACTION FAILED: ...]`) are excluded from adjacent pages and generate zero contaminated FAISS chunks.
- **Vector Retrieval & Multi-Concept Diversity**: Single-concept queries retain Focused Top-4 retrieval, while multi-concept queries represent distinct concepts with relevance guards and overlap deduplication.
- **Map-Reduce Summarization**: Validated batch checkpointing, resume recovery, hierarchical reduction, oversized-segment condensation, and fingerprint-based cache invalidation.
- **Citation & Workspace State Safety**: Verified cross-document source rejection, invalid/OCR-failed page filtering, `Chat -> Split` auto-switching on citation clicks, document/conversation state isolation, and Gemini -> OpenRouter fallback.

---

## Security & Privacy

- Never commit `.env` files, Streamlit secrets (`.streamlit/secrets.toml`), or API credentials.
- Uploaded PDFs (`documents/`), extracted OCR text, vector indexes, cached summaries, and saved chats (`document_data/`) are excluded from Git via `.gitignore`.
- Technical exceptions and internal file paths are logged server-side and replaced with safe user-facing messages in the UI.
- Citation normalization rejects references belonging to other documents or referencing unverified/out-of-range page numbers.

---

## Development Roadmap

- **Dependency & Template Packaging**: Populate pinned versions in `requirements.txt` and documented keys in `.env.example`.
- **Automated Test Suite Integration**: Organize verification scripts into a formal `tests/` directory runnable via `pytest`.
- **Container & Deployment Support**: Add `Dockerfile` / deployment configuration for portable cloud hosting.
- **OCR & Model Flexibility**: Configurable OCR batching parameters, optional local embedded-text fast path for text-native PDFs, and selectable LLM models.

---

## Project Status

**PDF AI Assistant (`v1.0.0`)** is functional and actively maintained. The core Hybrid RAG pipeline, multimodal Vision OCR ingestion, resumable Map-Reduce summarization, validated PDF citation navigation, and Streamlit SaaS workspace are implemented and verified.
