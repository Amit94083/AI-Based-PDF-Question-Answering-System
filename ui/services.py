"""
Adapter services connecting the modular UI layer to the existing backend modules.
All PDF extraction, chunking, embedding, FAISS retrieval, and LLM generation
remain delegated to the existing backend modules.
"""

from __future__ import annotations

import json
import math
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import pymupdf as fitz
import requests
import streamlit as st

import ai_provider
from app_logging import get_logger, redact_sensitive_text
import document_manager
import document_summarizer
import embedding_generator
import full_pdf_ocr
import qa_engine
import text_processor
import vector_database


logger = get_logger()


def format_friendly_error(
    raw_error: Exception | str | None,
    operation: str = "request",
) -> str:
    """
    Map technical exceptions or provider error strings to safe, user-friendly
    messages without exposing file paths, tracebacks, or API implementation details.
    """
    text = str(raw_error or "").lower()

    if any(tok in text for tok in ("429", "rate limit", "503", "unavailable", "quota", "overloaded", "high demand")):
        return (
            f"The AI service is temporarily busy or rate-limited while processing your {operation}. "
            "Please wait a moment and try again."
        )
    if any(tok in text for tok in ("api key", "401", "403", "unauthorized", "permission", "authentication")):
        return (
            "AI provider credentials are missing or were rejected. "
            "Please check your API configuration in Settings or .env."
        )
    if any(tok in text for tok in ("timeout", "timed out", "connection", "network", "dns", "ssl")):
        return (
            f"A network or timeout issue interrupted your {operation}. "
            "Please check your internet connection and try again."
        )
    if any(tok in text for tok in ("not found", "no such file", "filenotfound", "faiss", "chunks file", "inconsistent")):
        return (
            "Required document data or search index files could not be loaded. "
            "Try reopening or re-processing the document."
        )
    if any(tok in text for tok in ("max_reduce_words", "oversized", "maximum depth", "stalled", "context")):
        return (
            "The document content could not be condensed within the configured summary size limits. "
            "Please try regenerating or reducing batch size."
        )
    if isinstance(raw_error, document_manager.PDFValidationError):
        return redact_sensitive_text(str(raw_error))
    if isinstance(raw_error, ValueError) or "please enter" in text or "cannot be empty" in text:
        return "The input provided could not be processed. Please review it and try again."

    return (
        f"An unexpected error occurred while processing your {operation}. "
        "Technical details have been recorded in the application logs."
    )


def log_and_format_error(
    operation: str,
    error: Exception | str | None,
) -> str:
    """Log full technical error details for debugging and return a safe user message."""
    if isinstance(error, Exception):
        logger.exception("Error during %s: %s", operation, error)
    else:
        logger.error("Error during %s: %s", operation, error)
    return format_friendly_error(error, operation=operation)


# ==========================================
# DOCUMENT & QA BACKEND WRAPPERS
# ==========================================

def _document_folder_signature(data_folder: Path) -> tuple[tuple[str, int, int], ...]:
    """Build lightweight directory+metadata stat signature without parsing JSON files."""
    if not data_folder.exists():
        return ()
    entries: list[tuple[str, int, int]] = []
    try:
        with os.scandir(data_folder) as it:
            for entry in it:
                if not entry.is_dir() or entry.is_symlink():
                    continue
                meta_path = Path(entry.path) / "metadata.json"
                if meta_path.exists():
                    st_res = meta_path.stat()
                    entries.append((entry.name, int(st_res.st_mtime_ns), int(st_res.st_size)))
                else:
                    entries.append((entry.name, 0, -1))
    except OSError:
        return ()
    entries.sort()
    return tuple(entries)


@st.cache_data(show_spinner=False, max_entries=8)
def _fetch_all_documents_cached(
    data_folder_str: str,
    folder_sig: tuple[tuple[str, int, int], ...],
) -> list[dict[str, Any]]:
    """Cache processed document list across reruns until folder metadata changes."""
    del data_folder_str, folder_sig
    return document_manager.get_all_documents()


def invalidate_documents_cache() -> None:
    """Explicitly clear cached document listing after upload or deletion."""
    _fetch_all_documents_cached.clear()


def fetch_all_documents() -> list[dict[str, Any]]:
    """Return all processed documents using lightweight metadata-stat caching."""
    data_folder = Path(document_manager.DOCUMENT_DATA_FOLDER)
    sig = _document_folder_signature(data_folder)
    docs = _fetch_all_documents_cached(str(data_folder.resolve(strict=False)), sig)
    return [dict(doc) for doc in docs]


def fetch_document(document_id: str | None) -> dict[str, Any] | None:
    """Return metadata for a single document if available."""
    if not document_id:
        return None
    return document_manager.get_document(document_id)


def ingest_pdf(
    uploaded_file: Any,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Process an uploaded PDF using the existing backend pipeline."""
    result = document_manager.process_document(
        uploaded_file,
        progress_callback=progress_callback,
    )
    invalidate_documents_cache()
    return result


def remove_document(document_id: str) -> bool:
    """Delete a processed document and its FAISS index."""
    ok = document_manager.delete_document(document_id)
    invalidate_documents_cache()
    return ok


def ask_document_question(
    question: str,
    storage_dir: str,
    top_k: int = 4,
) -> dict[str, Any]:
    """Run RAG retrieval and LLM answer generation via qa_engine."""
    return qa_engine.answer_question(
        question=question,
        top_k=top_k,
        storage_dir=storage_dir,
    )


# ==========================================
# CONFIGURATION & HEALTH INTROSPECTION
# ==========================================

def get_max_upload_size_mb() -> int:
    """Read the actual configured Streamlit max upload size in MB."""
    configured = st.get_option("server.maxUploadSize")
    return int(configured) if configured else 200


def get_backend_config() -> dict[str, Any]:
    """Inspect real backend configuration constants without duplicating them."""
    chunk_defaults = text_processor.create_chunks.__defaults__ or (180, 40)
    emb_model = embedding_generator.get_embedding_model()
    dim_fn = getattr(
        emb_model,
        "get_embedding_dimension",
        emb_model.get_sentence_embedding_dimension,
    )
    return {
        "gemini_model": ai_provider.GEMINI_MODEL,
        "openrouter_model": (ai_provider.OPENROUTER_MODEL or "").strip() or "Disabled (OPENROUTER_MODEL not configured)",
        "gemini_configured": bool((ai_provider.GEMINI_API_KEY or "").strip()),
        "openrouter_configured": bool((ai_provider.OPENROUTER_API_KEY or "").strip() and (ai_provider.OPENROUTER_MODEL or "").strip()),
        "ocr_model": full_pdf_ocr.MODEL_NAME,
        "ocr_dpi": full_pdf_ocr.DPI,
        "ocr_batch_size": full_pdf_ocr.BATCH_SIZE,
        "ocr_batch_delay": full_pdf_ocr.BATCH_DELAY,
        "embedding_model": embedding_generator.MODEL_NAME,
        "embedding_dimension": dim_fn(),
        "chunk_size_words": chunk_defaults[0],
        "chunk_overlap_words": chunk_defaults[1],
        "vector_db_engine": "FAISS (IndexFlatIP · Cosine Similarity)",
        "documents_folder": str(document_manager.DOCUMENTS_FOLDER),
        "document_data_folder": str(document_manager.DOCUMENT_DATA_FOLDER),
        "max_upload_size_mb": get_max_upload_size_mb(),
    }


def get_system_health() -> dict[str, Any]:
    """
    Distinguish API key configuration status from verified live availability.
    Never claims an external provider is 'Online' solely from key presence.
    """
    has_gemini = bool((ai_provider.GEMINI_API_KEY or "").strip())
    has_openrouter = bool(
        (ai_provider.OPENROUTER_API_KEY or "").strip()
        and (ai_provider.OPENROUTER_MODEL or "").strip()
    )
    live_map = st.session_state.get("provider_live_status", {})
    gemini_live = live_map.get("gemini", "Not verified")
    openrouter_live = live_map.get("openrouter", "Not verified")

    if gemini_live == "Verified" or openrouter_live == "Verified":
        verified_names = []
        if gemini_live == "Verified":
            verified_names.append("Gemini")
        if openrouter_live == "Verified":
            verified_names.append("OpenRouter")
        short_label = f"Verified · {' + '.join(verified_names)}"
        healthy = True
    elif has_gemini and has_openrouter:
        short_label = "Keys Configured (2)"
        healthy = True
    elif has_gemini or has_openrouter:
        short_label = "Key Configured (1)"
        healthy = True
    else:
        short_label = "No API Keys Configured"
        healthy = False

    return {
        "healthy": healthy,
        "short_label": short_label,
        "has_gemini": has_gemini,
        "has_openrouter": has_openrouter,
        "gemini_live": gemini_live,
        "openrouter_live": openrouter_live,
    }


def verify_provider_live_availability() -> dict[str, str]:
    """
    Explicitly test live API reachability when requested by the user in Settings.
    Distinguishes configuration from verified availability.
    """
    results: dict[str, str] = {}

    if not ai_provider.GEMINI_API_KEY:
        results["gemini"] = "Not configured"
    else:
        try:
            ai_provider.generate_with_gemini("Reply with OK.")
            results["gemini"] = "Verified"
        except Exception as exc:
            logger.warning("Gemini live availability check failed: %s", exc)
            results["gemini"] = f"Unavailable ({type(exc).__name__})"

    if not (ai_provider.OPENROUTER_API_KEY or "").strip():
        results["openrouter"] = "Not configured"
    elif not (ai_provider.OPENROUTER_MODEL or "").strip():
        results["openrouter"] = "Disabled (model not set)"
    else:
        try:
            resp = requests.get(
                "https://openrouter.ai/api/v1/models",
                headers={"Authorization": f"Bearer {ai_provider.OPENROUTER_API_KEY}"},
                timeout=8,
            )
            if resp.status_code == 200:
                results["openrouter"] = "Verified"
            else:
                results["openrouter"] = f"HTTP {resp.status_code}"
        except Exception as exc:
            logger.warning("OpenRouter live availability check failed: %s", exc)
            results["openrouter"] = f"Unavailable ({type(exc).__name__})"

    st.session_state.provider_live_status = results
    return results


def get_dashboard_stats(
    documents: list[dict[str, Any]],
    conversations: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute real workspace statistics from actual documents & conversations."""
    total_documents = len(documents)
    total_pages = sum(int(doc.get("total_pages", 0)) for doc in documents)
    total_conversations = len(conversations)
    total_questions = sum(
        1
        for conv in conversations.values()
        for msg in conv.get("messages", [])
        if msg.get("role") == "user"
    )

    verified_indexes = 0
    total_vectors = 0

    for doc in documents:
        storage_dir = doc.get("storage_dir", "")
        index_path = Path(storage_dir) / "index.faiss"
        chunks_path = Path(storage_dir) / "chunks.json"
        if index_path.exists() and chunks_path.exists():
            verified_indexes += 1
            total_vectors += int(doc.get("total_chunks", 0))

    if total_documents == 0:
        vdb_status = "Standby"
        vdb_detail = "Upload a PDF to build an index"
        vdb_healthy = True
    elif verified_indexes == total_documents:
        vdb_status = "Active"
        vdb_detail = f"{total_vectors} vectors across {verified_indexes} index(es)"
        vdb_healthy = True
    else:
        vdb_status = "Degraded"
        vdb_detail = f"{verified_indexes}/{total_documents} indexes verified"
        vdb_healthy = False

    return {
        "total_documents": total_documents,
        "total_pages": total_pages,
        "total_questions": total_questions,
        "total_conversations": total_conversations,
        "vdb_status": vdb_status,
        "vdb_detail": vdb_detail,
        "vdb_healthy": vdb_healthy,
        "total_vectors": total_vectors,
    }


# ==========================================
# FORMATTING & PDF VIEWER HELPERS
# ==========================================

def format_file_size(pdf_path: str | Path) -> str:
    """Return human-readable file size from disk."""
    path = Path(pdf_path)
    if not path.exists():
        return "Unavailable"
    size_bytes = path.stat().st_size
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def format_timestamp(iso_str: str | None) -> str:
    """Format an ISO-8601 timestamp into a readable local date/time."""
    if not iso_str:
        return "—"
    try:
        dt = datetime.fromisoformat(iso_str)
        return dt.astimezone().strftime("%b %d, %Y · %I:%M %p")
    except ValueError:
        return iso_str


def format_date_short(iso_str: str | None) -> str:
    """Format an ISO-8601 timestamp into a compact date."""
    if not iso_str:
        return "—"
    try:
        dt = datetime.fromisoformat(iso_str)
        return dt.astimezone().strftime("%b %d, %Y")
    except ValueError:
        return iso_str


@st.cache_data(show_spinner=False, max_entries=64)
def _render_pdf_page_cached(
    pdf_path: str,
    mtime: float,
    page_number: int,
    zoom: float,
) -> bytes:
    """Render a single PDF page to PNG bytes via PyMuPDF."""
    del mtime  # Cache key busting only
    document = fitz.open(pdf_path)
    try:
        total = len(document)
        page_idx = max(0, min(page_number - 1, total - 1))
        page = document.load_page(page_idx)
        # Base scale 1.6 gives crisp readability on modern displays
        scale = 1.6 * zoom
        matrix = fitz.Matrix(scale, scale)
        pixmap = page.get_pixmap(matrix=matrix, colorspace=fitz.csRGB, alpha=False)
        return pixmap.tobytes("png")
    finally:
        document.close()


def render_pdf_page(pdf_path: str, page_number: int, zoom: float = 1.0) -> bytes | None:
    """Render a PDF page to PNG bytes if the file exists."""
    path = Path(pdf_path)
    if not path.exists():
        return None
    return _render_pdf_page_cached(
        str(path),
        path.stat().st_mtime,
        page_number,
        round(zoom, 2),
    )


@st.cache_data(show_spinner=False, max_entries=24)
def _parse_extracted_pages_cached(
    storage_dir: str,
    text_mtime_ns: int,
    text_size: int,
) -> dict[int, str]:
    """Parse `extracted_text.txt` once per file version into a page->text mapping."""
    del text_mtime_ns, text_size
    text_path = Path(storage_dir) / "extracted_text.txt"
    if not text_path.exists():
        return {}
    try:
        full_text = text_path.read_text(encoding="utf-8")
        pages = text_processor.extract_pages(full_text)
        return {
            int(item["page"]): str(item.get("text", ""))
            for item in pages
            if item.get("page") is not None
        }
    except OSError:
        return {}


def get_extracted_page_text(storage_dir: str, page_number: int) -> str | None:
    """Fetch the extracted OCR text for a given page number (excluding failed blocks)."""
    base = Path(storage_dir)
    text_path = base / "extracted_text.txt"
    if not text_path.exists():
        return None
    try:
        st_res = text_path.stat()
    except OSError:
        return None
    page_map = _parse_extracted_pages_cached(
        str(base.resolve(strict=False)),
        int(st_res.st_mtime_ns),
        int(st_res.st_size),
    )
    return page_map.get(page_number)


@st.cache_data(show_spinner=False, max_entries=32)
def _get_failed_ocr_pages_cached(
    storage_dir: str,
    text_mtime: float,
    report_mtime: float,
) -> dict[int, str]:
    """Return {page_number: reason} for failed OCR pages from report and extracted text."""
    del text_mtime, report_mtime
    base = Path(storage_dir)
    failed: dict[int, str] = {}

    report_path = base / "extraction_report.txt"
    if report_path.exists():
        try:
            report_text = report_path.read_text(encoding="utf-8")
            for match in re.finditer(
                r"^\s*Page\s+(\d+)\s*:\s*(.+)$",
                report_text,
                flags=re.IGNORECASE | re.MULTILINE,
            ):
                failed[int(match.group(1))] = match.group(2).strip()
        except OSError:
            pass

    text_path = base / "extracted_text.txt"
    if text_path.exists():
        try:
            raw_text = text_path.read_text(encoding="utf-8")
            failed.update(text_processor.extract_failed_pages(raw_text))
        except OSError:
            pass

    return failed


def get_failed_ocr_pages(storage_dir: str) -> dict[int, str]:
    """Return failed OCR pages for `storage_dir` using mtime-busted cache."""
    base = Path(storage_dir)
    text_path = base / "extracted_text.txt"
    report_path = base / "extraction_report.txt"
    text_mtime = text_path.stat().st_mtime if text_path.exists() else 0.0
    report_mtime = report_path.stat().st_mtime if report_path.exists() else 0.0
    return dict(_get_failed_ocr_pages_cached(str(base), text_mtime, report_mtime))


@st.cache_data(show_spinner=False, max_entries=128)
def _lookup_page_excerpts_cached(
    resolved_storage_dir: str,
    chunks_mtime_ns: int,
    chunks_size: int,
    index_mtime_ns: int,
    index_size: int,
    page_tuple: tuple[int, ...],
    clean_query: str,
) -> dict[int, str]:
    """
    Cache query-ranked and fallback excerpt lookups per document+index version+query
    so historical conversation reruns never repeat embedding/FAISS inference.
    """
    del chunks_mtime_ns, chunks_size, index_mtime_ns, index_size
    base = Path(resolved_storage_dir)
    chunks_path = base / "chunks.json"
    if not chunks_path.exists():
        return {}
    try:
        with open(chunks_path, "r", encoding="utf-8") as file:
            chunks = json.load(file)
    except (OSError, json.JSONDecodeError):
        return {}

    def _preview(text: str) -> str:
        clean = text.strip()
        return clean[:320] + ("..." if len(clean) > 320 else "")

    excerpts: dict[int, str] = {}
    remaining = set(page_tuple)

    if clean_query and chunks and (base / "index.faiss").exists():
        try:
            ranked_hits = vector_database.search_similar_chunks(
                clean_query,
                top_k=len(chunks),
                storage_dir=str(base),
            )
            for hit in ranked_hits:
                p = hit.get("page")
                if p in remaining and p not in excerpts:
                    txt = str(hit.get("text") or "").strip()
                    if txt:
                        excerpts[p] = _preview(txt)
            remaining -= set(excerpts.keys())
        except Exception as exc:
            logger.debug("Query-ranked excerpt lookup skipped (%s): %s", base.name, exc)

    if remaining:
        for chunk in chunks:
            page = chunk.get("page")
            if page in remaining and page not in excerpts:
                txt = str(chunk.get("text") or "").strip()
                if txt:
                    excerpts[page] = _preview(txt)

    return excerpts


def get_page_chunk_excerpts(
    storage_dir: str,
    page_numbers: list[int],
    query: str | None = None,
    sources: list[dict[str, Any]] | None = None,
) -> dict[int, str]:
    """
    Return grounded context excerpts per page, preferring:
    1. Exact winning-chunk excerpt stored on `sources` (when available),
    2. Cached highest-scoring FAISS match on each page for `query` (when query & index exist),
    3. Sensible fallback to the first stored chunk on that page in chunks.json.
    """
    if not page_numbers:
        return {}

    wanted = set(page_numbers)
    excerpts: dict[int, str] = {}

    def _preview(text: str) -> str:
        clean = text.strip()
        return clean[:320] + ("..." if len(clean) > 320 else "")

    # 1. Reuse stored excerpt from exact winning FAISS hit if provided (O(1), 0 FAISS/model work)
    if sources:
        for src in sources:
            if not isinstance(src, dict):
                continue
            p = src.get("page")
            ex = str(src.get("excerpt") or "").strip()
            if p in wanted and p not in excerpts and ex:
                excerpts[p] = _preview(ex)

    remaining_ordered = [p for p in page_numbers if p not in excerpts]
    if not remaining_ordered:
        return excerpts

    base = Path(storage_dir)
    chunks_path = base / "chunks.json"
    if not chunks_path.exists():
        return excerpts

    try:
        chk_st = chunks_path.stat()
        chk_sig = (int(chk_st.st_mtime_ns), int(chk_st.st_size))
    except OSError:
        return excerpts

    index_path = base / "index.faiss"
    try:
        idx_st = index_path.stat()
        idx_sig = (int(idx_st.st_mtime_ns), int(idx_st.st_size))
    except OSError:
        idx_sig = (0, -1)

    resolved_dir = str(base.resolve(strict=False))
    cached_lookup = _lookup_page_excerpts_cached(
        resolved_dir,
        chk_sig[0],
        chk_sig[1],
        idx_sig[0],
        idx_sig[1],
        tuple(dict.fromkeys(remaining_ordered)),
        (query or "").strip(),
    )
    for p, txt in cached_lookup.items():
        if p in wanted and p not in excerpts:
            excerpts[p] = txt

    return excerpts


def safe_page_number(value: Any, total_pages: int) -> int | None:
    """Validate and return an integer page number within [1, total_pages], or None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        if isinstance(value, float):
            if not math.isfinite(value) or not value.is_integer():
                return None
            page_num = int(value)
        else:
            page_num = int(str(value).strip())
    except (TypeError, ValueError):
        return None

    upper = max(1, int(total_pages))
    if 1 <= page_num <= upper:
        return page_num
    return None


def safe_similarity_pct(score: Any) -> int | None:
    """Convert a similarity score to an integer percentage constrained to [0, 100]."""
    if score is None or isinstance(score, bool):
        return None
    try:
        val = float(score)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val):
        return None
    clamped = max(0.0, min(1.0, val))
    return int(round(clamped * 100))


def normalize_source_references(
    sources: list[dict[str, Any]] | None,
    total_pages: int,
    current_document_id: str | None = None,
    conversation_document_id: str | None = None,
    failed_pages: set[int] | None = None,
) -> list[dict[str, Any]]:
    """
    Validate source references against [1, total_pages], verify document_id when
    checking against an open document, exclude failed OCR pages, constrain
    retrieved similarity scores to [0, 100], and deduplicate pages.
    """
    if not sources:
        return []

    curr_doc = str(current_document_id).strip() if current_document_id else None
    conv_doc = str(conversation_document_id).strip() if conversation_document_id else None
    if curr_doc and conv_doc and conv_doc != curr_doc:
        logger.warning(
            "Rejecting sources from mismatched conversation document %s (open document=%s)",
            conv_doc,
            curr_doc,
        )
        return []

    blocked_pages = set(failed_pages or ())
    seen_pages: set[int] = set()
    valid: list[dict[str, Any]] = []

    for item in sources:
        if not isinstance(item, dict):
            continue

        page_num = safe_page_number(item.get("page"), total_pages)
        if page_num is None:
            logger.warning(
                "Ignoring invalid source page %r (total_pages=%s)",
                item.get("page"),
                total_pages,
            )
            continue

        if page_num in blocked_pages:
            logger.warning("Excluding failed OCR page %s from source references", page_num)
            continue

        raw_src_doc = item.get("document_id")
        src_doc = str(raw_src_doc).strip() if raw_src_doc is not None and str(raw_src_doc).strip() else None

        if src_doc is not None:
            if curr_doc and src_doc != curr_doc:
                logger.warning(
                    "Rejecting cross-document citation for page %s (source document_id=%s, open=%s)",
                    page_num,
                    src_doc,
                    curr_doc,
                )
                continue
            if conv_doc and src_doc != conv_doc:
                logger.warning(
                    "Rejecting source page %s mismatched with conversation document_id=%s",
                    page_num,
                    conv_doc,
                )
                continue
        elif curr_doc:
            # Do NOT silently associate an unattached legacy source lacking document_id with an open document.
            # Allow display ONLY when rendered inside an existing saved conversation already bound to curr_doc.
            if not conv_doc or conv_doc != curr_doc:
                logger.warning(
                    "Rejecting legacy source page %s missing document_id for open document %s",
                    page_num,
                    curr_doc,
                )
                continue

        if page_num in seen_pages:
            continue
        seen_pages.add(page_num)

        src_type = item.get("source_type")
        if src_type == "summary":
            pct = None
            raw_score = None
        else:
            raw_score = item.get("score")
            pct = safe_similarity_pct(raw_score)

        normalized: dict[str, Any] = {
            "page": page_num,
            "score_pct": pct,
            "raw_score": raw_score,
        }
        if src_doc is not None:
            normalized["document_id"] = src_doc
        if src_type is not None:
            normalized["source_type"] = src_type
        if item.get("excerpt"):
            normalized["excerpt"] = str(item["excerpt"])
        valid.append(normalized)

    return valid


def check_document_index_exists(storage_dir: str) -> bool:
    """Verify whether FAISS index and chunks file exist for a document."""
    base = Path(storage_dir)
    return (base / "index.faiss").exists() and (base / "chunks.json").exists()


# ==========================================
# FULL-DOCUMENT SUMMARIZATION WRAPPERS
# ==========================================

def inspect_document_coverage(
    storage_dir: str,
    pdf_path: str | None = None,
) -> dict[str, Any]:
    """Return page coverage, word count, and failed/empty page diagnostics."""
    return document_summarizer.load_document_pages(
        storage_dir=storage_dir,
        pdf_path=pdf_path,
    )


def get_cached_document_summary(storage_dir: str) -> dict[str, Any] | None:
    """Load persisted full-document summary cache if available."""
    return document_summarizer.load_cached_summary(storage_dir)


def run_full_document_summary(
    storage_dir: str,
    pdf_path: str | None = None,
    force_refresh: bool = False,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Execute hierarchical Map-Reduce full-document summarization."""
    return document_summarizer.summarize_document(
        storage_dir=storage_dir,
        pdf_path=pdf_path,
        force_refresh=force_refresh,
        progress_callback=progress_callback,
    )


def extract_cited_pages(
    summary_text: str,
    max_page: int,
    failed_pages: set[int] | None = None,
) -> list[int]:
    """Extract sorted unique valid PDF page anchors referenced in summary text."""
    if not summary_text:
        return []
    blocked = set(failed_pages or ())
    found: set[int] = set()
    for match in re.finditer(
        r"\bPages?\s+([0-9][0-9,\s–\-and]*)",
        summary_text,
        flags=re.IGNORECASE,
    ):
        span = match.group(1)
        for part in re.finditer(r"(\d+)(?:\s*[–\-]\s*(\d+))?", span):
            start_p = int(part.group(1))
            if part.group(2):
                end_p = int(part.group(2))
                if start_p == 1 and end_p >= max_page:
                    continue
                if 1 <= start_p <= max_page and start_p not in blocked:
                    found.add(start_p)
                if 1 <= end_p <= max_page and end_p not in blocked:
                    found.add(end_p)
            elif 1 <= start_p <= max_page and start_p not in blocked:
                found.add(start_p)
    return sorted(found)
