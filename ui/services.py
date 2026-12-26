"""
Adapter services connecting the modular UI layer to the existing backend modules.
All PDF extraction, chunking, embedding, FAISS retrieval, and LLM generation
remain delegated to the existing backend modules.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import pymupdf as fitz
import streamlit as st

import ai_provider
import document_manager
import embedding_generator
import full_pdf_ocr
import qa_engine
import text_processor
import vector_database


# ==========================================
# DOCUMENT & QA BACKEND WRAPPERS
# ==========================================

def fetch_all_documents() -> list[dict[str, Any]]:
    """Return all processed documents from document_manager."""
    return document_manager.get_all_documents()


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
    return document_manager.process_document(
        uploaded_file,
        progress_callback=progress_callback,
    )


def remove_document(document_id: str) -> bool:
    """Delete a processed document and its FAISS index."""
    return document_manager.delete_document(document_id)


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
    dim_fn = getattr(
        embedding_generator.model,
        "get_embedding_dimension",
        embedding_generator.model.get_sentence_embedding_dimension,
    )
    return {
        "gemini_model": ai_provider.GEMINI_MODEL,
        "openrouter_model": ai_provider.OPENROUTER_MODEL,
        "gemini_configured": bool(ai_provider.GEMINI_API_KEY),
        "openrouter_configured": bool(ai_provider.OPENROUTER_API_KEY),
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
    """Check whether LLM providers and embedding/FAISS backend are ready."""
    has_gemini = bool(ai_provider.GEMINI_API_KEY)
    has_openrouter = bool(ai_provider.OPENROUTER_API_KEY)
    has_llm = has_gemini or has_openrouter

    if has_gemini and has_openrouter:
        label = "All Systems Operational"
        short_label = "Online · Gemini + OpenRouter"
        healthy = True
    elif has_gemini:
        label = "Operational (Gemini Active)"
        short_label = "Online · Gemini"
        healthy = True
    elif has_openrouter:
        label = "Operational (OpenRouter Fallback)"
        short_label = "Online · OpenRouter"
        healthy = True
    else:
        label = "API Key Required"
        short_label = "Setup Required"
        healthy = False

    return {
        "healthy": healthy,
        "label": label,
        "short_label": short_label,
        "has_gemini": has_gemini,
        "has_openrouter": has_openrouter,
    }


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


def get_extracted_page_text(storage_dir: str, page_number: int) -> str | None:
    """Fetch the extracted OCR text for a given page number."""
    text_path = Path(storage_dir) / "extracted_text.txt"
    if not text_path.exists():
        return None
    try:
        full_text = text_path.read_text(encoding="utf-8")
        pages = text_processor.extract_pages(full_text)
        for item in pages:
            if item.get("page") == page_number:
                return item.get("text", "")
    except OSError:
        return None
    return None


def get_page_chunk_excerpts(storage_dir: str, page_numbers: list[int]) -> dict[int, str]:
    """Read stored chunks.json to show grounded context excerpts per page."""
    chunks_path = Path(storage_dir) / "chunks.json"
    if not chunks_path.exists():
        return {}
    try:
        with open(chunks_path, "r", encoding="utf-8") as file:
            chunks = json.load(file)
    except (OSError, json.JSONDecodeError):
        return {}

    wanted = set(page_numbers)
    excerpts: dict[int, str] = {}
    for chunk in chunks:
        page = chunk.get("page")
        if page in wanted and page not in excerpts:
            text = chunk.get("text", "").strip()
            excerpts[page] = text[:320] + ("..." if len(text) > 320 else "")
    return excerpts


def check_document_index_exists(storage_dir: str) -> bool:
    """Verify whether FAISS index and chunks file exist for a document."""
    base = Path(storage_dir)
    return (base / "index.faiss").exists() and (base / "chunks.json").exists()
