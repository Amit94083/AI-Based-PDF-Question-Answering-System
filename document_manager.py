"""
Document Lifecycle Manager:
- Secure PDF upload validation (%PDF- signature, encryption, page & size limits)
- Project-anchored storage & path containment validation
- OCR + FAISS vector index orchestration & safe deletion
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pymupdf as fitz

from app_logging import get_logger, sanitize_error_message
from full_pdf_ocr import process_pdf
from vector_database import build_vector_database, invalidate_vector_database_cache

logger = get_logger("document_manager")

# ==========================================
# 1. CONFIGURATION (PROJECT-ANCHORED)
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent
DOCUMENTS_FOLDER = PROJECT_ROOT / "documents"
DOCUMENT_DATA_FOLDER = PROJECT_ROOT / "document_data"

DOCUMENTS_FOLDER.mkdir(exist_ok=True)
DOCUMENT_DATA_FOLDER.mkdir(exist_ok=True)

DEFAULT_MAX_PDF_PAGES = 300
DEFAULT_MAX_UPLOAD_SIZE_MB = 150


class PDFValidationError(ValueError):
    """User-safe validation error raised for rejected PDF uploads or unsafe paths."""


def get_max_pdf_pages() -> int:
    """Return configured maximum allowed PDF pages (defaults to 300)."""
    raw = (os.getenv("MAX_PDF_PAGES") or "").strip()
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            logger.warning("Invalid MAX_PDF_PAGES value ignored; using default %s.", DEFAULT_MAX_PDF_PAGES)
    return DEFAULT_MAX_PDF_PAGES


def get_max_upload_size_bytes() -> int:
    """Return configured maximum upload size in bytes without requiring Streamlit runtime."""
    env_raw = (os.getenv("MAX_UPLOAD_SIZE_MB") or "").strip()
    if env_raw:
        try:
            val = int(env_raw)
            if val > 0:
                return val * 1024 * 1024
        except ValueError:
            pass
    try:
        import streamlit as st

        configured = st.get_option("server.maxUploadSize")
        if configured and int(configured) > 0:
            return int(configured) * 1024 * 1024
    except Exception:
        pass
    return DEFAULT_MAX_UPLOAD_SIZE_MB * 1024 * 1024


# ==========================================
# 2. PATH SAFETY & CONTAINMENT HELPERS
# ==========================================

def _sanitize_pdf_filename(raw_name: str | None) -> str:
    """Validate uploaded filename against path traversal and enforce .pdf extension."""
    if not raw_name or not isinstance(raw_name, str) or "\x00" in raw_name:
        raise PDFValidationError("Invalid PDF filename.")

    normalized = raw_name.replace("\\", "/").strip()
    if "/" in normalized or ".." in normalized or ":" in normalized:
        basename = os.path.basename(normalized)
        # Reject explicit traversal payloads cleanly instead of silently laundering '../evil.pdf'
        if normalized.startswith(("/", "\\")) or ".." in normalized.split("/") or re.match(r"^[A-Za-z]:", normalized):
            raise PDFValidationError("Invalid filename path.")
    else:
        basename = normalized

    basename = re.sub(r"[\x00-\x1f\x7f]+", "", basename).strip()
    if not basename or basename in (".", "..") or "/" in basename or "\\" in basename:
        raise PDFValidationError("Invalid PDF filename.")

    if not basename.lower().endswith(".pdf"):
        raise PDFValidationError("Only PDF (.pdf) files are supported.")

    return basename


def _has_symlink_component(path: Path, base: Path) -> bool:
    """Check whether `path` or any existing ancestor under `base` is a symlink."""
    try:
        if path.is_symlink():
            return True
    except OSError:
        return True

    curr = path
    base_resolved = base.resolve(strict=False)
    while curr != base and curr != curr.parent:
        try:
            if curr.is_symlink():
                return True
        except OSError:
            return True
        if curr.resolve(strict=False) == base_resolved:
            break
        curr = curr.parent
    return False


def resolve_managed_path(
    raw_path: str | Path,
    allowed_dir: Path,
    *,
    require_prefix: str | None = None,
) -> Path:
    """
    Resolve `raw_path` relative to `PROJECT_ROOT` (or `allowed_dir.parent`) and
    enforce strict containment strictly inside `allowed_dir`, rejecting symlinks,
    traversal escapes, and directory-root deletion targets.
    """
    if raw_path is None:
        raise PDFValidationError("Managed path is missing.")
    raw_str = str(raw_path).strip()
    if not raw_str or "\x00" in raw_str:
        raise PDFValidationError("Invalid managed file path.")

    allowed_resolved = allowed_dir.resolve(strict=False)
    candidate_input = Path(raw_str)

    if candidate_input.is_absolute():
        candidate_raw = candidate_input
    else:
        # Support both project-relative ("documents/...") and test-root-relative paths
        parent_anchor = allowed_dir.parent
        under_parent = parent_anchor / candidate_input
        under_project = PROJECT_ROOT / candidate_input
        if under_parent.resolve(strict=False).is_relative_to(allowed_resolved):
            candidate_raw = under_parent
        else:
            candidate_raw = under_project

    if _has_symlink_component(candidate_raw, allowed_dir):
        raise PDFValidationError("Symbolic link paths are not permitted in managed storage.")

    resolved = candidate_raw.resolve(strict=False)
    if resolved == allowed_resolved or not resolved.is_relative_to(allowed_resolved):
        raise PDFValidationError("Path escapes managed storage boundaries.")

    if require_prefix and not resolved.name.startswith(require_prefix):
        raise PDFValidationError("Managed file name does not match its document ID.")

    return resolved


def _normalize_loaded_metadata(metadata: dict[str, Any], document_id: str) -> dict[str, Any]:
    """Return metadata copy with `storage_dir` and `pdf_path` resolved relative to project root."""
    out = dict(metadata)
    storage_dir = DOCUMENT_DATA_FOLDER / document_id
    out["storage_dir"] = str(storage_dir.resolve(strict=False))

    raw_pdf = out.get("pdf_path")
    if raw_pdf:
        try:
            safe_pdf = resolve_managed_path(
                raw_pdf,
                DOCUMENTS_FOLDER,
                require_prefix=f"{document_id}_",
            )
            out["pdf_path"] = str(safe_pdf)
        except PDFValidationError:
            # Leave unresolvable/tampered paths visibly marked as invalid rather than resolving outside storage
            out["pdf_path"] = ""
    return out


# ==========================================
# 3. SECURE PDF UPLOAD VALIDATION & SAVE
# ==========================================

def validate_uploaded_pdf(
    uploaded_file: Any,
    max_pages: int | None = None,
    max_size_bytes: int | None = None,
) -> tuple[str, bytes, int]:
    """
    Validate an uploaded PDF BEFORE saving or running OCR:
    - Safe filename & `.pdf` extension
    - Non-empty and within configured max upload size
    - `%PDF-` binary signature
    - Readable non-encrypted PDF structure via PyMuPDF
    - Page count in [1, max_pages]

    Reads uploaded bytes at most once.
    Returns `(safe_filename, file_bytes, total_pages)`.
    """
    if uploaded_file is None:
        raise PDFValidationError("No PDF file provided.")

    safe_filename = _sanitize_pdf_filename(getattr(uploaded_file, "name", None))

    size_limit = max_size_bytes if max_size_bytes is not None else get_max_upload_size_bytes()
    page_limit = max_pages if max_pages is not None else get_max_pdf_pages()

    declared_size = getattr(uploaded_file, "size", None)
    if isinstance(declared_size, int):
        if declared_size <= 0:
            raise PDFValidationError("Uploaded PDF is empty.")
        if declared_size > size_limit:
            max_mb = max(1, round(size_limit / (1024 * 1024)))
            raise PDFValidationError(
                f"PDF exceeds the maximum allowed upload size of {max_mb} MB."
            )

    if hasattr(uploaded_file, "getvalue"):
        file_bytes = uploaded_file.getvalue()
    elif hasattr(uploaded_file, "read"):
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        file_bytes = uploaded_file.read()
    else:
        raise PDFValidationError("Unsupported uploaded file object.")

    if not file_bytes:
        raise PDFValidationError("Uploaded PDF is empty.")

    actual_size = len(file_bytes)
    if actual_size > size_limit:
        max_mb = max(1, round(size_limit / (1024 * 1024)))
        raise PDFValidationError(
            f"PDF exceeds the maximum allowed upload size of {max_mb} MB."
        )

    # Verify true %PDF- magic header (allowing optional leading UTF-8 BOM / whitespace)
    header_probe = file_bytes[:1024].lstrip(b"\xef\xbb\xbf \t\r\n")
    if not header_probe.startswith(b"%PDF-"):
        raise PDFValidationError(
            "Invalid file format: uploaded file does not have a valid %PDF- signature."
        )

    try:
        pdf_doc = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise PDFValidationError(
            "Uploaded file appears corrupted or unreadable as a PDF."
        ) from exc

    try:
        if getattr(pdf_doc, "is_encrypted", False) or getattr(pdf_doc, "needs_pass", False):
            raise PDFValidationError(
                "Encrypted or password-protected PDFs are not supported. Please unlock the PDF and try again."
            )

        total_pages = len(pdf_doc)
        if total_pages <= 0:
            raise PDFValidationError("Uploaded PDF contains zero pages.")

        if total_pages > page_limit:
            raise PDFValidationError(
                f"PDF has {total_pages} pages, exceeding the maximum allowed limit of {page_limit} pages."
            )
    finally:
        pdf_doc.close()

    return safe_filename, file_bytes, total_pages


def _atomic_write_bytes(dest_path: Path, data: bytes) -> None:
    """Write bytes to a temp file in `dest_path.parent` and atomically replace."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(dest_path.parent),
            prefix=f".{dest_path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(data)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, dest_path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def save_uploaded_pdf(uploaded_file: Any) -> dict[str, Any]:
    """
    Validate and atomically save an uploaded PDF inside `DOCUMENTS_FOLDER`.
    Returns dict with `document_id`, `pdf_path`, `original_filename`, and `validated_pages`.
    """
    original_filename, file_bytes, total_pages = validate_uploaded_pdf(uploaded_file)

    document_id = uuid.uuid4().hex
    saved_filename = f"{document_id}_{original_filename}"
    DOCUMENTS_FOLDER.mkdir(parents=True, exist_ok=True)
    pdf_path = resolve_managed_path(
        DOCUMENTS_FOLDER / saved_filename,
        DOCUMENTS_FOLDER,
        require_prefix=f"{document_id}_",
    )

    _atomic_write_bytes(pdf_path, file_bytes)

    return {
        "document_id": document_id,
        "pdf_path": str(pdf_path),
        "original_filename": original_filename,
        "validated_pages": total_pages,
    }


# ==========================================
# 4. PROCESS UPLOADED DOCUMENT
# ==========================================

def process_document(
    uploaded_file: Any,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """
    Complete document processing workflow:
    1. Validate and save uploaded PDF cleanly before creating storage_dir.
    2. Extract text using Gemini Vision OCR.
    3. Generate embeddings and build isolated FAISS database.
    4. Save document metadata.
    """
    saved_document = save_uploaded_pdf(uploaded_file)

    document_id = saved_document["document_id"]
    pdf_path = Path(saved_document["pdf_path"])
    original_filename = saved_document["original_filename"]

    DOCUMENT_DATA_FOLDER.mkdir(parents=True, exist_ok=True)
    storage_dir = resolve_managed_path(
        DOCUMENT_DATA_FOLDER / document_id,
        DOCUMENT_DATA_FOLDER,
        require_prefix=document_id,
    )

    try:
        logger.info(
            "Starting PDF extraction for document %s (%s pages).",
            document_id,
            saved_document.get("validated_pages", "?"),
        )

        ocr_result = process_pdf(
            pdf_path=str(pdf_path),
            output_folder=str(storage_dir),
            progress_callback=progress_callback,
        )

        extracted_text = ocr_result["text"]
        if not extracted_text.strip():
            raise PDFValidationError("No text could be extracted from the PDF.")

        logger.info("Building vector database for document %s.", document_id)

        vector_result = build_vector_database(
            text=extracted_text,
            storage_dir=str(storage_dir),
        )

        metadata = {
            "document_id": document_id,
            "original_filename": original_filename,
            "pdf_path": str(pdf_path),
            "storage_dir": str(storage_dir),
            "total_pages": ocr_result["total_pages"],
            "successful_pages": ocr_result["successful_pages"],
            "failed_pages": len(ocr_result["failed_pages"]),
            "total_chunks": vector_result["total_chunks"],
            "vector_dimensions": vector_result["vector_dimensions"],
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "completed",
        }

        metadata_path = storage_dir / "metadata.json"
        _atomic_write_bytes(
            metadata_path,
            json.dumps(metadata, ensure_ascii=False, indent=4).encode("utf-8"),
        )

        logger.info(
            "Document %s processed cleanly (%s chunk(s)).",
            document_id,
            metadata["total_chunks"],
        )
        return metadata

    except Exception as exc:
        logger.warning(
            "Aborting ingestion for document %s; cleaning up incomplete artifacts (%s).",
            document_id,
            sanitize_error_message(exc),
        )
        try:
            safe_pdf = resolve_managed_path(
                pdf_path,
                DOCUMENTS_FOLDER,
                require_prefix=f"{document_id}_",
            )
            if safe_pdf.exists():
                safe_pdf.unlink()
        except Exception:
            pass

        try:
            safe_dir = resolve_managed_path(
                storage_dir,
                DOCUMENT_DATA_FOLDER,
                require_prefix=document_id,
            )
            invalidate_vector_database_cache(safe_dir)
            if safe_dir.exists():
                shutil.rmtree(safe_dir)
        except Exception:
            pass

        raise


# ==========================================
# 5. DOCUMENT RETRIEVAL & SAFE DELETION
# ==========================================

def get_all_documents() -> list[dict[str, Any]]:
    """Return metadata of all successfully processed PDFs."""
    documents: list[dict[str, Any]] = []

    if not DOCUMENT_DATA_FOLDER.exists():
        return documents

    for folder in DOCUMENT_DATA_FOLDER.iterdir():
        if not folder.is_dir() or folder.is_symlink():
            continue

        try:
            folder_id = uuid.UUID(folder.name).hex
        except (ValueError, TypeError, AttributeError):
            continue

        metadata_path = folder / "metadata.json"
        if not metadata_path.exists():
            continue

        try:
            with open(metadata_path, "r", encoding="utf-8") as file:
                metadata = json.load(file)
            if isinstance(metadata, dict) and metadata.get("status") == "completed":
                documents.append(_normalize_loaded_metadata(metadata, folder_id))
        except (OSError, json.JSONDecodeError):
            continue

    documents.sort(
        key=lambda item: item.get("created_at", ""),
        reverse=True,
    )
    return documents


def get_document(document_id: str) -> dict[str, Any] | None:
    """Retrieve metadata for one document by UUID."""
    try:
        normalized_id = uuid.UUID(document_id).hex
    except (ValueError, TypeError, AttributeError):
        return None

    try:
        storage_dir = resolve_managed_path(
            DOCUMENT_DATA_FOLDER / normalized_id,
            DOCUMENT_DATA_FOLDER,
            require_prefix=normalized_id,
        )
    except PDFValidationError:
        return None

    metadata_path = storage_dir / "metadata.json"
    if not metadata_path.exists():
        return None

    with open(metadata_path, "r", encoding="utf-8") as file:
        raw_meta = json.load(file)
    return _normalize_loaded_metadata(raw_meta, normalized_id)


def delete_document(document_id: str) -> bool:
    """
    Safely delete a PDF and its associated document data folder after validating
    strict path containment inside `DOCUMENTS_FOLDER` and `DOCUMENT_DATA_FOLDER`.
    """
    try:
        normalized_id = uuid.UUID(document_id).hex
    except (ValueError, TypeError, AttributeError):
        raise ValueError("Invalid document ID.")

    storage_dir = resolve_managed_path(
        DOCUMENT_DATA_FOLDER / normalized_id,
        DOCUMENT_DATA_FOLDER,
        require_prefix=normalized_id,
    )
    metadata_path = storage_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError("Document not found.")

    with open(metadata_path, "r", encoding="utf-8") as file:
        raw_meta = json.load(file)

    raw_pdf_path = raw_meta.get("pdf_path")
    if raw_pdf_path:
        # Validate against tampering BEFORE deleting anything
        safe_pdf_path = resolve_managed_path(
            raw_pdf_path,
            DOCUMENTS_FOLDER,
            require_prefix=f"{normalized_id}_",
        )
        if safe_pdf_path.exists():
            safe_pdf_path.unlink()

    invalidate_vector_database_cache(storage_dir)
    if storage_dir.exists():
        shutil.rmtree(storage_dir)

    logger.info("Deleted document %s cleanly.", normalized_id)
    return True
