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


def get_max_upload_size_mb() -> int:
    """Return configured maximum upload size in MB consistently across UI and backend."""
    env_raw = (os.getenv("MAX_UPLOAD_SIZE_MB") or "").strip()
    if env_raw:
        try:
            val = int(env_raw)
            if val > 0:
                return val
        except ValueError:
            pass
    try:
        import streamlit as st

        configured = st.get_option("server.maxUploadSize")
        if configured and int(configured) > 0:
            return int(configured)
    except Exception:
        pass
    return DEFAULT_MAX_UPLOAD_SIZE_MB


def get_max_upload_size_bytes() -> int:
    """Return configured maximum upload size in bytes without requiring Streamlit runtime."""
    return get_max_upload_size_mb() * 1024 * 1024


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


def _is_link_or_junction(target: Path) -> bool:
    """Return True if `target` is a symlink or NTFS directory junction."""
    try:
        if target.is_symlink():
            return True
        is_junction_fn = getattr(target, "is_junction", None)
        if callable(is_junction_fn) and is_junction_fn():
            return True
    except OSError:
        return True
    return False


def _storage_root_ancestors(base: Path) -> list[Path]:
    """
    Return `base` plus managed storage roots/ancestors between `PROJECT_ROOT`
    (or active storage root parent) and `base` that must be verified link-free.
    """
    base_abs = Path(os.path.abspath(str(base)))
    proj_abs = Path(os.path.abspath(str(PROJECT_ROOT)))
    docs_abs = Path(os.path.abspath(str(DOCUMENTS_FOLDER)))
    data_abs = Path(os.path.abspath(str(DOCUMENT_DATA_FOLDER)))

    stop_anchor: Path | None = None
    for anchor in (proj_abs, data_abs.parent, docs_abs.parent, base_abs.parent):
        if base_abs == anchor or base_abs.is_relative_to(anchor):
            stop_anchor = anchor
            break

    ancestors: list[Path] = [base_abs]
    curr = base_abs
    while stop_anchor is not None and curr != stop_anchor and curr != curr.parent:
        curr = curr.parent
        ancestors.append(curr)
    return ancestors


def _has_symlink_component(path: Path, base: Path) -> bool:
    """
    Check whether `path`, any intermediate component down to `base`, `base` itself,
    or managed storage ancestors above `base` is a symbolic link or NTFS junction.
    Uses lexical paths (`os.path.abspath`) before checking links so resolving an
    unsafe root cannot mask itself.
    """
    base_abs = Path(os.path.abspath(str(base)))
    curr = Path(os.path.abspath(str(path)))

    if _is_link_or_junction(curr):
        return True

    while curr != base_abs and curr != curr.parent:
        if _is_link_or_junction(curr):
            return True
        curr = curr.parent

    for ancestor in _storage_root_ancestors(base_abs):
        if _is_link_or_junction(ancestor):
            return True

    return False


def _validate_directory_tree_no_links(
    target_dir: Path,
    allowed_parent: Path,
    *,
    require_prefix: str | None = None,
) -> Path:
    """
    Verify `target_dir` sits strictly inside `allowed_parent` with zero symlinks
    or junctions anywhere in its ancestors OR recursively inside its directory tree.
    """
    safe_dir = resolve_managed_path(
        target_dir,
        allowed_parent,
        require_prefix=require_prefix,
    )
    if not safe_dir.exists():
        return safe_dir
    if not safe_dir.is_dir():
        raise PDFValidationError("Expected a managed directory for cleanup.")

    for dirpath, dirnames, filenames in os.walk(safe_dir, topdown=True, followlinks=False):
        dir_p = Path(dirpath)
        if _is_link_or_junction(dir_p):
            raise PDFValidationError(
                "Refusing recursive deletion: symbolic link or junction detected in directory tree."
            )
        for dname in dirnames:
            sub_p = dir_p / dname
            if _is_link_or_junction(sub_p):
                raise PDFValidationError(
                    "Refusing recursive deletion: symbolic link or junction detected inside directory."
                )
        for fname in filenames:
            file_p = dir_p / fname
            if _is_link_or_junction(file_p):
                raise PDFValidationError(
                    "Refusing recursive deletion: symbolic link detected inside directory."
                )

    return safe_dir


def _safe_rmtree_managed(
    target_dir: Path,
    allowed_parent: Path,
    *,
    require_prefix: str | None = None,
) -> bool:
    """Validate containment and inspect the full tree for links before removing `target_dir`."""
    safe_dir = _validate_directory_tree_no_links(
        target_dir,
        allowed_parent,
        require_prefix=require_prefix,
    )
    if not safe_dir.exists():
        return False
    invalidate_vector_database_cache(safe_dir)
    shutil.rmtree(safe_dir)
    return True


def resolve_managed_path(
    raw_path: str | Path,
    allowed_dir: Path,
    *,
    require_prefix: str | None = None,
) -> Path:
    """
    Validate lexical containment, reject symlinks/junctions across `allowed_dir`,
    storage-root ancestors, and candidate components FIRST, then confirm canonical
    resolved containment inside `allowed_dir`.
    """
    if raw_path is None:
        raise PDFValidationError("Managed path is missing.")
    raw_str = str(raw_path).strip()
    if not raw_str or "\x00" in raw_str:
        raise PDFValidationError("Invalid managed file path.")

    allowed_abs = Path(os.path.abspath(str(allowed_dir)))
    candidate_input = Path(raw_str)

    if candidate_input.is_absolute():
        candidate_abs = Path(os.path.abspath(str(candidate_input)))
    else:
        # Support both project-relative ("documents/...") and test-root-relative paths lexically
        parent_anchor = allowed_abs.parent
        under_parent_abs = Path(os.path.abspath(str(parent_anchor / candidate_input)))
        under_project_abs = Path(os.path.abspath(str(PROJECT_ROOT / candidate_input)))
        if under_parent_abs.is_relative_to(allowed_abs):
            candidate_abs = under_parent_abs
        else:
            candidate_abs = under_project_abs

    if _has_symlink_component(candidate_abs, allowed_abs):
        raise PDFValidationError("Symbolic link paths are not permitted in managed storage.")

    if candidate_abs == allowed_abs or not candidate_abs.is_relative_to(allowed_abs):
        raise PDFValidationError("Path escapes managed storage boundaries.")

    allowed_resolved = allowed_abs.resolve(strict=False)
    resolved = candidate_abs.resolve(strict=False)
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


def _fsync_directory(dir_path: Path) -> None:
    """Flush directory entry updates on platforms supporting directory fsync (POSIX)."""
    if os.name == "nt":
        return
    open_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    dir_fd = -1
    try:
        dir_fd = os.open(str(dir_path), open_flags)
        os.fsync(dir_fd)
    except OSError as exc:
        logger.debug("Directory fsync skipped for %s (%s).", dir_path.name, type(exc).__name__)
    finally:
        if dir_fd >= 0:
            try:
                os.close(dir_fd)
            except OSError:
                pass


def atomic_write_bytes(
    dest_path: str | Path,
    data: bytes | bytearray | memoryview,
    *,
    allowed_dir: str | Path,
    require_prefix: str | None = None,
    create_dir: bool = True,
) -> Path:
    """
    Atomically write `data` to `dest_path` strictly inside `allowed_dir`:
    - Validates managed-path containment and symlink/junction absence upfront.
    - Writes to a unique temporary file in the same parent directory.
    - Flushes and fsyncs the temporary file before publication.
    - Revalidates containment/link-safety immediately prior to `os.replace()`.
    - Fsyncs parent directory after publication where supported.
    - Cleans up temporary files on failure without altering any existing valid target.
    """
    if allowed_dir is None or not str(allowed_dir).strip() or "\x00" in str(allowed_dir):
        raise PDFValidationError("Approved managed base directory is required for atomic writes.")

    allowed_path = Path(os.path.abspath(str(allowed_dir)))
    safe_dest = resolve_managed_path(
        dest_path,
        allowed_path,
        require_prefix=require_prefix,
    )
    parent_dir = safe_dest.parent

    if create_dir:
        parent_dir.mkdir(parents=True, exist_ok=True)
    elif not parent_dir.exists():
        raise FileNotFoundError(f"Destination directory does not exist: {parent_dir.name}")

    if not parent_dir.is_dir() or _has_symlink_component(parent_dir, allowed_path):
        raise PDFValidationError(
            "Destination directory is not a valid link-free directory within managed storage."
        )
    if _is_link_or_junction(safe_dest) or (safe_dest.exists() and safe_dest.is_dir()):
        raise PDFValidationError("Destination path cannot be a directory, symbolic link, or junction.")

    payload = bytes(data)
    tmp_path: Path | None = None
    try:
        # Keep temp filename compact so long target names never exceed Windows MAX_PATH (260).
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(parent_dir),
            prefix=f".atom_{uuid.uuid4().hex[:8]}_",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(payload)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())

        # Revalidate immediately before publication to guard against TOCTOU link swaps
        safe_dest = resolve_managed_path(
            safe_dest,
            allowed_path,
            require_prefix=require_prefix,
        )
        if _is_link_or_junction(tmp_path):
            raise PDFValidationError("Temporary write target cannot be a symbolic link or junction.")
        if _is_link_or_junction(safe_dest) or (safe_dest.exists() and safe_dest.is_dir()):
            raise PDFValidationError("Destination path cannot be a directory, symbolic link, or junction.")

        os.replace(tmp_path, safe_dest)
        _fsync_directory(parent_dir)
        return safe_dest
    except Exception:
        if tmp_path is not None and (tmp_path.exists() or _is_link_or_junction(tmp_path)):
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def atomic_write_text(
    dest_path: str | Path,
    text: str,
    *,
    allowed_dir: str | Path,
    require_prefix: str | None = None,
    create_dir: bool = True,
    encoding: str = "utf-8",
) -> Path:
    """Atomically write UTF-8 text strictly inside `allowed_dir`."""
    return atomic_write_bytes(
        dest_path,
        text.encode(encoding),
        allowed_dir=allowed_dir,
        require_prefix=require_prefix,
        create_dir=create_dir,
    )


def _atomic_write_bytes(
    dest_path: Path,
    data: bytes,
    *,
    allowed_dir: Path | None = None,
    require_prefix: str | None = None,
) -> None:
    """Internal backward-compatible wrapper delegating to `atomic_write_bytes`."""
    base_dir = allowed_dir if allowed_dir is not None else dest_path.parent
    atomic_write_bytes(
        dest_path,
        data,
        allowed_dir=base_dir,
        require_prefix=require_prefix,
        create_dir=True,
    )


def get_tenant_root_dir(tenant_user_id: uuid.UUID | str) -> Path:
    """Return the validated storage root directory for an authenticated PostgreSQL tenant."""
    tenant_hex = uuid.UUID(str(tenant_user_id)).hex
    tenants_base = resolve_managed_path(
        DOCUMENT_DATA_FOLDER / "tenants",
        DOCUMENT_DATA_FOLDER,
        require_prefix="tenants",
    )
    tenants_base.mkdir(parents=True, exist_ok=True)
    tenant_root = resolve_managed_path(
        tenants_base / tenant_hex,
        tenants_base,
        require_prefix=tenant_hex,
    )
    tenant_root.mkdir(parents=True, exist_ok=True)
    return tenant_root


def get_tenant_document_dir(
    tenant_user_id: uuid.UUID | str,
    document_id: uuid.UUID | str,
) -> Path:
    """Return the validated unique directory for a tenant's document and artifacts."""
    tenant_root = get_tenant_root_dir(tenant_user_id)
    doc_hex = uuid.UUID(str(document_id)).hex
    return resolve_managed_path(
        tenant_root / doc_hex,
        tenant_root,
        require_prefix=doc_hex,
    )


def _build_managed_pdf_filename(
    doc_hex: str,
    original_filename: str,
    target_dir: Path,
) -> str:
    """Build a `{doc_hex}_{stem}.pdf` filename bounded safely below OS path-length limits."""
    dir_len = len(os.path.abspath(str(target_dir)))
    # Keep complete destination path <= 240 chars to stay well below Windows MAX_PATH (260).
    max_stem_len = 240 - dir_len - 1 - len(doc_hex) - 1 - 4
    if max_stem_len <= 0:
        return f"{doc_hex}_.pdf"
    raw_stem = Path(original_filename).stem or "document"
    bounded_stem = raw_stem[:max_stem_len].rstrip(" .") or "d"
    return f"{doc_hex}_{bounded_stem}.pdf"


def save_uploaded_pdf(
    uploaded_file: Any,
    *,
    tenant_user_id: uuid.UUID | str | None = None,
    document_id: uuid.UUID | str | None = None,
) -> dict[str, Any]:
    """
    Validate and atomically save an uploaded PDF.
    - When `tenant_user_id` is None (local mode): saves in `DOCUMENTS_FOLDER`.
    - When `tenant_user_id` is provided (PostgreSQL mode): saves inside the
      tenant-and-document-isolated namespace `document_data/tenants/<uid>/<doc_id>/`.
    """
    original_filename, file_bytes, total_pages = validate_uploaded_pdf(uploaded_file)

    doc_hex = uuid.UUID(str(document_id)).hex if document_id is not None else uuid.uuid4().hex

    created_doc_dir = False
    target_dir: Path
    if tenant_user_id is not None:
        doc_dir = get_tenant_document_dir(tenant_user_id, doc_hex)
        if doc_dir.exists():
            raise PDFValidationError("Document storage namespace already exists.")
        doc_dir.mkdir(parents=True, exist_ok=False)
        created_doc_dir = True
        target_dir = doc_dir
    else:
        DOCUMENTS_FOLDER.mkdir(parents=True, exist_ok=True)
        target_dir = DOCUMENTS_FOLDER

    saved_filename = _build_managed_pdf_filename(doc_hex, original_filename, target_dir)
    pdf_path = resolve_managed_path(
        target_dir / saved_filename,
        target_dir,
        require_prefix=f"{doc_hex}_",
    )

    try:
        atomic_write_bytes(
            pdf_path,
            file_bytes,
            allowed_dir=target_dir,
            require_prefix=f"{doc_hex}_",
            create_dir=True,
        )
    except Exception:
        if created_doc_dir and target_dir.exists():
            try:
                _safe_rmtree_managed(
                    target_dir,
                    get_tenant_root_dir(tenant_user_id),
                    require_prefix=doc_hex,
                )
            except Exception:
                pass
        raise

    return {
        "document_id": doc_hex,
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
    *,
    tenant_user_id: uuid.UUID | str | None = None,
) -> dict[str, Any]:
    """
    Complete document processing workflow:
    1. Validate and save uploaded PDF cleanly before running OCR.
    2. Extract text using Gemini Vision OCR.
    3. Generate embeddings and build isolated FAISS database.
    4. Save document metadata inside the assigned directory.
    """
    saved_document = save_uploaded_pdf(uploaded_file, tenant_user_id=tenant_user_id)

    document_id = saved_document["document_id"]
    pdf_path = Path(saved_document["pdf_path"])
    original_filename = saved_document["original_filename"]

    if tenant_user_id is not None:
        tenant_root = get_tenant_root_dir(tenant_user_id)
        storage_dir = get_tenant_document_dir(tenant_user_id, document_id)
    else:
        DOCUMENT_DATA_FOLDER.mkdir(parents=True, exist_ok=True)
        tenant_root = DOCUMENT_DATA_FOLDER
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
        if not extracted_text.strip() or int(ocr_result.get("successful_pages", 0)) <= 0:
            raise PDFValidationError("No text could be extracted from the PDF.")

        logger.info("Building vector database for document %s.", document_id)

        vector_result = build_vector_database(
            text=extracted_text,
            storage_dir=str(storage_dir),
        )

        has_unresolved = bool(
            ocr_result.get("has_unresolved_failed_pages") or ocr_result.get("failed_pages")
        )
        metadata = {
            "document_id": document_id,
            "original_filename": original_filename,
            "pdf_path": str(pdf_path),
            "storage_dir": str(storage_dir),
            "total_pages": ocr_result["total_pages"],
            "successful_pages": ocr_result["successful_pages"],
            "native_pages": int(ocr_result.get("native_pages", 0)),
            "ocr_pages": int(ocr_result.get("ocr_pages", 0)),
            "blank_pages": len(ocr_result.get("blank_pages") or []),
            "failed_pages": len(ocr_result["failed_pages"]),
            "has_unresolved_failed_pages": has_unresolved,
            "total_chunks": vector_result["total_chunks"],
            "vector_dimensions": vector_result["vector_dimensions"],
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "partial_extraction" if has_unresolved else "completed",
        }
        if tenant_user_id is not None:
            metadata["user_id"] = str(uuid.UUID(str(tenant_user_id)))

        metadata_path = resolve_managed_path(
            storage_dir / "metadata.json",
            storage_dir,
            require_prefix="metadata.json",
        )
        atomic_write_bytes(
            metadata_path,
            json.dumps(metadata, ensure_ascii=False, indent=4).encode("utf-8"),
            allowed_dir=tenant_root if tenant_user_id is not None else DOCUMENT_DATA_FOLDER,
            require_prefix="metadata.json",
            create_dir=True,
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
        if tenant_user_id is not None:
            try:
                _safe_rmtree_managed(
                    storage_dir,
                    tenant_root,
                    require_prefix=document_id,
                )
            except Exception:
                pass
            raise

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
            _safe_rmtree_managed(
                storage_dir,
                DOCUMENT_DATA_FOLDER,
                require_prefix=document_id,
            )
        except Exception:
            pass

        raise


# ==========================================
# 5. DOCUMENT RETRIEVAL & SAFE DELETION
# ==========================================

_VISIBLE_LOCAL_DOCUMENT_STATUSES = frozenset({"completed", "partial_extraction"})


def get_all_documents() -> list[dict[str, Any]]:
    """Return metadata of all usable local PDFs (completed and partial extractions)."""
    documents: list[dict[str, Any]] = []

    if not DOCUMENT_DATA_FOLDER.exists() or _is_link_or_junction(DOCUMENT_DATA_FOLDER):
        return documents

    for folder in DOCUMENT_DATA_FOLDER.iterdir():
        if not folder.is_dir() or _is_link_or_junction(folder):
            continue

        try:
            folder_id = uuid.UUID(folder.name).hex
        except (ValueError, TypeError, AttributeError):
            continue

        try:
            metadata_path = resolve_managed_path(
                folder / "metadata.json",
                folder,
                require_prefix="metadata.json",
            )
        except PDFValidationError:
            continue

        if not metadata_path.exists():
            continue

        try:
            with open(metadata_path, "r", encoding="utf-8") as file:
                metadata = json.load(file)
            if isinstance(metadata, dict) and metadata.get("status") in _VISIBLE_LOCAL_DOCUMENT_STATUSES:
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
        metadata_path = resolve_managed_path(
            storage_dir / "metadata.json",
            storage_dir,
            require_prefix="metadata.json",
        )
    except PDFValidationError:
        return None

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
    metadata_path = resolve_managed_path(
        storage_dir / "metadata.json",
        storage_dir,
        require_prefix="metadata.json",
    )
    if not metadata_path.exists():
        raise FileNotFoundError("Document not found.")

    with open(metadata_path, "r", encoding="utf-8") as file:
        raw_meta = json.load(file)

    safe_pdf_path: Path | None = None
    raw_pdf_path = raw_meta.get("pdf_path") if isinstance(raw_meta, dict) else None
    if raw_pdf_path:
        # Validate PDF path containment before deleting any files
        safe_pdf_path = resolve_managed_path(
            raw_pdf_path,
            DOCUMENTS_FOLDER,
            require_prefix=f"{normalized_id}_",
        )

    # Validate the complete storage directory tree before deleting the PDF or artifacts
    _validate_directory_tree_no_links(
        storage_dir,
        DOCUMENT_DATA_FOLDER,
        require_prefix=normalized_id,
    )

    if safe_pdf_path is not None and safe_pdf_path.exists():
        safe_pdf_path.unlink()

    _safe_rmtree_managed(
        storage_dir,
        DOCUMENT_DATA_FOLDER,
        require_prefix=normalized_id,
    )

    try:
        import vector_database

        vector_database.invalidate_vector_database_cache(storage_dir)
    except Exception:
        pass

    logger.info("Deleted document %s cleanly.", normalized_id)
    return True


def delete_tenant_document_files(
    tenant_user_id: uuid.UUID | str,
    document_id: uuid.UUID | str,
    *,
    expected_pdf_path: str | Path | None = None,
    expected_storage_dir: str | Path | None = None,
) -> bool:
    """
    Safely delete physical files belonging to an owned PostgreSQL tenant document.
    Validates strict path containment and inspects the entire directory tree for
    symbolic links or Windows junctions before removing anything.
    """
    doc_hex = uuid.UUID(str(document_id)).hex
    tenant_root = get_tenant_root_dir(tenant_user_id)
    assigned_dir = get_tenant_document_dir(tenant_user_id, doc_hex)

    if expected_storage_dir:
        resolved_storage = resolve_managed_path(
            expected_storage_dir,
            tenant_root,
            require_prefix=doc_hex,
        )
        if resolved_storage != assigned_dir:
            raise PDFValidationError("Document storage directory escapes assigned tenant namespace.")

    if expected_pdf_path:
        resolve_managed_path(
            expected_pdf_path,
            assigned_dir,
            require_prefix=f"{doc_hex}_",
        )

    removed = _safe_rmtree_managed(
        assigned_dir,
        tenant_root,
        require_prefix=doc_hex,
    )
    if removed:
        try:
            import vector_database

            vector_database.invalidate_vector_database_cache()
        except Exception:
            pass
        logger.info("Deleted tenant document directory %s cleanly.", doc_hex)
    return removed
