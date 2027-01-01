"""
Adapter services connecting the modular UI layer to the existing backend modules.
All PDF extraction, chunking, embedding, FAISS retrieval, and LLM generation
remain delegated to the existing backend modules.
"""

from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import re
import stat
import tempfile
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pymupdf as fitz
import requests
import streamlit as st

import ai_provider
from app_logging import get_logger, redact_sensitive_text, sanitize_error_message
from db.config import get_db_session, is_postgres_mode
from db.repositories import (
    ACTIVE_JOB_STATUSES,
    DuplicateActiveJobError,
    InvalidJobStateError,
    OwnershipViolationError,
    create_document as db_create_document,
    delete_document_for_user as db_delete_document_for_user,
    enqueue_processing_job as db_enqueue_processing_job,
    get_document_for_user as db_get_document_for_user,
    list_documents_for_user as db_list_documents_for_user,
    list_processing_jobs_for_user as db_list_processing_jobs_for_user,
    request_job_cancellation as db_request_job_cancellation,
)
import document_manager
import document_summarizer
import embedding_generator
import full_pdf_ocr
import qa_engine
import text_processor
import vector_database
from ui.queue_service import (
    QueueModeError,
    cancel_active_jobs_for_document,
    cancel_job,
    enqueue_ocr_job,
    enqueue_summary_job,
    get_active_job_for_document,
    get_job_status,
    get_latest_job_for_document,
    get_queue_overview_for_user,
    list_document_jobs,
    list_user_documents_with_status,
    retry_job,
    serialize_processing_job,
)


logger = get_logger()


def format_friendly_error(
    raw_error: Exception | str | None,
    operation: str = "request",
) -> str:
    """
    Map technical exceptions or provider error strings to safe, user-friendly
    messages without exposing file paths, tracebacks, or API implementation details.
    """
    # Check specific typed exceptions FIRST so loose text substrings cannot misclassify them
    if isinstance(raw_error, QueueModeError):
        return "Background queue operations are available only in PostgreSQL mode."
    if isinstance(raw_error, DuplicateActiveJobError):
        return "A background job of this type is already queued or running for this document."
    if isinstance(raw_error, InvalidJobStateError):
        return "This job state has changed. Click Refresh Status to load the latest state."
    if isinstance(raw_error, OwnershipViolationError):
        return "This document or job is no longer available in your workspace."
    if isinstance(raw_error, document_manager.PDFValidationError):
        return redact_sensitive_text(str(raw_error))
    if isinstance(raw_error, PermissionError) or (
        isinstance(raw_error, OSError) and getattr(raw_error, "errno", None) in (errno.EACCES, errno.EPERM)
    ):
        return (
            f"A file permission issue prevented completing your {operation}. "
            "Please close any program locking the file and try again."
        )
    if isinstance(raw_error, FileNotFoundError):
        if "upload" in str(operation or "").lower():
            return (
                "The uploaded PDF file could not be stored safely in your workspace. "
                "Please check available disk space or try again with a shorter filename."
            )
        return (
            "Required document data or search index files could not be loaded. "
            "Try reopening or re-processing the document."
        )
    if isinstance(raw_error, (TimeoutError, requests.Timeout, ConnectionError, requests.ConnectionError)):
        return (
            f"A network or timeout issue interrupted your {operation}. "
            "Please check your internet connection and try again."
        )

    text = str(raw_error or "").lower()

    if any(tok in text for tok in ("429", "rate limit", "503", "unavailable", "quota", "overloaded", "high demand")):
        return (
            f"The AI service is temporarily busy or rate-limited while processing your {operation}. "
            "Please wait a moment and try again."
        )
    if any(tok in text for tok in ("[errno 13]", "access is denied", "sharing violation")):
        return (
            f"A file permission issue prevented completing your {operation}. "
            "Please close any program locking the file and try again."
        )
    if any(tok in text for tok in ("api key", "api_key", "401", "403", "unauthorized", "permission_denied", "authentication")):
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
        if "upload" in str(operation or "").lower():
            return (
                "The uploaded PDF file could not be stored safely in your workspace. "
                "Please check available disk space or try again with a shorter filename."
            )
        return (
            "Required document data or search index files could not be loaded. "
            "Try reopening or re-processing the document."
        )
    if any(tok in text for tok in ("max_reduce_words", "oversized", "maximum depth", "stalled", "context")):
        return (
            "The document content could not be condensed within the configured summary size limits. "
            "Please try regenerating or reducing batch size."
        )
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
    if document_manager._is_link_or_junction(data_folder) or not data_folder.exists():
        return ()
    entries: list[tuple[str, int, int]] = []
    try:
        with os.scandir(data_folder) as it:
            for entry in it:
                entry_path = Path(entry.path)
                if not entry.is_dir() or document_manager._is_link_or_junction(entry_path):
                    continue
                try:
                    meta_path = document_manager.resolve_managed_path(
                        entry_path / "metadata.json",
                        entry_path,
                        require_prefix="metadata.json",
                    )
                except (document_manager.PDFValidationError, ValueError, OSError):
                    continue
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
    """Explicitly clear all cached document listing, PDF render, OCR, and excerpt entries."""
    _fetch_all_documents_cached.clear()
    _render_pdf_page_cached.clear()
    _parse_extracted_pages_cached.clear()
    _get_failed_ocr_pages_cached.clear()
    _lookup_page_excerpts_cached.clear()
    # Also clear the FAISS vector database cache (thread-safe LRU in vector_database.py)
    vector_database.invalidate_vector_database_cache()


def _resolve_pg_user_id(user_id: uuid.UUID | str | None = None) -> uuid.UUID:
    """
    Resolve and verify the authoritative PostgreSQL authenticated user UUID.
    Rejects malformed or mismatched explicit user IDs cleanly.
    Never reads user identity from `st.session_state`.
    """
    from auth.service import AuthError, require_authenticated_user

    authenticated_uid = require_authenticated_user().id
    if user_id is not None:
        try:
            parsed_uid = (
                user_id
                if isinstance(user_id, uuid.UUID)
                else uuid.UUID(str(user_id).strip())
            )
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("Invalid user identifier format.") from exc
        if parsed_uid != authenticated_uid:
            raise AuthError("Supplied user_id does not match the authenticated user.")
    return authenticated_uid


ALLOWED_TENANT_ARTIFACTS: frozenset[str] = frozenset(
    {
        "index.faiss",
        "chunks.json",
        "extracted_text.txt",
        "extraction_report.txt",
        "summary_cache.json",
    }
)
ALLOWED_METADATA_ARTIFACT: str = "metadata.json"
_ORPHAN_CLEANUP_LEDGER_NAME: str = "_orphan_cleanup.json"
_ORPHAN_CLEANUP_LOCK_NAME: str = "_orphan_cleanup.lock"
_ORPHAN_LEDGER_THREAD_LOCK = threading.RLock()
_MAX_ORPHAN_LEDGER_RECORDS = 1000
_MAX_ORPHAN_LEDGER_FILE_BYTES = 1_048_576
_MAX_ORPHAN_FIELD_LEN = 256
_MAX_ORPHAN_PATH_LEN = 1024
_REQUIRED_ORPHAN_FIELDS: frozenset[str] = frozenset(
    {
        "tenant_id",
        "document_id",
        "assigned_dir",
        "reason",
        "error_type",
        "recorded_at",
    }
)


def _has_control_chars(value: str) -> bool:
    """Return True if `value` contains any ASCII/C1 control characters (including NUL, CR, LF, TAB, DEL)."""
    return any((ord(ch) < 0x20) or (0x7F <= ord(ch) <= 0x9F) for ch in value)


def _strip_control_chars(value: str) -> str:
    return "".join(ch for ch in value if not _has_control_chars(ch))


def _validate_opened_managed_regular_file(
    fd: int,
    file_path: Path,
    parent_dir: Path,
    data_folder: Path,
    *,
    require_prefix: str,
    label: str,
) -> os.stat_result:
    """
    Verify an already-opened descriptor refers to a non-symlink regular file whose
    parent directory and path remain link-free and whose device/inode match `lstat`.
    """
    fd_stat = os.fstat(fd)
    if not stat.S_ISREG(fd_stat.st_mode):
        raise document_manager.PDFValidationError(f"{label} is not a regular file.")

    if document_manager._has_symlink_component(parent_dir, data_folder):
        raise document_manager.PDFValidationError(
            f"Symbolic link or junction detected in {label.lower()} parent directory."
        )
    document_manager.resolve_managed_path(
        file_path,
        parent_dir,
        require_prefix=require_prefix,
    )
    path_lstat = os.lstat(str(file_path))
    if stat.S_ISLNK(path_lstat.st_mode) or not stat.S_ISREG(path_lstat.st_mode):
        raise document_manager.PDFValidationError(
            f"{label} path is a symbolic link or non-regular file."
        )
    if (
        (fd_stat.st_dev != path_lstat.st_dev)
        or (fd_stat.st_ino and path_lstat.st_ino and fd_stat.st_ino != path_lstat.st_ino)
    ):
        raise document_manager.PDFValidationError(
            f"{label} changed unexpectedly during open."
        )
    return fd_stat


def _validate_orphan_ledger_entry(
    raw_key: Any,
    raw_record: Any,
) -> tuple[str, dict[str, str]] | None:
    """
    Strictly validate a single orphan-cleanup ledger entry and verify key/ID binding.
    Returns normalized `(expected_key, validated_record)` or `None` if malformed.
    """
    if not isinstance(raw_key, str) or not isinstance(raw_record, dict):
        return None
    if set(raw_record.keys()) != _REQUIRED_ORPHAN_FIELDS:
        return None

    for field_name in _REQUIRED_ORPHAN_FIELDS:
        val = raw_record.get(field_name)
        if not isinstance(val, str) or not val.strip() or _has_control_chars(val):
            return None

    try:
        tenant_uuid = uuid.UUID(raw_record["tenant_id"])
        doc_uuid = uuid.UUID(raw_record["document_id"])
    except (ValueError, TypeError, AttributeError):
        return None

    tenant_hex = tenant_uuid.hex
    doc_hex = doc_uuid.hex
    if raw_record["tenant_id"] != tenant_hex or raw_record["document_id"] != doc_hex:
        return None

    expected_key = f"{tenant_hex}:{doc_hex}"
    if raw_key != expected_key:
        return None

    assigned_dir = raw_record["assigned_dir"]
    reason = raw_record["reason"].strip()
    error_type = raw_record["error_type"].strip()
    recorded_at = raw_record["recorded_at"].strip()

    if len(assigned_dir) > _MAX_ORPHAN_PATH_LEN:
        return None
    if len(reason) > _MAX_ORPHAN_FIELD_LEN or len(error_type) > _MAX_ORPHAN_FIELD_LEN:
        return None
    if len(recorded_at) > 64:
        return None

    try:
        datetime.fromisoformat(recorded_at)
    except ValueError:
        return None

    return expected_key, {
        "tenant_id": tenant_hex,
        "document_id": doc_hex,
        "assigned_dir": assigned_dir,
        "reason": reason,
        "error_type": error_type,
        "recorded_at": recorded_at,
    }


def _orphan_cleanup_ledger_path(*, create_dir: bool = False) -> Path | None:
    """Resolve the tenant orphan-cleanup recovery ledger path safely under `tenants/`."""
    data_folder = Path(document_manager.DOCUMENT_DATA_FOLDER)
    tenants_dir = data_folder / "tenants"
    if not data_folder.exists() and not create_dir:
        if document_manager._is_link_or_junction(data_folder):
            raise document_manager.PDFValidationError(
                "Symbolic link or junction detected in document storage root."
            )
        return None
    if document_manager._has_symlink_component(tenants_dir, data_folder):
        raise document_manager.PDFValidationError(
            "Symbolic link or junction detected in tenant storage path."
        )
    if not tenants_dir.exists():
        if not create_dir:
            return None
        tenants_dir.mkdir(parents=True, exist_ok=True)
        if document_manager._has_symlink_component(tenants_dir, data_folder):
            raise document_manager.PDFValidationError(
                "Symbolic link or junction detected in tenant storage path after creation."
            )

    safe_tenants = document_manager.resolve_managed_path(
        tenants_dir,
        data_folder,
        require_prefix="tenants",
    )
    if not safe_tenants.is_dir():
        raise document_manager.PDFValidationError(
            "Tenant storage root is not a valid directory."
        )
    return document_manager.resolve_managed_path(
        safe_tenants / _ORPHAN_CLEANUP_LEDGER_NAME,
        safe_tenants,
        require_prefix=_ORPHAN_CLEANUP_LEDGER_NAME,
    )


@contextmanager
def _orphan_ledger_lock(*, create_dir: bool = False):
    """
    Serialize orphan ledger reads/writes across threads and processes while
    closing TOCTOU gaps via `O_NOFOLLOW` (where supported), `fstat` regular-file
    verification, device/inode comparison, and parent-directory revalidation.
    """
    with _ORPHAN_LEDGER_THREAD_LOCK:
        ledger_path = _orphan_cleanup_ledger_path(create_dir=create_dir)
        if ledger_path is None:
            yield None
            return
        data_folder = Path(document_manager.DOCUMENT_DATA_FOLDER)
        parent_dir = ledger_path.parent
        lock_path = document_manager.resolve_managed_path(
            parent_dir / _ORPHAN_CLEANUP_LOCK_NAME,
            parent_dir,
            require_prefix=_ORPHAN_CLEANUP_LOCK_NAME,
        )
        open_flags = (
            os.O_RDWR
            | os.O_CREAT
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_BINARY", 0)
        )
        fd = os.open(str(lock_path), open_flags, 0o600)
        try:
            fd_stat = _validate_opened_managed_regular_file(
                fd,
                lock_path,
                parent_dir,
                data_folder,
                require_prefix=_ORPHAN_CLEANUP_LOCK_NAME,
                label="Orphan cleanup lock file",
            )

            if fd_stat.st_size == 0:
                os.write(fd, b"\0")
            if os.name == "nt":
                import msvcrt

                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
                try:
                    yield ledger_path
                finally:
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX)
                try:
                    yield ledger_path
                finally:
                    fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _read_orphan_cleanup_ledger_unlocked(ledger_path: Path | None) -> dict[str, dict[str, str]]:
    if ledger_path is None:
        return {}
    safe_ledger = document_manager.resolve_managed_path(
        ledger_path,
        ledger_path.parent,
        require_prefix=_ORPHAN_CLEANUP_LEDGER_NAME,
    )
    if not safe_ledger.exists():
        return {}

    data_folder = Path(document_manager.DOCUMENT_DATA_FOLDER)
    open_flags = (
        os.O_RDONLY
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_BINARY", 0)
    )
    fd = -1
    try:
        try:
            fd = os.open(str(safe_ledger), open_flags)
        except OSError as exc:
            eloop = getattr(errno, "ELOOP", None)
            if (eloop is not None and exc.errno == eloop) or document_manager._is_link_or_junction(safe_ledger):
                raise document_manager.PDFValidationError(
                    "Orphan cleanup ledger is a symbolic link."
                ) from exc
            logger.warning("Orphan cleanup ledger could not be opened (%s).", type(exc).__name__)
            return {}

        fd_stat = _validate_opened_managed_regular_file(
            fd,
            safe_ledger,
            safe_ledger.parent,
            data_folder,
            require_prefix=_ORPHAN_CLEANUP_LEDGER_NAME,
            label="Orphan cleanup ledger",
        )
        if fd_stat.st_size > _MAX_ORPHAN_LEDGER_FILE_BYTES:
            logger.warning(
                "Orphan cleanup ledger exceeds size limit (%s bytes); rejecting malformed ledger.",
                fd_stat.st_size,
            )
            return {}

        max_probe = _MAX_ORPHAN_LEDGER_FILE_BYTES + 1
        chunks: list[bytes] = []
        total_read = 0
        while total_read < max_probe:
            chunk = os.read(fd, max_probe - total_read)
            if not chunk:
                break
            chunks.append(chunk)
            total_read += len(chunk)
        raw_bytes = b"".join(chunks)

        if len(raw_bytes) > _MAX_ORPHAN_LEDGER_FILE_BYTES:
            logger.warning(
                "Orphan cleanup ledger read exceeded size limit (%s+ bytes); rejecting malformed ledger.",
                _MAX_ORPHAN_LEDGER_FILE_BYTES,
            )
            return {}

        raw = json.loads(raw_bytes.decode("utf-8"))
    except document_manager.PDFValidationError:
        raise
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        logger.warning("Orphan cleanup ledger could not be parsed (%s).", type(exc).__name__)
        return {}
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass

    if not isinstance(raw, dict):
        logger.warning("Orphan cleanup ledger JSON root must be a dictionary; rejecting.")
        return {}

    if len(raw) > _MAX_ORPHAN_LEDGER_RECORDS:
        logger.warning(
            "Orphan cleanup ledger record count (%s) exceeds limit (%s); truncating excess entries.",
            len(raw),
            _MAX_ORPHAN_LEDGER_RECORDS,
        )

    validated: dict[str, dict[str, str]] = {}
    malformed_count = 0
    for raw_key, raw_record in list(raw.items())[:_MAX_ORPHAN_LEDGER_RECORDS]:
        checked = _validate_orphan_ledger_entry(raw_key, raw_record)
        if checked is None:
            malformed_count += 1
            continue
        norm_key, norm_record = checked
        validated[norm_key] = norm_record

    if malformed_count:
        logger.warning(
            "Skipped %s malformed orphan cleanup ledger record(s).",
            malformed_count,
        )

    return validated


def _revalidate_ledger_write_target(ledger_path: Path) -> Path:
    """
    Revalidate that the ledger parent directory (`tenants/`) and target file remain
    strictly contained under `DOCUMENT_DATA_FOLDER` and free of symlinks/junctions.
    """
    data_folder = Path(document_manager.DOCUMENT_DATA_FOLDER)
    parent_dir = ledger_path.parent
    if document_manager._has_symlink_component(parent_dir, data_folder):
        raise document_manager.PDFValidationError(
            "Symbolic link or junction detected in ledger parent directory."
        )
    safe_tenants = document_manager.resolve_managed_path(
        parent_dir,
        data_folder,
        require_prefix="tenants",
    )
    if not safe_tenants.is_dir():
        raise document_manager.PDFValidationError(
            "Tenant storage root is not a valid directory."
        )
    return document_manager.resolve_managed_path(
        safe_tenants / _ORPHAN_CLEANUP_LEDGER_NAME,
        safe_tenants,
        require_prefix=_ORPHAN_CLEANUP_LEDGER_NAME,
    )


def _write_orphan_cleanup_ledger_unlocked(
    ledger_path: Path,
    entries: dict[str, dict[str, Any]],
) -> None:
    safe_ledger = _revalidate_ledger_write_target(ledger_path)
    if not isinstance(entries, dict):
        raise ValueError("Orphan cleanup ledger entries must be a dictionary.")
    if len(entries) > _MAX_ORPHAN_LEDGER_RECORDS:
        raise ValueError(
            f"Orphan cleanup ledger exceeds maximum record count of {_MAX_ORPHAN_LEDGER_RECORDS}."
        )

    validated_entries: dict[str, dict[str, str]] = {}
    for raw_key, raw_record in entries.items():
        checked = _validate_orphan_ledger_entry(raw_key, raw_record)
        if checked is None:
            raise ValueError("Refusing to write invalid orphan cleanup ledger entry.")
        norm_key, norm_record = checked
        validated_entries[norm_key] = norm_record

    if not validated_entries:
        safe_ledger = _revalidate_ledger_write_target(safe_ledger)
        if safe_ledger.exists():
            safe_ledger.unlink(missing_ok=True)
        return

    payload_bytes = json.dumps(validated_entries, indent=2).encode("utf-8")
    if len(payload_bytes) > _MAX_ORPHAN_LEDGER_FILE_BYTES:
        raise ValueError(
            f"Serialized orphan cleanup ledger exceeds maximum size of {_MAX_ORPHAN_LEDGER_FILE_BYTES} bytes."
        )

    tmp_path: Path | None = None
    try:
        safe_ledger = _revalidate_ledger_write_target(safe_ledger)
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(safe_ledger.parent),
            prefix="_orphan_cleanup_",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(payload_bytes)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        safe_ledger = _revalidate_ledger_write_target(safe_ledger)
        if document_manager._is_link_or_junction(tmp_path):
            raise document_manager.PDFValidationError(
                "Temporary ledger file cannot be a symbolic link."
            )
        os.replace(tmp_path, safe_ledger)
    except Exception:
        if tmp_path is not None and (
            tmp_path.exists() or document_manager._is_link_or_junction(tmp_path)
        ):
            tmp_path.unlink(missing_ok=True)
        raise


def _read_orphan_cleanup_ledger() -> dict[str, dict[str, str]]:
    with _orphan_ledger_lock(create_dir=False) as ledger_path:
        return _read_orphan_cleanup_ledger_unlocked(ledger_path)


def _write_orphan_cleanup_ledger(entries: dict[str, dict[str, Any]]) -> None:
    with _orphan_ledger_lock(create_dir=True) as ledger_path:
        assert ledger_path is not None
        _write_orphan_cleanup_ledger_unlocked(ledger_path, entries)


def _record_orphan_tenant_cleanup(
    tenant_uid: uuid.UUID,
    doc_hex: str,
    assigned_dir: Path,
    *,
    reason: str,
    error_type: str,
) -> bool:
    """Persist structured recovery metadata when a tenant artifact cleanup fails."""
    try:
        norm_tenant = uuid.UUID(str(tenant_uid)).hex
        norm_doc = uuid.UUID(str(doc_hex)).hex
    except (ValueError, TypeError, AttributeError):
        logger.warning("Unable to persist orphan recovery record due to invalid identifiers.")
        return False

    key = f"{norm_tenant}:{norm_doc}"
    safe_reason = (_strip_control_chars(str(reason or "cleanup_failed")).strip() or "cleanup_failed")[:_MAX_ORPHAN_FIELD_LEN]
    safe_error_type = (_strip_control_chars(str(error_type or "UnknownError")).strip() or "UnknownError")[:_MAX_ORPHAN_FIELD_LEN]
    safe_dir_str = (_strip_control_chars(str(assigned_dir)).strip() or "unavailable")[:_MAX_ORPHAN_PATH_LEN]

    try:
        with _orphan_ledger_lock(create_dir=True) as ledger_path:
            assert ledger_path is not None
            entries = _read_orphan_cleanup_ledger_unlocked(ledger_path)
            if len(entries) >= _MAX_ORPHAN_LEDGER_RECORDS and key not in entries:
                logger.warning(
                    "Unable to persist orphan recovery record for document %s (LedgerCapacityExceeded).",
                    norm_doc,
                )
                return False
            entries[key] = {
                "tenant_id": norm_tenant,
                "document_id": norm_doc,
                "assigned_dir": safe_dir_str,
                "reason": safe_reason,
                "error_type": safe_error_type,
                "recorded_at": datetime.now(timezone.utc).isoformat(),
            }
            _write_orphan_cleanup_ledger_unlocked(ledger_path, entries)
        return True
    except Exception as ledger_exc:
        logger.warning(
            "Unable to persist orphan recovery record for document %s (%s).",
            norm_doc,
            type(ledger_exc).__name__,
        )
        return False


def _remove_orphan_tenant_cleanup(tenant_uid: uuid.UUID, doc_hex: str) -> bool:
    key = f"{tenant_uid.hex}:{doc_hex}"
    try:
        with _orphan_ledger_lock(create_dir=False) as ledger_path:
            if ledger_path is None:
                return True
            entries = _read_orphan_cleanup_ledger_unlocked(ledger_path)
            if key in entries:
                entries.pop(key, None)
                _write_orphan_cleanup_ledger_unlocked(ledger_path, entries)
        return True
    except Exception as ledger_exc:
        logger.warning(
            "Unable to clear orphan recovery record for document %s (%s).",
            doc_hex,
            type(ledger_exc).__name__,
        )
        return False


def get_pending_orphan_cleanups(
    user_id: uuid.UUID | str | None = None,
) -> list[dict[str, Any]]:
    """Return pending physical cleanup recovery records scoped strictly to `user_id`."""
    if not is_postgres_mode():
        return []
    uid = _resolve_pg_user_id(user_id)
    entries = _read_orphan_cleanup_ledger()
    out: list[dict[str, Any]] = []
    for record in entries.values():
        if not isinstance(record, dict) or record.get("tenant_id") != uid.hex:
            continue
        sanitized = dict(record)
        sanitized["assigned_dir"] = str(
            document_manager.get_tenant_document_dir(uid, record["document_id"])
        )
        out.append(sanitized)
    return out


def retry_orphan_tenant_cleanup(
    document_id: str,
    user_id: uuid.UUID | str | None = None,
) -> bool:
    """Safely retry cleanup of a previously recorded orphaned tenant directory."""
    if not is_postgres_mode():
        return False
    uid = _resolve_pg_user_id(user_id)
    if not document_id or not isinstance(document_id, str):
        raise ValueError("Invalid document ID.")
    doc_uuid = uuid.UUID(document_id.strip())
    doc_hex = doc_uuid.hex
    key = f"{uid.hex}:{doc_hex}"

    entries = _read_orphan_cleanup_ledger()
    record = entries.get(key)
    if not isinstance(record, dict) or record.get("tenant_id") != uid.hex:
        return False

    with get_db_session() as session:
        if db_get_document_for_user(session, doc_uuid, uid) is not None:
            raise ValueError(
                "Document still has an active database record; use remove_document() instead."
            )

    assigned_dir = document_manager.get_tenant_document_dir(uid, doc_hex)
    try:
        deleted_ok = bool(document_manager.delete_tenant_document_files(uid, doc_hex))
    except Exception as exc:
        err_type = type(exc).__name__
        logger.warning(
            "Orphan recovery cleanup retry failed for document %s (%s).",
            doc_hex,
            err_type,
        )
        _record_orphan_tenant_cleanup(
            uid,
            doc_hex,
            assigned_dir,
            reason=str(record.get("reason", "retry_failed")),
            error_type=err_type,
        )
        return False

    if not deleted_ok and (
        assigned_dir.exists() or document_manager._is_link_or_junction(assigned_dir)
    ):
        return False

    invalidate_documents_cache()
    return _remove_orphan_tenant_cleanup(uid, doc_hex)


def _validate_document_vector_index(storage_dir: str | Path) -> dict[str, Any]:
    """
    Validate a document's active vector index via `vector_database.load_vector_database()`.
    Uses `index_manifest.json` as the single source of truth for generation-based storage,
    supports legacy `index.faiss` + `chunks.json` when no manifest exists, and preserves
    path containment and symlink/junction checks without trusting arbitrary filenames.
    """
    if storage_dir is None or not str(storage_dir).strip() or "\x00" in str(storage_dir):
        raise ValueError("Invalid vector storage directory.")

    storage_abs = Path(os.path.abspath(str(storage_dir)))
    index, chunks = vector_database.load_vector_database(storage_abs)

    manifest_path = document_manager.resolve_managed_path(
        storage_abs / vector_database.INDEX_MANIFEST_FILENAME,
        storage_abs,
        require_prefix=vector_database.INDEX_MANIFEST_FILENAME,
    )
    if manifest_path.exists():
        manifest_stat = manifest_path.stat()
        raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest, idx_path, chk_path = vector_database._validate_manifest_payload(
            raw_manifest,
            storage_abs,
        )
        idx_stat = idx_path.stat()
        chk_stat = chk_path.stat()
        gen_id = str(manifest["generation_id"])
        cache_sig = (
            f"gen:{gen_id}:{int(manifest_stat.st_mtime_ns)}:{int(manifest_stat.st_size)}:"
            f"{int(idx_stat.st_mtime_ns)}:{int(idx_stat.st_size)}:"
            f"{int(chk_stat.st_mtime_ns)}:{int(chk_stat.st_size)}"
        )
        fmt = "generation"
    else:
        idx_path = document_manager.resolve_managed_path(
            storage_abs / "index.faiss",
            storage_abs,
            require_prefix="index.faiss",
        )
        chk_path = document_manager.resolve_managed_path(
            storage_abs / "chunks.json",
            storage_abs,
            require_prefix="chunks.json",
        )
        idx_stat = idx_path.stat()
        chk_stat = chk_path.stat()
        gen_id = "__legacy__"
        cache_sig = (
            f"legacy:{int(idx_stat.st_mtime_ns)}:{int(idx_stat.st_size)}:"
            f"{int(chk_stat.st_mtime_ns)}:{int(chk_stat.st_size)}"
        )
        fmt = "legacy"

    return {
        "format": fmt,
        "generation_id": gen_id,
        "index": index,
        "chunks": chunks,
        "index_path": idx_path,
        "chunks_path": chk_path,
        "cache_sig": cache_sig,
    }


def _validate_tenant_artifact(
    assigned_dir: Path,
    filename: str,
    *,
    require_exists: bool = False,
    allow_metadata: bool = False,
) -> Path | None:
    """
    Resolve an approved artifact file strictly inside `assigned_dir` (rejecting
    unapproved filenames, separators/traversal sequences, and symlinks/junctions).
    """
    if not isinstance(filename, str) or not filename or filename.strip() != filename:
        raise document_manager.PDFValidationError("Invalid tenant artifact filename.")
    if any(sep in filename for sep in ("/", "\\", "\x00")) or ".." in filename:
        raise document_manager.PDFValidationError(
            "Path separators are not permitted in tenant artifact names."
        )

    allowed = set(ALLOWED_TENANT_ARTIFACTS)
    if allow_metadata:
        allowed.add(ALLOWED_METADATA_ARTIFACT)
    if filename not in allowed:
        raise document_manager.PDFValidationError(
            f"Unsupported tenant artifact filename: {filename}"
        )

    target = document_manager.resolve_managed_path(
        assigned_dir / filename,
        assigned_dir,
        require_prefix=filename,
    )
    if require_exists and not target.exists():
        raise FileNotFoundError(f"Required document artifact missing: {filename}")
    return target if target.exists() else None


def _resolve_trusted_pg_document_paths(
    document_id: str | None,
    *,
    user_id: uuid.UUID | str | None = None,
    require_pdf: bool = False,
    require_index: bool = False,
) -> tuple[uuid.UUID, Any, Path, Path]:
    """
    Authorize `document_id` against the authenticated PostgreSQL `user_id` and
    resolve physical storage paths strictly within `document_data/tenants/<uid>/<doc_id>/`.
    Never accepts arbitrary caller-supplied `storage_dir` or `pdf_path` as ownership proof.
    """
    uid = _resolve_pg_user_id(user_id)
    if not document_id or not isinstance(document_id, str):
        raise ValueError("Document ID is required in PostgreSQL mode.")
    try:
        doc_uuid = uuid.UUID(document_id.strip())
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError("Invalid document ID format.") from exc

    with get_db_session() as session:
        db_doc = db_get_document_for_user(session, doc_uuid, uid)

    if db_doc is None:
        raise OwnershipViolationError("Document does not exist or belongs to another user.")

    doc_hex = db_doc.id.hex
    tenant_root = document_manager.get_tenant_root_dir(uid)
    assigned_dir = document_manager.get_tenant_document_dir(uid, doc_hex)

    # Reject tampered/symlinked DB metadata paths pointing outside assigned namespace
    raw_pdf_key = getattr(db_doc, "pdf_storage_key", None)
    if not raw_pdf_key:
        raise OwnershipViolationError("Document storage path is missing.")
    safe_pdf_path = document_manager.resolve_managed_path(
        raw_pdf_key,
        assigned_dir,
        require_prefix=f"{doc_hex}_",
    )

    for key_attr in ("index_storage_key", "chunks_storage_key", "extracted_text_key", "summary_cache_key"):
        raw_key = getattr(db_doc, key_attr, None)
        if raw_key:
            document_manager.resolve_managed_path(raw_key, assigned_dir)

    if document_manager._has_symlink_component(assigned_dir, tenant_root):
        raise document_manager.PDFValidationError("Symbolic link directories are not permitted.")

    if require_pdf and not safe_pdf_path.exists():
        raise FileNotFoundError("Document PDF file could not be found in assigned storage.")

    if require_index:
        _validate_document_vector_index(assigned_dir)
    else:
        document_manager.resolve_managed_path(
            assigned_dir / vector_database.INDEX_MANIFEST_FILENAME,
            assigned_dir,
            require_prefix=vector_database.INDEX_MANIFEST_FILENAME,
        )
        for opt_name in (
            "index.faiss",
            "chunks.json",
            "extracted_text.txt",
            "extraction_report.txt",
            "summary_cache.json",
        ):
            _validate_tenant_artifact(assigned_dir, opt_name, require_exists=False)

    return uid, db_doc, assigned_dir, safe_pdf_path


def _db_doc_to_ui_dict(doc: Any) -> dict[str, Any]:
    doc_hex = doc.id.hex
    try:
        assigned_dir = document_manager.get_tenant_document_dir(doc.user_id, doc_hex)
        safe_storage = str(assigned_dir)
    except Exception:
        safe_storage = ""

    safe_pdf = ""
    raw_pdf = getattr(doc, "pdf_storage_key", None)
    if raw_pdf and safe_storage:
        try:
            safe_pdf = str(
                document_manager.resolve_managed_path(
                    raw_pdf,
                    Path(safe_storage),
                    require_prefix=f"{doc_hex}_",
                )
            )
        except Exception:
            safe_pdf = ""

    return {
        "document_id": doc_hex,
        "user_id": str(doc.user_id),
        "original_filename": doc.original_filename,
        "pdf_path": safe_pdf,
        "storage_dir": safe_storage,
        "total_pages": int(doc.total_pages),
        "successful_pages": int(doc.successful_pages),
        "failed_pages": int(doc.failed_pages),
        "total_chunks": int(doc.total_chunks),
        "vector_dimensions": int(doc.vector_dimensions),
        "created_at": doc.created_at.isoformat(),
        "status": doc.status,
    }


def fetch_all_documents(user_id: uuid.UUID | str | None = None) -> list[dict[str, Any]]:
    """
    Return processed documents.
    - In `local` mode: reads local metadata cache.
    - In `postgres` mode: queries PostgreSQL strictly scoped to authenticated `user_id`.
    """
    if is_postgres_mode():
        uid = _resolve_pg_user_id(user_id)
        with get_db_session() as session:
            rows = db_list_documents_for_user(session, uid, limit=500)
        return [_db_doc_to_ui_dict(row) for row in rows if row.status == "completed"]

    data_folder = Path(document_manager.DOCUMENT_DATA_FOLDER)
    sig = _document_folder_signature(data_folder)
    docs = _fetch_all_documents_cached(str(data_folder.resolve(strict=False)), sig)
    return [dict(doc) for doc in docs]


def fetch_document(
    document_id: str | None,
    user_id: uuid.UUID | str | None = None,
) -> dict[str, Any] | None:
    """Return metadata for a single document if available and owned in postgres mode."""
    if not document_id:
        return None
    if is_postgres_mode():
        uid = _resolve_pg_user_id(user_id)
        try:
            doc_uuid = uuid.UUID(str(document_id).strip())
        except (ValueError, TypeError, AttributeError):
            return None
        with get_db_session() as session:
            row = db_get_document_for_user(session, doc_uuid, uid)
        return _db_doc_to_ui_dict(row) if row is not None else None
    return document_manager.get_document(document_id)


def ingest_pdf(
    uploaded_file: Any,
    progress_callback: Callable[[int, int, str], None] | None = None,
    user_id: uuid.UUID | str | None = None,
) -> dict[str, Any]:
    """Process an uploaded PDF using the backend pipeline and bind PostgreSQL ownership if enabled."""
    pg_uid = _resolve_pg_user_id(user_id) if is_postgres_mode() else None
    result = document_manager.process_document(
        uploaded_file,
        progress_callback=progress_callback,
        tenant_user_id=pg_uid,
    )
    if pg_uid is not None:
        doc_id_hex = str(result["document_id"])
        assigned_dir: Path | None = None
        db_committed = False
        try:
            assigned_dir = document_manager.get_tenant_document_dir(pg_uid, doc_id_hex)
            pdf_path = document_manager.resolve_managed_path(
                result["pdf_path"],
                assigned_dir,
                require_prefix=f"{doc_id_hex}_",
            )
            file_bytes = pdf_path.read_bytes() if pdf_path.exists() else b""
            sha256_hex = hashlib.sha256(file_bytes).hexdigest()
            from auth.service import AuthError
            from db.config import DatabaseConfigError
            from db.repositories import IdentityConflictError, InactiveUserError
            from sqlalchemy.exc import SQLAlchemyError

            active_index_key: str | None = None
            active_chunks_key: str | None = None
            try:
                idx_meta = _validate_document_vector_index(assigned_dir)
                active_index_key = str(idx_meta["index_path"])
                active_chunks_key = str(idx_meta["chunks_path"])
            except (
                AuthError,
                OwnershipViolationError,
                InactiveUserError,
                IdentityConflictError,
                DatabaseConfigError,
                SQLAlchemyError,
                document_manager.PDFValidationError,
            ):
                raise
            except (FileNotFoundError, ValueError, OSError) as exc:
                logger.warning(
                    "Vector index validation unavailable during ingestion for document %s (%s).",
                    doc_id_hex,
                    type(exc).__name__,
                )
                active_index_key = None
                active_chunks_key = None

            extracted_txt_path = _validate_tenant_artifact(
                assigned_dir,
                "extracted_text.txt",
                require_exists=False,
            )
            extracted_txt_key = str(extracted_txt_path) if extracted_txt_path is not None else None

            with get_db_session() as session:
                db_doc = db_create_document(
                    session,
                    user_id=pg_uid,
                    document_id=doc_id_hex,
                    original_filename=result["original_filename"],
                    pdf_storage_key=str(pdf_path),
                    index_storage_key=active_index_key,
                    chunks_storage_key=active_chunks_key,
                    extracted_text_key=extracted_txt_key,
                    file_size_bytes=len(file_bytes),
                    sha256_hash=sha256_hex,
                    total_pages=int(result.get("total_pages", 0)),
                    successful_pages=int(result.get("successful_pages", 0)),
                    failed_pages=int(result.get("failed_pages", 0)),
                    total_chunks=int(result.get("total_chunks", 0)),
                    status=str(result.get("status", "completed")),
                )
            db_committed = True
        except Exception:
            if not db_committed:
                target_dir = assigned_dir or Path(result.get("storage_dir", ""))
                cleanup_ok = False
                cleanup_err_type = "CleanupIncomplete"
                try:
                    cleanup_ok = bool(
                        document_manager.delete_tenant_document_files(pg_uid, doc_id_hex)
                    )
                except Exception as cleanup_exc:
                    cleanup_err_type = type(cleanup_exc).__name__

                still_present = bool(
                    str(target_dir)
                    and (target_dir.exists() or document_manager._is_link_or_junction(target_dir))
                )
                if cleanup_err_type != "CleanupIncomplete" or still_present:
                    logger.warning(
                        "Failed cleaning tenant artifacts after ingestion error for document %s (%s).",
                        doc_id_hex,
                        cleanup_err_type,
                    )
                    _record_orphan_tenant_cleanup(
                        pg_uid,
                        doc_id_hex,
                        target_dir,
                        reason="ingest_db_failure",
                        error_type=cleanup_err_type,
                    )
                invalidate_documents_cache()
            raise

        invalidate_documents_cache()
        return _db_doc_to_ui_dict(db_doc)

    invalidate_documents_cache()
    return result


def submit_pdf_for_background_processing(
    uploaded_file: Any,
    user_id: uuid.UUID | str | None = None,
) -> dict[str, Any]:
    """
    PostgreSQL-mode non-blocking upload handler:
    1. Validates PDF upload (%PDF- signature, encryption, page & size limits) and
       atomically stores the PDF in the tenant namespace without running OCR or FAISS.
    2. Creates the `Document` row (`status='pending'`) and `ocr_index` `ProcessingJob`
       in one atomic database transaction.
    3. Cleans up tenant files (and records orphan recovery if cleanup fails) on any
       pre-commit failure.
    """
    if not is_postgres_mode():
        raise QueueModeError(
            "Background PDF submission requires APP_STORAGE_MODE=postgres."
        )

    pg_uid = _resolve_pg_user_id(user_id)
    saved = document_manager.save_uploaded_pdf(uploaded_file, tenant_user_id=pg_uid)
    doc_id_hex = str(saved["document_id"])
    assigned_dir: Path | None = None
    db_committed = False

    try:
        assigned_dir = document_manager.get_tenant_document_dir(pg_uid, doc_id_hex)
        pdf_path = document_manager.resolve_managed_path(
            saved["pdf_path"],
            assigned_dir,
            require_prefix=f"{doc_id_hex}_",
        )
        file_bytes = pdf_path.read_bytes() if pdf_path.exists() else b""
        if not file_bytes:
            raise document_manager.PDFValidationError("Saved PDF file is empty.")
        sha256_hex = hashlib.sha256(file_bytes).hexdigest()
        total_pages = int(saved.get("validated_pages") or 0)

        with get_db_session() as session:
            db_doc = db_create_document(
                session,
                user_id=pg_uid,
                document_id=doc_id_hex,
                original_filename=saved["original_filename"],
                pdf_storage_key=str(pdf_path),
                index_storage_key=None,
                chunks_storage_key=None,
                extracted_text_key=None,
                file_size_bytes=len(file_bytes),
                sha256_hash=sha256_hex,
                total_pages=total_pages,
                successful_pages=0,
                failed_pages=0,
                total_chunks=0,
                status="pending",
            )
            db_job = db_enqueue_processing_job(
                session,
                user_id=pg_uid,
                document_id=db_doc.id,
                job_type="ocr_index",
                total_units=total_pages,
                options_json={},
                return_existing_active=False,
            )
            doc_dict = _db_doc_to_ui_dict(db_doc)
            job_dict = serialize_processing_job(db_job, document_name=db_doc.original_filename)
        db_committed = True
    except Exception:
        if not db_committed:
            target_dir = assigned_dir or document_manager.get_tenant_document_dir(pg_uid, doc_id_hex)
            cleanup_err_type = "CleanupIncomplete"
            try:
                document_manager.delete_tenant_document_files(pg_uid, doc_id_hex)
            except Exception as cleanup_exc:
                cleanup_err_type = type(cleanup_exc).__name__

            still_present = bool(
                str(target_dir)
                and (target_dir.exists() or document_manager._is_link_or_junction(target_dir))
            )
            if cleanup_err_type != "CleanupIncomplete" or still_present:
                logger.warning(
                    "Failed cleaning tenant artifacts after queued upload error for document %s (%s).",
                    doc_id_hex,
                    cleanup_err_type,
                )
                _record_orphan_tenant_cleanup(
                    pg_uid,
                    doc_id_hex,
                    target_dir,
                    reason="background_upload_db_failure",
                    error_type=cleanup_err_type,
                )
            invalidate_documents_cache()
        raise

    invalidate_documents_cache()
    return {
        "document": doc_dict,
        "job": job_dict,
        "queued": True,
    }


def remove_document(
    document_id: str,
    user_id: uuid.UUID | str | None = None,
) -> bool:
    """Delete a processed document and its FAISS index after checking ownership in postgres mode."""
    if is_postgres_mode():
        uid = _resolve_pg_user_id(user_id)
        if not document_id or not isinstance(document_id, str):
            raise ValueError("Invalid document ID.")
        doc_uuid = uuid.UUID(document_id.strip())

        with get_db_session() as session:
            from db.models import Document
            from sqlalchemy import select

            owned = session.execute(
                select(Document)
                .where(Document.id == doc_uuid, Document.user_id == uid)
                .with_for_update()
            ).scalar_one_or_none()
            if owned is None:
                raise OwnershipViolationError("Document does not exist or belongs to another user.")
            doc_hex = owned.id.hex
            tenant_root = document_manager.get_tenant_root_dir(uid)
            assigned_dir = document_manager.get_tenant_document_dir(uid, doc_hex)
            raw_pdf = getattr(owned, "pdf_storage_key", None)
            if raw_pdf:
                document_manager.resolve_managed_path(
                    raw_pdf,
                    assigned_dir,
                    require_prefix=f"{doc_hex}_",
                )
            raw_idx = getattr(owned, "index_storage_key", None)
            expected_storage = str(Path(raw_idx).parent) if raw_idx else None

            if assigned_dir.exists() or document_manager._is_link_or_junction(assigned_dir):
                document_manager._validate_directory_tree_no_links(
                    assigned_dir,
                    tenant_root,
                    require_prefix=doc_hex,
                )

            jobs = db_list_processing_jobs_for_user(
                session,
                uid,
                document_id=doc_uuid,
                limit=50,
            )
            active_jobs = [j for j in jobs if j.status in ACTIVE_JOB_STATUSES]
            for active_job in active_jobs:
                try:
                    db_request_job_cancellation(
                        session,
                        job_id=active_job.id,
                        user_id=uid,
                    )
                except InvalidJobStateError:
                    pass
            if active_jobs:
                logger.info(
                    "Marked %s active job(s) for cancellation while deleting document %s.",
                    len(active_jobs),
                    doc_hex,
                )

            deleted = db_delete_document_for_user(session, doc_uuid, uid)
            if not deleted:
                raise OwnershipViolationError("Document does not exist or belongs to another user.")

        vector_database.invalidate_vector_database_cache()
        invalidate_documents_cache()
        cleanup_ok = False
        cleanup_err_type = "CleanupIncomplete"
        try:
            cleanup_ok = bool(
                document_manager.delete_tenant_document_files(
                    uid,
                    doc_hex,
                    expected_pdf_path=raw_pdf,
                    expected_storage_dir=expected_storage,
                )
            )
        except Exception as cleanup_exc:
            cleanup_err_type = type(cleanup_exc).__name__

        if not cleanup_ok:
            logger.warning(
                "Tenant document files cleanup failed for document %s (%s).",
                doc_hex,
                cleanup_err_type,
            )
            _record_orphan_tenant_cleanup(
                uid,
                doc_hex,
                assigned_dir,
                reason="remove_document_cleanup_failure",
                error_type=cleanup_err_type,
            )
            return False

        _remove_orphan_tenant_cleanup(uid, doc_hex)
        return True

    ok = document_manager.delete_document(document_id)
    invalidate_documents_cache()
    return ok


def ask_document_question(
    question: str,
    storage_dir: str = "",
    top_k: int = 4,
    document_id: str | None = None,
    user_id: uuid.UUID | str | None = None,
) -> dict[str, Any]:
    """
    Run RAG retrieval and LLM answer generation via qa_engine.
    In PostgreSQL mode, authorizes `(document_id, authenticated user_id)` and derives
    the FAISS storage directory strictly from the database-backed tenant namespace.
    """
    if is_postgres_mode():
        _, _, assigned_dir, _ = _resolve_trusted_pg_document_paths(
            document_id,
            user_id=user_id,
            require_index=True,
        )
        return qa_engine.answer_question(
            question=question,
            top_k=top_k,
            storage_dir=str(assigned_dir),
        )

    return qa_engine.answer_question(
        question=question,
        top_k=top_k,
        storage_dir=storage_dir,
    )


# ==========================================
# CONFIGURATION & HEALTH INTROSPECTION
# ==========================================

def get_max_upload_size_mb() -> int:
    """Return the active backend/Streamlit maximum upload size in MB."""
    return document_manager.get_max_upload_size_mb()


def get_backend_config() -> dict[str, Any]:
    """
    Inspect real backend configuration constants without duplicating them.
    In PostgreSQL mode, restricted strictly to server-verified admin users.
    Never exposes API keys, database URLs, or credential values.
    """
    if is_postgres_mode():
        from auth.service import require_admin

        require_admin()

    chunk_defaults = text_processor.create_chunks.__defaults__ or (180, 40)
    embedding_dimension: int | str = "Unavailable"
    try:
        emb_model = embedding_generator.get_embedding_model()
        dim_fn = getattr(
            emb_model,
            "get_embedding_dimension",
            getattr(emb_model, "get_sentence_embedding_dimension", None),
        )
        if callable(dim_fn):
            embedding_dimension = int(dim_fn())
    except Exception as exc:
        logger.warning(
            "Embedding model metadata unavailable during config inspection (%s).",
            sanitize_error_message(exc),
        )
        embedding_dimension = "Unavailable"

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
        "embedding_dimension": embedding_dimension,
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
    In PostgreSQL mode, non-admin users receive a sanitized workspace status without
    disclosing server API key presence flags.
    """
    if is_postgres_mode():
        from auth.service import AuthError, require_admin
        from db.config import DatabaseConfigError
        from sqlalchemy.exc import SQLAlchemyError

        try:
            require_admin()
        except AuthError:
            return {
                "healthy": True,
                "short_label": "Workspace Active",
                "has_gemini": False,
                "has_openrouter": False,
                "gemini_live": "Admin only",
                "openrouter_live": "Admin only",
            }
        except (DatabaseConfigError, SQLAlchemyError) as exc:
            logger.warning(
                "System health admin check failed closed (%s).",
                sanitize_error_message(exc),
            )
            return {
                "healthy": False,
                "short_label": "Service Unavailable",
                "has_gemini": False,
                "has_openrouter": False,
                "gemini_live": "Unavailable",
                "openrouter_live": "Unavailable",
            }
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
    In PostgreSQL mode, restricted strictly to server-verified admin users.
    """
    if is_postgres_mode():
        from auth.service import require_admin

        require_admin()

    results: dict[str, str] = {}

    if not ai_provider.GEMINI_API_KEY:
        results["gemini"] = "Not configured"
    else:
        try:
            ai_provider.generate_with_gemini("Reply with OK.")
            results["gemini"] = "Verified"
        except Exception as exc:
            logger.warning("Gemini live availability check failed: %s", sanitize_error_message(exc))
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
            logger.warning("OpenRouter live availability check failed: %s", sanitize_error_message(exc))
            results["openrouter"] = f"Unavailable ({type(exc).__name__})"

    st.session_state.provider_live_status = results
    return results


def get_dashboard_stats(
    documents: list[dict[str, Any]],
    conversations: dict[str, dict[str, Any]],
    user_id: uuid.UUID | str | None = None,
) -> dict[str, Any]:
    """Compute real workspace statistics from actual documents & conversations."""
    pg_uid = _resolve_pg_user_id(user_id) if is_postgres_mode() else None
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

    if pg_uid is not None:
        from auth.service import AuthError
        from db.config import DatabaseConfigError
        from db.repositories import IdentityConflictError, InactiveUserError
        from sqlalchemy.exc import SQLAlchemyError

    for doc in documents:
        if pg_uid is not None:
            doc_id = doc.get("document_id")
            try:
                if check_document_index_exists is _DEFAULT_CHECK_DOCUMENT_INDEX_EXISTS:
                    idx_meta = _inspect_document_vector_index(
                        document_id=doc_id,
                        user_id=pg_uid,
                    )
                elif check_document_index_exists(document_id=doc_id, user_id=pg_uid):
                    idx_meta = _inspect_document_vector_index(
                        document_id=doc_id,
                        user_id=pg_uid,
                    )
                else:
                    idx_meta = None

                if idx_meta is not None:
                    verified_indexes += 1
                    total_vectors += max(0, int(idx_meta["index"].ntotal))
            except (
                AuthError,
                OwnershipViolationError,
                InactiveUserError,
                IdentityConflictError,
                DatabaseConfigError,
                SQLAlchemyError,
                document_manager.PDFValidationError,
            ):
                raise
            except Exception as exc:
                logger.warning(
                    "Dashboard index verification failed for document %s (%s).",
                    str(doc_id or "unknown"),
                    type(exc).__name__,
                )
        else:
            storage_dir = doc.get("storage_dir", "")
            if storage_dir:
                if check_document_index_exists is _DEFAULT_CHECK_DOCUMENT_INDEX_EXISTS:
                    idx_meta = _inspect_document_vector_index(storage_dir=storage_dir)
                elif check_document_index_exists(storage_dir=storage_dir):
                    idx_meta = _inspect_document_vector_index(storage_dir=storage_dir)
                else:
                    idx_meta = None

                if idx_meta is not None:
                    verified_indexes += 1
                    total_vectors += max(0, int(idx_meta["index"].ntotal))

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

def format_file_size(
    pdf_path: str | Path = "",
    *,
    document_id: str | None = None,
    user_id: uuid.UUID | str | None = None,
) -> str:
    """Return human-readable file size with tenant ownership and containment checks in postgres mode."""
    if is_postgres_mode():
        uid = _resolve_pg_user_id(user_id)
        if document_id:
            _, db_doc, _, safe_pdf = _resolve_trusted_pg_document_paths(
                document_id,
                user_id=uid,
                require_pdf=False,
            )
            if safe_pdf.exists():
                size_bytes = safe_pdf.stat().st_size
            elif getattr(db_doc, "file_size_bytes", None) is not None:
                size_bytes = int(db_doc.file_size_bytes)
            else:
                return "Unavailable"
        else:
            if not pdf_path or not str(pdf_path).strip():
                return "Unavailable"
            tenant_root = document_manager.get_tenant_root_dir(uid)
            safe_pdf = document_manager.resolve_managed_path(
                pdf_path,
                tenant_root,
            )
            if not safe_pdf.exists():
                return "Unavailable"
            size_bytes = safe_pdf.stat().st_size
    else:
        if not pdf_path or not str(pdf_path).strip():
            return "Unavailable"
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
    tenant_scope: str,
    pdf_path: str,
    mtime: float,
    page_number: int,
    zoom: float,
) -> bytes:
    """Render a single PDF page to PNG bytes via PyMuPDF."""
    del tenant_scope, mtime  # Cache key scoping/busting only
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


def render_pdf_page(
    pdf_path: str = "",
    page_number: int = 1,
    zoom: float = 1.0,
    document_id: str | None = None,
    user_id: uuid.UUID | str | None = None,
) -> bytes | None:
    """Render a PDF page to PNG bytes if the file exists and is authorized."""
    if is_postgres_mode():
        uid, db_doc, _, safe_pdf = _resolve_trusted_pg_document_paths(
            document_id,
            user_id=user_id,
            require_pdf=False,
        )
        if not safe_pdf.exists():
            return None
        return _render_pdf_page_cached(
            f"pg:{uid.hex}:{db_doc.id.hex}",
            str(safe_pdf),
            safe_pdf.stat().st_mtime,
            page_number,
            round(zoom, 2),
        )

    path = Path(pdf_path)
    if not path.exists():
        return None
    return _render_pdf_page_cached(
        "local",
        str(path),
        path.stat().st_mtime,
        page_number,
        round(zoom, 2),
    )


@st.cache_data(show_spinner=False, max_entries=24)
def _parse_extracted_pages_cached(
    tenant_scope: str,
    storage_dir: str,
    text_mtime_ns: int,
    text_size: int,
) -> dict[int, str]:
    """Parse `extracted_text.txt` once per file version into a page->text mapping."""
    del tenant_scope, text_mtime_ns, text_size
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


def get_extracted_page_text(
    storage_dir: str = "",
    page_number: int = 1,
    document_id: str | None = None,
    user_id: uuid.UUID | str | None = None,
) -> str | None:
    """Fetch the extracted OCR text for a given page number (excluding failed blocks)."""
    if is_postgres_mode():
        uid, db_doc, base, _ = _resolve_trusted_pg_document_paths(
            document_id,
            user_id=user_id,
        )
        text_path = _validate_tenant_artifact(base, "extracted_text.txt")
        if text_path is None:
            return None
        scope = f"pg:{uid.hex}:{db_doc.id.hex}"
    else:
        base = Path(storage_dir)
        text_path = base / "extracted_text.txt"
        if not text_path.exists():
            return None
        scope = "local"

    try:
        st_res = text_path.stat()
    except OSError:
        return None
    page_map = _parse_extracted_pages_cached(
        scope,
        str(base.resolve(strict=False)),
        int(st_res.st_mtime_ns),
        int(st_res.st_size),
    )
    return page_map.get(page_number)


@st.cache_data(show_spinner=False, max_entries=32)
def _get_failed_ocr_pages_cached(
    tenant_scope: str,
    storage_dir: str,
    text_mtime: float,
    report_mtime: float,
) -> dict[int, str]:
    """Return {page_number: reason} for failed OCR pages from report and extracted text."""
    del tenant_scope, text_mtime, report_mtime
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


def get_failed_ocr_pages(
    storage_dir: str = "",
    document_id: str | None = None,
    user_id: uuid.UUID | str | None = None,
) -> dict[int, str]:
    """Return failed OCR pages using tenant-scoped mtime-busted cache."""
    if is_postgres_mode():
        uid, db_doc, base, _ = _resolve_trusted_pg_document_paths(
            document_id,
            user_id=user_id,
        )
        text_path = _validate_tenant_artifact(base, "extracted_text.txt")
        report_path = _validate_tenant_artifact(base, "extraction_report.txt")
        scope = f"pg:{uid.hex}:{db_doc.id.hex}"
    else:
        base = Path(storage_dir)
        text_path = base / "extracted_text.txt"
        report_path = base / "extraction_report.txt"
        scope = "local"

    text_mtime = text_path.stat().st_mtime if (text_path is not None and text_path.exists()) else 0.0
    report_mtime = report_path.stat().st_mtime if (report_path is not None and report_path.exists()) else 0.0
    return dict(_get_failed_ocr_pages_cached(scope, str(base), text_mtime, report_mtime))


def resolve_document_display_status(
    doc: dict[str, Any],
    *,
    ocr_job: dict[str, Any] | None = None,
    pg_mode: bool | None = None,
    check_ocr_failures: bool = True,
) -> tuple[str, dict[int, str]]:
    """
    Derive the authoritative UI display status `(effective_status, failed_ocr_pages)`
    across Dashboard, Documents, and Workspace without rewriting persisted metadata.
    Treats `failed_pages > 0`, unresolved flags, or failed OCR page markers as
    `partial_extraction` even on legacy local metadata stamped `status='completed'`.
    """
    is_pg = is_postgres_mode() if pg_mode is None else bool(pg_mode)
    raw_status = str(doc.get("status", "completed")).lower()
    active_job = ocr_job if ocr_job is not None else (doc.get("ocr_job") if is_pg else None)

    if raw_status != "completed" and active_job and active_job.get("is_active"):
        eff = "processing" if active_job.get("status") == "running" else "pending"
        return eff, {}

    has_failed_count = int(doc.get("failed_pages") or 0) > 0
    has_unresolved_flag = bool(doc.get("has_unresolved_failed_pages"))
    failed_map: dict[int, str] = {}

    if check_ocr_failures and (
        raw_status in ("completed", "partial_extraction")
        or has_failed_count
        or has_unresolved_flag
    ):
        storage_dir = str(doc.get("storage_dir") or "").strip()
        if storage_dir:
            try:
                failed_map = get_failed_ocr_pages(
                    storage_dir,
                    document_id=doc.get("document_id"),
                )
            except Exception:
                failed_map = {}

    has_any_partial_failure = (
        raw_status == "partial_extraction"
        or has_failed_count
        or has_unresolved_flag
        or bool(failed_map)
    )
    if has_any_partial_failure and raw_status not in ("failed", "pending", "processing"):
        return "partial_extraction", failed_map

    return raw_status, failed_map


@st.cache_data(show_spinner=False, max_entries=128)
def _lookup_page_excerpts_cached(
    tenant_scope: str,
    resolved_storage_dir: str,
    index_version_sig: str,
    has_valid_index: bool,
    page_tuple: tuple[int, ...],
    clean_query: str,
) -> dict[int, str]:
    """
    Cache query-ranked and fallback excerpt lookups per tenant+document+index version+query
    so historical conversation reruns never repeat embedding/FAISS inference.
    """
    del tenant_scope, index_version_sig
    base = Path(resolved_storage_dir)

    def _preview(text: str) -> str:
        clean = text.strip()
        return clean[:320] + ("..." if len(clean) > 320 else "")

    excerpts: dict[int, str] = {}
    remaining = set(page_tuple)

    if has_valid_index:
        try:
            index, chunks = vector_database.load_vector_database(str(base))
        except (FileNotFoundError, ValueError, OSError) as exc:
            logger.debug("Vector index excerpt lookup skipped (%s): %s", base.name, type(exc).__name__)
            return {}

        if clean_query and chunks and int(getattr(index, "ntotal", 0)) > 0:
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
                logger.debug("Query-ranked excerpt lookup skipped (%s): %s", base.name, type(exc).__name__)
    else:
        # Legacy fallback when only standalone chunks.json exists without a manifest or FAISS index
        try:
            chunks_path = document_manager.resolve_managed_path(
                base / "chunks.json",
                base,
                require_prefix="chunks.json",
            )
            if not chunks_path.exists():
                return {}
            chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
            return {}

    if remaining and isinstance(chunks, list):
        for chunk in chunks:
            if not isinstance(chunk, dict):
                continue
            page = chunk.get("page")
            if page in remaining and page not in excerpts:
                txt = str(chunk.get("text") or "").strip()
                if txt:
                    excerpts[page] = _preview(txt)

    return excerpts


def get_page_chunk_excerpts(
    storage_dir: str = "",
    page_numbers: list[int] | None = None,
    query: str | None = None,
    sources: list[dict[str, Any]] | None = None,
    document_id: str | None = None,
    user_id: uuid.UUID | str | None = None,
) -> dict[int, str]:
    """
    Return grounded context excerpts per page, preferring:
    1. Exact winning-chunk excerpt stored on `sources` (when available),
    2. Cached highest-scoring FAISS match on each page for `query` (generation or legacy index),
    3. Sensible fallback to the first stored chunk on that page.
    """
    target_pages = list(page_numbers) if page_numbers is not None else []

    if is_postgres_mode():
        uid, db_doc, base, _ = _resolve_trusted_pg_document_paths(
            document_id,
            user_id=user_id,
            require_index=False,
        )
        scope = f"pg:{uid.hex}:{db_doc.id.hex}"
    else:
        base = Path(storage_dir) if storage_dir and str(storage_dir).strip() else None
        scope = "local"

    if not target_pages:
        return {}

    wanted = set(target_pages)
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

    remaining_ordered = [p for p in target_pages if p not in excerpts]
    if not remaining_ordered or base is None:
        return excerpts

    from auth.service import AuthError
    from db.config import DatabaseConfigError
    from db.repositories import IdentityConflictError, InactiveUserError
    from sqlalchemy.exc import SQLAlchemyError

    has_valid_index = False
    index_version_sig = ""
    try:
        idx_meta = _validate_document_vector_index(base)
        has_valid_index = True
        index_version_sig = str(idx_meta["cache_sig"])
    except (
        AuthError,
        OwnershipViolationError,
        InactiveUserError,
        IdentityConflictError,
        DatabaseConfigError,
        SQLAlchemyError,
    ):
        raise
    except (FileNotFoundError, ValueError, OSError):
        # Allow standalone chunks.json fallback ONLY when no manifest or FAISS index exists
        try:
            manifest_probe = base / vector_database.INDEX_MANIFEST_FILENAME
            faiss_probe = base / "index.faiss"
            if (
                manifest_probe.exists()
                or document_manager._is_link_or_junction(manifest_probe)
                or faiss_probe.exists()
                or document_manager._is_link_or_junction(faiss_probe)
            ):
                return excerpts
            chunks_path = (
                _validate_tenant_artifact(base, "chunks.json", require_exists=False)
                if is_postgres_mode()
                else document_manager.resolve_managed_path(
                    base / "chunks.json",
                    base,
                    require_prefix="chunks.json",
                )
            )
            if chunks_path is None or not chunks_path.exists():
                return excerpts
            chk_st = chunks_path.stat()
            index_version_sig = f"chunks_only:{int(chk_st.st_mtime_ns)}:{int(chk_st.st_size)}"
        except (OSError, ValueError):
            return excerpts

    resolved_dir = str(Path(os.path.abspath(str(base))).resolve(strict=False))
    cached_lookup = _lookup_page_excerpts_cached(
        scope,
        resolved_dir,
        index_version_sig,
        has_valid_index,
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


def _inspect_document_vector_index(
    storage_dir: str = "",
    document_id: str | None = None,
    user_id: uuid.UUID | str | None = None,
) -> dict[str, Any] | None:
    """
    Authorize (in PostgreSQL mode) and validate the active vector index, returning its
    validated metadata (`index`, `chunks`, paths, `cache_sig`) or None on expected
    missing/invalid artifacts while propagating auth, ownership, and DB errors.
    """
    from auth.service import AuthError
    from db.config import DatabaseConfigError
    from db.repositories import IdentityConflictError, InactiveUserError
    from sqlalchemy.exc import SQLAlchemyError

    if is_postgres_mode():
        _, _, base, _ = _resolve_trusted_pg_document_paths(
            document_id,
            user_id=user_id,
            require_index=False,
        )
        target: str | Path = base
    else:
        if not storage_dir or not str(storage_dir).strip():
            return None
        target = storage_dir

    try:
        return _validate_document_vector_index(target)
    except (
        AuthError,
        OwnershipViolationError,
        InactiveUserError,
        IdentityConflictError,
        DatabaseConfigError,
        SQLAlchemyError,
    ):
        raise
    except (FileNotFoundError, ValueError, OSError) as exc:
        logger.debug("Vector index validation failed (%s).", type(exc).__name__)
        return None


def check_document_index_exists(
    storage_dir: str = "",
    document_id: str | None = None,
    user_id: uuid.UUID | str | None = None,
) -> bool:
    """Verify whether a valid active FAISS index (generation or legacy) and chunks exist."""
    return (
        _inspect_document_vector_index(
            storage_dir=storage_dir,
            document_id=document_id,
            user_id=user_id,
        )
        is not None
    )


_DEFAULT_CHECK_DOCUMENT_INDEX_EXISTS = check_document_index_exists


# ==========================================
# FULL-DOCUMENT SUMMARIZATION WRAPPERS
# ==========================================

def inspect_document_coverage(
    storage_dir: str = "",
    pdf_path: str | None = None,
    document_id: str | None = None,
    user_id: uuid.UUID | str | None = None,
) -> dict[str, Any]:
    """Return page coverage, word count, and failed/empty page diagnostics."""
    if is_postgres_mode():
        _, _, assigned_dir, safe_pdf = _resolve_trusted_pg_document_paths(
            document_id,
            user_id=user_id,
            require_pdf=True,
        )
        return document_summarizer.load_document_pages(
            storage_dir=str(assigned_dir),
            pdf_path=str(safe_pdf),
        )

    return document_summarizer.load_document_pages(
        storage_dir=storage_dir,
        pdf_path=pdf_path,
    )


def get_cached_document_summary(
    storage_dir: str = "",
    document_id: str | None = None,
    user_id: uuid.UUID | str | None = None,
) -> dict[str, Any] | None:
    """Load persisted full-document summary cache if available and authorized."""
    if is_postgres_mode():
        _, _, assigned_dir, _ = _resolve_trusted_pg_document_paths(
            document_id,
            user_id=user_id,
        )
        return document_summarizer.load_cached_summary(str(assigned_dir))

    return document_summarizer.load_cached_summary(storage_dir)


def run_full_document_summary(
    storage_dir: str = "",
    pdf_path: str | None = None,
    force_refresh: bool = False,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    document_id: str | None = None,
    user_id: uuid.UUID | str | None = None,
) -> dict[str, Any]:
    """Execute hierarchical Map-Reduce full-document summarization."""
    if is_postgres_mode():
        _, _, assigned_dir, safe_pdf = _resolve_trusted_pg_document_paths(
            document_id,
            user_id=user_id,
            require_pdf=True,
        )
        return document_summarizer.summarize_document(
            storage_dir=str(assigned_dir),
            pdf_path=str(safe_pdf),
            force_refresh=force_refresh,
            progress_callback=progress_callback,
        )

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
