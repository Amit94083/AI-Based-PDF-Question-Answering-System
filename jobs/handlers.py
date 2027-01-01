"""
Tenant-isolated worker job handlers (`ocr_index`, `summarize`) and retry classification.

All heavy AI, embedding, FAISS, and filesystem modules (`document_manager`,
`full_pdf_ocr`, `vector_database`, `document_summarizer`) are imported lazily inside
handler/path functions so importing worker/job modules never pulls Streamlit into
memory. Never imports `streamlit`, `app.py`, UI views, or `ui.services`.
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import pymupdf as fitz
import requests
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

import ai_provider
from app_logging import get_logger, sanitize_error_message
from db.repositories import InvalidJobStateError, OwnershipViolationError
from jobs.queue import (
    ClaimedJob,
    DocumentSnapshot,
    JobDocumentDeletedError,
    JobLeaseHeartbeat,
    JobLeaseLostError,
    complete_ocr_index_job,
    complete_summarization_job,
    load_owned_document_snapshot,
    report_progress,
)
from processing_cancellation import ProcessingCancelledError, check_cancellation

logger = get_logger("jobs.handlers")

_PERMANENT_SUMMARY_ERROR_MARKERS = (
    "stalled at level",
    "still exceeds max_reduce_words",
    "no extracted text available",
    "api key is missing",
    "api_key_invalid",
    "invalid api key",
    "unauthorized",
    "permission_denied",
    "forbidden",
    "invalid_argument",
)

_FORBIDDEN_OPTION_KEYS = frozenset(
    {
        "pdf_path",
        "storage_dir",
        "assigned_dir",
        "file_path",
        "index_path",
        "chunks_path",
        "extracted_text_path",
        "summary_cache_path",
        "output_folder",
    }
)


class UnknownJobTypeError(ValueError):
    """Raised when a claimed job carries an unsupported `job_type`."""


class UnresolvedOCRPagesError(RuntimeError):
    """Raised when OCR finished with one or more unresolved failed pages."""

    def __init__(self, failed_pages: list[tuple[int, str]], *, retryable: bool) -> None:
        self.failed_pages = list(failed_pages)
        self.retryable = bool(retryable)
        page_nums = ", ".join(str(p) for p, _ in self.failed_pages[:5])
        suffix = "..." if len(self.failed_pages) > 5 else ""
        first_err = sanitize_error_message(self.failed_pages[0][1]) if self.failed_pages else "OCR failed"
        super().__init__(
            f"OCR left {len(self.failed_pages)} unresolved failed page(s) [{page_nums}{suffix}]: {first_err}"
        )


class IncompleteSummaryError(RuntimeError):
    """Raised when summarization ends in `partial`, `mapping_done`, or `reduce_failed`."""

    def __init__(self, status: str, detail: str, *, retryable: bool) -> None:
        self.summary_status = status
        self.retryable = bool(retryable)
        super().__init__(f"Summarization incomplete (status={status}): {sanitize_error_message(detail)}")


@dataclass(frozen=True)
class WorkerDocumentContext:
    """Trusted tenant document paths resolved strictly from PostgreSQL + storage config."""

    document: DocumentSnapshot
    assigned_dir: Path
    pdf_path: Path


@dataclass(frozen=True)
class ErrorClassification:
    retryable: bool
    error_code: str
    error_summary: str


def _validate_options_free_of_paths(options_json: dict[str, Any] | None) -> dict[str, Any]:
    """Defense-in-depth check ensuring `options_json` carries no filesystem paths."""
    if not options_json:
        return {}
    if not isinstance(options_json, dict):
        raise ValueError("Invalid job options payload.")

    def _scan(obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if not isinstance(k, str):
                    raise ValueError("Job options keys must be strings.")
                if k.strip().lower() in _FORBIDDEN_OPTION_KEYS:
                    raise ValueError(f"Forbidden filesystem option in job payload: {k!r}.")
                _scan(v)
        elif isinstance(obj, list):
            for item in obj:
                _scan(item)

    _scan(options_json)
    return dict(options_json)


def resolve_worker_document_paths(
    job: ClaimedJob,
    *,
    database_url: str | None = None,
) -> WorkerDocumentContext:
    """
    Verify document existence and tenant ownership, then derive the assigned
    tenant directory strictly from `DOCUMENT_DATA_FOLDER`, `job.user_id`, and
    `job.document_id` without ever creating missing directories or reading
    filesystem paths from `job.options_json`.
    """
    import document_manager

    _validate_options_free_of_paths(job.options_json)

    uid = uuid.UUID(str(job.user_id))
    doc_uuid = uuid.UUID(str(job.document_id))
    doc_hex = doc_uuid.hex

    doc = load_owned_document_snapshot(doc_uuid, uid, database_url=database_url)
    if doc is None:
        raise OwnershipViolationError("Document does not exist or belongs to another user.")

    data_folder = Path(document_manager.DOCUMENT_DATA_FOLDER)
    if document_manager._is_link_or_junction(data_folder):
        raise document_manager.PDFValidationError(
            "Symbolic link or junction detected in document storage root."
        )
    if not data_folder.exists() or not data_folder.is_dir():
        raise FileNotFoundError("Document storage root does not exist.")

    tenants_base = document_manager.resolve_managed_path(
        data_folder / "tenants",
        data_folder,
        require_prefix="tenants",
    )
    if not tenants_base.exists() or not tenants_base.is_dir():
        raise FileNotFoundError("Tenant storage directory does not exist.")

    tenant_root = document_manager.resolve_managed_path(
        tenants_base / uid.hex,
        tenants_base,
        require_prefix=uid.hex,
    )
    if not tenant_root.exists() or not tenant_root.is_dir():
        raise FileNotFoundError("Assigned user storage directory does not exist.")

    assigned_dir = document_manager.resolve_managed_path(
        tenant_root / doc_hex,
        tenant_root,
        require_prefix=doc_hex,
    )
    if document_manager._has_symlink_component(assigned_dir, tenant_root):
        raise document_manager.PDFValidationError(
            "Symbolic link or junction detected in assigned document directory."
        )
    if not assigned_dir.exists() or not assigned_dir.is_dir():
        raise FileNotFoundError("Assigned document directory no longer exists.")

    if not doc.pdf_storage_key or not str(doc.pdf_storage_key).strip():
        raise ValueError("Document pdf_storage_key is missing.")

    safe_pdf_path = document_manager.resolve_managed_path(
        doc.pdf_storage_key,
        assigned_dir,
        require_prefix=f"{doc_hex}_",
    )

    # Validate any stored artifact keys stay strictly inside assigned_dir.
    for attr_name in (
        "index_storage_key",
        "chunks_storage_key",
        "extracted_text_key",
        "summary_cache_key",
    ):
        raw_key = getattr(doc, attr_name, None)
        if raw_key:
            resolved_key = document_manager.resolve_managed_path(raw_key, assigned_dir)
            if attr_name == "extracted_text_key" and resolved_key.name != "extracted_text.txt":
                raise document_manager.PDFValidationError("Invalid extracted_text_key filename.")
            if attr_name == "summary_cache_key" and resolved_key.name != "summary_cache.json":
                raise document_manager.PDFValidationError("Invalid summary_cache_key filename.")

    return WorkerDocumentContext(
        document=doc,
        assigned_dir=assigned_dir,
        pdf_path=safe_pdf_path,
    )


def _validate_worker_pdf_file(pdf_path: Path) -> int:
    """Confirm the assigned PDF exists, is readable, non-encrypted, and within limits."""
    import document_manager

    if document_manager._is_link_or_junction(pdf_path):
        raise document_manager.PDFValidationError("PDF path cannot be a symbolic link or junction.")
    if not pdf_path.exists() or not pdf_path.is_file():
        raise FileNotFoundError("Document PDF file does not exist in assigned storage.")
    if not pdf_path.name.lower().endswith(".pdf"):
        raise document_manager.PDFValidationError("Stored document file does not have a .pdf extension.")

    size_bytes = pdf_path.stat().st_size
    if size_bytes <= 0:
        raise document_manager.PDFValidationError("Stored PDF file is empty.")

    max_bytes = document_manager.get_max_upload_size_bytes()
    if size_bytes > max_bytes:
        raise document_manager.PDFValidationError("Stored PDF exceeds maximum allowed upload size.")

    with open(pdf_path, "rb") as f:
        header = f.read(1024)
    if not header.lstrip(b"\xef\xbb\xbf \t\r\n").startswith(b"%PDF-"):
        raise document_manager.PDFValidationError("Stored file does not start with a valid %PDF- signature.")

    try:
        pdf_doc = fitz.open(str(pdf_path))
    except Exception as exc:
        raise document_manager.PDFValidationError("Stored PDF appears corrupted or unreadable.") from exc

    try:
        if getattr(pdf_doc, "is_encrypted", False) or getattr(pdf_doc, "needs_pass", False):
            raise document_manager.PDFValidationError("Encrypted or password-protected PDFs are not supported.")
        total_pages = len(pdf_doc)
        if total_pages <= 0:
            raise document_manager.PDFValidationError("Stored PDF contains zero pages.")
        max_pages = document_manager.get_max_pdf_pages()
        if total_pages > max_pages:
            raise document_manager.PDFValidationError(
                f"Stored PDF has {total_pages} pages, exceeding limit of {max_pages}."
            )
        return total_pages
    finally:
        pdf_doc.close()


class _MonotonicProgressReporter:
    """Clamps progress reports monotonically in short-lived DB sessions."""

    def __init__(
        self,
        *,
        job_id: uuid.UUID,
        worker_id: str,
        initial_completed: int,
        initial_total: int,
        database_url: str | None = None,
    ) -> None:
        self.job_id = job_id
        self.worker_id = worker_id
        self.last_completed = max(0, int(initial_completed))
        self.last_total = max(0, int(initial_total))
        self.database_url = database_url

    def update(
        self,
        *,
        completed_units: int | None = None,
        total_units: int | None = None,
        stage: str | None = None,
    ) -> None:
        if total_units is not None and int(total_units) > 0:
            effective_total = int(total_units)
        else:
            effective_total = self.last_total

        raw_completed = self.last_completed if completed_units is None else int(completed_units)
        clamped_completed = max(self.last_completed, raw_completed)
        if effective_total > 0:
            clamped_completed = min(clamped_completed, effective_total)

        clean_stage = stage.strip()[:32] if isinstance(stage, str) and stage.strip() else None

        report_progress(
            self.job_id,
            self.worker_id,
            completed_units=clamped_completed,
            total_units=effective_total if effective_total > 0 else None,
            stage=clean_stage,
            database_url=self.database_url,
        )
        self.last_completed = clamped_completed
        if effective_total > 0:
            self.last_total = effective_total


def _are_text_errors_retryable(messages: list[str]) -> bool:
    """Classify OCR/summary error strings into transient retryable vs permanent failures."""
    if not messages:
        return True
    saw_transient = False
    saw_permanent = False
    for msg in messages:
        low = str(msg or "").lower()
        if any(m in low for m in _PERMANENT_SUMMARY_ERROR_MARKERS) or "permanentprovidererror" in low:
            saw_permanent = True
            continue
        if any(tok in low for tok in ("401", "403", "400", "404", "422")):
            saw_permanent = True
            continue
        if ai_provider.is_retryable_error(RuntimeError(msg)) or any(
            tok in low for tok in ("429", "500", "502", "503", "504", "timeout", "rate", "unavailable", "retryexhausted")
        ):
            saw_transient = True
        else:
            saw_transient = True
    if saw_permanent and not saw_transient:
        return False
    return saw_transient


def _inspect_exception_chain(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        chain.append(cur)
        cur = cur.__cause__ if cur.__cause__ is not None else cur.__context__
    return chain


def classify_worker_error(exc: Exception) -> ErrorClassification:
    """
    Distinguish permanent input/configuration/provider failures from transient
    failures while sanitizing all error summaries against secret leakage.
    """
    import document_manager

    summary = sanitize_error_message(exc)
    if isinstance(exc, UnknownJobTypeError):
        return ErrorClassification(False, "UNSUPPORTED_JOB_TYPE", summary)

    if isinstance(exc, OwnershipViolationError):
        return ErrorClassification(False, "OWNERSHIP_VIOLATION", summary)

    if isinstance(exc, document_manager.PDFValidationError):
        return ErrorClassification(False, "INVALID_PDF_OR_PATH", summary)

    if isinstance(exc, (ValueError, TypeError)):
        return ErrorClassification(False, "INVALID_INPUT", summary)

    if isinstance(exc, FileNotFoundError):
        return ErrorClassification(False, "MISSING_RESOURCE", summary)

    if isinstance(exc, UnresolvedOCRPagesError):
        code = "OCR_INCOMPLETE_TRANSIENT" if exc.retryable else "OCR_INCOMPLETE_PERMANENT"
        return ErrorClassification(exc.retryable, code, summary)

    if isinstance(exc, IncompleteSummaryError):
        code = f"SUMMARY_{exc.summary_status.upper()}"[:64]
        return ErrorClassification(exc.retryable, code, summary)

    if isinstance(exc, ai_provider.PermanentProviderError):
        return ErrorClassification(False, "PROVIDER_PERMANENT_ERROR", summary)

    # Walk __cause__/__context__ chain because ai_provider.generate_answer() raises
    # `RuntimeError(...) from gemini_err` when OpenRouter fallback is disabled, or
    # `ProviderRetryExhaustedError(...) from fb_err` when fallback also fails.
    chain = _inspect_exception_chain(exc)
    has_perm = any(isinstance(link, ai_provider.PermanentProviderError) for link in chain)
    has_retry_exhausted = any(isinstance(link, ai_provider.ProviderRetryExhaustedError) for link in chain)
    if has_perm and not has_retry_exhausted:
        return ErrorClassification(False, "PROVIDER_PERMANENT_ERROR", summary)
    if has_retry_exhausted:
        if has_perm and not _are_text_errors_retryable([str(exc)]):
            return ErrorClassification(False, "PROVIDER_PERMANENT_ERROR", summary)
        return ErrorClassification(True, "PROVIDER_RETRY_EXHAUSTED", summary)

    for link in chain:
        if isinstance(link, (TimeoutError, ConnectionError, requests.Timeout, requests.ConnectionError)):
            return ErrorClassification(True, "NETWORK_OR_TIMEOUT", summary)
        if ai_provider.is_retryable_error(link):  # type: ignore[arg-type]
            return ErrorClassification(True, "TRANSIENT_PROVIDER_ERROR", summary)

    if isinstance(exc, IntegrityError):
        return ErrorClassification(False, "DATABASE_INTEGRITY_ERROR", "Database constraint violation.")
    if isinstance(exc, SQLAlchemyError):
        return ErrorClassification(True, "TRANSIENT_DATABASE_ERROR", "Temporary database error.")

    low = str(exc).lower()
    if any(m in low for m in _PERMANENT_SUMMARY_ERROR_MARKERS):
        return ErrorClassification(False, "PERMANENT_PROCESSING_ERROR", summary)

    return ErrorClassification(True, "TRANSIENT_WORKER_ERROR", summary)


def _resolve_active_index_artifact_paths(
    assigned_dir: Path,
) -> tuple[Path, Path, int, int]:
    """Validate and return `(index_path, chunks_path, total_vectors, vector_dims)`."""
    import document_manager
    import vector_database

    index, chunks = vector_database.load_vector_database(str(assigned_dir))
    manifest_path = document_manager.resolve_managed_path(
        assigned_dir / vector_database.INDEX_MANIFEST_FILENAME,
        assigned_dir,
        require_prefix=vector_database.INDEX_MANIFEST_FILENAME,
    )
    if manifest_path.exists():
        raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest, idx_path, chk_path = vector_database._validate_manifest_payload(
            raw_manifest,
            assigned_dir,
        )
        del manifest
    else:
        idx_path = document_manager.resolve_managed_path(
            assigned_dir / "index.faiss",
            assigned_dir,
            require_prefix="index.faiss",
        )
        chk_path = document_manager.resolve_managed_path(
            assigned_dir / "chunks.json",
            assigned_dir,
            require_prefix="chunks.json",
        )

    ntotal = int(getattr(index, "ntotal", 0))
    ndim = int(getattr(index, "d", 0))
    if ntotal <= 0 or ntotal != len(chunks) or ndim <= 0:
        raise ValueError("Published vector index validation failed consistency checks.")

    return idx_path, chk_path, ntotal, ndim


def handle_ocr_index_job(
    job: ClaimedJob,
    *,
    heartbeat: JobLeaseHeartbeat,
    database_url: str | None = None,
) -> dict[str, Any]:
    """
    Execute the `ocr_index` job flow safely for an owned PostgreSQL tenant document:
    1. Authorize and resolve tenant document paths (`create_dir=False`).
    2. Validate stored PDF.
    3. Run resumable OCR (`full_pdf_ocr.process_pdf`) with cancellation & lease fencing.
    4. Fail cleanly (retryable/permanent) if unresolved failed OCR pages remain.
    5. Build & publish generation-based FAISS index (`vector_database.build_vector_database`).
    6. Validate published index (`vector_database.load_vector_database`).
    7. Atomically commit job + document completion via `complete_ocr_index_job`.
    """
    import document_manager
    import full_pdf_ocr
    import vector_database

    if job.job_type != "ocr_index":
        raise UnknownJobTypeError(f"Expected ocr_index job, got {job.job_type!r}.")

    worker_id = job.worker_id or heartbeat.worker_id
    ctx = resolve_worker_document_paths(job, database_url=database_url)
    validated_pages = _validate_worker_pdf_file(ctx.pdf_path)

    doc_hex = ctx.document.id.hex
    cancellation_signal = heartbeat.cancellation_signal
    lease_check = heartbeat.lease_check

    check_cancellation(cancellation_signal)
    lease_check()

    progress = _MonotonicProgressReporter(
        job_id=job.id,
        worker_id=worker_id,
        initial_completed=job.completed_units,
        initial_total=max(job.total_units, validated_pages),
        database_url=database_url,
    )
    progress.update(
        completed_units=max(0, job.completed_units),
        total_units=validated_pages,
        stage="ocr",
    )

    def _ocr_progress_cb(page_num: int, total_pages: int, message: str) -> None:
        del message
        check_cancellation(cancellation_signal)
        progress.update(
            completed_units=int(page_num),
            total_units=int(total_pages),
            stage="ocr",
        )

    ocr_result = full_pdf_ocr.process_pdf(
        pdf_path=str(ctx.pdf_path),
        output_folder=str(ctx.assigned_dir),
        progress_callback=_ocr_progress_cb,
        cancellation_signal=cancellation_signal,
        document_id=doc_hex,
        lease_check=lease_check,
        create_output_dir=False,
    )

    check_cancellation(cancellation_signal)
    lease_check()

    failed_pages = list(ocr_result.get("failed_pages") or [])
    if ocr_result.get("has_unresolved_failed_pages") or failed_pages:
        err_texts = [str(err) for _, err in failed_pages]
        raise UnresolvedOCRPagesError(
            failed_pages,
            retryable=_are_text_errors_retryable(err_texts),
        )

    extracted_text = str(ocr_result.get("text") or "")
    if not extracted_text.strip() or int(ocr_result.get("successful_pages", 0)) <= 0:
        raise document_manager.PDFValidationError("No text could be extracted from the PDF.")

    progress.update(
        completed_units=max(progress.last_completed, validated_pages),
        total_units=validated_pages,
        stage="indexing",
    )

    vector_result = vector_database.build_vector_database(
        text=extracted_text,
        storage_dir=str(ctx.assigned_dir),
        lease_check=lease_check,
        create_dir=False,
    )

    check_cancellation(cancellation_signal)
    lease_check()

    idx_path, chk_path, verified_vectors, verified_dims = _resolve_active_index_artifact_paths(
        ctx.assigned_dir
    )
    safe_text_path = document_manager.resolve_managed_path(
        ctx.assigned_dir / "extracted_text.txt",
        ctx.assigned_dir,
        require_prefix="extracted_text.txt",
    )
    if not safe_text_path.exists():
        raise FileNotFoundError("Extracted text artifact missing after OCR completion.")

    total_chunks = max(int(vector_result.get("total_chunks", 0)), verified_vectors)
    vector_dims = int(vector_result.get("vector_dimensions") or verified_dims)

    check_cancellation(cancellation_signal)
    lease_check()

    complete_ocr_index_job(
        job_id=job.id,
        worker_id=worker_id,
        total_pages=int(ocr_result.get("total_pages", validated_pages)),
        successful_pages=int(ocr_result.get("successful_pages", validated_pages)),
        failed_pages=0,
        total_chunks=total_chunks,
        vector_dimensions=vector_dims,
        index_storage_key=str(idx_path),
        chunks_storage_key=str(chk_path),
        extracted_text_key=str(safe_text_path),
        total_units=validated_pages,
        completed_units=validated_pages,
        stage="completed",
        database_url=database_url,
    )

    logger.info(
        "Completed ocr_index job %s for document %s (%s pages, %s chunks).",
        job.id,
        doc_hex,
        ocr_result.get("total_pages", validated_pages),
        total_chunks,
    )
    return {
        "status": "completed",
        "total_pages": int(ocr_result.get("total_pages", validated_pages)),
        "total_chunks": total_chunks,
    }


def handle_summarize_job(
    job: ClaimedJob,
    *,
    heartbeat: JobLeaseHeartbeat,
    database_url: str | None = None,
) -> dict[str, Any]:
    """
    Execute the `summarize` job flow safely for an owned PostgreSQL tenant document:
    - Reuses `document_summarizer.summarize_document(..., create_dir=False)`.
    - Preserves checkpoints and never marks `partial`, `mapping_done`, or
      `reduce_failed` outcomes as completed jobs.
    - Completes only verified `status == 'completed'` summaries through
      `complete_summarization_job`.
    """
    import document_manager
    import document_summarizer

    if job.job_type != "summarize":
        raise UnknownJobTypeError(f"Expected summarize job, got {job.job_type!r}.")

    worker_id = job.worker_id or heartbeat.worker_id
    ctx = resolve_worker_document_paths(job, database_url=database_url)
    options = _validate_options_free_of_paths(job.options_json)
    force_refresh = bool(options.get("force_refresh", False))

    safe_extracted = document_manager.resolve_managed_path(
        ctx.assigned_dir / "extracted_text.txt",
        ctx.assigned_dir,
        require_prefix="extracted_text.txt",
    )
    pdf_exists = ctx.pdf_path.exists()
    extracted_exists = safe_extracted.exists()
    if not extracted_exists and not pdf_exists:
        raise FileNotFoundError("Neither extracted_text.txt nor source PDF exists in assigned storage.")

    if pdf_exists:
        _validate_worker_pdf_file(ctx.pdf_path)

    cancellation_signal = heartbeat.cancellation_signal
    lease_check = heartbeat.lease_check

    check_cancellation(cancellation_signal)
    lease_check()

    progress = _MonotonicProgressReporter(
        job_id=job.id,
        worker_id=worker_id,
        initial_completed=job.completed_units,
        initial_total=job.total_units,
        database_url=database_url,
    )
    progress.update(
        completed_units=max(0, job.completed_units),
        total_units=job.total_units if job.total_units > 0 else None,
        stage="summarize_map",
    )

    def _sum_progress_cb(info: dict[str, Any]) -> None:
        check_cancellation(cancellation_signal)
        raw_stage = str(info.get("stage") or "").strip().lower()
        mapped_stage = "summarize_reduce" if "reduce" in raw_stage else "summarize_map"
        total_b = int(info.get("total_batches") or 0)
        done_b = int(info.get("completed_batches") or 0)
        progress.update(
            completed_units=done_b,
            total_units=total_b if total_b > 0 else None,
            stage=mapped_stage,
        )

    result = document_summarizer.summarize_document(
        storage_dir=str(ctx.assigned_dir),
        pdf_path=str(ctx.pdf_path) if pdf_exists else None,
        force_refresh=force_refresh,
        progress_callback=_sum_progress_cb,
        cancellation_signal=cancellation_signal,
        lease_check=lease_check,
        create_dir=False,
    )

    check_cancellation(cancellation_signal)
    lease_check()

    if not isinstance(result, dict):
        raise ValueError("Summarizer returned an invalid result payload.")

    sum_status = str(result.get("status") or "").strip()
    final_summary = result.get("final_summary")
    fingerprint = str(result.get("fingerprint") or "").strip()

    if sum_status == "reduce_failed":
        reduce_err = str(result.get("reduce_error") or "Hierarchical reduction failed.")
        raise IncompleteSummaryError(
            "reduce_failed",
            reduce_err,
            retryable=_are_text_errors_retryable([reduce_err]),
        )

    if sum_status == "partial":
        failed_batches = result.get("failed_batches") or []
        batch_errs = [
            str(item.get("error") or "Batch summarization failed.")
            for item in failed_batches
            if isinstance(item, dict)
        ]
        detail = batch_errs[0] if batch_errs else "One or more summarization batches failed."
        raise IncompleteSummaryError(
            "partial",
            detail,
            retryable=_are_text_errors_retryable(batch_errs),
        )

    if sum_status == "mapping_done":
        raise IncompleteSummaryError(
            "mapping_done",
            "Mapping completed but final reduction did not finish.",
            retryable=True,
        )

    if sum_status != "completed" or not isinstance(final_summary, str) or not final_summary.strip():
        raise IncompleteSummaryError(
            sum_status or "unknown",
            "Summarizer did not produce a completed final summary.",
            retryable=False,
        )

    if not fingerprint:
        raise ValueError("Completed summary result is missing summary_fingerprint.")

    safe_cache = document_manager.resolve_managed_path(
        ctx.assigned_dir / document_summarizer.SUMMARY_CACHE_FILENAME,
        ctx.assigned_dir,
        require_prefix=document_summarizer.SUMMARY_CACHE_FILENAME,
    )
    cache_key = str(safe_cache) if safe_cache.exists() else None

    total_batches = int(result.get("total_batches") or progress.last_total or 1)
    completed_batches = max(progress.last_completed, int(result.get("completed_batches") or total_batches))
    completed_batches = min(completed_batches, total_batches) if total_batches > 0 else completed_batches

    complete_summarization_job(
        job_id=job.id,
        worker_id=worker_id,
        summary_status="completed",
        summary_fingerprint=fingerprint,
        final_summary=final_summary,
        summary_cache_key=cache_key,
        total_units=total_batches,
        completed_units=completed_batches,
        stage="completed",
        database_url=database_url,
    )

    logger.info(
        "Completed summarize job %s for document %s (%s batches).",
        job.id,
        ctx.document.id.hex,
        total_batches,
    )
    return {
        "status": "completed",
        "total_batches": total_batches,
    }


JOB_HANDLERS: dict[str, Callable[..., dict[str, Any]]] = {
    "ocr_index": handle_ocr_index_job,
    "summarize": handle_summarize_job,
}


def dispatch_job(
    job: ClaimedJob,
    *,
    heartbeat: JobLeaseHeartbeat,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Dispatch a claimed job to the registered handler or reject unknown types cleanly."""
    handler = JOB_HANDLERS.get(job.job_type)
    if handler is None:
        raise UnknownJobTypeError(f"Unsupported job_type: {job.job_type!r}")
    return handler(job, heartbeat=heartbeat, database_url=database_url)
