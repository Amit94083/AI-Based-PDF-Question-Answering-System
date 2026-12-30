"""
Tenant-Isolated Queue Service Layer for Streamlit UI.

Provides a clean boundary between UI views and the PostgreSQL `ProcessingJob` queue:
- Enforces server-verified PostgreSQL authentication via `require_authenticated_user()`.
- Preserves `APP_STORAGE_MODE=local` isolation (never initializes DB in local mode).
- Returns plain, JSON-safe dictionaries (never raw ORM instances or worker internals).
- Reuses `db/repositories.py` queue primitives without touching `worker` or `jobs`.
"""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import and_, case, func, select

from app_logging import get_logger, redact_sensitive_text, sanitize_error_message
from db.config import get_db_session, is_postgres_mode
from db.models import Document, ProcessingJob
from db.repositories import (
    ACTIVE_JOB_STATUSES,
    DEFAULT_JOB_MAX_ATTEMPTS,
    TERMINAL_JOB_STATUSES,
    VALID_JOB_STATUSES,
    VALID_JOB_TYPES,
    DuplicateActiveJobError,
    InvalidJobStateError,
    OwnershipViolationError,
    enqueue_processing_job,
    get_document_for_user,
    get_job_for_user,
    request_job_cancellation,
)

logger = get_logger("ui.queue_service")


class QueueModeError(RuntimeError):
    """Raised when a queue mutation is attempted while not running in PostgreSQL mode."""


def _resolve_authenticated_user_id(user_id: uuid.UUID | str | None = None) -> uuid.UUID:
    """
    Resolve and verify the authoritative PostgreSQL authenticated user UUID.
    Rejects malformed or mismatched explicit user IDs cleanly.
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


def _parse_uuid(raw_id: uuid.UUID | str, label: str) -> uuid.UUID:
    if isinstance(raw_id, uuid.UUID):
        return raw_id
    if not raw_id or not isinstance(raw_id, str):
        raise ValueError(f"Invalid {label} format.")
    try:
        return uuid.UUID(raw_id.strip())
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError(f"Invalid {label} format.") from exc


def _require_postgres_queue_mode(operation: str) -> None:
    if not is_postgres_mode():
        raise QueueModeError(
            f"Background job queue {operation} requires APP_STORAGE_MODE=postgres."
        )


def _format_job_error_for_ui(
    error_code: str | None,
    raw_summary: str | None,
) -> str | None:
    """Return a secret-redacted, user-safe job error description."""
    code = str(error_code or "").strip().upper()
    if not code and not raw_summary:
        return None

    friendly_by_code = {
        "USER_CANCELLED": "Cancelled by user.",
        "CANCELLED_ON_EXPIRED_LEASE": "Job was cancelled after worker timeout.",
        "WORKER_LEASE_EXPIRED": "Background worker timed out; job recovery queued.",
        "INVALID_PDF_OR_PATH": "The uploaded PDF failed validation and cannot be processed.",
        "INVALID_INPUT": "The job payload or document input is invalid.",
        "OWNERSHIP_VIOLATION": "Document access could not be verified.",
        "UNSUPPORTED_JOB_TYPE": "Unsupported background job type.",
        "PROVIDER_PERMANENT_ERROR": "AI provider rejected the request or API configuration is invalid.",
        "PROVIDER_RETRY_EXHAUSTED": "AI provider is temporarily unavailable; retries were exhausted.",
        "NETWORK_OR_TIMEOUT": "A network or timeout error interrupted processing.",
        "TRANSIENT_PROVIDER_ERROR": "AI provider returned a temporary error.",
        "OCR_INCOMPLETE_TRANSIENT": "Some PDF pages encountered a temporary OCR error and can be retried.",
        "OCR_INCOMPLETE_PERMANENT": "Some PDF pages could not be extracted due to a permanent error.",
        "SUMMARY_REDUCE_FAILED": "Final summary synthesis failed while reducing batch summaries.",
        "SUMMARY_PARTIAL": "Some summary batches failed and can be resumed.",
        "SUMMARY_MAPPING_DONE": "Batch summaries completed, but final reduction did not finish.",
        "MISSING_RESOURCE": "Required document files are missing from storage.",
    }
    if code in friendly_by_code:
        return friendly_by_code[code]

    if raw_summary:
        cleaned = redact_sensitive_text(" ".join(str(raw_summary).split()))
        return cleaned[:240] + ("..." if len(cleaned) > 240 else "")
    return "Background processing encountered an error."


def serialize_processing_job(
    job: Any,
    *,
    document_name: str | None = None,
) -> dict[str, Any]:
    """Serialize a `ProcessingJob` ORM row into a sanitized plain dict for UI consumption."""
    status = str(job.status)
    total_units = max(0, int(job.total_units or 0))
    completed_units = max(0, int(job.completed_units or 0))
    if status == "completed":
        progress_pct = 1.0
    elif total_units > 0:
        progress_pct = min(1.0, max(0.0, completed_units / total_units))
    else:
        progress_pct = 0.0

    cancel_requested = job.cancel_requested_at is not None
    return {
        "job_id": job.id.hex,
        "document_id": job.document_id.hex,
        "user_id": str(job.user_id),
        "document_name": document_name,
        "job_type": str(job.job_type),
        "status": status,
        "stage": str(job.stage or status),
        "cancel_requested": cancel_requested,
        "is_cancelling": status == "running" and cancel_requested,
        "is_active": status in ACTIVE_JOB_STATUSES,
        "is_terminal": status in TERMINAL_JOB_STATUSES,
        "total_units": total_units,
        "completed_units": completed_units,
        "progress_pct": progress_pct,
        "attempt_count": int(job.attempt_count or 0),
        "max_attempts": int(job.max_attempts or DEFAULT_JOB_MAX_ATTEMPTS),
        "error_code": str(job.error_code) if job.error_code else None,
        "error_summary": _format_job_error_for_ui(job.error_code, job.error_summary),
        "next_run_at": job.next_run_at.isoformat() if job.next_run_at else None,
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "completed_at": job.completed_at.isoformat() if job.completed_at else None,
        "created_at": job.created_at.isoformat() if job.created_at else None,
        "updated_at": job.updated_at.isoformat() if job.updated_at else None,
    }


def _sanitize_job_options_for_type(
    job_type: str,
    options_json: dict[str, Any] | None,
) -> dict[str, Any]:
    if not options_json:
        return {}
    if not isinstance(options_json, dict):
        raise ValueError("Job options must be a dictionary.")
    if job_type == "summarize":
        return {"force_refresh": bool(options_json.get("force_refresh", False))}
    return {}


def enqueue_ocr_job(
    document_id: uuid.UUID | str,
    *,
    total_pages: int = 0,
    max_attempts: int = DEFAULT_JOB_MAX_ATTEMPTS,
    return_existing_active: bool = True,
    user_id: uuid.UUID | str | None = None,
) -> dict[str, Any]:
    """Enqueue an `ocr_index` background job for an owned PostgreSQL document."""
    _require_postgres_queue_mode("submission")
    uid = _resolve_authenticated_user_id(user_id)
    doc_uuid = _parse_uuid(document_id, "document_id")

    with get_db_session() as session:
        owned_doc = get_document_for_user(session, doc_uuid, uid)
        if owned_doc is None:
            raise OwnershipViolationError("Document does not exist or belongs to another user.")

        units = max(0, int(total_pages or owned_doc.total_pages or 0))
        job = enqueue_processing_job(
            session,
            user_id=uid,
            document_id=doc_uuid,
            job_type="ocr_index",
            total_units=units,
            max_attempts=max_attempts,
            options_json={},
            return_existing_active=return_existing_active,
        )
        return serialize_processing_job(job, document_name=owned_doc.original_filename)


def enqueue_summary_job(
    document_id: uuid.UUID | str,
    *,
    force_refresh: bool = False,
    total_batches: int = 0,
    max_attempts: int = DEFAULT_JOB_MAX_ATTEMPTS,
    return_existing_active: bool = True,
    user_id: uuid.UUID | str | None = None,
) -> dict[str, Any]:
    """Enqueue a `summarize` background job for a completed owned PostgreSQL document."""
    _require_postgres_queue_mode("submission")
    uid = _resolve_authenticated_user_id(user_id)
    doc_uuid = _parse_uuid(document_id, "document_id")

    with get_db_session() as session:
        owned_doc = get_document_for_user(session, doc_uuid, uid)
        if owned_doc is None:
            raise OwnershipViolationError("Document does not exist or belongs to another user.")
        if owned_doc.status != "completed":
            raise InvalidJobStateError(
                "Document OCR and indexing must complete before generating a summary."
            )

        job = enqueue_processing_job(
            session,
            user_id=uid,
            document_id=doc_uuid,
            job_type="summarize",
            total_units=max(0, int(total_batches or 0)),
            max_attempts=max_attempts,
            options_json={"force_refresh": bool(force_refresh)},
            return_existing_active=return_existing_active,
        )
        return serialize_processing_job(job, document_name=owned_doc.original_filename)


def get_job_status(
    job_id: uuid.UUID | str,
    *,
    user_id: uuid.UUID | str | None = None,
) -> dict[str, Any] | None:
    """Return a single sanitized job dict owned by the authenticated user, or None."""
    if not is_postgres_mode():
        return None
    uid = _resolve_authenticated_user_id(user_id)
    job_uuid = _parse_uuid(job_id, "job_id")

    with get_db_session() as session:
        job = get_job_for_user(session, job_uuid, uid)
        if job is None:
            return None
        doc = get_document_for_user(session, job.document_id, uid)
        doc_name = doc.original_filename if doc is not None else None
        return serialize_processing_job(job, document_name=doc_name)


def list_document_jobs(
    document_id: uuid.UUID | str | None = None,
    *,
    job_type: str | None = None,
    status: str | None = None,
    active_only: bool = False,
    limit: int = 50,
    offset: int = 0,
    user_id: uuid.UUID | str | None = None,
) -> list[dict[str, Any]]:
    """List tenant-scoped jobs with attached document filenames."""
    if not is_postgres_mode():
        return []
    uid = _resolve_authenticated_user_id(user_id)
    doc_uuid = _parse_uuid(document_id, "document_id") if document_id is not None else None

    if job_type is not None and job_type not in VALID_JOB_TYPES:
        raise ValueError("Unsupported job_type.")
    if status is not None and status not in VALID_JOB_STATUSES:
        raise ValueError("Unsupported processing job status.")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > 1000:
        raise ValueError("limit must be between 1 and 1000.")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError("offset must be >= 0.")

    with get_db_session() as session:
        stmt = (
            select(ProcessingJob, Document.original_filename)
            .join(
                Document,
                and_(
                    ProcessingJob.document_id == Document.id,
                    ProcessingJob.user_id == Document.user_id,
                ),
            )
            .where(ProcessingJob.user_id == uid)
        )
        if doc_uuid is not None:
            stmt = stmt.where(ProcessingJob.document_id == doc_uuid)
        if status is not None:
            stmt = stmt.where(ProcessingJob.status == status)
        if job_type is not None:
            stmt = stmt.where(ProcessingJob.job_type == job_type)
        if active_only:
            stmt = stmt.where(ProcessingJob.status.in_(tuple(ACTIVE_JOB_STATUSES)))

        stmt = (
            stmt.order_by(ProcessingJob.created_at.desc(), ProcessingJob.id.desc())
            .limit(limit)
            .offset(offset)
        )
        rows = session.execute(stmt).all()
        return [
            serialize_processing_job(row, document_name=doc_name)
            for row, doc_name in rows
        ]


def get_active_job_for_document(
    document_id: uuid.UUID | str,
    job_type: str | None = None,
    *,
    user_id: uuid.UUID | str | None = None,
) -> dict[str, Any] | None:
    """Return the newest active job for `(user_id, document_id[, job_type])` or None."""
    if not is_postgres_mode():
        return None
    jobs = list_document_jobs(
        document_id,
        job_type=job_type,
        active_only=True,
        limit=10,
        user_id=user_id,
    )
    return jobs[0] if jobs else None


def get_latest_job_for_document(
    document_id: uuid.UUID | str,
    job_type: str | None = None,
    *,
    user_id: uuid.UUID | str | None = None,
) -> dict[str, Any] | None:
    """Return the most recent job (any status) for `(user_id, document_id[, job_type])` or None."""
    if not is_postgres_mode():
        return None
    jobs = list_document_jobs(
        document_id,
        job_type=job_type,
        active_only=False,
        limit=1,
        user_id=user_id,
    )
    return jobs[0] if jobs else None


def cancel_job(
    job_id: uuid.UUID | str,
    *,
    user_id: uuid.UUID | str | None = None,
) -> dict[str, Any]:
    """Request cancellation on an active job owned by the authenticated user."""
    _require_postgres_queue_mode("cancellation")
    uid = _resolve_authenticated_user_id(user_id)
    job_uuid = _parse_uuid(job_id, "job_id")

    with get_db_session() as session:
        job = request_job_cancellation(session, job_id=job_uuid, user_id=uid)
        doc = get_document_for_user(session, job.document_id, uid)
        doc_name = doc.original_filename if doc is not None else None
        return serialize_processing_job(job, document_name=doc_name)


def cancel_active_jobs_for_document(
    document_id: uuid.UUID | str,
    *,
    user_id: uuid.UUID | str | None = None,
) -> list[dict[str, Any]]:
    """Cancel all active jobs tied to an owned document (used before safe deletion)."""
    if not is_postgres_mode():
        return []
    uid = _resolve_authenticated_user_id(user_id)
    doc_uuid = _parse_uuid(document_id, "document_id")

    cancelled: list[dict[str, Any]] = []
    with get_db_session() as session:
        owned_doc = get_document_for_user(session, doc_uuid, uid)
        if owned_doc is None:
            raise OwnershipViolationError("Document does not exist or belongs to another user.")
        jobs = list(
            session.execute(
                select(ProcessingJob)
                .where(
                    ProcessingJob.user_id == uid,
                    ProcessingJob.document_id == doc_uuid,
                    ProcessingJob.status.in_(tuple(ACTIVE_JOB_STATUSES)),
                )
                .order_by(ProcessingJob.created_at.desc(), ProcessingJob.id.desc())
            )
            .scalars()
            .all()
        )
        for job in jobs:
            try:
                updated = request_job_cancellation(session, job_id=job.id, user_id=uid)
                cancelled.append(
                    serialize_processing_job(updated, document_name=owned_doc.original_filename)
                )
            except InvalidJobStateError as exc:
                logger.debug(
                    "Skipping cancellation race on job %s (%s).",
                    job.id.hex,
                    sanitize_error_message(exc),
                )
    return cancelled


def retry_job(
    job_id: uuid.UUID | str,
    *,
    user_id: uuid.UUID | str | None = None,
) -> dict[str, Any]:
    """Re-enqueue a failed or cancelled job for an owned document."""
    _require_postgres_queue_mode("retry")
    uid = _resolve_authenticated_user_id(user_id)
    job_uuid = _parse_uuid(job_id, "job_id")

    with get_db_session() as session:
        old_job = get_job_for_user(session, job_uuid, uid)
        if old_job is None:
            raise OwnershipViolationError("Processing job does not exist or belongs to another user.")
        if old_job.status not in ("failed", "cancelled"):
            raise InvalidJobStateError(
                f"Only failed or cancelled jobs can be retried (current status: '{old_job.status}')."
            )
        owned_doc = get_document_for_user(session, old_job.document_id, uid)
        if owned_doc is None:
            raise OwnershipViolationError("Document does not exist or belongs to another user.")
        if old_job.job_type == "summarize" and owned_doc.status != "completed":
            raise InvalidJobStateError(
                "Document OCR and indexing must complete before retrying summarization."
            )

        clean_options = _sanitize_job_options_for_type(old_job.job_type, old_job.options_json)
        new_job = enqueue_processing_job(
            session,
            user_id=uid,
            document_id=old_job.document_id,
            job_type=old_job.job_type,
            total_units=int(old_job.total_units or 0),
            max_attempts=int(old_job.max_attempts or DEFAULT_JOB_MAX_ATTEMPTS),
            options_json=clean_options,
            return_existing_active=False,
        )
        return serialize_processing_job(new_job, document_name=owned_doc.original_filename)


def get_queue_overview_for_user(
    *,
    user_id: uuid.UUID | str | None = None,
    limit: int = 200,
) -> dict[str, Any]:
    """
    Return exact tenant-scoped queue status counts (via SQL GROUP BY across all
    user jobs) and up to `limit` newest active job summaries in one DB session.
    """
    counts = {
        "queued": 0,
        "running": 0,
        "retry_scheduled": 0,
        "completed": 0,
        "failed": 0,
        "cancelled": 0,
    }
    if not is_postgres_mode():
        return {
            "enabled": False,
            **counts,
            "active_total": 0,
            "has_active": False,
            "active_jobs": [],
        }

    uid = _resolve_authenticated_user_id(user_id)
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        active_limit = 200
    else:
        active_limit = min(limit, 1000)

    with get_db_session() as session:
        status_rows = session.execute(
            select(ProcessingJob.status, func.count(ProcessingJob.id))
            .where(ProcessingJob.user_id == uid)
            .group_by(ProcessingJob.status)
        ).all()
        for st_name, cnt in status_rows:
            key = str(st_name)
            if key in counts:
                counts[key] = int(cnt or 0)

        active_rows = session.execute(
            select(ProcessingJob, Document.original_filename)
            .join(
                Document,
                and_(
                    ProcessingJob.document_id == Document.id,
                    ProcessingJob.user_id == Document.user_id,
                ),
            )
            .where(
                ProcessingJob.user_id == uid,
                ProcessingJob.status.in_(tuple(ACTIVE_JOB_STATUSES)),
            )
            .order_by(ProcessingJob.created_at.desc(), ProcessingJob.id.desc())
            .limit(active_limit)
        ).all()
        active_jobs = [
            serialize_processing_job(job, document_name=doc_name)
            for job, doc_name in active_rows
        ]

    active_total = counts["queued"] + counts["running"] + counts["retry_scheduled"]
    return {
        "enabled": True,
        **counts,
        "active_total": active_total,
        "has_active": active_total > 0,
        "active_jobs": active_jobs,
    }


def list_user_documents_with_status(
    *,
    include_non_completed: bool = True,
    user_id: uuid.UUID | str | None = None,
) -> list[dict[str, Any]]:
    """
    List all authenticated user documents annotated with their active (or latest)
    `ocr_index` and `summarize` job DTOs using SQL window ranking without N+1 queries
    or hard row-count truncation.
    """
    if not is_postgres_mode():
        return []
    uid = _resolve_authenticated_user_id(user_id)

    with get_db_session() as session:
        doc_stmt = select(Document).where(Document.user_id == uid)
        if not include_non_completed:
            doc_stmt = doc_stmt.where(Document.status == "completed")
        doc_stmt = doc_stmt.order_by(Document.created_at.desc(), Document.id.desc())
        docs = list(session.execute(doc_stmt).scalars().all())
        if not docs:
            return []

        is_active_expr = case(
            (ProcessingJob.status.in_(tuple(ACTIVE_JOB_STATUSES)), 0),
            else_=1,
        )
        ranked_subq = (
            select(
                ProcessingJob.id.label("job_id"),
                func.row_number()
                .over(
                    partition_by=(ProcessingJob.document_id, ProcessingJob.job_type),
                    order_by=(
                        is_active_expr.asc(),
                        ProcessingJob.created_at.desc(),
                        ProcessingJob.id.desc(),
                    ),
                )
                .label("rn"),
            )
            .where(ProcessingJob.user_id == uid)
            .subquery()
        )
        top_jobs = list(
            session.execute(
                select(ProcessingJob)
                .join(ranked_subq, ProcessingJob.id == ranked_subq.c.job_id)
                .where(ranked_subq.c.rn == 1)
            )
            .scalars()
            .all()
        )

        selected_by_doc_type: dict[tuple[str, str], ProcessingJob] = {
            (job.document_id.hex, str(job.job_type)): job for job in top_jobs
        }

        results: list[dict[str, Any]] = []
        for doc in docs:
            doc_hex = doc.id.hex
            ocr_job = selected_by_doc_type.get((doc_hex, "ocr_index"))
            sum_job = selected_by_doc_type.get((doc_hex, "summarize"))

            results.append(
                {
                    "document_id": doc_hex,
                    "user_id": str(doc.user_id),
                    "original_filename": doc.original_filename,
                    "file_size_bytes": int(doc.file_size_bytes or 0),
                    "total_pages": int(doc.total_pages or 0),
                    "successful_pages": int(doc.successful_pages or 0),
                    "failed_pages": int(doc.failed_pages or 0),
                    "total_chunks": int(doc.total_chunks or 0),
                    "vector_dimensions": int(doc.vector_dimensions or 0),
                    "status": str(doc.status),
                    "summary_status": doc.summary_status,
                    "created_at": doc.created_at.isoformat(),
                    "updated_at": doc.updated_at.isoformat(),
                    "ocr_job": (
                        serialize_processing_job(ocr_job, document_name=doc.original_filename)
                        if ocr_job is not None
                        else None
                    ),
                    "summary_job": (
                        serialize_processing_job(sum_job, document_name=doc.original_filename)
                        if sum_job is not None
                        else None
                    ),
                }
            )
        return results
