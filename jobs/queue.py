"""
Short-lived PostgreSQL queue operations and lease heartbeat/cancellation monitor.

Every database operation opens its own short-lived session via `get_db_session`,
commits or rolls back cleanly, and always closes before any expensive OCR,
embedding, FAISS, or LLM work executes.
"""

from __future__ import annotations

import math
import threading
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import text

from app_logging import get_logger
from db.config import get_db_session
from db.repositories import (
    MAX_JOB_LEASE_SECONDS,
    MIN_JOB_LEASE_SECONDS,
    WORKER_LEASE_ACTIVE,
    WORKER_LEASE_CANCEL_REQUESTED,
    WORKER_LEASE_DELETED,
    WORKER_LEASE_LOST_OR_EXPIRED,
    claim_next_processing_job,
    complete_ocr_index_job_for_worker,
    complete_summarization_job_for_worker,
    fail_or_retry_job,
    get_document_for_user,
    inspect_worker_job_lease,
    mark_job_cancelled,
    mark_job_progress,
    reclaim_stale_jobs,
    renew_job_lease,
)
from processing_cancellation import CancellationSignal, ProcessingCancelledError

logger = get_logger("jobs.queue")

MIN_HEARTBEAT_INTERVAL_SECONDS = 0.05
MAX_HEARTBEAT_INTERVAL_CAP_SECONDS = 30.0
DEFAULT_LEASE_GRACE_MARGIN_CAP_SECONDS = 5.0


class JobLeaseLostError(RuntimeError):
    """Raised when a worker loses its active lease or exceeds its safe local deadline."""


class JobDocumentDeletedError(RuntimeError):
    """Raised when the target document or processing job no longer exists in PostgreSQL."""


class HeartbeatShutdownError(RuntimeError):
    """Raised when the heartbeat monitor thread remains alive past its shutdown join timeout."""


def validate_heartbeat_schedule(
    lease_seconds: float | int,
    heartbeat_interval_seconds: float | int | None = None,
    grace_margin_seconds: float | int | None = None,
    *,
    min_lease_seconds: float = float(MIN_JOB_LEASE_SECONDS),
    max_lease_seconds: float = float(MAX_JOB_LEASE_SECONDS),
) -> tuple[float, float, float]:
    """
    Validate lease duration, safety grace margin, and heartbeat renewal interval
    without silently clamping invalid values.

    Enforces:
    - `min_lease_seconds <= lease_seconds <= max_lease_seconds` (finite)
    - `0 < grace_margin < lease_seconds` (defaults to `min(5.0, lease_seconds * 0.25)`)
    - `MIN_HEARTBEAT_INTERVAL_SECONDS <= heartbeat_interval <= min(lease_seconds / 3.0, (lease_seconds - grace_margin) * 0.5)`
      so at least two renewal intervals fit safely inside the local safety deadline.
    """
    if isinstance(lease_seconds, bool) or not isinstance(lease_seconds, (int, float)):
        raise ValueError("lease_seconds must be a positive number.")
    lease = float(lease_seconds)
    if (
        not math.isfinite(lease)
        or lease < float(min_lease_seconds)
        or lease > float(max_lease_seconds)
    ):
        raise ValueError(
            f"lease_seconds must be finite and between {min_lease_seconds:g} and {max_lease_seconds:g}."
        )

    if grace_margin_seconds is None:
        margin = min(DEFAULT_LEASE_GRACE_MARGIN_CAP_SECONDS, lease * 0.25)
    else:
        if isinstance(grace_margin_seconds, bool) or not isinstance(grace_margin_seconds, (int, float)):
            raise ValueError("grace_margin_seconds must be a number.")
        margin = float(grace_margin_seconds)
        if not math.isfinite(margin) or margin <= 0.0 or margin >= lease:
            raise ValueError("grace_margin_seconds must be > 0 and strictly less than lease_seconds.")

    safety_window = lease - margin
    max_heartbeat = min(lease / 3.0, safety_window * 0.5)
    if max_heartbeat < MIN_HEARTBEAT_INTERVAL_SECONDS:
        raise ValueError(
            "lease_seconds and grace_margin_seconds leave insufficient safety margin for a heartbeat interval."
        )

    if heartbeat_interval_seconds is None:
        interval = min(max_heartbeat, MAX_HEARTBEAT_INTERVAL_CAP_SECONDS)
    else:
        if isinstance(heartbeat_interval_seconds, bool) or not isinstance(heartbeat_interval_seconds, (int, float)):
            raise ValueError("heartbeat_interval_seconds must be a number.")
        interval = float(heartbeat_interval_seconds)
        if not math.isfinite(interval) or interval < MIN_HEARTBEAT_INTERVAL_SECONDS:
            raise ValueError(
                f"heartbeat_interval_seconds must be >= {MIN_HEARTBEAT_INTERVAL_SECONDS}."
            )
        if interval > max_heartbeat:
            raise ValueError(
                f"heartbeat_interval_seconds ({interval:.3g}s) exceeds safe maximum "
                f"({max_heartbeat:.3g}s) for lease_seconds={lease:.3g}s."
            )

    return lease, interval, margin


@dataclass(frozen=True)
class ClaimedJob:
    """Immutable snapshot of a claimed `ProcessingJob` safe for cross-session execution."""

    id: uuid.UUID
    user_id: uuid.UUID
    document_id: uuid.UUID
    job_type: str
    status: str
    stage: str | None
    total_units: int
    completed_units: int
    attempt_count: int
    max_attempts: int
    options_json: dict[str, Any]
    worker_id: str | None
    lease_expires_at: datetime | None


@dataclass(frozen=True)
class DocumentSnapshot:
    """Immutable snapshot of an owned `Document` row retrieved in a short-lived session."""

    id: uuid.UUID
    user_id: uuid.UUID
    original_filename: str
    pdf_storage_key: str
    index_storage_key: str | None
    chunks_storage_key: str | None
    extracted_text_key: str | None
    summary_cache_key: str | None
    total_pages: int
    status: str
    sha256_hash: str


def _job_to_snapshot(job: Any) -> ClaimedJob:
    return ClaimedJob(
        id=job.id,
        user_id=job.user_id,
        document_id=job.document_id,
        job_type=str(job.job_type),
        status=str(job.status),
        stage=str(job.stage) if job.stage is not None else None,
        total_units=int(job.total_units),
        completed_units=int(job.completed_units),
        attempt_count=int(job.attempt_count),
        max_attempts=int(job.max_attempts),
        options_json=dict(job.options_json or {}),
        worker_id=str(job.worker_id) if job.worker_id is not None else None,
        lease_expires_at=job.lease_expires_at,
    )


def reclaim_stale(
    *,
    limit: int = 100,
    database_url: str | None = None,
) -> int:
    """Reclaim stale running jobs whose worker lease has expired."""
    with get_db_session(database_url=database_url) as session:
        reclaimed = reclaim_stale_jobs(session, limit=limit)
        return len(reclaimed)


def claim_next_job(
    worker_id: str,
    *,
    job_types: Sequence[str] | None = None,
    lease_seconds: int = 120,
    database_url: str | None = None,
) -> ClaimedJob | None:
    """Claim one eligible job using `FOR UPDATE SKIP LOCKED` in a short-lived session."""
    with get_db_session(database_url=database_url) as session:
        job = claim_next_processing_job(
            session,
            worker_id=worker_id,
            job_types=job_types,
            lease_seconds=lease_seconds,
        )
        return _job_to_snapshot(job) if job is not None else None


def _apply_heartbeat_session_timeout(session: Any, timeout_ms: int | None) -> None:
    """Bound SQL execution / lock wait duration on heartbeat sessions when supported."""
    if timeout_ms is None:
        return
    ms = max(250, min(int(timeout_ms), 30_000))
    bind = session.get_bind() if hasattr(session, "get_bind") else None
    dialect = getattr(getattr(bind, "dialect", None), "name", "")
    if dialect == "postgresql":
        session.execute(text(f"SET LOCAL statement_timeout = {ms}"))
        session.execute(text(f"SET LOCAL lock_timeout = {ms}"))
    elif dialect == "sqlite":
        session.execute(text(f"PRAGMA busy_timeout = {ms}"))


def renew_lease(
    job_id: uuid.UUID | str,
    worker_id: str,
    *,
    lease_seconds: int = 120,
    database_url: str | None = None,
    statement_timeout_ms: int | None = None,
) -> bool:
    """Extend an active worker lease in a short-lived session."""
    with get_db_session(database_url=database_url) as session:
        _apply_heartbeat_session_timeout(session, statement_timeout_ms)
        renewed = renew_job_lease(
            session,
            job_id=job_id,
            worker_id=worker_id,
            lease_seconds=lease_seconds,
        )
        return renewed is not None


def inspect_lease(
    job_id: uuid.UUID | str,
    worker_id: str,
    *,
    database_url: str | None = None,
    statement_timeout_ms: int | None = None,
) -> dict[str, Any]:
    """Inspect non-mutating lease/cancellation/deletion state in a short-lived session."""
    with get_db_session(database_url=database_url) as session:
        _apply_heartbeat_session_timeout(session, statement_timeout_ms)
        return inspect_worker_job_lease(
            session,
            job_id=job_id,
            worker_id=worker_id,
        )


def report_progress(
    job_id: uuid.UUID | str,
    worker_id: str,
    *,
    completed_units: int,
    total_units: int | None = None,
    stage: str | None = None,
    database_url: str | None = None,
) -> None:
    """Update monotonic unit progress for an actively leased job."""
    with get_db_session(database_url=database_url) as session:
        mark_job_progress(
            session,
            job_id=job_id,
            worker_id=worker_id,
            completed_units=completed_units,
            total_units=total_units,
            stage=stage,
        )


def complete_ocr_index_job(
    *,
    job_id: uuid.UUID | str,
    worker_id: str,
    total_pages: int,
    successful_pages: int,
    failed_pages: int,
    total_chunks: int,
    vector_dimensions: int = 384,
    index_storage_key: str | None = None,
    chunks_storage_key: str | None = None,
    extracted_text_key: str | None = None,
    total_units: int | None = None,
    completed_units: int | None = None,
    stage: str = "completed",
    database_url: str | None = None,
) -> None:
    """Atomically finalize an `ocr_index` job and its Document metadata."""
    with get_db_session(database_url=database_url) as session:
        complete_ocr_index_job_for_worker(
            session,
            job_id=job_id,
            worker_id=worker_id,
            total_pages=total_pages,
            successful_pages=successful_pages,
            failed_pages=failed_pages,
            total_chunks=total_chunks,
            vector_dimensions=vector_dimensions,
            index_storage_key=index_storage_key,
            chunks_storage_key=chunks_storage_key,
            extracted_text_key=extracted_text_key,
            total_units=total_units,
            completed_units=completed_units,
            stage=stage,
        )


def complete_summarization_job(
    *,
    job_id: uuid.UUID | str,
    worker_id: str,
    summary_status: str,
    summary_fingerprint: str,
    final_summary: str | None = None,
    summary_cache_key: str | None = None,
    total_units: int | None = None,
    completed_units: int | None = None,
    stage: str = "completed",
    database_url: str | None = None,
) -> None:
    """Atomically finalize a completed `summarize` job and its Document metadata."""
    with get_db_session(database_url=database_url) as session:
        complete_summarization_job_for_worker(
            session,
            job_id=job_id,
            worker_id=worker_id,
            summary_status=summary_status,
            summary_fingerprint=summary_fingerprint,
            final_summary=final_summary,
            summary_cache_key=summary_cache_key,
            total_units=total_units,
            completed_units=completed_units,
            stage=stage,
        )


def mark_cancelled(
    job_id: uuid.UUID | str,
    worker_id: str,
    *,
    database_url: str | None = None,
) -> None:
    """Finalize cooperative cancellation for an actively leased running job."""
    with get_db_session(database_url=database_url) as session:
        mark_job_cancelled(
            session,
            job_id=job_id,
            worker_id=worker_id,
        )


def fail_or_retry(
    job_id: uuid.UUID | str,
    worker_id: str,
    *,
    error_summary: str | None,
    error_code: str | None = None,
    retryable: bool = True,
    backoff_seconds: int | None = None,
    database_url: str | None = None,
) -> str:
    """Transition an actively leased running job to `retry_scheduled`, `failed`, or `cancelled`."""
    with get_db_session(database_url=database_url) as session:
        updated = fail_or_retry_job(
            session,
            job_id=job_id,
            worker_id=worker_id,
            error_summary=error_summary,
            error_code=error_code,
            retryable=retryable,
            backoff_seconds=backoff_seconds,
        )
        return str(updated.status)


def load_owned_document_snapshot(
    document_id: uuid.UUID | str,
    user_id: uuid.UUID | str,
    *,
    database_url: str | None = None,
) -> DocumentSnapshot | None:
    """Fetch a single owned Document snapshot in a short-lived session."""
    with get_db_session(database_url=database_url) as session:
        doc = get_document_for_user(session, document_id, user_id)
        if doc is None:
            return None
        return DocumentSnapshot(
            id=doc.id,
            user_id=doc.user_id,
            original_filename=str(doc.original_filename),
            pdf_storage_key=str(doc.pdf_storage_key),
            index_storage_key=doc.index_storage_key,
            chunks_storage_key=doc.chunks_storage_key,
            extracted_text_key=doc.extracted_text_key,
            summary_cache_key=doc.summary_cache_key,
            total_pages=int(doc.total_pages),
            status=str(doc.status),
            sha256_hash=str(doc.sha256_hash),
        )


class JobLeaseHeartbeat:
    """
    Background lease renewal and cancellation/deletion/expiry monitor.

    - Renews the job lease periodically via independent short-lived sessions.
    - Distinguishes user cancellation, lease loss/expiry, and job/document deletion.
    - Uses a conservative local monotonic-time deadline (`valid_until - grace_margin`)
      when DB heartbeat operations fail, signalling cancellation BEFORE the worker
      could reasonably assume its lease remains valid.
    - Exposes a composite `CancellationSignal` (`threading.Event`) compatible with
      `processing_cancellation.py` and a `lease_check()` fencing callback.
    - Guarantees thread termination and `join()` on `__exit__` / `stop()`.
    """

    def __init__(
        self,
        *,
        job_id: uuid.UUID | str,
        worker_id: str,
        lease_seconds: int = 120,
        heartbeat_interval_seconds: float | None = None,
        grace_margin_seconds: float | None = None,
        database_url: str | None = None,
        external_cancel_event: threading.Event | None = None,
        join_timeout_seconds: float = 5.0,
        db_timeout_ms: int | None = None,
    ) -> None:
        self.job_id = job_id if isinstance(job_id, uuid.UUID) else uuid.UUID(str(job_id))
        self.worker_id = worker_id
        lease, interval, margin = validate_heartbeat_schedule(
            lease_seconds,
            heartbeat_interval_seconds=heartbeat_interval_seconds,
            grace_margin_seconds=grace_margin_seconds,
            min_lease_seconds=float(MIN_JOB_LEASE_SECONDS),
            max_lease_seconds=float(MAX_JOB_LEASE_SECONDS),
        )
        self.lease_seconds = lease
        self.heartbeat_interval_seconds = interval
        self.grace_margin_seconds = margin

        if isinstance(join_timeout_seconds, bool) or not isinstance(join_timeout_seconds, (int, float)):
            raise ValueError("join_timeout_seconds must be a positive number.")
        join_timeout = float(join_timeout_seconds)
        if not math.isfinite(join_timeout) or join_timeout <= 0.0:
            raise ValueError("join_timeout_seconds must be > 0.")

        self._database_url = database_url
        self._external_cancel_event = external_cancel_event
        self._join_timeout = join_timeout
        if db_timeout_ms is not None:
            if isinstance(db_timeout_ms, bool) or not isinstance(db_timeout_ms, int) or db_timeout_ms <= 0:
                raise ValueError("db_timeout_ms must be a positive integer.")
            self._db_timeout_ms = int(db_timeout_ms)
        else:
            self._db_timeout_ms = max(500, min(5_000, int(margin * 1000)))

        self._state_lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._stop_reason: str | None = None
        self._valid_until_monotonic: float = time.monotonic() + self.lease_seconds
        self._heartbeat_errors: int = 0
        self._shutdown_timed_out: bool = False

    @property
    def cancel_event(self) -> threading.Event:
        """Composite `threading.Event` compatible with `CancellationSignal`."""
        return self._cancel_event

    @property
    def cancellation_signal(self) -> CancellationSignal:
        """Return the composite `CancellationSignal` for OCR/AI/summarization APIs."""
        return self._cancel_event

    @property
    def stop_reason(self) -> str | None:
        with self._state_lock:
            return self._stop_reason

    @property
    def heartbeat_error_count(self) -> int:
        with self._state_lock:
            return self._heartbeat_errors

    @property
    def thread(self) -> threading.Thread | None:
        return self._thread

    @property
    def shutdown_timed_out(self) -> bool:
        with self._state_lock:
            return self._shutdown_timed_out

    def is_alive(self) -> bool:
        thread = self._thread
        return bool(thread is not None and thread.is_alive())

    def _effective_deadline(self) -> float:
        with self._state_lock:
            return self._valid_until_monotonic - self.grace_margin_seconds

    def _trigger_stop(self, reason: str) -> None:
        with self._state_lock:
            if self._stop_reason is None:
                self._stop_reason = reason
            self._cancel_event.set()

    def _sync_external_cancel(self) -> bool:
        if self._external_cancel_event is not None and self._external_cancel_event.is_set():
            self._trigger_stop("external_cancel")
            return True
        return False

    def _raise_for_reason(self, reason: str) -> None:
        if reason == WORKER_LEASE_CANCEL_REQUESTED:
            raise ProcessingCancelledError("Processing cancelled by user request.")
        if reason == WORKER_LEASE_DELETED:
            raise JobDocumentDeletedError("Document or processing job no longer exists.")
        if reason == "external_cancel":
            raise ProcessingCancelledError("Processing cancelled by external signal.")
        raise JobLeaseLostError("Worker lease is expired, lost, or beyond local safety deadline.")

    def start(self) -> "JobLeaseHeartbeat":
        with self._state_lock:
            if self._thread is not None and self._thread.is_alive():
                return self
            self._stop_event.clear()
            self._shutdown_timed_out = False
            self._valid_until_monotonic = time.monotonic() + self.lease_seconds
            self._thread = threading.Thread(
                target=self._run_loop,
                name=f"job-heartbeat-{self.job_id.hex[:8]}",
                daemon=True,
            )
            self._thread.start()
        return self

    def stop(self, *, timeout: float | None = None, raise_on_timeout: bool = True) -> bool:
        """
        Signal the heartbeat thread to stop, join it, and verify termination.
        Returns True if the thread is confirmed stopped. If it remains alive
        past the timeout (e.g. blocked in a database call), logs an error,
        triggers local cancellation safety, and raises `HeartbeatShutdownError`
        when `raise_on_timeout=True`.
        """
        self._stop_event.set()
        thread = self._thread
        if thread is None or thread is threading.current_thread():
            return True

        wait_timeout = self._join_timeout if timeout is None else max(0.01, float(timeout))
        thread.join(timeout=wait_timeout)

        if thread.is_alive():
            with self._state_lock:
                self._shutdown_timed_out = True
            self._trigger_stop("heartbeat_shutdown_timeout")
            msg = (
                f"Heartbeat thread for job {self.job_id} (worker={self.worker_id}) "
                f"did not terminate within {wait_timeout:.2f}s."
            )
            logger.error(msg)
            if raise_on_timeout:
                raise HeartbeatShutdownError(msg)
            return False

        self._thread = None
        return True

    def __enter__(self) -> "JobLeaseHeartbeat":
        return self.start()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        del exc_type, exc_val, exc_tb
        self.stop(raise_on_timeout=True)

    def _handle_lease_state(self, state: str) -> bool:
        """Map non-active DB lease state into the exact terminal stop reason."""
        if state == WORKER_LEASE_ACTIVE:
            return True
        if state == WORKER_LEASE_CANCEL_REQUESTED:
            logger.info("Cancellation requested for job %s (worker=%s).", self.job_id, self.worker_id)
            self._trigger_stop(WORKER_LEASE_CANCEL_REQUESTED)
            return False
        if state == WORKER_LEASE_DELETED:
            logger.warning("Job or document deleted while running (job=%s, worker=%s).", self.job_id, self.worker_id)
            self._trigger_stop(WORKER_LEASE_DELETED)
            return False
        logger.warning("Lease lost or expired for job %s (worker=%s).", self.job_id, self.worker_id)
        self._trigger_stop(WORKER_LEASE_LOST_OR_EXPIRED)
        return False

    def _heartbeat_tick(self) -> bool:
        """Execute one inspect + renew cycle. Returns False when loop should terminate."""
        if self._sync_external_cancel():
            return False

        tick_start = time.monotonic()
        try:
            info = inspect_lease(
                self.job_id,
                self.worker_id,
                database_url=self._database_url,
                statement_timeout_ms=self._db_timeout_ms,
            )
            state = str(info.get("state") or WORKER_LEASE_LOST_OR_EXPIRED)
            if not self._handle_lease_state(state):
                return False
            if self._stop_event.is_set():
                return False

            renewed = renew_lease(
                self.job_id,
                self.worker_id,
                lease_seconds=int(round(self.lease_seconds)),
                database_url=self._database_url,
                statement_timeout_ms=self._db_timeout_ms,
            )
            if not renewed:
                recheck = inspect_lease(
                    self.job_id,
                    self.worker_id,
                    database_url=self._database_url,
                    statement_timeout_ms=self._db_timeout_ms,
                )
                recheck_state = str(recheck.get("state") or WORKER_LEASE_LOST_OR_EXPIRED)
                if recheck_state == WORKER_LEASE_ACTIVE:
                    recheck_state = WORKER_LEASE_LOST_OR_EXPIRED
                self._handle_lease_state(recheck_state)
                return False

            with self._state_lock:
                # Anchor conservatively to tick_start before the DB round-trip completed.
                self._valid_until_monotonic = tick_start + self.lease_seconds
            return True
        except Exception as exc:
            with self._state_lock:
                self._heartbeat_errors += 1
                deadline = self._valid_until_monotonic - self.grace_margin_seconds
            logger.warning(
                "Heartbeat database check failed for job %s (worker=%s, %s).",
                self.job_id,
                self.worker_id,
                type(exc).__name__,
            )
            if time.monotonic() >= deadline:
                logger.warning(
                    "Conservative local lease deadline exceeded after DB heartbeat failure (job=%s, worker=%s).",
                    self.job_id,
                    self.worker_id,
                )
                self._trigger_stop("heartbeat_deadline_exceeded")
                return False
            return True

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            if self._sync_external_cancel():
                break

            with self._state_lock:
                has_err = self._heartbeat_errors > 0
                deadline = self._valid_until_monotonic - self.grace_margin_seconds

            now_mono = time.monotonic()
            if now_mono >= deadline:
                self._trigger_stop("heartbeat_deadline_exceeded")
                break

            if has_err:
                wait_for = min(
                    self.heartbeat_interval_seconds,
                    max(0.05, (deadline - now_mono) / 2.0),
                )
            else:
                wait_for = min(
                    self.heartbeat_interval_seconds,
                    max(0.05, deadline - now_mono),
                )

            if self._stop_event.wait(timeout=wait_for):
                break

            if not self._heartbeat_tick():
                break

    def lease_check(self) -> None:
        """
        Pre-write fencing callback compatible with OCR, vector DB, and summarizer APIs.
        Verifies active lease/cancellation status and conservative monotonic deadline.
        """
        self._sync_external_cancel()
        with self._state_lock:
            existing_reason = self._stop_reason
            deadline = self._valid_until_monotonic - self.grace_margin_seconds

        if existing_reason is not None:
            self._raise_for_reason(existing_reason)

        if time.monotonic() >= deadline:
            self._trigger_stop("heartbeat_deadline_exceeded")
            self._raise_for_reason("heartbeat_deadline_exceeded")

        try:
            info = inspect_lease(
                self.job_id,
                self.worker_id,
                database_url=self._database_url,
                statement_timeout_ms=self._db_timeout_ms,
            )
            state = str(info.get("state") or WORKER_LEASE_LOST_OR_EXPIRED)
        except Exception as exc:
            logger.warning(
                "Pre-write lease inspection failed for job %s (worker=%s, %s).",
                self.job_id,
                self.worker_id,
                type(exc).__name__,
            )
            if time.monotonic() >= self._effective_deadline():
                self._trigger_stop("heartbeat_deadline_exceeded")
                self._raise_for_reason("heartbeat_deadline_exceeded")
            return

        if state != WORKER_LEASE_ACTIVE:
            self._handle_lease_state(state)
            self._raise_for_reason(state)
