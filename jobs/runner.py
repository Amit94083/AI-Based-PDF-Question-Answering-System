"""
Background worker polling loop, single-job executor, lease-safe error finalization,
and graceful SIGINT/SIGTERM shutdown coordination.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Callable

from app_logging import get_logger
from db.repositories import (
    WORKER_LEASE_ACTIVE,
    WORKER_LEASE_CANCEL_REQUESTED,
    WORKER_LEASE_DELETED,
    WORKER_LEASE_LOST_OR_EXPIRED,
    InvalidJobStateError,
    OwnershipViolationError,
)
from jobs.handlers import classify_worker_error, dispatch_job
from jobs.queue import (
    ClaimedJob,
    HeartbeatShutdownError,
    JobDocumentDeletedError,
    JobLeaseHeartbeat,
    JobLeaseLostError,
    claim_next_job,
    fail_or_retry,
    inspect_lease,
    mark_cancelled,
    reclaim_stale,
)
from processing_cancellation import ProcessingCancelledError

logger = get_logger("jobs.runner")


@dataclass(frozen=True)
class WorkerConfig:
    worker_id: str
    poll_interval_seconds: float = 5.0
    lease_seconds: int = 120
    heartbeat_interval_seconds: float | None = None
    reclaim_interval_seconds: float = 30.0
    job_types: tuple[str, ...] | None = None
    database_url: str | None = None


def _finalize_interrupted_or_failed_job(
    job: ClaimedJob,
    *,
    worker_id: str,
    exc: Exception | None,
    stop_reason: str | None,
    database_url: str | None = None,
) -> str:
    """
    Verify current database lease state before mutating any job row after an error or
    cancellation. A stale worker whose lease expired/lost or whose document/job was
    deleted NEVER mutates job status.
    """
    if stop_reason in (WORKER_LEASE_LOST_OR_EXPIRED, "heartbeat_deadline_exceeded") or isinstance(
        exc, JobLeaseLostError
    ):
        logger.warning(
            "Skipping status update for job %s (type=%s, stage=%s, worker=%s): lease lost or expired.",
            job.id,
            job.job_type,
            job.stage,
            worker_id,
        )
        return "lease_lost"

    if stop_reason == WORKER_LEASE_DELETED or isinstance(exc, JobDocumentDeletedError):
        logger.warning(
            "Skipping status update for job %s (type=%s, stage=%s, worker=%s): job or document deleted.",
            job.id,
            job.job_type,
            job.stage,
            worker_id,
        )
        return "deleted"

    try:
        lease_info = inspect_lease(job.id, worker_id, database_url=database_url)
    except Exception as inspect_exc:
        logger.warning(
            "Cannot inspect lease after failure for job %s (type=%s, worker=%s, %s); leaving state untouched.",
            job.id,
            job.job_type,
            worker_id,
            type(inspect_exc).__name__,
        )
        return "lease_unverified"

    state = str(lease_info.get("state") or WORKER_LEASE_LOST_OR_EXPIRED)
    if state in (WORKER_LEASE_LOST_OR_EXPIRED, WORKER_LEASE_DELETED):
        logger.warning(
            "Stale worker %s aborted state update for job %s (state=%s).",
            worker_id,
            job.id,
            state,
        )
        return state

    if state == WORKER_LEASE_CANCEL_REQUESTED or stop_reason == WORKER_LEASE_CANCEL_REQUESTED:
        try:
            mark_cancelled(job.id, worker_id, database_url=database_url)
            logger.info("Finalized cancellation for job %s (type=%s, worker=%s).", job.id, job.job_type, worker_id)
            return "cancelled"
        except InvalidJobStateError:
            return "lease_lost"

    if isinstance(exc, ProcessingCancelledError):
        try:
            new_status = fail_or_retry(
                job.id,
                worker_id,
                error_summary="Worker execution interrupted before completion.",
                error_code="WORKER_INTERRUPTED",
                retryable=True,
                backoff_seconds=0,
                database_url=database_url,
            )
            return new_status
        except InvalidJobStateError:
            return "lease_lost"

    assert exc is not None
    classification = classify_worker_error(exc)
    logger.warning(
        "Job %s failed (type=%s, stage=%s, retryable=%s, code=%s): %s",
        job.id,
        job.job_type,
        job.stage,
        classification.retryable,
        classification.error_code,
        classification.error_summary,
    )
    try:
        return fail_or_retry(
            job.id,
            worker_id,
            error_summary=classification.error_summary,
            error_code=classification.error_code,
            retryable=classification.retryable,
            database_url=database_url,
        )
    except InvalidJobStateError:
        return "lease_lost"


def execute_claimed_job(
    job: ClaimedJob,
    *,
    config: WorkerConfig,
    dispatcher: Callable[..., dict[str, object]] = dispatch_job,
    heartbeat_factory: Callable[..., JobLeaseHeartbeat] = JobLeaseHeartbeat,
) -> str:
    """
    Run one claimed job guarded by an active `JobLeaseHeartbeat` context manager.
    Guarantees the heartbeat thread is stopped and joined on every exit path.
    """
    heartbeat = heartbeat_factory(
        job_id=job.id,
        worker_id=config.worker_id,
        lease_seconds=config.lease_seconds,
        heartbeat_interval_seconds=config.heartbeat_interval_seconds,
        database_url=config.database_url,
    )

    caught_exc: Exception | None = None
    handler_completed = False
    try:
        with heartbeat:
            try:
                dispatcher(
                    job,
                    heartbeat=heartbeat,
                    database_url=config.database_url,
                )
                handler_completed = True
            except (InvalidJobStateError, OwnershipViolationError) as state_exc:
                # Verify whether the lease/document was lost right at completion commit.
                caught_exc = state_exc
            except Exception as exc:
                caught_exc = exc
    except HeartbeatShutdownError as hb_err:
        logger.error(
            "Unsafe heartbeat shutdown for job %s (worker=%s, handler_completed=%s): %s",
            job.id,
            config.worker_id,
            handler_completed,
            hb_err,
        )
        if caught_exc is not None:
            raise hb_err from caught_exc
        raise

    if handler_completed:
        return "completed"

    return _finalize_interrupted_or_failed_job(
        job,
        worker_id=config.worker_id,
        exc=caught_exc,
        stop_reason=heartbeat.stop_reason,
        database_url=config.database_url,
    )


def run_once(
    config: WorkerConfig,
    *,
    reclaim: bool = True,
    dispatcher: Callable[..., dict[str, object]] = dispatch_job,
    heartbeat_factory: Callable[..., JobLeaseHeartbeat] = JobLeaseHeartbeat,
) -> str | None:
    """
    Optionally reclaim stale jobs, claim at most one job, and execute it.
    Returns the outcome status string or `None` when the queue was empty.
    """
    if reclaim:
        try:
            reclaimed_count = reclaim_stale(database_url=config.database_url)
            if reclaimed_count > 0:
                logger.info("Reclaimed %s stale processing job(s).", reclaimed_count)
        except Exception as exc:
            logger.warning("Stale-job recovery pass failed (%s).", type(exc).__name__)

    job = claim_next_job(
        config.worker_id,
        job_types=config.job_types,
        lease_seconds=config.lease_seconds,
        database_url=config.database_url,
    )
    if job is None:
        return None

    logger.info(
        "Claimed job %s (type=%s, attempt=%s/%s, worker=%s).",
        job.id,
        job.job_type,
        job.attempt_count,
        job.max_attempts,
        config.worker_id,
    )
    return execute_claimed_job(
        job,
        config=config,
        dispatcher=dispatcher,
        heartbeat_factory=heartbeat_factory,
    )


def run_worker_loop(
    config: WorkerConfig,
    *,
    shutdown_event: threading.Event | None = None,
    once: bool = False,
    max_jobs: int | None = None,
    dispatcher: Callable[..., dict[str, object]] = dispatch_job,
    heartbeat_factory: Callable[..., JobLeaseHeartbeat] = JobLeaseHeartbeat,
) -> int:
    """
    Poll PostgreSQL for queued/retry_scheduled jobs until `once`, `max_jobs`, or
    `shutdown_event` stops the loop. Returns total number of jobs processed.
    """
    stop_event = shutdown_event if shutdown_event is not None else threading.Event()
    processed = 0
    last_reclaim_mono = 0.0

    while not stop_event.is_set():
        now_mono = time.monotonic()
        should_reclaim = (now_mono - last_reclaim_mono) >= max(1.0, config.reclaim_interval_seconds)
        if should_reclaim:
            last_reclaim_mono = now_mono

        outcome = run_once(
            config,
            reclaim=should_reclaim,
            dispatcher=dispatcher,
            heartbeat_factory=heartbeat_factory,
        )

        if outcome is not None:
            processed += 1
            if max_jobs is not None and processed >= max_jobs:
                break
            if once:
                break
            continue

        if once:
            break

        # Interruptible idle wait avoids busy-spinning while waking immediately on shutdown.
        if stop_event.wait(timeout=max(0.05, config.poll_interval_seconds)):
            break

    return processed
