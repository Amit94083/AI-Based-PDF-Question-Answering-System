"""
Standalone PostgreSQL background worker package (`jobs`).

Strictly decoupled from Streamlit and UI modules so the worker process runs
independently from the web server.
"""

from __future__ import annotations

from jobs.handlers import (
    IncompleteSummaryError,
    JOB_HANDLERS,
    UnknownJobTypeError,
    UnresolvedOCRPagesError,
    classify_worker_error,
    dispatch_job,
    handle_ocr_index_job,
    handle_summarize_job,
    resolve_worker_document_paths,
)
from jobs.queue import (
    ClaimedJob,
    DocumentSnapshot,
    JobDocumentDeletedError,
    JobLeaseHeartbeat,
    JobLeaseLostError,
    claim_next_job,
    complete_ocr_index_job,
    complete_summarization_job,
    fail_or_retry,
    inspect_lease,
    load_owned_document_snapshot,
    mark_cancelled,
    reclaim_stale,
    renew_lease,
    report_progress,
)
from jobs.runner import (
    WorkerConfig,
    execute_claimed_job,
    run_once,
    run_worker_loop,
)

__all__ = [
    "ClaimedJob",
    "DocumentSnapshot",
    "IncompleteSummaryError",
    "JOB_HANDLERS",
    "JobDocumentDeletedError",
    "JobLeaseHeartbeat",
    "JobLeaseLostError",
    "UnknownJobTypeError",
    "UnresolvedOCRPagesError",
    "WorkerConfig",
    "claim_next_job",
    "classify_worker_error",
    "complete_ocr_index_job",
    "complete_summarization_job",
    "dispatch_job",
    "execute_claimed_job",
    "fail_or_retry",
    "handle_ocr_index_job",
    "handle_summarize_job",
    "inspect_lease",
    "load_owned_document_snapshot",
    "mark_cancelled",
    "reclaim_stale",
    "renew_lease",
    "report_progress",
    "resolve_worker_document_paths",
    "run_once",
    "run_worker_loop",
]
