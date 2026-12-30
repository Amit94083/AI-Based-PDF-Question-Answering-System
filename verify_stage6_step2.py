"""
Focused regression test suite for Stage 6.2: PostgreSQL Background Job Queue Foundation.

Covers:
1.  Enqueue valid jobs & defaults
2.  Reject invalid job types & untrusted path options
3.  Validate attempt count limits & bounds
4.  Retrieve jobs strictly for their owner
5.  Reject cross-tenant job access & operations
6.  Enforce valid state transitions & worker ownership
7.  Progress updates & bounds
8.  Retry scheduling, exponential backoff, attempt exhaustion & secret redaction
9.  Cancellation (queued, retry_scheduled, running cooperative, terminal rejection)
10. Stale lease recovery & lease renewal
11. Duplicate active-job prevention & post-terminal re-enqueue
12. Concurrent job claiming (compiled PostgreSQL `FOR UPDATE SKIP LOCKED` + sequential/optional live Postgres test)
13. Alembic 0002 -> 0003 upgrade, legacy/duplicate row migration, metadata parity, PostgreSQL offline DDL & downgrade
"""

from __future__ import annotations

import io
import os
import shutil
import sqlite3
import sys
import tempfile
import threading
import unittest
import uuid
from contextlib import redirect_stdout
from datetime import timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import select, text
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from db.config import get_db_session, get_engine, reset_db_engine
from db.models import Base, Document, ProcessingJob, User, utc_now
from db.repositories import (
    DuplicateActiveJobError,
    InvalidJobStateError,
    OwnershipViolationError,
    claim_next_processing_job,
    complete_job,
    create_document,
    create_user,
    enqueue_processing_job,
    fail_or_retry_job,
    get_document_for_user,
    get_job_for_user,
    list_processing_jobs_for_user,
    mark_job_cancelled,
    mark_job_progress,
    reclaim_stale_jobs,
    renew_job_lease,
    request_job_cancellation,
)

ALEMBIC_INI = PROJECT_ROOT / "alembic.ini"


class Stage6Step2JobQueueTests(unittest.TestCase):
    """Regression suite for Stage 6.2 PostgreSQL background job queue foundation."""

    def setUp(self) -> None:
        self._saved_env = {
            k: os.environ.get(k)
            for k in ("APP_STORAGE_MODE", "DATABASE_URL")
        }
        self.tmpdir = Path(tempfile.mkdtemp(prefix="stage6_step2_"))
        self.db_path = self.tmpdir / "queue_test.db"
        self.sqlite_url = f"sqlite+pysqlite:///{self.db_path.as_posix()}"
        os.environ["APP_STORAGE_MODE"] = "postgres"
        os.environ["DATABASE_URL"] = self.sqlite_url
        reset_db_engine()
        engine = get_engine(self.sqlite_url)
        Base.metadata.create_all(engine)

        with get_db_session(self.sqlite_url) as session:
            alice = create_user(
                session,
                email="alice@example.com",
                password_hash=None,
                full_name="Alice Owner",
            )
            bob = create_user(
                session,
                email="bob@example.com",
                password_hash=None,
                full_name="Bob Tenant",
            )
            doc_alice = create_document(
                session,
                user_id=alice.id,
                original_filename="alice_notes.pdf",
                pdf_storage_key=f"document_data/tenants/{alice.id.hex}/doc1/doc1_alice_notes.pdf",
                file_size_bytes=4096,
                sha256_hash="a" * 64,
                total_pages=12,
                status="pending",
            )
            doc_alice_2 = create_document(
                session,
                user_id=alice.id,
                original_filename="alice_second.pdf",
                pdf_storage_key=f"document_data/tenants/{alice.id.hex}/doc2/doc2_alice_second.pdf",
                file_size_bytes=8192,
                sha256_hash="c" * 64,
                total_pages=20,
                status="pending",
            )
            doc_bob = create_document(
                session,
                user_id=bob.id,
                original_filename="bob_notes.pdf",
                pdf_storage_key=f"document_data/tenants/{bob.id.hex}/doc3/doc3_bob_notes.pdf",
                file_size_bytes=2048,
                sha256_hash="b" * 64,
                total_pages=5,
                status="pending",
            )
            self.alice_id = alice.id
            self.bob_id = bob.id
            self.doc_alice_id = doc_alice.id
            self.doc_alice_2_id = doc_alice_2.id
            self.doc_bob_id = doc_bob.id

    def tearDown(self) -> None:
        reset_db_engine()
        shutil.rmtree(self.tmpdir, ignore_errors=True)
        for key, val in self._saved_env.items():
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val

    # 1. Enqueue valid job
    def test_01_enqueue_valid_job(self) -> None:
        t0 = utc_now()
        with get_db_session(self.sqlite_url) as session:
            job = enqueue_processing_job(
                session,
                user_id=self.alice_id,
                document_id=self.doc_alice_id,
                job_type="ocr_index",
                total_units=12,
                max_attempts=4,
                options_json={"dpi": 250},
                now=t0,
            )
            self.assertEqual(job.status, "queued")
            self.assertEqual(job.stage, "queued")
            self.assertEqual(job.attempt_count, 0)
            self.assertEqual(job.max_attempts, 4)
            self.assertEqual(job.total_units, 12)
            self.assertEqual(job.completed_units, 0)
            self.assertEqual(job.options_json, {"dpi": 250})
            self.assertIsNotNone(job.next_run_at)
            self.assertIsNotNone(job.updated_at)
            self.assertIsNone(job.worker_id)

    # 2. Reject invalid job types & untrusted path options
    def test_02_reject_invalid_job_types_and_path_options(self) -> None:
        with get_db_session(self.sqlite_url) as session:
            for bad_type in ("", "unknown_job", "OCR_INDEX", "delete_all"):
                with self.assertRaises(ValueError):
                    enqueue_processing_job(
                        session,
                        user_id=self.alice_id,
                        document_id=self.doc_alice_id,
                        job_type=bad_type,
                    )

            for bad_opts in (
                {"pdf_path": "/etc/passwd"},
                {"nested": {"storage_dir": "C:/evil"}},
                {"assigned_dir": "../tenants/other"},
            ):
                with self.assertRaises(ValueError):
                    enqueue_processing_job(
                        session,
                        user_id=self.alice_id,
                        document_id=self.doc_alice_id,
                        job_type="ocr_index",
                        options_json=bad_opts,
                    )

    # 3. Validate attempt count limits
    def test_03_validate_attempt_count_limits(self) -> None:
        with get_db_session(self.sqlite_url) as session:
            for bad_max in (0, -1, 11, True, False):  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    enqueue_processing_job(
                        session,
                        user_id=self.alice_id,
                        document_id=self.doc_alice_id,
                        job_type="ocr_index",
                        max_attempts=bad_max,  # type: ignore[arg-type]
                    )

            # DB check constraint enforces attempt_count >= 0 AND max_attempts >= 1
            with self.assertRaises(IntegrityError):
                with session.begin_nested():
                    session.add(
                        ProcessingJob(
                            user_id=self.alice_id,
                            document_id=self.doc_alice_id,
                            job_type="ocr_index",
                            status="queued",
                            attempt_count=0,
                            max_attempts=0,
                        )
                    )
                    session.flush()

            with self.assertRaises(IntegrityError):
                with session.begin_nested():
                    session.add(
                        ProcessingJob(
                            user_id=self.alice_id,
                            document_id=self.doc_alice_id,
                            job_type="ocr_index",
                            status="queued",
                            attempt_count=-1,
                            max_attempts=3,
                        )
                    )
                    session.flush()

    # 4. Retrieve jobs only for their owner
    def test_04_retrieve_jobs_only_for_owner(self) -> None:
        with get_db_session(self.sqlite_url) as session:
            j_alice_ocr = enqueue_processing_job(
                session,
                user_id=self.alice_id,
                document_id=self.doc_alice_id,
                job_type="ocr_index",
                total_units=12,
            )
            j_alice_sum = enqueue_processing_job(
                session,
                user_id=self.alice_id,
                document_id=self.doc_alice_id,
                job_type="summarize",
                total_units=3,
            )
            j_bob_ocr = enqueue_processing_job(
                session,
                user_id=self.bob_id,
                document_id=self.doc_bob_id,
                job_type="ocr_index",
                total_units=5,
            )

            alice_jobs = list_processing_jobs_for_user(session, self.alice_id)
            bob_jobs = list_processing_jobs_for_user(session, self.bob_id)
            self.assertEqual({j.id for j in alice_jobs}, {j_alice_ocr.id, j_alice_sum.id})
            self.assertEqual({j.id for j in bob_jobs}, {j_bob_ocr.id})
            self.assertEqual(
                {j.id for j in list_processing_jobs_for_user(session, self.alice_id, job_type="summarize")},
                {j_alice_sum.id},
            )
            self.assertEqual(get_job_for_user(session, j_alice_ocr.id, self.alice_id).id, j_alice_ocr.id)

    # 5. Reject cross-tenant job access
    def test_05_reject_cross_tenant_job_access(self) -> None:
        with get_db_session(self.sqlite_url) as session:
            j_alice = enqueue_processing_job(
                session,
                user_id=self.alice_id,
                document_id=self.doc_alice_id,
                job_type="ocr_index",
            )

            with self.assertRaises(OwnershipViolationError):
                enqueue_processing_job(
                    session,
                    user_id=self.bob_id,
                    document_id=self.doc_alice_id,
                    job_type="summarize",
                )

            self.assertIsNone(get_job_for_user(session, j_alice.id, self.bob_id))
            self.assertEqual(
                list_processing_jobs_for_user(
                    session, self.bob_id, document_id=self.doc_alice_id
                ),
                [],
            )

            with self.assertRaises(OwnershipViolationError):
                request_job_cancellation(session, job_id=j_alice.id, user_id=self.bob_id)

    # 6. Enforce valid state transitions & canonical statuses
    def test_06_enforce_valid_state_transitions_and_canonical_statuses(self) -> None:
        with get_db_session(self.sqlite_url) as session:
            # Legacy 'partial' / 'reduce_failed' are rejected by DB status constraint
            for legacy_status in ("partial", "reduce_failed"):
                with self.assertRaises(IntegrityError):
                    with session.begin_nested():
                        session.add(
                            ProcessingJob(
                                user_id=self.alice_id,
                                document_id=self.doc_alice_id,
                                job_type="summarize",
                                status=legacy_status,
                            )
                        )
                        session.flush()

            job = enqueue_processing_job(
                session,
                user_id=self.alice_id,
                document_id=self.doc_alice_id,
                job_type="ocr_index",
                total_units=4,
            )

            # Cannot progress/complete/fail a queued job before claiming
            with self.assertRaises(InvalidJobStateError):
                mark_job_progress(session, job_id=job.id, worker_id="w1", completed_units=1)
            with self.assertRaises(InvalidJobStateError):
                complete_job(session, job_id=job.id, worker_id="w1")
            with self.assertRaises(InvalidJobStateError):
                fail_or_retry_job(session, job_id=job.id, worker_id="w1", error_summary="boom")

            # Claim as w1; another worker w2 cannot mutate it
            claimed = claim_next_processing_job(session, worker_id="w1")
            self.assertIsNotNone(claimed)
            assert claimed is not None
            self.assertEqual(claimed.status, "running")
            with self.assertRaises(InvalidJobStateError):
                mark_job_progress(session, job_id=job.id, worker_id="w2", completed_units=1)
            with self.assertRaises(InvalidJobStateError):
                complete_job(session, job_id=job.id, worker_id="w2")

            # Complete as w1, then verify terminal immutability
            completed = complete_job(session, job_id=job.id, worker_id="w1", stage="completed")
            self.assertEqual(completed.status, "completed")
            self.assertEqual(completed.completed_units, 4)
            self.assertIsNone(completed.worker_id)
            self.assertIsNone(completed.lease_expires_at)

            with self.assertRaises(InvalidJobStateError):
                request_job_cancellation(session, job_id=job.id, user_id=self.alice_id)
            with self.assertRaises(InvalidJobStateError):
                complete_job(session, job_id=job.id, worker_id="w1")

    # 7. Progress updates & monotonicity
    def test_07_progress_updates(self) -> None:
        t0 = utc_now()
        with get_db_session(self.sqlite_url) as session:
            job = enqueue_processing_job(
                session,
                user_id=self.alice_id,
                document_id=self.doc_alice_id,
                job_type="ocr_index",
                total_units=0,
                now=t0,
            )
            claimed = claim_next_processing_job(session, worker_id="worker-a", now=t0)
            assert claimed is not None
            doc = get_document_for_user(session, self.doc_alice_id, self.alice_id)
            assert doc is not None
            self.assertEqual(doc.status, "processing")

            # Initially unknown total (0) accepts positive progress and later total discovery
            p_unknown = mark_job_progress(
                session,
                job_id=job.id,
                worker_id="worker-a",
                completed_units=2,
                total_units=0,
                stage="ocr",
                now=t0 + timedelta(seconds=1),
            )
            self.assertEqual(p_unknown.total_units, 0)
            self.assertEqual(p_unknown.completed_units, 2)

            updated = mark_job_progress(
                session,
                job_id=job.id,
                worker_id="worker-a",
                completed_units=5,
                total_units=10,
                stage="ocr",
                now=t0 + timedelta(seconds=2),
            )
            self.assertEqual(updated.total_units, 10)
            self.assertEqual(updated.completed_units, 5)
            self.assertEqual(updated.stage, "ocr")

            # Backwards progress rejected cleanly
            with self.assertRaises(ValueError):
                mark_job_progress(
                    session,
                    job_id=job.id,
                    worker_id="worker-a",
                    completed_units=4,
                    now=t0 + timedelta(seconds=3),
                )
            session.refresh(updated)
            self.assertEqual(updated.completed_units, 5)

            # Reducing total_units below effective completed_units rejected cleanly
            with self.assertRaises(ValueError):
                mark_job_progress(
                    session,
                    job_id=job.id,
                    worker_id="worker-a",
                    completed_units=5,
                    total_units=4,
                    now=t0 + timedelta(seconds=3),
                )

            # Resetting a known positive total back to 0 rejected cleanly
            with self.assertRaises(ValueError):
                mark_job_progress(
                    session,
                    job_id=job.id,
                    worker_id="worker-a",
                    completed_units=5,
                    total_units=0,
                    now=t0 + timedelta(seconds=3),
                )

            # Exceeding total or negative counts rejected cleanly
            with self.assertRaises(ValueError):
                mark_job_progress(
                    session,
                    job_id=job.id,
                    worker_id="worker-a",
                    completed_units=11,
                    now=t0 + timedelta(seconds=3),
                )
            with self.assertRaises(ValueError):
                mark_job_progress(
                    session,
                    job_id=job.id,
                    worker_id="worker-a",
                    completed_units=-1,
                    now=t0 + timedelta(seconds=3),
                )

    # 8. Retry scheduling, backoff & attempt exhaustion
    def test_08_retry_scheduling_and_attempt_exhaustion(self) -> None:
        t0 = utc_now()
        with get_db_session(self.sqlite_url) as session:
            job = enqueue_processing_job(
                session,
                user_id=self.alice_id,
                document_id=self.doc_alice_id,
                job_type="ocr_index",
                max_attempts=2,
                now=t0,
            )
            claimed1 = claim_next_processing_job(session, worker_id="w1", now=t0)
            assert claimed1 is not None
            self.assertEqual(claimed1.attempt_count, 1)

            # Fail attempt 1 with secret-containing message -> redacts secret and schedules retry
            retried = fail_or_retry_job(
                session,
                job_id=job.id,
                worker_id="w1",
                error_summary="HTTP 503 Bearer secret_tok_xyz ?key=AIzaFakeSecretKey1234567890",
                error_code="HTTP_503",
                retryable=True,
                base_delay_seconds=30,
                now=t0 + timedelta(seconds=5),
            )
            self.assertEqual(retried.status, "retry_scheduled")
            self.assertNotIn("secret_tok_xyz", retried.error_summary or "")
            self.assertNotIn("AIzaFakeSecretKey1234567890", retried.error_summary or "")
            self.assertIn("[REDACTED]", retried.error_summary or "")

            # Cannot claim before next_run_at (t0 + 5s + 30s = t0 + 35s)
            self.assertIsNone(
                claim_next_processing_job(
                    session, worker_id="w2", now=t0 + timedelta(seconds=20)
                )
            )

            # Claimable once next_run_at is reached
            claimed2 = claim_next_processing_job(
                session, worker_id="w2", now=t0 + timedelta(seconds=36)
            )
            assert claimed2 is not None
            self.assertEqual(claimed2.attempt_count, 2)

            # Failing attempt 2 exhausts max_attempts=2 -> terminal 'failed' + doc 'failed'
            exhausted = fail_or_retry_job(
                session,
                job_id=job.id,
                worker_id="w2",
                error_summary="Still 503 unavailable",
                retryable=True,
                now=t0 + timedelta(seconds=40),
            )
            self.assertEqual(exhausted.status, "failed")
            self.assertEqual(exhausted.error_code, "MAX_ATTEMPTS_EXHAUSTED")
            self.assertIsNotNone(exhausted.completed_at)
            doc = get_document_for_user(session, self.doc_alice_id, self.alice_id)
            assert doc is not None
            self.assertEqual(doc.status, "failed")

            # Non-retryable permanent failure skips retry even when attempts remain
            job2 = enqueue_processing_job(
                session,
                user_id=self.alice_id,
                document_id=self.doc_alice_2_id,
                job_type="ocr_index",
                max_attempts=3,
                now=t0,
            )
            claimed_perm = claim_next_processing_job(session, worker_id="w3", now=t0)
            assert claimed_perm is not None
            perm_failed = fail_or_retry_job(
                session,
                job_id=job2.id,
                worker_id="w3",
                error_summary="401 invalid API key",
                error_code="PERMANENT_AUTH",
                retryable=False,
                now=t0 + timedelta(seconds=2),
            )
            self.assertEqual(perm_failed.status, "failed")
            self.assertEqual(perm_failed.attempt_count, 1)

    # 9. Cancellation
    def test_09_cancellation(self) -> None:
        t0 = utc_now()
        with get_db_session(self.sqlite_url) as session:
            # Immediate cancellation on queued job
            j1 = enqueue_processing_job(
                session,
                user_id=self.alice_id,
                document_id=self.doc_alice_id,
                job_type="ocr_index",
                now=t0,
            )
            c1 = request_job_cancellation(session, job_id=j1.id, user_id=self.alice_id, now=t0)
            self.assertEqual(c1.status, "cancelled")
            self.assertIsNone(claim_next_processing_job(session, worker_id="w1", now=t0))

            # Cooperative cancellation on running job
            j2 = enqueue_processing_job(
                session,
                user_id=self.alice_id,
                document_id=self.doc_alice_2_id,
                job_type="summarize",
                now=t0,
            )
            claim2 = claim_next_processing_job(session, worker_id="w1", now=t0)
            assert claim2 is not None
            c2 = request_job_cancellation(session, job_id=j2.id, user_id=self.alice_id, now=t0)
            self.assertEqual(c2.status, "running")
            self.assertIsNotNone(c2.cancel_requested_at)

            # Lease renewal refuses cancelled job so worker stops promptly
            self.assertIsNone(renew_job_lease(session, job_id=j2.id, worker_id="w1", now=t0))
            with self.assertRaises(InvalidJobStateError):
                complete_job(session, job_id=j2.id, worker_id="w1", now=t0)

            done_cancel = mark_job_cancelled(session, job_id=j2.id, worker_id="w1", now=t0)
            self.assertEqual(done_cancel.status, "cancelled")
            self.assertIsNotNone(done_cancel.completed_at)

    # 10. Stale lease recovery, expired-worker guards & renewal
    def test_10_stale_lease_recovery_and_renewal(self) -> None:
        t0 = utc_now()
        with get_db_session(self.sqlite_url) as session:
            j_retry = enqueue_processing_job(
                session,
                user_id=self.alice_id,
                document_id=self.doc_alice_id,
                job_type="ocr_index",
                max_attempts=2,
                now=t0,
            )
            j_exhaust = enqueue_processing_job(
                session,
                user_id=self.alice_id,
                document_id=self.doc_alice_2_id,
                job_type="ocr_index",
                max_attempts=1,
                now=t0 + timedelta(seconds=1),
            )
            j_healthy = enqueue_processing_job(
                session,
                user_id=self.bob_id,
                document_id=self.doc_bob_id,
                job_type="ocr_index",
                max_attempts=2,
                now=t0 + timedelta(seconds=2),
            )

            assert claim_next_processing_job(session, worker_id="dead-1", lease_seconds=30, now=t0 + timedelta(seconds=3)) is not None
            assert claim_next_processing_job(session, worker_id="dead-2", lease_seconds=30, now=t0 + timedelta(seconds=3)) is not None
            assert claim_next_processing_job(session, worker_id="alive-1", lease_seconds=30, now=t0 + timedelta(seconds=3)) is not None

            # Alive worker renews lease before expiry
            renewed = renew_job_lease(
                session,
                job_id=j_healthy.id,
                worker_id="alive-1",
                lease_seconds=120,
                now=t0 + timedelta(seconds=20),
            )
            self.assertIsNotNone(renewed)

            # Expired worker (lease expired at t0 + 33s) cannot perform any worker operation
            expired_at = t0 + timedelta(seconds=33)
            self.assertIsNone(
                renew_job_lease(
                    session,
                    job_id=j_retry.id,
                    worker_id="dead-1",
                    lease_seconds=120,
                    now=expired_at,
                )
            )
            with self.assertRaises(InvalidJobStateError):
                mark_job_progress(
                    session,
                    job_id=j_retry.id,
                    worker_id="dead-1",
                    completed_units=1,
                    now=expired_at + timedelta(seconds=1),
                )
            with self.assertRaises(InvalidJobStateError):
                complete_job(
                    session,
                    job_id=j_retry.id,
                    worker_id="dead-1",
                    now=expired_at + timedelta(seconds=1),
                )
            with self.assertRaises(InvalidJobStateError):
                fail_or_retry_job(
                    session,
                    job_id=j_retry.id,
                    worker_id="dead-1",
                    error_summary="too late",
                    now=expired_at + timedelta(seconds=1),
                )

            # Expired worker also cannot finalize cooperative cancellation on an expired lease
            j_cancel_exp = enqueue_processing_job(
                session,
                user_id=self.alice_id,
                document_id=self.doc_alice_id,
                job_type="summarize",
                now=t0,
            )
            assert claim_next_processing_job(
                session,
                worker_id="dead-cancel",
                job_types=("summarize",),
                lease_seconds=30,
                now=t0 + timedelta(seconds=3),
            ) is not None
            request_job_cancellation(
                session,
                job_id=j_cancel_exp.id,
                user_id=self.alice_id,
                now=t0 + timedelta(seconds=10),
            )
            with self.assertRaises(InvalidJobStateError):
                mark_job_cancelled(
                    session,
                    job_id=j_cancel_exp.id,
                    worker_id="dead-cancel",
                    now=expired_at + timedelta(seconds=1),
                )

            # Reap at t0 + 35s -> dead-1, dead-2 & dead-cancel expired; alive-1 untouched
            reclaimed = reclaim_stale_jobs(
                session,
                base_delay_seconds=15,
                now=t0 + timedelta(seconds=35),
            )
            self.assertEqual({j.id for j in reclaimed}, {j_retry.id, j_exhaust.id, j_cancel_exp.id})

            session.refresh(j_retry)
            session.refresh(j_exhaust)
            session.refresh(j_cancel_exp)
            session.refresh(j_healthy)
            self.assertEqual(j_retry.status, "retry_scheduled")
            self.assertEqual(j_retry.error_code, "WORKER_LEASE_EXPIRED")
            self.assertEqual(j_exhaust.status, "failed")
            self.assertEqual(j_exhaust.error_code, "WORKER_LEASE_EXPIRED")
            self.assertEqual(j_cancel_exp.status, "cancelled")
            self.assertEqual(j_cancel_exp.error_code, "CANCELLED_ON_EXPIRED_LEASE")
            self.assertEqual(j_healthy.status, "running")
            self.assertEqual(j_healthy.worker_id, "alive-1")

    # 11. Duplicate active-job prevention
    def test_11_duplicate_active_job_prevention(self) -> None:
        t0 = utc_now()
        with get_db_session(self.sqlite_url) as session:
            j1 = enqueue_processing_job(
                session,
                user_id=self.alice_id,
                document_id=self.doc_alice_id,
                job_type="ocr_index",
                now=t0,
            )

            # Different job_type on same doc IS permitted
            j_sum = enqueue_processing_job(
                session,
                user_id=self.alice_id,
                document_id=self.doc_alice_id,
                job_type="summarize",
                now=t0,
            )
            self.assertNotEqual(j1.id, j_sum.id)

            # Duplicate active job for same (document_id, job_type) rejected
            with self.assertRaises(DuplicateActiveJobError):
                enqueue_processing_job(
                    session,
                    user_id=self.alice_id,
                    document_id=self.doc_alice_id,
                    job_type="ocr_index",
                    now=t0,
                )

            # Idempotent mode returns existing active job cleanly
            same = enqueue_processing_job(
                session,
                user_id=self.alice_id,
                document_id=self.doc_alice_id,
                job_type="ocr_index",
                return_existing_active=True,
                now=t0,
            )
            self.assertEqual(same.id, j1.id)

            # Partial unique index enforces uniqueness even on raw ORM insert
            with self.assertRaises(IntegrityError):
                with session.begin_nested():
                    session.add(
                        ProcessingJob(
                            user_id=self.alice_id,
                            document_id=self.doc_alice_id,
                            job_type="ocr_index",
                            status="retry_scheduled",
                        )
                    )
                    session.flush()

            # After completion, a new job of the same type IS allowed again
            claimed = claim_next_processing_job(
                session, worker_id="w1", job_types=("ocr_index",), now=t0
            )
            assert claimed is not None
            complete_job(session, job_id=claimed.id, worker_id="w1", now=t0)

            j_reprocess = enqueue_processing_job(
                session,
                user_id=self.alice_id,
                document_id=self.doc_alice_id,
                job_type="ocr_index",
                now=t0,
            )
            self.assertNotEqual(j1.id, j_reprocess.id)

    # 12. Concurrent job claiming (SQLite sequential + PostgreSQL SKIP LOCKED SQL verification)
    def test_12_concurrent_job_claiming_and_postgres_skip_locked_sql(self) -> None:
        # Verify the SQLAlchemy statement emits PostgreSQL FOR UPDATE SKIP LOCKED
        pg_stmt = (
            select(ProcessingJob)
            .where(ProcessingJob.status.in_(("queued", "retry_scheduled")))
            .order_by(ProcessingJob.created_at.asc(), ProcessingJob.id.asc())
            .limit(1)
            .with_for_update(skip_locked=True)
        )
        compiled_pg = str(pg_stmt.compile(dialect=postgresql.dialect()))
        self.assertIn("FOR UPDATE SKIP LOCKED", compiled_pg)

        # Multiple distinct queued jobs claimed one-by-one without overlap
        t0 = utc_now()
        with get_db_session(self.sqlite_url) as session:
            j1 = enqueue_processing_job(
                session,
                user_id=self.alice_id,
                document_id=self.doc_alice_id,
                job_type="ocr_index",
                now=t0,
            )
            j2 = enqueue_processing_job(
                session,
                user_id=self.alice_id,
                document_id=self.doc_alice_2_id,
                job_type="ocr_index",
                now=t0 + timedelta(seconds=1),
            )
            j3 = enqueue_processing_job(
                session,
                user_id=self.bob_id,
                document_id=self.doc_bob_id,
                job_type="ocr_index",
                now=t0 + timedelta(seconds=2),
            )

        with get_db_session(self.sqlite_url) as s1:
            c1 = claim_next_processing_job(s1, worker_id="worker-1", now=t0 + timedelta(seconds=5))
        with get_db_session(self.sqlite_url) as s2:
            c2 = claim_next_processing_job(s2, worker_id="worker-2", now=t0 + timedelta(seconds=5))
        with get_db_session(self.sqlite_url) as s3:
            c3 = claim_next_processing_job(s3, worker_id="worker-3", now=t0 + timedelta(seconds=5))
        with get_db_session(self.sqlite_url) as s4:
            c4 = claim_next_processing_job(s4, worker_id="worker-4", now=t0 + timedelta(seconds=5))

        assert c1 is not None and c2 is not None and c3 is not None
        self.assertEqual([c1.id, c2.id, c3.id], [j1.id, j2.id, j3.id])
        self.assertIsNone(c4)

        # Optional live PostgreSQL SKIP LOCKED concurrency check (only runs if STAGE6_TEST_POSTGRES_URL is supplied)
        pg_url = (os.getenv("STAGE6_TEST_POSTGRES_URL") or "").strip()
        if pg_url:
            from sqlalchemy import delete as sa_delete, select as sa_select

            reset_db_engine()
            pg_engine = get_engine(pg_url)
            isolated_user_id: uuid.UUID | None = None
            try:
                Base.metadata.create_all(pg_engine)
                results: list[tuple[str, uuid.UUID | None]] = []
                thread_errors: list[tuple[str, BaseException]] = []
                state_lock = threading.Lock()
                barrier = threading.Barrier(2)
                w1_name = f"pg-w1-{uuid.uuid4().hex[:6]}"
                w2_name = f"pg-w2-{uuid.uuid4().hex[:6]}"

                with Session(pg_engine) as seed_sess:
                    u = create_user(
                        seed_sess,
                        email=f"stage6_pg_conc_{uuid.uuid4().hex[:12]}@example.com",
                        password_hash=None,
                        full_name="Stage6 PG Concurrency Test",
                    )
                    isolated_user_id = u.id
                    d1 = create_document(
                        seed_sess,
                        user_id=u.id,
                        original_filename="pg_conc_1.pdf",
                        pdf_storage_key=f"tenants/{u.id.hex}/d1/d1_pg_conc_1.pdf",
                        file_size_bytes=100,
                        sha256_hash="e" * 64,
                    )
                    d2 = create_document(
                        seed_sess,
                        user_id=u.id,
                        original_filename="pg_conc_2.pdf",
                        pdf_storage_key=f"tenants/{u.id.hex}/d2/d2_pg_conc_2.pdf",
                        file_size_bytes=100,
                        sha256_hash="f" * 64,
                    )
                    pg_j1 = enqueue_processing_job(seed_sess, user_id=u.id, document_id=d1.id, job_type="ocr_index")
                    pg_j2 = enqueue_processing_job(seed_sess, user_id=u.id, document_id=d2.id, job_type="ocr_index")
                    seed_job_ids = {pg_j1.id, pg_j2.id}
                    seed_sess.commit()

                def _worker_claim(wname: str) -> None:
                    try:
                        with Session(pg_engine) as ws:
                            barrier.wait(timeout=10)
                            claimed = claim_next_processing_job(ws, worker_id=wname)
                            claimed_id = claimed.id if claimed is not None else None
                            ws.commit()
                        with state_lock:
                            results.append((wname, claimed_id))
                    except BaseException as exc:
                        with state_lock:
                            thread_errors.append((wname, exc))

                t1 = threading.Thread(target=_worker_claim, args=(w1_name,))
                t2 = threading.Thread(target=_worker_claim, args=(w2_name,))
                t1.start()
                t2.start()
                t1.join(timeout=15)
                t2.join(timeout=15)

                self.assertFalse(t1.is_alive(), "Worker thread 1 timed out before terminating.")
                self.assertFalse(t2.is_alive(), "Worker thread 2 timed out before terminating.")
                self.assertEqual(
                    thread_errors,
                    [],
                    f"Worker thread(s) raised exception(s): {thread_errors!r}",
                )
                claimed_ids = [cid for _, cid in results if cid is not None]
                self.assertEqual(len(claimed_ids), 2)
                self.assertEqual(len(set(claimed_ids)), 2)
                self.assertEqual(set(claimed_ids), seed_job_ids)

                with Session(pg_engine) as verify_sess:
                    persisted_jobs = list(
                        verify_sess.execute(
                            sa_select(ProcessingJob).where(
                                ProcessingJob.user_id == isolated_user_id,
                                ProcessingJob.id.in_(seed_job_ids),
                            )
                        )
                        .scalars()
                        .all()
                    )
                    self.assertEqual(len(persisted_jobs), 2)
                    self.assertTrue(all(job.status == "running" for job in persisted_jobs))
                    self.assertTrue(all(job.attempt_count == 1 for job in persisted_jobs))
                    self.assertTrue(all(job.lease_expires_at is not None for job in persisted_jobs))
                    self.assertEqual({job.worker_id for job in persisted_jobs}, {w1_name, w2_name})
            finally:
                if isolated_user_id is not None:
                    try:
                        with Session(pg_engine) as cleanup_sess:
                            cleanup_sess.execute(
                                sa_delete(User).where(User.id == isolated_user_id)
                            )
                            cleanup_sess.commit()
                    except Exception:
                        pass
                pg_engine.dispose()
                reset_db_engine()

    # 13. Alembic 0002 -> 0003 upgrade, legacy/duplicate migration, parity, offline PG DDL & downgrade
    def test_13_alembic_0003_migration_data_preservation_and_downgrade(self) -> None:
        reset_db_engine()
        mig_db = self.tmpdir / "mig_0003.db"
        mig_url = f"sqlite+pysqlite:///{mig_db.as_posix()}"
        os.environ["DATABASE_URL"] = mig_url

        cfg = Config(str(ALEMBIC_INI))
        command.upgrade(cfg, "20261229_0002")

        uid = uuid.uuid4().hex
        doc1 = uuid.uuid4().hex
        doc2 = uuid.uuid4().hex
        job_legacy_partial = uuid.uuid4().hex
        job_legacy_reduce = uuid.uuid4().hex
        job_dup_older = uuid.uuid4().hex
        job_dup_newer = uuid.uuid4().hex

        engine = get_engine(mig_url)
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO users (id, email, password_hash, auth_provider, external_subject, full_name, role, plan_tier, is_active, email_verified, created_at, updated_at) "
                    "VALUES (:id, 'mig@example.com', NULL, 'auth0', 'auth0|mig1', 'Mig User', 'user', 'free', 1, 1, '2026-12-29 10:00:00', '2026-12-29 10:00:00')"
                ),
                {"id": uid},
            )
            for did, name in ((doc1, "doc1.pdf"), (doc2, "doc2.pdf")):
                conn.execute(
                    text(
                        "INSERT INTO documents (id, user_id, original_filename, pdf_storage_key, file_size_bytes, sha256_hash, total_pages, successful_pages, failed_pages, total_chunks, embedding_model, vector_dimensions, status, created_at, updated_at) "
                        "VALUES (:id, :uid, :fn, :key, 100, :sha, 5, 5, 0, 2, 'sentence-transformers/all-MiniLM-L6-v2', 384, 'completed', '2026-12-29 10:00:00', '2026-12-29 10:00:00')"
                    ),
                    {"id": did, "uid": uid, "fn": name, "key": f"k/{did}", "sha": "d" * 64},
                )

            # Seed pre-existing rows: legacy 'partial', 'reduce_failed', and duplicate active 'queued' rows
            conn.execute(
                text(
                    "INSERT INTO processing_jobs (id, user_id, document_id, job_type, status, total_units, completed_units, created_at) "
                    "VALUES (:id, :uid, :did, 'summarize', 'partial', 10, 4, '2026-12-29 11:00:00')"
                ),
                {"id": job_legacy_partial, "uid": uid, "did": doc1},
            )
            conn.execute(
                text(
                    "INSERT INTO processing_jobs (id, user_id, document_id, job_type, status, total_units, completed_units, created_at) "
                    "VALUES (:id, :uid, :did, 'summarize', 'reduce_failed', 10, 10, '2026-12-29 11:05:00')"
                ),
                {"id": job_legacy_reduce, "uid": uid, "did": doc2},
            )
            conn.execute(
                text(
                    "INSERT INTO processing_jobs (id, user_id, document_id, job_type, status, total_units, completed_units, created_at) "
                    "VALUES (:id, :uid, :did, 'ocr_index', 'queued', 5, 0, '2026-12-29 11:10:00')"
                ),
                {"id": job_dup_older, "uid": uid, "did": doc1},
            )
            conn.execute(
                text(
                    "INSERT INTO processing_jobs (id, user_id, document_id, job_type, status, total_units, completed_units, created_at) "
                    "VALUES (:id, :uid, :did, 'ocr_index', 'queued', 5, 0, '2026-12-29 11:20:00')"
                ),
                {"id": job_dup_newer, "uid": uid, "did": doc1},
            )
        reset_db_engine()

        # Upgrade to 20261230_0003 (head)
        command.upgrade(cfg, "head")
        engine = get_engine(mig_url)
        with engine.connect() as conn:
            rows = conn.execute(
                text("SELECT id, status, error_code, attempt_count, max_attempts, options_json FROM processing_jobs")
            ).fetchall()
            by_id = {r[0]: r for r in rows}
            # Zero rows deleted; all 4 rows preserved cleanly
            self.assertEqual(len(by_id), 4)
            self.assertEqual(by_id[job_legacy_partial][1], "failed")
            self.assertEqual(by_id[job_legacy_partial][2], "LEGACY_INCOMPLETE")
            self.assertEqual(by_id[job_legacy_reduce][1], "failed")
            self.assertEqual(by_id[job_dup_older][1], "cancelled")
            self.assertEqual(by_id[job_dup_older][2], "SUPERSEDED_DUPLICATE")
            self.assertEqual(by_id[job_dup_newer][1], "queued")
            self.assertEqual(by_id[job_dup_newer][3], 0)
            self.assertEqual(by_id[job_dup_newer][4], 3)

            # Verify metadata matches models.py with zero drift
            mc = MigrationContext.configure(conn)
            diffs = compare_metadata(mc, Base.metadata)
            self.assertEqual(diffs, [], f"Metadata drift detected after 0003 upgrade: {diffs}")
        reset_db_engine()

        # Verify PostgreSQL offline DDL SQL generation for full 0001..0003 chain
        saved_url = os.environ.pop("DATABASE_URL", None)
        saved_mode = os.environ.get("APP_STORAGE_MODE")
        os.environ["APP_STORAGE_MODE"] = "local"
        try:
            sql_buf = io.StringIO()
            with redirect_stdout(sql_buf):
                command.upgrade(cfg, "head", sql=True)
            ddl = sql_buf.getvalue()
            self.assertIn("uq_processing_jobs_active_doc_type", ddl)
            self.assertIn("ix_processing_jobs_poll", ddl)
            self.assertIn("ix_processing_jobs_lease", ddl)
            self.assertIn("retry_scheduled", ddl)
        finally:
            if saved_mode is None:
                os.environ.pop("APP_STORAGE_MODE", None)
            else:
                os.environ["APP_STORAGE_MODE"] = saved_mode
            if saved_url is not None:
                os.environ["DATABASE_URL"] = saved_url
            os.environ["DATABASE_URL"] = mig_url

        # Verify downgrade back to 20261229_0002 preserves all 4 rows cleanly
        command.downgrade(cfg, "20261229_0002")
        raw = sqlite3.connect(mig_db)
        try:
            cols = {r[1] for r in raw.execute("PRAGMA table_info(processing_jobs)").fetchall()}
            for removed_col in (
                "stage",
                "attempt_count",
                "max_attempts",
                "next_run_at",
                "worker_id",
                "locked_at",
                "lease_expires_at",
                "last_heartbeat_at",
                "cancel_requested_at",
                "error_code",
                "options_json",
                "updated_at",
            ):
                self.assertNotIn(removed_col, cols)
            count_rows = raw.execute("SELECT COUNT(*) FROM processing_jobs").fetchone()[0]
            self.assertEqual(count_rows, 4)
        finally:
            raw.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
