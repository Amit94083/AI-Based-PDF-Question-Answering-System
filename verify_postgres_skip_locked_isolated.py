"""
Isolated Check A: Live PostgreSQL `SELECT ... FOR UPDATE SKIP LOCKED` Concurrency Test.

Verifies the real, unmodified `db.repositories.claim_next_processing_job()` function
against dedicated test database `pdf_ai_assistant_test` using `job_types=("summarize",)`
so any pre-existing `ocr_index` jobs are untouched. Zero production files are modified,
zero migrations are run, and no connection strings or credentials are printed.
"""

from __future__ import annotations

import os
import sys
import threading
import unittest
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import create_engine, delete, func, inspect as sa_inspect, or_, select, text
from sqlalchemy.engine.url import make_url

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import db.config as db_config  # noqa: E402
from db.models import Document, ProcessingJob, User  # noqa: E402
from db.repositories import (  # noqa: E402
    claim_next_processing_job,
    create_document,
    enqueue_processing_job,
)


def _resolve_isolated_test_pg_url() -> str | None:
    """Resolve explicit TEST_POSTGRES_URL only; return None when not configured."""
    raw = (os.getenv("TEST_POSTGRES_URL") or "").strip()
    if not raw:
        return None
    normalized = db_config.normalize_database_url(raw)
    if not normalized.startswith("postgresql"):
        return None
    return normalized


class IsolatedPostgresSkipLockedTests(unittest.TestCase):
    def test_check_a_isolated_real_claim_next_processing_job_skip_locked(self) -> None:
        pg_url = _resolve_isolated_test_pg_url()
        if not pg_url:
            self.skipTest("TEST_POSTGRES_URL not set to PostgreSQL; skipping isolated live Check A.")

        parsed_url = make_url(pg_url)
        if parsed_url.database != "pdf_ai_assistant_test":
            self.skipTest(
                f"Isolated Check A only targets database 'pdf_ai_assistant_test' (got {parsed_url.database!r})."
            )

        db_config.reset_db_engine()
        ro_engine = create_engine(
            pg_url,
            connect_args={
                "connect_timeout": 5,
                "options": "-c default_transaction_read_only=on",
            },
        )
        try:
            with ro_engine.connect() as conn:
                current_db = conn.execute(text("SELECT current_database()")).scalar_one()
                self.assertEqual(current_db, "pdf_ai_assistant_test")

                tables = set(sa_inspect(conn).get_table_names())
                self.assertTrue(
                    {"users", "documents", "processing_jobs"}.issubset(tables),
                    "Required schema tables missing in pdf_ai_assistant_test.",
                )

                other_backends = conn.execute(
                    text(
                        "SELECT pid, state FROM pg_stat_activity "
                        "WHERE datname = current_database() AND pid <> pg_backend_pid()"
                    )
                ).all()
                self.assertEqual(
                    other_backends,
                    [],
                    "Aborting safely: competing PostgreSQL sessions detected on pdf_ai_assistant_test.",
                )

                now = datetime.now(timezone.utc)
                running_cnt = int(
                    conn.execute(
                        select(func.count()).where(ProcessingJob.status == "running")
                    ).scalar_one()
                )
                self.assertEqual(
                    running_cnt,
                    0,
                    "Aborting safely: active 'running' jobs present in pdf_ai_assistant_test.",
                )

                existing_summarize = conn.execute(
                    select(ProcessingJob.id)
                    .where(
                        ProcessingJob.job_type == "summarize",
                        ProcessingJob.status.in_(("queued", "retry_scheduled")),
                        or_(
                            ProcessingJob.next_run_at.is_(None),
                            ProcessingJob.next_run_at <= now,
                        ),
                        ProcessingJob.cancel_requested_at.is_(None),
                        ProcessingJob.attempt_count < ProcessingJob.max_attempts,
                    )
                    .limit(1)
                ).scalar_one_or_none()
                self.assertIsNone(
                    existing_summarize,
                    "Aborting safely: pre-existing eligible 'summarize' job exists.",
                )

                baseline_jobs = [
                    (
                        r.id,
                        r.job_type,
                        r.status,
                        int(r.attempt_count),
                        r.worker_id,
                    )
                    for r in conn.execute(
                        select(
                            ProcessingJob.id,
                            ProcessingJob.job_type,
                            ProcessingJob.status,
                            ProcessingJob.attempt_count,
                            ProcessingJob.worker_id,
                        ).order_by(ProcessingJob.created_at.asc(), ProcessingJob.id.asc())
                    ).all()
                ]
                baseline_users_cnt = int(
                    conn.execute(select(func.count()).select_from(User)).scalar_one()
                )
                baseline_docs_cnt = int(
                    conn.execute(select(func.count()).select_from(Document)).scalar_one()
                )
        finally:
            ro_engine.dispose()

        uid = uuid.uuid4()
        doc_ids = [uuid.uuid4(), uuid.uuid4()]
        job_ids: list[uuid.UUID] = []
        claimed_by_worker: dict[str, uuid.UUID] = {}
        claim_lock = threading.Lock()
        errors: list[tuple[str, BaseException]] = []

        worker_a_locked = threading.Event()
        worker_b_finished = threading.Event()
        session_closed_a = threading.Event()
        session_closed_b = threading.Event()
        t1: threading.Thread | None = None
        t2: threading.Thread | None = None
        cleanup_aborted_reason: str | None = None

        try:
            setup_now = datetime.now(timezone.utc) - timedelta(seconds=2)
            with db_config.get_db_session(pg_url) as session:
                session.add(
                    User(
                        id=uid,
                        email=f"pg-iso-checka-{uid.hex}@example.com",
                        password_hash="isolated-test-hash",
                        full_name="Isolated Check A User",
                        role="user",
                        plan_tier="free",
                        is_active=True,
                        email_verified=True,
                    )
                )
                session.flush()

                for idx, did in enumerate(doc_ids, start=1):
                    create_document(
                        session,
                        user_id=uid,
                        document_id=did,
                        original_filename=f"isolated_check_a_{idx}.pdf",
                        pdf_storage_key=f"tenants/{uid.hex}/{did.hex}/{did.hex}_iso_{idx}.pdf",
                        file_size_bytes=128,
                        sha256_hash=uuid.uuid4().hex * 2,
                        total_pages=2,
                        successful_pages=2,
                        failed_pages=0,
                        total_chunks=2,
                        status="completed",
                    )
                    job = enqueue_processing_job(
                        session,
                        user_id=uid,
                        document_id=did,
                        job_type="summarize",
                        now=setup_now,
                    )
                    job_ids.append(job.id)

            self.assertEqual(len(job_ids), 2)

            def _worker_a() -> None:
                try:
                    with db_config.get_db_session(pg_url) as session_a:
                        claimed = claim_next_processing_job(
                            session_a,
                            worker_id=f"pg-iso-worker-a-{uid.hex[:8]}",
                            job_types=("summarize",),
                            lease_seconds=60,
                        )
                        if claimed is not None:
                            with claim_lock:
                                claimed_by_worker["worker_a"] = claimed.id
                        # Signal Worker B only after Worker A holds the open FOR UPDATE lock
                        worker_a_locked.set()
                        if not worker_b_finished.wait(timeout=5.0):
                            with claim_lock:
                                errors.append(("worker_a", TimeoutError("Timed out waiting for Worker B")))
                except BaseException as exc:
                    worker_a_locked.set()
                    with claim_lock:
                        errors.append(("worker_a", exc))
                finally:
                    session_closed_a.set()

            def _worker_b() -> None:
                try:
                    if not worker_a_locked.wait(timeout=5.0):
                        with claim_lock:
                            errors.append(("worker_b", TimeoutError("Timed out waiting for Worker A lock")))
                        return
                    with db_config.get_db_session(pg_url) as session_b:
                        claimed = claim_next_processing_job(
                            session_b,
                            worker_id=f"pg-iso-worker-b-{uid.hex[:8]}",
                            job_types=("summarize",),
                            lease_seconds=60,
                        )
                        if claimed is not None:
                            with claim_lock:
                                claimed_by_worker["worker_b"] = claimed.id
                except BaseException as exc:
                    with claim_lock:
                        errors.append(("worker_b", exc))
                finally:
                    session_closed_b.set()
                    worker_b_finished.set()

            t1 = threading.Thread(target=_worker_a, daemon=True)
            t2 = threading.Thread(target=_worker_b, daemon=True)
            t1.start()
            t2.start()
            t1.join(timeout=10.0)
            t2.join(timeout=10.0)

            self.assertFalse(t1.is_alive(), "Worker A thread failed to terminate cleanly.")
            self.assertFalse(t2.is_alive(), "Worker B thread failed to terminate cleanly.")
            self.assertTrue(session_closed_a.is_set(), "Worker A session did not close.")
            self.assertTrue(session_closed_b.is_set(), "Worker B session did not close.")
            self.assertEqual(errors, [], f"Worker errors observed: {errors}")

            self.assertIn("worker_a", claimed_by_worker)
            self.assertIn("worker_b", claimed_by_worker)
            claimed_a = claimed_by_worker["worker_a"]
            claimed_b = claimed_by_worker["worker_b"]
            self.assertNotEqual(claimed_a, claimed_b)
            self.assertEqual({claimed_a, claimed_b}, set(job_ids))

            print(f"CHECK_A_CLAIMED_WORKER_A={claimed_a}")
            print(f"CHECK_A_CLAIMED_WORKER_B={claimed_b}")
            print(f"CHECK_A_DISTINCT_CLAIMS={claimed_a != claimed_b}")
        finally:
            if t1 is not None and t1.is_alive():
                t1.join(timeout=5.0)
            if t2 is not None and t2.is_alive():
                t2.join(timeout=5.0)

            safe_to_cleanup = (
                (t1 is None or (not t1.is_alive() and session_closed_a.is_set()))
                and (t2 is None or (not t2.is_alive() and session_closed_b.is_set()))
            )
            if not safe_to_cleanup:
                cleanup_aborted_reason = "Worker thread/session still active; refusing forced delete."
            else:
                with db_config.get_db_session(pg_url) as cleanup_session:
                    if job_ids:
                        cleanup_session.execute(
                            delete(ProcessingJob).where(
                                ProcessingJob.id.in_(job_ids),
                                ProcessingJob.user_id == uid,
                            )
                        )
                    if doc_ids:
                        cleanup_session.execute(
                            delete(Document).where(
                                Document.id.in_(doc_ids),
                                Document.user_id == uid,
                            )
                        )
                    cleanup_session.execute(delete(User).where(User.id == uid))

            db_config.reset_db_engine()

        self.assertIsNone(cleanup_aborted_reason, cleanup_aborted_reason)

        # Post-cleanup read-only baseline & orphan verification
        verify_engine = create_engine(
            pg_url,
            connect_args={
                "connect_timeout": 5,
                "options": "-c default_transaction_read_only=on",
            },
        )
        try:
            with verify_engine.connect() as conn:
                rem_jobs = int(
                    conn.execute(
                        select(func.count()).where(ProcessingJob.id.in_(job_ids))
                    ).scalar_one()
                )
                rem_docs = int(
                    conn.execute(
                        select(func.count()).where(Document.id.in_(doc_ids))
                    ).scalar_one()
                )
                rem_user = int(
                    conn.execute(
                        select(func.count()).where(User.id == uid)
                    ).scalar_one()
                )
                after_jobs = [
                    (
                        r.id,
                        r.job_type,
                        r.status,
                        int(r.attempt_count),
                        r.worker_id,
                    )
                    for r in conn.execute(
                        select(
                            ProcessingJob.id,
                            ProcessingJob.job_type,
                            ProcessingJob.status,
                            ProcessingJob.attempt_count,
                            ProcessingJob.worker_id,
                        ).order_by(ProcessingJob.created_at.asc(), ProcessingJob.id.asc())
                    ).all()
                ]
                after_users_cnt = int(
                    conn.execute(select(func.count()).select_from(User)).scalar_one()
                )
                after_docs_cnt = int(
                    conn.execute(select(func.count()).select_from(Document)).scalar_one()
                )
        finally:
            verify_engine.dispose()

        self.assertEqual(rem_jobs, 0)
        self.assertEqual(rem_docs, 0)
        self.assertEqual(rem_user, 0)
        self.assertEqual(after_jobs, baseline_jobs)
        self.assertEqual(after_users_cnt, baseline_users_cnt)
        self.assertEqual(after_docs_cnt, baseline_docs_cnt)
        print(f"CLEANUP_VERIFIED_REMAINING=(jobs={rem_jobs}, docs={rem_docs}, user={rem_user})")
        print(f"BASELINE_UNCHANGED=True (preexisting_jobs={len(baseline_jobs)}, users={after_users_cnt}, docs={after_docs_cnt})")


if __name__ == "__main__":
    unittest.main(verbosity=2)
