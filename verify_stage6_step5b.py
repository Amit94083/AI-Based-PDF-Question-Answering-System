"""
Stage 6.5B Verification Suite: Queue Service Layer (`ui/queue_service.py`).

Tests:
- Local mode isolation (no DB calls; clean empty reads and QueueModeError on mutations).
- Decoupling from worker internals (zero imports of `worker` or `jobs.*`).
- Server-verified Auth0/PostgreSQL identity enforcement and mismatched user_id rejection.
- Cross-tenant ownership isolation on enqueue, get, list, cancel, and retry.
- Single-active-job idempotency and DuplicateActiveJobError enforcement.
- Summarization guard requiring completed OCR/index state.
- Cancellation of queued vs running jobs and bulk active-job cancellation per document.
- Retry validation and option sanitization (`force_refresh` only).
- Plain-dict serialization (no raw ORM leakage, no worker_id/paths, secret redaction).
- Clean short-lived DB session closing.
"""

from __future__ import annotations

import ast
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from sqlalchemy import event
import db.config as db_config
from auth.service import AuthenticatedUser, UnauthenticatedError
from db.models import Base, ProcessingJob, User
from db.repositories import (
    DuplicateActiveJobError,
    InvalidJobStateError,
    OwnershipViolationError,
    claim_next_processing_job,
    create_document,
)
from ui import services as ui_services
from ui import queue_service

PROJECT_ROOT = Path(__file__).resolve().parent


class Stage6Step5BQueueServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix="stage6_5b_"))
        self._db_file = self._tmp / "queue_service_test.db"
        self._db_url = f"sqlite:///{self._db_file.as_posix()}"
        db_config.reset_db_engine()
        engine = db_config.get_engine(self._db_url)
        Base.metadata.create_all(engine)

        self.uid1 = uuid.uuid4()
        self.uid2 = uuid.uuid4()
        self.doc1_id = uuid.uuid4()
        self.doc2_id = uuid.uuid4()

        with db_config.get_db_session(self._db_url) as session:
            session.add(
                User(
                    id=self.uid1,
                    email="u1@example.com",
                    password_hash="h1",
                    full_name="User One",
                    role="user",
                    plan_tier="free",
                    is_active=True,
                    email_verified=True,
                )
            )
            session.add(
                User(
                    id=self.uid2,
                    email="u2@example.com",
                    password_hash="h2",
                    full_name="User Two",
                    role="user",
                    plan_tier="free",
                    is_active=True,
                    email_verified=True,
                )
            )
            session.flush()
            create_document(
                session,
                user_id=self.uid1,
                document_id=self.doc1_id,
                original_filename="real_analysis.pdf",
                pdf_storage_key=f"tenants/{self.uid1.hex}/{self.doc1_id.hex}/{self.doc1_id.hex}_real_analysis.pdf",
                file_size_bytes=1024,
                sha256_hash="a" * 64,
                total_pages=12,
                status="pending",
            )
            create_document(
                session,
                user_id=self.uid2,
                document_id=self.doc2_id,
                original_filename="other_tenant.pdf",
                pdf_storage_key=f"tenants/{self.uid2.hex}/{self.doc2_id.hex}/{self.doc2_id.hex}_other_tenant.pdf",
                file_size_bytes=2048,
                sha256_hash="b" * 64,
                total_pages=8,
                status="completed",
            )

        self._active_auth_uid = self.uid1

    def tearDown(self) -> None:
        db_config.reset_db_engine()
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _auth_user(self, uid: uuid.UUID) -> AuthenticatedUser:
        return AuthenticatedUser(
            id=uid,
            email=f"{uid.hex[:8]}@example.com",
            full_name="Test User",
            role="user",
            plan_tier="free",
            auth_provider="auth0",
            external_subject=f"auth0|{uid.hex}",
            is_active=True,
            email_verified=True,
        )

    def _pg_patches(self):
        return (
            mock.patch.dict(
                os.environ,
                {"APP_STORAGE_MODE": "postgres", "DATABASE_URL": self._db_url},
                clear=False,
            ),
            mock.patch(
                "auth.service.require_authenticated_user",
                side_effect=lambda: self._auth_user(self._active_auth_uid),
            ),
        )

    def test_01_local_mode_isolation_and_zero_worker_imports(self) -> None:
        src = (PROJECT_ROOT / "ui" / "queue_service.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    self.assertNotIn(top, ("worker", "jobs"))
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                self.assertNotIn(top, ("worker", "jobs"))

        probe = (
            "import sys, ui.queue_service; "
            "bad = [m for m in sys.modules if m == 'worker' or m == 'jobs' or m.startswith('jobs.')]; "
            "assert not bad, f'Worker modules imported: {bad}'; "
            "print('DECOUPLED_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
        self.assertIn("DECOUPLED_OK", proc.stdout)

        with (
            mock.patch.dict(os.environ, {"APP_STORAGE_MODE": "local", "DATABASE_URL": ""}, clear=False),
            mock.patch("db.config.get_session_factory", side_effect=AssertionError("DB must not initialize in local mode")),
        ):
            self.assertEqual(queue_service.list_document_jobs(), [])
            self.assertIsNone(queue_service.get_job_status(uuid.uuid4().hex))
            self.assertIsNone(queue_service.get_active_job_for_document(uuid.uuid4().hex))
            self.assertIsNone(queue_service.get_latest_job_for_document(uuid.uuid4().hex))
            self.assertEqual(queue_service.cancel_active_jobs_for_document(uuid.uuid4().hex), [])
            self.assertEqual(queue_service.list_user_documents_with_status(), [])
            overview = queue_service.get_queue_overview_for_user()
            self.assertFalse(overview["enabled"])
            self.assertFalse(overview["has_active"])

            with self.assertRaises(queue_service.QueueModeError):
                queue_service.enqueue_ocr_job(self.doc1_id.hex)
            with self.assertRaises(queue_service.QueueModeError):
                queue_service.enqueue_summary_job(self.doc1_id.hex)
            with self.assertRaises(queue_service.QueueModeError):
                queue_service.cancel_job(uuid.uuid4().hex)
            with self.assertRaises(queue_service.QueueModeError):
                queue_service.retry_job(uuid.uuid4().hex)

    def test_02_authentication_and_cross_tenant_isolation(self) -> None:
        with (
            mock.patch.dict(os.environ, {"APP_STORAGE_MODE": "postgres", "DATABASE_URL": self._db_url}, clear=False),
            mock.patch("auth.service.require_authenticated_user", side_effect=UnauthenticatedError("Sign in required")),
        ):
            with self.assertRaises(UnauthenticatedError):
                queue_service.enqueue_ocr_job(self.doc1_id.hex)

        p_env, p_auth = self._pg_patches()
        with p_env, p_auth:
            # Spoofed user_id fails closed
            from auth.service import AuthError

            with self.assertRaises(AuthError):
                queue_service.enqueue_ocr_job(self.doc1_id.hex, user_id=self.uid2)
            with self.assertRaises(ValueError):
                queue_service.enqueue_ocr_job("not-a-uuid")

            # User 1 cannot enqueue, inspect, cancel, or retry User 2's document/jobs
            with self.assertRaises(OwnershipViolationError):
                queue_service.enqueue_ocr_job(self.doc2_id.hex)
            with self.assertRaises(OwnershipViolationError):
                queue_service.enqueue_summary_job(self.doc2_id.hex)
            with self.assertRaises(OwnershipViolationError):
                queue_service.cancel_active_jobs_for_document(self.doc2_id.hex)

            # Switch to User 2 and enqueue a job on doc2
            self._active_auth_uid = self.uid2
            j2 = queue_service.enqueue_summary_job(self.doc2_id.hex, force_refresh=True)
            self.assertEqual(j2["document_name"], "other_tenant.pdf")

            # Switch back to User 1: cannot see/cancel/retry User 2's job
            self._active_auth_uid = self.uid1
            self.assertIsNone(queue_service.get_job_status(j2["job_id"]))
            self.assertEqual(queue_service.list_document_jobs(document_id=self.doc2_id.hex), [])
            with self.assertRaises(OwnershipViolationError):
                queue_service.cancel_job(j2["job_id"])
            with self.assertRaises(OwnershipViolationError):
                queue_service.retry_job(j2["job_id"])

    def test_03_enqueue_idempotency_summary_guard_and_reexports(self) -> None:
        # Confirm ui.services exposes queue functions cleanly
        for name in (
            "enqueue_ocr_job",
            "enqueue_summary_job",
            "get_job_status",
            "list_document_jobs",
            "cancel_job",
            "retry_job",
            "get_queue_overview_for_user",
            "list_user_documents_with_status",
        ):
            self.assertTrue(hasattr(ui_services, name))

        p_env, p_auth = self._pg_patches()
        with p_env, p_auth:
            # Summary requires completed document status
            with self.assertRaises(InvalidJobStateError):
                queue_service.enqueue_summary_job(self.doc1_id.hex)

            first = queue_service.enqueue_ocr_job(self.doc1_id.hex)
            self.assertEqual(first["job_type"], "ocr_index")
            self.assertEqual(first["status"], "queued")
            self.assertEqual(first["total_units"], 12)
            self.assertEqual(first["completed_units"], 0)
            self.assertEqual(first["progress_pct"], 0.0)
            self.assertTrue(first["is_active"])
            self.assertFalse(first["is_terminal"])
            self.assertNotIn("worker_id", first)

            # Duplicate active enqueue reuses existing job when return_existing_active=True
            second = queue_service.enqueue_ocr_job(self.doc1_id.hex, return_existing_active=True)
            self.assertEqual(second["job_id"], first["job_id"])

            with self.assertRaises(DuplicateActiveJobError):
                queue_service.enqueue_ocr_job(self.doc1_id.hex, return_existing_active=False)

    def test_04_cancel_retry_redaction_and_document_status_listing(self) -> None:
        p_env, p_auth = self._pg_patches()
        with p_env, p_auth:
            # (A) Queued job cancellation -> cancelled immediately
            j_q = queue_service.enqueue_ocr_job(self.doc1_id.hex)
            c_q = queue_service.cancel_job(j_q["job_id"])
            self.assertEqual(c_q["status"], "cancelled")
            self.assertTrue(c_q["is_terminal"])
            self.assertTrue(c_q["cancel_requested"])
            self.assertFalse(c_q["is_cancelling"])

            # Cancelling already-terminal job raises InvalidJobStateError
            with self.assertRaises(InvalidJobStateError):
                queue_service.cancel_job(j_q["job_id"])

            # Retrying cancelled job creates a fresh queued job
            retried = queue_service.retry_job(j_q["job_id"])
            self.assertNotEqual(retried["job_id"], j_q["job_id"])
            self.assertEqual(retried["status"], "queued")

            # (B) Running job cancellation -> sets is_cancelling=True
            with db_config.get_db_session(self._db_url) as session:
                claimed = claim_next_processing_job(session, worker_id="w-ui-test", lease_seconds=60)
                assert claimed is not None

            c_run = queue_service.cancel_job(retried["job_id"])
            self.assertEqual(c_run["status"], "running")
            self.assertTrue(c_run["cancel_requested"])
            self.assertTrue(c_run["is_cancelling"])
            self.assertEqual(c_run["stage"], "cancelling")

            # Retrying an active running job is rejected
            with self.assertRaises(InvalidJobStateError):
                queue_service.retry_job(retried["job_id"])

            # Bulk cancel on document cancels active jobs cleanly
            self._active_auth_uid = self.uid2
            j_u2 = queue_service.enqueue_summary_job(self.doc2_id.hex, force_refresh=True)
            cancelled_list = queue_service.cancel_active_jobs_for_document(self.doc2_id.hex)
            self.assertEqual(len(cancelled_list), 1)
            self.assertEqual(cancelled_list[0]["status"], "cancelled")

            # Retrying cancelled summarize job preserves force_refresh=True without leaking paths
            retried_sum = queue_service.retry_job(j_u2["job_id"])
            self.assertEqual(retried_sum["job_type"], "summarize")
            with db_config.get_db_session(self._db_url) as session:
                raw_row = session.get(ProcessingJob, uuid.UUID(retried_sum["job_id"]))
                assert raw_row is not None
                self.assertEqual(raw_row.options_json, {"force_refresh": True})

            # Overview & document status listing for uid2
            overview = queue_service.get_queue_overview_for_user()
            self.assertTrue(overview["enabled"])
            self.assertTrue(overview["has_active"])
            self.assertEqual(overview["queued"], 1)
            self.assertEqual(overview["cancelled"], 1)

            docs_status = queue_service.list_user_documents_with_status(include_non_completed=True)
            self.assertEqual(len(docs_status), 1)
            self.assertEqual(docs_status[0]["document_id"], self.doc2_id.hex)
            self.assertIsNotNone(docs_status[0]["summary_job"])
            self.assertEqual(docs_status[0]["summary_job"]["status"], "queued")

        # Secret redaction check in serialize_processing_job
        fake_row = SimpleNamespace(
            id=uuid.uuid4(),
            document_id=self.doc1_id,
            user_id=self.uid1,
            job_type="ocr_index",
            status="failed",
            stage="failed",
            cancel_requested_at=None,
            total_units=10,
            completed_units=4,
            attempt_count=3,
            max_attempts=3,
            error_code="CUSTOM_ERR",
            error_summary="Failed calling https://api.example.com?key=AIzaSySecretKey1234567890 with Bearer sk-secret123456",
            next_run_at=None,
            started_at=None,
            completed_at=None,
            created_at=None,
            updated_at=None,
        )
        dto = queue_service.serialize_processing_job(fake_row, document_name="doc.pdf")
        self.assertNotIn("AIzaSySecretKey1234567890", str(dto["error_summary"]))
        self.assertNotIn("sk-secret123456", str(dto["error_summary"]))
        self.assertIn("[REDACTED]", str(dto["error_summary"]))

    def test_05_database_sessions_closed_after_queue_service_calls(self) -> None:
        real_factory = db_config.get_session_factory(self._db_url)
        opened: list[int] = []
        closed: list[int] = []

        def _tracking_factory():
            sess = real_factory()
            opened.append(id(sess))
            orig_close = sess.close

            def _wrapped_close():
                closed.append(id(sess))
                orig_close()

            sess.close = _wrapped_close  # type: ignore[method-assign]
            return sess

        p_env, p_auth = self._pg_patches()
        with (
            p_env,
            p_auth,
            mock.patch("db.config.get_session_factory", return_value=_tracking_factory),
        ):
            job = queue_service.enqueue_ocr_job(self.doc1_id.hex)
            queue_service.get_job_status(job["job_id"])
            queue_service.list_document_jobs()
            queue_service.get_queue_overview_for_user()
            queue_service.list_user_documents_with_status()
            queue_service.cancel_job(job["job_id"])
            queue_service.retry_job(job["job_id"])

        self.assertEqual(len(opened), 7)
        self.assertEqual(opened, closed)

    def test_06_large_job_history_overview_and_doc_status_no_truncation_no_n_plus_1(self) -> None:
        """
        Regression test for >200 / >500 job records:
        - Ensures SQL GROUP BY aggregation and window ranking count all historical jobs accurately.
        - Ensures older active jobs are not hidden by >500 newer completed/failed/cancelled jobs.
        - Ensures zero N+1 queries regardless of document and job volume, preserving tenant isolation.
        """
        p_env, p_auth = self._pg_patches()
        extra_docs: list[uuid.UUID] = []
        base_time = datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)

        with p_env, p_auth:
            with db_config.get_db_session(self._db_url) as session:
                # Seed 10 documents for uid1 with completed status (plus doc1 already created)
                for idx in range(10):
                    did = uuid.uuid4()
                    extra_docs.append(did)
                    create_document(
                        session,
                        user_id=self.uid1,
                        document_id=did,
                        original_filename=f"bulk_doc_{idx:02d}.pdf",
                        pdf_storage_key=f"tenants/{self.uid1.hex}/{did.hex}/{did.hex}_bulk_{idx:02d}.pdf",
                        file_size_bytes=512,
                        sha256_hash=f"{idx:02d}" * 32,
                        total_pages=5,
                        status="completed",
                    )

                oldest_doc_id = extra_docs[0]
                newest_doc_id = extra_docs[-1]

                # Older active job on oldest_doc created BEFORE 550 terminal jobs (would be evicted by limit=200/500!)
                session.add(
                    ProcessingJob(
                        id=uuid.uuid4(),
                        user_id=self.uid1,
                        document_id=oldest_doc_id,
                        job_type="summarize",
                        status="queued",
                        stage="queued",
                        total_units=5,
                        completed_units=0,
                        attempt_count=0,
                        max_attempts=3,
                        next_run_at=base_time,
                        options_json={"force_refresh": False},
                        created_at=base_time,
                        updated_at=base_time,
                    )
                )

                # Another active running job on doc1 created early
                session.add(
                    ProcessingJob(
                        id=uuid.uuid4(),
                        user_id=self.uid1,
                        document_id=self.doc1_id,
                        job_type="ocr_index",
                        status="running",
                        stage="ocr",
                        total_units=12,
                        completed_units=4,
                        attempt_count=1,
                        max_attempts=3,
                        worker_id="w-bulk",
                        locked_at=base_time + timedelta(seconds=1),
                        lease_expires_at=base_time + timedelta(minutes=5),
                        last_heartbeat_at=base_time + timedelta(seconds=1),
                        options_json={},
                        created_at=base_time + timedelta(seconds=1),
                        updated_at=base_time + timedelta(seconds=1),
                    )
                )

                # Insert 550 newer terminal jobs across uid1 docs (250 completed, 180 failed, 120 cancelled)
                bulk_rows: list[ProcessingJob] = []
                for j in range(550):
                    ts = base_time + timedelta(minutes=10 + j)
                    target_did = extra_docs[j % len(extra_docs)]
                    if j < 250:
                        st_name = "completed"
                        j_type = "ocr_index" if j % 2 == 0 else "summarize"
                    elif j < 430:
                        st_name = "failed"
                        j_type = "summarize"
                    else:
                        st_name = "cancelled"
                        j_type = "ocr_index"
                    bulk_rows.append(
                        ProcessingJob(
                            id=uuid.uuid4(),
                            user_id=self.uid1,
                            document_id=target_did,
                            job_type=j_type,
                            status=st_name,
                            stage=st_name,
                            total_units=5,
                            completed_units=5 if st_name == "completed" else 1,
                            attempt_count=1,
                            max_attempts=3,
                            options_json={},
                            created_at=ts,
                            completed_at=ts,
                            updated_at=ts,
                        )
                    )
                session.add_all(bulk_rows)

                # Ensure oldest_doc's most recent ocr_index is specifically "completed" after all loop entries
                final_ts = base_time + timedelta(days=2)
                session.add(
                    ProcessingJob(
                        id=uuid.uuid4(),
                        user_id=self.uid1,
                        document_id=oldest_doc_id,
                        job_type="ocr_index",
                        status="completed",
                        stage="completed",
                        total_units=5,
                        completed_units=5,
                        attempt_count=1,
                        max_attempts=3,
                        options_json={},
                        created_at=final_ts,
                        completed_at=final_ts,
                        updated_at=final_ts,
                    )
                )

                # Seed noise jobs for uid2 that must NOT leak into uid1 counts
                for _ in range(15):
                    session.add(
                        ProcessingJob(
                            id=uuid.uuid4(),
                            user_id=self.uid2,
                            document_id=self.doc2_id,
                            job_type="summarize",
                            status="completed",
                            stage="completed",
                            total_units=1,
                            completed_units=1,
                            attempt_count=1,
                            max_attempts=3,
                            options_json={},
                            created_at=final_ts,
                            completed_at=final_ts,
                            updated_at=final_ts,
                        )
                    )

            engine = db_config.get_engine(self._db_url)
            executed_sql: list[str] = []

            def _count_sql(conn, cursor, statement, parameters, context, executemany):
                del conn, cursor, parameters, context, executemany
                executed_sql.append(statement)

            event.listen(engine, "before_cursor_execute", _count_sql)
            try:
                executed_sql.clear()
                overview = queue_service.get_queue_overview_for_user(limit=50)
                overview_queries = len(executed_sql)

                executed_sql.clear()
                docs_with_status = queue_service.list_user_documents_with_status(include_non_completed=True)
                docs_queries = len(executed_sql)
            finally:
                event.remove(engine, "before_cursor_execute", _count_sql)

            # Assert bounded constant query counts (no N+1 across 11 docs / 553 jobs)
            self.assertEqual(overview_queries, 2)
            self.assertEqual(docs_queries, 2)

            # Assert exact totals across all 553 jobs for uid1 (0 leakage from uid2's 15 jobs)
            self.assertTrue(overview["enabled"])
            self.assertEqual(overview["queued"], 1)
            self.assertEqual(overview["running"], 1)
            self.assertEqual(overview["retry_scheduled"], 0)
            self.assertEqual(overview["completed"], 251)
            self.assertEqual(overview["failed"], 180)
            self.assertEqual(overview["cancelled"], 120)
            self.assertEqual(overview["active_total"], 2)
            self.assertTrue(overview["has_active"])
            self.assertEqual(len(overview["active_jobs"]), 2)
            self.assertEqual(
                {item["document_id"] for item in overview["active_jobs"]},
                {oldest_doc_id.hex, self.doc1_id.hex},
            )

            # Assert per-document active-or-latest job annotation across all 11 uid1 docs
            self.assertEqual(len(docs_with_status), 11)
            by_doc = {item["document_id"]: item for item in docs_with_status}
            self.assertEqual(by_doc[oldest_doc_id.hex]["summary_job"]["status"], "queued")
            self.assertEqual(by_doc[oldest_doc_id.hex]["ocr_job"]["status"], "completed")
            self.assertEqual(by_doc[self.doc1_id.hex]["ocr_job"]["status"], "running")
            self.assertIsNotNone(by_doc[newest_doc_id.hex]["ocr_job"])
            self.assertIsNotNone(by_doc[newest_doc_id.hex]["summary_job"])

            # Verify list_document_jobs(active_only=True) applies filter in SQL before limit
            active_only_list = queue_service.list_document_jobs(active_only=True, limit=2)
            self.assertEqual(len(active_only_list), 2)
            self.assertTrue(all(item["is_active"] for item in active_only_list))


if __name__ == "__main__":
    unittest.main(verbosity=2)
