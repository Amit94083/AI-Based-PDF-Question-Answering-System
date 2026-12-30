"""
Stage 6.4C Verification Suite: Standalone PostgreSQL Background Worker.

Tests worker CLI mode enforcement, zero Streamlit/UI imports, CLI validation,
empty-queue polling, job dispatch, heartbeat renewal, cancellation/lease-loss/
deletion detection, conservative monotonic deadline on DB failure, thread cleanup,
tenant path traversal & symlink rejection, options_json immunity, deleted-dir
non-recreation, OCR/summarization incomplete handling, stale-worker DB fencing,
retry classification, DB session closing, graceful SIGINT/SIGTERM shutdown, and
an optional PostgreSQL `FOR UPDATE SKIP LOCKED` test when `TEST_POSTGRES_URL`
is explicitly configured.
"""

from __future__ import annotations

import ast
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import numpy as np
import pymupdf as fitz
from sqlalchemy import delete, inspect as sa_inspect, or_, select, text

import ai_provider
import db.config as db_config
import document_manager
from db.models import Base, Document, ProcessingJob, User
from db.repositories import (
    OwnershipViolationError,
    claim_next_processing_job,
    create_document,
    enqueue_processing_job,
    get_job_for_user,
    request_job_cancellation,
)
from jobs.handlers import (
    IncompleteSummaryError,
    UnknownJobTypeError,
    UnresolvedOCRPagesError,
    classify_worker_error,
    dispatch_job,
    handle_ocr_index_job,
    handle_summarize_job,
    resolve_worker_document_paths,
)
from jobs.queue import (
    HeartbeatShutdownError,
    JobDocumentDeletedError,
    JobLeaseHeartbeat,
    JobLeaseLostError,
    claim_next_job,
    fail_or_retry,
    inspect_lease,
    reclaim_stale,
    renew_lease,
    report_progress,
    validate_heartbeat_schedule,
)
from jobs.runner import WorkerConfig, execute_claimed_job, run_once, run_worker_loop
from processing_cancellation import ProcessingCancelledError
import worker

PROJECT_ROOT = Path(__file__).resolve().parent


def _make_valid_pdf(path: Path, pages: int = 2, text_prefix: str = "Worker test page") -> Path:
    doc = fitz.open()
    try:
        for i in range(1, pages + 1):
            page = doc.new_page()
            page.insert_text((72, 72), f"{text_prefix} {i}")
        doc.save(str(path))
    finally:
        doc.close()
    return path


class _FakeEmbeddingsModel:
    def encode(self, texts, convert_to_numpy=True, show_progress_bar=False, batch_size=32):
        del convert_to_numpy, show_progress_bar, batch_size
        rows = []
        for idx, _ in enumerate(texts):
            vec = np.zeros(8, dtype=np.float32)
            vec[idx % 8] = 1.0
            vec[(idx + 1) % 8] = 0.5
            rows.append(vec)
        return np.asarray(rows, dtype=np.float32)


class Stage6Step4CWorkerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix="stage6_4c_"))
        self._orig_docs = document_manager.DOCUMENTS_FOLDER
        self._orig_data = document_manager.DOCUMENT_DATA_FOLDER
        document_manager.DOCUMENTS_FOLDER = self._tmp / "documents"
        document_manager.DOCUMENT_DATA_FOLDER = self._tmp / "document_data"
        document_manager.DOCUMENTS_FOLDER.mkdir(parents=True, exist_ok=True)
        document_manager.DOCUMENT_DATA_FOLDER.mkdir(parents=True, exist_ok=True)

        self._db_file = self._tmp / "worker_test.db"
        self._db_url = f"sqlite:///{self._db_file.as_posix()}"
        db_config.reset_db_engine()
        engine = db_config.get_engine(self._db_url)
        Base.metadata.create_all(engine)

    def tearDown(self) -> None:
        db_config.reset_db_engine()
        document_manager.DOCUMENTS_FOLDER = self._orig_docs
        document_manager.DOCUMENT_DATA_FOLDER = self._orig_data
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _seed_tenant_doc(
        self,
        *,
        email: str | None = None,
        create_pdf: bool = True,
        pages: int = 2,
        doc_status: str = "pending",
    ) -> tuple[uuid.UUID, uuid.UUID, Path, Path]:
        uid = uuid.uuid4()
        did = uuid.uuid4()
        doc_hex = did.hex
        assigned_dir = document_manager.get_tenant_document_dir(uid, doc_hex)
        assigned_dir.mkdir(parents=True, exist_ok=True)
        pdf_path = assigned_dir / f"{doc_hex}_sample.pdf"
        if create_pdf:
            _make_valid_pdf(pdf_path, pages=pages)
            file_size = pdf_path.stat().st_size
        else:
            file_size = 128

        with db_config.get_db_session(self._db_url) as session:
            user = User(
                id=uid,
                email=email or f"user-{uid.hex[:8]}@example.com",
                password_hash="test-hash",
                full_name="Worker Test User",
                role="user",
                plan_tier="free",
                is_active=True,
                email_verified=True,
            )
            session.add(user)
            session.flush()
            create_document(
                session,
                user_id=uid,
                document_id=did,
                original_filename="sample.pdf",
                pdf_storage_key=str(pdf_path),
                file_size_bytes=file_size,
                sha256_hash="a" * 64,
                total_pages=pages,
                status=doc_status,
            )
        return uid, did, assigned_dir, pdf_path

    def test_01_worker_refuses_local_mode_and_validates_cli_args(self) -> None:
        with mock.patch.dict(os.environ, {"APP_STORAGE_MODE": "local"}, clear=False):
            rc = worker.main(["--once"])
            self.assertEqual(rc, 1)

        with mock.patch.dict(
            os.environ,
            {"APP_STORAGE_MODE": "postgres", "DATABASE_URL": ""},
            clear=False,
        ):
            rc_missing_db = worker.main(["--once"])
            self.assertEqual(rc_missing_db, 1)

        invalid_arg_sets = [
            ["--poll-interval", "0"],
            ["--poll-interval", "-2"],
            ["--lease-seconds", "2"],
            ["--lease-seconds", "120", "--heartbeat-interval", "119"],
            ["--lease-seconds", "120", "--heartbeat-interval", "40.5"],
            ["--lease-seconds", "5", "--heartbeat-interval", "2.0"],
            ["--lease-seconds", "10", "--heartbeat-interval", "10"],
            ["--heartbeat-interval", "0"],
            ["--heartbeat-interval", "-1"],
            ["--reclaim-interval", "0"],
            ["--max-jobs", "0"],
            ["--job-type", "invalid_type"],
            ["--worker-id", "bad\x00worker"],
        ]
        for argv in invalid_arg_sets:
            with self.subTest(argv=argv):
                with self.assertRaises(SystemExit) as ctx:
                    worker.parse_and_validate_args(argv)
                self.assertNotEqual(ctx.exception.code, 0)

    def test_02_worker_modules_never_import_streamlit_or_ui(self) -> None:
        worker_files = [
            PROJECT_ROOT / "worker.py",
            PROJECT_ROOT / "jobs" / "__init__.py",
            PROJECT_ROOT / "jobs" / "queue.py",
            PROJECT_ROOT / "jobs" / "runner.py",
            PROJECT_ROOT / "jobs" / "handlers.py",
        ]
        forbidden_prefixes = ("streamlit", "ui", "app")
        for fpath in worker_files:
            tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, forbidden_prefixes, f"{fpath} imports {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    self.assertNotIn(top, forbidden_prefixes, f"{fpath} imports from {node.module}")

        # Verify in a clean interpreter that importing worker + jobs loads zero streamlit/ui
        probe = (
            "import sys, worker, jobs, jobs.queue, jobs.runner, jobs.handlers; "
            "bad = [m for m in sys.modules if m == 'streamlit' or m.startswith('streamlit.') "
            "or m == 'ui' or m.startswith('ui.') or m == 'app']; "
            "assert not bad, f'Forbidden modules imported: {bad}'; "
            "print('CLEAN_IMPORTS')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
        self.assertIn("CLEAN_IMPORTS", proc.stdout)

    def test_03_empty_queue_polling_and_graceful_shutdown(self) -> None:
        cfg = WorkerConfig(
            worker_id="w-empty",
            poll_interval_seconds=2.0,
            lease_seconds=30,
            reclaim_interval_seconds=10.0,
            database_url=self._db_url,
        )
        self.assertIsNone(run_once(cfg))

        shutdown_event = threading.Event()
        wait_calls: list[float] = []
        orig_wait = shutdown_event.wait

        def _spy_wait(timeout=None):
            wait_calls.append(float(timeout or 0.0))
            shutdown_event.set()
            return orig_wait(timeout=0.01)

        with mock.patch.object(shutdown_event, "wait", side_effect=_spy_wait):
            processed = run_worker_loop(cfg, shutdown_event=shutdown_event)
        self.assertEqual(processed, 0)
        self.assertEqual(len(wait_calls), 1)
        self.assertAlmostEqual(wait_calls[0], 2.0, places=2)

        # CLI main() exits 0 cleanly on pre-set shutdown_event in postgres mode
        cli_stop = threading.Event()
        cli_stop.set()
        with mock.patch.dict(
            os.environ,
            {"APP_STORAGE_MODE": "postgres", "DATABASE_URL": self._db_url},
            clear=False,
        ):
            rc = worker.main(["--worker-id", "w-shutdown", "--poll-interval", "0.5"], shutdown_event=cli_stop)
        self.assertEqual(rc, 0)

    def test_04_dispatch_and_unknown_job_type_handling(self) -> None:
        fake_job = mock.MagicMock()
        fake_job.job_type = "unknown_type"
        fake_hb = mock.MagicMock()
        with self.assertRaises(UnknownJobTypeError):
            dispatch_job(fake_job, heartbeat=fake_hb, database_url=self._db_url)

        uid, did, _, _ = self._seed_tenant_doc()
        with db_config.get_db_session(self._db_url) as session:
            job = enqueue_processing_job(
                session,
                user_id=uid,
                document_id=did,
                job_type="ocr_index",
                max_attempts=3,
            )
            job_id = job.id

        with db_config.get_db_session(self._db_url) as session:
            claimed = claim_next_processing_job(session, worker_id="w-disp", lease_seconds=60)
            assert claimed is not None

        cfg = WorkerConfig(worker_id="w-disp", lease_seconds=60, database_url=self._db_url)
        with db_config.get_db_session(self._db_url) as session:
            db_job = get_job_for_user(session, job_id, uid)
            assert db_job is not None
            from jobs.queue import _job_to_snapshot

            snap = _job_to_snapshot(db_job)

        bogus_snap = type(snap)(
            id=snap.id,
            user_id=snap.user_id,
            document_id=snap.document_id,
            job_type="bogus_unknown",
            status=snap.status,
            stage=snap.stage,
            total_units=snap.total_units,
            completed_units=snap.completed_units,
            attempt_count=snap.attempt_count,
            max_attempts=snap.max_attempts,
            options_json=snap.options_json,
            worker_id=snap.worker_id,
            lease_expires_at=snap.lease_expires_at,
        )

        status = execute_claimed_job(bogus_snap, config=cfg)
        self.assertEqual(status, "failed")

        with db_config.get_db_session(self._db_url) as session:
            after = get_job_for_user(session, job_id, uid)
            assert after is not None
            self.assertEqual(after.status, "failed")
            self.assertEqual(after.error_code, "UNSUPPORTED_JOB_TYPE")
            self.assertIsNone(after.next_run_at)

    def test_05_heartbeat_renewal_cancellation_lease_loss_deletion_and_thread_cleanup(self) -> None:
        uid, did, _, _ = self._seed_tenant_doc()

        # (A) Heartbeat lease renewal + clean thread join on success and exception
        with db_config.get_db_session(self._db_url) as session:
            job_a = enqueue_processing_job(session, user_id=uid, document_id=did, job_type="ocr_index")
            job_a_id = job_a.id
        claimed_a = claim_next_job("w-hb-a", lease_seconds=8, database_url=self._db_url)
        assert claimed_a is not None
        initial_exp = claimed_a.lease_expires_at
        assert initial_exp is not None

        hb = JobLeaseHeartbeat(
            job_id=job_a_id,
            worker_id="w-hb-a",
            lease_seconds=8,
            heartbeat_interval_seconds=0.1,
            database_url=self._db_url,
        )
        with hb:
            hb_thread = hb.thread
            assert hb_thread is not None
            time.sleep(0.35)
        self.assertFalse(hb_thread.is_alive())

        with db_config.get_db_session(self._db_url) as session:
            refreshed = get_job_for_user(session, job_a_id, uid)
            assert refreshed is not None
            self.assertIsNotNone(refreshed.lease_expires_at)
            ref_exp = refreshed.lease_expires_at.replace(tzinfo=timezone.utc) if refreshed.lease_expires_at.tzinfo is None else refreshed.lease_expires_at
            init_exp = initial_exp.replace(tzinfo=timezone.utc) if initial_exp.tzinfo is None else initial_exp
            self.assertGreater(ref_exp, init_exp)

        # (B) Exception inside `with hb:` still stops and joins thread
        hb_exc = JobLeaseHeartbeat(
            job_id=job_a_id,
            worker_id="w-hb-a",
            lease_seconds=8,
            heartbeat_interval_seconds=0.1,
            database_url=self._db_url,
        )
        with self.assertRaises(RuntimeError):
            with hb_exc:
                t_exc = hb_exc.thread
                raise RuntimeError("boom")
        assert t_exc is not None
        self.assertFalse(t_exc.is_alive())

        # (C) User cancellation request detected by heartbeat -> marks cancelled
        with db_config.get_db_session(self._db_url) as session:
            request_job_cancellation(session, job_id=job_a_id, user_id=uid)

        cfg_a = WorkerConfig(
            worker_id="w-hb-a",
            lease_seconds=8,
            heartbeat_interval_seconds=0.05,
            database_url=self._db_url,
        )

        def _wait_for_cancel(job, *, heartbeat, database_url):
            del job, database_url
            self.assertTrue(heartbeat.cancel_event.wait(timeout=2.0))
            raise ProcessingCancelledError("cancelled")

        outcome = execute_claimed_job(claimed_a, config=cfg_a, dispatcher=_wait_for_cancel)
        self.assertEqual(outcome, "cancelled")
        with db_config.get_db_session(self._db_url) as session:
            cancelled_row = get_job_for_user(session, job_a_id, uid)
            assert cancelled_row is not None
            self.assertEqual(cancelled_row.status, "cancelled")

        # (D) Lease loss detection -> stale worker does NOT mutate DB
        with db_config.get_db_session(self._db_url) as session:
            job_d = enqueue_processing_job(session, user_id=uid, document_id=did, job_type="summarize")
            job_d_id = job_d.id
        claimed_d = claim_next_job("w-old", lease_seconds=10, database_url=self._db_url)
        assert claimed_d is not None

        def _steal_lease_dispatcher(job, *, heartbeat, database_url):
            del job, database_url
            with db_config.get_db_session(self._db_url) as s:
                row = s.get(ProcessingJob, job_d_id)
                assert row is not None
                row.worker_id = "w-new"
                row.lease_expires_at = datetime.now(timezone.utc) + timedelta(seconds=60)
            self.assertTrue(heartbeat.cancel_event.wait(timeout=2.0))
            heartbeat.lease_check()
            return {}

        cfg_d = WorkerConfig(
            worker_id="w-old",
            lease_seconds=10,
            heartbeat_interval_seconds=0.05,
            database_url=self._db_url,
        )
        outcome_d = execute_claimed_job(claimed_d, config=cfg_d, dispatcher=_steal_lease_dispatcher)
        self.assertEqual(outcome_d, "lease_lost")
        with db_config.get_db_session(self._db_url) as session:
            row_d = session.get(ProcessingJob, job_d_id)
            assert row_d is not None
            self.assertEqual(row_d.status, "running")
            self.assertEqual(row_d.worker_id, "w-new")

        # (E) Deleted document detection -> stops cleanly without mutation error
        uid2, did2, _, _ = self._seed_tenant_doc()
        with db_config.get_db_session(self._db_url) as session:
            job_e = enqueue_processing_job(session, user_id=uid2, document_id=did2, job_type="ocr_index")
            job_e_id = job_e.id
        claimed_e = claim_next_job("w-del", lease_seconds=10, database_url=self._db_url)
        assert claimed_e is not None

        def _delete_doc_dispatcher(job, *, heartbeat, database_url):
            del job, database_url
            with db_config.get_db_session(self._db_url) as s:
                doc_row = s.get(Document, did2)
                assert doc_row is not None
                s.delete(doc_row)
            self.assertTrue(heartbeat.cancel_event.wait(timeout=2.0))
            self.assertEqual(heartbeat.stop_reason, "deleted")
            heartbeat.lease_check()
            return {}

        cfg_e = WorkerConfig(
            worker_id="w-del",
            lease_seconds=10,
            heartbeat_interval_seconds=0.05,
            database_url=self._db_url,
        )
        outcome_e = execute_claimed_job(claimed_e, config=cfg_e, dispatcher=_delete_doc_dispatcher)
        self.assertEqual(outcome_e, "deleted")

    def test_06_heartbeat_db_failure_triggers_conservative_monotonic_deadline(self) -> None:
        hb = JobLeaseHeartbeat(
            job_id=uuid.uuid4(),
            worker_id="w-dbfail",
            lease_seconds=5,
            heartbeat_interval_seconds=0.05,
            grace_margin_seconds=4.5,
            database_url=self._db_url,
        )
        with mock.patch("jobs.queue.inspect_lease", side_effect=RuntimeError("db unreachable")):
            with hb:
                hb_thread = hb.thread
                assert hb_thread is not None
                self.assertTrue(hb_thread.daemon)
                signalled = hb.cancel_event.wait(timeout=1.5)
                self.assertTrue(signalled)
                self.assertEqual(hb.stop_reason, "heartbeat_deadline_exceeded")
                self.assertGreaterEqual(hb.heartbeat_error_count, 1)
                with self.assertRaises(JobLeaseLostError):
                    hb.lease_check()
        self.assertFalse(hb_thread.is_alive())
        self.assertFalse(hb.is_alive())

    def test_07_tenant_path_traversal_symlink_options_json_and_missing_dir(self) -> None:
        uid, did, assigned_dir, _ = self._seed_tenant_doc()
        other_uid = uuid.uuid4()
        with db_config.get_db_session(self._db_url) as session:
            job = enqueue_processing_job(
                session,
                user_id=uid,
                document_id=did,
                job_type="ocr_index",
            )
            job_id = job.id
        claimed = claim_next_job("w-path", lease_seconds=30, database_url=self._db_url)
        assert claimed is not None

        # 1. options_json cannot carry or override filesystem paths
        bad_opts_job = type(claimed)(
            id=claimed.id,
            user_id=claimed.user_id,
            document_id=claimed.document_id,
            job_type=claimed.job_type,
            status=claimed.status,
            stage=claimed.stage,
            total_units=claimed.total_units,
            completed_units=claimed.completed_units,
            attempt_count=claimed.attempt_count,
            max_attempts=claimed.max_attempts,
            options_json={"pdf_path": "C:/evil/secret.pdf", "storage_dir": str(self._tmp)},
            worker_id=claimed.worker_id,
            lease_expires_at=claimed.lease_expires_at,
        )
        with self.assertRaises(ValueError):
            resolve_worker_document_paths(bad_opts_job, database_url=self._db_url)

        # 2. Traversal / cross-tenant DB pdf_storage_key is rejected
        with db_config.get_db_session(self._db_url) as session:
            doc = session.get(Document, did)
            assert doc is not None
            doc.pdf_storage_key = str(self._tmp / "tenants" / other_uid.hex / "evil.pdf")
        with self.assertRaises(document_manager.PDFValidationError):
            resolve_worker_document_paths(claimed, database_url=self._db_url)

        # Restore valid pdf_storage_key
        valid_pdf = assigned_dir / f"{did.hex}_sample.pdf"
        with db_config.get_db_session(self._db_url) as session:
            doc = session.get(Document, did)
            assert doc is not None
            doc.pdf_storage_key = str(valid_pdf)

        # 3. Symlink / NTFS junction detection rejects compromised tenant path
        def _fake_link_check(target: Path) -> bool:
            return Path(os.path.abspath(str(target))) == Path(os.path.abspath(str(assigned_dir)))

        with mock.patch.object(document_manager, "_is_link_or_junction", side_effect=_fake_link_check):
            with self.assertRaises(document_manager.PDFValidationError):
                resolve_worker_document_paths(claimed, database_url=self._db_url)

        # Also test real OS symlink if platform privileges permit
        sym_dir = self._tmp / "outside_target"
        sym_dir.mkdir(exist_ok=True)
        sym_pdf = assigned_dir / f"{did.hex}_link.pdf"
        try:
            os.symlink(str(sym_dir / "x.pdf"), str(sym_pdf))
            real_symlink_created = True
        except (OSError, NotImplementedError):
            real_symlink_created = False
        if real_symlink_created:
            with db_config.get_db_session(self._db_url) as session:
                doc = session.get(Document, did)
                assert doc is not None
                doc.pdf_storage_key = str(sym_pdf)
            with self.assertRaises(document_manager.PDFValidationError):
                resolve_worker_document_paths(claimed, database_url=self._db_url)
            sym_pdf.unlink(missing_ok=True)
            with db_config.get_db_session(self._db_url) as session:
                doc = session.get(Document, did)
                assert doc is not None
                doc.pdf_storage_key = str(valid_pdf)

        # 4. Deleted/missing tenant document dir is NOT recreated
        shutil.rmtree(assigned_dir)
        self.assertFalse(assigned_dir.exists())
        with self.assertRaises(FileNotFoundError):
            resolve_worker_document_paths(claimed, database_url=self._db_url)
        self.assertFalse(assigned_dir.exists())

        hb = JobLeaseHeartbeat(job_id=job_id, worker_id="w-path", lease_seconds=30, database_url=self._db_url)
        with self.assertRaises(FileNotFoundError):
            handle_ocr_index_job(claimed, heartbeat=hb, database_url=self._db_url)
        self.assertFalse(assigned_dir.exists())

    def test_08_ocr_handler_resumable_flow_and_unresolved_failed_pages(self) -> None:
        uid, did, assigned_dir, _ = self._seed_tenant_doc(pages=3)
        with db_config.get_db_session(self._db_url) as session:
            job = enqueue_processing_job(
                session,
                user_id=uid,
                document_id=did,
                job_type="ocr_index",
                max_attempts=3,
            )
            job_id = job.id

        # Attempt 1: page 2 fails transiently with 503 -> checkpoint preserves pages 1 and 3,
        # job MUST NOT complete, transitions cleanly to retry_scheduled.
        gemini_calls: list[int] = []
        phase = {"attempt": 1}

        def _flaky_extract(image_bytes, page_number, cancellation_signal=None):
            del image_bytes, cancellation_signal
            gemini_calls.append(page_number)
            if page_number == 2 and phase["attempt"] == 1:
                raise RuntimeError("503 Service Unavailable")
            return f"Extracted math and theorem content on page {page_number}"

        cfg = WorkerConfig(worker_id="w-ocr", lease_seconds=30, heartbeat_interval_seconds=5.0, database_url=self._db_url)
        with (
            mock.patch("full_pdf_ocr.extract_page_with_gemini", side_effect=_flaky_extract),
            mock.patch("full_pdf_ocr.BATCH_DELAY", 0.0),
            mock.patch("embedding_generator.get_embedding_model", return_value=_FakeEmbeddingsModel()),
        ):
            outcome1 = run_once(cfg, reclaim=False)

        self.assertEqual(outcome1, "retry_scheduled")
        with db_config.get_db_session(self._db_url) as session:
            j1 = session.get(ProcessingJob, job_id)
            d1 = session.get(Document, did)
            assert j1 is not None and d1 is not None
            self.assertEqual(j1.status, "retry_scheduled")
            self.assertEqual(j1.error_code, "OCR_INCOMPLETE_TRANSIENT")
            self.assertNotEqual(d1.status, "completed")
            # Force immediate eligibility for attempt 2 test
            j1.next_run_at = datetime.now(timezone.utc) - timedelta(seconds=1)

        # Attempt 2: resumable OCR skips completed pages 1 & 3 and succeeds on page 2 -> completes
        gemini_calls.clear()
        phase["attempt"] = 2
        with (
            mock.patch("full_pdf_ocr.extract_page_with_gemini", side_effect=_flaky_extract),
            mock.patch("full_pdf_ocr.BATCH_DELAY", 0.0),
            mock.patch("embedding_generator.get_embedding_model", return_value=_FakeEmbeddingsModel()),
        ):
            outcome2 = run_once(cfg, reclaim=False)

        self.assertEqual(outcome2, "completed")
        self.assertEqual(gemini_calls, [2])

        with db_config.get_db_session(self._db_url) as session:
            j2 = session.get(ProcessingJob, job_id)
            d2 = session.get(Document, did)
            assert j2 is not None and d2 is not None
            self.assertEqual(j2.status, "completed")
            self.assertEqual(d2.status, "completed")
            self.assertEqual(d2.total_pages, 3)
            self.assertEqual(d2.successful_pages, 3)
            self.assertEqual(d2.failed_pages, 0)
            self.assertGreater(d2.total_chunks, 0)
            self.assertTrue(Path(str(d2.index_storage_key)).is_relative_to(assigned_dir))
            self.assertTrue(Path(str(d2.chunks_storage_key)).is_relative_to(assigned_dir))
            self.assertTrue(Path(str(d2.extracted_text_key)).is_relative_to(assigned_dir))

    def test_09_summarize_handler_handles_incomplete_and_completed_statuses(self) -> None:
        uid, did, assigned_dir, _ = self._seed_tenant_doc(doc_status="completed", pages=2)
        (assigned_dir / "extracted_text.txt").write_text(
            "==== PAGE 1 ====\nReal analysis sequences.\n==== PAGE 2 ====\nSeries convergence.",
            encoding="utf-8",
        )

        # Incomplete statuses must NEVER complete the job
        incomplete_cases = [
            (
                {"status": "partial", "failed_batches": [{"error": "429 rate limit"}], "fingerprint": "fp1"},
                "retry_scheduled",
                "SUMMARY_PARTIAL",
            ),
            (
                {"status": "mapping_done", "final_summary": None, "fingerprint": "fp1"},
                "retry_scheduled",
                "SUMMARY_MAPPING_DONE",
            ),
            (
                {"status": "reduce_failed", "reduce_error": "Hierarchical reduction stalled at level 3", "fingerprint": "fp1"},
                "failed",
                "SUMMARY_REDUCE_FAILED",
            ),
        ]
        cfg = WorkerConfig(worker_id="w-sum", lease_seconds=30, heartbeat_interval_seconds=5.0, database_url=self._db_url)

        for idx, (fake_res, expected_job_status, expected_code) in enumerate(incomplete_cases):
            with db_config.get_db_session(self._db_url) as session:
                job = enqueue_processing_job(session, user_id=uid, document_id=did, job_type="summarize")
                jid = job.id
            with mock.patch("document_summarizer.summarize_document", return_value=fake_res):
                outcome = run_once(cfg, reclaim=False)
            self.assertEqual(outcome, expected_job_status, msg=f"case {idx}")
            with db_config.get_db_session(self._db_url) as session:
                row = session.get(ProcessingJob, jid)
                assert row is not None
                self.assertEqual(row.status, expected_job_status)
                self.assertEqual(row.error_code, expected_code)
                if row.status in ("queued", "retry_scheduled"):
                    row.status = "cancelled"
                    row.completed_at = datetime.now(timezone.utc)

        # Completed status commits final_summary + summary_fingerprint atomically
        with db_config.get_db_session(self._db_url) as session:
            ok_job = enqueue_processing_job(session, user_id=uid, document_id=did, job_type="summarize")
            ok_jid = ok_job.id
        cache_file = assigned_dir / "summary_cache.json"
        cache_file.write_text('{"status": "completed"}', encoding="utf-8")

        completed_payload = {
            "status": "completed",
            "final_summary": "Complete structured summary of the real analysis document.",
            "fingerprint": "doc=1|pdf=abc|txt=def",
            "total_batches": 2,
            "completed_batches": 2,
        }
        with mock.patch("document_summarizer.summarize_document", return_value=completed_payload) as sum_mock:
            outcome_ok = run_once(cfg, reclaim=False)

        self.assertEqual(outcome_ok, "completed")
        self.assertFalse(sum_mock.call_args.kwargs["create_dir"])
        with db_config.get_db_session(self._db_url) as session:
            done_job = session.get(ProcessingJob, ok_jid)
            done_doc = session.get(Document, did)
            assert done_job is not None and done_doc is not None
            self.assertEqual(done_job.status, "completed")
            self.assertEqual(done_doc.summary_status, "completed")
            self.assertEqual(done_doc.summary_fingerprint, "doc=1|pdf=abc|txt=def")
            self.assertIn("Complete structured summary", str(done_doc.final_summary))
            self.assertEqual(done_doc.summary_cache_key, str(cache_file))

    def test_10_stale_worker_cannot_complete_or_fail_and_retry_classification(self) -> None:
        # Classification checks including ai_provider RuntimeError wrapping
        perm_wrapped = RuntimeError("Gemini failed; OpenRouter disabled")
        perm_wrapped.__cause__ = ai_provider.PermanentProviderError("API key is missing!")
        self.assertFalse(classify_worker_error(perm_wrapped).retryable)

        trans_wrapped = RuntimeError("Gemini failed; OpenRouter disabled")
        trans_wrapped.__cause__ = ai_provider.ProviderRetryExhaustedError("429 rate limit")
        self.assertTrue(classify_worker_error(trans_wrapped).retryable)

        both_perm = ai_provider.ProviderRetryExhaustedError(
            "Both AI providers failed. Gemini: PermanentProviderError: API key not valid (401); OpenRouter: PermanentProviderError: unauthorized"
        )
        both_perm.__cause__ = ai_provider.PermanentProviderError("unauthorized")
        self.assertFalse(classify_worker_error(both_perm).retryable)

        self.assertFalse(classify_worker_error(document_manager.PDFValidationError("corrupt")).retryable)
        self.assertTrue(classify_worker_error(TimeoutError("timed out")).retryable)
        self.assertFalse(
            classify_worker_error(IncompleteSummaryError("reduce_failed", "stalled at level 2", retryable=False)).retryable
        )
        self.assertTrue(
            classify_worker_error(UnresolvedOCRPagesError([(1, "503 Service Unavailable")], retryable=True)).retryable
        )

        # Stale worker cannot fail or overwrite another worker's reclaimed lease
        uid, did, _, _ = self._seed_tenant_doc()
        with db_config.get_db_session(self._db_url) as session:
            job = enqueue_processing_job(session, user_id=uid, document_id=did, job_type="ocr_index")
            jid = job.id
        stale_claimed = claim_next_job("w-stale", lease_seconds=5, database_url=self._db_url)
        assert stale_claimed is not None

        def _expire_and_fail(job, *, heartbeat, database_url):
            del job, heartbeat, database_url
            with db_config.get_db_session(self._db_url) as s:
                row = s.get(ProcessingJob, jid)
                assert row is not None
                row.worker_id = "w-takeover"
                row.lease_expires_at = datetime.now(timezone.utc) + timedelta(seconds=60)
            raise RuntimeError("transient error after lease loss")

        cfg = WorkerConfig(worker_id="w-stale", lease_seconds=5, heartbeat_interval_seconds=1.5, database_url=self._db_url)
        res = execute_claimed_job(stale_claimed, config=cfg, dispatcher=_expire_and_fail)
        self.assertEqual(res, "lease_lost")
        with db_config.get_db_session(self._db_url) as session:
            row = session.get(ProcessingJob, jid)
            assert row is not None
            self.assertEqual(row.status, "running")
            self.assertEqual(row.worker_id, "w-takeover")
            self.assertIsNone(row.error_summary)

    def test_11_database_sessions_are_always_closed(self) -> None:
        uid, did, _, _ = self._seed_tenant_doc()
        with db_config.get_db_session(self._db_url) as session:
            enqueue_processing_job(session, user_id=uid, document_id=did, job_type="ocr_index")

        real_factory = db_config.get_session_factory(self._db_url)
        opened_sessions: list[int] = []
        closed_sessions: list[int] = []

        def _tracking_factory():
            sess = real_factory()
            opened_sessions.append(id(sess))
            orig_close = sess.close

            def _wrapped_close():
                closed_sessions.append(id(sess))
                orig_close()

            sess.close = _wrapped_close  # type: ignore[method-assign]
            return sess

        with mock.patch("db.config.get_session_factory", return_value=_tracking_factory):
            reclaim_stale(database_url=self._db_url)
            claimed = claim_next_job("w-sess", lease_seconds=30, database_url=self._db_url)
            assert claimed is not None
            inspect_lease(claimed.id, "w-sess", database_url=self._db_url)
            renew_lease(claimed.id, "w-sess", lease_seconds=30, database_url=self._db_url)
            report_progress(claimed.id, "w-sess", completed_units=1, total_units=2, stage="ocr", database_url=self._db_url)
            fail_or_retry(claimed.id, "w-sess", error_summary="transient", retryable=True, database_url=self._db_url)
            try:
                with db_config.get_db_session(self._db_url):
                    raise RuntimeError("forced error inside session")
            except RuntimeError:
                pass

        self.assertGreaterEqual(len(opened_sessions), 7)
        self.assertEqual(opened_sessions, closed_sessions)

    def test_12_optional_postgres_skip_locked_concurrent_claims(self) -> None:
        pg_url = (os.getenv("TEST_POSTGRES_URL") or "").strip()
        if not pg_url:
            self.skipTest("TEST_POSTGRES_URL not configured; skipping live PostgreSQL SKIP LOCKED test.")

        normalized_pg = db_config.normalize_database_url(pg_url)
        if not normalized_pg.startswith("postgresql"):
            self.skipTest("TEST_POSTGRES_URL is not a PostgreSQL URL; skipping.")

        db_config.reset_db_engine()
        engine = db_config.get_engine(pg_url)
        insp = sa_inspect(engine)
        required_tables = {"users", "documents", "processing_jobs"}
        if not required_tables.issubset(set(insp.get_table_names())):
            self.skipTest(
                "TEST_POSTGRES_URL schema is not initialized; run Alembic migrations on an isolated test DB first."
            )

        with db_config.get_db_session(pg_url) as session:
            preexisting = session.execute(
                select(ProcessingJob.id)
                .where(
                    ProcessingJob.status.in_(("queued", "retry_scheduled")),
                    or_(
                        ProcessingJob.next_run_at.is_(None),
                        ProcessingJob.next_run_at <= datetime.now(timezone.utc),
                    ),
                    ProcessingJob.cancel_requested_at.is_(None),
                    ProcessingJob.attempt_count < ProcessingJob.max_attempts,
                )
                .limit(1)
            ).scalar_one_or_none()
        if preexisting is not None:
            self.skipTest(
                "TEST_POSTGRES_URL has pre-existing eligible queued jobs and cannot safely isolate claim_next_processing_job()."
            )

        uid = uuid.uuid4()
        doc_ids = [uuid.uuid4(), uuid.uuid4()]
        job_ids: list[uuid.UUID] = []
        claimed_by_worker: dict[str, uuid.UUID] = {}
        claim_lock = threading.Lock()
        errors: list[tuple[str, BaseException]] = []
        hold_barrier = threading.Barrier(2, timeout=5.0)

        try:
            with db_config.get_db_session(pg_url) as session:
                session.add(
                    User(
                        id=uid,
                        email=f"pg-skip-locked-{uid.hex}@example.com",
                        password_hash="test-hash",
                        full_name="PG Skip Locked Test",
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
                        original_filename=f"pg_test_{idx}.pdf",
                        pdf_storage_key=f"tenants/{uid.hex}/{did.hex}/{did.hex}_pg_test_{idx}.pdf",
                        file_size_bytes=128,
                        sha256_hash=f"{idx}" * 64,
                        total_pages=2,
                        status="pending",
                    )
                    job = enqueue_processing_job(
                        session,
                        user_id=uid,
                        document_id=did,
                        job_type="ocr_index",
                    )
                    job_ids.append(job.id)

            def _worker_claim(worker_name: str) -> None:
                try:
                    with db_config.get_db_session(pg_url) as s:
                        claimed = claim_next_processing_job(
                            s,
                            worker_id=worker_name,
                            job_types=("ocr_index",),
                            lease_seconds=60,
                        )
                        if claimed is not None:
                            with claim_lock:
                                claimed_by_worker[worker_name] = claimed.id
                        # Hold the active FOR UPDATE lock briefly so both connections
                        # overlap inside PostgreSQL and SKIP LOCKED skips row 1 cleanly.
                        try:
                            hold_barrier.wait(timeout=5.0)
                        except threading.BrokenBarrierError:
                            pass
                except BaseException as exc:
                    with claim_lock:
                        errors.append((worker_name, exc))

            t1 = threading.Thread(target=_worker_claim, args=("pg-worker-1",), daemon=True)
            t2 = threading.Thread(target=_worker_claim, args=("pg-worker-2",), daemon=True)
            t1.start()
            t2.start()
            t1.join(timeout=10.0)
            t2.join(timeout=10.0)

            self.assertFalse(t1.is_alive())
            self.assertFalse(t2.is_alive())
            self.assertEqual(errors, [])
            self.assertEqual(len(claimed_by_worker), 2)
            claimed_set = set(claimed_by_worker.values())
            self.assertEqual(len(claimed_set), 2)
            self.assertEqual(claimed_set, set(job_ids))
        finally:
            try:
                with db_config.get_db_session(pg_url) as session:
                    if job_ids:
                        session.execute(delete(ProcessingJob).where(ProcessingJob.id.in_(job_ids)))
                    if doc_ids:
                        session.execute(delete(Document).where(Document.id.in_(doc_ids)))
                    session.execute(delete(User).where(User.id == uid))
            finally:
                db_config.reset_db_engine()

    def test_13_heartbeat_interval_validation_and_renewal_margin(self) -> None:
        # Valid defaults
        lease, interval, margin = validate_heartbeat_schedule(120, min_lease_seconds=5.0)
        self.assertEqual(lease, 120.0)
        self.assertEqual(interval, 30.0)
        self.assertEqual(margin, 5.0)
        self.assertLess(interval, lease - margin)

        # Short valid lease (MIN_JOB_LEASE_SECONDS = 5)
        lease_s, interval_s, margin_s = validate_heartbeat_schedule(5, min_lease_seconds=5.0)
        self.assertEqual(lease_s, 5.0)
        self.assertAlmostEqual(interval_s, 5.0 / 3.0, places=5)
        self.assertAlmostEqual(margin_s, 1.25, places=5)
        self.assertLess(interval_s, lease_s - margin_s)

        # Custom valid interval (strictly <= 1/3 lease and within safety margin)
        parsed = worker.parse_and_validate_args(["--lease-seconds", "90", "--heartbeat-interval", "25"])
        self.assertEqual(parsed.config.heartbeat_interval_seconds, 25.0)

        # Invalid configurations rejected cleanly (never silently clamped)
        bad_configs = [
            (120, 119, None),
            (120, 41, None),
            (5, 2.0, None),
            (4, 1.0, None),  # Below MIN_JOB_LEASE_SECONDS (5)
            (10, 0.01, None),
            (10, -2.0, None),
            (10, float("nan"), None),
            (0, None, None),
            (5, None, 5.0),
            (6, 1.5, 4.5),  # Exceeds 50% of (6 - 4.5) safety window
        ]
        for l_sec, hb_sec, g_sec in bad_configs:
            with self.subTest(lease=l_sec, hb=hb_sec, grace=g_sec):
                with self.assertRaises(ValueError):
                    JobLeaseHeartbeat(
                        job_id=uuid.uuid4(),
                        worker_id="w-val",
                        lease_seconds=l_sec,
                        heartbeat_interval_seconds=hb_sec,
                        grace_margin_seconds=g_sec,
                        database_url=self._db_url,
                    )

        # Valid very short lease (MIN_JOB_LEASE_SECONDS=5) renews BEFORE its local safety deadline
        uid, did, _, _ = self._seed_tenant_doc()
        with db_config.get_db_session(self._db_url) as session:
            job = enqueue_processing_job(session, user_id=uid, document_id=did, job_type="ocr_index")
            jid = job.id
        claimed = claim_next_job("w-short", lease_seconds=5, database_url=self._db_url)
        assert claimed is not None

        renewal_results: list[tuple[float, bool]] = []
        orig_renew = renew_lease

        def _spy_renew(*args, **kwargs):
            ok = orig_renew(*args, **kwargs)
            renewal_results.append((time.monotonic(), ok))
            return ok

        hb = JobLeaseHeartbeat(
            job_id=jid,
            worker_id="w-short",
            lease_seconds=5,
            heartbeat_interval_seconds=0.2,
            database_url=self._db_url,
        )
        start_mono = time.monotonic()
        with mock.patch("jobs.queue.renew_lease", side_effect=_spy_renew):
            with hb:
                hb_thread = hb.thread
                assert hb_thread is not None
                self.assertTrue(hb_thread.daemon)
                time.sleep(0.55)
        self.assertFalse(hb_thread.is_alive())
        self.assertFalse(hb.is_alive())
        self.assertEqual(hb.heartbeat_error_count, 0)
        self.assertGreaterEqual(len(renewal_results), 1)
        first_ts, first_ok = renewal_results[0]
        self.assertTrue(first_ok)
        self.assertLess(first_ts - start_mono, 5.0 - hb.grace_margin_seconds)

    def test_14_heartbeat_blocked_db_shutdown_surfaces_error(self) -> None:
        uid, did, _, _ = self._seed_tenant_doc()
        with db_config.get_db_session(self._db_url) as session:
            job = enqueue_processing_job(session, user_id=uid, document_id=did, job_type="ocr_index")
            jid = job.id
        claimed = claim_next_job("w-block", lease_seconds=30, database_url=self._db_url)
        assert claimed is not None

        entered_db = threading.Event()
        release_db = threading.Event()

        def _blocked_inspect(*args, **kwargs):
            del args, kwargs
            entered_db.set()
            release_db.wait(timeout=3.0)
            return {"state": "active"}

        hb = JobLeaseHeartbeat(
            job_id=jid,
            worker_id="w-block",
            lease_seconds=6,
            heartbeat_interval_seconds=0.05,
            join_timeout_seconds=0.15,
            database_url=self._db_url,
        )

        # Direct context-manager exit surfaces HeartbeatShutdownError when thread remains alive
        try:
            with mock.patch("jobs.queue.inspect_lease", side_effect=_blocked_inspect):
                with self.assertRaises(HeartbeatShutdownError):
                    with hb:
                        assert hb.thread is not None
                        self.assertTrue(hb.thread.daemon)
                        self.assertTrue(entered_db.wait(timeout=1.5))
                self.assertTrue(hb.shutdown_timed_out)
                self.assertTrue(hb.cancel_event.is_set())
        finally:
            release_db.set()
            if hb.thread is not None:
                hb.thread.join(timeout=2.0)
            self.assertFalse(hb.is_alive())

        # Runner surfaces HeartbeatShutdownError instead of silently claiming clean completion
        entered_db2 = threading.Event()
        release_db2 = threading.Event()

        def _blocked_inspect2(*args, **kwargs):
            del args, kwargs
            entered_db2.set()
            release_db2.wait(timeout=3.0)
            return {"state": "active"}

        cfg = WorkerConfig(
            worker_id="w-block",
            lease_seconds=6,
            heartbeat_interval_seconds=0.05,
            database_url=self._db_url,
        )

        def _fast_dispatcher(job_arg, *, heartbeat, database_url):
            del job_arg, heartbeat, database_url
            self.assertTrue(entered_db2.wait(timeout=1.5))
            return {"status": "completed"}

        hb_holder: list[JobLeaseHeartbeat] = []

        def _short_join_hb(**kwargs):
            kwargs["join_timeout_seconds"] = 0.15
            inst = JobLeaseHeartbeat(**kwargs)
            hb_holder.append(inst)
            return inst

        try:
            with mock.patch("jobs.queue.inspect_lease", side_effect=_blocked_inspect2):
                with self.assertRaises(HeartbeatShutdownError):
                    execute_claimed_job(
                        claimed,
                        config=cfg,
                        dispatcher=_fast_dispatcher,
                        heartbeat_factory=_short_join_hb,
                    )
        finally:
            release_db2.set()
            for inst in hb_holder:
                if inst.thread is not None:
                    inst.thread.join(timeout=2.0)
                self.assertFalse(inst.is_alive())


if __name__ == "__main__":
    unittest.main(verbosity=2)
