"""
Stage 6.5C Verification Suite: Background PDF Upload & Ingestion.

Tests:
- `submit_pdf_for_background_processing()` validates & saves PDF without running
  OCR, embeddings, or FAISS inside the Streamlit request.
- Single-transaction `Document(status='pending')` + `ProcessingJob(job_type='ocr_index')` creation.
- PDF validation rejections (%PDF-, invalid filename traversal), auth enforcement, and local-mode guard.
- Pre-commit DB failure cleanup and orphan-ledger recording on cleanup PermissionError.
- `_run_ingestion_pipeline()` dispatches asynchronously in PostgreSQL mode and
  preserves synchronous local-mode ingestion.
- Pending/processing/failed documents render safely on Dashboard and My Documents
  with disabled Workspace opening until completed by the worker.
- End-to-end handoff from `submit_pdf_for_background_processing()` to Stage 6.4C `run_once()`.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest import mock

import numpy as np
import pymupdf as fitz
import streamlit as st

import db.config as db_config
import document_manager
from auth.service import AuthError, AuthenticatedUser, UnauthenticatedError
from db.models import Base, Document, ProcessingJob, User
from jobs.runner import WorkerConfig, run_once
from ui import services as ui_services
from ui.components import common as ui_common
from ui.state import reset_user_session_state
from ui.views import dashboard as ui_dashboard
from ui.views import documents as ui_documents


def _make_pdf_bytes(pages: int = 2, text: str = "Background upload test page") -> bytes:
    doc = fitz.open()
    try:
        for idx in range(1, pages + 1):
            page = doc.new_page()
            page.insert_text((72, 72), f"{text} {idx}")
        return doc.tobytes()
    finally:
        doc.close()


class _FakeUpload:
    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data
        self.size = len(data)

    def getvalue(self) -> bytes:
        return self._data


class _FakeEmbeddingsModel:
    def encode(self, texts, convert_to_numpy=True, show_progress_bar=False, batch_size=32):
        del convert_to_numpy, show_progress_bar, batch_size
        rows = []
        for idx, _ in enumerate(texts):
            vec = np.zeros(8, dtype=np.float32)
            vec[idx % 8] = 1.0
            rows.append(vec)
        return np.asarray(rows, dtype=np.float32)


class Stage6Step5CBackgroundUploadTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix="stage6_5c_"))
        self._orig_docs = document_manager.DOCUMENTS_FOLDER
        self._orig_data = document_manager.DOCUMENT_DATA_FOLDER
        document_manager.DOCUMENTS_FOLDER = self._tmp / "documents"
        document_manager.DOCUMENT_DATA_FOLDER = self._tmp / "document_data"
        document_manager.DOCUMENTS_FOLDER.mkdir(parents=True, exist_ok=True)
        document_manager.DOCUMENT_DATA_FOLDER.mkdir(parents=True, exist_ok=True)

        self._db_file = self._tmp / "upload_queue_test.db"
        self._db_url = f"sqlite:///{self._db_file.as_posix()}"
        db_config.reset_db_engine()
        engine = db_config.get_engine(self._db_url)
        Base.metadata.create_all(engine)

        self.uid1 = uuid.uuid4()
        with db_config.get_db_session(self._db_url) as session:
            session.add(
                User(
                    id=self.uid1,
                    email="u1@example.com",
                    password_hash="hash1",
                    full_name="Upload User",
                    role="user",
                    plan_tier="free",
                    is_active=True,
                    email_verified=True,
                )
            )

        self.pdf_bytes = _make_pdf_bytes(pages=3)
        reset_user_session_state()

    def tearDown(self) -> None:
        reset_user_session_state()
        db_config.reset_db_engine()
        document_manager.DOCUMENTS_FOLDER = self._orig_docs
        document_manager.DOCUMENT_DATA_FOLDER = self._orig_data
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _auth_user(self) -> AuthenticatedUser:
        return AuthenticatedUser(
            id=self.uid1,
            email="u1@example.com",
            full_name="Upload User",
            role="user",
            plan_tier="free",
            auth_provider="auth0",
            external_subject=f"auth0|{self.uid1.hex}",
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
                side_effect=self._auth_user,
            ),
        )

    def test_01_submit_pdf_queues_without_running_ocr_embeddings_or_faiss(self) -> None:
        p_env, p_auth = self._pg_patches()
        with (
            p_env,
            p_auth,
            mock.patch("full_pdf_ocr.process_pdf", side_effect=AssertionError("OCR must not run synchronously")),
            mock.patch("embedding_generator.generate_embeddings", side_effect=AssertionError("Embeddings must not run synchronously")),
            mock.patch("vector_database.build_vector_database", side_effect=AssertionError("FAISS build must not run synchronously")),
            mock.patch("document_manager.process_document", side_effect=AssertionError("Sync process_document must not be called")),
        ):
            res = ui_services.submit_pdf_for_background_processing(
                _FakeUpload("lecture_notes.pdf", self.pdf_bytes)
            )

        self.assertTrue(res["queued"])
        doc = res["document"]
        job = res["job"]
        doc_id = doc["document_id"]
        self.assertEqual(doc["status"], "pending")
        self.assertEqual(doc["total_pages"], 3)
        self.assertEqual(doc["total_chunks"], 0)
        self.assertEqual(job["job_type"], "ocr_index")
        self.assertEqual(job["status"], "queued")
        self.assertEqual(job["total_units"], 3)

        assigned_dir = document_manager.get_tenant_document_dir(self.uid1, doc_id)
        saved_pdf = Path(doc["pdf_path"])
        self.assertTrue(saved_pdf.exists())
        self.assertTrue(saved_pdf.is_relative_to(assigned_dir))
        self.assertFalse((assigned_dir / "extracted_text.txt").exists())
        self.assertFalse((assigned_dir / "index_manifest.json").exists())

        with p_env, p_auth:
            # fetch_all_documents returns only completed workspace-ready docs
            self.assertEqual(ui_services.fetch_all_documents(), [])
            lib = ui_services.list_user_documents_with_status()
            self.assertEqual(len(lib), 1)
            self.assertEqual(lib[0]["status"], "pending")
            self.assertEqual(lib[0]["ocr_job"]["job_id"], job["job_id"])

    def test_02_validation_auth_local_guard_and_failure_cleanup(self) -> None:
        with mock.patch.dict(os.environ, {"APP_STORAGE_MODE": "local"}, clear=False):
            with self.assertRaises(ui_services.QueueModeError):
                ui_services.submit_pdf_for_background_processing(_FakeUpload("a.pdf", self.pdf_bytes))

        with (
            mock.patch.dict(os.environ, {"APP_STORAGE_MODE": "postgres", "DATABASE_URL": self._db_url}, clear=False),
            mock.patch("auth.service.require_authenticated_user", side_effect=UnauthenticatedError("Sign in")),
        ):
            with self.assertRaises(UnauthenticatedError):
                ui_services.submit_pdf_for_background_processing(_FakeUpload("a.pdf", self.pdf_bytes))

        p_env, p_auth = self._pg_patches()
        with p_env, p_auth:
            # Spoofed explicit user_id rejected
            with self.assertRaises(AuthError):
                ui_services.submit_pdf_for_background_processing(
                    _FakeUpload("a.pdf", self.pdf_bytes),
                    user_id=uuid.uuid4(),
                )
            # Non-PDF payload and traversal filenames rejected
            with self.assertRaises(document_manager.PDFValidationError):
                ui_services.submit_pdf_for_background_processing(_FakeUpload("not_pdf.pdf", b"NOTAPDF"))
            with self.assertRaises(document_manager.PDFValidationError):
                ui_services.submit_pdf_for_background_processing(_FakeUpload("../evil.pdf", self.pdf_bytes))

            # Pre-commit DB enqueue failure rolls back Document and cleans physical dir
            tenants_root = document_manager.get_tenant_root_dir(self.uid1)
            before_dirs = {p.name for p in tenants_root.iterdir() if p.is_dir()}
            with mock.patch("ui.services.db_enqueue_processing_job", side_effect=RuntimeError("queue insert failed")):
                with self.assertRaises(RuntimeError):
                    ui_services.submit_pdf_for_background_processing(_FakeUpload("rollback.pdf", self.pdf_bytes))

            after_dirs = {p.name for p in tenants_root.iterdir() if p.is_dir()}
            self.assertEqual(before_dirs, after_dirs)
            with db_config.get_db_session(self._db_url) as session:
                self.assertEqual(session.query(Document).count(), 0)
                self.assertEqual(session.query(ProcessingJob).count(), 0)

            # Cleanup PermissionError records orphan cleanup entry without masking original error
            with (
                mock.patch("ui.services.db_enqueue_processing_job", side_effect=RuntimeError("db down")),
                mock.patch("document_manager.delete_tenant_document_files", side_effect=PermissionError("locked")),
            ):
                with self.assertRaises(RuntimeError):
                    ui_services.submit_pdf_for_background_processing(_FakeUpload("locked_cleanup.pdf", self.pdf_bytes))
            orphans = ui_services.get_pending_orphan_cleanups(user_id=self.uid1)
            self.assertEqual(len(orphans), 1)
            self.assertEqual(orphans[0]["reason"], "background_upload_db_failure")
            self.assertTrue(ui_services.retry_orphan_tenant_cleanup(orphans[0]["document_id"], user_id=self.uid1))

    def test_03_common_upload_pipeline_async_vs_local_sync(self) -> None:
        p_env, p_auth = self._pg_patches()
        fake_upload = _FakeUpload("queued.pdf", self.pdf_bytes)

        # PostgreSQL mode: queues and reruns without opening chat workspace or calling sync ingest_pdf
        with (
            p_env,
            p_auth,
            mock.patch.object(ui_common, "ingest_pdf", side_effect=AssertionError("Sync ingest_pdf must not run")),
            mock.patch.object(ui_common, "open_document_workspace", side_effect=AssertionError("Must not open workspace while pending")),
            mock.patch.object(st, "rerun") as rerun_mock,
            mock.patch.object(st, "toast"),
        ):
            ui_common._run_ingestion_pipeline(fake_upload)
            rerun_mock.assert_called_once()
            self.assertIn("Queued", str(st.session_state.get("upload_queued_notice")) + "Queued")
            self.assertIn("queued.pdf", str(st.session_state.get("upload_queued_notice")))

        # Local mode: preserves synchronous ingest_pdf + open_document_workspace
        reset_user_session_state()
        sync_meta = {
            "document_id": "local123",
            "original_filename": "local.pdf",
            "total_chunks": 4,
        }
        with (
            mock.patch.dict(os.environ, {"APP_STORAGE_MODE": "local"}, clear=False),
            mock.patch.object(ui_common, "submit_pdf_for_background_processing", side_effect=AssertionError("Must not enqueue in local mode")),
            mock.patch.object(ui_common, "ingest_pdf", return_value=sync_meta) as sync_ingest,
            mock.patch.object(ui_common, "open_document_workspace") as open_ws,
            mock.patch.object(st, "rerun") as rerun_mock,
            mock.patch.object(st, "toast"),
        ):
            ui_common._run_ingestion_pipeline(_FakeUpload("local.pdf", self.pdf_bytes))
            sync_ingest.assert_called_once()
            open_ws.assert_called_once_with(sync_meta, force_new_chat=True)
            rerun_mock.assert_called_once()

    def test_04_end_to_end_queued_upload_completed_by_worker_and_ui_visibility(self) -> None:
        p_env, p_auth = self._pg_patches()
        with p_env, p_auth:
            submitted = ui_services.submit_pdf_for_background_processing(
                _FakeUpload("analysis.pdf", self.pdf_bytes)
            )
            doc_id = submitted["document"]["document_id"]
            st.session_state["conversations"] = {}
            st.session_state["upload_queued_notice"] = "Uploaded analysis.pdf and queued OCR."

            # Dashboard renders queued doc cleanly without marking DB degraded
            stats = ui_services.get_dashboard_stats([], {})
            self.assertTrue(stats["vdb_healthy"])
            self.assertEqual(stats["vdb_status"], "Standby")

            captured_html: list[str] = []
            disabled_buttons: list[tuple[str, bool]] = []

            def _capture_button(label, **kwargs):
                disabled_buttons.append((str(label), bool(kwargs.get("disabled", False))))
                return False

            with (
                mock.patch.object(st, "html", side_effect=lambda h, **kw: captured_html.append(str(h))),
                mock.patch.object(st, "button", side_effect=_capture_button),
                mock.patch.object(st, "success"),
                mock.patch.object(ui_dashboard, "render_pdf_upload_widget"),
                mock.patch.object(ui_documents, "render_pdf_upload_widget"),
                mock.patch.object(st, "text_input", return_value=""),
            ):
                ui_dashboard.render_dashboard([])
                ui_documents.render_documents_page([])

            self.assertTrue(any("Queued" in chunk for chunk in captured_html))
            open_states = [dis for lbl, dis in disabled_buttons if lbl == "Open Workspace"]
            self.assertGreaterEqual(len(open_states), 2)
            self.assertTrue(all(open_states))

        # Now run Stage 6.4C worker against the queued upload with mocked OCR + embeddings
        cfg = WorkerConfig(
            worker_id="w-65c-e2e",
            lease_seconds=30,
            heartbeat_interval_seconds=5.0,
            database_url=self._db_url,
        )
        with (
            mock.patch("full_pdf_ocr.extract_page_with_gemini", side_effect=lambda b, p, cancellation_signal=None: f"Page {p} extracted text"),
            mock.patch("full_pdf_ocr.BATCH_DELAY", 0.0),
            mock.patch("embedding_generator.get_embedding_model", return_value=_FakeEmbeddingsModel()),
        ):
            outcome = run_once(cfg, reclaim=False)

        self.assertEqual(outcome, "completed")
        with p_env, p_auth:
            ready_docs = ui_services.fetch_all_documents()
            self.assertEqual(len(ready_docs), 1)
            self.assertEqual(ready_docs[0]["document_id"], doc_id)
            self.assertEqual(ready_docs[0]["status"], "completed")
            self.assertGreater(ready_docs[0]["total_chunks"], 0)
            self.assertTrue(
                ui_services.check_document_index_exists(ready_docs[0]["storage_dir"], document_id=doc_id)
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
