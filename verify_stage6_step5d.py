"""
Stage 6.5D Verification Suite: Background Document Summarization.

Tests:
- In PostgreSQL mode, Workspace summarization actions enqueue `summarize` jobs
  without running `summarize_document()` synchronously inside Streamlit.
- `force_refresh=True` option propagates cleanly.
- Duplicate active job suppression and active-job progress / Cancel / Refresh UI controls.
- Cancel and Retry actions update DB state cleanly via `ui/queue_service.py`.
- Local mode preserves synchronous `run_full_document_summary()`.
- End-to-end handoff: UI enqueues `summarize` -> Stage 6.4C worker `run_once()`
  completes summary -> Workspace renders completed summary.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
import uuid
from contextlib import nullcontext
from pathlib import Path
from unittest import mock

import pymupdf as fitz
import streamlit as st

import db.config as db_config
import document_manager
from auth.service import AuthenticatedUser
from db.models import Base, Document, ProcessingJob, User
from db.repositories import create_document
from jobs.runner import WorkerConfig, run_once
from ui import services as ui_services
from ui.state import reset_user_session_state
from ui.views import workspace as ui_workspace


def _make_pdf(path: Path, pages: int = 2) -> Path:
    doc = fitz.open()
    try:
        for idx in range(1, pages + 1):
            p = doc.new_page()
            p.insert_text((72, 72), f"Summary source page {idx} content")
        doc.save(str(path))
    finally:
        doc.close()
    return path


class Stage6Step5DBackgroundSummaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix="stage6_5d_"))
        self._orig_docs = document_manager.DOCUMENTS_FOLDER
        self._orig_data = document_manager.DOCUMENT_DATA_FOLDER
        document_manager.DOCUMENTS_FOLDER = self._tmp / "documents"
        document_manager.DOCUMENT_DATA_FOLDER = self._tmp / "document_data"
        document_manager.DOCUMENTS_FOLDER.mkdir(parents=True, exist_ok=True)
        document_manager.DOCUMENT_DATA_FOLDER.mkdir(parents=True, exist_ok=True)

        self._db_file = self._tmp / "summary_queue_test.db"
        self._db_url = f"sqlite:///{self._db_file.as_posix()}"
        db_config.reset_db_engine()
        engine = db_config.get_engine(self._db_url)
        Base.metadata.create_all(engine)

        self.uid1 = uuid.uuid4()
        self.did1 = uuid.uuid4()
        self.assigned_dir = document_manager.get_tenant_document_dir(self.uid1, self.did1.hex)
        self.assigned_dir.mkdir(parents=True, exist_ok=True)
        self.pdf_path = self.assigned_dir / f"{self.did1.hex}_notes.pdf"
        _make_pdf(self.pdf_path, pages=2)
        self.extracted_path = self.assigned_dir / "extracted_text.txt"
        self.extracted_path.write_text(
            "==== PAGE 1 ====\nReal analysis sequences.\n==== PAGE 2 ====\nRiemann series theorem.",
            encoding="utf-8",
        )

        with db_config.get_db_session(self._db_url) as session:
            session.add(
                User(
                    id=self.uid1,
                    email="sum_user@example.com",
                    password_hash="h",
                    full_name="Summary User",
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
                document_id=self.did1,
                original_filename="notes.pdf",
                pdf_storage_key=str(self.pdf_path),
                extracted_text_key=str(self.extracted_path),
                file_size_bytes=self.pdf_path.stat().st_size,
                sha256_hash="c" * 64,
                total_pages=2,
                successful_pages=2,
                failed_pages=0,
                total_chunks=2,
                status="completed",
            )

        self.doc_dict = {
            "document_id": self.did1.hex,
            "user_id": str(self.uid1),
            "original_filename": "notes.pdf",
            "pdf_path": str(self.pdf_path),
            "storage_dir": str(self.assigned_dir),
            "total_pages": 2,
            "total_chunks": 2,
            "status": "completed",
        }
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
            email="sum_user@example.com",
            full_name="Summary User",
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
            mock.patch("auth.service.require_authenticated_user", side_effect=self._auth_user),
        )

    def test_01_pg_summary_trigger_enqueues_without_sync_llm_and_supports_force_refresh(self) -> None:
        p_env, p_auth = self._pg_patches()
        st.session_state["trigger_full_summary"] = True
        st.session_state["force_refresh_summary"] = True

        with (
            p_env,
            p_auth,
            mock.patch.object(ui_workspace, "run_full_document_summary", side_effect=AssertionError("Sync summary must not run")),
            mock.patch("document_summarizer.summarize_document", side_effect=AssertionError("Summarizer must not run synchronously")),
            mock.patch.object(st, "rerun") as rerun_mock,
            mock.patch.object(st, "toast"),
            mock.patch.object(st, "html"),
            mock.patch.object(st, "markdown"),
            mock.patch.object(st, "container", return_value=nullcontext()),
            mock.patch.object(st, "columns", side_effect=lambda spec, **kw: [nullcontext() for _ in range(len(spec) if isinstance(spec, (list, tuple)) else int(spec))]),
            mock.patch.object(st, "button", return_value=False),
        ):
            ui_workspace._render_full_summary_panel(self.doc_dict)
            rerun_mock.assert_called_once()

        with db_config.get_db_session(self._db_url) as session:
            jobs = session.query(ProcessingJob).all()
            self.assertEqual(len(jobs), 1)
            self.assertEqual(jobs[0].job_type, "summarize")
            self.assertEqual(jobs[0].status, "queued")
            self.assertEqual(jobs[0].options_json, {"force_refresh": True})
            jid = jobs[0].id.hex

        # Second render shows active job panel (Cancel + Refresh), NOT Start/Regenerate,
        # and clicking Cancel transitions queued job -> cancelled.
        def _click_cancel(label, **kwargs):
            del kwargs
            return str(label) == "Cancel Summary Job"

        rendered_buttons: list[str] = []

        def _capture_buttons_only(label, **kwargs):
            del kwargs
            rendered_buttons.append(str(label))
            return False

        with (
            p_env,
            p_auth,
            mock.patch.object(st, "html"),
            mock.patch.object(st, "info"),
            mock.patch.object(st, "progress"),
            mock.patch.object(st, "container", return_value=nullcontext()),
            mock.patch.object(st, "columns", side_effect=lambda spec, **kw: [nullcontext() for _ in range(len(spec) if isinstance(spec, (list, tuple)) else int(spec))]),
            mock.patch.object(st, "button", side_effect=_capture_buttons_only),
        ):
            ui_workspace._render_full_summary_panel(self.doc_dict)
        self.assertIn("Cancel Summary Job", rendered_buttons)
        self.assertIn("Refresh Status", rendered_buttons)
        self.assertNotIn("Summarize Entire Document", rendered_buttons)
        self.assertNotIn("Regenerate", rendered_buttons)

        with (
            p_env,
            p_auth,
            mock.patch.object(st, "html"),
            mock.patch.object(st, "info"),
            mock.patch.object(st, "progress"),
            mock.patch.object(st, "toast"),
            mock.patch.object(st, "rerun"),
            mock.patch.object(st, "container", return_value=nullcontext()),
            mock.patch.object(st, "columns", side_effect=lambda spec, **kw: [nullcontext() for _ in range(len(spec) if isinstance(spec, (list, tuple)) else int(spec))]),
            mock.patch.object(st, "button", side_effect=_click_cancel),
        ):
            ui_workspace._render_full_summary_panel(self.doc_dict)

        with p_env, p_auth:
            st_after = ui_services.get_job_status(jid)
            assert st_after is not None
            self.assertEqual(st_after["status"], "cancelled")

            # Retrying via UI button creates a fresh queued summarize job
            with (
                mock.patch.object(st, "html"),
                mock.patch.object(st, "info"),
                mock.patch.object(st, "toast"),
                mock.patch.object(st, "rerun"),
                mock.patch.object(st, "container", return_value=nullcontext()),
                mock.patch.object(st, "columns", side_effect=lambda spec, **kw: [nullcontext() for _ in range(len(spec) if isinstance(spec, (list, tuple)) else int(spec))]),
                mock.patch.object(st, "button", side_effect=lambda lbl, **kw: str(lbl) == "Retry Background Summary"),
            ):
                ui_workspace._render_full_summary_panel(self.doc_dict)
            active_again = ui_services.get_active_job_for_document(self.did1.hex, "summarize")
            assert active_again is not None
            self.assertEqual(active_again["status"], "queued")
            self.assertNotEqual(active_again["job_id"], jid)

    def test_02_local_mode_preserves_synchronous_summarization(self) -> None:
        st.session_state["trigger_full_summary"] = True
        st.session_state["force_refresh_summary"] = False
        sync_result = {
            "status": "completed",
            "final_summary": "1. Overview\nLocal synchronous summary completed on Page 1.",
            "actual_total_pages": 2,
            "summarized_pages_count": 2,
            "total_batches": 1,
            "completed_batches": 1,
            "final_provider": "Gemini",
            "batches": [],
        }
        with (
            mock.patch.dict(os.environ, {"APP_STORAGE_MODE": "local"}, clear=False),
            mock.patch.object(ui_workspace, "enqueue_summary_job", side_effect=AssertionError("Must not enqueue in local mode")),
            mock.patch.object(ui_workspace, "run_full_document_summary", return_value=sync_result) as sync_mock,
            mock.patch.object(
                ui_workspace,
                "inspect_document_coverage",
                return_value={
                    "source_mode": "extracted_text.txt",
                    "actual_total_pages": 2,
                    "covered_page_numbers": [1, 2],
                    "failed_pages": [],
                    "empty_pages": [],
                    "total_words": 50,
                    "coverage_complete": True,
                },
            ),
            mock.patch.object(ui_workspace, "get_cached_document_summary", return_value=None),
            mock.patch.object(ui_workspace, "_render_copy_button"),
            mock.patch.object(st, "html"),
            mock.patch.object(st, "markdown"),
            mock.patch.object(st, "progress", return_value=mock.MagicMock()),
            mock.patch.object(st, "empty", return_value=mock.MagicMock()),
            mock.patch.object(st, "spinner", return_value=nullcontext()),
            mock.patch.object(st, "toast"),
            mock.patch.object(st, "caption"),
            mock.patch.object(st, "container", return_value=nullcontext()),
            mock.patch.object(st, "columns", side_effect=lambda spec, **kw: [nullcontext() for _ in range(len(spec) if isinstance(spec, (list, tuple)) else int(spec))]),
            mock.patch.object(st, "button", return_value=False),
        ):
            ui_workspace._render_full_summary_panel(self.doc_dict)
            sync_mock.assert_called_once()

    def test_03_end_to_end_queued_summary_completed_by_worker_and_rendered(self) -> None:
        p_env, p_auth = self._pg_patches()
        with p_env, p_auth:
            job_dto = ui_services.enqueue_summary_job(self.did1.hex, force_refresh=False)
            self.assertEqual(job_dto["status"], "queued")

        fake_summary_payload = {
            "document_id": self.did1.hex,
            "status": "completed",
            "fingerprint": "doc=1|pdf=abc|txt=def",
            "final_summary": "1. Core Overview\nCovers real sequences and Riemann series (Page 1, Page 2).",
            "actual_total_pages": 2,
            "summarized_pages_count": 2,
            "total_batches": 1,
            "completed_batches": 1,
            "batches": [
                {
                    "batch_index": 1,
                    "page_start": 1,
                    "page_end": 2,
                    "status": "completed",
                    "word_count": 10,
                    "summary": "Batch summary on Page 1–2.",
                }
            ],
        }

        def _fake_summarize(storage_dir, **kwargs):
            del kwargs
            (Path(storage_dir) / "summary_cache.json").write_text(
                json.dumps(fake_summary_payload),
                encoding="utf-8",
            )
            return fake_summary_payload

        cfg = WorkerConfig(
            worker_id="w-65d-e2e",
            lease_seconds=30,
            heartbeat_interval_seconds=5.0,
            database_url=self._db_url,
        )
        with mock.patch("document_summarizer.summarize_document", side_effect=_fake_summarize):
            outcome = run_once(cfg, reclaim=False)
        self.assertEqual(outcome, "completed")

        with db_config.get_db_session(self._db_url) as session:
            doc_row = session.get(Document, self.did1)
            assert doc_row is not None
            self.assertEqual(doc_row.summary_status, "completed")
            self.assertIn("Riemann series", str(doc_row.final_summary))

        # Workspace panel now renders the completed summary cleanly
        rendered_md: list[str] = []
        with (
            p_env,
            p_auth,
            mock.patch.object(ui_workspace, "_render_copy_button"),
            mock.patch.object(st, "html"),
            mock.patch.object(st, "markdown", side_effect=lambda txt, **kw: rendered_md.append(str(txt))),
            mock.patch.object(st, "metric"),
            mock.patch.object(st, "caption"),
            mock.patch.object(st, "expander", return_value=nullcontext()),
            mock.patch.object(st, "container", return_value=nullcontext()),
            mock.patch.object(st, "columns", side_effect=lambda spec, **kw: [nullcontext() for _ in range(len(spec) if isinstance(spec, (list, tuple)) else int(spec))]),
            mock.patch.object(st, "button", return_value=False),
        ):
            ui_workspace._render_full_summary_panel(self.doc_dict)

        self.assertTrue(any("Riemann series" in m for m in rendered_md))


if __name__ == "__main__":
    unittest.main(verbosity=2)
