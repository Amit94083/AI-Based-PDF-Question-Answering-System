"""
Stage 6.5E Regression Tests — Job Dashboard and Status UI.

Verifies:
1. Local mode preserves synchronous UX: sidebar omits Background Jobs, jobs view shows local-mode info, zero DB calls.
2. PostgreSQL sidebar shows Background Jobs nav and active queue count badge; jobs page respects strict tenant isolation.
3. Background Jobs page, Dashboard queue panel, and My Documents cards render real progress/errors and handle Cancel & Retry cleanly.
4. `reset_user_session_state()` clears all new Stage 6.5E widget and filter keys.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import fitz
import streamlit as st
from alembic import command
from alembic.config import Config

from auth.service import AuthenticatedUser
import db.config as db_config
import db.models as db_models
import db.repositories as db_repos
import document_manager
from ui.components import sidebar as ui_sidebar
import ui.queue_service as ui_queue_service
import ui.services as ui_services
from ui.state import reset_user_session_state
from ui.views import dashboard as ui_dashboard
from ui.views import documents as ui_documents
from ui.views import jobs as ui_jobs


class _FakeUpload:
    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data
        self.size = len(data)

    def getvalue(self) -> bytes:
        return self._data


class _DummyCtx:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def _make_sample_pdf_bytes(num_pages: int = 2) -> bytes:
    doc = fitz.open()
    try:
        for idx in range(num_pages):
            page = doc.new_page()
            page.insert_text((72, 72), f"Stage 6.5E page {idx + 1} content.")
        return doc.tobytes()
    finally:
        doc.close()


class Stage6Step5EJobDashboardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_root = Path(tempfile.mkdtemp(prefix="stage6_step5e_"))
        self._orig_docs = document_manager.DOCUMENTS_FOLDER
        self._orig_data = document_manager.DOCUMENT_DATA_FOLDER
        document_manager.DOCUMENTS_FOLDER = self.tmp_root / "documents"
        document_manager.DOCUMENT_DATA_FOLDER = self.tmp_root / "document_data"
        document_manager.DOCUMENTS_FOLDER.mkdir(parents=True, exist_ok=True)
        document_manager.DOCUMENT_DATA_FOLDER.mkdir(parents=True, exist_ok=True)
        self.db_path = self.tmp_root / "test_stage6_5e.sqlite"
        self.db_url = f"sqlite:///{self.db_path.as_posix()}"

        alembic_cfg = Config(str(Path(document_manager.PROJECT_ROOT) / "alembic.ini"))
        alembic_cfg.set_main_option(
            "script_location",
            str(Path(document_manager.PROJECT_ROOT) / "migrations"),
        )
        alembic_cfg.set_main_option("sqlalchemy.url", self.db_url)
        with mock.patch.dict(os.environ, {"DATABASE_URL": self.db_url}, clear=False):
            db_config.reset_db_engine()
            command.upgrade(alembic_cfg, "head")
            db_config.reset_db_engine()

        with mock.patch.dict(
            os.environ,
            {"APP_STORAGE_MODE": "postgres", "DATABASE_URL": self.db_url},
            clear=False,
        ):
            with db_config.get_db_session() as session:
                alice = db_repos.get_or_provision_oidc_user(
                    session,
                    auth_provider="auth0",
                    external_subject="auth0|alice-65e",
                    email="alice.65e@example.com",
                    full_name="Alice Status",
                    email_verified=True,
                )
                bob = db_repos.get_or_provision_oidc_user(
                    session,
                    auth_provider="auth0",
                    external_subject="auth0|bob-65e",
                    email="bob.65e@example.com",
                    full_name="Bob Isolated",
                    email_verified=True,
                )
                self.alice_id = alice.id
                self.bob_id = bob.id

        self.active_uid = self.alice_id
        self.alice_user = AuthenticatedUser(
            id=self.alice_id,
            email="alice.65e@example.com",
            full_name="Alice Status",
            role="user",
            plan_tier="free",
            is_active=True,
            email_verified=True,
            auth_provider="auth0",
            external_subject="auth0|alice-65e",
        )
        self.bob_user = AuthenticatedUser(
            id=self.bob_id,
            email="bob.65e@example.com",
            full_name="Bob Isolated",
            role="user",
            plan_tier="free",
            is_active=True,
            email_verified=True,
            auth_provider="auth0",
            external_subject="auth0|bob-65e",
        )
        self.pdf_bytes = _make_sample_pdf_bytes(2)
        reset_user_session_state()

    def tearDown(self) -> None:
        reset_user_session_state()
        db_config.reset_db_engine()
        document_manager.DOCUMENTS_FOLDER = self._orig_docs
        document_manager.DOCUMENT_DATA_FOLDER = self._orig_data
        shutil.rmtree(self.tmp_root, ignore_errors=True)

    def _pg_patches(self):
        return (
            mock.patch.dict(
                os.environ,
                {"APP_STORAGE_MODE": "postgres", "DATABASE_URL": self.db_url},
                clear=False,
            ),
            mock.patch(
                "auth.service.require_authenticated_user",
                side_effect=lambda: (
                    self.alice_user if self.active_uid == self.alice_id else self.bob_user
                ),
            ),
        )

    def test_01_local_mode_sidebar_and_jobs_page_preserve_zero_db(self) -> None:
        nav_labels: list[str] = []
        captured_html: list[str] = []

        def _capture_button(label, **kwargs):
            nav_labels.append(str(label))
            return False

        with (
            mock.patch.dict(os.environ, {"APP_STORAGE_MODE": "local"}, clear=False),
            mock.patch.object(st, "sidebar", new=_DummyCtx()),
            mock.patch.object(st, "button", side_effect=_capture_button),
            mock.patch.object(st, "html", side_effect=lambda h, **kw: captured_html.append(str(h))),
            mock.patch.object(
                ui_sidebar,
                "get_queue_overview_for_user",
                side_effect=AssertionError("Must not query job queue in local mode"),
            ),
            mock.patch.object(
                ui_sidebar,
                "get_system_health",
                return_value={
                    "healthy": True,
                    "short_label": "Local Ready",
                    "gemini_live": "Unknown",
                    "openrouter_live": "Unknown",
                },
            ),
            mock.patch.object(
                ui_jobs,
                "list_document_jobs",
                side_effect=AssertionError("Must not list DB jobs in local mode"),
            ),
        ):
            st.session_state["conversations"] = {}
            ui_sidebar.render_sidebar([], current_user=None)
            ui_jobs.render_jobs_page([])

        self.assertNotIn("Background Jobs", nav_labels)
        self.assertTrue(any("Synchronous Local Mode Active" in h for h in captured_html))

    def test_02_pg_sidebar_and_jobs_page_visibility_filters_and_tenant_isolation(self) -> None:
        p_env, p_auth = self._pg_patches()
        with p_env, p_auth:
            # Alice uploads three PDFs in FIFO claim order: ready -> failed -> queued
            self.active_uid = self.alice_id
            alice_done_sub = ui_services.submit_pdf_for_background_processing(
                _FakeUpload("alice_ready.pdf", self.pdf_bytes)
            )
            with db_config.get_db_session() as session:
                q_job = db_repos.claim_next_processing_job(
                    session, worker_id="w-65e-run", lease_seconds=60
                )
                self.assertIsNotNone(q_job)
                self.assertEqual(q_job.document_id.hex, alice_done_sub["document"]["document_id"])
                db_repos.complete_ocr_index_job_for_worker(
                    session,
                    job_id=q_job.id,
                    worker_id="w-65e-run",
                    index_storage_key="vector_store/index_manifest.json",
                    chunks_storage_key="vector_store/chunks.gen1.json",
                    extracted_text_key="extracted_text.txt",
                    total_pages=2,
                    successful_pages=2,
                    failed_pages=0,
                    total_chunks=4,
                    vector_dimensions=384,
                )

            alice_fail_sub = ui_services.submit_pdf_for_background_processing(
                _FakeUpload("alice_failed.pdf", self.pdf_bytes)
            )
            with db_config.get_db_session() as session:
                f_job = db_repos.claim_next_processing_job(
                    session, worker_id="w-65e-fail", lease_seconds=60
                )
                self.assertIsNotNone(f_job)
                self.assertEqual(f_job.document_id.hex, alice_fail_sub["document"]["document_id"])
                db_repos.fail_or_retry_job(
                    session,
                    job_id=f_job.id,
                    worker_id="w-65e-fail",
                    error_code="PROVIDER_PERMANENT_ERROR",
                    error_summary="Invalid credential AIzaFakeSecret12345",
                    retryable=False,
                )
                doc_fail = db_repos.get_document_for_user(
                    session, alice_fail_sub["document"]["document_id"], self.alice_id
                )
                doc_fail.status = "failed"

            alice_q = ui_services.submit_pdf_for_background_processing(
                _FakeUpload("alice_queued.pdf", self.pdf_bytes)
            )

            sum_job = ui_services.enqueue_summary_job(
                alice_done_sub["document"]["document_id"], force_refresh=False
            )

            # Bob uploads a separate PDF that Alice must NEVER see
            self.active_uid = self.bob_id
            bob_sub = ui_services.submit_pdf_for_background_processing(
                _FakeUpload("bob_secret_doc.pdf", self.pdf_bytes)
            )
            self.assertNotEqual(bob_sub["document"]["document_id"], alice_q["document"]["document_id"])

            # Render as Alice
            self.active_uid = self.alice_id
            st.session_state["conversations"] = {}
            ready_docs = ui_services.fetch_all_documents()
            self.assertEqual([d["original_filename"] for d in ready_docs], ["alice_ready.pdf"])

            sidebar_buttons: list[str] = []
            sidebar_html: list[str] = []
            with (
                mock.patch.object(st, "sidebar", new=_DummyCtx()),
                mock.patch.object(st, "button", side_effect=lambda lbl, **kw: sidebar_buttons.append(str(lbl)) or False),
                mock.patch.object(st, "html", side_effect=lambda h, **kw: sidebar_html.append(str(h))),
                mock.patch.object(
                    ui_sidebar,
                    "get_system_health",
                    return_value={
                        "healthy": True,
                        "short_label": "Queue Ready",
                        "gemini_live": "Unknown",
                        "openrouter_live": "Unknown",
                    },
                ),
            ):
                ui_sidebar.render_sidebar(ready_docs, current_user=self.alice_user)

            self.assertIn("Background Jobs", sidebar_buttons)
            self.assertTrue(any("2 active" in h for h in sidebar_html))

            # Render Jobs page with filter All -> sees Alice's jobs, never Bob's, and redacts raw secret
            jobs_html: list[str] = []
            jobs_errors: list[str] = []
            with (
                mock.patch.object(st, "html", side_effect=lambda h, **kw: jobs_html.append(str(h))),
                mock.patch.object(st, "error", side_effect=lambda m, **kw: jobs_errors.append(str(m))),
                mock.patch.object(st, "button", return_value=False),
                mock.patch.object(st, "selectbox", side_effect=["All", "All"]),
            ):
                ui_jobs.render_jobs_page(ready_docs)

            joined_html = "\n".join(jobs_html)
            self.assertIn("alice_queued.pdf", joined_html)
            self.assertIn("alice_failed.pdf", joined_html)
            self.assertIn("Document Summary", joined_html)
            self.assertNotIn("bob_secret_doc.pdf", joined_html)
            self.assertNotIn("AIzaFakeSecret12345", joined_html)
            self.assertNotIn("AIzaFakeSecret12345", "\n".join(jobs_errors))
            self.assertTrue(any("API configuration is invalid" in e for e in jobs_errors))

            # Filter Failed + OCR & Index -> hides summary job and completed/queued jobs
            filtered_html: list[str] = []
            with (
                mock.patch.object(st, "html", side_effect=lambda h, **kw: filtered_html.append(str(h))),
                mock.patch.object(st, "error"),
                mock.patch.object(st, "button", return_value=False),
                mock.patch.object(st, "selectbox", side_effect=["Failed", "OCR & Index"]),
            ):
                ui_jobs.render_jobs_page(ready_docs)

            filtered_joined = "\n".join(filtered_html)
            self.assertIn("alice_failed.pdf", filtered_joined)
            self.assertNotIn("alice_queued.pdf", filtered_joined)
            self.assertNotIn(sum_job["job_id"][:8], filtered_joined)

    def test_03_jobs_dashboard_documents_cancel_retry_and_session_cleanup(self) -> None:
        p_env, p_auth = self._pg_patches()
        with p_env, p_auth:
            self.active_uid = self.alice_id
            f_sub = ui_services.submit_pdf_for_background_processing(
                _FakeUpload("retry_me.pdf", self.pdf_bytes)
            )
            f_job_id = f_sub["job"]["job_id"]

            with db_config.get_db_session() as session:
                claimed = db_repos.claim_next_processing_job(
                    session,
                    worker_id="w-65e-fail-2",
                    lease_seconds=60,
                )
                self.assertIsNotNone(claimed)
                self.assertEqual(claimed.id.hex, f_job_id)
                db_repos.fail_or_retry_job(
                    session,
                    job_id=claimed.id,
                    worker_id="w-65e-fail-2",
                    error_code="NETWORK_OR_TIMEOUT",
                    error_summary="Socket timed out",
                    retryable=False,
                )
                failed_doc = db_repos.get_document_for_user(
                    session, f_sub["document"]["document_id"], self.alice_id
                )
                failed_doc.status = "failed"

            q_sub = ui_services.submit_pdf_for_background_processing(
                _FakeUpload("cancel_me.pdf", self.pdf_bytes)
            )
            q_job_id = q_sub["job"]["job_id"]

            st.session_state["conversations"] = {}

            # 1) Click Cancel Job on Dashboard active queue card -> cancels queued job
            with (
                mock.patch.object(st, "html"),
                mock.patch.object(st, "error"),
                mock.patch.object(st, "progress"),
                mock.patch.object(st, "toast"),
                mock.patch.object(st, "rerun"),
                mock.patch.object(ui_dashboard, "render_pdf_upload_widget"),
                mock.patch.object(
                    st,
                    "button",
                    side_effect=lambda lbl, **kw: kw.get("key") == f"dash_cancel_job_{q_job_id}",
                ),
            ):
                ui_dashboard.render_dashboard([])

            cancelled_job = ui_services.get_job_status(q_job_id)
            self.assertEqual(cancelled_job["status"], "cancelled")

            # 2) Click Retry Processing on My Documents card -> creates a new queued job
            with (
                mock.patch.object(st, "html"),
                mock.patch.object(st, "error"),
                mock.patch.object(st, "caption"),
                mock.patch.object(st, "progress"),
                mock.patch.object(st, "toast"),
                mock.patch.object(st, "rerun"),
                mock.patch.object(st, "text_input", return_value=""),
                mock.patch.object(ui_documents, "render_pdf_upload_widget"),
                mock.patch.object(
                    st,
                    "button",
                    side_effect=lambda lbl, **kw: kw.get("key") == f"doc_card_retry_ocr_{f_job_id}",
                ),
            ):
                ui_documents.render_documents_page([])

            retry_doc_jobs = ui_services.list_document_jobs(f_sub["document"]["document_id"])
            self.assertEqual(len(retry_doc_jobs), 2)
            self.assertEqual(retry_doc_jobs[0]["status"], "queued")

            # 3) Click Job Dashboard navigation button -> sets current_page to "Background Jobs"
            with (
                mock.patch.object(st, "html"),
                mock.patch.object(st, "error"),
                mock.patch.object(st, "progress"),
                mock.patch.object(st, "rerun"),
                mock.patch.object(ui_dashboard, "render_pdf_upload_widget"),
                mock.patch.object(
                    st,
                    "button",
                    side_effect=lambda lbl, **kw: kw.get("key") == "dash_open_jobs",
                ),
            ):
                ui_dashboard.render_dashboard([])
            self.assertEqual(st.session_state.get("current_page"), "Background Jobs")

            # 4) Verify reset_user_session_state clears all Stage 6.5E keys
            st.session_state["jobs_status_filter"] = "Failed"
            st.session_state["jobs_type_filter"] = "Summary"
            st.session_state["jobs_cancel_abc"] = True
            st.session_state["docs_refresh_status"] = True
            st.session_state["dash_open_jobs"] = True
            st.session_state["doc_card_retry_ocr_xyz"] = True
            reset_user_session_state()
            for key_name in (
                "jobs_status_filter",
                "jobs_type_filter",
                "jobs_cancel_abc",
                "docs_refresh_status",
                "dash_open_jobs",
                "doc_card_retry_ocr_xyz",
            ):
                self.assertNotIn(key_name, st.session_state)


if __name__ == "__main__":
    unittest.main(verbosity=2)
