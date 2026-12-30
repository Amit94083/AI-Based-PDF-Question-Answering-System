"""
Stage 6.5F Regression Tests — Document Lifecycle and Race-Condition Hardening.

Verifies:
1. Deleting a document with active jobs cancels/removes jobs, deletes DB/files, invalidates vector cache, and clears document state.
2. Deleting a document mid-flight while a worker holds a running job causes clean `"deleted"` exit without recreating files or corrupting DB state.
3. Stale UI races (cancelling a just-completed job, deleting an already-deleted document, duplicate retry) recover gracefully via toast + rerun without errors.
4. Refreshing Workspace after external deletion or empty document library reconciles `selected_document_id`, `active_conversation_id`, conversations, and pending triggers cleanly.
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
import db.repositories as db_repos
import document_manager
from jobs.queue import claim_next_job
from jobs.runner import WorkerConfig, execute_claimed_job
import ui.services as ui_services
from ui.state import (
    create_conversation,
    init_session_state,
    reconcile_workspace_state,
    reset_user_session_state,
)
from ui.views import dashboard as ui_dashboard
from ui.views import documents as ui_documents
from ui.views import jobs as ui_jobs
from ui.views import workspace as ui_workspace
import vector_database


class _FakeUpload:
    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data
        self.size = len(data)

    def getvalue(self) -> bytes:
        return self._data


def _make_sample_pdf_bytes(num_pages: int = 2) -> bytes:
    doc = fitz.open()
    try:
        for idx in range(num_pages):
            page = doc.new_page()
            page.insert_text((72, 72), f"Stage 6.5F page {idx + 1} theorem content.")
        return doc.tobytes()
    finally:
        doc.close()


class Stage6Step5FLifecycleAndRaceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_root = Path(tempfile.mkdtemp(prefix="stage6_step5f_"))
        self._orig_docs = document_manager.DOCUMENTS_FOLDER
        self._orig_data = document_manager.DOCUMENT_DATA_FOLDER
        document_manager.DOCUMENTS_FOLDER = self.tmp_root / "documents"
        document_manager.DOCUMENT_DATA_FOLDER = self.tmp_root / "document_data"
        document_manager.DOCUMENTS_FOLDER.mkdir(parents=True, exist_ok=True)
        document_manager.DOCUMENT_DATA_FOLDER.mkdir(parents=True, exist_ok=True)

        self.db_path = self.tmp_root / "test_stage6_5f.sqlite"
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
                    external_subject="auth0|alice-65f",
                    email="alice.65f@example.com",
                    full_name="Alice Lifecycle",
                    email_verified=True,
                )
                self.alice_id = alice.id

        self.alice_user = AuthenticatedUser(
            id=self.alice_id,
            email="alice.65f@example.com",
            full_name="Alice Lifecycle",
            role="user",
            plan_tier="free",
            is_active=True,
            email_verified=True,
            auth_provider="auth0",
            external_subject="auth0|alice-65f",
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
                return_value=self.alice_user,
            ),
        )

    def test_01_delete_active_job_document_invalidates_vector_cache_and_clears_state(self) -> None:
        p_env, p_auth = self._pg_patches()
        with p_env, p_auth:
            init_session_state(user_id=self.alice_id)
            submitted = ui_services.submit_pdf_for_background_processing(
                _FakeUpload("active_delete.pdf", self.pdf_bytes)
            )
            doc_id = submitted["document"]["document_id"]
            assigned_dir = Path(submitted["document"]["storage_dir"])
            self.assertTrue(assigned_dir.exists())

            st.session_state["selected_document_id"] = doc_id
            st.session_state["viewer_page"] = {doc_id: 2}
            st.session_state["pending_question"] = "Should clear on delete"
            st.session_state["pending_delete_doc_id"] = doc_id
            st.session_state[f"ws_mode_seg_{doc_id}"] = "summary"
            st.session_state["workspace_doc_switcher"] = doc_id

            warnings_shown: list[str] = []
            with (
                mock.patch.object(st, "html"),
                mock.patch.object(st, "caption"),
                mock.patch.object(st, "progress"),
                mock.patch.object(st, "warning", side_effect=lambda m, **kw: warnings_shown.append(str(m))),
                mock.patch.object(st, "toast"),
                mock.patch.object(st, "rerun"),
                mock.patch.object(st, "text_input", return_value=""),
                mock.patch.object(ui_documents, "render_pdf_upload_widget"),
                mock.patch.object(
                    vector_database,
                    "invalidate_vector_database_cache",
                    wraps=vector_database.invalidate_vector_database_cache,
                ) as inv_vec_mock,
                mock.patch.object(
                    st,
                    "button",
                    side_effect=lambda lbl, **kw: kw.get("key") == f"doc_card_confirm_del_{doc_id}",
                ),
            ):
                ui_documents.render_documents_page([])

            self.assertTrue(any("active background job" in w.lower() for w in warnings_shown))
            self.assertGreaterEqual(inv_vec_mock.call_count, 1)
            self.assertFalse(assigned_dir.exists())
            self.assertEqual(ui_services.list_user_documents_with_status(), [])
            self.assertEqual(ui_services.list_document_jobs(), [])
            self.assertIsNone(st.session_state.get("selected_document_id"))
            self.assertNotIn(doc_id, st.session_state.get("viewer_page", {}))
            self.assertNotIn("workspace_doc_switcher", st.session_state)
            self.assertNotIn(f"ws_mode_seg_{doc_id}", st.session_state)
            self.assertIsNone(st.session_state.get("pending_question"))
            self.assertIsNone(st.session_state.get("pending_delete_doc_id"))

    def test_02_worker_running_when_document_deleted_mid_flight_aborts_cleanly(self) -> None:
        p_env, p_auth = self._pg_patches()
        with p_env, p_auth:
            submitted = ui_services.submit_pdf_for_background_processing(
                _FakeUpload("midflight_delete.pdf", self.pdf_bytes)
            )
            doc_id = submitted["document"]["document_id"]
            assigned_dir = Path(submitted["document"]["storage_dir"])

            claimed = claim_next_job(
                "w-65f-midflight",
                lease_seconds=60,
                database_url=self.db_url,
            )
            self.assertIsNotNone(claimed)
            assert claimed is not None

            def _delete_during_dispatch(job, *, heartbeat, database_url=None):
                del job, heartbeat, database_url
                removed = ui_services.remove_document(doc_id)
                self.assertTrue(removed)
                raise FileNotFoundError("Assigned directory deleted mid-flight.")

            cfg = WorkerConfig(
                worker_id="w-65f-midflight",
                lease_seconds=60,
                heartbeat_interval_seconds=5.0,
                database_url=self.db_url,
            )
            outcome = execute_claimed_job(
                claimed,
                config=cfg,
                dispatcher=_delete_during_dispatch,
            )

            self.assertEqual(outcome, "deleted")
            self.assertFalse(assigned_dir.exists())
            self.assertEqual(ui_services.list_user_documents_with_status(), [])
            self.assertEqual(ui_services.list_document_jobs(), [])

    def test_03_stale_cancel_and_double_delete_races_recover_without_errors(self) -> None:
        p_env, p_auth = self._pg_patches()
        with p_env, p_auth:
            sub = ui_services.submit_pdf_for_background_processing(
                _FakeUpload("completed_race.pdf", self.pdf_bytes)
            )
            doc_id = sub["document"]["document_id"]
            job_id = sub["job"]["job_id"]

            # Worker finishes the job cleanly before stale tab clicks Cancel
            with db_config.get_db_session() as session:
                claimed = db_repos.claim_next_processing_job(
                    session, worker_id="w-65f-race", lease_seconds=60
                )
                self.assertIsNotNone(claimed)
                db_repos.complete_ocr_index_job_for_worker(
                    session,
                    job_id=claimed.id,
                    worker_id="w-65f-race",
                    total_pages=2,
                    successful_pages=2,
                    failed_pages=0,
                    total_chunks=3,
                    vector_dimensions=384,
                )

            jobs_errors: list[str] = []
            jobs_toasts: list[str] = []
            with (
                mock.patch.object(st, "html"),
                mock.patch.object(st, "progress"),
                mock.patch.object(st, "caption"),
                mock.patch.object(st, "selectbox", side_effect=["All", "All"]),
                mock.patch.object(st, "error", side_effect=lambda m, **kw: jobs_errors.append(str(m))),
                mock.patch.object(st, "toast", side_effect=lambda m, **kw: jobs_toasts.append(str(m))),
                mock.patch.object(st, "rerun") as rerun_mock,
                mock.patch.object(
                    st,
                    "button",
                    side_effect=lambda lbl, **kw: kw.get("key") == f"jobs_cancel_{job_id}",
                ),
            ):
                # Force stale card rendering where button key matches completed job_id
                with mock.patch.object(
                    ui_jobs,
                    "list_document_jobs",
                    return_value=[
                        {
                            **sub["job"],
                            "document_name": "completed_race.pdf",
                            "is_active": True,
                            "is_cancelling": False,
                        }
                    ],
                ):
                    ui_jobs.render_jobs_page([])

            self.assertEqual(jobs_errors, [])
            self.assertGreaterEqual(len(jobs_toasts), 1)
            rerun_mock.assert_called_once()

            # Simulate stale tab deleting right after card render:
            # 1) Rendering with a stale list item whose DB doc disappeared skips gracefully without crashing.
            self.assertTrue(ui_services.remove_document(doc_id))
            st.session_state["pending_delete_doc_id"] = doc_id
            stale_doc_item = {
                "document_id": doc_id,
                "original_filename": "completed_race.pdf",
                "total_pages": 2,
                "total_chunks": 3,
                "status": "completed",
                "created_at": sub["document"]["created_at"],
                "ocr_job": None,
                "summary_job": None,
            }
            with (
                mock.patch.object(st, "html"),
                mock.patch.object(st, "caption"),
                mock.patch.object(st, "progress"),
                mock.patch.object(st, "text_input", return_value=""),
                mock.patch.object(ui_documents, "render_pdf_upload_widget"),
                mock.patch.object(
                    ui_documents,
                    "list_user_documents_with_status",
                    return_value=[stale_doc_item],
                ),
            ):
                ui_documents.render_documents_page([])

            # 2) Card rendered while doc existed, then Confirm Delete fires after another tab deleted the doc.
            st.session_state["pending_delete_doc_id"] = doc_id
            doc_errors: list[str] = []
            doc_toasts: list[str] = []
            with (
                mock.patch.object(st, "html"),
                mock.patch.object(st, "caption"),
                mock.patch.object(st, "progress"),
                mock.patch.object(st, "text_input", return_value=""),
                mock.patch.object(ui_documents, "render_pdf_upload_widget"),
                mock.patch.object(
                    ui_documents,
                    "list_user_documents_with_status",
                    return_value=[stale_doc_item],
                ),
                mock.patch.object(ui_documents, "format_file_size", return_value="12.0 KB"),
                mock.patch.object(ui_documents, "check_document_index_exists", return_value=True),
                mock.patch.object(st, "error", side_effect=lambda m, **kw: doc_errors.append(str(m))),
                mock.patch.object(st, "toast", side_effect=lambda m, **kw: doc_toasts.append(str(m))),
                mock.patch.object(st, "rerun") as doc_rerun_mock,
                mock.patch.object(
                    st,
                    "button",
                    side_effect=lambda lbl, **kw: kw.get("key") == f"doc_card_confirm_del_{doc_id}",
                ),
            ):
                ui_documents.render_documents_page([])

            self.assertEqual(doc_errors, [])
            self.assertTrue(any("already removed" in t.lower() for t in doc_toasts))
            doc_rerun_mock.assert_called_once()
            self.assertIsNone(st.session_state.get("pending_delete_doc_id"))

            # Verify friendly race error formatting
            self.assertIn(
                "no longer available",
                ui_services.format_friendly_error(db_repos.OwnershipViolationError("gone")).lower(),
            )
            self.assertIn(
                "already queued or running",
                ui_services.format_friendly_error(db_repos.DuplicateActiveJobError("dup")).lower(),
            )

    def test_04_workspace_reconciliation_after_external_delete_and_empty_library(self) -> None:
        p_env, p_auth = self._pg_patches()
        with p_env, p_auth:
            sub1 = ui_services.submit_pdf_for_background_processing(
                _FakeUpload("doc1.pdf", self.pdf_bytes)
            )
            sub2 = ui_services.submit_pdf_for_background_processing(
                _FakeUpload("doc2.pdf", self.pdf_bytes)
            )
            d1_id = sub1["document"]["document_id"]
            d2_id = sub2["document"]["document_id"]

            with db_config.get_db_session() as session:
                for idx in (1, 2):
                    c = db_repos.claim_next_processing_job(
                        session, worker_id=f"w-65f-ws-{idx}", lease_seconds=60
                    )
                    self.assertIsNotNone(c)
                    db_repos.complete_ocr_index_job_for_worker(
                        session,
                        job_id=c.id,
                        worker_id=f"w-65f-ws-{idx}",
                        total_pages=2,
                        successful_pages=2,
                        failed_pages=0,
                        total_chunks=2,
                        vector_dimensions=384,
                    )

            init_session_state(user_id=self.alice_id)
            ready_docs = ui_services.fetch_all_documents()
            docs_by_id = {d["document_id"]: d for d in ready_docs}
            c1 = create_conversation(docs_by_id[d1_id])
            c2 = create_conversation(docs_by_id[d2_id])

            # Activate doc1 + conv1 with stale pending action
            st.session_state["selected_document_id"] = d1_id
            st.session_state["active_conversation_id"] = c1["id"]
            st.session_state["workspace_doc_switcher"] = d1_id
            st.session_state["pending_question"] = "Stale question for deleted doc"
            st.session_state["trigger_full_summary"] = True

            # Externally delete doc1 (simulating another browser tab)
            self.assertTrue(ui_services.remove_document(d1_id))
            remaining_docs = ui_services.fetch_all_documents()
            self.assertEqual([d["document_id"] for d in remaining_docs], [d2_id])

            active_doc = reconcile_workspace_state(remaining_docs)
            self.assertIsNotNone(active_doc)
            self.assertEqual(active_doc["document_id"], d2_id)
            self.assertEqual(st.session_state["selected_document_id"], d2_id)
            self.assertEqual(st.session_state["active_conversation_id"], c2["id"])
            self.assertNotIn(c1["id"], st.session_state["conversations"])
            self.assertNotIn("workspace_doc_switcher", st.session_state)
            self.assertIsNone(st.session_state.get("pending_question"))
            self.assertFalse(st.session_state.get("trigger_full_summary"))

            # Empty library reconciliation clears remaining workspace state
            st.session_state["pending_question"] = "Another stale question"
            none_doc = reconcile_workspace_state([])
            self.assertIsNone(none_doc)
            self.assertIsNone(st.session_state.get("selected_document_id"))
            self.assertIsNone(st.session_state.get("active_conversation_id"))
            self.assertIsNone(st.session_state.get("pending_question"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
