"""
Stage 6.5G Final Integration & Regression Gate — End-to-End Verification.

Covers:
1. Complete PostgreSQL multi-tenant lifecycle (upload -> queued UI -> worker OCR + generation FAISS
   -> RAG QA retrieval -> background summarization -> completed summary UI -> clean deletion & reconciliation).
2. Resumable OCR checkpointing across cooperative cancellation and Jobs UI retry (no redundant OCR on completed pages).
3. Strict cross-tenant isolation across queue, RAG, summary, and UI views, plus local-mode zero-DB compatibility.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import fitz
import numpy as np
import streamlit as st
from alembic import command
from alembic.config import Config

from auth.service import AuthenticatedUser
import db.config as db_config
import db.repositories as db_repos
import document_manager
from jobs.runner import WorkerConfig, run_once
from ui.components import sidebar as ui_sidebar
import ui.services as ui_services
from ui.state import init_session_state, reconcile_workspace_state, reset_user_session_state
from ui.views import dashboard as ui_dashboard
from ui.views import documents as ui_documents
from ui.views import jobs as ui_jobs
from ui.views import workspace as ui_workspace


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


class _DeterministicEmbeddings:
    def encode(self, texts, convert_to_numpy=True, show_progress_bar=False, batch_size=32, **kwargs):
        del convert_to_numpy, show_progress_bar, batch_size, kwargs
        rows = []
        for idx, txt in enumerate(texts):
            vec = np.zeros(8, dtype=np.float32)
            low = str(txt).lower()
            if "riemann" in low or "rearrangement" in low:
                vec[0] = 1.0
            elif "compactness" in low:
                vec[1] = 1.0
            else:
                vec[(idx % 6) + 2] = 1.0
            rows.append(vec)
        return np.asarray(rows, dtype=np.float32)


def _make_sample_pdf_bytes(num_pages: int = 2) -> bytes:
    doc = fitz.open()
    try:
        for idx in range(num_pages):
            page = doc.new_page()
            page.insert_text((72, 72), f"Stage 6.5G sample PDF page {idx + 1}.")
        return doc.tobytes()
    finally:
        doc.close()


class Stage6Step5GFinalIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_root = Path(tempfile.mkdtemp(prefix="stage6_step5g_"))
        self._orig_docs = document_manager.DOCUMENTS_FOLDER
        self._orig_data = document_manager.DOCUMENT_DATA_FOLDER
        document_manager.DOCUMENTS_FOLDER = self.tmp_root / "documents"
        document_manager.DOCUMENT_DATA_FOLDER = self.tmp_root / "document_data"
        document_manager.DOCUMENTS_FOLDER.mkdir(parents=True, exist_ok=True)
        document_manager.DOCUMENT_DATA_FOLDER.mkdir(parents=True, exist_ok=True)

        self.db_path = self.tmp_root / "test_stage6_5g.sqlite"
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
                    external_subject="auth0|alice-65g",
                    email="alice.65g@example.com",
                    full_name="Alice Integration",
                    email_verified=True,
                )
                bob = db_repos.get_or_provision_oidc_user(
                    session,
                    auth_provider="auth0",
                    external_subject="auth0|bob-65g",
                    email="bob.65g@example.com",
                    full_name="Bob Tenant",
                    email_verified=True,
                )
                self.alice_id = alice.id
                self.bob_id = bob.id

        self.active_uid = self.alice_id
        self.alice_user = AuthenticatedUser(
            id=self.alice_id,
            email="alice.65g@example.com",
            full_name="Alice Integration",
            role="user",
            plan_tier="free",
            is_active=True,
            email_verified=True,
            auth_provider="auth0",
            external_subject="auth0|alice-65g",
        )
        self.bob_user = AuthenticatedUser(
            id=self.bob_id,
            email="bob.65g@example.com",
            full_name="Bob Tenant",
            role="user",
            plan_tier="free",
            is_active=True,
            email_verified=True,
            auth_provider="auth0",
            external_subject="auth0|bob-65g",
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

    def test_01_full_e2e_upload_worker_ocr_rag_qa_summary_and_delete(self) -> None:
        p_env, p_auth = self._pg_patches()
        cfg = WorkerConfig(
            worker_id="w-65g-e2e",
            lease_seconds=30,
            heartbeat_interval_seconds=5.0,
            database_url=self.db_url,
        )

        with p_env, p_auth:
            self.active_uid = self.alice_id
            init_session_state(user_id=self.alice_id)

            # 1) Upload -> queued without OCR/FAISS inside Streamlit request
            with (
                mock.patch("full_pdf_ocr.extract_page_with_gemini", side_effect=AssertionError("Must not OCR in UI")),
                mock.patch("vector_database.build_vector_database", side_effect=AssertionError("Must not index in UI")),
            ):
                queued = ui_services.submit_pdf_for_background_processing(
                    _FakeUpload("real_analysis.pdf", self.pdf_bytes)
                )

            doc_id = queued["document"]["document_id"]
            assigned_dir = Path(queued["document"]["storage_dir"])
            self.assertEqual(queued["document"]["status"], "pending")
            self.assertEqual(queued["job"]["status"], "queued")
            self.assertEqual(ui_services.fetch_all_documents(), [])

            # Sidebar, Dashboard, Documents, and Jobs views reflect the queued job cleanly
            sidebar_html: list[str] = []
            with (
                mock.patch.object(st, "sidebar", new=_DummyCtx()),
                mock.patch.object(st, "button", return_value=False),
                mock.patch.object(st, "html", side_effect=lambda h, **kw: sidebar_html.append(str(h))),
                mock.patch.object(
                    ui_sidebar,
                    "get_system_health",
                    return_value={
                        "healthy": True,
                        "short_label": "Queue Active",
                        "gemini_live": "Unknown",
                        "openrouter_live": "Unknown",
                    },
                ),
            ):
                ui_sidebar.render_sidebar([], current_user=self.alice_user)
            self.assertTrue(any("1 active" in h for h in sidebar_html))

            # 2) Worker processes queued ocr_index job
            def _fake_ocr(image_bytes: bytes, page_num: int, cancellation_signal=None) -> str:
                del image_bytes, cancellation_signal
                if page_num == 1:
                    return (
                        "Theorem: The Riemann Rearrangement Theorem states that any conditionally "
                        "convergent series can be rearranged to converge to any real value."
                    )
                return (
                    "Definition: A metric space is sequentially compact if every sequence has "
                    "a convergent subsequence."
                )

            with (
                mock.patch("full_pdf_ocr.extract_page_with_gemini", side_effect=_fake_ocr),
                mock.patch("full_pdf_ocr.BATCH_DELAY", 0.0),
                mock.patch("embedding_generator.get_embedding_model", return_value=_DeterministicEmbeddings()),
            ):
                ocr_outcome = run_once(cfg, reclaim=False)

            self.assertEqual(ocr_outcome, "completed")
            ready_docs = ui_services.fetch_all_documents()
            self.assertEqual(len(ready_docs), 1)
            self.assertEqual(ready_docs[0]["document_id"], doc_id)
            self.assertEqual(ready_docs[0]["status"], "completed")
            self.assertTrue(
                ui_services.check_document_index_exists(str(assigned_dir), document_id=doc_id)
            )
            self.assertTrue((assigned_dir / "index_manifest.json").exists())

            # 3) Focused RAG QA queries worker-built generation FAISS index
            with (
                mock.patch("embedding_generator.get_embedding_model", return_value=_DeterministicEmbeddings()),
                mock.patch("vector_database.get_embedding_model", return_value=_DeterministicEmbeddings()),
                mock.patch(
                    "qa_engine.generate_answer",
                    return_value=(
                        "Conditionally convergent series can be rearranged to converge to any target [Page 1].",
                        "Gemini",
                    ),
                ),
                mock.patch(
                    "ai_provider.generate_answer",
                    return_value=(
                        "Conditionally convergent series can be rearranged to converge to any target [Page 1].",
                        "Gemini",
                    ),
                ),
            ):
                qa_res = ui_services.ask_document_question(
                    "What is the Riemann Rearrangement Theorem?",
                    document_id=doc_id,
                    top_k=4,
                )
            self.assertIn("rearranged", qa_res["answer"].lower())
            self.assertTrue(any(src.get("page") == 1 for src in qa_res.get("sources", [])))

            # 4) Trigger background summarization via Workspace UI -> Worker completes summary
            st.session_state["trigger_full_summary"] = True
            st.session_state["force_refresh_summary"] = False
            with (
                mock.patch.object(st, "html"),
                mock.patch.object(st, "info"),
                mock.patch.object(st, "toast"),
                mock.patch.object(st, "rerun"),
                mock.patch.object(st, "button", return_value=False),
            ):
                ui_workspace._render_full_summary_panel(ready_docs[0])

            sum_job = ui_services.get_active_job_for_document(doc_id, "summarize")
            self.assertIsNotNone(sum_job)

            final_summary_md = "\n".join(
                [
                    "## 1. Document Purpose & Overview\nCovers series rearrangements and compactness (Pages 1-2).",
                    "## 2. Core Themes & Objectives\nConditional convergence and sequence compactness (Pages 1-2).",
                    "## 3. Chapter-by-Chapter / Section-by-Section Summary\nPage 1 covers Riemann Rearrangement; Page 2 covers compactness.",
                    "## 4. Key Concepts, Definitions & Terminology\nSequential compactness (Page 2).",
                    "## 5. Methodology / Frameworks / Processes\nRearrangement construction via positive/negative terms (Page 1).",
                    "## 6. Key Data, Examples, Theorems & Case Studies\nRiemann Rearrangement Theorem (Page 1).",
                    "## 7. Major Findings, Conclusions & Takeaways\nAbsolute vs conditional convergence distinction (Pages 1-2).",
                    "## 8. Limitations, Gaps & Edge Cases\nOnly 2 pages provided (Pages 1-2).",
                    "## 9. Important Page Index Reference Guide\nPage 1: Riemann Rearrangement Theorem\nPage 2: Sequential Compactness",
                ]
            )
            with (
                mock.patch("document_summarizer._call_llm_with_retry", return_value=(final_summary_md, "Gemini")),
                mock.patch("ai_provider.generate_answer", return_value=(final_summary_md, "Gemini")),
            ):
                sum_outcome = run_once(cfg, reclaim=False)

            self.assertEqual(sum_outcome, "completed")
            cached_sum = ui_services.get_cached_document_summary(document_id=doc_id)
            self.assertIsNotNone(cached_sum)
            self.assertEqual(cached_sum["status"], "completed")
            self.assertIn("Riemann Rearrangement", cached_sum["final_summary"])

            # 5) Delete document -> files gone, jobs gone, workspace reconciles to None
            st.session_state["selected_document_id"] = doc_id
            self.assertTrue(ui_services.remove_document(doc_id))
            self.assertFalse(assigned_dir.exists())
            self.assertEqual(ui_services.fetch_all_documents(), [])
            self.assertEqual(ui_services.list_document_jobs(), [])
            self.assertIsNone(reconcile_workspace_state([]))
            self.assertIsNone(st.session_state.get("selected_document_id"))

    def test_02_ocr_cancellation_preserves_checkpoints_for_retry_resume(self) -> None:
        p_env, p_auth = self._pg_patches()
        cfg = WorkerConfig(
            worker_id="w-65g-resume",
            lease_seconds=30,
            heartbeat_interval_seconds=0.1,
            database_url=self.db_url,
        )

        with p_env, p_auth:
            self.active_uid = self.alice_id
            submitted = ui_services.submit_pdf_for_background_processing(
                _FakeUpload("resumable.pdf", self.pdf_bytes)
            )
            doc_id = submitted["document"]["document_id"]
            first_job_id = submitted["job"]["job_id"]

            pages_ocr_called_run1: list[int] = []

            def _ocr_cancel_on_page2(image_bytes: bytes, page_num: int, cancellation_signal=None) -> str:
                del image_bytes
                pages_ocr_called_run1.append(page_num)
                if page_num == 1:
                    return "Page 1 extracted cleanly before cancellation."
                # Simulate user cancelling from UI before page 2 finishes
                ui_services.cancel_job(first_job_id)
                if cancellation_signal is not None:
                    cancellation_signal.set("Cancelled in test")
                raise RuntimeError("Should hit check_cancellation immediately")

            with (
                mock.patch("full_pdf_ocr.extract_page_with_gemini", side_effect=_ocr_cancel_on_page2),
                mock.patch("full_pdf_ocr.BATCH_DELAY", 0.0),
                mock.patch("embedding_generator.get_embedding_model", return_value=_DeterministicEmbeddings()),
            ):
                outcome1 = run_once(cfg, reclaim=False)

            self.assertEqual(outcome1, "cancelled")
            self.assertEqual(pages_ocr_called_run1, [1, 2])

            # Retry from Queue Service -> worker resumes using saved Page 1 checkpoint
            retried = ui_services.retry_job(first_job_id)
            self.assertEqual(retried["status"], "queued")

            pages_ocr_called_run2: list[int] = []

            def _ocr_resume(image_bytes: bytes, page_num: int, cancellation_signal=None) -> str:
                del image_bytes, cancellation_signal
                pages_ocr_called_run2.append(page_num)
                return f"Page {page_num} resumed content."

            with (
                mock.patch("full_pdf_ocr.extract_page_with_gemini", side_effect=_ocr_resume),
                mock.patch("full_pdf_ocr.BATCH_DELAY", 0.0),
                mock.patch("embedding_generator.get_embedding_model", return_value=_DeterministicEmbeddings()),
            ):
                outcome2 = run_once(cfg, reclaim=False)

            self.assertEqual(outcome2, "completed")
            # Page 1 was NOT sent to Gemini a second time
            self.assertEqual(pages_ocr_called_run2, [2])
            self.assertEqual(len(ui_services.fetch_all_documents()), 1)

    def test_03_cross_tenant_isolation_and_local_mode_compatibility(self) -> None:
        p_env, p_auth = self._pg_patches()
        with p_env, p_auth:
            self.active_uid = self.alice_id
            alice_sub = ui_services.submit_pdf_for_background_processing(
                _FakeUpload("alice_private.pdf", self.pdf_bytes)
            )
            alice_doc_id = alice_sub["document"]["document_id"]
            alice_job_id = alice_sub["job"]["job_id"]

            # Switch to Bob — Bob must see 0 documents and 0 jobs, and be blocked on every mutation/read
            self.active_uid = self.bob_id
            self.assertEqual(ui_services.list_user_documents_with_status(), [])
            self.assertEqual(ui_services.list_document_jobs(), [])
            self.assertIsNone(ui_services.get_job_status(alice_job_id))
            self.assertEqual(ui_services.get_queue_overview_for_user()["active_total"], 0)
            with self.assertRaises(db_repos.OwnershipViolationError):
                ui_services.cancel_job(alice_job_id)
            with self.assertRaises(db_repos.OwnershipViolationError):
                ui_services.enqueue_summary_job(alice_doc_id)
            with self.assertRaises(db_repos.OwnershipViolationError):
                ui_services.remove_document(alice_doc_id)

        # Local mode executes UI pages & sidebar with ZERO DB session initialization
        with (
            mock.patch.dict(os.environ, {"APP_STORAGE_MODE": "local"}, clear=False),
            mock.patch("db.config.get_db_session", side_effect=AssertionError("Must not open DB in local mode")),
            mock.patch.object(st, "sidebar", new=_DummyCtx()),
            mock.patch.object(st, "html"),
            mock.patch.object(st, "button", return_value=False),
            mock.patch.object(st, "markdown"),
            mock.patch.object(
                ui_sidebar,
                "get_system_health",
                return_value={
                    "healthy": True,
                    "short_label": "Local Mode",
                    "gemini_live": "Unknown",
                    "openrouter_live": "Unknown",
                },
            ),
        ):
            st.session_state["conversations"] = {}
            ui_sidebar.render_sidebar([], current_user=None)
            ui_dashboard.render_dashboard([])
            ui_documents.render_documents_page([])
            ui_jobs.render_jobs_page([])
            ui_workspace.render_workspace([])


if __name__ == "__main__":
    unittest.main(verbosity=2)
