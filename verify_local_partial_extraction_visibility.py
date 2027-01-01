"""
Focused regression tests for Local-Mode Partial Extraction Document Visibility
and preserved PostgreSQL Worker-Mode Incomplete OCR handling.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest import mock

import numpy as np
import pymupdf as fitz
import streamlit as st
from alembic import command
from alembic.config import Config

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from auth.service import AuthenticatedUser  # noqa: E402
import db.config as db_config  # noqa: E402
import db.repositories as db_repos  # noqa: E402
import document_manager  # noqa: E402
from jobs.runner import WorkerConfig, run_once  # noqa: E402
import qa_engine  # noqa: E402
import ui.services as ui_services  # noqa: E402
import ui.views.dashboard as ui_dashboard  # noqa: E402
import ui.views.documents as ui_documents  # noqa: E402
import ui.views.workspace as ui_workspace  # noqa: E402
import vector_database  # noqa: E402


class _FakeUpload:
    def __init__(self, filename: str, payload: bytes):
        self.name = filename
        self.size = len(payload)
        self._payload = payload

    def getvalue(self) -> bytes:
        return self._payload

    def read(self) -> bytes:
        return self._payload


class _FakeEmb:
    def encode(self, texts, convert_to_numpy=True, **kwargs):
        out = np.zeros((len(texts), 16), dtype=np.float32)
        for i in range(len(texts)):
            out[i, i % 16] = 1.0
        return out


class _DummyCtx:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _make_png_bytes() -> bytes:
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 320, 420), False)
    pix.clear_with(240)
    return pix.tobytes("png")


class LocalPartialExtractionVisibilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp(prefix="partial_vis_"))
        self.docs_dir = self.tmpdir / "documents"
        self.data_dir = self.tmpdir / "document_data"
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        vector_database.invalidate_vector_database_cache()
        ui_services.invalidate_documents_cache()

    def tearDown(self) -> None:
        vector_database.invalidate_vector_database_cache()
        ui_services.invalidate_documents_cache()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _local_patches(self):
        return (
            mock.patch.dict(os.environ, {"APP_STORAGE_MODE": "local"}, clear=False),
            mock.patch.object(document_manager, "DOCUMENTS_FOLDER", self.docs_dir),
            mock.patch.object(document_manager, "DOCUMENT_DATA_FOLDER", self.data_dir),
            mock.patch("embedding_generator.get_embedding_model", return_value=_FakeEmb()),
            mock.patch("vector_database.get_embedding_model", return_value=_FakeEmb()),
            mock.patch("full_pdf_ocr.BATCH_DELAY", 0.0),
        )

    def test_01_fully_completed_local_document_lifecycle(self) -> None:
        doc = fitz.open()
        p = doc.new_page()
        p.insert_textbox(
            (50, 50, 540, 260),
            "Completed Local Document: Revenue reached $9.5M across all regional operating units with "
            "full automated compliance audit readiness and zero exceptions recorded during Q4.",
            fontsize=11,
        )
        pdf_bytes = doc.tobytes()
        doc.close()

        p_env, p_docs, p_data, p_emb1, p_emb2, p_delay = self._local_patches()
        with p_env, p_docs, p_data, p_emb1, p_emb2, p_delay:
            meta = document_manager.process_document(_FakeUpload("completed_doc.pdf", pdf_bytes))
            self.assertEqual(meta["status"], "completed")
            self.assertFalse(meta["has_unresolved_failed_pages"])

            listed = ui_services.fetch_all_documents()
            self.assertEqual(len(listed), 1)
            self.assertEqual(listed[0]["document_id"], meta["document_id"])
            self.assertEqual(listed[0]["status"], "completed")

            captured_html: list[str] = []
            buttons: list[tuple[str, bool]] = []
            with (
                mock.patch.object(st, "html", side_effect=lambda h, **kw: captured_html.append(str(h))),
                mock.patch.object(st, "button", side_effect=lambda lbl, **kw: buttons.append((str(lbl), bool(kw.get("disabled", False)))) or False),
                mock.patch.object(st, "columns", side_effect=lambda spec, **kw: [_DummyCtx() for _ in range(spec if isinstance(spec, int) else len(spec))]),
                mock.patch.object(st, "container", return_value=_DummyCtx()),
                mock.patch.object(st, "expander", return_value=_DummyCtx()),
                mock.patch.object(st, "markdown"),
                mock.patch.object(st, "text_input", return_value=""),
            ):
                ui_documents.render_documents_page(listed)

            self.assertTrue(any("Completed" in chunk for chunk in captured_html))
            open_btns = [dis for lbl, dis in buttons if lbl == "Open Workspace"]
            self.assertEqual(open_btns, [False])

    def test_02_partial_local_document_listed_opened_warned_and_deleted(self) -> None:
        doc = fitz.open()
        p1 = doc.new_page()
        p1.insert_textbox(
            (50, 50, 540, 260),
            "Page 1 Native Policy: Production disaster recovery snapshots execute hourly and replicate "
            "automatically across three isolated regional object storage zones with cryptographic verification.",
            fontsize=11,
        )
        p2 = doc.new_page()
        p2.insert_image(fitz.Rect(40, 40, 540, 720), stream=_make_png_bytes())  # Page 2 fails OCR
        pdf_bytes = doc.tobytes()
        doc.close()

        def _fail_p2(img, page_num, cancellation_signal=None):
            del img, cancellation_signal
            raise RuntimeError("503 Vision API unavailable on page 2")

        p_env, p_docs, p_data, p_emb1, p_emb2, p_delay = self._local_patches()
        with (
            p_env,
            p_docs,
            p_data,
            p_emb1,
            p_emb2,
            p_delay,
            mock.patch("full_pdf_ocr.extract_page_with_gemini", side_effect=_fail_p2),
        ):
            meta = document_manager.process_document(_FakeUpload("partial_doc.pdf", pdf_bytes))
            self.assertEqual(meta["status"], "partial_extraction")
            self.assertTrue(meta["has_unresolved_failed_pages"])
            self.assertEqual(meta["failed_pages"], 1)

            # Both direct get_all_documents and UI wrapper list the partial doc cleanly without marking completed
            ui_services.invalidate_documents_cache()
            direct_docs = document_manager.get_all_documents()
            listed = ui_services.fetch_all_documents()
            self.assertEqual(len(direct_docs), 1)
            self.assertEqual(len(listed), 1)
            self.assertEqual(listed[0]["status"], "partial_extraction")

            # Can query succeeded Page 1 content via QA engine
            with mock.patch("qa_engine.generate_answer", return_value=("Hourly snapshots run on Page 1.", "mock")):
                qa_res = ui_services.ask_document_question(
                    "How often do disaster recovery snapshots run?",
                    storage_dir=listed[0]["storage_dir"],
                )
            self.assertEqual(qa_res["sources"][0]["page"], 1)

            # Render Dashboard, Documents Library, and Workspace viewer cleanly
            dash_html: list[str] = []
            dash_btns: list[tuple[str, bool]] = []
            st.session_state["conversations"] = {}
            with (
                mock.patch.object(st, "html", side_effect=lambda h, **kw: dash_html.append(str(h))),
                mock.patch.object(st, "button", side_effect=lambda lbl, **kw: dash_btns.append((str(lbl), bool(kw.get("disabled", False)))) or False),
                mock.patch.object(st, "columns", side_effect=lambda spec, **kw: [_DummyCtx() for _ in range(spec if isinstance(spec, int) else len(spec))]),
                mock.patch.object(st, "container", return_value=_DummyCtx()),
                mock.patch.object(st, "markdown"),
                mock.patch("ui.views.dashboard.render_pdf_upload_widget"),
            ):
                ui_dashboard.render_dashboard(listed)

            dash_joined = "\n".join(dash_html)
            self.assertIn("Partial extraction", dash_joined)
            self.assertIn("1/2 pages extracted (1 page(s) failed)", dash_joined)
            self.assertNotIn(">Ready<", dash_joined)
            self.assertEqual([dis for lbl, dis in dash_btns if lbl == "Open Workspace"], [False])

            docs_html: list[str] = []
            docs_warnings: list[str] = []
            docs_btns: list[tuple[str, bool]] = []
            with (
                mock.patch.object(st, "html", side_effect=lambda h, **kw: docs_html.append(str(h))),
                mock.patch.object(st, "warning", side_effect=lambda msg, **kw: docs_warnings.append(str(msg))),
                mock.patch.object(st, "button", side_effect=lambda lbl, **kw: docs_btns.append((str(lbl), bool(kw.get("disabled", False)))) or False),
                mock.patch.object(st, "columns", side_effect=lambda spec, **kw: [_DummyCtx() for _ in range(spec if isinstance(spec, int) else len(spec))]),
                mock.patch.object(st, "container", return_value=_DummyCtx()),
                mock.patch.object(st, "expander", return_value=_DummyCtx()),
                mock.patch.object(st, "markdown"),
                mock.patch.object(st, "text_input", return_value=""),
            ):
                ui_documents.render_documents_page(listed)

            docs_joined = "\n".join(docs_html)
            self.assertIn("Partial extraction", docs_joined)
            self.assertNotIn(">Completed<", docs_joined)
            self.assertTrue(any("1 page(s) failed OCR" in w for w in docs_warnings))
            self.assertEqual([dis for lbl, dis in docs_btns if lbl == "Open Workspace"], [False])
            self.assertEqual([dis for lbl, dis in docs_btns if lbl == "Delete"], [False])

            # Opening partial doc in Workspace shows Partial extraction status + missing page warning
            ws_html: list[str] = []
            ws_warnings: list[str] = []
            st.session_state["viewer_page"] = {meta["document_id"]: 1}
            st.session_state["viewer_mode"] = "pdf"
            with (
                mock.patch.object(st, "html", side_effect=lambda h, **kw: ws_html.append(str(h))),
                mock.patch.object(st, "warning", side_effect=lambda msg, **kw: ws_warnings.append(str(msg))),
                mock.patch.object(st, "button", return_value=False),
                mock.patch.object(st, "columns", side_effect=lambda spec, **kw: [_DummyCtx() for _ in range(spec if isinstance(spec, int) else len(spec))]),
                mock.patch.object(st, "container", return_value=_DummyCtx()),
                mock.patch.object(st, "segmented_control", return_value="PDF"),
                mock.patch.object(st, "number_input", return_value=1),
                mock.patch.object(st, "caption"),
                mock.patch.object(st, "image"),
                mock.patch("ui.views.workspace.render_pdf_page", return_value=_make_png_bytes()),
            ):
                ui_workspace._render_pdf_viewer_column(listed[0])

            ws_joined = "\n".join(ws_html)
            self.assertIn("Partial extraction", ws_joined)
            self.assertNotIn("Indexed &amp; Ready", ws_joined)
            self.assertTrue(any("PDF page(s) 2 failed OCR" in w for w in ws_warnings))

            # Deleting partial document removes files, DB listing, and invalidates vector cache
            removed = ui_services.remove_document(meta["document_id"])
            self.assertTrue(removed)
            self.assertFalse(Path(meta["storage_dir"]).exists())
            self.assertFalse(Path(meta["pdf_path"]).exists())
            self.assertEqual(document_manager.get_all_documents(), [])
            self.assertEqual(ui_services.fetch_all_documents(), [])
            with self.assertRaises(FileNotFoundError):
                vector_database.load_vector_database(meta["storage_dir"])

    def test_03_failed_local_extraction_cleans_up_and_is_not_listed(self) -> None:
        doc = fitz.open()
        p1 = doc.new_page()
        p1.insert_image(fitz.Rect(40, 40, 540, 720), stream=_make_png_bytes())
        p2 = doc.new_page()
        p2.insert_image(fitz.Rect(40, 40, 540, 720), stream=_make_png_bytes())
        pdf_bytes = doc.tobytes()
        doc.close()

        p_env, p_docs, p_data, p_emb1, p_emb2, p_delay = self._local_patches()
        with p_env, p_docs, p_data, p_emb1, p_emb2, p_delay:
            with (
                mock.patch("full_pdf_ocr.extract_page_with_gemini", side_effect=RuntimeError("503 failed")),
                self.assertRaises(document_manager.PDFValidationError),
            ):
                document_manager.process_document(_FakeUpload("all_failed.pdf", pdf_bytes))

            self.assertEqual(document_manager.get_all_documents(), [])
            self.assertEqual(list(self.docs_dir.iterdir()), [])
            self.assertEqual(list(self.data_dir.iterdir()), [])

    def test_04_postgresql_worker_mode_preserves_unresolved_ocr_rejection(self) -> None:
        db_file = self.tmpdir / "pg_partial_check.sqlite"
        db_url = f"sqlite:///{db_file.as_posix()}"
        alembic_cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
        alembic_cfg.set_main_option("script_location", str(PROJECT_ROOT / "migrations"))
        alembic_cfg.set_main_option("sqlalchemy.url", db_url)
        with mock.patch.dict(os.environ, {"DATABASE_URL": db_url}, clear=False):
            db_config.reset_db_engine()
            command.upgrade(alembic_cfg, "head")
            db_config.reset_db_engine()

        with mock.patch.dict(os.environ, {"APP_STORAGE_MODE": "postgres", "DATABASE_URL": db_url}, clear=False):
            with db_config.get_db_session() as session:
                alice = db_repos.get_or_provision_oidc_user(
                    session,
                    auth_provider="auth0",
                    external_subject="auth0|alice_vis",
                    email="alice.vis@example.com",
                    full_name="Alice Vis",
                    email_verified=True,
                )
                alice_id = alice.id

        alice_user = AuthenticatedUser(
            id=alice_id,
            email="alice.vis@example.com",
            full_name="Alice Vis",
            role="user",
            plan_tier="free",
            is_active=True,
            email_verified=True,
            auth_provider="auth0",
            external_subject="auth0|alice_vis",
        )

        doc = fitz.open()
        p1 = doc.new_page()
        p1.insert_textbox(
            (50, 50, 540, 260),
            "Native Page 1 content sufficient for PyMuPDF extraction in worker test.",
            fontsize=11,
        )
        p2 = doc.new_page()
        p2.insert_image(fitz.Rect(40, 40, 540, 720), stream=_make_png_bytes())
        pdf_bytes = doc.tobytes()
        doc.close()

        try:
            with (
                mock.patch.dict(os.environ, {"APP_STORAGE_MODE": "postgres", "DATABASE_URL": db_url}, clear=False),
                mock.patch("auth.service.require_authenticated_user", return_value=alice_user),
                mock.patch.object(document_manager, "DOCUMENTS_FOLDER", self.docs_dir),
                mock.patch.object(document_manager, "DOCUMENT_DATA_FOLDER", self.data_dir),
            ):
                sub = ui_services.submit_pdf_for_background_processing(_FakeUpload("worker_partial.pdf", pdf_bytes))
                doc_id = sub["document"]["document_id"]
                job_id = sub["job"]["job_id"]
                cfg = WorkerConfig(
                    worker_id="w-vis-check",
                    lease_seconds=30,
                    heartbeat_interval_seconds=5.0,
                    database_url=db_url,
                )
                with (
                    mock.patch("full_pdf_ocr.extract_page_with_gemini", side_effect=RuntimeError("503 Vision API unavailable")),
                    mock.patch("full_pdf_ocr.BATCH_DELAY", 0.0),
                    mock.patch("embedding_generator.get_embedding_model", return_value=_FakeEmb()),
                ):
                    outcome = run_once(cfg, reclaim=False)

                self.assertEqual(outcome, "retry_scheduled")
                self.assertEqual(ui_services.fetch_all_documents(), [])
                with db_config.get_db_session(db_url) as session:
                    j = session.get(db_repos.ProcessingJob, uuid.UUID(str(job_id)))
                    d = db_repos.get_document_for_user(session, doc_id, alice_id)
                    self.assertEqual(j.error_code, "OCR_INCOMPLETE_TRANSIENT")
                    self.assertNotEqual(d.status, "completed")
        finally:
            db_config.reset_db_engine()

    def test_05_legacy_completed_metadata_with_failed_pages_shows_partial_consistently(self) -> None:
        doc_id = uuid.uuid4().hex
        pdf_path = self.docs_dir / f"{doc_id}_legacy_partial.pdf"
        storage_dir = self.data_dir / doc_id
        storage_dir.mkdir(parents=True, exist_ok=True)

        pdoc = fitz.open()
        for idx in range(1, 11):
            pg = pdoc.new_page()
            pg.insert_textbox((50, 50, 500, 200), f"Legacy page {idx} content.", fontsize=11)
        pdf_path.write_bytes(pdoc.tobytes())
        pdoc.close()

        extracted_txt = (
            "============================================================\n"
            "PAGE 1\n"
            "============================================================\n\n"
            "Recovered page 1 text.\n\n"
            "============================================================\n"
            "PAGE 4\n"
            "============================================================\n\n"
            "[EXTRACTION FAILED: 503 timeout]\n\n"
            "============================================================\n"
            "PAGE 9\n"
            "============================================================\n\n"
            "[EXTRACTION FAILED: 503 timeout]\n"
        )
        (storage_dir / "extracted_text.txt").write_text(extracted_txt, encoding="utf-8")

        chunks = [{"page": 1, "text": "Recovered page 1 text.", "chunk_index": 0, "content_type": "prose"}]
        embs = _FakeEmb().encode([c["text"] for c in chunks])
        vector_database.save_vector_database(chunks, embs, storage_dir=str(storage_dir))

        legacy_meta = {
            "document_id": doc_id,
            "original_filename": "legacy_partial.pdf",
            "pdf_path": str(pdf_path),
            "storage_dir": str(storage_dir),
            "total_pages": 10,
            "successful_pages": 8,
            "failed_pages": 2,
            "total_chunks": 1,
            "vector_dimensions": 16,
            "created_at": "2026-12-26T08:28:53.593568+00:00",
            "status": "completed",
        }
        raw_meta_before = json.dumps(legacy_meta, ensure_ascii=False, indent=4)
        meta_file = storage_dir / "metadata.json"
        meta_file.write_text(raw_meta_before, encoding="utf-8")

        p_env, p_docs, p_data, p_emb1, p_emb2, p_delay = self._local_patches()
        with p_env, p_docs, p_data, p_emb1, p_emb2, p_delay:
            ui_services.invalidate_documents_cache()
            listed = ui_services.fetch_all_documents()
            self.assertEqual(len(listed), 1)
            eff_status, failed_map = ui_services.resolve_document_display_status(listed[0])
            self.assertEqual(eff_status, "partial_extraction")
            self.assertEqual(set(failed_map.keys()), {4, 9})

            # 1. Dashboard renders Partial extraction (never Ready) and allows opening
            dash_html: list[str] = []
            dash_btns: list[tuple[str, bool]] = []
            st.session_state["conversations"] = {}
            with (
                mock.patch.object(st, "html", side_effect=lambda h, **kw: dash_html.append(str(h))),
                mock.patch.object(st, "button", side_effect=lambda lbl, **kw: dash_btns.append((str(lbl), bool(kw.get("disabled", False)))) or False),
                mock.patch.object(st, "columns", side_effect=lambda spec, **kw: [_DummyCtx() for _ in range(spec if isinstance(spec, int) else len(spec))]),
                mock.patch.object(st, "container", return_value=_DummyCtx()),
                mock.patch.object(st, "markdown"),
                mock.patch("ui.views.dashboard.render_pdf_upload_widget"),
            ):
                ui_dashboard.render_dashboard(listed)

            dash_joined = "\n".join(dash_html)
            self.assertIn("Partial extraction", dash_joined)
            self.assertIn("8/10 pages extracted (2 page(s) failed)", dash_joined)
            self.assertNotIn(">Ready<", dash_joined)
            self.assertEqual([dis for lbl, dis in dash_btns if lbl == "Open Workspace"], [False])

            # 2. Documents card renders Partial extraction (never Completed) and allows opening + deleting
            docs_html: list[str] = []
            docs_warnings: list[str] = []
            docs_btns: list[tuple[str, bool]] = []
            with (
                mock.patch.object(st, "html", side_effect=lambda h, **kw: docs_html.append(str(h))),
                mock.patch.object(st, "warning", side_effect=lambda msg, **kw: docs_warnings.append(str(msg))),
                mock.patch.object(st, "button", side_effect=lambda lbl, **kw: docs_btns.append((str(lbl), bool(kw.get("disabled", False)))) or False),
                mock.patch.object(st, "columns", side_effect=lambda spec, **kw: [_DummyCtx() for _ in range(spec if isinstance(spec, int) else len(spec))]),
                mock.patch.object(st, "container", return_value=_DummyCtx()),
                mock.patch.object(st, "expander", return_value=_DummyCtx()),
                mock.patch.object(st, "markdown"),
                mock.patch.object(st, "text_input", return_value=""),
            ):
                ui_documents.render_documents_page(listed)

            docs_joined = "\n".join(docs_html)
            self.assertIn("Partial extraction", docs_joined)
            self.assertNotIn(">Completed<", docs_joined)
            self.assertTrue(any("2 page(s) failed OCR" in w for w in docs_warnings))
            self.assertEqual([dis for lbl, dis in docs_btns if lbl == "Open Workspace"], [False])
            self.assertEqual([dis for lbl, dis in docs_btns if lbl == "Delete"], [False])

            # 3. Workspace renders Partial extraction (never Indexed & Ready) + missing page warning
            ws_html: list[str] = []
            ws_warnings: list[str] = []
            st.session_state["viewer_page"] = {doc_id: 1}
            st.session_state["viewer_mode"] = "pdf"
            with (
                mock.patch.object(st, "html", side_effect=lambda h, **kw: ws_html.append(str(h))),
                mock.patch.object(st, "warning", side_effect=lambda msg, **kw: ws_warnings.append(str(msg))),
                mock.patch.object(st, "button", return_value=False),
                mock.patch.object(st, "columns", side_effect=lambda spec, **kw: [_DummyCtx() for _ in range(spec if isinstance(spec, int) else len(spec))]),
                mock.patch.object(st, "container", return_value=_DummyCtx()),
                mock.patch.object(st, "segmented_control", return_value="PDF"),
                mock.patch.object(st, "number_input", return_value=1),
                mock.patch.object(st, "caption"),
                mock.patch.object(st, "image"),
                mock.patch("ui.views.workspace.render_pdf_page", return_value=_make_png_bytes()),
            ):
                ui_workspace._render_pdf_viewer_column(listed[0])

            ws_joined = "\n".join(ws_html)
            self.assertIn("Partial extraction", ws_joined)
            self.assertNotIn("Indexed &amp; Ready", ws_joined)
            self.assertTrue(any("4, 9 failed OCR" in w for w in ws_warnings))

            # Verify legacy metadata.json on disk was NOT silently rewritten
            self.assertEqual(meta_file.read_text(encoding="utf-8"), raw_meta_before)

            # Deletion still works cleanly on legacy metadata
            self.assertTrue(ui_services.remove_document(doc_id))
            self.assertEqual(document_manager.get_all_documents(), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
