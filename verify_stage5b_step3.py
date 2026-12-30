"""
Comprehensive offline regression suite for Stage 5B Step 3 security and
document-lifecycle hardening across:
- ui/services.py
- document_manager.py
- ui/views/dashboard.py
- ui/views/documents.py
- ui/views/workspace.py
- auth/service.py
- db/repositories.py

Uses isolated temporary directories, temporary SQLite test databases, and
mocked authentication/processing dependencies. Does not touch production
databases, real user documents, `.env`, or `.streamlit/secrets.toml`.
"""

from __future__ import annotations

import errno
import inspect
import json
import logging
import os
import shutil
import stat
import tempfile
import time
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import pymupdf as fitz
import streamlit as st
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent

import auth.service as auth_service
import db.repositories as repo
import document_manager
import ui.services as services
from db.config import get_db_session, get_engine, reset_db_engine
from db.models import AuthSession, Base, Conversation, Message, UsageRecord, utc_now


class _FakeUpload:
    """Minimal Streamlit-compatible UploadedFile test double."""

    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data
        self.size = len(data)

    def getvalue(self) -> bytes:
        return self._data


class _DummySessionState(dict):
    """Attribute + dict accessible session state replacement."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value


class _ListLogHandler(logging.Handler):
    """Captures formatted log records for sanitized logging assertions."""

    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(self.format(record))


def _make_sample_pdf_bytes(text: str = "Stage 5B Step 3 isolated test PDF.") -> bytes:
    doc = fitz.open()
    try:
        page = doc.new_page()
        page.insert_text((72, 72), text)
        return doc.tobytes()
    finally:
        doc.close()


def _fake_process_pdf(pdf_path: str, output_folder: str, progress_callback=None) -> dict[str, Any]:
    del pdf_path, progress_callback
    out = Path(output_folder)
    out.mkdir(parents=True, exist_ok=True)
    text_body = "==== PAGE 1 ====\nIsolated sample OCR text on page one.\n"
    (out / "extracted_text.txt").write_text(text_body, encoding="utf-8")
    (out / "extraction_report.txt").write_text("Total pages: 1\nFailed pages:\n", encoding="utf-8")
    return {
        "text": text_body,
        "total_pages": 1,
        "successful_pages": 1,
        "failed_pages": [],
    }


def _write_valid_legacy_vector_pair(
    out_dir: Path,
    chunks: list[dict[str, Any]],
    dim: int = 4,
) -> None:
    import faiss
    import numpy as np

    out_dir.mkdir(parents=True, exist_ok=True)
    vecs = np.zeros((len(chunks), dim), dtype=np.float32)
    for i in range(len(chunks)):
        vecs[i, i % dim] = 1.0
    idx = faiss.IndexFlatIP(dim)
    idx.add(vecs)
    faiss.write_index(idx, str(out_dir / "index.faiss"))
    (out_dir / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False),
        encoding="utf-8",
    )


def _fake_build_vector_database(text: str, storage_dir: str) -> dict[str, Any]:
    out = Path(storage_dir)
    _write_valid_legacy_vector_pair(
        out,
        [{"chunk_id": 0, "page": 1, "text": text.strip()}],
        dim=4,
    )
    return {"total_chunks": 1, "vector_dimensions": 4}


@contextmanager
def _isolated_pg_env():
    """
    Create an isolated temporary filesystem and SQLite test database with
    `APP_STORAGE_MODE=postgres` enabled cleanly for the duration of a test.
    """
    tracked_env = ("APP_STORAGE_MODE", "DATABASE_URL")
    saved_env = {k: os.environ.get(k) for k in tracked_env}
    tmpdir = Path(tempfile.mkdtemp(prefix="stage5b_step3_"))
    try:
        db_path = tmpdir / "test_stage5b_step3.db"
        sqlite_url = f"sqlite+pysqlite:///{db_path.as_posix()}"
        os.environ["APP_STORAGE_MODE"] = "postgres"
        os.environ["DATABASE_URL"] = sqlite_url
        reset_db_engine()
        engine = get_engine(sqlite_url)
        Base.metadata.create_all(engine)

        docs_dir = tmpdir / "documents"
        data_dir = tmpdir / "document_data"
        outside_dir = tmpdir / "outside"
        docs_dir.mkdir(parents=True, exist_ok=True)
        data_dir.mkdir(parents=True, exist_ok=True)
        outside_dir.mkdir(parents=True, exist_ok=True)

        with (
            patch.object(document_manager, "DOCUMENTS_FOLDER", docs_dir),
            patch.object(document_manager, "DOCUMENT_DATA_FOLDER", data_dir),
        ):
            yield tmpdir, docs_dir, data_dir, outside_dir
    finally:
        reset_db_engine()
        shutil.rmtree(tmpdir, ignore_errors=True)
        for key, val in saved_env.items():
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val


class Stage5BStep3RegressionTests(unittest.TestCase):
    """Regression suite for Stage 5B Step 3 auth, tenant isolation, and lifecycle hardening."""

    AUTH0_ISSUER = "https://dev-example.us.auth0.com"

    def setUp(self) -> None:
        self.now = time.time()
        self.pdf_bytes = _make_sample_pdf_bytes()
        self.fake_auth_cfg = {
            "configured": True,
            "expected_issuer": self.AUTH0_ISSUER,
            "provider_name": "auth0",
        }
        self.alice_claims = {
            "is_logged_in": True,
            "iss": self.AUTH0_ISSUER,
            "sub": "auth0|stage5b_alice",
            "email": "alice@example.com",
            "email_verified": True,
            "name": "Alice Test",
            "exp": self.now + 3600,
        }
        self.bob_claims = {
            "is_logged_in": True,
            "iss": self.AUTH0_ISSUER,
            "sub": "auth0|stage5b_bob",
            "email": "bob@example.com",
            "email_verified": True,
            "name": "Bob Test",
            "exp": self.now + 3600,
        }

    def _ingest_as(
        self,
        claims: dict[str, Any],
        filename: str = "sample.pdf",
    ) -> tuple[auth_service.AuthenticatedUser, dict[str, Any]]:
        state = _DummySessionState()
        with (
            patch.object(st, "session_state", state),
            patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
            patch("auth.service._read_streamlit_user_claims", return_value=claims),
            patch("document_manager.process_pdf", side_effect=_fake_process_pdf),
            patch("document_manager.build_vector_database", side_effect=_fake_build_vector_database),
        ):
            user = auth_service.require_authenticated_user(now_ts=self.now)
            doc = services.ingest_pdf(_FakeUpload(filename, self.pdf_bytes))
            return user, doc

    # ------------------------------------------------------------------
    # 1. Strict tenant artifact filename allowlisting
    # ------------------------------------------------------------------
    def test_tenant_artifact_allowlist_and_optional_metadata(self) -> None:
        with _isolated_pg_env() as (_, _, data_dir, _):
            assigned_dir = data_dir / "tenants" / ("a" * 32) / ("b" * 32)
            assigned_dir.mkdir(parents=True, exist_ok=True)

            expected_allowed = {
                "index.faiss",
                "chunks.json",
                "extracted_text.txt",
                "extraction_report.txt",
                "summary_cache.json",
            }
            self.assertEqual(
                set(services.ALLOWED_TENANT_ARTIFACTS),
                expected_allowed,
                "ALLOWED_TENANT_ARTIFACTS changed unexpectedly.",
            )

            for name in expected_allowed:
                self.assertIsNone(
                    services._validate_tenant_artifact(assigned_dir, name, require_exists=False),
                    f"Missing optional approved artifact {name!r} should return None.",
                )
                with self.assertRaises(
                    FileNotFoundError,
                    msg=f"require_exists=True must fail when {name!r} is missing.",
                ):
                    services._validate_tenant_artifact(assigned_dir, name, require_exists=True)

                (assigned_dir / name).write_text("ok", encoding="utf-8")
                resolved = services._validate_tenant_artifact(assigned_dir, name, require_exists=True)
                self.assertIsNotNone(resolved)
                self.assertEqual(resolved.name, name)

            (assigned_dir / "metadata.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(
                document_manager.PDFValidationError,
                msg="metadata.json must be rejected unless allow_metadata=True.",
            ):
                services._validate_tenant_artifact(assigned_dir, "metadata.json", allow_metadata=False)

            meta_resolved = services._validate_tenant_artifact(
                assigned_dir,
                "metadata.json",
                require_exists=True,
                allow_metadata=True,
            )
            self.assertIsNotNone(meta_resolved)
            self.assertEqual(meta_resolved.name, "metadata.json")

            for unapproved in (".env", "secrets.json", "notes.txt", "chunks.json.bak", "arbitrary.faiss"):
                with self.assertRaises(
                    document_manager.PDFValidationError,
                    msg=f"Unapproved artifact filename {unapproved!r} should be rejected.",
                ):
                    services._validate_tenant_artifact(assigned_dir, unapproved)

    # ------------------------------------------------------------------
    # 2. Traversal, absolute paths, separators, null bytes & padding
    # ------------------------------------------------------------------
    def test_artifact_and_managed_path_reject_traversal_separators_nulls_and_padding(self) -> None:
        with _isolated_pg_env() as (tmpdir, _, data_dir, outside_dir):
            assigned_dir = data_dir / "tenants" / ("a" * 32) / ("b" * 32)
            assigned_dir.mkdir(parents=True, exist_ok=True)
            (assigned_dir / "chunks.json").write_text("[]", encoding="utf-8")
            (outside_dir / "chunks.json").write_text("[\"escape\"]", encoding="utf-8")

            bad_artifact_names = (
                "",
                " ",
                " chunks.json",
                "chunks.json ",
                "../chunks.json",
                r"..\chunks.json",
                "sub/chunks.json",
                r"sub\chunks.json",
                str(assigned_dir / "chunks.json"),
                str(outside_dir / "chunks.json"),
                "/etc/passwd",
                "chunks.json\x00.txt",
                "chunks..json",
            )
            for payload in bad_artifact_names:
                with self.assertRaises(
                    document_manager.PDFValidationError,
                    msg=f"_validate_tenant_artifact must reject unsafe input {payload!r}.",
                ):
                    services._validate_tenant_artifact(assigned_dir, payload)

            bad_managed_paths = (
                None,
                "",
                "   ",
                "bad\x00path",
                assigned_dir,
                assigned_dir / ".." / "escape.txt",
                outside_dir / "secret.txt",
                tmpdir / "outside.txt",
            )
            for payload in bad_managed_paths:
                with self.assertRaises(
                    document_manager.PDFValidationError,
                    msg=f"resolve_managed_path must reject unsafe path {payload!r}.",
                ):
                    document_manager.resolve_managed_path(payload, assigned_dir)

            with self.assertRaises(
                document_manager.PDFValidationError,
                msg="resolve_managed_path must enforce require_prefix.",
            ):
                document_manager.resolve_managed_path(
                    assigned_dir / "chunks.json",
                    assigned_dir,
                    require_prefix="index.faiss",
                )

    # ------------------------------------------------------------------
    # 3. Tenant ownership enforcement when resolving document paths
    # ------------------------------------------------------------------
    def test_resolve_trusted_pg_document_paths_enforces_ownership_and_db_keys(self) -> None:
        with _isolated_pg_env() as (_, _, _, outside_dir):
            alice, alice_doc = self._ingest_as(self.alice_claims, "alice_spec.pdf")
            doc_id = alice_doc["document_id"]
            doc_uuid = uuid.UUID(doc_id)

            alice_state = _DummySessionState()
            with (
                patch.object(st, "session_state", alice_state),
                patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                patch("auth.service._read_streamlit_user_claims", return_value=self.alice_claims),
            ):
                self.assertEqual(services._resolve_pg_user_id(alice.id), alice.id)
                self.assertEqual(services._resolve_pg_user_id(str(alice.id)), alice.id)

                with self.assertRaises(auth_service.AuthError):
                    services._resolve_pg_user_id(uuid.uuid4())
                with self.assertRaises(ValueError):
                    services._resolve_pg_user_id("not-a-uuid")

                uid, db_doc, assigned_dir, safe_pdf = services._resolve_trusted_pg_document_paths(
                    doc_id,
                    require_pdf=True,
                    require_index=True,
                )
                self.assertEqual(uid, alice.id)
                self.assertTrue(assigned_dir.is_dir())
                self.assertTrue(safe_pdf.exists())
                self.assertTrue(safe_pdf.is_relative_to(assigned_dir))
                self.assertTrue(safe_pdf.name.startswith(f"{doc_id}_"))

                # Tampered DB storage keys must fail path containment validation
                outside_pdf = outside_dir / f"{doc_id}_stolen.pdf"
                outside_pdf.write_bytes(self.pdf_bytes)
                original_pdf_key = db_doc.pdf_storage_key
                with get_db_session() as sess:
                    row = repo.get_document_for_user(sess, doc_uuid, alice.id)
                    assert row is not None
                    row.pdf_storage_key = str(outside_pdf)
                with self.assertRaises(
                    document_manager.PDFValidationError,
                    msg="Tampered pdf_storage_key outside assigned_dir must fail resolution.",
                ):
                    services._resolve_trusted_pg_document_paths(doc_id)

                with get_db_session() as sess:
                    row = repo.get_document_for_user(sess, doc_uuid, alice.id)
                    assert row is not None
                    row.pdf_storage_key = original_pdf_key
                    row.chunks_storage_key = str(outside_dir / "chunks.json")
                with self.assertRaises(
                    document_manager.PDFValidationError,
                    msg="Tampered chunks_storage_key outside assigned_dir must fail resolution.",
                ):
                    services._resolve_trusted_pg_document_paths(doc_id)

    # ------------------------------------------------------------------
    # 4. Rejection of unauthorized cross-tenant document access
    # ------------------------------------------------------------------
    def test_cross_tenant_document_access_is_rejected_everywhere(self) -> None:
        with _isolated_pg_env():
            _, alice_doc = self._ingest_as(self.alice_claims, "alice_confidential.pdf")
            alice_doc_id = alice_doc["document_id"]
            alice_dir = alice_doc["storage_dir"]
            alice_pdf = alice_doc["pdf_path"]

            bob_state = _DummySessionState()
            with (
                patch.object(st, "session_state", bob_state),
                patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                patch("auth.service._read_streamlit_user_claims", return_value=self.bob_claims),
            ):
                _ = auth_service.require_authenticated_user(now_ts=self.now)
                self.assertEqual(services.fetch_all_documents(), [])
                self.assertIsNone(services.fetch_document(alice_doc_id))

                with patch("qa_engine.answer_question") as mock_qa:
                    for fn_call in (
                        lambda: services._resolve_trusted_pg_document_paths(alice_doc_id),
                        lambda: services.ask_document_question(
                            "What is inside?",
                            storage_dir=alice_dir,
                            document_id=alice_doc_id,
                        ),
                        lambda: services.render_pdf_page(
                            pdf_path=alice_pdf,
                            page_number=1,
                            document_id=alice_doc_id,
                        ),
                        lambda: services.get_extracted_page_text(
                            storage_dir=alice_dir,
                            page_number=1,
                            document_id=alice_doc_id,
                        ),
                        lambda: services.get_failed_ocr_pages(
                            storage_dir=alice_dir,
                            document_id=alice_doc_id,
                        ),
                        lambda: services.get_page_chunk_excerpts(
                            storage_dir=alice_dir,
                            page_numbers=[1],
                            document_id=alice_doc_id,
                        ),
                        lambda: services.check_document_index_exists(
                            storage_dir=alice_dir,
                            document_id=alice_doc_id,
                        ),
                        lambda: services.get_cached_document_summary(
                            storage_dir=alice_dir,
                            document_id=alice_doc_id,
                        ),
                        lambda: services.inspect_document_coverage(
                            storage_dir=alice_dir,
                            pdf_path=alice_pdf,
                            document_id=alice_doc_id,
                        ),
                        lambda: services.run_full_document_summary(
                            storage_dir=alice_dir,
                            pdf_path=alice_pdf,
                            document_id=alice_doc_id,
                        ),
                    ):
                        with self.assertRaises(
                            repo.OwnershipViolationError,
                            msg="Cross-tenant document operation must raise OwnershipViolationError.",
                        ):
                            fn_call()
                    mock_qa.assert_not_called()

    # ------------------------------------------------------------------
    # 5. PDF requirement enforcement in summarization services
    # ------------------------------------------------------------------
    def test_summarization_wrappers_enforce_pdf_and_ignore_untrusted_paths(self) -> None:
        with _isolated_pg_env() as (_, _, _, outside_dir):
            _, alice_doc = self._ingest_as(self.alice_claims, "sum_target.pdf")
            doc_id = alice_doc["document_id"]
            trusted_dir = Path(alice_doc["storage_dir"])
            trusted_pdf = Path(alice_doc["pdf_path"])
            outside_pdf = outside_dir / "spoofed.pdf"
            outside_pdf.write_bytes(self.pdf_bytes)

            alice_state = _DummySessionState()
            with (
                patch.object(st, "session_state", alice_state),
                patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                patch("auth.service._read_streamlit_user_claims", return_value=self.alice_claims),
            ):
                saved_bytes = trusted_pdf.read_bytes()
                trusted_pdf.unlink()

                with (
                    patch("document_summarizer.load_document_pages") as mock_load_pages,
                    patch("document_summarizer.summarize_document") as mock_summarize,
                ):
                    with self.assertRaises(
                        FileNotFoundError,
                        msg="inspect_document_coverage must fail before summarization when PDF is missing.",
                    ):
                        services.inspect_document_coverage(
                            storage_dir=str(outside_dir),
                            pdf_path=str(outside_pdf),
                            document_id=doc_id,
                        )
                    with self.assertRaises(
                        FileNotFoundError,
                        msg="run_full_document_summary must fail before summarization when PDF is missing.",
                    ):
                        services.run_full_document_summary(
                            storage_dir=str(outside_dir),
                            pdf_path=str(outside_pdf),
                            document_id=doc_id,
                        )
                    mock_load_pages.assert_not_called()
                    mock_summarize.assert_not_called()

                trusted_pdf.write_bytes(saved_bytes)

                with (
                    patch("document_summarizer.load_document_pages", return_value={"total_pages": 1}) as mock_load_pages,
                    patch("document_summarizer.summarize_document", return_value={"status": "completed"}) as mock_summarize,
                ):
                    services.inspect_document_coverage(
                        storage_dir=str(outside_dir),
                        pdf_path=str(outside_pdf),
                        document_id=doc_id,
                    )
                    services.run_full_document_summary(
                        storage_dir=str(outside_dir),
                        pdf_path=str(outside_pdf),
                        document_id=doc_id,
                    )
                    self.assertEqual(mock_load_pages.call_args.kwargs["storage_dir"], str(trusted_dir))
                    self.assertEqual(Path(mock_load_pages.call_args.kwargs["pdf_path"]).resolve(), trusted_pdf.resolve())
                    self.assertEqual(mock_summarize.call_args.kwargs["storage_dir"], str(trusted_dir))
                    self.assertEqual(Path(mock_summarize.call_args.kwargs["pdf_path"]).resolve(), trusted_pdf.resolve())

    # ------------------------------------------------------------------
    # 6. Safe tenant directory deletion & symlink/junction rejection
    # ------------------------------------------------------------------
    def test_safe_tenant_directory_deletion_rejects_links_and_junctions(self) -> None:
        with _isolated_pg_env() as (_, _, _, outside_dir):
            alice, alice_doc = self._ingest_as(self.alice_claims, "link_check.pdf")
            doc_hex = alice_doc["document_id"]
            assigned_dir = Path(alice_doc["storage_dir"])
            tenant_root = document_manager.get_tenant_root_dir(alice.id)
            victim_marker = outside_dir / "victim.txt"
            victim_marker.write_text("MUST_SURVIVE", encoding="utf-8")

            # Nested directory containing an unsafe link/junction must abort tree validation
            nested = assigned_dir / "nested"
            nested.mkdir(parents=True, exist_ok=True)
            nested_link = nested / "linked_out"

            symlink_created = False
            try:
                os.symlink(outside_dir, nested_link, target_is_directory=True)
                symlink_created = True
            except OSError:
                nested_link.mkdir(exist_ok=True)

            if symlink_created:
                with self.assertRaises(
                    document_manager.PDFValidationError,
                    msg="delete_tenant_document_files must reject real nested symlinks.",
                ):
                    document_manager.delete_tenant_document_files(alice.id, doc_hex)
                nested_link.unlink(missing_ok=True)
            else:
                real_is_link = document_manager._is_link_or_junction
                with patch.object(
                    document_manager,
                    "_is_link_or_junction",
                    side_effect=lambda p: Path(p) == nested_link or real_is_link(p),
                ):
                    with self.assertRaises(
                        document_manager.PDFValidationError,
                        msg="delete_tenant_document_files must reject detected directory links/junctions.",
                    ):
                        document_manager.delete_tenant_document_files(alice.id, doc_hex)

            # Tenant root ancestor link/junction check must also reject unsafe roots
            real_is_link = document_manager._is_link_or_junction
            with patch.object(
                document_manager,
                "_is_link_or_junction",
                side_effect=lambda p: Path(p) == tenant_root or real_is_link(p),
            ):
                with self.assertRaises(
                    document_manager.PDFValidationError,
                    msg="_has_symlink_component must reject a symlink/junction tenant root.",
                ):
                    document_manager.delete_tenant_document_files(alice.id, doc_hex)

            self.assertTrue(victim_marker.exists(), "Outside victim file must remain untouched.")
            self.assertTrue(document_manager.delete_tenant_document_files(alice.id, doc_hex))
            self.assertFalse(assigned_dir.exists(), "Clean tenant directory should be deleted.")

    # ------------------------------------------------------------------
    # 7. Orphan cleanup ledger creation, retrieval and retry behavior
    # ------------------------------------------------------------------
    def test_orphan_cleanup_ledger_creation_scoping_and_retry(self) -> None:
        with _isolated_pg_env():
            _, alice_doc = self._ingest_as(self.alice_claims, "orphan_target.pdf")
            alice_doc_id = alice_doc["document_id"]
            alice_dir = Path(alice_doc["storage_dir"])

            # Delete fails physically after DB deletion -> ledger records orphan cleanly
            alice_state = _DummySessionState()
            bob_state = _DummySessionState()
            with (
                patch.object(st, "session_state", alice_state),
                patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                patch("auth.service._read_streamlit_user_claims", return_value=self.alice_claims),
            ):
                with patch(
                    "document_manager.delete_tenant_document_files",
                    side_effect=PermissionError("locked by antivirus"),
                ):
                    removed = services.remove_document(alice_doc_id)
                self.assertFalse(removed)

                pending_alice = services.get_pending_orphan_cleanups()
                self.assertEqual(len(pending_alice), 1)
                entry = pending_alice[0]
                self.assertEqual(entry["document_id"], alice_doc_id)
                self.assertEqual(entry["reason"], "remove_document_cleanup_failure")
                self.assertEqual(entry["error_type"], "PermissionError")
                self.assertIn("recorded_at", entry)

                # Ledger file exists inside tenants/ and is read/validated cleanly
                ledger_path = services._orphan_cleanup_ledger_path(create_dir=False)
                self.assertIsNotNone(ledger_path)
                self.assertTrue(ledger_path.exists())

                # Bob cannot see or retry Alice's orphan record
                with (
                    patch.object(st, "session_state", bob_state),
                    patch("auth.service._read_streamlit_user_claims", return_value=self.bob_claims),
                ):
                    _ = auth_service.require_authenticated_user(now_ts=self.now)
                    self.assertEqual(services.get_pending_orphan_cleanups(), [])
                    self.assertFalse(services.retry_orphan_tenant_cleanup(alice_doc_id))
                    self.assertTrue(alice_dir.exists())

                # Retry still fails gracefully if OS cleanup raises again
                with patch(
                    "document_manager.delete_tenant_document_files",
                    side_effect=OSError("still busy"),
                ):
                    self.assertFalse(services.retry_orphan_tenant_cleanup(alice_doc_id))
                self.assertEqual(services.get_pending_orphan_cleanups()[0]["error_type"], "OSError")

                # Successful retry cleans physical directory and clears ledger
                self.assertTrue(services.retry_orphan_tenant_cleanup(alice_doc_id))
                self.assertFalse(alice_dir.exists())
                self.assertEqual(services.get_pending_orphan_cleanups(), [])

            # Attempting retry against a document still present in DB is rejected
            _, alice_active = self._ingest_as(self.alice_claims, "active_doc.pdf")
            with (
                patch.object(st, "session_state", alice_state),
                patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                patch("auth.service._read_streamlit_user_claims", return_value=self.alice_claims),
            ):
                active_u = auth_service.require_authenticated_user(now_ts=self.now)
                services._record_orphan_tenant_cleanup(
                    active_u.id,
                    alice_active["document_id"],
                    Path(alice_active["storage_dir"]),
                    reason="stale_entry",
                    error_type="OSError",
                )
                with self.assertRaises(ValueError):
                    services.retry_orphan_tenant_cleanup(alice_active["document_id"])

    # ------------------------------------------------------------------
    # 8. Prevention of deleting files belonging to another tenant
    # ------------------------------------------------------------------
    def test_cross_tenant_deletion_cannot_remove_other_tenant_files(self) -> None:
        with _isolated_pg_env():
            alice, alice_doc = self._ingest_as(self.alice_claims, "alice_keep.pdf")
            bob, _ = self._ingest_as(self.bob_claims, "bob_doc.pdf")
            alice_doc_id = alice_doc["document_id"]
            alice_dir = Path(alice_doc["storage_dir"])
            alice_pdf = Path(alice_doc["pdf_path"])

            bob_state = _DummySessionState()
            with (
                patch.object(st, "session_state", bob_state),
                patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                patch("auth.service._read_streamlit_user_claims", return_value=self.bob_claims),
            ):
                with self.assertRaises(repo.OwnershipViolationError):
                    services.remove_document(alice_doc_id)

            # Direct low-level helper must refuse expected_storage_dir pointing at Alice's dir
            with self.assertRaises(document_manager.PDFValidationError):
                document_manager.delete_tenant_document_files(
                    bob.id,
                    alice_doc_id,
                    expected_storage_dir=str(alice_dir),
                )

            with get_db_session() as sess:
                self.assertIsNotNone(repo.get_document_for_user(sess, uuid.UUID(alice_doc_id), alice.id))
            self.assertTrue(alice_dir.exists())
            self.assertTrue(alice_pdf.exists())

    # ------------------------------------------------------------------
    # 9. Ingestion cleanup when database creation fails
    # ------------------------------------------------------------------
    def test_ingest_pdf_cleans_up_on_db_failure_and_logs_on_cleanup_failure(self) -> None:
        with _isolated_pg_env():
            alice_state = _DummySessionState()
            captured_dirs: list[Path] = []
            real_process_doc = document_manager.process_document

            def _capturing_process_doc(*args, **kwargs):
                res = real_process_doc(*args, **kwargs)
                captured_dirs.append(Path(res["storage_dir"]))
                return res

            handler = _ListLogHandler()
            services.logger.addHandler(handler)
            try:
                with (
                    patch.object(st, "session_state", alice_state),
                    patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                    patch("auth.service._read_streamlit_user_claims", return_value=self.alice_claims),
                    patch("document_manager.process_pdf", side_effect=_fake_process_pdf),
                    patch("document_manager.build_vector_database", side_effect=_fake_build_vector_database),
                ):
                    # Case A: DB fails, cleanup succeeds cleanly, original DB exception preserved
                    with (
                        patch("document_manager.process_document", side_effect=_capturing_process_doc),
                        patch("ui.services.db_create_document", side_effect=RuntimeError("db_insert_boom")),
                    ):
                        with self.assertRaises(RuntimeError) as ctx_a:
                            services.ingest_pdf(_FakeUpload("fail_clean.pdf", self.pdf_bytes))
                        self.assertIn("db_insert_boom", str(ctx_a.exception))
                    self.assertEqual(len(captured_dirs), 1)
                    self.assertFalse(captured_dirs[0].exists(), "Orphan directory must be removed.")
                    self.assertEqual(services.get_pending_orphan_cleanups(), [])

                    # Case B: DB fails AND cleanup fails -> structured warning + recovery entry + re-raise
                    captured_dirs.clear()
                    handler.messages.clear()
                    with (
                        patch("document_manager.process_document", side_effect=_capturing_process_doc),
                        patch("ui.services.db_create_document", side_effect=RuntimeError("db_insert_boom_2")),
                        patch(
                            "document_manager.delete_tenant_document_files",
                            side_effect=PermissionError("win32 sharing violation"),
                        ),
                    ):
                        with self.assertRaises(RuntimeError) as ctx_b:
                            services.ingest_pdf(_FakeUpload("fail_orphan.pdf", self.pdf_bytes))
                        self.assertIn("db_insert_boom_2", str(ctx_b.exception))

                    orphan_dir = captured_dirs[0]
                    orphan_doc_id = orphan_dir.name
                    self.assertTrue(orphan_dir.exists())
                    self.assertTrue(
                        any(orphan_doc_id in m and "PermissionError" in m for m in handler.messages),
                        f"Expected doc UUID + PermissionError in logs, got {handler.messages!r}",
                    )
                    pending = services.get_pending_orphan_cleanups()
                    self.assertEqual(len(pending), 1)
                    self.assertEqual(pending[0]["document_id"], orphan_doc_id)
                    self.assertEqual(pending[0]["reason"], "ingest_db_failure")

                    self.assertTrue(services.retry_orphan_tenant_cleanup(orphan_doc_id))
                    self.assertFalse(orphan_dir.exists())
            finally:
                services.logger.removeHandler(handler)

    def test_ingest_pdf_post_processing_failures_and_post_commit_preservation(self) -> None:
        with _isolated_pg_env():
            alice_state = _DummySessionState()
            captured_dirs: list[Path] = []
            real_process_doc = document_manager.process_document

            def _capturing_process_doc(*args, **kwargs):
                res = real_process_doc(*args, **kwargs)
                captured_dirs.append(Path(res["storage_dir"]))
                return res

            with (
                patch.object(st, "session_state", alice_state),
                patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                patch("auth.service._read_streamlit_user_claims", return_value=self.alice_claims),
                patch("document_manager.process_pdf", side_effect=_fake_process_pdf),
                patch("document_manager.build_vector_database", side_effect=_fake_build_vector_database),
            ):
                alice = auth_service.require_authenticated_user(now_ts=self.now)

                # A. Failure resolving processed PDF path must clean up tenant dir and leave zero DB rows
                captured_dirs.clear()
                real_resolve = document_manager.resolve_managed_path

                def _fail_pdf_resolve(raw_path, allowed_dir, *, require_prefix=None):
                    if captured_dirs and require_prefix and require_prefix.endswith("_") and len(require_prefix) == 33:
                        raise document_manager.PDFValidationError("simulated pdf path resolve failure")
                    return real_resolve(raw_path, allowed_dir, require_prefix=require_prefix)

                with (
                    patch("document_manager.process_document", side_effect=_capturing_process_doc),
                    patch("document_manager.resolve_managed_path", side_effect=_fail_pdf_resolve),
                ):
                    with self.assertRaises(document_manager.PDFValidationError) as ctx_res:
                        services.ingest_pdf(_FakeUpload("fail_resolve.pdf", self.pdf_bytes))
                    self.assertIn("simulated pdf path resolve failure", str(ctx_res.exception))
                self.assertEqual(len(captured_dirs), 1)
                self.assertFalse(captured_dirs[0].exists(), "Failed path resolution must not leave orphan dir.")
                with get_db_session() as sess:
                    self.assertEqual(repo.list_documents_for_user(sess, alice.id), [])

                # B. Failure reading PDF bytes for hashing must clean up tenant dir cleanly
                captured_dirs.clear()
                real_read_bytes = Path.read_bytes

                def _fail_pdf_read_bytes(self_path: Path) -> bytes:
                    if self_path.name.endswith("fail_read.pdf"):
                        raise OSError("simulated disk read failure")
                    return real_read_bytes(self_path)

                with (
                    patch("document_manager.process_document", side_effect=_capturing_process_doc),
                    patch.object(Path, "read_bytes", _fail_pdf_read_bytes),
                ):
                    with self.assertRaises(OSError) as ctx_read:
                        services.ingest_pdf(_FakeUpload("fail_read.pdf", self.pdf_bytes))
                    self.assertIn("simulated disk read failure", str(ctx_read.exception))
                self.assertEqual(len(captured_dirs), 1)
                self.assertFalse(captured_dirs[0].exists(), "Failed PDF read must not leave orphan dir.")
                with get_db_session() as sess:
                    self.assertEqual(repo.list_documents_for_user(sess, alice.id), [])

                # C. Failure hashing PDF bytes must clean up tenant dir cleanly
                captured_dirs.clear()
                with (
                    patch("document_manager.process_document", side_effect=_capturing_process_doc),
                    patch("ui.services.hashlib.sha256", side_effect=RuntimeError("simulated sha256 failure")),
                ):
                    with self.assertRaises(RuntimeError) as ctx_hash:
                        services.ingest_pdf(_FakeUpload("fail_hash.pdf", self.pdf_bytes))
                    self.assertIn("simulated sha256 failure", str(ctx_hash.exception))
                self.assertEqual(len(captured_dirs), 1)
                self.assertFalse(captured_dirs[0].exists(), "Failed hashing must not leave orphan dir.")
                with get_db_session() as sess:
                    self.assertEqual(repo.list_documents_for_user(sess, alice.id), [])

                # D. Failure in _db_doc_to_ui_dict AFTER DB commit MUST keep committed DB row & physical files
                captured_dirs.clear()
                with (
                    patch("document_manager.process_document", side_effect=_capturing_process_doc),
                    patch("ui.services._db_doc_to_ui_dict", side_effect=RuntimeError("simulated ui dict failure")),
                ):
                    with self.assertRaises(RuntimeError) as ctx_ui:
                        services.ingest_pdf(_FakeUpload("post_commit_keep.pdf", self.pdf_bytes))
                    self.assertIn("simulated ui dict failure", str(ctx_ui.exception))

                committed_dir = captured_dirs[0]
                committed_doc_id = committed_dir.name
                self.assertTrue(
                    committed_dir.exists(),
                    "Committed document physical directory MUST NOT be deleted when _db_doc_to_ui_dict fails.",
                )
                self.assertTrue((committed_dir / f"{committed_doc_id}_post_commit_keep.pdf").exists())
                self.assertTrue((committed_dir / "index.faiss").exists())
                self.assertEqual(
                    services.get_pending_orphan_cleanups(),
                    [],
                    "Post-commit presentation failure must not record a false orphan cleanup.",
                )
                with get_db_session() as sess:
                    committed_row = repo.get_document_for_user(sess, uuid.UUID(committed_doc_id), alice.id)
                    self.assertIsNotNone(committed_row, "Committed DB record must remain present.")

    def test_orphan_ledger_concurrency_symlink_safety_and_retry_ledger_failure(self) -> None:
        with _isolated_pg_env() as (_, _, data_dir, outside_dir):
            alice_state = _DummySessionState()
            with (
                patch.object(st, "session_state", alice_state),
                patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                patch("auth.service._read_streamlit_user_claims", return_value=self.alice_claims),
            ):
                alice = auth_service.require_authenticated_user(now_ts=self.now)

                # 1. Concurrent ledger writes & removals must not overwrite one another
                doc_ids = [uuid.uuid4().hex for _ in range(8)]
                with ThreadPoolExecutor(max_workers=8) as pool:
                    results = list(
                        pool.map(
                            lambda did: services._record_orphan_tenant_cleanup(
                                alice.id,
                                did,
                                data_dir / "tenants" / alice.id.hex / did,
                                reason="concurrent_test",
                                error_type="PermissionError",
                            ),
                            doc_ids,
                        )
                    )
                self.assertTrue(all(results))
                recorded_ids = {item["document_id"] for item in services.get_pending_orphan_cleanups()}
                self.assertEqual(recorded_ids, set(doc_ids), "Concurrent writes lost orphan ledger entries.")

                with ThreadPoolExecutor(max_workers=4) as pool:
                    rem_results = list(
                        pool.map(
                            lambda did: services._remove_orphan_tenant_cleanup(alice.id, did),
                            doc_ids[:4],
                        )
                    )
                self.assertTrue(all(rem_results))
                remaining_ids = {item["document_id"] for item in services.get_pending_orphan_cleanups()}
                self.assertEqual(remaining_ids, set(doc_ids[4:]), "Concurrent removals lost sibling entries.")

                # Clear remaining entries cleanly before testing failure modes
                for did in doc_ids[4:]:
                    self.assertTrue(services._remove_orphan_tenant_cleanup(alice.id, did))

                # 2. Retry must return False if clearing the ledger entry fails after physical deletion
                _, alice_doc = self._ingest_as(self.alice_claims, "ledger_retry_fail.pdf")
                orphan_id = alice_doc["document_id"]
                orphan_dir = Path(alice_doc["storage_dir"])
                with patch(
                    "document_manager.delete_tenant_document_files",
                    side_effect=PermissionError("locked initially"),
                ):
                    self.assertFalse(services.remove_document(orphan_id))
                self.assertTrue(orphan_dir.exists())

                with patch(
                    "ui.services._write_orphan_cleanup_ledger_unlocked",
                    side_effect=PermissionError("ledger locked"),
                ):
                    retry_ok = services.retry_orphan_tenant_cleanup(orphan_id)
                self.assertFalse(
                    retry_ok,
                    "retry_orphan_tenant_cleanup must return False when removing ledger entry fails.",
                )
                self.assertEqual(len(services.get_pending_orphan_cleanups()), 1)

                # Subsequent retry succeeds cleanly when ledger is writable again
                self.assertTrue(services.retry_orphan_tenant_cleanup(orphan_id))
                self.assertEqual(services.get_pending_orphan_cleanups(), [])

                # 3. Symlink/junction checks on tenants directory & ledger file itself
                tenants_dir = data_dir / "tenants"
                tenants_dir.mkdir(parents=True, exist_ok=True)
                ledger_file = tenants_dir / services._ORPHAN_CLEANUP_LEDGER_NAME
                outside_target = outside_dir / "evil_ledger.json"
                outside_target.write_text("{}", encoding="utf-8")

                real_is_link = document_manager._is_link_or_junction
                with patch.object(
                    document_manager,
                    "_is_link_or_junction",
                    side_effect=lambda p: Path(p) == tenants_dir or real_is_link(p),
                ):
                    with self.assertRaises(document_manager.PDFValidationError):
                        services._orphan_cleanup_ledger_path(create_dir=False)

                ledger_file.write_text("{}", encoding="utf-8")
                with patch.object(
                    document_manager,
                    "_is_link_or_junction",
                    side_effect=lambda p: Path(p) == ledger_file or real_is_link(p),
                ):
                    with self.assertRaises(document_manager.PDFValidationError):
                        services._read_orphan_cleanup_ledger()
                    self.assertFalse(
                        services._record_orphan_tenant_cleanup(
                            alice.id,
                            uuid.uuid4().hex,
                            tenants_dir / alice.id.hex / ("c" * 32),
                            reason="symlink_guard_test",
                            error_type="OSError",
                        )
                    )

    # ------------------------------------------------------------------
    # 10. Correct handling of physical deletion failures
    # ------------------------------------------------------------------
    def test_remove_document_tree_validation_and_physical_failure_handling(self) -> None:
        with _isolated_pg_env():
            alice, alice_doc = self._ingest_as(self.alice_claims, "del_fail.pdf")
            doc_id = alice_doc["document_id"]
            doc_uuid = uuid.UUID(doc_id)
            doc_dir = Path(alice_doc["storage_dir"])

            alice_state = _DummySessionState()
            handler = _ListLogHandler()
            services.logger.addHandler(handler)
            try:
                with (
                    patch.object(st, "session_state", alice_state),
                    patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                    patch("auth.service._read_streamlit_user_claims", return_value=self.alice_claims),
                ):
                    # Unsafe directory tree aborts BEFORE deleting DB record
                    with patch(
                        "document_manager._validate_directory_tree_no_links",
                        side_effect=document_manager.PDFValidationError("junction found"),
                    ):
                        with self.assertRaises(document_manager.PDFValidationError):
                            services.remove_document(doc_id)

                    with get_db_session() as sess:
                        self.assertIsNotNone(
                            repo.get_document_for_user(sess, doc_uuid, alice.id),
                            "DB row must NOT be deleted if pre-deletion tree validation fails.",
                        )

                    # If DB deletion commits but physical cleanup raises -> returns False & logs/records
                    handler.messages.clear()
                    with patch(
                        "document_manager.delete_tenant_document_files",
                        side_effect=PermissionError("locked handle"),
                    ):
                        ok = services.remove_document(doc_id)
                    self.assertFalse(ok, "remove_document must return False when physical cleanup fails.")
                    self.assertTrue(doc_dir.exists())
                    self.assertTrue(any(doc_id in m and "PermissionError" in m for m in handler.messages))
                    pending = services.get_pending_orphan_cleanups()
                    self.assertEqual(len(pending), 1)
                    self.assertEqual(pending[0]["document_id"], doc_id)

                    # Recovery cleanup completes cleanly
                    self.assertTrue(services.retry_orphan_tenant_cleanup(doc_id))
                    self.assertFalse(doc_dir.exists())
            finally:
                services.logger.removeHandler(handler)

    # ------------------------------------------------------------------
    # 11. Dashboard stats & file-size scoped to authenticated tenant + views
    # ------------------------------------------------------------------
    def test_dashboard_stats_file_size_and_view_callers_tenant_scoped(self) -> None:
        with _isolated_pg_env() as (_, docs_dir, data_dir, outside_dir):
            _, alice_doc = self._ingest_as(self.alice_claims, "stats_alice.pdf")
            alice_doc_id = alice_doc["document_id"]
            alice_pdf = Path(alice_doc["pdf_path"])
            alice_dir = Path(alice_doc["storage_dir"])
            outside_file = outside_dir / "outside.bin"
            outside_file.write_bytes(b"SECRET_BYTES" * 100)

            alice_state = _DummySessionState()
            bob_state = _DummySessionState()

            with (
                patch.object(st, "session_state", alice_state),
                patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                patch("auth.service._read_streamlit_user_claims", return_value=self.alice_claims),
            ):
                stats = services.get_dashboard_stats([alice_doc], {})
                self.assertTrue(stats["vdb_healthy"])
                self.assertEqual(stats["vdb_status"], "Active")
                self.assertEqual(stats["total_vectors"], 1)

                # Spoofed document_id + real storage_dir must raise OwnershipViolationError
                spoofed = dict(alice_doc)
                spoofed["document_id"] = uuid.uuid4().hex
                spoofed["storage_dir"] = str(alice_dir)
                with self.assertRaises(repo.OwnershipViolationError):
                    services.get_dashboard_stats([spoofed], {})

                size_str = services.format_file_size(alice_pdf, document_id=alice_doc_id)
                self.assertRegex(size_str, r"\d+(\.\d+)?\s+(B|KB|MB)")

                with self.assertRaises(
                    document_manager.PDFValidationError,
                    msg="format_file_size without document_id must reject paths outside tenant root.",
                ):
                    services.format_file_size(outside_file)

            with (
                patch.object(st, "session_state", bob_state),
                patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                patch("auth.service._read_streamlit_user_claims", return_value=self.bob_claims),
            ):
                with self.assertRaises(repo.OwnershipViolationError):
                    services.format_file_size("", document_id=alice_doc_id)

            # Local mode continues working cleanly
            with patch("ui.services.is_postgres_mode", return_value=False):
                local_pdf = docs_dir / "local_doc.pdf"
                local_pdf.write_bytes(self.pdf_bytes)
                local_storage = data_dir / uuid.uuid4().hex
                _write_valid_legacy_vector_pair(
                    local_storage,
                    [{"page": 1, "text": f"Local vector chunk {i}."} for i in range(3)],
                    dim=4,
                )
                self.assertRegex(services.format_file_size(local_pdf), r"\d+(\.\d+)?\s+(B|KB|MB)")
                local_stats = services.get_dashboard_stats(
                    [
                        {
                            "document_id": local_storage.name,
                            "storage_dir": str(local_storage),
                            "total_pages": 1,
                            "total_chunks": 3,
                        }
                    ],
                    {},
                )
                self.assertTrue(local_stats["vdb_healthy"])
                self.assertEqual(local_stats["total_vectors"], 3)

            # Verify UI views pass document_id to format_file_size and inspect remove_document return value
            import ui.views.dashboard as view_dashboard
            import ui.views.documents as view_documents
            import ui.views.workspace as view_workspace

            self.assertIn(
                "format_file_size(doc.get(\"pdf_path\", \"\"), document_id=doc_id)",
                inspect.getsource(view_dashboard),
            )
            docs_src = inspect.getsource(view_documents)
            self.assertIn("format_file_size(doc.get(\"pdf_path\", \"\"), document_id=doc_id)", docs_src)
            self.assertIn("removed_physically = remove_document(doc_id)", docs_src)
            self.assertIn(
                "format_file_size(doc.get(\"pdf_path\", \"\"), document_id=doc_id)",
                inspect.getsource(view_workspace),
            )

    # ------------------------------------------------------------------
    # 12. Auth & repository baseline invariants (auth/service.py & db/repositories.py)
    # ------------------------------------------------------------------
    def test_auth_provider_binding_fresh_admin_and_repository_scoping(self) -> None:
        with _isolated_pg_env():
            state = _DummySessionState()
            with (
                patch.object(st, "session_state", state),
                patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                patch("auth.service._read_streamlit_user_claims", return_value=self.alice_claims),
            ):
                # Manipulated provider claim does not alter DB identity provider ("auth0")
                spoofed_claims = dict(self.alice_claims, provider="evil-idp", role="admin")
                parsed = auth_service.extract_and_validate_oidc_claims(
                    spoofed_claims,
                    expected_issuer=self.AUTH0_ISSUER,
                    now_ts=self.now,
                )
                self.assertEqual(parsed["auth_provider"], auth_service.TRUSTED_AUTH_PROVIDER)

                # Fail-closed when expected_issuer is missing
                with self.assertRaises(auth_service.OIDCValidationError):
                    auth_service.extract_and_validate_oidc_claims(
                        self.alice_claims,
                        expected_issuer=None,
                        now_ts=self.now,
                    )

                alice = auth_service.require_authenticated_user(now_ts=self.now)
                self.assertEqual(alice.role, "user")

                # Promote in DB, pass require_admin, then revoke in DB -> cached object fails
                with get_db_session() as sess:
                    row = repo.get_user_by_id(sess, alice.id)
                    assert row is not None
                    row.role = "admin"
                promoted = auth_service.require_admin(alice, now_ts=self.now)
                self.assertEqual(promoted.role, "admin")

                with get_db_session() as sess:
                    row = repo.get_user_by_id(sess, alice.id)
                    assert row is not None
                    row.role = "user"
                with self.assertRaises(auth_service.AdminRequiredError):
                    auth_service.require_admin(promoted, now_ts=self.now)

                # Repository identity & message validation
                with get_db_session() as sess:
                    doc = repo.create_document(
                        sess,
                        user_id=alice.id,
                        original_filename="repo.pdf",
                        pdf_storage_key="k",
                        file_size_bytes=10,
                        sha256_hash="0" * 64,
                    )
                    conv = repo.create_conversation_for_user(
                        sess,
                        user_id=alice.id,
                        document_id=doc.id,
                        title="Repo Chat",
                    )
                    with self.assertRaises(ValueError):
                        repo.create_message_for_user(
                            sess,
                            user_id=alice.id,
                            conversation_id=conv.id,
                            role="system",
                            content="forbidden role",
                        )
                    msg = repo.create_message_for_user(
                        sess,
                        user_id=alice.id,
                        conversation_id=conv.id,
                        role="user",
                        content="hello",
                        sources_json=[{"page": 1, "score": 0.9}],
                    )
                    self.assertEqual(msg.role, "user")

    # ------------------------------------------------------------------
    # 13. Orphan ledger strict schema validation & untrusted assigned_dir
    # ------------------------------------------------------------------
    def test_orphan_ledger_strict_schema_validation_and_bounds(self) -> None:
        with _isolated_pg_env() as (_, _, data_dir, outside_dir):
            alice_state = _DummySessionState()
            handler = _ListLogHandler()
            services.logger.addHandler(handler)
            try:
                with (
                    patch.object(st, "session_state", alice_state),
                    patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                    patch("auth.service._read_streamlit_user_claims", return_value=self.alice_claims),
                ):
                    alice = auth_service.require_authenticated_user(now_ts=self.now)
                    tenants_dir = data_dir / "tenants"
                    tenants_dir.mkdir(parents=True, exist_ok=True)
                    ledger_file = tenants_dir / services._ORPHAN_CLEANUP_LEDGER_NAME

                    # 1. Non-dict JSON root rejected & logs must never expose path
                    ledger_file.write_text('["not", "a", "dict"]', encoding="utf-8")
                    handler.messages.clear()
                    self.assertEqual(services.get_pending_orphan_cleanups(), [])
                    self.assertTrue(any("JSON root must be a dictionary" in m for m in handler.messages))
                    for msg in handler.messages:
                        self.assertNotIn(str(ledger_file), msg)
                        self.assertNotIn(str(data_dir), msg)

                    # 2. Malformed entries skipped while valid entry + spoofed assigned_dir safely handled
                    valid_doc_id = uuid.uuid4().hex
                    wrong_doc_id = uuid.uuid4().hex
                    spoofed_target = outside_dir / "must_not_delete"
                    spoofed_target.mkdir(parents=True, exist_ok=True)
                    spoofed_file = spoofed_target / "keep.txt"
                    spoofed_file.write_text("KEEP", encoding="utf-8")

                    now_iso = utc_now().isoformat()
                    raw_entries = {
                        # Valid entry with spoofed assigned_dir (recovery must ignore ledger path)
                        f"{alice.id.hex}:{valid_doc_id}": {
                            "tenant_id": alice.id.hex,
                            "document_id": valid_doc_id,
                            "assigned_dir": str(spoofed_target),
                            "reason": "ingest_db_failure",
                            "error_type": "RuntimeError",
                            "recorded_at": now_iso,
                        },
                        # Mismatched key
                        f"{alice.id.hex}:{wrong_doc_id}": {
                            "tenant_id": alice.id.hex,
                            "document_id": uuid.uuid4().hex,
                            "assigned_dir": "x",
                            "reason": "r",
                            "error_type": "E",
                            "recorded_at": now_iso,
                        },
                        # Invalid UUID
                        f"bad-tenant:{uuid.uuid4().hex}": {
                            "tenant_id": "bad-tenant",
                            "document_id": uuid.uuid4().hex,
                            "assigned_dir": "x",
                            "reason": "r",
                            "error_type": "E",
                            "recorded_at": now_iso,
                        },
                        # Wrong field type + missing field
                        f"{alice.id.hex}:{uuid.uuid4().hex}": {
                            "tenant_id": alice.id.hex,
                            "document_id": uuid.uuid4().hex,
                            "assigned_dir": "x",
                            "reason": 12345,
                            "error_type": "E",
                        },
                        # Oversized reason string
                        f"{alice.id.hex}:{uuid.uuid4().hex}": {
                            "tenant_id": alice.id.hex,
                            "document_id": uuid.uuid4().hex,
                            "assigned_dir": "x",
                            "reason": "r" * (services._MAX_ORPHAN_FIELD_LEN + 10),
                            "error_type": "E",
                            "recorded_at": now_iso,
                        },
                        # Invalid timestamp
                        f"{alice.id.hex}:{uuid.uuid4().hex}": {
                            "tenant_id": alice.id.hex,
                            "document_id": uuid.uuid4().hex,
                            "assigned_dir": "x",
                            "reason": "r",
                            "error_type": "E",
                            "recorded_at": "not-an-iso-timestamp",
                        },
                    }
                    ledger_file.write_text(json.dumps(raw_entries), encoding="utf-8")
                    handler.messages.clear()
                    pending = services.get_pending_orphan_cleanups()
                    self.assertEqual(len(pending), 1, "Only the single schema-valid entry may be accepted.")
                    self.assertEqual(pending[0]["document_id"], valid_doc_id)
                    expected_trusted_dir = str(document_manager.get_tenant_document_dir(alice.id, valid_doc_id))
                    self.assertEqual(
                        pending[0]["assigned_dir"],
                        expected_trusted_dir,
                        "get_pending_orphan_cleanups must never return untrusted assigned_dir from ledger.",
                    )
                    self.assertTrue(any("Skipped 5 malformed" in m for m in handler.messages))

                    # Retry must delete ONLY derived tenant dir (even if nonexistent) and never spoofed_target
                    self.assertTrue(services.retry_orphan_tenant_cleanup(valid_doc_id))
                    self.assertTrue(spoofed_file.exists(), "Recovery touched spoofed assigned_dir!")

                    # 3. Record count limit enforced on read and write
                    capped_entries = {}
                    for _ in range(5):
                        d_hex = uuid.uuid4().hex
                        capped_entries[f"{alice.id.hex}:{d_hex}"] = {
                            "tenant_id": alice.id.hex,
                            "document_id": d_hex,
                            "assigned_dir": "trusted",
                            "reason": "cap_test",
                            "error_type": "OSError",
                            "recorded_at": now_iso,
                        }
                    ledger_file.write_text(json.dumps(capped_entries), encoding="utf-8")
                    with patch.object(services, "_MAX_ORPHAN_LEDGER_RECORDS", 3):
                        handler.messages.clear()
                        capped_read = services.get_pending_orphan_cleanups()
                        self.assertEqual(len(capped_read), 3)
                        self.assertTrue(any("exceeds limit" in m for m in handler.messages))

                        with self.assertRaises(ValueError):
                            services._write_orphan_cleanup_ledger(capped_entries)

                        self.assertFalse(
                            services._record_orphan_tenant_cleanup(
                                alice.id,
                                uuid.uuid4().hex,
                                tenants_dir / alice.id.hex / ("a" * 32),
                                reason="overflow",
                                error_type="OSError",
                            )
                        )

                    # 4. Oversized byte limit rejected safely
                    ledger_file.unlink(missing_ok=True)
                    ledger_file.write_text('{"a": "b"}', encoding="utf-8")
                    with patch.object(services, "_MAX_ORPHAN_LEDGER_FILE_BYTES", 2):
                        handler.messages.clear()
                        self.assertEqual(services.get_pending_orphan_cleanups(), [])
                        self.assertTrue(any("exceeds size limit" in m for m in handler.messages))
            finally:
                services.logger.removeHandler(handler)

    # ------------------------------------------------------------------
    # 14. Lock-file TOCTOU, O_NOFOLLOW, regular-file & post-mkdir guards
    # ------------------------------------------------------------------
    def test_orphan_lockfile_and_tenants_dir_toctou_hardening(self) -> None:
        with _isolated_pg_env() as (_, _, data_dir, outside_dir):
            tenants_dir = data_dir / "tenants"

            # 1. Post-mkdir validation fails closed if tenants_dir becomes a link/junction
            real_has_sym = document_manager._has_symlink_component
            call_count = 0

            def _post_mkdir_symlink(path: Path, base: Path) -> bool:
                nonlocal call_count
                if Path(path) == tenants_dir:
                    call_count += 1
                    # First check passes before mkdir; second check immediately after mkdir detects link
                    if call_count >= 2:
                        return True
                return real_has_sym(path, base)

            with patch.object(document_manager, "_has_symlink_component", side_effect=_post_mkdir_symlink):
                with self.assertRaises(document_manager.PDFValidationError):
                    services._orphan_cleanup_ledger_path(create_dir=True)

            shutil.rmtree(tenants_dir, ignore_errors=True)

            # 2. Normal Windows lockfile path executes cleanly and acquires advisory lock
            with services._orphan_ledger_lock(create_dir=True) as lp:
                self.assertIsNotNone(lp)
                lock_file = tenants_dir / services._ORPHAN_CLEANUP_LOCK_NAME
                self.assertTrue(lock_file.exists())

            # 3. O_NOFOLLOW is passed to os.open whenever the platform defines it
            seen_flags: list[int] = []
            real_os_open = os.open

            def _spy_open(path_str: str, flags: int, *args: Any, **kwargs: Any) -> int:
                seen_flags.append(flags)
                # Strip simulated O_NOFOLLOW bit before invoking Windows MSVCRT os.open
                native_flags = flags & ~0x20000
                return real_os_open(path_str, native_flags, *args, **kwargs)

            with (
                patch.object(os, "O_NOFOLLOW", 0x20000, create=True),
                patch("ui.services.os.open", side_effect=_spy_open),
            ):
                with services._orphan_ledger_lock(create_dir=True):
                    pass
            self.assertTrue(any((f & 0x20000) == 0x20000 for f in seen_flags))

            # 4. Non-regular fd mode (e.g., FIFO/dir) rejected after open & fd closed
            real_os_fstat = os.fstat
            real_os_close = os.close
            closed_fds: list[int] = []

            def _spy_close(fd_val: int) -> None:
                closed_fds.append(fd_val)
                real_os_close(fd_val)

            def _fake_fifo_fstat(fd_val: int):
                st_obj = real_os_fstat(fd_val)
                return os.stat_result((stat.S_IFIFO | 0o600,) + tuple(st_obj[1:]))

            with (
                patch("ui.services.os.fstat", side_effect=_fake_fifo_fstat),
                patch("ui.services.os.close", side_effect=_spy_close),
            ):
                with self.assertRaises(document_manager.PDFValidationError):
                    with services._orphan_ledger_lock(create_dir=True):
                        pass
            self.assertTrue(len(closed_fds) >= 1, "Opened lock fd must always be closed on rejection.")

            # 5. Swapped inode / TOCTOU mismatch between fstat and lstat rejected cleanly
            real_os_lstat = os.lstat

            def _swapped_lstat(path_str: str):
                st_obj = real_os_lstat(path_str)
                # Mutate st_ino (index 1) and st_dev (index 2) to simulate TOCTOU replacement
                vals = list(st_obj)
                vals[1] = (vals[1] or 100) + 999
                vals[2] = (vals[2] or 1) + 7
                return os.stat_result(vals)

            with patch("ui.services.os.lstat", side_effect=_swapped_lstat):
                with self.assertRaises(document_manager.PDFValidationError):
                    with services._orphan_ledger_lock(create_dir=True):
                        pass

            # 6. Lock-file symlink rejection (real symlink where supported, else lstat/resolve fallback)
            lock_file = tenants_dir / services._ORPHAN_CLEANUP_LOCK_NAME
            lock_file.unlink(missing_ok=True)
            outside_lock = outside_dir / "outside.lock"
            outside_lock.write_text("x", encoding="utf-8")

            symlink_supported = False
            try:
                os.symlink(outside_lock, lock_file)
                symlink_supported = True
            except OSError:
                symlink_supported = False

            if symlink_supported:
                with self.assertRaises(document_manager.PDFValidationError):
                    with services._orphan_ledger_lock(create_dir=True):
                        pass
                lock_file.unlink(missing_ok=True)
            else:
                lock_file.write_bytes(b"\0")
                real_is_link = document_manager._is_link_or_junction
                with patch.object(
                    document_manager,
                    "_is_link_or_junction",
                    side_effect=lambda p: Path(p) == lock_file or real_is_link(p),
                ):
                    with self.assertRaises(document_manager.PDFValidationError):
                        with services._orphan_ledger_lock(create_dir=True):
                            pass

    # ------------------------------------------------------------------
    # 15. Ledger-file TOCTOU, bounded reads & descriptor closure
    # ------------------------------------------------------------------
    def test_orphan_ledger_read_toctou_bounded_read_and_descriptor_close(self) -> None:
        with _isolated_pg_env() as (_, _, data_dir, _):
            alice_state = _DummySessionState()
            handler = _ListLogHandler()
            services.logger.addHandler(handler)
            try:
                with (
                    patch.object(st, "session_state", alice_state),
                    patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                    patch("auth.service._read_streamlit_user_claims", return_value=self.alice_claims),
                ):
                    alice = auth_service.require_authenticated_user(now_ts=self.now)
                    tenants_dir = data_dir / "tenants"
                    tenants_dir.mkdir(parents=True, exist_ok=True)
                    ledger_file = tenants_dir / services._ORPHAN_CLEANUP_LEDGER_NAME
                    valid_doc_id = uuid.uuid4().hex
                    now_iso = utc_now().isoformat()
                    valid_payload = {
                        f"{alice.id.hex}:{valid_doc_id}": {
                            "tenant_id": alice.id.hex,
                            "document_id": valid_doc_id,
                            "assigned_dir": str(tenants_dir / alice.id.hex / valid_doc_id),
                            "reason": "read_toctou_test",
                            "error_type": "OSError",
                            "recorded_at": now_iso,
                        }
                    }
                    ledger_file.write_text(json.dumps(valid_payload), encoding="utf-8")

                    real_os_open = os.open
                    real_os_fstat = os.fstat
                    real_os_lstat = os.lstat
                    real_os_close = os.close

                    # 1. Non-regular fd (FIFO) rejected and opened fd always closed
                    closed_fds: list[int] = []

                    def _spy_close(fd_val: int) -> None:
                        closed_fds.append(fd_val)
                        real_os_close(fd_val)

                    def _fifo_fstat(fd_val: int):
                        st_obj = real_os_fstat(fd_val)
                        return os.stat_result((stat.S_IFIFO | 0o600,) + tuple(st_obj[1:]))

                    with (
                        patch("ui.services.os.fstat", side_effect=_fifo_fstat),
                        patch("ui.services.os.close", side_effect=_spy_close),
                    ):
                        with self.assertRaises(document_manager.PDFValidationError):
                            services._read_orphan_cleanup_ledger_unlocked(ledger_file)
                    self.assertTrue(len(closed_fds) >= 1, "Opened ledger fd must always be closed.")

                    # 2. lstat symlink and dev/ino swap after opening rejected cleanly & fd closed
                    closed_fds.clear()

                    def _symlink_lstat(path_str: str):
                        st_obj = real_os_lstat(path_str)
                        return os.stat_result((stat.S_IFLNK | 0o777,) + tuple(st_obj[1:]))

                    with (
                        patch("ui.services.os.lstat", side_effect=_symlink_lstat),
                        patch("ui.services.os.close", side_effect=_spy_close),
                    ):
                        with self.assertRaises(document_manager.PDFValidationError):
                            services._read_orphan_cleanup_ledger_unlocked(ledger_file)
                    self.assertTrue(len(closed_fds) >= 1)

                    closed_fds.clear()

                    def _swapped_lstat(path_str: str):
                        st_obj = real_os_lstat(path_str)
                        vals = list(st_obj)
                        vals[1] = (vals[1] or 50) + 123
                        vals[2] = (vals[2] or 1) + 3
                        return os.stat_result(vals)

                    with (
                        patch("ui.services.os.lstat", side_effect=_swapped_lstat),
                        patch("ui.services.os.close", side_effect=_spy_close),
                    ):
                        with self.assertRaises(document_manager.PDFValidationError):
                            services._read_orphan_cleanup_ledger_unlocked(ledger_file)
                    self.assertTrue(len(closed_fds) >= 1)

                    # 3. Parent symlinked SPECIFICALLY AFTER os.open() succeeds -> post-open check fails & closes fd
                    real_has_sym = document_manager._has_symlink_component
                    opened_fds: list[int] = []
                    closed_fds.clear()

                    def _track_open(path_str: str, flags: int, *args: Any, **kwargs: Any) -> int:
                        fd_val = real_os_open(path_str, flags, *args, **kwargs)
                        opened_fds.append(fd_val)
                        return fd_val

                    def _post_open_parent_symlink(path: Path, base: Path) -> bool:
                        # Allow initial resolve_managed_path check before os.open(), then flip AFTER open
                        if opened_fds and Path(path) == tenants_dir:
                            return True
                        return real_has_sym(path, base)

                    with (
                        patch("ui.services.os.open", side_effect=_track_open),
                        patch("ui.services.os.close", side_effect=_spy_close),
                        patch.object(
                            document_manager,
                            "_has_symlink_component",
                            side_effect=_post_open_parent_symlink,
                        ),
                    ):
                        with self.assertRaises(document_manager.PDFValidationError):
                            services._read_orphan_cleanup_ledger_unlocked(ledger_file)
                    self.assertEqual(len(opened_fds), 1, "Initial pre-open check must pass so post-open check runs.")
                    self.assertEqual(closed_fds, opened_fds, "Opened ledger fd must be closed after post-open failure.")

                    # 4. O_NONBLOCK + O_NOFOLLOW ELOOP handling & flag forwarding on platforms defining them
                    seen_flags: list[int] = []

                    def _spy_read_open(path_str: str, flags: int, *args: Any, **kwargs: Any) -> int:
                        seen_flags.append(flags)
                        return real_os_open(path_str, flags & ~(0x20000 | 0x40000), *args, **kwargs)

                    with (
                        patch.object(os, "O_NOFOLLOW", 0x20000, create=True),
                        patch.object(os, "O_NONBLOCK", 0x40000, create=True),
                        patch("ui.services.os.open", side_effect=_spy_read_open),
                    ):
                        loaded = services._read_orphan_cleanup_ledger_unlocked(ledger_file)
                        self.assertIn(f"{alice.id.hex}:{valid_doc_id}", loaded)
                    self.assertTrue(
                        any((f & (0x20000 | 0x40000)) == (0x20000 | 0x40000) for f in seen_flags),
                        f"Expected O_NOFOLLOW | O_NONBLOCK in os.open flags, got {seen_flags!r}",
                    )

                    eloop_err = OSError(40, "Too many levels of symbolic links")
                    with (
                        patch.object(errno, "ELOOP", 40, create=True),
                        patch("ui.services.os.open", side_effect=eloop_err),
                    ):
                        with self.assertRaises(document_manager.PDFValidationError):
                            services._read_orphan_cleanup_ledger_unlocked(ledger_file)

                    # 5. Bounded read catches a file that grew AFTER fstat().st_size check
                    large_bytes = json.dumps(valid_payload, indent=2).encode("utf-8") + (b" " * 400)
                    ledger_file.write_bytes(large_bytes)
                    closed_fds.clear()

                    def _understated_fstat(fd_val: int):
                        st_obj = real_os_fstat(fd_val)
                        vals = list(st_obj)
                        # index 6 is st_size: report smaller size than actual bytes on disk
                        vals[6] = 100
                        return os.stat_result(vals)

                    read_sizes: list[int] = []
                    real_os_read = os.read

                    def _spy_read(fd_val: int, n_bytes: int) -> bytes:
                        read_sizes.append(n_bytes)
                        return real_os_read(fd_val, n_bytes)

                    with (
                        patch.object(services, "_MAX_ORPHAN_LEDGER_FILE_BYTES", 512),
                        patch("ui.services.os.fstat", side_effect=_understated_fstat),
                        patch("ui.services.os.read", side_effect=_spy_read),
                        patch("ui.services.os.close", side_effect=_spy_close),
                    ):
                        handler.messages.clear()
                        result = services._read_orphan_cleanup_ledger_unlocked(ledger_file)
                        self.assertEqual(result, {}, "File growing beyond limit during read must be rejected.")
                        self.assertTrue(sum(read_sizes) <= 513, f"Read exceeded bounded probe: {read_sizes!r}")
                        self.assertTrue(any("read exceeded size limit" in m for m in handler.messages))
                        for msg in handler.messages:
                            self.assertNotIn(str(ledger_file), msg)
                    self.assertTrue(len(closed_fds) >= 1)
            finally:
                services.logger.removeHandler(handler)

    # ------------------------------------------------------------------
    # 16. Writer byte-size enforcement & control-character rejection
    # ------------------------------------------------------------------
    def test_orphan_ledger_write_byte_limit_and_control_char_rejection(self) -> None:
        with _isolated_pg_env() as (_, _, data_dir, _):
            alice_state = _DummySessionState()
            with (
                patch.object(st, "session_state", alice_state),
                patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                patch("auth.service._read_streamlit_user_claims", return_value=self.alice_claims),
            ):
                alice = auth_service.require_authenticated_user(now_ts=self.now)
                tenants_dir = data_dir / "tenants"
                tenants_dir.mkdir(parents=True, exist_ok=True)
                ledger_file = tenants_dir / services._ORPHAN_CLEANUP_LEDGER_NAME
                doc_id = uuid.uuid4().hex
                key = f"{alice.id.hex}:{doc_id}"
                now_iso = "2026-12-29T22:13:07.123456+00:00"

                entries = {
                    key: {
                        "tenant_id": alice.id.hex,
                        "document_id": doc_id,
                        "assigned_dir": str(tenants_dir / alice.id.hex / doc_id),
                        "reason": "Normal ordinary text with spaces & punctuation.",
                        "error_type": "PermissionError",
                        "recorded_at": now_iso,
                    }
                }
                exact_bytes = json.dumps(entries, indent=2).encode("utf-8")

                # 1. Exact maximum-size valid ledger writes cleanly and reads back cleanly
                with patch.object(services, "_MAX_ORPHAN_LEDGER_FILE_BYTES", len(exact_bytes)):
                    services._write_orphan_cleanup_ledger(entries)
                    loaded = services._read_orphan_cleanup_ledger()
                    self.assertEqual(loaded, entries)
                    self.assertEqual(services.get_pending_orphan_cleanups()[0]["recorded_at"], now_iso)

                # 2. Writer rejects ledger exceeding _MAX_ORPHAN_LEDGER_FILE_BYTES by even 1 byte
                with patch.object(services, "_MAX_ORPHAN_LEDGER_FILE_BYTES", len(exact_bytes) - 1):
                    with self.assertRaises(ValueError) as ctx:
                        services._write_orphan_cleanup_ledger(entries)
                    self.assertIn("exceeds maximum size", str(ctx.exception))

                # 3. Control characters rejected in every applicable field
                control_samples = ("\n", "\r", "\t", "\x00", "\x07", "\x1b", "\x7f", "\x85", "\x9f")
                for field in ("assigned_dir", "reason", "error_type", "recorded_at", "tenant_id", "document_id"):
                    for ctrl in control_samples:
                        bad = dict(entries[key])
                        bad[field] = f"{bad[field]}{ctrl}"
                        self.assertIsNone(
                            services._validate_orphan_ledger_entry(key, bad),
                            f"Control character {ctrl!r} in field {field!r} must be rejected.",
                        )

                # Control characters passed to _record_orphan_tenant_cleanup are stripped cleanly
                self.assertTrue(services._remove_orphan_tenant_cleanup(alice.id, doc_id))
                doc_id_2 = uuid.uuid4().hex
                self.assertTrue(
                    services._record_orphan_tenant_cleanup(
                        alice.id,
                        doc_id_2,
                        tenants_dir / alice.id.hex / doc_id_2,
                        reason="bad\nreason\twith\x1bctrl",
                        error_type="Err\rType",
                    )
                )
                saved = services.get_pending_orphan_cleanups()
                self.assertEqual(len(saved), 1)
                self.assertEqual(saved[0]["reason"], "badreasonwithctrl")
                self.assertEqual(saved[0]["error_type"], "ErrType")

    # ------------------------------------------------------------------
    # 17. Writer pre-temp-file revalidation fails safely before temp creation
    # ------------------------------------------------------------------
    def test_orphan_ledger_writer_revalidates_before_temp_file_creation(self) -> None:
        """
        Verify `_write_orphan_cleanup_ledger_unlocked()` validation sequence for non-empty entries:
          Step 1: initial `_revalidate_ledger_write_target()` at function entry -> passes
          Step 2: pre-temp `_revalidate_ledger_write_target()` before NamedTemporaryFile -> fails
        Asserts NamedTemporaryFile is never invoked, ledger stays unchanged, and no temp file exists.
        """
        with _isolated_pg_env() as (_, _, data_dir, _):
            alice_state = _DummySessionState()
            with (
                patch.object(st, "session_state", alice_state),
                patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                patch("auth.service._read_streamlit_user_claims", return_value=self.alice_claims),
            ):
                alice = auth_service.require_authenticated_user(now_ts=self.now)
                tenants_dir = data_dir / "tenants"
                tenants_dir.mkdir(parents=True, exist_ok=True)
                ledger_file = tenants_dir / services._ORPHAN_CLEANUP_LEDGER_NAME

                doc_id = uuid.uuid4().hex
                entries = {
                    f"{alice.id.hex}:{doc_id}": {
                        "tenant_id": alice.id.hex,
                        "document_id": doc_id,
                        "assigned_dir": str(tenants_dir / alice.id.hex / doc_id),
                        "reason": "pre_temp_reval_test",
                        "error_type": "PermissionError",
                        "recorded_at": "2026-12-29T22:20:29+00:00",
                    }
                }
                prior_content = b'{"existing": "untouched"}'
                ledger_file.write_bytes(prior_content)

                real_revalidate = services._revalidate_ledger_write_target
                real_has_sym = document_manager._has_symlink_component
                stages: list[str] = []

                def _staged_reval_fail_pre_temp(target: Path) -> Path:
                    if not stages:
                        # Step 1: initial validation at entry of _write_orphan_cleanup_ledger_unlocked
                        res = real_revalidate(target)
                        stages.append("initial_ok")
                        return res
                    # Step 2: pre-temporary-file validation immediately before NamedTemporaryFile()
                    stages.append("pre_temp_attempt")
                    with patch.object(
                        document_manager,
                        "_has_symlink_component",
                        side_effect=lambda p, b: (Path(p) == tenants_dir) or real_has_sym(p, b),
                    ):
                        return real_revalidate(target)

                with (
                    patch.object(services, "_revalidate_ledger_write_target", side_effect=_staged_reval_fail_pre_temp),
                    patch("ui.services.tempfile.NamedTemporaryFile", wraps=tempfile.NamedTemporaryFile) as mock_tmp,
                    patch("ui.services.os.replace") as mock_replace,
                ):
                    with self.assertRaises(document_manager.PDFValidationError):
                        services._write_orphan_cleanup_ledger_unlocked(ledger_file, entries)
                    mock_tmp.assert_not_called()
                    mock_replace.assert_not_called()

                self.assertEqual(stages, ["initial_ok", "pre_temp_attempt"])
                self.assertEqual(ledger_file.read_bytes(), prior_content)
                self.assertEqual(list(tenants_dir.glob("_orphan_cleanup_*.tmp")), [])

    # ------------------------------------------------------------------
    # 18. Writer pre-os.replace() revalidation fails safely after temp flush
    # ------------------------------------------------------------------
    def test_orphan_ledger_writer_revalidates_before_os_replace(self) -> None:
        """
        Verify `_write_orphan_cleanup_ledger_unlocked()` validation sequence when swap occurs after write:
          Step 1: initial `_revalidate_ledger_write_target()` -> passes
          Step 2: pre-temp `_revalidate_ledger_write_target()` -> passes; NamedTemporaryFile writes
          Step 3: pre-replace `_revalidate_ledger_write_target()` immediately before os.replace() -> fails
        Asserts os.replace() is never called, temp file is cleaned up, and ledger stays unchanged.
        """
        with _isolated_pg_env() as (_, _, data_dir, _):
            alice_state = _DummySessionState()
            with (
                patch.object(st, "session_state", alice_state),
                patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                patch("auth.service._read_streamlit_user_claims", return_value=self.alice_claims),
            ):
                alice = auth_service.require_authenticated_user(now_ts=self.now)
                tenants_dir = data_dir / "tenants"
                tenants_dir.mkdir(parents=True, exist_ok=True)
                ledger_file = tenants_dir / services._ORPHAN_CLEANUP_LEDGER_NAME

                doc_id = uuid.uuid4().hex
                entries = {
                    f"{alice.id.hex}:{doc_id}": {
                        "tenant_id": alice.id.hex,
                        "document_id": doc_id,
                        "assigned_dir": str(tenants_dir / alice.id.hex / doc_id),
                        "reason": "pre_replace_reval_test",
                        "error_type": "PermissionError",
                        "recorded_at": "2026-12-29T22:20:29+00:00",
                    }
                }
                prior_content = b'{"existing": "untouched"}'
                ledger_file.write_bytes(prior_content)

                real_revalidate = services._revalidate_ledger_write_target
                real_has_sym = document_manager._has_symlink_component
                stages: list[str] = []

                def _staged_reval_fail_pre_replace(target: Path) -> Path:
                    if "initial_ok" not in stages:
                        res = real_revalidate(target)
                        stages.append("initial_ok")
                        return res
                    if "pre_temp_ok" not in stages:
                        res = real_revalidate(target)
                        stages.append("pre_temp_ok")
                        return res
                    # Step 3: validation immediately before os.replace(), after NamedTemporaryFile completed
                    stages.append("pre_replace_attempt")
                    with patch.object(
                        document_manager,
                        "_has_symlink_component",
                        side_effect=lambda p, b: (Path(p) == tenants_dir) or real_has_sym(p, b),
                    ):
                        return real_revalidate(target)

                with (
                    patch.object(services, "_revalidate_ledger_write_target", side_effect=_staged_reval_fail_pre_replace),
                    patch("ui.services.tempfile.NamedTemporaryFile", wraps=tempfile.NamedTemporaryFile) as mock_tmp,
                    patch("ui.services.os.replace") as mock_replace,
                ):
                    with self.assertRaises(document_manager.PDFValidationError):
                        services._write_orphan_cleanup_ledger_unlocked(ledger_file, entries)
                    self.assertEqual(mock_tmp.call_count, 1)
                    mock_replace.assert_not_called()

                self.assertEqual(stages, ["initial_ok", "pre_temp_ok", "pre_replace_attempt"])
                self.assertEqual(ledger_file.read_bytes(), prior_content)
                self.assertEqual(list(tenants_dir.glob("_orphan_cleanup_*.tmp")), [])

    # ------------------------------------------------------------------
    # 19. Identity switching & logout clear all PDF/chat/widget state
    # ------------------------------------------------------------------
    def test_session_reset_clears_uploaded_pdf_prompts_and_widget_state(self) -> None:
        import ui.state as ui_state

        with _isolated_pg_env():
            shared_state = _DummySessionState()
            with (
                patch.object(st, "session_state", shared_state),
                patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                patch("auth.service._read_streamlit_user_claims", return_value=self.alice_claims),
            ):
                alice = auth_service.require_authenticated_user(now_ts=self.now)
                ui_state.init_session_state(user_id=alice.id)
                cid = uuid.uuid4().hex
                did = uuid.uuid4().hex

                # Populate sensitive uploaded PDF bytes, unsubmitted chat input & widget keys
                shared_state["unrelated_runtime_key"] = "keep-me"
                shared_state["dashboard_pdf_uploader"] = _FakeUpload("alice_private.pdf", self.pdf_bytes)
                shared_state["dashboard_pdf_uploader_process_btn"] = True
                shared_state[f"chat_text_input_{cid}"] = "Alice confidential unsubmitted prompt"
                shared_state[f"chat_input_form_{cid}"] = {"submitted": False}
                shared_state[f"sum_src_jump_{cid}_0_0_1"] = True
                shared_state[f"suggest_{cid}_0"] = True
                shared_state[f"retry_qa_{cid}_0"] = True
                shared_state[f"recent_conv_{cid}"] = True
                shared_state[f"hist_open_{cid}"] = True
                shared_state[f"hist_del_{cid}"] = True
                shared_state[f"dash_open_{did}"] = True
                shared_state[f"pdf_prev_{did}"] = True
                shared_state[f"pdf_view_mode_{did}"] = "OCR Text"
                shared_state[f"ws_summarize_entire_doc_{did}"] = True
                shared_state[f"ws_new_chat_{did}"] = True
                shared_state[f"retry_reduce_sum_{did}"] = True
                shared_state[f"resume_sum_{did}"] = True
                shared_state[f"start_sum_{did}"] = True
                shared_state[f"regen_sum_{did}"] = True
                shared_state[f"sum_ref_jump_{did}_1_0"] = True
                shared_state[f"batch_jump_{did}_0_1"] = True
                shared_state["workspace_doc_switcher"] = did
                shared_state["retrieval_top_k"] = 7
                shared_state["nav_Workspace"] = True
                shared_state["sidebar_sign_out"] = True

            # Switch identity to Bob in the same browser session -> triggers reset_user_session_state()
            with (
                patch.object(st, "session_state", shared_state),
                patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                patch("auth.service._read_streamlit_user_claims", return_value=self.bob_claims),
            ):
                bob = auth_service.require_authenticated_user(now_ts=self.now)
                self.assertIn(str(bob.id), shared_state.get("_auth_identity_key", ""))
                self.assertEqual(shared_state.get("unrelated_runtime_key"), "keep-me")
                for leaked_key in (
                    "dashboard_pdf_uploader",
                    "dashboard_pdf_uploader_process_btn",
                    f"chat_text_input_{cid}",
                    f"chat_input_form_{cid}",
                    f"sum_src_jump_{cid}_0_0_1",
                    f"suggest_{cid}_0",
                    f"retry_qa_{cid}_0",
                    f"recent_conv_{cid}",
                    f"hist_open_{cid}",
                    f"hist_del_{cid}",
                    f"dash_open_{did}",
                    f"pdf_prev_{did}",
                    f"pdf_view_mode_{did}",
                    f"ws_summarize_entire_doc_{did}",
                    f"ws_new_chat_{did}",
                    f"retry_reduce_sum_{did}",
                    f"resume_sum_{did}",
                    f"start_sum_{did}",
                    f"regen_sum_{did}",
                    f"sum_ref_jump_{did}_1_0",
                    f"batch_jump_{did}_0_1",
                    "workspace_doc_switcher",
                    "retrieval_top_k",
                    "nav_Workspace",
                    "sidebar_sign_out",
                ):
                    self.assertNotIn(
                        leaked_key,
                        shared_state,
                        f"Session key {leaked_key!r} leaked across identity switch!",
                    )

                # Logout clears _auth_identity_key and user state cleanly & invokes st.logout()
                shared_state["dashboard_pdf_uploader"] = _FakeUpload("bob.pdf", self.pdf_bytes)
                with patch.object(st, "logout", create=True) as mock_logout:
                    auth_service.logout_current_user()
                mock_logout.assert_called_once()
                self.assertNotIn("dashboard_pdf_uploader", shared_state)
                self.assertNotIn("_auth_identity_key", shared_state)

    # ------------------------------------------------------------------
    # 20. UUID normalization, append_message reload/ownership, clear & local mode
    # ------------------------------------------------------------------
    def test_state_uuid_normalization_append_message_cleanup_and_local_compat(self) -> None:
        import ui.state as ui_state

        with _isolated_pg_env() as (tmpdir, docs_dir, data_dir, _):
            alice, alice_doc = self._ingest_as(self.alice_claims, "state_alice.pdf")
            bob, bob_doc = self._ingest_as(self.bob_claims, "state_bob.pdf")
            alice_doc_id = alice_doc["document_id"]
            hyphenated_doc_id = str(uuid.UUID(alice_doc_id)).upper()

            alice_state = _DummySessionState()
            with (
                patch.object(st, "session_state", alice_state),
                patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                patch("auth.service._read_streamlit_user_claims", return_value=self.alice_claims),
            ):
                ui_state.init_session_state(user_id=alice.id)

                # Hyphenated/uppercase doc_id normalizes cleanly in create_conversation
                created = ui_state.create_conversation(
                    {"document_id": hyphenated_doc_id, "original_filename": "state_alice.pdf"}
                )
                canonical_cid = created["id"]
                self.assertEqual(created["document_id"], alice_doc_id)
                self.assertEqual(alice_state["selected_document_id"], alice_doc_id)
                self.assertIn(alice_doc_id, alice_state["viewer_page"])

                # 1. Hyphenated & uppercase conversation UUIDs resolve to canonical IDs
                hyphenated_cid = str(uuid.UUID(canonical_cid)).upper()
                self.assertTrue(ui_state.open_conversation(hyphenated_cid))
                self.assertEqual(alice_state["active_conversation_id"], canonical_cid)
                self.assertFalse(ui_state.open_conversation("not-a-uuid"))

                # 2. Missing in-memory conversation reloads after ownership check & preserves auto-title
                del alice_state["conversations"][canonical_cid]
                ui_state.append_message(
                    hyphenated_cid,
                    "user",
                    "What is the main topic of this PDF?",
                )
                self.assertIn(canonical_cid, alice_state["conversations"])
                reloaded_conv = alice_state["conversations"][canonical_cid]
                self.assertEqual(len(reloaded_conv["messages"]), 1)
                self.assertEqual(reloaded_conv["title"], "What is the main topic of this PDF?")

                # Invalid or cross-user conversation ID fails safely without modifying state
                with self.assertRaises(ValueError):
                    ui_state.append_message("malformed-uuid", "user", "nope")

                # Bob's conversation cannot be appended to by Alice even when absent from Alice's state
                bob_conv_uuid = uuid.uuid4()
                with get_db_session() as sess:
                    repo.create_conversation_for_user(
                        sess,
                        user_id=bob.id,
                        document_id=uuid.UUID(bob_doc["document_id"]),
                        title="Bob Private Chat",
                        conversation_id=bob_conv_uuid,
                    )
                with self.assertRaises(repo.OwnershipViolationError):
                    ui_state.append_message(str(bob_conv_uuid), "user", "Cross-tenant hijack attempt")
                self.assertNotIn(bob_conv_uuid.hex, alice_state["conversations"])

                # 3. delete_conversation with hyphenated UUID clears canonical session entry
                alice_state[f"chat_text_input_{canonical_cid}"] = "draft prompt"
                self.assertTrue(ui_state.delete_conversation(hyphenated_cid))
                self.assertNotIn(canonical_cid, alice_state["conversations"])
                self.assertIsNone(alice_state["active_conversation_id"])
                self.assertNotIn(f"chat_text_input_{canonical_cid}", alice_state)

                # 4. Zero-row DB deletion still removes stale in-memory entries & active_conversation_id
                stale_cid = uuid.uuid4().hex
                alice_state["conversations"][stale_cid] = {
                    "id": stale_cid,
                    "title": "Stale thread",
                    "document_id": alice_doc_id,
                    "document_name": "state_alice.pdf",
                    "messages": [],
                }
                alice_state["active_conversation_id"] = stale_cid
                alice_state[f"workspace_conv_switcher_{alice_doc_id}"] = stale_cid
                alice_state[f"recent_conv_{stale_cid}"] = True
                deleted_db = ui_state.delete_conversations_for_document(hyphenated_doc_id)
                self.assertEqual(deleted_db, 0)
                self.assertNotIn(stale_cid, alice_state["conversations"])
                self.assertIsNone(alice_state["active_conversation_id"])
                self.assertNotIn(f"workspace_conv_switcher_{alice_doc_id}", alice_state)
                self.assertNotIn(f"recent_conv_{stale_cid}", alice_state)

                # 5. clear_all_conversations deletes only Alice's DB rows & clears widget state
                c2 = ui_state.create_conversation(alice_doc)
                c2_id = c2["id"]
                alice_state[f"chat_text_input_{c2_id}"] = "draft"
                alice_state[f"workspace_conv_switcher_{alice_doc_id}"] = c2_id
                alice_state["pending_question"] = "stale q"
                ui_state.clear_all_conversations()
                self.assertEqual(alice_state["conversations"], {})
                self.assertIsNone(alice_state["active_conversation_id"])
                self.assertIsNone(alice_state["pending_question"])
                self.assertNotIn(f"chat_text_input_{c2_id}", alice_state)
                self.assertNotIn(f"workspace_conv_switcher_{alice_doc_id}", alice_state)
                with get_db_session() as sess:
                    self.assertEqual(repo.list_conversations_for_user(sess, alice.id), [])
                    self.assertEqual(len(repo.list_conversations_for_user(sess, bob.id)), 1)

            # 6. Local mode JSON persistence & conversation lifecycle remain intact
            local_store = tmpdir / "local_chat_history.json"
            local_state = _DummySessionState()
            with (
                patch("ui.state.is_postgres_mode", return_value=False),
                patch.object(ui_state, "CONVERSATIONS_STORE", local_store),
                patch.object(st, "session_state", local_state),
            ):
                ui_state.init_session_state()
                local_doc = {"document_id": "local_doc_001", "original_filename": "notes.pdf"}
                local_conv = ui_state.create_conversation(local_doc)
                local_cid = local_conv["id"]
                self.assertEqual(len(local_cid), 12)
                ui_state.append_message(local_cid, "user", "Explain Theorem 1")
                self.assertTrue(local_store.exists())
                persisted = json.loads(local_store.read_text(encoding="utf-8"))
                self.assertIn(local_cid, persisted)
                self.assertEqual(persisted[local_cid]["title"], "Explain Theorem 1")
                self.assertTrue(ui_state.open_conversation(local_cid))
                self.assertEqual(ui_state.delete_conversations_for_document("local_doc_001"), 1)
                persisted_after = json.loads(local_store.read_text(encoding="utf-8"))
                self.assertEqual(persisted_after, {})

    # ------------------------------------------------------------------
    # 21. Local delete_document validates directory tree before unlinking PDF
    # ------------------------------------------------------------------
    def test_local_delete_document_validates_tree_before_unlinking_pdf(self) -> None:
        with _isolated_pg_env() as (_, docs_dir, data_dir, outside_dir):
            doc_id = uuid.uuid4().hex
            storage_dir = data_dir / doc_id
            nested_dir = storage_dir / "nested"
            nested_dir.mkdir(parents=True, exist_ok=True)

            local_pdf = docs_dir / f"{doc_id}_local.pdf"
            local_pdf.write_bytes(self.pdf_bytes)
            (storage_dir / "index.faiss").write_bytes(b"IDX")
            (storage_dir / "chunks.json").write_text("[]", encoding="utf-8")
            meta_path = storage_dir / "metadata.json"
            meta_path.write_text(
                json.dumps(
                    {
                        "document_id": doc_id,
                        "original_filename": "local.pdf",
                        "pdf_path": str(local_pdf),
                        "storage_dir": str(storage_dir),
                        "status": "completed",
                    }
                ),
                encoding="utf-8",
            )

            outside_marker = outside_dir / "must_keep.txt"
            outside_marker.write_text("KEEP", encoding="utf-8")
            nested_link = nested_dir / "bad_link"

            symlink_created = False
            try:
                os.symlink(outside_dir, nested_link, target_is_directory=True)
                symlink_created = True
            except OSError:
                nested_link.mkdir(exist_ok=True)

            if symlink_created:
                with self.assertRaises(document_manager.PDFValidationError):
                    document_manager.delete_document(doc_id)
                self.assertTrue(local_pdf.exists(), "PDF must NOT be unlinked when directory tree fails validation!")
                self.assertTrue(meta_path.exists())
                self.assertTrue(outside_marker.exists())
                nested_link.unlink(missing_ok=True)
            else:
                real_is_link = document_manager._is_link_or_junction
                with patch.object(
                    document_manager,
                    "_is_link_or_junction",
                    side_effect=lambda p: (Path(p) == nested_link) or real_is_link(p),
                ):
                    with self.assertRaises(document_manager.PDFValidationError):
                        document_manager.delete_document(doc_id)
                self.assertTrue(local_pdf.exists(), "PDF must NOT be unlinked when directory tree fails validation!")
                self.assertTrue(meta_path.exists())
                nested_link.rmdir()

            # Clean deletion invalidates vector database cache and deletes both PDF and storage_dir
            with patch(
                "document_manager.invalidate_vector_database_cache",
                wraps=document_manager.invalidate_vector_database_cache,
            ) as mock_invalidate:
                self.assertTrue(document_manager.delete_document(doc_id))
                mock_invalidate.assert_called_once()
                self.assertEqual(mock_invalidate.call_args.args[0].resolve(), storage_dir.resolve())
            self.assertFalse(local_pdf.exists())
            self.assertFalse(storage_dir.exists())

            # Missing PDF file on disk still allows safe cleanup of remaining storage_dir
            doc_id_2 = uuid.uuid4().hex
            storage_dir_2 = data_dir / doc_id_2
            storage_dir_2.mkdir(parents=True, exist_ok=True)
            missing_pdf = docs_dir / f"{doc_id_2}_gone.pdf"
            (storage_dir_2 / "metadata.json").write_text(
                json.dumps(
                    {
                        "document_id": doc_id_2,
                        "original_filename": "gone.pdf",
                        "pdf_path": str(missing_pdf),
                        "storage_dir": str(storage_dir_2),
                        "status": "completed",
                    }
                ),
                encoding="utf-8",
            )
            self.assertTrue(document_manager.delete_document(doc_id_2))
            self.assertFalse(storage_dir_2.exists())

    # ------------------------------------------------------------------
    # 22. _document_folder_signature rejects symlink/junction storage root
    # ------------------------------------------------------------------
    def test_document_folder_signature_rejects_symlink_or_junction_root(self) -> None:
        with _isolated_pg_env() as (tmpdir, _, data_dir, outside_dir):
            # Missing directory returns empty tuple
            self.assertEqual(services._document_folder_signature(tmpdir / "does_not_exist"), ())

            # Ordinary directory returns expected sorted entry metadata signature
            doc_id = uuid.uuid4().hex
            doc_dir = data_dir / doc_id
            doc_dir.mkdir(parents=True, exist_ok=True)
            meta_file = doc_dir / "metadata.json"
            meta_file.write_text('{"status": "completed"}', encoding="utf-8")
            doc_no_meta = data_dir / uuid.uuid4().hex
            doc_no_meta.mkdir(parents=True, exist_ok=True)

            sig = services._document_folder_signature(data_dir)
            self.assertEqual(len(sig), 2)
            self.assertTrue(any(item[0] == doc_id and item[2] > 0 for item in sig))
            self.assertTrue(any(item[0] == doc_no_meta.name and item[1] == 0 and item[2] == -1 for item in sig))

            # Symlinked or junction-backed storage root must return () without calling os.scandir()
            link_root = tmpdir / "linked_data_root"
            symlink_created = False
            try:
                os.symlink(outside_dir, link_root, target_is_directory=True)
                symlink_created = True
            except OSError:
                symlink_created = False

            if symlink_created:
                with patch("ui.services.os.scandir", wraps=os.scandir) as mock_scandir:
                    self.assertEqual(services._document_folder_signature(link_root), ())
                    mock_scandir.assert_not_called()
                link_root.unlink(missing_ok=True)

            real_is_link = document_manager._is_link_or_junction
            with (
                patch.object(
                    document_manager,
                    "_is_link_or_junction",
                    side_effect=lambda p: (Path(p) == data_dir) or real_is_link(p),
                ),
                patch("ui.services.os.scandir", wraps=os.scandir) as mock_scandir,
            ):
                self.assertEqual(services._document_folder_signature(data_dir), ())
                mock_scandir.assert_not_called()

            # Inaccessible directory returns () safely
            with patch("ui.services.os.scandir", side_effect=PermissionError("access denied")):
                self.assertEqual(services._document_folder_signature(data_dir), ())

    # ------------------------------------------------------------------
    # 23. Settings RBAC, local & postgres AppTest, redaction & clear history
    # ------------------------------------------------------------------
    def test_settings_local_admin_nonadmin_apptest_and_redaction(self) -> None:
        dummy_emb = type(
            "DummyEmbeddingModel",
            (),
            {"get_sentence_embedding_dimension": lambda self: 384},
        )()

        # 1. Local mode renders complete Settings page without Auth0 login (offline AppTest)
        saved_env = {k: os.environ.get(k) for k in ("APP_STORAGE_MODE", "DATABASE_URL")}
        tmpdir = Path(tempfile.mkdtemp(prefix="settings_local_"))
        try:
            docs_dir = tmpdir / "documents"
            data_dir = tmpdir / "document_data"
            docs_dir.mkdir(parents=True, exist_ok=True)
            data_dir.mkdir(parents=True, exist_ok=True)
            os.environ["APP_STORAGE_MODE"] = "local"
            os.environ.pop("DATABASE_URL", None)
            reset_db_engine()

            with (
                patch.object(document_manager, "DOCUMENTS_FOLDER", docs_dir),
                patch.object(document_manager, "DOCUMENT_DATA_FOLDER", data_dir),
                patch("embedding_generator.get_embedding_model", return_value=dummy_emb),
            ):
                at_local = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
                at_local.run()
                self.assertFalse(at_local.exception)
                at_local.sidebar.button(key="nav_Settings").click()
                at_local.run()
                self.assertFalse(at_local.exception)

                local_html = "\n".join(h.value for h in at_local.html)
                self.assertIn("Model Information", local_html)
                self.assertIn("Embedding &amp; Chunking", local_html)
                self.assertIn("Vector Database Information", local_html)
                self.assertIn("settings_verify_providers", [b.key for b in at_local.button])
                self.assertIn("settings_retrieval_top_k", [s.key for s in at_local.slider])
                self.assertIn("settings_viewer_zoom", [sb.key for sb in at_local.selectbox])

                # Session-only slider/zoom updates do not alter backend module defaults
                at_local.slider(key="settings_retrieval_top_k").set_value(7).run()
                self.assertEqual(at_local.session_state["retrieval_top_k"], 7)
                at_local.selectbox(key="settings_viewer_zoom").select(1.5).run()
                self.assertEqual(at_local.session_state["viewer_zoom"], 1.5)
        finally:
            reset_db_engine()
            shutil.rmtree(tmpdir, ignore_errors=True)
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

        # 2 & 3 & 9 & 10 & 13: PostgreSQL AppTest with mocked Auth0 + SQLite DB
        with _isolated_pg_env() as (_, docs_dir, data_dir, _):
            import ai_provider

            # Seed Alice (regular user) + Bob (regular user -> then promoted admin in DB)
            alice, alice_doc = self._ingest_as(self.alice_claims, "alice_settings.pdf")
            bob, bob_doc = self._ingest_as(self.bob_claims, "bob_settings.pdf")

            with get_db_session() as sess:
                alice_conv = repo.create_conversation_for_user(
                    sess,
                    user_id=alice.id,
                    document_id=uuid.UUID(alice_doc["document_id"]),
                    title="Alice Thread",
                )
                repo.create_message_for_user(
                    sess,
                    user_id=alice.id,
                    conversation_id=alice_conv.id,
                    role="user",
                    content="Alice message",
                )
                bob_conv = repo.create_conversation_for_user(
                    sess,
                    user_id=bob.id,
                    document_id=uuid.UUID(bob_doc["document_id"]),
                    title="Bob Thread",
                )
                repo.create_message_for_user(
                    sess,
                    user_id=bob.id,
                    conversation_id=bob_conv.id,
                    role="user",
                    content="Bob message",
                )
                bob_row = repo.get_user_by_id(sess, bob.id)
                assert bob_row is not None
                bob_row.role = "admin"

            fake_gemini_key = "AIzaSySettingsAuditSecretKey12345"
            fake_or_key = "sk-or-v1-settings-secret-99999999"

            # 3 & 10 & 13. Non-admin Alice sees restricted Settings + own stats + tenant-scoped Clear History
            with (
                patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                patch("auth.service._read_streamlit_user_claims", return_value=self.alice_claims),
                patch.object(ai_provider, "GEMINI_API_KEY", fake_gemini_key),
                patch.object(ai_provider, "OPENROUTER_API_KEY", fake_or_key),
                patch.object(ai_provider, "OPENROUTER_MODEL", "meta-llama/test-openrouter-model"),
            ):
                at_user = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
                at_user.run()
                self.assertFalse(at_user.exception)
                at_user.sidebar.button(key="nav_Settings").click()
                at_user.run()
                self.assertFalse(at_user.exception)

                user_html = "\n".join(h.value for h in at_user.html)
                self.assertIn("Administrator Controls", user_html)
                self.assertIn("Your Workspace Summary", user_html)
                self.assertNotIn("settings_verify_providers", [b.key for b in at_user.button])

                # Sensitive admin config, keys, model IDs & host paths MUST be absent
                for forbidden in (
                    fake_gemini_key,
                    fake_or_key,
                    ai_provider.GEMINI_MODEL,
                    "meta-llama/test-openrouter-model",
                    str(docs_dir),
                    str(data_dir),
                    "Keys Configured",
                    "Embedding &amp; Chunking",
                ):
                    self.assertNotIn(forbidden, user_html, f"Non-admin Settings exposed {forbidden!r}!")

                # Update Alice's session-only settings
                at_user.slider(key="settings_retrieval_top_k").set_value(6).run()
                self.assertEqual(at_user.session_state["retrieval_top_k"], 6)

                # Clear Chat History removes ONLY Alice's conversations in DB, leaving Bob's untouched
                at_user.button(key="settings_clear_btn").click().run()
                at_user.button(key="settings_clear_confirm").click().run()
                self.assertFalse(at_user.exception)
                with get_db_session() as sess:
                    self.assertEqual(repo.list_conversations_for_user(sess, alice.id), [])
                    self.assertEqual(len(repo.list_conversations_for_user(sess, bob.id)), 1)

            # 2. PostgreSQL Admin (Bob) sees authorized config & own isolated session defaults
            with (
                patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                patch("auth.service._read_streamlit_user_claims", return_value=self.bob_claims),
                patch("embedding_generator.get_embedding_model", return_value=dummy_emb),
                patch.object(ai_provider, "GEMINI_API_KEY", fake_gemini_key),
                patch.object(ai_provider, "OPENROUTER_API_KEY", fake_or_key),
                patch.object(ai_provider, "OPENROUTER_MODEL", "meta-llama/test-openrouter-model"),
            ):
                at_admin = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
                at_admin.run()
                self.assertFalse(at_admin.exception)
                at_admin.sidebar.button(key="nav_Settings").click()
                at_admin.run()
                self.assertFalse(at_admin.exception)

                admin_html = "\n".join(h.value for h in at_admin.html)
                self.assertIn("Model Information", admin_html)
                self.assertIn("Embedding &amp; Chunking", admin_html)
                self.assertIn("384 dimensions", admin_html)
                self.assertIn("settings_verify_providers", [b.key for b in at_admin.button])
                self.assertNotIn(fake_gemini_key, admin_html)
                self.assertNotIn(fake_or_key, admin_html)
                # Alice's session top_k=6 did NOT bleed into Bob's session
                self.assertEqual(at_admin.session_state["retrieval_top_k"], 4)

    # ------------------------------------------------------------------
    # 24. Settings auth failures, DB failures, state validation & sanitization
    # ------------------------------------------------------------------
    def test_settings_auth_db_failures_validation_and_log_sanitization(self) -> None:
        import ai_provider
        import ui.views.settings as settings_view
        from db.config import DatabaseConfigError
        from sqlalchemy.exc import OperationalError

        with _isolated_pg_env():
            alice, _ = self._ingest_as(self.alice_claims, "alice_err.pdf")

            # 7 & 8. Direct validation helpers for retrieval_top_k & viewer_zoom
            self.assertEqual(settings_view._validated_top_k(None), 4)
            self.assertEqual(settings_view._validated_top_k("bad-int"), 4)
            self.assertEqual(settings_view._validated_top_k(True), 4)
            self.assertEqual(settings_view._validated_top_k(-5), 2)
            self.assertEqual(settings_view._validated_top_k(99), 8)
            self.assertEqual(settings_view._validated_top_k(6), 6)

            self.assertEqual(settings_view._validated_zoom(None), 1.0)
            self.assertEqual(settings_view._validated_zoom("bad-float"), 1.0)
            self.assertEqual(settings_view._validated_zoom(True), 1.0)
            self.assertEqual(settings_view._validated_zoom(9.5), 1.0)
            self.assertEqual(settings_view._validated_zoom(1.5), 1.5)

            # 4. Missing current_user and AuthError fail closed safely with zero leaks
            state_missing = _DummySessionState()  # deliberately omits conversations, top_k, viewer_zoom
            with (
                patch.object(st, "session_state", state_missing),
                patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                patch("auth.service._read_streamlit_user_claims", return_value={"is_logged_in": False}),
                patch("ui.views.settings.st.slider", return_value=4) as mock_slider,
                patch("ui.views.settings.st.selectbox", return_value=1.0),
                patch("ui.views.settings.st.html") as mock_html,
                patch("ui.views.settings.get_backend_config") as mock_get_cfg,
            ):
                settings_view.render_settings_page([], current_user=None)
                mock_get_cfg.assert_not_called()
                mock_slider.assert_called_once()
                rendered = "\n".join(str(c.args[0]) for c in mock_html.call_args_list if c.args)
                self.assertIn("Administrator Controls", rendered)

            # 5. InactiveUserError blocks Settings via Account Disabled screen (never falls back to non-admin)
            state_inactive = _DummySessionState(
                conversations={},
                selected_document_id="doc123",
                dashboard_pdf_uploader=_FakeUpload("secret.pdf", self.pdf_bytes),
            )
            with (
                patch.object(st, "session_state", state_inactive),
                patch("ui.views.settings.require_admin", side_effect=repo.InactiveUserError("disabled")),
                patch("ui.views.settings.render_auth_error_screen") as mock_err_screen,
                patch("ui.views.settings._render_kv_card") as mock_kv,
            ):
                settings_view.render_settings_page([], current_user=alice)
                mock_err_screen.assert_called_once()
                self.assertEqual(mock_err_screen.call_args.args[0], "Account Disabled")
                mock_kv.assert_not_called()
                self.assertNotIn("selected_document_id", state_inactive)
                self.assertNotIn("dashboard_pdf_uploader", state_inactive)

            # 6. Database failures in require_admin / get_system_health fail closed safely
            state_dbfail = _DummySessionState(
                conversations={},
                settings_retrieval_top_k=999,
                settings_viewer_zoom="invalid",
            )
            with (
                patch.object(st, "session_state", state_dbfail),
                patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                patch("auth.service._read_streamlit_user_claims", return_value=self.alice_claims),
                patch("ui.views.settings.require_admin", side_effect=DatabaseConfigError("postgresql://u:secret@host/db")),
                patch("auth.service.require_admin", side_effect=OperationalError("stmt", {}, Exception("pwd=secret"))),
                patch("ui.views.settings.st.warning") as mock_warn,
                patch("ui.views.settings.st.slider", return_value=8),
                patch("ui.views.settings.st.selectbox", return_value=1.0),
                patch("ui.views.settings.get_backend_config") as mock_get_cfg,
            ):
                settings_view.render_settings_page([], current_user=alice)
                mock_get_cfg.assert_not_called()
                self.assertEqual(state_dbfail["settings_retrieval_top_k"], 8)
                self.assertEqual(state_dbfail["settings_viewer_zoom"], 1.0)
                warn_text = "\n".join(str(c.args[0]) for c in mock_warn.call_args_list)
                self.assertNotIn("secret", warn_text)
                self.assertNotIn("postgresql://", warn_text)

            # get_system_health returns Service Unavailable & propagates InactiveUserError
            with (
                patch("auth.service.require_admin", side_effect=DatabaseConfigError("db down")),
            ):
                hlth = services.get_system_health()
                self.assertFalse(hlth["healthy"])
                self.assertEqual(hlth["short_label"], "Service Unavailable")
            with patch("auth.service.require_admin", side_effect=repo.InactiveUserError("inactive")):
                with self.assertRaises(repo.InactiveUserError):
                    services.get_system_health()

            # 11. Embedding model loading failure inside get_backend_config & full get_backend_config failure
            with get_db_session() as sess:
                alice_row = repo.get_user_by_id(sess, alice.id)
                assert alice_row is not None
                alice_row.role = "admin"

            state_admin = _DummySessionState(conversations={})
            with (
                patch.object(st, "session_state", state_admin),
                patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                patch("auth.service._read_streamlit_user_claims", return_value=self.alice_claims),
                patch("embedding_generator.get_embedding_model", side_effect=RuntimeError("torch OOM")),
            ):
                cfg = services.get_backend_config()
                self.assertEqual(cfg["embedding_dimension"], "Unavailable")

            with (
                patch.object(st, "session_state", state_admin),
                patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                patch("auth.service._read_streamlit_user_claims", return_value=self.alice_claims),
                patch("ui.views.settings.get_backend_config", side_effect=RuntimeError("secret D:/internal/path")),
                patch("ui.views.settings.st.warning") as mock_warn,
                patch("ui.views.settings.st.slider", return_value=4),
                patch("ui.views.settings.st.selectbox", return_value=1.0),
            ):
                settings_view.render_settings_page([], current_user=alice)
                warn_text = "\n".join(str(c.args[0]) for c in mock_warn.call_args_list)
                self.assertTrue(len(mock_warn.call_args_list) >= 1)
                self.assertNotIn("D:/internal/path", warn_text)

            # 12 & 13. Provider verification log sanitization + UI button error handling
            handler = _ListLogHandler()
            services.logger.addHandler(handler)
            try:
                with (
                    patch.object(st, "session_state", state_admin),
                    patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                    patch("auth.service._read_streamlit_user_claims", return_value=self.alice_claims),
                    patch.object(ai_provider, "GEMINI_API_KEY", "AIzaTestLeakSentinelKey123456"),
                    patch.object(ai_provider, "OPENROUTER_API_KEY", "sk-or-v1-sentinel-secret-987654"),
                    patch.object(ai_provider, "OPENROUTER_MODEL", "openrouter/test"),
                    patch(
                        "ai_provider.generate_with_gemini",
                        side_effect=RuntimeError("401 Bearer secret_tok_abc ?key=AIzaTestLeakSentinelKey123456"),
                    ),
                    patch(
                        "ui.services.requests.get",
                        side_effect=RuntimeError("Header Bearer sk-or-v1-sentinel-secret-987654 failed"),
                    ),
                ):
                    live_res = services.verify_provider_live_availability()
                    self.assertEqual(live_res["gemini"], "Unavailable (RuntimeError)")
                    self.assertEqual(live_res["openrouter"], "Unavailable (RuntimeError)")
                    joined_logs = "\n".join(handler.messages)
                    self.assertNotIn("AIzaTestLeakSentinelKey123456", joined_logs)
                    self.assertNotIn("sk-or-v1-sentinel-secret-987654", joined_logs)
                    self.assertNotIn("secret_tok_abc", joined_logs)
                    self.assertIn("[REDACTED]", joined_logs)
            finally:
                services.logger.removeHandler(handler)

            # UI button error handling for provider verification & clear history
            with (
                patch.object(st, "session_state", _DummySessionState(conversations={}, confirm_clear_history=True)),
                patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                patch("auth.service._read_streamlit_user_claims", return_value=self.alice_claims),
                patch("ui.views.settings.get_backend_config", return_value={
                    "gemini_model": "g",
                    "openrouter_model": "o",
                    "ocr_model": "ocr",
                    "ocr_dpi": 250,
                    "gemini_configured": False,
                    "openrouter_configured": False,
                    "embedding_model": "emb",
                    "embedding_dimension": "Unavailable",
                    "chunk_size_words": 180,
                    "chunk_overlap_words": 40,
                    "vector_db_engine": "FAISS",
                    "documents_folder": "docs",
                    "document_data_folder": "data",
                    "max_upload_size_mb": 150,
                }),
                patch("ui.views.settings.verify_provider_live_availability", side_effect=RuntimeError("secret_provider_trace")),
                patch("ui.views.settings.clear_all_conversations", side_effect=RuntimeError("secret_db_trace")),
                patch("ui.views.settings.st.button", side_effect=lambda *a, **kw: kw.get("key") in ("settings_verify_providers", "settings_clear_confirm")),
                patch("ui.views.settings.st.slider", return_value=4),
                patch("ui.views.settings.st.selectbox", return_value=1.0),
                patch("ui.views.settings.st.error") as mock_st_error,
            ):
                settings_view.render_settings_page([], current_user=alice)
                err_msgs = "\n".join(str(c.args[0]) for c in mock_st_error.call_args_list)
                self.assertEqual(len(mock_st_error.call_args_list), 2)
                self.assertNotIn("secret_provider_trace", err_msgs)
                self.assertNotIn("secret_db_trace", err_msgs)

            # Verify widget keys are cleared by reset_user_session_state()
            reset_state = _DummySessionState(
                settings_retrieval_top_k=7,
                settings_viewer_zoom=1.5,
                retrieval_top_k=7,
                viewer_zoom=1.5,
            )
            with patch.object(st, "session_state", reset_state):
                import ui.state as ui_state

                ui_state.reset_user_session_state()
                self.assertNotIn("settings_retrieval_top_k", reset_state)
                self.assertNotIn("settings_viewer_zoom", reset_state)
                self.assertNotIn("retrieval_top_k", reset_state)
                self.assertNotIn("viewer_zoom", reset_state)

    # ------------------------------------------------------------------
    # 25. Targeted ui/services.py review corrections & regressions
    # ------------------------------------------------------------------
    def test_services_review_corrections_and_excerpt_defaults(self) -> None:
        from auth.service import AuthError, resolve_authenticated_user
        from db.config import DatabaseConfigError
        from sqlalchemy.exc import OperationalError
        import ui.views.settings as settings_view

        # 1. Local mode get_page_chunk_excerpts with omitted, None, and explicit pages
        local_tmp = Path(tempfile.mkdtemp(prefix="excerpts_local_"))
        saved_env = {k: os.environ.get(k) for k in ("APP_STORAGE_MODE", "DATABASE_URL")}
        try:
            os.environ["APP_STORAGE_MODE"] = "local"
            os.environ.pop("DATABASE_URL", None)
            reset_db_engine()

            local_storage = local_tmp / "doc_local"
            local_storage.mkdir(parents=True, exist_ok=True)
            (local_storage / "chunks.json").write_text(
                json.dumps([{"page": 1, "text": "Local page one grounded excerpt."}]),
                encoding="utf-8",
            )

            self.assertEqual(services.get_page_chunk_excerpts(storage_dir=str(local_storage)), {})
            self.assertEqual(
                services.get_page_chunk_excerpts(storage_dir=str(local_storage), page_numbers=None),
                {},
            )
            local_res = services.get_page_chunk_excerpts(
                storage_dir=str(local_storage),
                page_numbers=[1],
            )
            self.assertEqual(local_res, {1: "Local page one grounded excerpt."})
        finally:
            reset_db_engine()
            shutil.rmtree(local_tmp, ignore_errors=True)
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

        # 2. PostgreSQL mode checks: stats propagation, system health, inactive settings, excerpts
        with _isolated_pg_env():
            alice, alice_doc = self._ingest_as(self.alice_claims, "alice.pdf")
            self._ingest_as(self.bob_claims, "bob.pdf")
            alice_doc_uuid = uuid.UUID(str(alice_doc["document_id"]))

            alice_docs = [alice_doc]
            state = _DummySessionState(conversations={})

            with (
                patch.object(st, "session_state", state),
                patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                patch("auth.service._read_streamlit_user_claims", return_value=self.alice_claims),
            ):
                # Omitted, None, and explicit page_numbers in PostgreSQL mode
                self.assertEqual(
                    services.get_page_chunk_excerpts(document_id=alice_doc_uuid.hex),
                    {},
                )
                self.assertEqual(
                    services.get_page_chunk_excerpts(
                        document_id=alice_doc_uuid.hex,
                        page_numbers=None,
                    ),
                    {},
                )
                pg_res = services.get_page_chunk_excerpts(
                    document_id=alice_doc_uuid.hex,
                    page_numbers=[1],
                )
                self.assertIn(1, pg_res)
                self.assertIn("Isolated sample OCR text on page one.", pg_res[1])

                # Cross-tenant excerpt access remains denied even when page_numbers is omitted
                with (
                    patch("auth.service._read_streamlit_user_claims", return_value=self.bob_claims),
                    self.assertRaises(repo.OwnershipViolationError),
                ):
                    services.get_page_chunk_excerpts(document_id=alice_doc_uuid.hex)

                # Non-admin get_system_health stays sanitized
                nonadmin_health = services.get_system_health()
                self.assertEqual(nonadmin_health["short_label"], "Workspace Active")
                self.assertFalse(nonadmin_health["has_gemini"])
                self.assertFalse(nonadmin_health["has_openrouter"])
                self.assertEqual(nonadmin_health["gemini_live"], "Admin only")
                self.assertEqual(nonadmin_health["openrouter_live"], "Admin only")

                # Ordinary missing/corrupt index in get_dashboard_stats() produces Degraded (does not crash Settings)
                index_file = Path(alice_doc["storage_dir"]) / "index.faiss"
                index_file.unlink()
                degraded_stats = services.get_dashboard_stats(alice_docs, {}, user_id=alice.id)
                self.assertEqual(degraded_stats["total_documents"], 1)
                self.assertFalse(degraded_stats["vdb_healthy"])
                self.assertEqual(degraded_stats["vdb_status"], "Degraded")
                self.assertEqual(degraded_stats["vdb_detail"], "0/1 indexes verified")

                with (
                    patch("ui.services.check_document_index_exists", side_effect=OSError("corrupt faiss")),
                ):
                    oserr_stats = services.get_dashboard_stats(alice_docs, {}, user_id=alice.id)
                    self.assertFalse(oserr_stats["vdb_healthy"])
                    self.assertEqual(oserr_stats["vdb_status"], "Degraded")
                    self.assertEqual(oserr_stats["vdb_detail"], "0/1 indexes verified")

                with (
                    patch("ui.views.settings.st.slider", return_value=4),
                    patch("ui.views.settings.st.selectbox", return_value=1.0),
                    patch("ui.views.settings.st.error") as mock_settings_err,
                ):
                    settings_view.render_settings_page(alice_docs, current_user=alice)
                    mock_settings_err.assert_not_called()

                # AuthError, DatabaseConfigError, SQLAlchemyError, InactiveUserError propagate from get_dashboard_stats()
                for exc_to_raise in (
                    repo.InactiveUserError("inactive account"),
                    DatabaseConfigError("postgresql://u:pw@host/db"),
                    OperationalError("stmt", {}, Exception("db lost")),
                    AuthError("session expired"),
                ):
                    with (
                        patch("ui.services.check_document_index_exists", side_effect=exc_to_raise),
                        self.assertRaises(type(exc_to_raise)),
                    ):
                        services.get_dashboard_stats(alice_docs, {}, user_id=alice.id)

                # Deactivate Alice in PostgreSQL DB: get_dashboard_stats, get_system_health, and Settings all block access
                with get_db_session() as sess:
                    alice_row = repo.get_user_by_id(sess, alice.id)
                    assert alice_row is not None
                    alice_row.is_active = False

                with self.assertRaises(repo.InactiveUserError):
                    services.get_dashboard_stats(alice_docs, {}, user_id=alice.id)

                with self.assertRaises(repo.InactiveUserError):
                    services.get_system_health()

                state["selected_document_id"] = alice_doc_uuid.hex
                with (
                    patch("ui.views.settings.get_backend_config") as mock_get_cfg,
                    patch(
                        "ui.views.settings.render_auth_error_screen",
                        wraps=settings_view.render_auth_error_screen,
                    ) as mock_auth_err,
                    patch("ui.views.settings.st.error") as mock_err,
                ):
                    settings_view.render_settings_page(alice_docs, current_user=alice)
                    mock_get_cfg.assert_not_called()
                    mock_err.assert_not_called()
                    mock_auth_err.assert_called_once()
                    self.assertEqual(mock_auth_err.call_args.args[0], "Account Disabled")
                    self.assertIsNone(state.get("selected_document_id"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
