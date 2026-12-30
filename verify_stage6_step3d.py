"""
Offline regression test suite for Stage 6.3D:
Integrate Generation-Based Vector Storage with Tenant Services.

Uses temporary directories, SQLite test DBs, synthetic vectors, and mocked
Auth0/OCR/embedding providers. Zero live API calls or HuggingFace downloads.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
import unittest
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pymupdf as fitz
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import auth.service as auth_service  # noqa: E402
from db.config import reset_db_engine, get_db_session  # noqa: E402
from db.models import Base  # noqa: E402
import db.repositories as repo  # noqa: E402
import document_manager  # noqa: E402
import ui.services as services  # noqa: E402
import vector_database  # noqa: E402


class _DummySessionState(dict):
    """Minimal Streamlit session_state replacement."""


class _FakeUpload:
    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data
        self.size = len(data)

    def getvalue(self) -> bytes:
        return self._data

    def read(self) -> bytes:
        return self._data


class _FakeEmbeddingModel:
    def encode(self, texts, convert_to_numpy: bool = True, **kwargs):
        del kwargs
        rows = []
        for t in texts:
            low = str(t).lower()
            if "theorem" in low or "series" in low:
                rows.append([1.0, 0.0, 0.0, 0.0])
            elif "topology" in low or "compact" in low:
                rows.append([0.0, 1.0, 0.0, 0.0])
            else:
                rows.append([0.0, 0.0, 1.0, 0.0])
        arr = np.asarray(rows, dtype=np.float32)
        return arr if convert_to_numpy else arr.tolist()


def _make_sample_pdf_bytes() -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Stage 6.3D tenant integration test PDF.")
    try:
        return doc.tobytes()
    finally:
        doc.close()


def _save_generation_index(storage_dir: Path, chunks: list[dict[str, Any]], embs: np.ndarray) -> str:
    vector_database.save_vector_database(chunks, embs, storage_dir=storage_dir)
    manifest = json.loads((storage_dir / vector_database.INDEX_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    return str(manifest["generation_id"])


def _fake_legacy_pair(storage_dir: Path, chunks: list[dict[str, Any]], embs: np.ndarray) -> None:
    import faiss

    storage_dir.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(embs, dtype=np.float32).copy()
    faiss.normalize_L2(arr)
    idx = faiss.IndexFlatIP(arr.shape[1])
    idx.add(arr)
    faiss.write_index(idx, str(storage_dir / "index.faiss"))
    (storage_dir / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")


@contextmanager
def _isolated_pg_env():
    saved_env = {k: os.environ.get(k) for k in ("APP_STORAGE_MODE", "DATABASE_URL")}
    tmpdir = Path(tempfile.mkdtemp(prefix="stage6_3d_"))
    try:
        db_path = tmpdir / "test_stage6_3d.db"
        os.environ["APP_STORAGE_MODE"] = "postgres"
        os.environ["DATABASE_URL"] = f"sqlite+pysqlite:///{db_path.as_posix()}"
        reset_db_engine()

        with get_db_session() as sess:
            Base.metadata.create_all(bind=sess.get_bind())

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
            services.invalidate_documents_cache()
            vector_database.invalidate_vector_database_cache()
            yield tmpdir, docs_dir, data_dir, outside_dir
    finally:
        services.invalidate_documents_cache()
        vector_database.invalidate_vector_database_cache()
        reset_db_engine()
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(tmpdir, ignore_errors=True)


class Stage6Step3DTenantVectorIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pdf_bytes = _make_sample_pdf_bytes()
        now = time.time()
        cls.fake_auth_cfg = {
            "configured": True,
            "expected_issuer": "https://tenant.auth0.com",
            "provider_name": "auth0",
        }
        cls.alice_claims = {
            "iss": "https://tenant.auth0.com",
            "sub": "auth0|alice-63d",
            "email": "alice.63d@example.com",
            "name": "Alice 63D",
            "email_verified": True,
            "is_logged_in": True,
            "exp": now + 3600,
        }
        cls.bob_claims = {
            "iss": "https://tenant.auth0.com",
            "sub": "auth0|bob-63d",
            "email": "bob.63d@example.com",
            "name": "Bob 63D",
            "email_verified": True,
            "is_logged_in": True,
            "exp": now + 3600,
        }

    def _provision_pg_doc(
        self,
        claims: dict[str, Any],
        filename: str = "real_analysis.pdf",
        *,
        mode: str = "generation",  # "generation" | "legacy" | "none"
    ) -> tuple[Any, dict[str, Any], Path]:
        fake_model = _FakeEmbeddingModel()

        def _fake_ocr(pdf_path: str, output_folder: str, progress_callback=None):
            del pdf_path, progress_callback
            out = Path(output_folder)
            out.mkdir(parents=True, exist_ok=True)
            txt = (
                "==================== PAGE 1 ====================\n"
                "Riemann rearrangement theorem for infinite series.\n\n"
                "==================== PAGE 2 ====================\n"
                "Compactness and topology on the real line.\n"
            )
            (out / "extracted_text.txt").write_text(txt, encoding="utf-8")
            (out / "extraction_report.txt").write_text("Total pages: 2\nFailed pages:\n", encoding="utf-8")
            return {"text": txt, "total_pages": 2, "successful_pages": 2, "failed_pages": []}

        def _gen_or_legacy_build(text: str, storage_dir: str) -> dict[str, Any]:
            del text
            out = Path(storage_dir)
            chunks = [
                {"page": 1, "text": "Riemann rearrangement theorem for infinite series."},
                {"page": 2, "text": "Compactness and topology on the real line."},
            ]
            embs = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
            if mode == "generation":
                vector_database.save_vector_database(chunks, embs, storage_dir=out)
            elif mode == "legacy":
                _fake_legacy_pair(out, chunks, embs)
            elif mode == "none":
                out.mkdir(parents=True, exist_ok=True)
            return {"total_chunks": 2 if mode != "none" else 0, "vector_dimensions": 4}

        state = _DummySessionState()
        with (
            patch.object(st, "session_state", state),
            patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
            patch("auth.service._read_streamlit_user_claims", return_value=claims),
            patch("document_manager.process_pdf", side_effect=_fake_ocr),
            patch("document_manager.build_vector_database", side_effect=_gen_or_legacy_build),
            patch("vector_database.get_embedding_model", return_value=fake_model),
        ):
            user = auth_service.require_authenticated_user()
            doc = services.ingest_pdf(_FakeUpload(filename, self.pdf_bytes))
            return user, doc, Path(doc["storage_dir"])

    # 1, 2, 8, 10: Generation and legacy formats accepted in PG & local modes, dashboard, DB storage keys
    def test_01_02_08_10_generation_and_legacy_accepted_and_dashboard_verified(self) -> None:
        with _isolated_pg_env() as (_, _, data_dir, _):
            alice, gen_doc, gen_dir = self._provision_pg_doc(
                self.alice_claims,
                "gen.pdf",
                mode="generation",
            )
            _, legacy_doc, legacy_dir = self._provision_pg_doc(
                self.alice_claims,
                "legacy.pdf",
                mode="legacy",
            )
            _, empty_doc, empty_dir = self._provision_pg_doc(
                self.alice_claims,
                "no_index.pdf",
                mode="none",
            )

            # Generation dir has manifest + generation artifacts ONLY (no legacy filenames)
            self.assertTrue((gen_dir / vector_database.INDEX_MANIFEST_FILENAME).is_file())
            self.assertFalse((gen_dir / "index.faiss").exists())
            self.assertFalse((gen_dir / "chunks.json").exists())

            # Inspect persisted DB keys: real generation keys stored, unindexed doc has None (no fake legacy paths!)
            with get_db_session() as sess:
                gen_row = repo.get_document_for_user(sess, uuid.UUID(gen_doc["document_id"]), alice.id)
                empty_row = repo.get_document_for_user(sess, uuid.UUID(empty_doc["document_id"]), alice.id)
                assert gen_row is not None and empty_row is not None
                manifest = json.loads((gen_dir / vector_database.INDEX_MANIFEST_FILENAME).read_text(encoding="utf-8"))
                self.assertEqual(gen_row.index_storage_key, str(gen_dir / manifest["faiss_file"]))
                self.assertEqual(gen_row.chunks_storage_key, str(gen_dir / manifest["chunks_file"]))
                self.assertIsNone(empty_row.index_storage_key)
                self.assertIsNone(empty_row.chunks_storage_key)

            # Tenant artifact fixed-name allowlist has no wildcard for generation prefixes
            with self.assertRaises(document_manager.PDFValidationError):
                services._validate_tenant_artifact(gen_dir, manifest["faiss_file"])
            with self.assertRaises(document_manager.PDFValidationError):
                services._validate_tenant_artifact(gen_dir, manifest["chunks_file"])

            alice_state = _DummySessionState()
            with (
                patch.object(st, "session_state", alice_state),
                patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                patch("auth.service._read_streamlit_user_claims", return_value=self.alice_claims),
            ):
                # 1. Valid generation-based index accepted when require_index=True or False
                _, _, r_dir, _ = services._resolve_trusted_pg_document_paths(
                    gen_doc["document_id"],
                    require_index=True,
                )
                self.assertEqual(r_dir, gen_dir)
                services._resolve_trusted_pg_document_paths(
                    gen_doc["document_id"],
                    require_index=False,
                )

                # 2. Valid legacy index accepted when require_index=True
                services._resolve_trusted_pg_document_paths(
                    legacy_doc["document_id"],
                    require_index=True,
                )

                # 8. check_document_index_exists recognizes both generation & legacy, rejects empty
                self.assertTrue(services.check_document_index_exists(document_id=gen_doc["document_id"]))
                self.assertTrue(services.check_document_index_exists(document_id=legacy_doc["document_id"]))
                self.assertFalse(services.check_document_index_exists(document_id=empty_doc["document_id"]))
                self.assertFalse(empty_dir.joinpath("index.faiss").exists())

                # 10. Dashboard index verification recognizes generation + legacy in PG mode
                stats_pg = services.get_dashboard_stats([gen_doc, legacy_doc], {})
                self.assertTrue(stats_pg["vdb_healthy"])
                self.assertEqual(stats_pg["vdb_status"], "Active")
                self.assertEqual(stats_pg["vdb_detail"], "4 vectors across 2 index(es)")

            # Local mode dashboard & check_document_index_exists recognize generation-based indexes too
            local_gen_dir = data_dir / uuid.uuid4().hex
            _save_generation_index(
                local_gen_dir,
                [{"page": 1, "text": "Local generation chunk."}],
                np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            )
            with patch("ui.services.is_postgres_mode", return_value=False):
                self.assertTrue(services.check_document_index_exists(storage_dir=str(local_gen_dir)))
                local_stats = services.get_dashboard_stats(
                    [{"document_id": local_gen_dir.name, "storage_dir": str(local_gen_dir), "total_pages": 1, "total_chunks": 1}],
                    {},
                )
                self.assertTrue(local_stats["vdb_healthy"])
                self.assertEqual(local_stats["vdb_status"], "Active")

    # 3, 4, 5, 6, 7, 11: Invalid, missing, corrupt, traversal, symlink, mismatched generations rejected
    def test_03_04_05_06_07_11_invalid_corrupt_traversal_symlink_rejected(self) -> None:
        with _isolated_pg_env() as (_, _, _, outside_dir):
            alice, gen_doc, gen_dir = self._provision_pg_doc(
                self.alice_claims,
                "invalid_cases.pdf",
                mode="generation",
            )
            doc_id = gen_doc["document_id"]
            manifest_path = gen_dir / vector_database.INDEX_MANIFEST_FILENAME
            orig_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            gen_id = orig_manifest["generation_id"]

            alice_state = _DummySessionState()
            with (
                patch.object(st, "session_state", alice_state),
                patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                patch("auth.service._read_streamlit_user_claims", return_value=self.alice_claims),
            ):
                # 4. Corrupt manifest JSON rejected everywhere & reported Degraded
                manifest_path.write_text("{corrupt-manifest", encoding="utf-8")
                with self.assertRaises(ValueError):
                    services._resolve_trusted_pg_document_paths(doc_id, require_index=True)
                self.assertFalse(services.check_document_index_exists(document_id=doc_id))
                stats = services.get_dashboard_stats([gen_doc], {})
                self.assertFalse(stats["vdb_healthy"])
                self.assertEqual(stats["vdb_status"], "Degraded")

                # 6. Malicious manifest path traversal rejected
                for bad_m in (
                    {**orig_manifest, "faiss_file": "../escape.faiss"},
                    {**orig_manifest, "chunks_file": r"..\escape.json"},
                    {**orig_manifest, "faiss_file": "sub/index.gen.faiss"},
                    {**orig_manifest, "generation_id": "../evil"},
                    {**orig_manifest, "chunks_file": "chunks.wronggen.json"},
                ):
                    manifest_path.write_text(json.dumps(bad_m), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        services._resolve_trusted_pg_document_paths(doc_id, require_index=True)
                    self.assertFalse(services.check_document_index_exists(document_id=doc_id))
                    self.assertFalse(services.get_dashboard_stats([gen_doc], {})["vdb_healthy"])

                # 11. Inconsistent vector/chunk count in manifest rejected
                manifest_path.write_text(
                    json.dumps({**orig_manifest, "vector_count": 99, "chunk_count": 99}),
                    encoding="utf-8",
                )
                with self.assertRaises(ValueError):
                    services._resolve_trusted_pg_document_paths(doc_id, require_index=True)
                self.assertFalse(services.check_document_index_exists(document_id=doc_id))

                # 7. Symlinked generation artifact rejected (mocked + real symlink attempt)
                manifest_path.write_text(json.dumps(orig_manifest), encoding="utf-8")
                self.assertTrue(services.check_document_index_exists(document_id=doc_id))

                with (
                    patch("document_manager._is_link_or_junction", return_value=True),
                    self.assertRaises(document_manager.PDFValidationError),
                ):
                    services._validate_document_vector_index(gen_dir)

                outside_chunks = outside_dir / f"chunks.{gen_id}.json"
                outside_chunks.write_text('[{"page": 1, "text": "escape"}]', encoding="utf-8")
                target_chunks = gen_dir / orig_manifest["chunks_file"]
                backup_chunks = target_chunks.read_text(encoding="utf-8")
                try:
                    target_chunks.unlink()
                    os.symlink(outside_chunks, target_chunks)
                except (OSError, NotImplementedError):
                    target_chunks.write_text(backup_chunks, encoding="utf-8")
                else:
                    with self.assertRaises(document_manager.PDFValidationError):
                        services._validate_document_vector_index(gen_dir)
                    self.assertFalse(services.check_document_index_exists(document_id=doc_id))
                    target_chunks.unlink()
                    target_chunks.write_text(backup_chunks, encoding="utf-8")

                # 5. Missing generation file referenced by valid manifest rejected
                (gen_dir / orig_manifest["faiss_file"]).unlink()
                with self.assertRaises(FileNotFoundError):
                    services._resolve_trusted_pg_document_paths(doc_id, require_index=True)
                self.assertFalse(services.check_document_index_exists(document_id=doc_id))
                self.assertFalse(services.get_dashboard_stats([gen_doc], {})["vdb_healthy"])

                # 3. Missing manifest rejected when no valid legacy pair exists
                manifest_path.unlink()
                with self.assertRaises(FileNotFoundError):
                    services._resolve_trusted_pg_document_paths(doc_id, require_index=True)
                self.assertFalse(services.check_document_index_exists(document_id=doc_id))

                # Legacy filenames containing invalid dummy bytes must NOT count as healthy!
                (gen_dir / "index.faiss").write_bytes(b"NOT_A_REAL_FAISS_INDEX")
                (gen_dir / "chunks.json").write_text("[]", encoding="utf-8")
                self.assertFalse(services.check_document_index_exists(document_id=doc_id))
                self.assertFalse(services.get_dashboard_stats([gen_doc], {})["vdb_healthy"])

            # Verify DB keys remain ignored if tampered inside assigned_dir vs rejected if outside
            with get_db_session() as sess:
                row = repo.get_document_for_user(sess, uuid.UUID(doc_id), alice.id)
                assert row is not None
                row.index_storage_key = str(outside_dir / "stolen.faiss")
            with (
                patch.object(st, "session_state", alice_state),
                patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                patch("auth.service._read_streamlit_user_claims", return_value=self.alice_claims),
                self.assertRaises(document_manager.PDFValidationError),
            ):
                services._resolve_trusted_pg_document_paths(doc_id, require_index=False)

    # 9: Page excerpt lookup works with generation-based chunks and index (query-ranked & fallback)
    def test_09_page_excerpt_lookup_generation_based(self) -> None:
        with _isolated_pg_env():
            _, gen_doc, gen_dir = self._provision_pg_doc(
                self.alice_claims,
                "excerpts_gen.pdf",
                mode="generation",
            )
            doc_id = gen_doc["document_id"]
            fake_model = _FakeEmbeddingModel()

            alice_state = _DummySessionState()
            with (
                patch.object(st, "session_state", alice_state),
                patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                patch("auth.service._read_streamlit_user_claims", return_value=self.alice_claims),
                patch("vector_database.get_embedding_model", return_value=fake_model),
            ):
                # Fallback page lookup without query
                fallback_res = services.get_page_chunk_excerpts(
                    document_id=doc_id,
                    page_numbers=[1, 2],
                    query=None,
                )
                self.assertEqual(
                    fallback_res,
                    {
                        1: "Riemann rearrangement theorem for infinite series.",
                        2: "Compactness and topology on the real line.",
                    },
                )

                # Query-ranked lookup using generation-based FAISS index & chunks
                ranked_res = services.get_page_chunk_excerpts(
                    document_id=doc_id,
                    page_numbers=[2],
                    query="Explain compactness and topology",
                )
                self.assertEqual(ranked_res, {2: "Compactness and topology on the real line."})

                # Publish a second generation -> cache signature invalidates and serves new generation text
                _save_generation_index(
                    gen_dir,
                    [
                        {"page": 1, "text": "Generation 2 updated page 1 theorem."},
                        {"page": 2, "text": "Generation 2 updated page 2 topology."},
                    ],
                    np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32),
                )
                v2_res = services.get_page_chunk_excerpts(
                    document_id=doc_id,
                    page_numbers=[1],
                    query="theorem",
                )
                self.assertEqual(v2_res, {1: "Generation 2 updated page 1 theorem."})

    # 12: Tenant isolation & multi-generation safe cleanup
    def test_12_tenant_isolation_and_multi_generation_deletion(self) -> None:
        with _isolated_pg_env():
            _, alice_doc, alice_dir = self._provision_pg_doc(
                self.alice_claims,
                "alice_secret.pdf",
                mode="generation",
            )
            alice_doc_id = alice_doc["document_id"]
            # Publish a 2nd generation for Alice so retained gen1 + active gen2 both exist
            _save_generation_index(
                alice_dir,
                [{"page": 1, "text": "Alice gen2 private text."}],
                np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            )
            self.assertEqual(len(list(alice_dir.glob("index.*.faiss"))), 2)

            bob_state = _DummySessionState()
            with (
                patch.object(st, "session_state", bob_state),
                patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                patch("auth.service._read_streamlit_user_claims", return_value=self.bob_claims),
            ):
                for call_fn in (
                    lambda: services._resolve_trusted_pg_document_paths(alice_doc_id, require_index=True),
                    lambda: services.check_document_index_exists(
                        storage_dir=str(alice_dir),
                        document_id=alice_doc_id,
                    ),
                    lambda: services.get_page_chunk_excerpts(
                        storage_dir=str(alice_dir),
                        page_numbers=[1],
                        document_id=alice_doc_id,
                    ),
                    lambda: services.get_dashboard_stats([alice_doc], {}),
                    lambda: services.remove_document(alice_doc_id),
                ):
                    with self.assertRaises(repo.OwnershipViolationError):
                        call_fn()

            # Owner Alice deletes document cleanly, removing all retained generations
            alice_state = _DummySessionState()
            with (
                patch.object(st, "session_state", alice_state),
                patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                patch("auth.service._read_streamlit_user_claims", return_value=self.alice_claims),
            ):
                self.assertTrue(services.remove_document(alice_doc_id))
                self.assertFalse(alice_dir.exists())

    # 13: Narrow ingestion exception handling + authoritative FAISS ntotal in dashboard stats
    def test_13_narrow_ingest_exceptions_and_dashboard_actual_ntotal(self) -> None:
        from db.config import DatabaseConfigError
        from db.repositories import IdentityConflictError, InactiveUserError
        from sqlalchemy.exc import OperationalError

        with _isolated_pg_env() as (_, _, data_dir, _):
            # A. Expected invalid-index errors during ingestion set index/chunks keys to None without fake filenames
            def _fake_ocr(pdf_path: str, output_folder: str, progress_callback=None):
                del pdf_path, progress_callback
                out = Path(output_folder)
                out.mkdir(parents=True, exist_ok=True)
                (out / "extracted_text.txt").write_text("Page 1 text.", encoding="utf-8")
                (out / "extraction_report.txt").write_text("Total pages: 1\n", encoding="utf-8")
                return {"text": "Page 1 text.", "total_pages": 1, "successful_pages": 1, "failed_pages": []}

            alice_state = _DummySessionState()
            with (
                patch.object(st, "session_state", alice_state),
                patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                patch("auth.service._read_streamlit_user_claims", return_value=self.alice_claims),
                patch("document_manager.process_pdf", side_effect=_fake_ocr),
                patch(
                    "document_manager.build_vector_database",
                    return_value={"total_chunks": 2, "vector_dimensions": 4},
                ),
            ):
                for expected_exc in (
                    FileNotFoundError("secret D:/internal/missing"),
                    ValueError("corrupt manifest secret"),
                    OSError("disk read error"),
                ):
                    with patch(
                        "ui.services._validate_document_vector_index",
                        side_effect=expected_exc,
                    ):
                        doc_res = services.ingest_pdf(_FakeUpload("expected_err.pdf", self.pdf_bytes))
                        with get_db_session() as sess:
                            row = repo.get_document_for_user(
                                sess,
                                uuid.UUID(doc_res["document_id"]),
                                uuid.UUID(doc_res["user_id"]),
                            )
                            assert row is not None
                            self.assertIsNone(row.index_storage_key)
                            self.assertIsNone(row.chunks_storage_key)

                # B. Unexpected programming errors MUST NOT be swallowed during ingestion
                for unexpected_exc in (RuntimeError("bug in index logic"), KeyError("missing_key")):
                    with (
                        patch("ui.services._validate_document_vector_index", side_effect=unexpected_exc),
                        self.assertRaises(type(unexpected_exc)),
                    ):
                        services.ingest_pdf(_FakeUpload("unexpected_err.pdf", self.pdf_bytes))

                # C. Security / auth / DB exceptions MUST NOT be swallowed during ingestion
                for sec_exc in (
                    document_manager.PDFValidationError("symlink attack"),
                    auth_service.AuthError("auth invalidated"),
                    repo.OwnershipViolationError("wrong tenant"),
                    InactiveUserError("inactive account"),
                    DatabaseConfigError("db offline"),
                    OperationalError("stmt", {}, Exception("db down")),
                ):
                    with (
                        patch("ui.services._validate_document_vector_index", side_effect=sec_exc),
                        self.assertRaises(type(sec_exc)),
                    ):
                        services.ingest_pdf(_FakeUpload("sec_err.pdf", self.pdf_bytes))

            # D. Auth/ownership/DB exceptions MUST propagate from _inspect_document_vector_index / dashboard
            _, real_doc, real_dir = self._provision_pg_doc(
                self.alice_claims,
                "ntotal_check.pdf",
                mode="generation",
            )
            # Overwrite DB / doc metadata total_chunks to a wildly wrong number (e.g. 99);
            # dashboard stats must still report actual FAISS index.ntotal (5) and validate once.
            five_chunks = [{"page": i + 1, "text": f"Chunk {i + 1}."} for i in range(5)]
            five_embs = np.eye(5, 4, dtype=np.float32)
            _save_generation_index(real_dir, five_chunks, five_embs)
            tampered_doc = dict(real_doc)
            tampered_doc["total_chunks"] = 99

            with (
                patch.object(st, "session_state", alice_state),
                patch("auth.service.get_configured_auth_settings", return_value=self.fake_auth_cfg),
                patch("auth.service._read_streamlit_user_claims", return_value=self.alice_claims),
            ):
                with patch(
                    "ui.services._validate_document_vector_index",
                    wraps=services._validate_document_vector_index,
                ) as validate_spy:
                    pg_stats = services.get_dashboard_stats([tampered_doc], {})
                    self.assertEqual(validate_spy.call_count, 1)
                    self.assertTrue(pg_stats["vdb_healthy"])
                    self.assertEqual(pg_stats["total_vectors"], 5)
                    self.assertEqual(pg_stats["vdb_detail"], "5 vectors across 1 index(es)")

                for sec_exc in (
                    auth_service.AuthError("expired"),
                    repo.OwnershipViolationError("wrong owner"),
                    InactiveUserError("disabled"),
                    IdentityConflictError("identity conflict"),
                    DatabaseConfigError("db error"),
                    OperationalError("stmt", {}, Exception("lost")),
                    document_manager.PDFValidationError("symlink traversal"),
                ):
                    with (
                        patch("ui.services._inspect_document_vector_index", side_effect=sec_exc),
                        self.assertRaises(type(sec_exc)),
                    ):
                        services.get_dashboard_stats([tampered_doc], {})

            # Also check local mode uses actual FAISS index.ntotal rather than metadata total_chunks
            local_dir = data_dir / uuid.uuid4().hex
            _save_generation_index(
                local_dir,
                [{"page": i + 1, "text": f"Local {i}."} for i in range(4)],
                np.eye(4, 4, dtype=np.float32),
            )
            with patch("ui.services.is_postgres_mode", return_value=False):
                local_stats = services.get_dashboard_stats(
                    [
                        {
                            "document_id": local_dir.name,
                            "storage_dir": str(local_dir),
                            "total_pages": 4,
                            "total_chunks": 999,
                        }
                    ],
                    {},
                )
                self.assertTrue(local_stats["vdb_healthy"])
                self.assertEqual(local_stats["total_vectors"], 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
