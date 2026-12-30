"""
Offline regression test suite for Stage 6.4B: Background Processing Safety Hardening.

Covers all 18 required test scenarios across:
- db/repositories.py lease-gated atomic completion & lease/cancel inspection
- ai_provider.py cancellation propagation without OpenRouter fallback
- document_summarizer.py cooperative cancellation, lease fencing, & atomic summary cache
- full_pdf_ocr.py lease fencing & non-recreation of deleted directories
- vector_database.py manifest lease fencing & rollback of aborted generations

Uses SQLite, temporary directories, mocked AI providers, and synthetic vectors.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pymupdf as fitz

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import ai_provider  # noqa: E402
from db.config import reset_db_engine, get_db_session  # noqa: E402
from db.models import Base, Document, ProcessingJob  # noqa: E402
import db.repositories as repo  # noqa: E402
import document_manager  # noqa: E402
import document_summarizer  # noqa: E402
import full_pdf_ocr  # noqa: E402
from processing_cancellation import ProcessingCancelledError  # noqa: E402
import vector_database  # noqa: E402


class _LeaseLostError(RuntimeError):
    """Simulated worker lease-loss error raised by lease_check callback."""


def _make_pdf_bytes(num_pages: int = 3) -> bytes:
    doc = fitz.open()
    for i in range(1, num_pages + 1):
        page = doc.new_page()
        page.insert_text((72, 72), f"Stage 6.4B page {i} content.")
    try:
        return doc.tobytes()
    finally:
        doc.close()


@contextmanager
def _isolated_sqlite_db():
    saved_env = {k: os.environ.get(k) for k in ("APP_STORAGE_MODE", "DATABASE_URL")}
    tmpdir = Path(tempfile.mkdtemp(prefix="stage6_4b_db_"))
    try:
        db_path = tmpdir / "test_stage6_4b.db"
        os.environ["APP_STORAGE_MODE"] = "postgres"
        os.environ["DATABASE_URL"] = f"sqlite+pysqlite:///{db_path.as_posix()}"
        reset_db_engine()
        with get_db_session() as sess:
            Base.metadata.create_all(bind=sess.get_bind())
        yield tmpdir
    finally:
        reset_db_engine()
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(tmpdir, ignore_errors=True)


def _seed_user_and_doc(sess, *, suffix: str = "1") -> tuple[Any, Document]:
    user = repo.create_user(
        sess,
        email=f"worker-test-{suffix}@example.com",
        password_hash="test-hash",
        full_name=f"Worker Test {suffix}",
    )
    doc = repo.create_document(
        sess,
        user_id=user.id,
        original_filename=f"doc_{suffix}.pdf",
        pdf_storage_key=f"tenants/{user.id.hex}/doc_{suffix}.pdf",
        file_size_bytes=1234,
        sha256_hash="a" * 64,
        status="pending",
    )
    return user, doc


class Stage6Step4BSafetyHardeningTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="stage6_4b_fs_"))
        self.pdf_path = self.tmp_dir / "sample.pdf"
        self.pdf_path.write_bytes(_make_pdf_bytes(4))
        self.doc_dir = self.tmp_dir / "doc_workspace"
        self.doc_dir.mkdir(parents=True, exist_ok=True)
        vector_database.invalidate_vector_database_cache()

    def tearDown(self) -> None:
        vector_database.invalidate_vector_database_cache()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    # 1, 2, 3, 4, 5: Lease-gated atomic OCR completion & lease/cancel inspection
    def test_01_ocr_job_atomic_completion_lease_checks_and_inspection(self) -> None:
        t0 = datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc)
        with _isolated_sqlite_db():
            with get_db_session() as sess:
                user, doc = _seed_user_and_doc(sess, suffix="ocr")
                job = repo.enqueue_processing_job(
                    sess,
                    user_id=user.id,
                    document_id=doc.id,
                    job_type="ocr_index",
                    total_units=4,
                    options_json={"dpi": 250},
                    now=t0,
                )
                claimed = repo.claim_next_processing_job(
                    sess,
                    worker_id="worker-A",
                    lease_seconds=60,
                    now=t0,
                )
                assert claimed is not None
                job_id, user_id, doc_id = claimed.id, user.id, doc.id

            # Inspect active lease
            with get_db_session() as sess:
                state_active = repo.inspect_worker_job_lease(
                    sess,
                    job_id=job_id,
                    worker_id="worker-A",
                    now=t0 + timedelta(seconds=10),
                )
                self.assertEqual(state_active["state"], repo.WORKER_LEASE_ACTIVE)

            # 2. Expired lease cannot complete OCR
            with get_db_session() as sess:
                state_exp = repo.inspect_worker_job_lease(
                    sess,
                    job_id=job_id,
                    worker_id="worker-A",
                    now=t0 + timedelta(seconds=120),
                )
                self.assertEqual(state_exp["state"], repo.WORKER_LEASE_LOST_OR_EXPIRED)
                with self.assertRaises(repo.InvalidJobStateError):
                    repo.complete_ocr_index_job_for_worker(
                        sess,
                        job_id=job_id,
                        worker_id="worker-A",
                        total_pages=4,
                        successful_pages=4,
                        failed_pages=0,
                        total_chunks=8,
                        now=t0 + timedelta(seconds=120),
                    )

            # 3. Wrong worker cannot complete OCR
            with get_db_session() as sess:
                state_wrong = repo.inspect_worker_job_lease(
                    sess,
                    job_id=job_id,
                    worker_id="worker-B",
                    now=t0 + timedelta(seconds=10),
                )
                self.assertEqual(state_wrong["state"], repo.WORKER_LEASE_LOST_OR_EXPIRED)
                with self.assertRaises(repo.InvalidJobStateError):
                    repo.complete_ocr_index_job_for_worker(
                        sess,
                        job_id=job_id,
                        worker_id="worker-B",
                        total_pages=4,
                        successful_pages=4,
                        failed_pages=0,
                        total_chunks=8,
                        now=t0 + timedelta(seconds=10),
                    )

            # 1. Valid worker lease completes Document and ProcessingJob atomically
            with get_db_session() as sess:
                updated_doc, completed_job = repo.complete_ocr_index_job_for_worker(
                    sess,
                    job_id=job_id,
                    worker_id="worker-A",
                    total_pages=4,
                    successful_pages=3,
                    failed_pages=1,
                    total_chunks=12,
                    vector_dimensions=384,
                    index_storage_key=f"tenants/{user_id.hex}/{doc_id.hex}/index.g1.faiss",
                    chunks_storage_key=f"tenants/{user_id.hex}/{doc_id.hex}/chunks.g1.json",
                    extracted_text_key=f"tenants/{user_id.hex}/{doc_id.hex}/extracted_text.txt",
                    total_units=4,
                    completed_units=4,
                    now=t0 + timedelta(seconds=30),
                )
                self.assertEqual(updated_doc.status, "completed")
                self.assertEqual(updated_doc.total_pages, 4)
                self.assertEqual(updated_doc.successful_pages, 3)
                self.assertEqual(updated_doc.failed_pages, 1)
                self.assertEqual(updated_doc.total_chunks, 12)
                self.assertEqual(completed_job.status, "completed")
                self.assertIsNone(completed_job.worker_id)

            # 4. Cancellation request prevents completion & is distinguished by inspector
            with get_db_session() as sess:
                j2 = repo.enqueue_processing_job(
                    sess,
                    user_id=user_id,
                    document_id=doc_id,
                    job_type="ocr_index",
                    now=t0 + timedelta(minutes=2),
                )
                repo.claim_next_processing_job(
                    sess,
                    worker_id="worker-A",
                    lease_seconds=60,
                    now=t0 + timedelta(minutes=2),
                )
                repo.request_job_cancellation(
                    sess,
                    job_id=j2.id,
                    user_id=user_id,
                    now=t0 + timedelta(minutes=2, seconds=5),
                )
                j2_id = j2.id

            with get_db_session() as sess:
                st_cancel = repo.inspect_worker_job_lease(
                    sess,
                    job_id=j2_id,
                    worker_id="worker-A",
                    now=t0 + timedelta(minutes=2, seconds=10),
                )
                self.assertEqual(st_cancel["state"], repo.WORKER_LEASE_CANCEL_REQUESTED)
                with self.assertRaises(repo.InvalidJobStateError):
                    repo.complete_ocr_index_job_for_worker(
                        sess,
                        job_id=j2_id,
                        worker_id="worker-A",
                        total_pages=4,
                        successful_pages=4,
                        failed_pages=0,
                        total_chunks=10,
                        now=t0 + timedelta(minutes=2, seconds=10),
                    )

            # 5. Deleted document deletes job & inspector reports deleted + completion fails
            with get_db_session() as sess:
                repo.delete_document_for_user(sess, doc_id, user_id)
            with get_db_session() as sess:
                st_del = repo.inspect_worker_job_lease(
                    sess,
                    job_id=j2_id,
                    worker_id="worker-A",
                    now=t0 + timedelta(minutes=2, seconds=20),
                )
                self.assertEqual(st_del["state"], repo.WORKER_LEASE_DELETED)
                with self.assertRaises(repo.InvalidJobStateError):
                    repo.complete_ocr_index_job_for_worker(
                        sess,
                        job_id=j2_id,
                        worker_id="worker-A",
                        total_pages=4,
                        successful_pages=4,
                        failed_pages=0,
                        total_chunks=10,
                        now=t0 + timedelta(minutes=2, seconds=20),
                    )

    # 6 & 7: Lease-valid summary completion & expired lease rejection
    def test_02_summarization_atomic_completion_and_lease_expiry(self) -> None:
        t0 = datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc)
        with _isolated_sqlite_db():
            with get_db_session() as sess:
                user, doc = _seed_user_and_doc(sess, suffix="sum")
                doc.status = "completed"
                job = repo.enqueue_processing_job(
                    sess,
                    user_id=user.id,
                    document_id=doc.id,
                    job_type="summarize",
                    total_units=3,
                    now=t0,
                )
                repo.claim_next_processing_job(
                    sess,
                    worker_id="worker-S",
                    lease_seconds=60,
                    now=t0,
                )
                job_id, user_id, doc_id = job.id, user.id, doc.id

            # 7. Expired lease rejected
            with get_db_session() as sess:
                with self.assertRaises(repo.InvalidJobStateError):
                    repo.complete_summarization_job_for_worker(
                        sess,
                        job_id=job_id,
                        worker_id="worker-S",
                        summary_status="completed",
                        summary_fingerprint="fp-123",
                        final_summary="Complete summary text.",
                        now=t0 + timedelta(seconds=90),
                    )

            # 6. Active lease updates Document summary columns and ProcessingJob atomically
            with get_db_session() as sess:
                upd_doc, upd_job = repo.complete_summarization_job_for_worker(
                    sess,
                    job_id=job_id,
                    worker_id="worker-S",
                    summary_status="completed",
                    summary_fingerprint="doc=1|p=4",
                    final_summary="## 1. Document Title and Overview\nVerified summary.",
                    summary_cache_key=f"tenants/{user_id.hex}/{doc_id.hex}/summary_cache.json",
                    total_units=3,
                    completed_units=3,
                    now=t0 + timedelta(seconds=20),
                )
                self.assertEqual(upd_doc.summary_status, "completed")
                self.assertEqual(upd_doc.summary_fingerprint, "doc=1|p=4")
                self.assertIn("Verified summary.", upd_doc.final_summary or "")
                self.assertEqual(upd_job.status, "completed")

    # 8: ProcessingCancelledError is never converted into OpenRouter fallback
    def test_03_ai_provider_cancellation_skips_openrouter_fallback(self) -> None:
        ev = threading.Event()

        def _gemini_cancel(*args, **kwargs):
            del args, kwargs
            ev.set()
            raise ai_provider.PermanentProviderError("ignored after cancel")

        with (
            patch.object(ai_provider, "GEMINI_API_KEY", "fake-gem-key"),
            patch.object(ai_provider, "OPENROUTER_API_KEY", "fake-or-key"),
            patch.object(ai_provider, "OPENROUTER_MODEL", "openai/gpt-4o-mini"),
            patch("ai_provider.generate_with_gemini", side_effect=_gemini_cancel),
            patch("ai_provider.generate_with_openrouter") as mock_or,
            self.assertRaises(ProcessingCancelledError),
        ):
            ai_provider.generate_answer("Summarize this", cancellation_signal=ev)
        mock_or.assert_not_called()

        # Pre-set signal also raises before Gemini or OpenRouter
        with (
            patch("ai_provider.generate_with_gemini") as mock_gem,
            patch("ai_provider.generate_with_openrouter") as mock_or2,
            self.assertRaises(ProcessingCancelledError),
        ):
            ai_provider.generate_answer("Summarize this", cancellation_signal=ev)
        mock_gem.assert_not_called()
        mock_or2.assert_not_called()

        # Ordinary Gemini error still falls back cleanly to OpenRouter
        with (
            patch("ai_provider.generate_with_gemini", side_effect=RuntimeError("503 down")),
            patch("ai_provider.generate_with_openrouter", return_value="Fallback OK") as mock_or3,
        ):
            ans, prov = ai_provider.generate_answer("Hello", cancellation_signal=None)
            self.assertEqual(ans, "Fallback OK")
            self.assertEqual(prov, "OpenRouter")
            mock_or3.assert_called_once()

    # 9, 10, 11, 12: Summarizer cancellation (delay & reduction), no failed checkpoint, atomic cache preservation
    def test_04_summarizer_cancellation_and_atomic_cache_preservation(self) -> None:
        (self.doc_dir / "extracted_text.txt").write_text(
            "==================== PAGE 1 ====================\n"
            + ("Alpha beta gamma theorem proof. " * 20)
            + "\n==================== PAGE 2 ====================\n"
            + ("Delta epsilon compactness lemma. " * 20),
            encoding="utf-8",
        )
        (self.doc_dir / "metadata.json").write_text(
            json.dumps({"document_id": "doc_sum_4b", "original_filename": "sample.pdf", "pdf_path": str(self.pdf_path)}),
            encoding="utf-8",
        )

        # 9 & 11. Cancel during batch_delay after Batch 1 -> prompt exit, Batch 1 preserved, NO Batch 2 failed record
        ev_delay = threading.Event()
        timers: list[threading.Timer] = []
        map_calls: list[str] = []

        def _fake_gen_batch1(prompt: str, cancellation_signal=None):
            del cancellation_signal
            map_calls.append(prompt[:40])
            if len(map_calls) == 1:
                t = threading.Timer(0.05, ev_delay.set)
                timers.append(t)
                t.start()
            return ("Summary of batch one with sufficient words for validation [Page 1].", "Gemini")

        t0 = time.monotonic()
        with (
            patch("document_summarizer.generate_answer", side_effect=_fake_gen_batch1),
            self.assertRaises(ProcessingCancelledError),
        ):
            try:
                document_summarizer.summarize_document(
                    self.doc_dir,
                    pdf_path=self.pdf_path,
                    max_pages_per_batch=1,
                    batch_delay=5.0,
                    cancellation_signal=ev_delay,
                )
            finally:
                for t in timers:
                    t.cancel()

        self.assertLess(time.monotonic() - t0, 2.0)
        self.assertEqual(len(map_calls), 1)
        cache_after_cancel = document_summarizer.load_cached_summary(self.doc_dir)
        assert cache_after_cancel is not None
        self.assertEqual(cache_after_cancel["completed_batches"], 1)
        self.assertEqual(cache_after_cancel["failed_batches"], [])

        # Complete Batch 2, then cancel DURING reduction (10 & 11): mapping stays completed, no reduce_failed
        ev_red = threading.Event()
        call_num = {"n": 0}

        def _fake_gen_reduce_cancel(prompt: str, cancellation_signal=None):
            del cancellation_signal
            call_num["n"] += 1
            if "FINAL COMPREHENSIVE" in prompt or "intermediate synthesis" in prompt:
                ev_red.set()
                raise ProcessingCancelledError("cancelled during reduction")
            return ("Summary of batch two with sufficient words for validation [Page 2].", "Gemini")

        before_reduce_raw = (self.doc_dir / document_summarizer.SUMMARY_CACHE_FILENAME).read_text(encoding="utf-8")
        with (
            patch("document_summarizer.generate_answer", side_effect=_fake_gen_reduce_cancel),
            self.assertRaises(ProcessingCancelledError),
        ):
            document_summarizer.summarize_document(
                self.doc_dir,
                pdf_path=self.pdf_path,
                max_pages_per_batch=1,
                batch_delay=0.0,
                cancellation_signal=ev_red,
            )

        after_red_cancel = document_summarizer.load_cached_summary(self.doc_dir)
        assert after_red_cancel is not None
        self.assertNotEqual(after_red_cancel["status"], "reduce_failed")
        self.assertEqual(after_red_cancel["completed_batches"], 2)
        self.assertIsNone(after_red_cancel["reduce_error"])

        # 12. Atomic summary cache failure preserves previous valid checkpoint cleanly
        prior_raw = (self.doc_dir / document_summarizer.SUMMARY_CACHE_FILENAME).read_text(encoding="utf-8")
        with (
            patch("document_manager.os.replace", side_effect=OSError("disk error during summary replace")),
            patch(
                "document_summarizer.generate_answer",
                return_value=("## 1. Document Title and Overview\nFinal complete summary words for validation.", "Gemini"),
            ),
            self.assertRaises(OSError),
        ):
            document_summarizer.summarize_document(
                self.doc_dir,
                pdf_path=self.pdf_path,
                max_pages_per_batch=1,
                batch_delay=0.0,
            )
        self.assertEqual(
            (self.doc_dir / document_summarizer.SUMMARY_CACHE_FILENAME).read_text(encoding="utf-8"),
            prior_raw,
        )
        self.assertEqual([p.name for p in self.doc_dir.iterdir() if p.name.endswith(".tmp")], [])

    # 13 & 14: OCR lease loss prevents checkpoint and final output publication
    def test_05_ocr_lease_loss_fences_checkpoints_and_final_outputs(self) -> None:
        gemini_calls: list[int] = []

        def _ok_ocr(image_bytes: bytes, page_number: int, cancellation_signal=None) -> str:
            del image_bytes, cancellation_signal
            gemini_calls.append(page_number)
            return f"Extracted page {page_number}."

        # Allow page 1 checkpoint + page 2? Fail lease check on save of page 2 (2nd checkpoint call)
        check_count = {"n": 0}

        def _lose_lease_on_page2_ckpt() -> None:
            check_count["n"] += 1
            # call 1 = upfront process_pdf check; call 2 = before page 1 ckpt; call 3 = before page 2 ckpt
            if check_count["n"] >= 3:
                raise _LeaseLostError("lease lost before page 2 checkpoint")

        with (
            patch.object(full_pdf_ocr, "BATCH_SIZE", 4),
            patch("full_pdf_ocr.extract_page_with_gemini", side_effect=_ok_ocr),
            self.assertRaises(_LeaseLostError),
        ):
            full_pdf_ocr.process_pdf(
                str(self.pdf_path),
                str(self.doc_dir),
                lease_check=_lose_lease_on_page2_ckpt,
                create_output_dir=False,
            )

        # Page 1 is saved, page 2 is NOT saved as completed OR failed, and no final files exist
        ckpt = json.loads((self.doc_dir / full_pdf_ocr.OCR_CHECKPOINT_FILENAME).read_text(encoding="utf-8"))
        self.assertEqual(set(ckpt["pages"].keys()), {"1"})
        self.assertEqual(ckpt["pages"]["1"]["status"], "completed")
        self.assertFalse((self.doc_dir / "extracted_text.txt").exists())
        self.assertFalse((self.doc_dir / "extraction_report.txt").exists())

        # 14. Lose lease right before extracted_text.txt publication (after pages 2..4 checkpoints succeed)
        gemini_calls.clear()
        final_checks = {"n": 0}

        def _lose_lease_before_final_text() -> None:
            final_checks["n"] += 1
            # call 1 = upfront; calls 2,3,4 = before checkpoints for pages 2,3,4; call 5 = before extracted_text.txt
            if final_checks["n"] >= 5:
                raise _LeaseLostError("lease lost before final extracted_text publication")

        with (
            patch.object(full_pdf_ocr, "BATCH_SIZE", 4),
            patch.object(full_pdf_ocr, "BATCH_DELAY", 0),
            patch("full_pdf_ocr.extract_page_with_gemini", side_effect=_ok_ocr),
            self.assertRaises(_LeaseLostError),
        ):
            full_pdf_ocr.process_pdf(
                str(self.pdf_path),
                str(self.doc_dir),
                lease_check=_lose_lease_before_final_text,
                create_output_dir=False,
            )

        ckpt_all = json.loads((self.doc_dir / full_pdf_ocr.OCR_CHECKPOINT_FILENAME).read_text(encoding="utf-8"))
        self.assertEqual(set(ckpt_all["pages"].keys()), {"1", "2", "3", "4"})
        self.assertFalse((self.doc_dir / "extracted_text.txt").exists())
        self.assertFalse((self.doc_dir / "extraction_report.txt").exists())

    # 15 & 16: Vector lease loss prevents manifest publication and preserves previous generation
    def test_06_vector_lease_loss_fences_manifest_and_preserves_previous_generation(self) -> None:
        v1_chunks = [{"page": 1, "text": "Generation 1 active content."}]
        v1_embs = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        vector_database.save_vector_database(v1_chunks, v1_embs, storage_dir=self.doc_dir)

        manifest_path = self.doc_dir / vector_database.INDEX_MANIFEST_FILENAME
        v1_manifest_raw = manifest_path.read_text(encoding="utf-8")
        v1_gen = json.loads(v1_manifest_raw)["generation_id"]

        v2_chunks = [
            {"page": 1, "text": "Generation 2 blocked content 1."},
            {"page": 2, "text": "Generation 2 blocked content 2."},
        ]
        v2_embs = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float32)

        def _deny_lease() -> None:
            raise _LeaseLostError("worker lease expired before manifest swap")

        with self.assertRaises(_LeaseLostError):
            vector_database.save_vector_database(
                v2_chunks,
                v2_embs,
                storage_dir=self.doc_dir,
                lease_check=_deny_lease,
                create_dir=False,
            )

        # Manifest untouched, aborted v2 artifacts cleaned up, v1 files intact and loadable
        self.assertEqual(manifest_path.read_text(encoding="utf-8"), v1_manifest_raw)
        self.assertEqual(
            [p.name for p in self.doc_dir.glob("index.*.faiss")],
            [f"index.{v1_gen}.faiss"],
        )
        self.assertEqual(
            [p.name for p in self.doc_dir.glob("chunks.*.json")],
            [f"chunks.{v1_gen}.json"],
        )
        loaded_idx, loaded_chk = vector_database.load_vector_database(self.doc_dir)
        self.assertEqual(loaded_idx.ntotal, 1)
        self.assertEqual(loaded_chk, v1_chunks)

    # 17 & 18: Worker mode never recreates deleted directories; local synchronous callers remain compatible
    def test_07_deleted_dir_not_recreated_in_worker_mode_and_local_compat_preserved(self) -> None:
        # 17a. Missing directory rejected without creation for OCR, Vector, and Summarizer
        missing_dir = self.tmp_dir / "deleted_tenant_doc"
        self.assertFalse(missing_dir.exists())

        with self.assertRaises(FileNotFoundError):
            full_pdf_ocr.process_pdf(str(self.pdf_path), str(missing_dir), create_output_dir=False)
        self.assertFalse(missing_dir.exists())

        with self.assertRaises(FileNotFoundError):
            vector_database.save_vector_database(
                [{"page": 1, "text": "x"}],
                np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
                storage_dir=missing_dir,
                create_dir=False,
            )
        self.assertFalse(missing_dir.exists())

        with self.assertRaises(FileNotFoundError):
            document_summarizer.summarize_document(
                missing_dir,
                pdf_path=self.pdf_path,
                create_dir=False,
            )
        self.assertFalse(missing_dir.exists())

        # 17b. Directory deleted MID-OCR does not get resurrected by checkpoint atomic write
        mid_del_dir = self.tmp_dir / "mid_deleted_doc"
        mid_del_dir.mkdir(parents=True, exist_ok=True)

        def _delete_dir_during_gemini(image_bytes: bytes, page_number: int, cancellation_signal=None) -> str:
            del image_bytes, page_number, cancellation_signal
            shutil.rmtree(mid_del_dir)
            return "Extracted too late."

        with (
            patch("full_pdf_ocr.extract_page_with_gemini", side_effect=_delete_dir_during_gemini),
            self.assertRaises(FileNotFoundError),
        ):
            full_pdf_ocr.process_pdf(
                str(self.pdf_path),
                str(mid_del_dir),
                create_output_dir=False,
            )
        self.assertFalse(mid_del_dir.exists())

        # 18. Existing synchronous local callers without new kwargs work identically
        local_out = self.tmp_dir / "local_sync_new_dir"
        with (
            patch.object(full_pdf_ocr, "BATCH_DELAY", 0),
            patch(
                "full_pdf_ocr.extract_page_with_gemini",
                side_effect=lambda img, p, cancellation_signal=None: f"Local text p{p}.",
            ),
        ):
            ocr_res = full_pdf_ocr.process_pdf(str(self.pdf_path), str(local_out))
        self.assertEqual(ocr_res["total_pages"], 4)
        self.assertEqual(ocr_res["successful_pages"], 4)
        self.assertTrue((local_out / "extracted_text.txt").is_file())

        vector_database.save_vector_database(
            [{"page": 1, "text": "Local text p1."}],
            np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            local_out,
        )
        idx, chks = vector_database.load_vector_database(local_out)
        self.assertEqual(idx.ntotal, 1)

        with patch(
            "document_summarizer.generate_answer",
            return_value=("## 1. Document Title and Overview\nLocal synchronous summary output complete.", "Gemini"),
        ):
            sum_res = document_summarizer.summarize_document(
                local_out,
                pdf_path=self.pdf_path,
                batch_delay=0.0,
            )
        self.assertEqual(sum_res["status"], "completed")
        self.assertTrue((local_out / document_summarizer.SUMMARY_CACHE_FILENAME).is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
