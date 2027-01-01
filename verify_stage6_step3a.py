"""
Offline regression tests for Stage 6.3A: Atomic I/O Foundation and Cancellation Primitives.

Covers:
1. Successful atomic byte and text writes
2. Existing valid target preserved on temp write / fsync / replace failures
3. Temporary file cleanup after write failures
4. Destination path traversal, containment, and filename prefix rejections
5. Symlink, Windows junction, and pre-publication swap protections
6. Cancellation detected before work starts (threading.Event and callable)
7. Cancellation detected promptly during interruptible wait
8. Preserved synchronous behavior when no cancellation signal is provided
9. Existing synchronous document_manager call sites continue working in local and tenant modes
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import pymupdf as fitz

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import document_manager
from processing_cancellation import (
    ProcessingCancelledError,
    check_cancellation,
    is_cancellation_requested,
    wait_with_cancellation,
)


def _sample_pdf_bytes() -> bytes:
    doc = fitz.open()
    try:
        page = doc.new_page()
        page.insert_text((72, 72), "Stage 6.3A regression sample PDF.")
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


class Stage6Step3AFoundationTests(unittest.TestCase):
    """Offline tests for shared atomic writer and cooperative cancellation utilities."""

    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp(prefix="stage6_step3a_"))
        self.managed_dir = self.tmpdir / "managed"
        self.outside_dir = self.tmpdir / "outside"
        self.managed_dir.mkdir(parents=True, exist_ok=True)
        self.outside_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    # 1. Successful atomic byte and text writes
    def test_01_successful_atomic_writes(self) -> None:
        target = self.managed_dir / "sub" / "artifact.bin"
        txt_target = self.managed_dir / "sub" / "summary_cache.json"

        with patch("document_manager._fsync_directory", wraps=document_manager._fsync_directory) as mock_dir_fsync:
            written_bin = document_manager.atomic_write_bytes(
                target,
                b"hello-atomic-bytes",
                allowed_dir=self.managed_dir,
                require_prefix="artifact",
            )
            written_txt = document_manager.atomic_write_text(
                txt_target,
                '{"status": "ok"}',
                allowed_dir=self.managed_dir,
                require_prefix="summary_cache.json",
            )
            self.assertEqual(mock_dir_fsync.call_count, 2)

        self.assertEqual(written_bin.read_bytes(), b"hello-atomic-bytes")
        self.assertEqual(written_txt.read_text(encoding="utf-8"), '{"status": "ok"}')
        # Zero leftover temp files after clean publication
        leftovers = [p.name for p in (self.managed_dir / "sub").iterdir() if p.name.endswith(".tmp")]
        self.assertEqual(leftovers, [])

    # 2 & 3. Existing target preserved & temp file cleaned up on failure
    def test_02_existing_target_preserved_and_temp_cleaned_on_failure(self) -> None:
        target = self.managed_dir / "data.json"
        document_manager.atomic_write_bytes(
            target,
            b'{"version": 1}',
            allowed_dir=self.managed_dir,
        )

        # Failure during os.fsync before publication
        with (
            patch("document_manager.os.fsync", side_effect=OSError("disk I/O failure")),
            self.assertRaises(OSError),
        ):
            document_manager.atomic_write_bytes(
                target,
                b'{"version": 2}',
                allowed_dir=self.managed_dir,
            )

        self.assertEqual(target.read_bytes(), b'{"version": 1}')
        self.assertEqual([p.name for p in self.managed_dir.iterdir() if p.name.endswith(".tmp")], [])

        # Failure during os.replace leaves existing valid target untouched and cleans temp file
        with (
            patch("document_manager.os.replace", side_effect=PermissionError("locked")),
            self.assertRaises(PermissionError),
        ):
            document_manager.atomic_write_bytes(
                target,
                b'{"version": 3}',
                allowed_dir=self.managed_dir,
            )

        self.assertEqual(target.read_bytes(), b'{"version": 1}')
        self.assertEqual([p.name for p in self.managed_dir.iterdir() if p.name.endswith(".tmp")], [])

    # 4. Destination path traversal rejection & strict managed containment
    def test_03_destination_path_traversal_and_prefix_rejection(self) -> None:
        for bad_target in (
            self.outside_dir / "escape.txt",
            self.managed_dir / ".." / "outside" / "escape.txt",
            self.managed_dir,  # equal to allowed_dir, not strictly inside
            "",
            "evil\x00.txt",
        ):
            with self.assertRaises(document_manager.PDFValidationError):
                document_manager.atomic_write_bytes(
                    bad_target,
                    b"bad",
                    allowed_dir=self.managed_dir,
                )

        # Prefix mismatch rejected
        with self.assertRaises(document_manager.PDFValidationError):
            document_manager.atomic_write_bytes(
                self.managed_dir / "other.txt",
                b"bad",
                allowed_dir=self.managed_dir,
                require_prefix="expected_",
            )

        # Missing/empty allowed_dir rejected
        with self.assertRaises(document_manager.PDFValidationError):
            document_manager.atomic_write_bytes(
                self.managed_dir / "ok.txt",
                b"bad",
                allowed_dir="",
            )

    # 5. Symlink & junction protection (including pre-replace swap)
    def test_04_symlink_and_junction_protection(self) -> None:
        # 5a. Mocked junction/symlink on target or parent rejected before writing temp files
        target = self.managed_dir / "nested" / "safe.txt"
        (self.managed_dir / "nested").mkdir(parents=True, exist_ok=True)
        real_is_link = document_manager._is_link_or_junction

        with patch.object(
            document_manager,
            "_is_link_or_junction",
            side_effect=lambda p: (Path(p) == self.managed_dir / "nested") or real_is_link(p),
        ):
            with self.assertRaises(document_manager.PDFValidationError):
                document_manager.atomic_write_bytes(
                    target,
                    b"data",
                    allowed_dir=self.managed_dir,
                )
        self.assertFalse(target.exists())

        # 5b. Real OS symlink test when environment privileges permit symlink creation
        link_dir = self.managed_dir / "sym_dir"
        try:
            link_dir.symlink_to(self.outside_dir, target_is_directory=True)
            symlink_ok = True
        except OSError:
            symlink_ok = False

        if symlink_ok:
            try:
                with self.assertRaises(document_manager.PDFValidationError):
                    document_manager.atomic_write_bytes(
                        link_dir / "pwned.txt",
                        b"nope",
                        allowed_dir=self.managed_dir,
                    )
                self.assertFalse((self.outside_dir / "pwned.txt").exists())
            finally:
                link_dir.unlink(missing_ok=True)

        # 5c. TOCTOU swap right before os.replace aborts publication and cleans temp file
        valid_target = self.managed_dir / "toctou.txt"
        valid_target.write_bytes(b"original")
        real_resolve = document_manager.resolve_managed_path
        resolve_calls = {"n": 0}

        def _swap_on_second_resolve(raw_path, allowed_dir, **kwargs):
            resolve_calls["n"] += 1
            if resolve_calls["n"] >= 2:
                raise document_manager.PDFValidationError("Simulated parent link swap before replace.")
            return real_resolve(raw_path, allowed_dir, **kwargs)

        with (
            patch.object(document_manager, "resolve_managed_path", side_effect=_swap_on_second_resolve),
            patch("document_manager.os.replace") as mock_replace,
            self.assertRaises(document_manager.PDFValidationError),
        ):
            document_manager.atomic_write_bytes(
                valid_target,
                b"tampered",
                allowed_dir=self.managed_dir,
            )

        mock_replace.assert_not_called()
        self.assertEqual(valid_target.read_bytes(), b"original")
        self.assertEqual([p.name for p in self.managed_dir.iterdir() if p.name.endswith(".tmp")], [])

    # 6. Cancellation detected before work starts
    def test_05_cancellation_detected_before_work_starts(self) -> None:
        ev = threading.Event()
        self.assertFalse(is_cancellation_requested(ev))
        check_cancellation(ev)

        ev.set()
        self.assertTrue(is_cancellation_requested(ev))
        with self.assertRaises(ProcessingCancelledError):
            check_cancellation(ev, message="Cancelled via event")

        self.assertTrue(is_cancellation_requested(lambda: True))
        with self.assertRaises(ProcessingCancelledError):
            check_cancellation(lambda: True)

        with self.assertRaises(TypeError):
            is_cancellation_requested("invalid_signal")

    # 7. Cancellation detected promptly during interruptible wait
    def test_06_cancellation_interrupts_wait_promptly(self) -> None:
        # 7a. threading.Event interrupted by background timer well before full 5s wait
        ev = threading.Event()
        timer = threading.Timer(0.06, ev.set)
        t_start = time.monotonic()
        timer.start()
        try:
            with self.assertRaises(ProcessingCancelledError):
                wait_with_cancellation(5.0, ev)
        finally:
            timer.cancel()
        elapsed = time.monotonic() - t_start
        self.assertLess(elapsed, 1.0)

        # 7b. Callable signal interrupts wait promptly across poll slices
        flag = {"cancelled": False, "checks": 0}

        def _poll_cb() -> bool:
            flag["checks"] += 1
            if flag["checks"] >= 3:
                flag["cancelled"] = True
            return flag["cancelled"]

        t_cb_start = time.monotonic()
        with self.assertRaises(ProcessingCancelledError):
            wait_with_cancellation(3.0, _poll_cb, poll_interval=0.02)
        self.assertLess(time.monotonic() - t_cb_start, 1.0)

        # 7c. Non-cancelled short event wait completes normally
        ev_ok = threading.Event()
        wait_with_cancellation(0.02, ev_ok)

    # 8. No cancellation signal preserves existing synchronous behavior
    def test_07_no_cancellation_signal_preserves_sync_behavior(self) -> None:
        self.assertFalse(is_cancellation_requested(None))
        check_cancellation(None)
        with patch("processing_cancellation.time.sleep") as mock_sleep:
            wait_with_cancellation(0.0, None)
            mock_sleep.assert_not_called()
            wait_with_cancellation(1.25, None)
            mock_sleep.assert_called_once_with(1.25)

    # 9. Existing synchronous document_manager call sites continue working
    def test_08_existing_document_manager_call_sites_work(self) -> None:
        docs_dir = self.tmpdir / "documents"
        data_dir = self.tmpdir / "document_data"
        docs_dir.mkdir(parents=True, exist_ok=True)
        data_dir.mkdir(parents=True, exist_ok=True)
        pdf_bytes = _sample_pdf_bytes()

        def _fake_ocr(pdf_path: str, output_folder: str, progress_callback=None):
            out = Path(output_folder)
            out.mkdir(parents=True, exist_ok=True)
            txt = "==== PAGE 1 ====\nVerified local sync call site.\n"
            (out / "extracted_text.txt").write_text(txt, encoding="utf-8")
            (out / "extraction_report.txt").write_text("Total pages: 1\nFailed pages:\n", encoding="utf-8")
            return {"text": txt, "total_pages": 1, "successful_pages": 1, "failed_pages": []}

        def _fake_build_vdb(text: str, storage_dir: str):
            out = Path(storage_dir)
            (out / "index.faiss").write_bytes(b"FAKE_FAISS")
            (out / "chunks.json").write_text('[{"page": 1, "text": "x"}]', encoding="utf-8")
            return {"total_chunks": 1, "vector_dimensions": 384}

        with (
            patch.object(document_manager, "DOCUMENTS_FOLDER", docs_dir),
            patch.object(document_manager, "DOCUMENT_DATA_FOLDER", data_dir),
            patch("document_manager.process_pdf", side_effect=_fake_ocr),
            patch("document_manager.build_vector_database", side_effect=_fake_build_vdb),
        ):
            # Local mode process_document
            local_meta = document_manager.process_document(_FakeUpload("local.pdf", pdf_bytes))
            self.assertEqual(local_meta["status"], "completed")
            self.assertTrue(Path(local_meta["pdf_path"]).exists())
            self.assertTrue((Path(local_meta["storage_dir"]) / "metadata.json").exists())

            # Tenant mode process_document
            uid = uuid.uuid4()
            tenant_meta = document_manager.process_document(
                _FakeUpload("tenant.pdf", pdf_bytes),
                tenant_user_id=uid,
            )
            self.assertEqual(tenant_meta["status"], "completed")
            self.assertTrue(Path(tenant_meta["pdf_path"]).exists())
            self.assertTrue((Path(tenant_meta["storage_dir"]) / "metadata.json").exists())

    def test_09_save_uploaded_pdf_handles_long_filenames_in_deep_tenant_dir(self) -> None:
        deep_root = self.tmpdir / ("nested_" + "x" * 24)
        data_dir = deep_root / "document_data"
        data_dir.mkdir(parents=True, exist_ok=True)
        pdf_bytes = _sample_pdf_bytes()
        uid = uuid.uuid4()

        with (
            patch.object(document_manager, "DOCUMENT_DATA_FOLDER", data_dir),
            patch.object(document_manager, "DOCUMENTS_FOLDER", deep_root / "documents"),
        ):
            for fname in (
                "CH_01_Lexical_Analysis_&_Syntax_AnalysisNotesLexical_An (2).pdf",
                f"{'Very_Long_Academic_Document_Title_' * 5}end.pdf",
            ):
                saved = document_manager.save_uploaded_pdf(
                    _FakeUpload(fname, pdf_bytes),
                    tenant_user_id=uid,
                )
                saved_path = Path(saved["pdf_path"])
                self.assertTrue(saved_path.exists())
                self.assertEqual(saved["original_filename"], fname)
                self.assertTrue(saved_path.name.startswith(f"{saved['document_id']}_"))
                self.assertLessEqual(len(str(saved_path)), 245)

            # Failure during atomic_write_bytes must not leave an empty tenant doc directory
            fail_doc_id = uuid.uuid4()
            with (
                patch.object(document_manager, "atomic_write_bytes", side_effect=OSError("disk error")),
                self.assertRaises(OSError),
            ):
                document_manager.save_uploaded_pdf(
                    _FakeUpload("cleanup_on_fail.pdf", pdf_bytes),
                    tenant_user_id=uid,
                    document_id=fail_doc_id,
                )
            self.assertFalse(document_manager.get_tenant_document_dir(uid, fail_doc_id).exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
