"""
Offline regression test suite for Stage 6.3B: Resumable OCR Processing with Durable Page Checkpoints.

Covers all 17 required verification cases with mocked Gemini OCR calls (zero network/API usage):
1.  First run processes all pages and creates checkpoint
2.  Second run reuses completed pages without Gemini calls
3.  Failed page is retried on the next run
4.  Successful pages are not repeated when another page fails
5.  PDF fingerprint mismatch invalidates old checkpoint
6.  Page count mismatch invalidates checkpoint
7.  DPI / model / schema mismatch invalidates checkpoint
8.  Malformed checkpoint JSON / structure is handled safely
9.  Checkpoint writes are atomic (preserving valid prior checkpoint on write failure)
10. Cancellation before processing prevents Gemini calls
11. Cancellation during batch delay interrupts promptly
12. Cancellation does not create a failed-page record
13. Cancellation preserves the uploaded PDF and checkpoint without writing final outputs
14. Final output preserves page order (1..N)
15. Final report contains filename only and omits full absolute host PDF path
16. Existing synchronous callers remain compatible
17. Progress callback fires consistently for both resumed and newly processed pages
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
from pathlib import Path
from unittest.mock import patch

import pymupdf as fitz

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import document_manager
import full_pdf_ocr
from processing_cancellation import ProcessingCancelledError


def _make_pdf(path: Path, page_texts: list[str]) -> Path:
    doc = fitz.open()
    try:
        for txt in page_texts:
            page = doc.new_page()
            page.insert_text((72, 72), txt)
        doc.save(str(path))
    finally:
        doc.close()
    return path


class Stage6Step3BResumableOCRTests(unittest.TestCase):
    """Offline tests for durable page checkpoints and cancellation in full_pdf_ocr.py."""

    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp(prefix="stage6_step3b_"))
        self.pdf_path = _make_pdf(
            self.tmpdir / "lecture_notes.pdf",
            [f"Lecture content page {i}" for i in range(1, 5)],
        )
        self.out_dir = self.tmpdir / "ocr_out"
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    # 1, 2, 14, 15, 16, 17: First run -> checkpoint -> full resume -> order, report, progress, sync compat
    def test_01_first_run_resume_order_report_progress_and_sync_compat(self) -> None:
        called_pages: list[int] = []
        progress_run1: list[tuple[int, int, str]] = []
        progress_run2: list[tuple[int, int, str]] = []

        def _mock_gemini(image_bytes: bytes, page_number: int, cancellation_signal=None) -> str:
            del image_bytes, cancellation_signal
            called_pages.append(page_number)
            return f"[PRINTED TEXT]\nExtracted body for page {page_number}."

        with (
            patch.object(full_pdf_ocr, "BATCH_SIZE", 2),
            patch.object(full_pdf_ocr, "BATCH_DELAY", 0.01),
            patch("full_pdf_ocr.extract_page_with_gemini", side_effect=_mock_gemini),
        ):
            # Sync positional invocation (existing caller contract)
            res1 = full_pdf_ocr.process_pdf(
                str(self.pdf_path),
                str(self.out_dir),
                lambda cur, tot, msg: progress_run1.append((cur, tot, msg)),
            )

            self.assertEqual(called_pages, [1, 2, 3, 4])
            self.assertEqual(res1["total_pages"], 4)
            self.assertEqual(res1["successful_pages"], 4)
            self.assertEqual(res1["failed_pages"], [])
            self.assertFalse(res1["has_unresolved_failed_pages"])
            self.assertEqual([p[0] for p in progress_run1], [1, 2, 3, 4])

            ckpt_file = self.out_dir / full_pdf_ocr.OCR_CHECKPOINT_FILENAME
            self.assertTrue(ckpt_file.exists())
            ckpt_data = json.loads(ckpt_file.read_text(encoding="utf-8"))
            self.assertEqual(ckpt_data["version"], 1)
            self.assertEqual(ckpt_data["total_pages"], 4)
            self.assertEqual(ckpt_data["dpi"], full_pdf_ocr.DPI)
            self.assertEqual(ckpt_data["model"], full_pdf_ocr.MODEL_NAME)
            self.assertNotIn(str(self.tmpdir), json.dumps(ckpt_data))

            # Page order in final text
            idx1 = res1["text"].index("PAGE 1")
            idx2 = res1["text"].index("PAGE 2")
            idx3 = res1["text"].index("PAGE 3")
            idx4 = res1["text"].index("PAGE 4")
            self.assertTrue(idx1 < idx2 < idx3 < idx4)

            # Report includes stats/model/DPI and omits full absolute host path
            report_text = Path(res1["report_path"]).read_text(encoding="utf-8")
            self.assertIn("PDF file: lecture_notes.pdf", report_text)
            self.assertIn(f"OCR model: {full_pdf_ocr.MODEL_NAME}", report_text)
            self.assertIn(f"DPI: {full_pdf_ocr.DPI}", report_text)
            self.assertNotIn(str(self.tmpdir), report_text)

            # Second run reuses all 4 completed pages with ZERO Gemini calls
            called_pages.clear()
            res2 = full_pdf_ocr.process_pdf(
                str(self.pdf_path),
                output_folder=str(self.out_dir),
                progress_callback=lambda cur, tot, msg: progress_run2.append((cur, tot, msg)),
            )
            self.assertEqual(called_pages, [])
            self.assertEqual(res2["successful_pages"], 4)
            self.assertEqual([p[0] for p in progress_run2], [1, 2, 3, 4])

    # 3 & 4: Failed page retried without repeating successful pages
    def test_02_failed_page_retried_without_repeating_completed_pages(self) -> None:
        calls: list[int] = []
        should_fail_p2 = {"flag": True}

        def _flaky_gemini(image_bytes: bytes, page_number: int, cancellation_signal=None) -> str:
            del image_bytes, cancellation_signal
            calls.append(page_number)
            if page_number == 2 and should_fail_p2["flag"]:
                raise RuntimeError("503 Service Unavailable ?key=AIzaFakeSecretKey1234567890")
            return f"Clean text page {page_number}."

        with (
            patch.object(full_pdf_ocr, "BATCH_SIZE", 2),
            patch.object(full_pdf_ocr, "BATCH_DELAY", 0),
            patch("full_pdf_ocr.extract_page_with_gemini", side_effect=_flaky_gemini),
        ):
            res1 = full_pdf_ocr.process_pdf(
                str(self.pdf_path),
                str(self.out_dir),
                document_id="doc_retry_1",
            )
            self.assertEqual(calls, [1, 2, 3, 4])
            self.assertEqual(res1["successful_pages"], 3)
            self.assertEqual(len(res1["failed_pages"]), 1)
            self.assertEqual(res1["failed_pages"][0][0], 2)
            self.assertTrue(res1["has_unresolved_failed_pages"])
            self.assertNotIn("AIzaFakeSecretKey1234567890", res1["failed_pages"][0][1])

            # Retry run: page 2 succeeds; pages 1, 3, 4 are NOT sent to Gemini again
            calls.clear()
            should_fail_p2["flag"] = False
            res2 = full_pdf_ocr.process_pdf(
                str(self.pdf_path),
                str(self.out_dir),
                document_id="doc_retry_1",
            )
            self.assertEqual(calls, [2])
            self.assertEqual(res2["successful_pages"], 4)
            self.assertEqual(res2["failed_pages"], [])
            self.assertFalse(res2["has_unresolved_failed_pages"])

    # 5, 6, 7, 8: Invalidation on PDF hash, page count, DPI/model/schema & malformed JSON
    def test_03_checkpoint_validation_and_malformed_handling(self) -> None:
        calls: list[int] = []

        def _ok_gemini(image_bytes: bytes, page_number: int, cancellation_signal=None) -> str:
            del image_bytes, cancellation_signal
            calls.append(page_number)
            return f"Text page {page_number}"

        with (
            patch.object(full_pdf_ocr, "BATCH_DELAY", 0),
            patch("full_pdf_ocr.extract_page_with_gemini", side_effect=_ok_gemini),
        ):
            full_pdf_ocr.process_pdf(str(self.pdf_path), str(self.out_dir), document_id="docA")
            ckpt_path = self.out_dir / full_pdf_ocr.OCR_CHECKPOINT_FILENAME

            # 5. PDF fingerprint mismatch (different PDF content, same page count)
            modified_pdf = _make_pdf(
                self.tmpdir / "modified_same_pages.pdf",
                [f"Updated lecture content {i}" for i in range(1, 5)],
            )
            calls.clear()
            full_pdf_ocr.process_pdf(str(modified_pdf), str(self.out_dir), document_id="docA")
            self.assertEqual(calls, [1, 2, 3, 4])

            # 6. Page count mismatch (5-page PDF vs 4-page checkpoint)
            five_page_pdf = _make_pdf(
                self.tmpdir / "five_pages.pdf",
                [f"Five page doc {i}" for i in range(1, 6)],
            )
            calls.clear()
            full_pdf_ocr.process_pdf(str(five_page_pdf), str(self.out_dir), document_id="docA")
            self.assertEqual(calls, [1, 2, 3, 4, 5])

            # 7a. DPI mismatch
            calls.clear()
            with patch.object(full_pdf_ocr, "DPI", 300):
                full_pdf_ocr.process_pdf(str(five_page_pdf), str(self.out_dir), document_id="docA")
            self.assertEqual(calls, [1, 2, 3, 4, 5])

            # 7b. Model mismatch
            calls.clear()
            with patch.object(full_pdf_ocr, "MODEL_NAME", "gemini-other-model"):
                full_pdf_ocr.process_pdf(str(five_page_pdf), str(self.out_dir), document_id="docA")
            self.assertEqual(calls, [1, 2, 3, 4, 5])

            # 7c. Schema version mismatch
            bad_ver = json.loads(ckpt_path.read_text(encoding="utf-8"))
            bad_ver["version"] = 99
            ckpt_path.write_text(json.dumps(bad_ver), encoding="utf-8")
            calls.clear()
            full_pdf_ocr.process_pdf(str(five_page_pdf), str(self.out_dir), document_id="docA")
            self.assertEqual(calls, [1, 2, 3, 4, 5])

            # 8. Malformed JSON quarantined cleanly and rebuilt safely
            ckpt_path.write_text("{corrupt-json", encoding="utf-8")
            calls.clear()
            full_pdf_ocr.process_pdf(str(five_page_pdf), str(self.out_dir), document_id="docA")
            self.assertEqual(calls, [1, 2, 3, 4, 5])
            quarantined = list(self.out_dir.glob("ocr_checkpoint.invalid.*.json"))
            self.assertGreaterEqual(len(quarantined), 1)

    # 9: Atomic checkpoint writes preserve valid previous checkpoint on write error
    def test_04_checkpoint_writes_are_atomic(self) -> None:
        calls: list[int] = []

        def _ok_gemini(image_bytes: bytes, page_number: int, cancellation_signal=None) -> str:
            del image_bytes, cancellation_signal
            calls.append(page_number)
            return f"Page {page_number} extracted."

        # First finish 2 pages via cancellation after page 2 so checkpoint has pages 1 and 2
        ev = threading.Event()

        def _cancel_after_two(image_bytes: bytes, page_number: int, cancellation_signal=None) -> str:
            txt = _ok_gemini(image_bytes, page_number, cancellation_signal)
            if page_number == 2:
                ev.set()
            return txt

        with (
            patch.object(full_pdf_ocr, "BATCH_SIZE", 4),
            patch("full_pdf_ocr.extract_page_with_gemini", side_effect=_cancel_after_two),
            self.assertRaises(ProcessingCancelledError),
        ):
            full_pdf_ocr.process_pdf(
                str(self.pdf_path),
                str(self.out_dir),
                cancellation_signal=ev,
            )

        ckpt_path = self.out_dir / full_pdf_ocr.OCR_CHECKPOINT_FILENAME
        saved_before = ckpt_path.read_text(encoding="utf-8")
        self.assertEqual(set(json.loads(saved_before)["pages"].keys()), {"1", "2"})

        # Simulate failure during os.replace while saving page 3 -> prior checkpoint stays intact
        with (
            patch.object(full_pdf_ocr, "BATCH_SIZE", 4),
            patch("full_pdf_ocr.extract_page_with_gemini", side_effect=_ok_gemini),
            patch("document_manager.os.replace", side_effect=OSError("disk error during replace")),
            self.assertRaises(OSError),
        ):
            full_pdf_ocr.process_pdf(str(self.pdf_path), str(self.out_dir))

        self.assertEqual(ckpt_path.read_text(encoding="utf-8"), saved_before)
        self.assertEqual([p.name for p in self.out_dir.iterdir() if p.name.endswith(".tmp")], [])

    # 10, 11, 12, 13: Cancellation before start, during batch delay, no failed record, preserves PDF & checkpoint
    def test_05_cancellation_behavior_and_preservation(self) -> None:
        calls: list[int] = []

        # 10. Pre-cancelled signal prevents any Gemini calls
        pre_ev = threading.Event()
        pre_ev.set()
        with (
            patch("full_pdf_ocr.extract_page_with_gemini") as mock_gem,
            self.assertRaises(ProcessingCancelledError),
        ):
            full_pdf_ocr.process_pdf(
                str(self.pdf_path),
                str(self.out_dir),
                cancellation_signal=pre_ev,
            )
        mock_gem.assert_not_called()

        # 11, 12, 13. Cancel during inter-batch delay after batch 1 (pages 1-2)
        delay_ev = threading.Event()
        active_timers: list[threading.Timer] = []

        def _batch1_gemini(image_bytes: bytes, page_number: int, cancellation_signal=None) -> str:
            del image_bytes, cancellation_signal
            calls.append(page_number)
            if page_number == 2:
                t = threading.Timer(0.05, delay_ev.set)
                active_timers.append(t)
                t.start()
            return f"Batch1 text page {page_number}."

        t_start = time.monotonic()
        with (
            patch.object(full_pdf_ocr, "BATCH_SIZE", 2),
            patch.object(full_pdf_ocr, "BATCH_DELAY", 5.0),
            patch("full_pdf_ocr.extract_page_with_gemini", side_effect=_batch1_gemini),
        ):
            try:
                with self.assertRaises(ProcessingCancelledError):
                    full_pdf_ocr.process_pdf(
                        str(self.pdf_path),
                        str(self.out_dir),
                        cancellation_signal=delay_ev,
                    )
            finally:
                for t in active_timers:
                    t.cancel()

        elapsed = time.monotonic() - t_start
        self.assertLess(elapsed, 2.0)
        self.assertEqual(calls, [1, 2])

        # Uploaded PDF and checkpoint are preserved; no final extracted_text/report written; no failed record
        self.assertTrue(self.pdf_path.exists())
        self.assertFalse((self.out_dir / "extracted_text.txt").exists())
        self.assertFalse((self.out_dir / "extraction_report.txt").exists())

        ckpt_data = json.loads(
            (self.out_dir / full_pdf_ocr.OCR_CHECKPOINT_FILENAME).read_text(encoding="utf-8")
        )
        self.assertEqual(set(ckpt_data["pages"].keys()), {"1", "2"})
        for p_rec in ckpt_data["pages"].values():
            self.assertEqual(p_rec["status"], "completed")

        # Subsequent resume finishes pages 3-4 only without repeating 1-2
        calls.clear()
        resumed = None
        with (
            patch.object(full_pdf_ocr, "BATCH_SIZE", 2),
            patch.object(full_pdf_ocr, "BATCH_DELAY", 0),
            patch("full_pdf_ocr.extract_page_with_gemini", side_effect=_batch1_gemini),
        ):
            resumed = full_pdf_ocr.process_pdf(str(self.pdf_path), str(self.out_dir))
        self.assertEqual(calls, [3, 4])
        self.assertEqual(resumed["successful_pages"], 4)
        self.assertTrue((self.out_dir / "extracted_text.txt").exists())
        self.assertTrue((self.out_dir / "extraction_report.txt").exists())

    # Test A: Successful OCR followed by single-shot checkpoint write failure
    def test_06_successful_ocr_checkpoint_write_failure_propagates(self) -> None:
        gemini_calls: list[int] = []
        save_calls: list[dict[int, dict]] = []

        def _ok_gemini(image_bytes: bytes, page_number: int, cancellation_signal=None) -> str:
            del image_bytes, cancellation_signal
            gemini_calls.append(page_number)
            return f"Valid OCR text for page {page_number}."

        orig_save = full_pdf_ocr._save_ocr_checkpoint

        def _fail_once_save(*args, **kwargs):
            pages_snapshot = {
                k: dict(v) for k, v in kwargs["pages_by_num"].items()
            }
            save_calls.append(pages_snapshot)
            if len(save_calls) == 1:
                raise OSError("simulated transient disk failure")
            return orig_save(*args, **kwargs)

        with (
            patch.object(full_pdf_ocr, "BATCH_SIZE", 4),
            patch("full_pdf_ocr.extract_page_with_gemini", side_effect=_ok_gemini),
            patch("full_pdf_ocr._save_ocr_checkpoint", side_effect=_fail_once_save),
            self.assertRaises(OSError),
        ):
            full_pdf_ocr.process_pdf(str(self.pdf_path), str(self.out_dir))

        # Only page 1 attempted; save called ONCE (never retried inside OCR except as failed-page)
        self.assertEqual(gemini_calls, [1])
        self.assertEqual(len(save_calls), 1)
        self.assertEqual(save_calls[0][1]["status"], "completed")
        self.assertFalse((self.out_dir / full_pdf_ocr.OCR_CHECKPOINT_FILENAME).exists())
        self.assertFalse((self.out_dir / "extracted_text.txt").exists())
        self.assertFalse((self.out_dir / "extraction_report.txt").exists())

    # Test B: Existing valid checkpoint preserved and resumed cleanly after write failure
    def test_07_existing_checkpoint_preserved_and_resumed_after_write_failure(self) -> None:
        gemini_calls: list[int] = []
        ev = threading.Event()

        def _gemini_cancel_after_two(
            image_bytes: bytes, page_number: int, cancellation_signal=None
        ) -> str:
            del image_bytes, cancellation_signal
            gemini_calls.append(page_number)
            if page_number == 2:
                ev.set()
            return f"Extracted page {page_number}."

        with (
            patch.object(full_pdf_ocr, "BATCH_SIZE", 4),
            patch("full_pdf_ocr.extract_page_with_gemini", side_effect=_gemini_cancel_after_two),
            self.assertRaises(ProcessingCancelledError),
        ):
            full_pdf_ocr.process_pdf(
                str(self.pdf_path),
                str(self.out_dir),
                cancellation_signal=ev,
            )

        ckpt_path = self.out_dir / full_pdf_ocr.OCR_CHECKPOINT_FILENAME
        saved_before = ckpt_path.read_text(encoding="utf-8")
        self.assertEqual(set(json.loads(saved_before)["pages"].keys()), {"1", "2"})

        gemini_calls.clear()
        save_statuses: list[str] = []

        def _ok_gemini(image_bytes: bytes, page_number: int, cancellation_signal=None) -> str:
            del image_bytes, cancellation_signal
            gemini_calls.append(page_number)
            return f"Extracted page {page_number}."

        orig_save = full_pdf_ocr._save_ocr_checkpoint

        def _fail_first_save_only(*args, **kwargs):
            p3 = kwargs["pages_by_num"].get(3, {})
            save_statuses.append(str(p3.get("status")))
            if len(save_statuses) == 1:
                raise PermissionError("simulated atomic replace failure")
            return orig_save(*args, **kwargs)

        with (
            patch.object(full_pdf_ocr, "BATCH_SIZE", 4),
            patch("full_pdf_ocr.extract_page_with_gemini", side_effect=_ok_gemini),
            patch("full_pdf_ocr._save_ocr_checkpoint", side_effect=_fail_first_save_only),
            self.assertRaises(PermissionError),
        ):
            full_pdf_ocr.process_pdf(str(self.pdf_path), str(self.out_dir))

        # Page 3 was extracted; single write attempt was completed; no false failed save was issued
        self.assertEqual(gemini_calls, [3])
        self.assertEqual(save_statuses, ["completed"])
        self.assertEqual(ckpt_path.read_text(encoding="utf-8"), saved_before)
        self.assertFalse((self.out_dir / "extracted_text.txt").exists())
        self.assertFalse((self.out_dir / "extraction_report.txt").exists())

        # Subsequent run resumes from persisted checkpoint (reuses 1..2, processes 3..4)
        gemini_calls.clear()
        with (
            patch.object(full_pdf_ocr, "BATCH_SIZE", 4),
            patch.object(full_pdf_ocr, "BATCH_DELAY", 0),
            patch("full_pdf_ocr.extract_page_with_gemini", side_effect=_ok_gemini),
        ):
            resumed = full_pdf_ocr.process_pdf(str(self.pdf_path), str(self.out_dir))

        self.assertEqual(gemini_calls, [3, 4])
        self.assertEqual(resumed["successful_pages"], 4)
        self.assertEqual(resumed["failed_pages"], [])
        self.assertFalse(resumed["has_unresolved_failed_pages"])

    # Test C: Genuine OCR failure still creates sanitized failed record & preserves reusable pages
    def test_08_genuine_ocr_failure_records_sanitized_error_and_preserves_successes(self) -> None:
        gemini_calls: list[int] = []

        def _fail_page2_only(
            image_bytes: bytes, page_number: int, cancellation_signal=None
        ) -> str:
            del image_bytes, cancellation_signal
            gemini_calls.append(page_number)
            if page_number == 2:
                raise RuntimeError("503 Unavailable Bearer secret-token ?key=AIzaFakeKey123")
            return f"Genuine OCR text page {page_number}."

        with (
            patch.object(full_pdf_ocr, "BATCH_SIZE", 2),
            patch.object(full_pdf_ocr, "BATCH_DELAY", 0),
            patch("full_pdf_ocr.extract_page_with_gemini", side_effect=_fail_page2_only),
        ):
            first = full_pdf_ocr.process_pdf(str(self.pdf_path), str(self.out_dir))

        self.assertEqual(gemini_calls, [1, 2, 3, 4])
        self.assertEqual(first["successful_pages"], 3)
        self.assertEqual(len(first["failed_pages"]), 1)
        self.assertTrue(first["has_unresolved_failed_pages"])

        ckpt = json.loads(
            (self.out_dir / full_pdf_ocr.OCR_CHECKPOINT_FILENAME).read_text(encoding="utf-8")
        )
        self.assertEqual(ckpt["pages"]["1"]["status"], "completed")
        self.assertEqual(ckpt["pages"]["2"]["status"], "failed")
        self.assertNotIn("secret-token", ckpt["pages"]["2"]["error"])
        self.assertNotIn("AIzaFakeKey123", ckpt["pages"]["2"]["error"])
        self.assertEqual(ckpt["pages"]["3"]["status"], "completed")
        self.assertEqual(ckpt["pages"]["4"]["status"], "completed")

        # Next run reuses pages 1, 3, 4 and retries only page 2
        gemini_calls.clear()

        def _all_ok(image_bytes: bytes, page_number: int, cancellation_signal=None) -> str:
            del image_bytes, cancellation_signal
            gemini_calls.append(page_number)
            return f"Recovered OCR text page {page_number}."

        with (
            patch.object(full_pdf_ocr, "BATCH_SIZE", 2),
            patch.object(full_pdf_ocr, "BATCH_DELAY", 0),
            patch("full_pdf_ocr.extract_page_with_gemini", side_effect=_all_ok),
        ):
            second = full_pdf_ocr.process_pdf(str(self.pdf_path), str(self.out_dir))

        self.assertEqual(gemini_calls, [2])
        self.assertEqual(second["successful_pages"], 4)
        self.assertFalse(second["has_unresolved_failed_pages"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
