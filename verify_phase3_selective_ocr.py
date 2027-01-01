import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pymupdf as fitz

import document_manager
import full_pdf_ocr
import qa_engine
import text_processor


def _make_png_bytes(width: int = 240, height: int = 180) -> bytes:
    """Create a minimal valid PNG image via PyMuPDF Pixmap (no external PIL required)."""
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, width, height), False)
    pix.clear_with(245)
    return pix.tobytes("png")


class Phase3SelectiveOCRTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp(prefix="phase3_ocr_"))
        self.out_dir = self.tmpdir / "ocr_out"
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_01_normal_text_pdf_skips_gemini_vision(self) -> None:
        pdf_path = self.tmpdir / "native_business_report.pdf"
        doc = fitz.open()
        try:
            for i in range(1, 4):
                p = doc.new_page()
                body = (
                    f"Quarterly Operating Report — Section {i}\n"
                    f"Total recurring revenue in Region {i} grew 18.4% year-over-year to $4.{i}M "
                    "while customer churn stayed below 2.1%. Operational SLA compliance reached 99.95% "
                    "across all regional clusters without any unscheduled maintenance downtime."
                )
                p.insert_textbox((50, 50, 540, 300), body, fontsize=11)
            doc.save(str(pdf_path))
        finally:
            doc.close()

        with (
            mock.patch("full_pdf_ocr.extract_page_with_gemini") as mock_gem,
            mock.patch("full_pdf_ocr.BATCH_DELAY", 0.0),
        ):
            res = full_pdf_ocr.process_pdf(str(pdf_path), str(self.out_dir))

        mock_gem.assert_not_called()
        self.assertEqual(res["total_pages"], 3)
        self.assertEqual(res["successful_pages"], 3)
        self.assertEqual(res["native_pages"], 3)
        self.assertEqual(res["ocr_pages"], 0)
        self.assertEqual(res["blank_pages"], [])
        self.assertEqual(res["failed_pages"], [])
        self.assertFalse(res["has_unresolved_failed_pages"])
        self.assertIn("Total recurring revenue in Region 2 grew 18.4%", res["text"])

        report = Path(res["report_path"]).read_text(encoding="utf-8")
        self.assertIn("Native text pages: 3", report)
        self.assertIn("Vision OCR pages: 0", report)

    def test_02_scanned_image_only_pdf_triggers_domain_neutral_gemini_vision(self) -> None:
        pdf_path = self.tmpdir / "scanned_report.pdf"
        png_bytes = _make_png_bytes(400, 500)
        doc = fitz.open()
        try:
            for _ in range(2):
                p = doc.new_page()
                p.insert_image(fitz.Rect(40, 40, 550, 740), stream=png_bytes)
            doc.save(str(pdf_path))
        finally:
            doc.close()

        captured_prompts: list[str] = []

        class _FakeModels:
            def generate_content(self, *, model, contents):
                captured_prompts.append(str(contents[0]))
                idx = len(captured_prompts)
                return mock.Mock(
                    text=(
                        f"PAGE NUMBER: {idx}\n\n"
                        "[PRINTED TEXT]\n"
                        f"Scanned financial summary page {idx} showing revenue $1.{idx}M.\n\n"
                        "[HANDWRITTEN CONTENT]\nNone\n"
                    )
                )

        fake_client = mock.Mock(models=_FakeModels())
        with (
            mock.patch("full_pdf_ocr.get_gemini_client", return_value=fake_client),
            mock.patch("full_pdf_ocr.BATCH_DELAY", 0.0),
        ):
            res = full_pdf_ocr.process_pdf(str(pdf_path), str(self.out_dir))

        self.assertEqual(res["total_pages"], 2)
        self.assertEqual(res["successful_pages"], 2)
        self.assertEqual(res["native_pages"], 0)
        self.assertEqual(res["ocr_pages"], 2)
        self.assertEqual(len(captured_prompts), 2)
        # Domain-neutral prompt check (not lecture-biased, covers business/financial/tables/diagrams/math)
        prompt_low = captured_prompts[0].lower()
        self.assertNotIn("technical lecture", prompt_low)
        for keyword in ("financial", "academic", "table", "multi-column", "diagram", "latex"):
            self.assertIn(keyword, prompt_low, f"Vision prompt missing domain coverage keyword: {keyword}")

    def test_03_mixed_text_scanned_and_corrupted_pdf(self) -> None:
        pdf_path = self.tmpdir / "mixed_document.pdf"
        png_bytes = _make_png_bytes(380, 480)
        doc = fitz.open()
        try:
            # Page 1: rich native text
            p1 = doc.new_page()
            p1.insert_textbox(
                (50, 50, 540, 300),
                "Page 1 Executive Summary: System architecture employs microservice gateway authentication, "
                "TLS 1.3 transport encryption, and automated rolling upgrades across three availability zones.",
                fontsize=11,
            )
            # Page 2: scanned image only
            p2 = doc.new_page()
            p2.insert_image(fitz.Rect(40, 40, 540, 720), stream=png_bytes)
            # Page 3: corrupted / cid-garbled native text
            p3 = doc.new_page()
            p3.insert_textbox(
                (50, 50, 540, 300),
                "\ufffd\ufffd (cid:412) (cid:88) \ufffd\ufffd\ufffd bad glyph stream \ufffd\ufffd",
                fontsize=11,
            )
            # Page 4: rich native text
            p4 = doc.new_page()
            p4.insert_textbox(
                (50, 50, 540, 300),
                "Page 4 Appendix: Disaster recovery objectives define RPO <= 5 minutes and RTO <= 15 minutes, "
                "validated quarterly through automated chaos failover drills across primary regions.",
                fontsize=11,
            )
            doc.save(str(pdf_path))
        finally:
            doc.close()

        ocr_pages_called: list[int] = []

        def _selective_ocr(img, page_num, cancellation_signal=None):
            del img, cancellation_signal
            ocr_pages_called.append(page_num)
            return f"Vision OCR recovered page {page_num} content accurately."

        with (
            mock.patch("full_pdf_ocr.extract_page_with_gemini", side_effect=_selective_ocr),
            mock.patch("full_pdf_ocr.BATCH_DELAY", 0.0),
        ):
            res = full_pdf_ocr.process_pdf(str(pdf_path), str(self.out_dir))

        # Only scanned page 2 and corrupted page 3 invoke Vision OCR
        self.assertEqual(ocr_pages_called, [2, 3])
        self.assertEqual(res["total_pages"], 4)
        self.assertEqual(res["successful_pages"], 4)
        self.assertEqual(res["native_pages"], 2)
        self.assertEqual(res["ocr_pages"], 2)
        self.assertEqual(res["failed_pages"], [])

        # Canonical page ordering preserved without duplicate extraction
        extracted_pages = text_processor.extract_pages(res["text"])
        self.assertEqual([p["page"] for p in extracted_pages], [1, 2, 3, 4])
        self.assertEqual(res["text"].count("Page 1 Executive Summary"), 1)

    def test_04_blank_and_decorative_pages_not_failed_and_not_indexed(self) -> None:
        pdf_path = self.tmpdir / "with_blanks.pdf"
        doc = fitz.open()
        try:
            p1 = doc.new_page()
            p1.insert_textbox(
                (50, 50, 540, 260),
                "Page 1 Native Content: Compliance policies require multi-factor authentication and quarterly "
                "access reviews across all production environments and administrative consoles.",
                fontsize=11,
            )
            # Page 2: completely blank
            doc.new_page()
            # Page 3: decorative page rule only (tiny thin line, no text or meaningful visual diagram)
            p3 = doc.new_page()
            p3.draw_line((50, 400), (540, 400))
            # Page 4: native text
            p4 = doc.new_page()
            p4.insert_textbox(
                (50, 50, 540, 260),
                "Page 4 Final Recommendations: Consolidate audit logs in immutable object storage with 365-day "
                "retention and automated anomaly alerting thresholds.",
                fontsize=11,
            )
            doc.save(str(pdf_path))
        finally:
            doc.close()

        with mock.patch("full_pdf_ocr.extract_page_with_gemini") as mock_gem:
            res = full_pdf_ocr.process_pdf(str(pdf_path), str(self.out_dir))

        mock_gem.assert_not_called()
        self.assertEqual(res["blank_pages"], [2, 3])
        self.assertEqual(res["successful_pages"], 2)
        self.assertEqual(res["failed_pages"], [])
        self.assertFalse(res["has_unresolved_failed_pages"])

        pages = text_processor.extract_pages(res["text"])
        self.assertEqual([p["page"] for p in pages], [1, 4])

        # All-blank PDF must raise PDFValidationError cleanly in document_manager
        all_blank_pdf = self.tmpdir / "all_blank.pdf"
        bdoc = fitz.open()
        try:
            bdoc.new_page()
            bdoc.new_page()
            bdoc.save(str(all_blank_pdf))
        finally:
            bdoc.close()

        all_blank_bytes = all_blank_pdf.read_bytes()

        class _FakeUpload:
            name = "all_blank.pdf"
            size = len(all_blank_bytes)

            def getvalue(self):
                return all_blank_bytes

            def read(self):
                return all_blank_bytes

        with (
            mock.patch.object(document_manager, "DOCUMENTS_FOLDER", self.tmpdir / "docs"),
            mock.patch.object(document_manager, "DOCUMENT_DATA_FOLDER", self.tmpdir / "doc_data"),
            self.assertRaises(document_manager.PDFValidationError),
        ):
            document_manager.process_document(_FakeUpload())

    def test_05_partial_ocr_failure_preserved_and_distinguished_from_blank(self) -> None:
        pdf_path = self.tmpdir / "partial_fail.pdf"
        png_bytes = _make_png_bytes(380, 480)
        doc = fitz.open()
        try:
            p1 = doc.new_page()
            p1.insert_textbox(
                (50, 50, 540, 260),
                "Page 1 Native Intro: Inventory valuation follows weighted-average costing rules verified monthly "
                "against warehouse cycle count reconciliations across regional depots.",
                fontsize=11,
            )
            doc.new_page()  # Page 2: blank
            p3 = doc.new_page()
            p3.insert_image(fitz.Rect(40, 40, 540, 720), stream=png_bytes)  # Page 3: scanned, will fail OCR
            p4 = doc.new_page()
            p4.insert_image(fitz.Rect(40, 40, 540, 720), stream=png_bytes)  # Page 4: scanned, will succeed
            doc.save(str(pdf_path))
        finally:
            doc.close()

        def _fail_page3(img, page_num, cancellation_signal=None):
            del img, cancellation_signal
            if page_num == 3:
                raise RuntimeError("503 Vision API unavailable")
            return f"Page {page_num} OCR output."

        with (
            mock.patch("full_pdf_ocr.extract_page_with_gemini", side_effect=_fail_page3),
            mock.patch("full_pdf_ocr.BATCH_DELAY", 0.0),
        ):
            res = full_pdf_ocr.process_pdf(str(pdf_path), str(self.out_dir))

        self.assertEqual(res["blank_pages"], [2])
        self.assertEqual(res["successful_pages"], 2)  # pages 1 and 4
        self.assertEqual(len(res["failed_pages"]), 1)
        self.assertEqual(res["failed_pages"][0][0], 3)
        self.assertTrue(res["has_unresolved_failed_pages"])
        self.assertEqual(text_processor.extract_failed_pages(res["text"]).keys(), {3})

        # Verify document_manager does NOT mark a partially failed PDF as status="completed"
        pdf_bytes = pdf_path.read_bytes()

        class _Upload:
            name = "partial_fail.pdf"
            size = len(pdf_bytes)

            def getvalue(self):
                return pdf_bytes

            def read(self):
                return pdf_bytes

        class _Emb:
            def encode(self, texts, convert_to_numpy=True, **kwargs):
                return np.ones((len(texts), 8), dtype=np.float32)

        with (
            mock.patch.object(document_manager, "DOCUMENTS_FOLDER", self.tmpdir / "docs2"),
            mock.patch.object(document_manager, "DOCUMENT_DATA_FOLDER", self.tmpdir / "doc_data2"),
            mock.patch("full_pdf_ocr.extract_page_with_gemini", side_effect=_fail_page3),
            mock.patch("full_pdf_ocr.BATCH_DELAY", 0.0),
            mock.patch("embedding_generator.get_embedding_model", return_value=_Emb()),
        ):
            meta = document_manager.process_document(_Upload())

        self.assertEqual(meta["status"], "partial_extraction")
        self.assertTrue(meta["has_unresolved_failed_pages"])
        self.assertEqual(meta["failed_pages"], 1)
        self.assertEqual(meta["blank_pages"], 1)

    def test_06_gemini_vision_timeout_and_retry_behavior(self) -> None:
        attempts = {"count": 0}

        class _RetryModels:
            def generate_content(self, *, model, contents):
                attempts["count"] += 1
                if attempts["count"] <= 2:
                    raise TimeoutError("Request timed out waiting for Vision model")
                return mock.Mock(text="PAGE NUMBER: 1\n\n[PRINTED TEXT]\nRecovered after timeout retry.")

        with (
            mock.patch("full_pdf_ocr.get_gemini_client", return_value=mock.Mock(models=_RetryModels())),
            mock.patch("ai_provider.wait_with_cancellation"),
        ):
            text = full_pdf_ocr.extract_page_with_gemini(b"fake-png", page_number=1)

        self.assertEqual(attempts["count"], 3)
        self.assertIn("Recovered after timeout retry.", text)

    def test_07_math_pdf_and_conditional_qa_prompt_bias_removal(self) -> None:
        pdf_path = self.tmpdir / "math_notes.pdf"
        doc = fitz.open()
        try:
            p = doc.new_page()
            p.insert_textbox(
                (50, 50, 540, 320),
                "Theorem 1 (Geometric Series Convergence): For any real ratio |r| < 1, the infinite series "
                "converges to a / (1 - r) where s_n = sum_{k=0}^{n} a*r^k denotes the finite partial sum.",
                fontsize=11,
            )
            doc.save(str(pdf_path))
        finally:
            doc.close()

        with mock.patch("full_pdf_ocr.extract_page_with_gemini") as mock_gem:
            res = full_pdf_ocr.process_pdf(str(pdf_path), str(self.out_dir))
        mock_gem.assert_not_called()
        self.assertEqual(res["native_pages"], 1)

        # Focused prompt: Math question triggers math accuracy rules
        math_prompt = qa_engine._build_focused_prompt(
            "Explain the convergence condition of the geometric series theorem",
            "[PDF Page 1]\nTheorem 1: Geometric series converges when |r| < 1.",
        )
        self.assertIn("Summation indices", math_prompt)

        # Focused prompt: Non-math business question does NOT force math/summation/worked-example bias
        biz_prompt = qa_engine._build_focused_prompt(
            "What was Q3 recurring revenue and churn in Region 1?",
            "[PDF Page 1]\nTotal recurring revenue grew 18.4% to $4.1M while customer churn stayed at 2.1%.",
        )
        self.assertNotIn("Summation indices", biz_prompt)
        self.assertNotIn("geometric series", biz_prompt)
        self.assertIn("do not invent unrequested worked examples", biz_prompt)
        self.assertIn("[PDF Page N]", biz_prompt)

        # Explicit example request on non-math/math query preserves external-vs-PDF labeling
        ex_prompt = qa_engine._build_focused_prompt(
            "Explain SLA compliance with an example",
            "[PDF Page 1]\nSLA compliance reached 99.95%.",
        )
        self.assertIn("External / Illustrative Example (not stated in the PDF)", ex_prompt)

        # Document-wide prompt also avoids math bias on Series A business document
        doc_prompt = qa_engine._build_document_wide_prompt(
            "Summarize the Series A investor update and approval matrix",
            {"final_summary": "Overview of Series A funding metrics and Product Risk Matrix governance."},
            [],
            "1..5 covered",
        )
        self.assertNotIn("Summation indices", doc_prompt)
        self.assertIn("Key Concepts, Findings, and Definitions", doc_prompt)

    def test_08_table_heavy_native_pdf_preserves_markdown_tables(self) -> None:
        pdf_path = self.tmpdir / "table_heavy.pdf"
        doc = fitz.open()
        try:
            p = doc.new_page()
            p.insert_textbox(
                (50, 40, 540, 95),
                "Quarterly Regional Metrics Summary: This table lists all active regional clusters and latency budgets.",
                fontsize=11,
            )
            # Draw bordered 3-column x 3-row table
            x_cols = [50, 210, 360, 510]
            y_rows = [110, 140, 170, 200]
            for x in x_cols:
                p.draw_line((x, y_rows[0]), (x, y_rows[-1]))
            for y in y_rows:
                p.draw_line((x_cols[0], y), (x_cols[-1], y))

            rows_data = [
                ["Region", "Latency", "Status"],
                ["us-east", "12ms", "Healthy"],
                ["eu-west", "18ms", "Healthy"],
            ]
            for r_idx, row in enumerate(rows_data):
                for c_idx, val in enumerate(row):
                    p.insert_text((x_cols[c_idx] + 8, y_rows[r_idx] + 20), val, fontsize=10)
            doc.save(str(pdf_path))
        finally:
            doc.close()

        with mock.patch("full_pdf_ocr.extract_page_with_gemini") as mock_gem:
            res = full_pdf_ocr.process_pdf(str(pdf_path), str(self.out_dir))

        mock_gem.assert_not_called()
        self.assertEqual(res["native_pages"], 1)
        self.assertIn("| Region | Latency | Status |", res["text"])
        self.assertIn("| --- | --- | --- |", res["text"])
        self.assertIn("| us-east | 12ms | Healthy |", res["text"])
        self.assertIn("| eu-west | 18ms | Healthy |", res["text"])

        chunks = text_processor.create_chunks(res["text"])
        self.assertTrue(any(c["content_type"] in ("table", "mixed") for c in chunks))

    def test_09_multi_column_pdf_reads_left_column_before_right_column(self) -> None:
        pdf_path = self.tmpdir / "two_column.pdf"
        doc = fitz.open()
        try:
            p = doc.new_page()
            # Full-width title banner
            p.insert_textbox((50, 40, 540, 80), "Multi-Column Research Paper Title", fontsize=14)
            # Left column (x=50..270) across 3 vertical blocks
            p.insert_textbox((50, 100, 270, 180), "LEFT_ONE discusses initial system assumptions cleanly.", fontsize=10)
            p.insert_textbox((50, 195, 270, 275), "LEFT_TWO details tokenization and indexing benchmarks.", fontsize=10)
            p.insert_textbox((50, 290, 270, 370), "LEFT_THREE concludes the left column methodology.", fontsize=10)
            # Right column (x=320..540) overlapping vertically with left column
            p.insert_textbox((320, 100, 540, 180), "RIGHT_ONE opens the evaluation experiments section.", fontsize=10)
            p.insert_textbox((320, 195, 540, 275), "RIGHT_TWO reports precision and recall tables accurately.", fontsize=10)
            p.insert_textbox((320, 290, 540, 370), "RIGHT_THREE summarizes future engineering directions.", fontsize=10)
            # Full-width footer
            p.insert_textbox((50, 740, 540, 770), "BOTTOM_FOOTER acknowledgment note", fontsize=9)
            doc.save(str(pdf_path))
        finally:
            doc.close()

        res = full_pdf_ocr.process_pdf(str(pdf_path), str(self.out_dir))
        txt = res["text"]
        self.assertEqual(res["ocr_pages"], 0)
        order = [
            txt.index("Multi-Column Research Paper Title"),
            txt.index("LEFT_ONE"),
            txt.index("LEFT_TWO"),
            txt.index("LEFT_THREE"),
            txt.index("RIGHT_ONE"),
            txt.index("RIGHT_TWO"),
            txt.index("RIGHT_THREE"),
            txt.index("BOTTOM_FOOTER"),
        ]
        self.assertEqual(order, sorted(order), f"Multi-column text interleaved: {order}")

    def test_10_checkpoint_resume_preserves_native_blank_and_completed_pages(self) -> None:
        pdf_path = self.tmpdir / "resume_mixed.pdf"
        png_bytes = _make_png_bytes(380, 480)
        doc = fitz.open()
        try:
            p1 = doc.new_page()
            p1.insert_textbox(
                (50, 50, 540, 260),
                "Page 1 Native Architecture: Distributed consensus guarantees strong linearizability across "
                "replicated metadata stores using quorum heartbeats and durable write-ahead logs.",
                fontsize=11,
            )
            doc.new_page()  # Page 2: blank
            p3 = doc.new_page()
            p3.insert_image(fitz.Rect(40, 40, 540, 720), stream=png_bytes)  # Page 3: fails first, passes second
            p4 = doc.new_page()
            p4.insert_image(fitz.Rect(40, 40, 540, 720), stream=png_bytes)  # Page 4: passes first
            doc.save(str(pdf_path))
        finally:
            doc.close()

        calls: list[int] = []
        fail_p3 = {"flag": True}

        def _flaky_ocr(img, page_num, cancellation_signal=None):
            del img, cancellation_signal
            calls.append(page_num)
            if page_num == 3 and fail_p3["flag"]:
                raise RuntimeError("503 temporary glitch")
            return f"Scanned OCR body for page {page_num}."

        with (
            mock.patch("full_pdf_ocr.extract_page_with_gemini", side_effect=_flaky_ocr),
            mock.patch("full_pdf_ocr.BATCH_DELAY", 0.0),
        ):
            r1 = full_pdf_ocr.process_pdf(str(pdf_path), str(self.out_dir), document_id="mix1")

        self.assertEqual(calls, [3, 4])
        self.assertEqual(r1["blank_pages"], [2])
        self.assertEqual(r1["successful_pages"], 2)  # pages 1 + 4
        self.assertEqual([fp[0] for fp in r1["failed_pages"]], [3])

        # Verify checkpoint stores extraction_method metadata cleanly
        ckpt = json.loads((self.out_dir / full_pdf_ocr.OCR_CHECKPOINT_FILENAME).read_text(encoding="utf-8"))
        self.assertEqual(ckpt["pages"]["1"]["extraction_method"], "native_pymupdf")
        self.assertEqual(ckpt["pages"]["2"]["status"], "blank")
        self.assertEqual(ckpt["pages"]["3"]["status"], "failed")
        self.assertEqual(ckpt["pages"]["4"]["extraction_method"], "gemini_vision")

        # Second run retries ONLY failed page 3 (reuses page 1 native, page 2 blank, page 4 completed)
        calls.clear()
        fail_p3["flag"] = False
        with (
            mock.patch("full_pdf_ocr.extract_page_with_gemini", side_effect=_flaky_ocr),
            mock.patch("full_pdf_ocr.BATCH_DELAY", 0.0),
        ):
            r2 = full_pdf_ocr.process_pdf(str(pdf_path), str(self.out_dir), document_id="mix1")

        self.assertEqual(calls, [3])
        self.assertEqual(r2["successful_pages"], 3)
        self.assertEqual(r2["native_pages"], 1)
        self.assertEqual(r2["ocr_pages"], 2)
        self.assertEqual(r2["blank_pages"], [2])
        self.assertEqual(r2["failed_pages"], [])

    def test_11_physical_page_numbering_accuracy_across_mixed_pages(self) -> None:
        pdf_path = self.tmpdir / "ten_page_mixed.pdf"
        png_bytes = _make_png_bytes(380, 480)
        doc = fitz.open()
        try:
            for i in range(1, 11):
                p = doc.new_page()
                if i == 4:
                    # Page 4 intentionally left blank
                    continue
                if i == 7:
                    # Page 7 scanned image only
                    p.insert_image(fitz.Rect(40, 40, 540, 720), stream=png_bytes)
                    continue
                p.insert_textbox(
                    (50, 50, 540, 260),
                    f"Physical Page {i} Specification: Section {i}.1 describes service endpoint /api/v1/node-{i} "
                    "and operational telemetry thresholds with deterministic physical page alignment.",
                    fontsize=11,
                )
            doc.save(str(pdf_path))
        finally:
            doc.close()

        ocr_calls: list[int] = []

        def _scan_p7(img, page_num, cancellation_signal=None):
            del img, cancellation_signal
            ocr_calls.append(page_num)
            return f"Scanned diagram caption uniquely on physical page {page_num}."

        with (
            mock.patch("full_pdf_ocr.extract_page_with_gemini", side_effect=_scan_p7),
            mock.patch("full_pdf_ocr.BATCH_DELAY", 0.0),
        ):
            res = full_pdf_ocr.process_pdf(str(pdf_path), str(self.out_dir))

        self.assertEqual(ocr_calls, [7])
        self.assertEqual(res["total_pages"], 10)
        self.assertEqual(res["native_pages"], 8)
        self.assertEqual(res["ocr_pages"], 1)
        self.assertEqual(res["blank_pages"], [4])

        chunks = text_processor.create_chunks(res["text"])
        pages_in_chunks = {c["page"]: c["text"] for c in chunks}
        self.assertNotIn(4, pages_in_chunks)
        for p_num in (1, 2, 3, 5, 6, 8, 9, 10):
            self.assertIn(f"Physical Page {p_num} Specification", pages_in_chunks[p_num])
        self.assertIn("Scanned diagram caption uniquely on physical page 7", pages_in_chunks[7])


if __name__ == "__main__":
    unittest.main(verbosity=2)
