"""
Phase 4: Universal PDF Regression Testing & End-to-End Quality Verification.

Exercises all 12 PDF genres/edge cases (Categories A-L), complete ingestion ->
selective extraction -> Phase 2 chunking -> real local 384-dim SentenceTransformer
embeddings -> FAISS indexing -> QA retrieval & prompt citations -> negative/tenant
isolation -> durable SQLite worker lifecycle, plus read-only analysis of the
workspace sample PDF (`sample_pdfs/pipeline_processing.pdf`).

External cloud services (`GEMINI_API_KEY` Vision API, LLM generation endpoints,
and live PostgreSQL `TEST_POSTGRES_URL`) are NOT mocked as live passes: Vision OCR
calls and LLM completions are patched locally with explicit test assertions while
embedding generation, FAISS vector search, PyMuPDF analysis, SQLAlchemy/Alembic
SQLite persistence, and tenant authorization execute for real.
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

import pymupdf as fitz
from alembic import command
from alembic.config import Config

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from auth.service import AuthenticatedUser  # noqa: E402
import db.config as db_config  # noqa: E402
import db.repositories as db_repos  # noqa: E402
import document_manager  # noqa: E402
import document_summarizer  # noqa: E402
import embedding_generator  # noqa: E402
import full_pdf_ocr  # noqa: E402
import qa_engine  # noqa: E402
import text_processor  # noqa: E402
import vector_database  # noqa: E402
from jobs.runner import WorkerConfig, run_once  # noqa: E402
import ui.services as ui_services  # noqa: E402
from ui.state import reset_user_session_state  # noqa: E402


_REAL_EMB_MODEL = None


def _get_shared_real_embeddings():
    global _REAL_EMB_MODEL
    if _REAL_EMB_MODEL is None:
        _REAL_EMB_MODEL = embedding_generator.get_embedding_model()
    return _REAL_EMB_MODEL


def _make_png_bytes(width: int = 320, height: int = 400, shade: int = 240) -> bytes:
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, width, height), False)
    pix.clear_with(shade)
    return pix.tobytes("png")


class _FakeUpload:
    def __init__(self, filename: str, payload: bytes):
        self.name = filename
        self.size = len(payload)
        self._payload = payload

    def getvalue(self) -> bytes:
        return self._payload

    def read(self) -> bytes:
        return self._payload


def _capture_llm_answer(prompt: str, *, fixed_answer: str = "") -> tuple[str, str]:
    text = fixed_answer or "Grounded answer citing retrieved [PDF Page] context."
    return text, "mock-llm"


class Phase4UniversalPDFSuiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.real_emb = _get_shared_real_embeddings()

    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp(prefix="phase4_univ_"))
        self.docs_dir = self.tmpdir / "documents"
        self.data_dir = self.tmpdir / "document_data"
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        vector_database.invalidate_vector_database_cache()

    def tearDown(self) -> None:
        vector_database.invalidate_vector_database_cache()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _ingest_pdf(
        self,
        filename: str,
        pdf_bytes: bytes,
        *,
        ocr_side_effect=None,
    ) -> dict:
        with (
            mock.patch.object(document_manager, "DOCUMENTS_FOLDER", self.docs_dir),
            mock.patch.object(document_manager, "DOCUMENT_DATA_FOLDER", self.data_dir),
            mock.patch("embedding_generator.get_embedding_model", return_value=self.real_emb),
            mock.patch("full_pdf_ocr.BATCH_DELAY", 0.0),
            mock.patch(
                "full_pdf_ocr.extract_page_with_gemini",
                side_effect=ocr_side_effect or AssertionError("Unexpected Vision OCR call on native PDF"),
            ),
        ):
            return document_manager.process_document(_FakeUpload(filename, pdf_bytes))

    def _ask_with_captured_prompt(self, question: str, storage_dir: str) -> tuple[dict, list[str]]:
        prompts: list[str] = []

        def _fake_gen(prompt: str):
            prompts.append(prompt)
            return "Grounded response based strictly on the retrieved PDF pages.", "mock-gemini"

        with (
            mock.patch("vector_database.get_embedding_model", return_value=self.real_emb),
            mock.patch("qa_engine.generate_answer", side_effect=_fake_gen),
        ):
            res = qa_engine.answer_question(question, storage_dir=storage_dir)
        return res, prompts

    # Category A: Normal Text PDF E2E
    def test_01_category_A_normal_text_pdf_end_to_end(self) -> None:
        doc = fitz.open()
        pages_src = [
            (
                "Onboarding Policy & Security Handbook\n\n"
                "All engineers complete mandatory security training within 14 days of start date. "
                "Production laptop disks require full AES-256 XTS encryption enabled via MDM before "
                "issuing developer VPN certificates."
            ),
            (
                "Incident Escalation SLA\n\n"
                "Severity-1 outages require an on-call commander acknowledgment within 10 minutes and "
                "external customer status updates every 30 minutes until resolution."
            ),
        ]
        for body in pages_src:
            p = doc.new_page()
            p.insert_textbox((50, 50, 540, 320), body, fontsize=11)
        pdf_bytes = doc.tobytes()
        doc.close()

        meta = self._ingest_pdf("normal_handbook.pdf", pdf_bytes)
        self.assertEqual(meta["status"], "completed")
        self.assertEqual(meta["native_pages"], 2)
        self.assertEqual(meta["ocr_pages"], 0)

        # Factual & semantic paraphrase retrieval (different wording: "response window for critical downtime")
        res, prompts = self._ask_with_captured_prompt(
            "How quickly must responders acknowledge critical production downtime?",
            meta["storage_dir"],
        )
        self.assertTrue(prompts)
        self.assertIn("10 minutes", prompts[0])
        self.assertIn("[PDF Page 2]", prompts[0])
        self.assertEqual(res["sources"][0]["page"], 2)
        # Non-math document avoids summation/math rules bias
        self.assertNotIn("Summation indices", prompts[0])

    # Category B: Long Academic PDF (25 pages) + Continuation & Outline
    def test_02_category_B_long_academic_pdf_continuation_and_outline(self) -> None:
        doc = fitz.open()
        for i in range(1, 26):
            p = doc.new_page()
            if i == 12:
                body = (
                    "Section 4.3 Distributed Consensus Proofs\n\n"
                    "We establish safety under asynchronous network partitions by proving quorum intersection "
                    "invariants across overlapping epoch configurations.\n"
                    "- Guarantee 1: At most one leader commits an entry at any given term index."
                )
            elif i == 13:
                body = (
                    "- Guarantee 2: Every committed log prefix persists across future view changes through "
                    "read-quorum witness verification.\n"
                    "This concludes the safety proof of Section 4.3."
                )
            elif i == 25:
                body = (
                    "Chapter 9 Epilogue & Future Work\n\n"
                    "Final experiments conclude that Byzantine-tolerant erasure coding reduces tail storage overhead "
                    "by 37% across wide-area archival deployments."
                )
            else:
                body = (
                    f"Chapter {1 + (i // 4)} Analysis Section {i}\n\n"
                    f"Academic evaluation on benchmark dataset B-{i} measures throughput scaling, queue waiting "
                    "distributions, and memory allocation behavior across synthetic workloads."
                )
            p.insert_textbox((50, 50, 540, 360), body, fontsize=11)
        pdf_bytes = doc.tobytes()
        doc.close()

        meta = self._ingest_pdf("long_academic_25p.pdf", pdf_bytes)
        self.assertEqual(meta["total_pages"], 25)
        self.assertEqual(meta["native_pages"], 25)

        # Generate a genuine Map-Reduce summary via document_summarizer covering early and trailing batches
        def _fake_map_reduce_llm(prompt: str, cancellation_signal=None):
            del cancellation_signal
            if "Chapter 9" in prompt or "25" in prompt:
                return "Batch covers Chapter 9 Byzantine erasure coding (-37% storage overhead).", "mock-llm"
            if "Section 4.3" in prompt:
                return "Batch covers Section 4.3 distributed consensus safety proofs.", "mock-llm"
            return "Batch covers introductory academic workloads and throughput benchmarks.", "mock-llm"

        with (
            mock.patch("document_summarizer.generate_answer", side_effect=_fake_map_reduce_llm),
            mock.patch("document_summarizer.DEFAULT_BATCH_DELAY_SECONDS", 0.0),
        ):
            document_summarizer.summarize_document(
                meta["storage_dir"],
                max_pages_per_batch=8,
            )

        doc_res, doc_prompts = self._ask_with_captured_prompt(
            "Give a complete chapter-wise overview of the entire PDF",
            meta["storage_dir"],
        )
        self.assertEqual(doc_res["retrieval_mode"], "document_wide")
        self.assertTrue(doc_res["used_cached_summary"])
        self.assertIn("Chapter 9 Byzantine erasure coding", doc_prompts[0])

        # Cross-page continuation on Page 12 -> 13
        foc_res, foc_prompts = self._ask_with_captured_prompt(
            "Explain Guarantee 1 and Guarantee 2 on page 12",
            meta["storage_dir"],
        )
        self.assertIn("[PDF Page 12]", foc_prompts[0])
        self.assertIn("[PDF Page 13]", foc_prompts[0])
        self.assertTrue({12, 13}.issubset({s["page"] for s in foc_res["sources"]}))

    # Category C: Scanned / Image-Only PDF
    def test_03_category_C_scanned_image_only_pdf(self) -> None:
        doc = fitz.open()
        png_bytes = _make_png_bytes(400, 520)
        for _ in range(3):
            p = doc.new_page()
            p.insert_image(fitz.Rect(40, 40, 550, 740), stream=png_bytes)
        pdf_bytes = doc.tobytes()
        doc.close()

        ocr_pages = []

        def _fake_vision(img, page_num, cancellation_signal=None):
            del img, cancellation_signal
            ocr_pages.append(page_num)
            return (
                f"PAGE NUMBER: {page_num}\n\n[PRINTED TEXT]\n"
                f"Scanned archival contract clause {page_num}: warranty coverage extends for {12 * page_num} months.\n\n"
                "[HANDWRITTEN CONTENT]\nNone\n"
            )

        meta = self._ingest_pdf("scanned_contract.pdf", pdf_bytes, ocr_side_effect=_fake_vision)
        self.assertEqual(ocr_pages, [1, 2, 3])
        self.assertEqual(meta["ocr_pages"], 3)
        self.assertEqual(meta["native_pages"], 0)

        res, prompts = self._ask_with_captured_prompt(
            "How many months is warranty coverage on clause 3?",
            meta["storage_dir"],
        )
        self.assertIn("36 months", prompts[0])
        self.assertNotIn("PAGE NUMBER:", prompts[0])
        self.assertEqual(res["sources"][0]["page"], 3)

    # Category D: Mixed Native & Scanned PDF
    def test_04_category_D_mixed_native_and_scanned_pdf(self) -> None:
        doc = fitz.open()
        png_bytes = _make_png_bytes(400, 500)
        p1 = doc.new_page()
        p1.insert_textbox(
            (50, 50, 540, 260),
            "Native Section 1: Annual environmental audit verified solar array output at 420 MWh across "
            "three manufacturing plants in Oregon.",
            fontsize=11,
        )
        p2 = doc.new_page()
        p2.insert_image(fitz.Rect(40, 40, 550, 720), stream=png_bytes)  # Scanned receipt
        doc.new_page()  # Page 3: blank divider page
        p4 = doc.new_page()
        p4.insert_textbox(
            (50, 50, 540, 260),
            "Native Section 4: Next fiscal cycle budget allocates $2.5M toward battery microgrid upgrades, "
            "redundant switchgear, and sub-metering instrumentation across all regional plants.",
            fontsize=11,
        )
        pdf_bytes = doc.tobytes()
        doc.close()

        ocr_calls = []

        def _scan_p2(img, page_num, cancellation_signal=None):
            del img, cancellation_signal
            ocr_calls.append(page_num)
            return "Scanned Appendix Certificate #8841 certifies zero hazardous coolant leaks on Page 2."

        meta = self._ingest_pdf("mixed_audit.pdf", pdf_bytes, ocr_side_effect=_scan_p2)
        self.assertEqual(ocr_calls, [2])
        self.assertEqual(meta["native_pages"], 2)
        self.assertEqual(meta["ocr_pages"], 1)
        self.assertEqual(meta["blank_pages"], 1)

        res, prompts = self._ask_with_captured_prompt(
            "Compare Certificate #8841 with solar array output and battery budget",
            meta["storage_dir"],
        )
        self.assertIn("Certificate #8841", prompts[0])
        self.assertIn("420 MWh", prompts[0])
        self.assertIn("$2.5M", prompts[0])
        self.assertTrue({1, 2, 4}.issubset({s["page"] for s in res["sources"]}))

    # Category E: Table-Heavy Financial PDF
    def test_05_category_E_table_heavy_financial_pdf(self) -> None:
        doc = fitz.open()
        p = doc.new_page()
        p.insert_textbox(
            (50, 35, 540, 85),
            "FY2026 Consolidated Quarterly Financial Performance Table across North America and EMEA segments:",
            fontsize=11,
        )
        x_cols = [50, 170, 290, 410, 530]
        y_rows = [100, 130, 160, 190, 220, 250]
        for x in x_cols:
            p.draw_line((x, y_rows[0]), (x, y_rows[-1]))
        for y in y_rows:
            p.draw_line((x_cols[0], y), (x_cols[-1], y))
        fin_rows = [
            ["Quarter", "Revenue", "EBITDA", "Margin"],
            ["Q1-2026", "$11.2M", "$2.4M", "21.4%"],
            ["Q2-2026", "$12.5M", "$2.9M", "23.2%"],
            ["Q3-2026", "$13.1M", "$3.1M", "23.7%"],
            ["Q4-2026", "$14.8M", "$3.9M", "26.4%"],
        ]
        for r_i, row in enumerate(fin_rows):
            for c_i, cell in enumerate(row):
                p.insert_text((x_cols[c_i] + 6, y_rows[r_i] + 20), cell, fontsize=10)
        pdf_bytes = doc.tobytes()
        doc.close()

        meta = self._ingest_pdf("financial_table.pdf", pdf_bytes)
        self.assertEqual(meta["native_pages"], 1)

        res, prompts = self._ask_with_captured_prompt(
            "What were Revenue, EBITDA, and Margin in Q4-2026?",
            meta["storage_dir"],
        )
        self.assertIn("| Quarter | Revenue | EBITDA | Margin |", prompts[0])
        self.assertIn("| Q4-2026 | $14.8M | $3.9M | 26.4% |", prompts[0])
        self.assertNotIn("Summation indices", prompts[0])

    # Category F: Technical Documentation with Code & Identifiers
    def test_06_category_F_technical_docs_code_and_identifiers(self) -> None:
        doc = fitz.open()
        for i in range(1, 7):
            p = doc.new_page()
            if i == 5:
                body = (
                    "Section 4.1 Replication CLI & Token Verification\n\n"
                    "Run `sync-worker --lease-seconds 90 --proto HTTP/2` after verifying artifact SHA-256 digests "
                    "for release v1.2.3. Internally, `getUserAuthToken` invokes `custom_shard_rebalancer_v2`."
                )
            else:
                body = (
                    f"Reference Architecture Chapter {i}: Describes stateless HTTP proxy routing, worker pool tuning, "
                    "backpressure thresholds, and rolling container deployment health probes."
                )
            p.insert_textbox((50, 50, 540, 300), body, fontsize=11)
        pdf_bytes = doc.tobytes()
        doc.close()

        meta = self._ingest_pdf("tech_manual.pdf", pdf_bytes)
        res, prompts = self._ask_with_captured_prompt(
            "In Section 4.1, which function calls custom_shard_rebalancer_v2 with --lease-seconds over HTTP/2 and v1.2.3?",
            meta["storage_dir"],
        )
        self.assertIn("getUserAuthToken", prompts[0])
        self.assertIn("SHA-256", prompts[0])
        self.assertEqual(res["sources"][0]["page"], 5)

    # Category G: Mathematical PDF
    def test_07_category_G_mathematical_pdf(self) -> None:
        doc = fitz.open()
        p = doc.new_page()
        p.insert_textbox(
            (50, 50, 540, 340),
            "Theorem 2 (Banach Fixed-Point Contraction)\n\n"
            "Let (X, d) be a non-empty complete metric space and T: X -> X satisfy d(T(x), T(y)) <= q * d(x, y) "
            "for constant 0 <= q < 1. Then T admits a unique fixed point x* with error bound:\n"
            "d(x_n, x*) <= q^n / (1 - q) * d(x_1, x_0).",
            fontsize=11,
        )
        pdf_bytes = doc.tobytes()
        doc.close()

        meta = self._ingest_pdf("math_theorem.pdf", pdf_bytes)
        res, prompts = self._ask_with_captured_prompt(
            "State the contraction condition q and error bound in Theorem 2",
            meta["storage_dir"],
        )
        self.assertEqual(meta["native_pages"], 1)
        self.assertIn("0 <= q < 1", prompts[0])
        # Math content activates math accuracy guard
        self.assertIn("Mathematical notation verification", prompts[0])

    # Category H: Multi-Column Academic Paper
    def test_08_category_H_multi_column_academic_paper(self) -> None:
        doc = fitz.open()
        p = doc.new_page()
        p.insert_textbox((50, 40, 540, 75), "Adaptive Vector Indexing in Edge Clusters", fontsize=13)
        p.insert_textbox(
            (50, 95, 270, 210),
            "1. Introduction (Left Column): Edge clusters face strict RAM caps when serving dense embeddings.",
            fontsize=10,
        )
        p.insert_textbox(
            (50, 225, 270, 340),
            "2. Architecture (Left Column): Hybrid postings shrink cold-tier memory usage by 62%.",
            fontsize=10,
        )
        p.insert_textbox(
            (320, 95, 540, 210),
            "3. Evaluation (Right Column): Latency dropped from 79ms to 15ms across 900-chunk benchmarks.",
            fontsize=10,
        )
        p.insert_textbox(
            (320, 225, 540, 340),
            "4. Conclusion (Right Column): Combining IDF postings with dense vectors improves rare recall.",
            fontsize=10,
        )
        p.insert_textbox((50, 740, 540, 770), "Proceedings Footer — Workshop on Applied RAG", fontsize=9)
        pdf_bytes = doc.tobytes()
        doc.close()

        meta = self._ingest_pdf("multi_col_paper.pdf", pdf_bytes)
        _, chunks = vector_database.load_vector_database(meta["storage_dir"])
        combined_text = "\n".join(c["text"] for c in chunks)
        self.assertLess(combined_text.index("2. Architecture (Left Column)"), combined_text.index("3. Evaluation (Right Column)"))
        self.assertLess(combined_text.index("4. Conclusion (Right Column)"), combined_text.index("Proceedings Footer"))

        res, prompts = self._ask_with_captured_prompt(
            "What latency improvement is reported in Evaluation?",
            meta["storage_dir"],
        )
        self.assertIn("79ms to 15ms", prompts[0])

    # Category I: PDFs Containing Diagrams & Charts
    def test_09_category_I_diagrams_and_charts_pdf(self) -> None:
        doc = fitz.open()
        p = doc.new_page()
        p.insert_textbox((50, 40, 540, 75), "Figure 1: Request Routing Flowchart", fontsize=11)
        p.insert_image(fitz.Rect(60, 90, 530, 560), stream=_make_png_bytes(470, 470, shade=220))
        pdf_bytes = doc.tobytes()
        doc.close()

        diagram_calls = []

        def _diagram_ocr(img, page_num, cancellation_signal=None):
            del img, cancellation_signal
            diagram_calls.append(page_num)
            return (
                "PAGE NUMBER: 1\n\n[TABLES & DIAGRAMS]\n"
                "Flowchart Path: Client -> API Gateway -> AuthService -> VectorWorker (P99 latency = 42ms)."
            )

        meta = self._ingest_pdf("architecture_diagram.pdf", pdf_bytes, ocr_side_effect=_diagram_ocr)
        self.assertEqual(diagram_calls, [1])
        self.assertEqual(meta["ocr_pages"], 1)

        res, prompts = self._ask_with_captured_prompt(
            "What is the Flowchart Path and P99 latency in Figure 1?",
            meta["storage_dir"],
        )
        self.assertIn("AuthService -> VectorWorker", prompts[0])
        self.assertIn("42ms", prompts[0])

    # Category J: PDFs with Repeated Headers & Footers
    def test_10_category_J_repeated_headers_and_footers(self) -> None:
        doc = fitz.open()
        for i in range(1, 9):
            p = doc.new_page()
            body = (
                "ACME CORPORATION CONFIDENTIAL INTERNAL OPERATIONS MANUAL\n\n"
                f"Page section {i}: Standard employee directory maintenance and office badge guidelines.\n"
                + (
                    "CRITICAL VAULT ROTATION PROTOCOL: Hardware HSM keys rotate every 90 days using dual custody.\n"
                    if i == 6
                    else "Routine facility access schedules remain active Monday through Friday.\n"
                )
                + "\nCopyright (C) ACME Internal Compliance — Do Not Distribute Externally"
            )
            p.insert_textbox((50, 50, 540, 340), body, fontsize=10)
        pdf_bytes = doc.tobytes()
        doc.close()

        meta = self._ingest_pdf("repeated_headers.pdf", pdf_bytes)
        res, prompts = self._ask_with_captured_prompt(
            "Explain the Hardware HSM key rotation protocol",
            meta["storage_dir"],
        )
        self.assertEqual(res["sources"][0]["page"], 6)
        self.assertIn("dual custody", prompts[0])

    # Category K: Inconsistent Printed Page Numbering & Physical Citation Distinction
    def test_11_category_K_inconsistent_printed_pages_and_mixed_ranges(self) -> None:
        doc = fitz.open()
        labels = ["Page i", "Page ii", "Page 1", "Page 2", "Page 3", "Page 4"]
        topics = [
            "Front-matter Title and Dedication overview for readers.",
            "Preface describing notation conventions and acknowledgments.",
            "Chapter 1 introduces cold-storage archival snapshots.",
            "Chapter 2 defines Zstandard delta compression ratios at 3.8x.",
            "Chapter 3 covers cross-region replication checkpoints.",
            "Chapter 4 summarizes verification audit trails.",
        ]
        for label, topic in zip(labels, topics):
            p = doc.new_page()
            body = (
                f"{label}\n\n"
                f"{topic} This page contains comprehensive technical background information for operators.\n\n"
                f"- {label.replace('Page ', '')} -"
            )
            p.insert_textbox((50, 50, 540, 320), body, fontsize=11)
        pdf_bytes = doc.tobytes()
        doc.close()

        meta = self._ingest_pdf("roman_frontmatter.pdf", pdf_bytes)
        _, stored_chunks = vector_database.load_vector_database(meta["storage_dir"])
        p4_chunks = [c for c in stored_chunks if c["page"] == 4]
        self.assertTrue(p4_chunks)
        self.assertEqual(p4_chunks[0].get("printed_page"), "2")

        # Asking about physical page 4 retrieves Chapter 2 (printed Page 2) & preserves distinction note
        res_p4, prompts_p4 = self._ask_with_captured_prompt(
            "What is on physical page 4 and how does printed page numbering compare?",
            meta["storage_dir"],
        )
        self.assertIn("[PDF Page 4]", prompts_p4[0])
        self.assertIn("Zstandard delta compression ratios at 3.8x", prompts_p4[0])
        self.assertIn("physical 1-based PDF pages", prompts_p4[0])
        self.assertEqual(res_p4["sources"][0]["page"], 4)

        # Mixed valid + out-of-range page request (`pp. 4-99`) notifies about non-existent pages while answering page 4
        _, mixed_prompts = self._ask_with_captured_prompt(
            "Summarize pp. 4 and 99",
            meta["storage_dir"],
        )
        self.assertIn("Out-of-range requested page(s)", mixed_prompts[0])
        self.assertIn("99", mixed_prompts[0])

    # Category L + Negative / Security / Worker Recovery Integration (Real SQLite + Alembic)
    def test_12_category_L_invalid_pdfs_tenant_isolation_and_worker_recovery(self) -> None:
        # 1. Empty, corrupted, and encrypted PDFs fail cleanly
        with (
            mock.patch.object(document_manager, "DOCUMENTS_FOLDER", self.docs_dir),
            mock.patch.object(document_manager, "DOCUMENT_DATA_FOLDER", self.data_dir),
        ):
            with self.assertRaises(document_manager.PDFValidationError):
                document_manager.process_document(_FakeUpload("empty.pdf", b""))
            with self.assertRaises(document_manager.PDFValidationError):
                document_manager.process_document(_FakeUpload("corrupt.pdf", b"NOT_A_PDF_BYTES"))

        enc_pdf = self.tmpdir / "encrypted.pdf"
        edoc = fitz.open()
        ep = edoc.new_page()
        ep.insert_textbox((50, 50, 400, 200), "Protected confidential text.", fontsize=11)
        edoc.save(str(enc_pdf), encryption=fitz.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="secret")
        edoc.close()
        enc_bytes = enc_pdf.read_bytes()
        with (
            mock.patch.object(document_manager, "DOCUMENTS_FOLDER", self.docs_dir),
            mock.patch.object(document_manager, "DOCUMENT_DATA_FOLDER", self.data_dir),
            self.assertRaises(document_manager.PDFValidationError),
        ):
            document_manager.process_document(_FakeUpload("encrypted.pdf", enc_bytes))

        # 2. Full Durable SQLite Worker + Multi-Tenant Isolation + Failure Recovery + Deletion
        db_file = self.tmpdir / "phase4_queue.sqlite"
        db_url = f"sqlite:///{db_file.as_posix()}"
        alembic_cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
        alembic_cfg.set_main_option("script_location", str(PROJECT_ROOT / "migrations"))
        alembic_cfg.set_main_option("sqlalchemy.url", db_url)
        with mock.patch.dict(os.environ, {"DATABASE_URL": db_url}, clear=False):
            db_config.reset_db_engine()
            command.upgrade(alembic_cfg, "head")
            db_config.reset_db_engine()

        with mock.patch.dict(
            os.environ,
            {"APP_STORAGE_MODE": "postgres", "DATABASE_URL": db_url},
            clear=False,
        ):
            with db_config.get_db_session() as session:
                alice = db_repos.get_or_provision_oidc_user(
                    session,
                    auth_provider="auth0",
                    external_subject="auth0|alice_p4",
                    email="alice.p4@example.com",
                    full_name="Alice P4",
                    email_verified=True,
                )
                bob = db_repos.get_or_provision_oidc_user(
                    session,
                    auth_provider="auth0",
                    external_subject="auth0|bob_p4",
                    email="bob.p4@example.com",
                    full_name="Bob P4",
                    email_verified=True,
                )
                alice_id, bob_id = alice.id, bob.id

        alice_user = AuthenticatedUser(
            id=alice_id,
            email="alice.p4@example.com",
            full_name="Alice P4",
            role="user",
            plan_tier="free",
            is_active=True,
            email_verified=True,
            auth_provider="auth0",
            external_subject="auth0|alice_p4",
        )
        bob_user = AuthenticatedUser(
            id=bob_id,
            email="bob.p4@example.com",
            full_name="Bob P4",
            role="user",
            plan_tier="free",
            is_active=True,
            email_verified=True,
            auth_provider="auth0",
            external_subject="auth0|bob_p4",
        )
        active_user = {"id": alice_id}

        # Valid 2-page mixed PDF: page 1 native text, page 2 scanned (fails attempt 1, succeeds attempt 2)
        pdoc = fitz.open()
        pp1 = pdoc.new_page()
        pp1.insert_textbox(
            (50, 50, 540, 250),
            "Alice Confidential Spec: Satellite telemetry key ROTATE_ALPHA_77 is strictly restricted to cleared "
            "flight operators and audited weekly under security policy compliance controls.",
            fontsize=11,
        )
        pp2 = pdoc.new_page()
        pp2.insert_image(fitz.Rect(40, 40, 540, 720), stream=_make_png_bytes(380, 480))
        alice_pdf_bytes = pdoc.tobytes()
        pdoc.close()

        env_patch = mock.patch.dict(
            os.environ,
            {"APP_STORAGE_MODE": "postgres", "DATABASE_URL": db_url},
            clear=False,
        )
        auth_patch = mock.patch(
            "auth.service.require_authenticated_user",
            side_effect=lambda: alice_user if active_user["id"] == alice_id else bob_user,
        )
        roots_patch = (
            mock.patch.object(document_manager, "DOCUMENTS_FOLDER", self.docs_dir),
            mock.patch.object(document_manager, "DOCUMENT_DATA_FOLDER", self.data_dir),
        )

        ocr_attempt = {"n": 0}

        def _worker_ocr(img, page_num, cancellation_signal=None):
            del img, cancellation_signal
            ocr_attempt["n"] += 1
            if ocr_attempt["n"] == 1:
                raise RuntimeError("503 transient outage on page 2")
            return "Scanned page 2 confirms backup link BETA_99 operational."

        try:
            with env_patch, auth_patch, roots_patch[0], roots_patch[1]:
                sub = ui_services.submit_pdf_for_background_processing(
                    _FakeUpload("alice_secret.pdf", alice_pdf_bytes)
                )
                doc_id = sub["document"]["document_id"]
                job_id = sub["job"]["job_id"]

                cfg = WorkerConfig(
                    worker_id="w-phase4",
                    lease_seconds=30,
                    heartbeat_interval_seconds=5.0,
                    database_url=db_url,
                )

                # Attempt 1 fails transiently on page 2 -> retry_scheduled (partial result NOT marked completed)
                with (
                    mock.patch("full_pdf_ocr.extract_page_with_gemini", side_effect=_worker_ocr),
                    mock.patch("full_pdf_ocr.BATCH_DELAY", 0.0),
                    mock.patch("embedding_generator.get_embedding_model", return_value=self.real_emb),
                ):
                    outcome1 = run_once(cfg, reclaim=False)
                self.assertEqual(outcome1, "retry_scheduled")

                # Make retry immediately eligible and resume: page 1 native checkpoint reused, only page 2 OCR runs
                with db_config.get_db_session(db_url) as session:
                    job_row = session.get(db_repos.ProcessingJob, uuid.UUID(job_id))
                    job_row.next_run_at = db_repos.utc_now()
                with (
                    mock.patch("full_pdf_ocr.extract_page_with_gemini", side_effect=_worker_ocr),
                    mock.patch("full_pdf_ocr.BATCH_DELAY", 0.0),
                    mock.patch("embedding_generator.get_embedding_model", return_value=self.real_emb),
                ):
                    outcome2 = run_once(cfg, reclaim=False)
                self.assertEqual(outcome2, "completed")
                self.assertEqual(ocr_attempt["n"], 2)

                # Out-of-range page request returns explicit non-existence without calling LLM
                alice_docs = ui_services.fetch_all_documents()
                self.assertEqual(len(alice_docs), 1)
                storage_dir = alice_docs[0]["storage_dir"]
                with mock.patch("qa_engine.generate_answer") as mock_llm:
                    oor = qa_engine.answer_question("What is on page 99?", storage_dir=storage_dir)
                    mock_llm.assert_not_called()
                self.assertEqual(oor["sources"], [])
                self.assertIn("do not exist", oor["answer"].lower())

                # Bob cannot see, query, or delete Alice's document (cross-tenant + wrong-document-ID isolation)
                active_user["id"] = bob_id
                self.assertEqual(ui_services.fetch_all_documents(), [])
                with db_config.get_db_session(db_url) as session:
                    self.assertIsNone(
                        db_repos.get_document_for_user(session, uuid.UUID(doc_id), bob_id)
                    )
                    self.assertIsNone(
                        db_repos.get_document_for_user(session, uuid.uuid4(), alice_id)
                    )
                with self.assertRaises(db_repos.OwnershipViolationError):
                    ui_services.ask_document_question(
                        "Tell me ROTATE_ALPHA_77",
                        storage_dir=storage_dir,
                        document_id=doc_id,
                    )
                with self.assertRaises(db_repos.OwnershipViolationError):
                    ui_services.remove_document(doc_id)

                # Wrong nonexistent document ID fails ownership/not-found check in service layer
                active_user["id"] = alice_id
                with self.assertRaises(db_repos.OwnershipViolationError):
                    ui_services.ask_document_question(
                        "Tell me ROTATE_ALPHA_77",
                        storage_dir=storage_dir,
                        document_id=str(uuid.uuid4()),
                    )

                # Alice deletes document -> files removed & index unavailable
                ui_services.remove_document(doc_id)
                self.assertFalse(Path(storage_dir).exists())
                with self.assertRaises(FileNotFoundError):
                    vector_database.load_vector_database(storage_dir)
        finally:
            reset_user_session_state()
            db_config.reset_db_engine()

    # Read-Only Verification of Real Workspace PDF (`sample_pdfs/pipeline_processing.pdf`)
    def test_13_real_workspace_pdf_selective_classification_and_chunking(self) -> None:
        sample_pdf = PROJECT_ROOT / "sample_pdfs" / "pipeline_processing.pdf"
        self.assertTrue(sample_pdf.exists(), "Workspace sample PDF missing")

        doc = fitz.open(str(sample_pdf))
        try:
            self.assertEqual(len(doc), 21)
            classifications = {}
            assembled_parts = []
            for idx in range(len(doc)):
                p_num = idx + 1
                analysis = full_pdf_ocr.analyze_pdf_page(doc.load_page(idx), page_number=p_num)
                cls_name = analysis["classification"]
                classifications[cls_name] = classifications.get(cls_name, 0) + 1
                # Feed non-empty native text or clean placeholder for visual pages
                page_body = analysis["native_text"] or "[Scanned/Visual page pending Vision OCR]"
                assembled_parts.append(
                    f"\n\n{'=' * 60}\nPAGE {p_num}\n{'=' * 60}\n\n{page_body}"
                )
        finally:
            doc.close()

        # Verify page analysis runs cleanly across all 21 pages & produces structured chunks
        chunks = text_processor.create_chunks("\n".join(assembled_parts))
        self.assertGreater(len(chunks), 0)
        self.assertTrue(all(1 <= c["page"] <= 21 for c in chunks))
        self.assertTrue(all("chunk_index" in c and "content_type" in c for c in chunks))


if __name__ == "__main__":
    unittest.main(verbosity=2)
