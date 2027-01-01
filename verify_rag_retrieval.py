"""
Regression suite for RAG Retrieval Accuracy, Hybrid Semantic+Lexical Scoring,
Multi-Entity Concept Extraction, Cross-Page Continuation Bridging, and Tenant Isolation.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest import mock

import numpy as np
from alembic import command
from alembic.config import Config
from sqlalchemy.orm import Session

from auth.service import AuthenticatedUser
import db.config as db_config
import db.repositories as db_repos
import document_manager
import qa_engine
import ui.services as ui_services
import vector_database


def _build_realistic_multipage_report_text() -> str:
    """Build a realistic 25-page multi-section software project report fixture."""
    pages: dict[int, str] = {}

    pages[1] = (
        "A Project Report On SmartKitchen (Inventory Management System)\n"
        "Prepared for System Architecture Review.\n"
        "Full-stack cloud kitchen management and food ordering platform."
    )
    pages[4] = (
        "ACKNOWLEDGEMENT\n"
        "We thank our mentors and faculty advisors for guidance during SmartKitchen development."
    )
    pages[8] = (
        "Abstract\n"
        "The SmartKitchen Cloud Kitchen Management System automates menu management, "
        "order processing, recipe-driven inventory deduction, and delivery tracking."
    )
    pages[10] = (
        "1. Introduction\n"
        "1.1 Project Overview\n"
        "SmartKitchen is a full-stack restaurant management and food ordering project designed "
        "to digitize cloud kitchen operations, coordinate customer orders, restaurant workflows, "
        "and inventory visibility across customer, owner, and delivery portals."
    )
    pages[12] = (
        "2. Project Management\n"
        "Milestone 4: Auth & Role APIs\n"
        "Implement authentication, BCrypt password hashing, and basic endpoint protection."
    )
    pages[14] = (
        "3. Functional Requirements\n"
        "The system shall allow owners to confirm, prepare, or revert order status when needed."
    )
    pages[16] = (
        "4. System Architecture\n"
        "Presentation Layer: React 18 with Vite deployed on DigitalOcean App Platform.\n"
        "Backend Layer: Java 17 and Spring Boot 3.2 running in Docker containers."
    )
    pages[17] = (
        "4.1 Data Layer Summary\n"
        "PostgreSQL 15 is used as the relational database managed through Spring Data JPA.\n"
        "Core entities include users, restaurants, menu_items, ingredients, recipes, orders, order_items, suppliers."
    )
    pages[18] = (
        "4.2 Order and Inventory Deduction Flow\n"
        "When an owner assigns an order to a delivery partner, the backend reads order items and recipes.\n"
        "4.3 Security Mechanisms\n"
        "JWT-Based Authentication: On login, the backend issues a signed JSON Web Token with user identity and role. "
        "Protected API endpoints require Authorization: Bearer <token>; invalid tokens return 401 Unauthorized.\n"
        "Role-Based Access Control (RBAC): Three roles are defined: RESTAURANT_OWNER, CUSTOMER, and DELIVERY_PARTNER. "
        "Spring Security restricts inventory, recipe, and supplier endpoints to owners."
    )
    pages[19] = (
        "Security & Input Validation\n"
        "Delivery updates are restricted to DELIVERY_PARTNER only. Passwords are hashed using BCrypt.\n"
        "Bean Validation API validates request payloads, and transactional boundaries roll back failed operations.\n"
        "Environment variables separate database credentials from source code.\n"
        "5. System Design\n"
        "5.1 Database Schema\n"
        "• users\n"
        "• Stores all user types in a single table distinguished by user_type "
        "(RESTAURANT_OWNER, CUSTOMER, DELIVERY_PARTNER).\n"
        "• Fields: id, name, email, password_hash, phone, user_type, is_active, created_at, last_modified_at.\n"
        "• restaurants\n"
        "• Stores restaurant profile and operational details linked to the owner user.\n"
        "• Fields: id, owner_id (FK -> users), name, description, address, phone, is_active, created_at, last_modified_at.\n"
        "• customer_addresses\n"
        "• Stores multiple saved delivery addresses for customers (normalized instead of address columns in users).\n"
        "• Fields: id, customer_id (FK -> users), label, full_address, apartment, instructions, is_default, created_at, last_modified_at."
    )
    pages[20] = (
        "- menu_items\n"
        "• Stores all food items created by restaurant owners.\n"
        "• Fields: id, restaurant_id (FK -> restaurants), name, description, price, category, is_veg, is_available.\n"
        "- ingredients\n"
        "• Stores raw kitchen ingredients with stock levels and thresholds per restaurant.\n"
        "• Fields: id, restaurant_id (FK -> restaurants), name, ingredient_type, unit, current_quantity, max_quantity, threshold_quantity.\n"
        "- suppliers\n"
        "• Stores supplier master data for procurement and low-stock communication.\n"
        "• Fields: id, restaurant_id (FK -> restaurants), name, contact_person, phone, email, address, is_active.\n"
        "- ingredient_suppliers\n"
        "• Maps ingredients to one or more suppliers (Many-to-Many).\n"
        "• Fields: id, ingredient_id (FK -> ingredients), supplier_id (FK -> suppliers), preferred_rank.\n"
        "- recipes\n"
        "• Maps menu items to required ingredients (Many-to-Many via junction table).\n"
        "• Fields: id, menu_item_id (FK -> menu_items), ingredient_id (FK -> ingredients), quantity_required, unit.\n"
        "- orders\n"
        "• Stores customer orders with full lifecycle status tracking and address snapshot.\n"
        "• Fields: id, customer_id (FK -> users), restaurant_id (FK -> restaurants), status, total_amount, delivery_partner_id (FK -> users).\n"
        "- order_items\n"
        "• Stores individual line items within each order.\n"
        "• Fields: id, order_id (FK -> orders), menu_item_id (FK -> menu_items), product_name, quantity, unit_price, line_total.\n"
        "- order_status_history\n"
        "• Maintains complete order status timeline for tracking and audit.\n"
        "• Fields: id, order_id (FK -> orders), previous_status, new_status, changed_by_user_id (FK -> users), changed_at, remarks.\n"
        "- inventory_logs"
    )
    pages[21] = (
        "- Stores inventory movement logs for deductions/restocks/adjustments.\n"
        "- Fields: id, ingredient_id (FK -> ingredients), order_id (FK -> orders, nullable), "
        "change_type, quantity_before, quantity_changed, quantity_after, reason, changed_by_user_id (FK -> users), created_at.\n"
        "- payments\n"
        "- Records payment details associated with orders.\n"
        "- Fields: id, order_id (FK -> orders), amount, payment_type, payment_status, transaction_ref, paid_at.\n"
        "- notifications\n"
        "- Stores notifications for supplier and delivery partner flows.\n"
        "- Fields: id, recipient_user_id (FK -> users), notification_type, title, message, reference_entity, reference_id, is_read.\n"
        "5.2 API Design\n"
        "- Authentication APIs: POST /api/user/auth/signup, POST /api/user/auth/login.\n"
        "- Order APIs: POST /api/orders, GET /api/orders, PATCH /api/orders/{id}/status, POST /api/orders/{id}/assign."
    )
    pages[22] = (
        "5.2 API Design (Continued)\n"
        "- Menu Item APIs: GET /api/menu, POST /api/menu, PUT /api/menu/{id}, DELETE /api/menu/{id}.\n"
        "- Ingredient APIs: GET /api/ingredients, POST /api/ingredients, PUT /api/ingredients/{id}."
    )
    pages[24] = (
        "5.4 System Diagrams\n"
        "5.4.1 SmartKitchen Use Case Diagram: Customer, Supplier, Delivery Partner, Restaurant Owner."
    )
    pages[25] = (
        "6. Deployment Architecture\n"
        "Backend and PostgreSQL run inside Docker Compose on an Ubuntu DigitalOcean Droplet.\n"
        "Nginx acts as reverse proxy on ports 80 and 443, and Certbot configures SSL/TLS certificates for api.smartkitchen.live."
    )

    chunks_out = []
    for pnum in range(1, 26):
        body = pages.get(
            pnum,
            f"Section notes on general project coordination and sprint documentation for SmartKitchen milestone {pnum}.",
        )
        chunks_out.append(f"================ PAGE {pnum} ================\n{body}\n")
    return "\n".join(chunks_out)


class RagRetrievalRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_root = Path(tempfile.mkdtemp(prefix="rag_retrieval_test_"))
        cls.vec_dir = cls.tmp_root / "vec_store"
        cls.vec_dir.mkdir(parents=True, exist_ok=True)
        cls.report_text = _build_realistic_multipage_report_text()
        vector_database.build_vector_database(
            cls.report_text,
            storage_dir=str(cls.vec_dir),
        )

    @classmethod
    def tearDownClass(cls) -> None:
        vector_database.invalidate_vector_database_cache()
        shutil.rmtree(cls.tmp_root, ignore_errors=True)

    def test_01_database_schema_question_retrieves_all_tables_and_preserves_pages(self) -> None:
        question = (
            "Explain the database design of SmartKitchen. Describe all major tables, "
            "their responsibilities, primary relationships, and how orders, order_items, "
            "ingredients, recipes, and inventory_logs are connected."
        )
        self.assertEqual(qa_engine.classify_question_intent(question), "focused")

        captured_prompt: dict[str, str] = {}

        def _fake_generate(prompt: str):
            captured_prompt["text"] = prompt
            return (
                "The SmartKitchen PostgreSQL schema (Pages 19–21) defines users, restaurants, "
                "customer_addresses, menu_items, ingredients, suppliers, ingredient_suppliers, "
                "recipes, orders, order_items, order_status_history, inventory_logs, payments, "
                "and notifications.",
                "Gemini",
            )

        with mock.patch("qa_engine.generate_answer", side_effect=_fake_generate):
            result = qa_engine.answer_question(
                question,
                top_k=4,
                storage_dir=str(self.vec_dir),
            )

        prompt_ctx = captured_prompt.get("text", "")
        expected_tables = [
            "users", "restaurants", "customer_addresses", "menu_items", "ingredients",
            "suppliers", "ingredient_suppliers", "recipes", "orders", "order_items",
            "order_status_history", "inventory_logs", "payments", "notifications",
        ]
        missing = [tbl for tbl in expected_tables if tbl not in prompt_ctx]
        self.assertEqual(missing, [], f"Missing tables from retrieved prompt context: {missing}")

        source_pages = {int(s["page"]) for s in result["sources"]}
        self.assertTrue({19, 20, 21}.issubset(source_pages), f"Expected pages 19-21 in {source_pages}")
        self.assertNotIn("does not provide enough information", result["answer"].lower())
        self.assertEqual(result["retrieval_mode"], "focused")

    def test_02_multi_section_queries_remain_focused_and_preserve_citations(self) -> None:
        sec_q = "How do JWT authentication and Role-Based Access Control (RBAC) work?"
        captured: dict[str, str] = {}

        def _fake_gen(prompt: str):
            captured["text"] = prompt
            return ("JWT tokens and RBAC roles are enforced on API endpoints (Page 18).", "Gemini")

        with mock.patch("qa_engine.generate_answer", side_effect=_fake_gen):
            res_sec = qa_engine.answer_question(sec_q, top_k=4, storage_dir=str(self.vec_dir))

        sec_pages = {s["page"] for s in res_sec["sources"]}
        self.assertIn(18, sec_pages)
        self.assertNotIn(20, sec_pages)

        dep_q = "How are Docker Compose, Nginx, and SSL used in deployment architecture?"
        with mock.patch("qa_engine.generate_answer", side_effect=_fake_gen):
            res_dep = qa_engine.answer_question(dep_q, top_k=4, storage_dir=str(self.vec_dir))

        dep_pages = {s["page"] for s in res_dep["sources"]}
        self.assertIn(25, dep_pages)
        self.assertNotIn(20, dep_pages)

    def test_03_concept_extraction_preserves_short_coordinations_and_entities(self) -> None:
        self.assertEqual(
            qa_engine._extract_focused_concepts("Explain open and closed sets."),
            ["open sets", "closed sets"],
        )
        schema_concepts = qa_engine._extract_focused_concepts(
            "Explain the database design of SmartKitchen. Describe all major tables, "
            "their responsibilities, primary relationships, and how orders, order_items, "
            "ingredients, recipes, and inventory_logs are connected."
        )
        for ident in ("orders", "order_items", "ingredients", "recipes", "inventory_logs"):
            self.assertIn(ident, schema_concepts)
        self.assertEqual(
            qa_engine.classify_question_intent("What are the main topics and chapters covered in this PDF?"),
            "document_wide",
        )

    def test_04_tenant_isolation_preserved_with_hybrid_retrieval(self) -> None:
        orig_docs = document_manager.DOCUMENTS_FOLDER
        orig_data = document_manager.DOCUMENT_DATA_FOLDER
        tmp_pg = Path(tempfile.mkdtemp(prefix="rag_tenant_"))
        try:
            document_manager.DOCUMENTS_FOLDER = tmp_pg / "documents"
            document_manager.DOCUMENT_DATA_FOLDER = tmp_pg / "document_data"
            document_manager.DOCUMENTS_FOLDER.mkdir(parents=True, exist_ok=True)
            document_manager.DOCUMENT_DATA_FOLDER.mkdir(parents=True, exist_ok=True)

            db_url = f"sqlite:///{(tmp_pg / 'rag.sqlite').as_posix()}"
            alembic_cfg = Config(str(Path(document_manager.PROJECT_ROOT) / "alembic.ini"))
            alembic_cfg.set_main_option("script_location", str(Path(document_manager.PROJECT_ROOT) / "migrations"))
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
                        external_subject="auth0|alice-rag",
                        email="alice.rag@example.com",
                        full_name="Alice",
                        email_verified=True,
                    )
                    bob = db_repos.get_or_provision_oidc_user(
                        session,
                        auth_provider="auth0",
                        external_subject="auth0|bob-rag",
                        email="bob.rag@example.com",
                        full_name="Bob",
                        email_verified=True,
                    )
                    doc_uuid = uuid.uuid4()
                    doc_dir = document_manager.get_tenant_document_dir(alice.id, doc_uuid)
                    doc_dir.mkdir(parents=True, exist_ok=True)
                    pdf_dir = document_manager.DOCUMENTS_FOLDER / "tenants" / alice.id.hex
                    pdf_dir.mkdir(parents=True, exist_ok=True)
                    pdf_path = doc_dir / f"{doc_uuid.hex}_SmartKitchen.pdf"
                    pdf_path.write_bytes(b"%PDF-1.4\n%%EOF\n")
                    vector_database.build_vector_database(self.report_text, storage_dir=str(doc_dir))
                    manifest_data = (doc_dir / vector_database.INDEX_MANIFEST_FILENAME).read_text(encoding="utf-8")
                    import json as _json
                    m_obj = _json.loads(manifest_data)
                    db_repos.create_document(
                        session,
                        document_id=doc_uuid,
                        user_id=alice.id,
                        original_filename="SmartKitchen_Report.pdf",
                        pdf_storage_key=str(pdf_path),
                        index_storage_key=str(doc_dir / m_obj["faiss_file"]),
                        chunks_storage_key=str(doc_dir / m_obj["chunks_file"]),
                        file_size_bytes=16,
                        sha256_hash="raghash",
                        status="completed",
                        total_pages=25,
                    )
                    alice_id, bob_id = alice.id, bob.id

                alice_user = AuthenticatedUser(
                    id=alice_id, email="alice.rag@example.com", full_name="Alice",
                    role="user", plan_tier="free", auth_provider="auth0",
                    external_subject="auth0|alice-rag", is_active=True, email_verified=True,
                )
                bob_user = AuthenticatedUser(
                    id=bob_id, email="bob.rag@example.com", full_name="Bob",
                    role="user", plan_tier="free", auth_provider="auth0",
                    external_subject="auth0|bob-rag", is_active=True, email_verified=True,
                )

                with mock.patch("auth.service.require_authenticated_user", return_value=bob_user):
                    with self.assertRaises(db_repos.OwnershipViolationError):
                        ui_services.ask_document_question(
                            "Explain the database design of SmartKitchen.",
                            document_id=doc_uuid.hex,
                        )

                with (
                    mock.patch("auth.service.require_authenticated_user", return_value=alice_user),
                    mock.patch("qa_engine.generate_answer", return_value=("All 14 tables retrieved (Pages 19-21).", "Gemini")),
                ):
                    res = ui_services.ask_document_question(
                        "Explain the database design of SmartKitchen. Describe all major tables, "
                        "their responsibilities, primary relationships, and how orders, order_items, "
                        "ingredients, recipes, and inventory_logs are connected.",
                        document_id=doc_uuid.hex,
                        top_k=4,
                    )
                self.assertTrue({19, 20, 21}.issubset({s["page"] for s in res["sources"]}))
        finally:
            db_config.reset_db_engine()
            vector_database.invalidate_vector_database_cache()
            document_manager.DOCUMENTS_FOLDER = orig_docs
            document_manager.DOCUMENT_DATA_FOLDER = orig_data
            shutil.rmtree(tmp_pg, ignore_errors=True)

    def test_05_what_is_on_page_20_retrieves_actual_page_without_toc_denial(self) -> None:
        for q in ("What is on page 20?", "Explain what is there on page 20."):
            captured: dict[str, str] = {}

            def _fake_gen(prompt: str):
                captured["prompt"] = prompt
                return (
                    "Page 20 documents the SmartKitchen schema tables (menu_items, ingredients, "
                    "suppliers, ingredient_suppliers, recipes, orders, order_items, order_status_history, "
                    "and the start of inventory_logs, continuing on Page 21 with payments and notifications).",
                    "Gemini",
                )

            with mock.patch("qa_engine.generate_answer", side_effect=_fake_gen):
                res = qa_engine.answer_question(q, top_k=4, storage_dir=str(self.vec_dir))

            prompt_txt = captured["prompt"]
            self.assertIn("[PDF Page 20]", prompt_txt)
            self.assertIn("Document total physical pages: 25.", prompt_txt)
            self.assertIn("Never declare that a PDF page does not exist", prompt_txt)
            self.assertNotIn("DETAILS OF CHAPTERS", prompt_txt)
            self.assertIn("menu_items", prompt_txt)
            self.assertIn("order_items", prompt_txt)
            self.assertIn("inventory_logs", prompt_txt)
            self.assertEqual(res["sources"][0]["page"], 20)

    def test_06_inventory_logs_on_page_20_bridges_page_20_and_21(self) -> None:
        q = "Explain the inventory_logs table on page 20."
        captured: dict[str, str] = {}

        def _fake_gen(prompt: str):
            captured["prompt"] = prompt
            return (
                "The inventory_logs section begins at the bottom of Page 20 and details deductions/restocks "
                "with ingredient_id (FK -> ingredients) and order_id (FK -> orders) on Page 21.",
                "Gemini",
            )

        with mock.patch("qa_engine.generate_answer", side_effect=_fake_gen):
            res = qa_engine.answer_question(q, top_k=4, storage_dir=str(self.vec_dir))

        prompt_txt = captured["prompt"]
        self.assertIn("[PDF Page 20]", prompt_txt)
        self.assertIn("[PDF Page 21]", prompt_txt)
        self.assertIn("inventory_logs", prompt_txt)
        self.assertIn("ingredient_id (FK -> ingredients)", prompt_txt)
        self.assertTrue({20, 21}.issubset({s["page"] for s in res["sources"]}))

    def test_07_payment_and_notification_tables_on_page_20_query(self) -> None:
        q = "What payment and notification tables are described on page 20?"
        captured: dict[str, str] = {}

        def _fake_gen(prompt: str):
            captured["prompt"] = prompt
            return (
                "Following Page 20's schema tables, Page 21 describes the payments and notifications tables.",
                "Gemini",
            )

        with mock.patch("qa_engine.generate_answer", side_effect=_fake_gen):
            res = qa_engine.answer_question(q, top_k=4, storage_dir=str(self.vec_dir))

        prompt_txt = captured["prompt"]
        self.assertIn("[PDF Page 20]", prompt_txt)
        self.assertIn("[PDF Page 21]", prompt_txt)
        self.assertIn("- payments", prompt_txt)
        self.assertIn("- notifications", prompt_txt)
        self.assertTrue({20, 21}.issubset({s["page"] for s in res["sources"]}))

    def test_08_schema_on_pages_19_and_20_and_out_of_range_page_handling(self) -> None:
        q = "Explain the database schema on pages 19 and 20."
        captured: dict[str, str] = {}

        def _fake_gen(prompt: str):
            captured["prompt"] = prompt
            return (
                "Pages 19 and 20 define users, restaurants, customer_addresses, menu_items, ingredients, "
                "suppliers, ingredient_suppliers, recipes, orders, order_items, and order_status_history.",
                "Gemini",
            )

        with mock.patch("qa_engine.generate_answer", side_effect=_fake_gen):
            res = qa_engine.answer_question(q, top_k=4, storage_dir=str(self.vec_dir))

        prompt_txt = captured["prompt"]
        self.assertIn("[PDF Page 19]", prompt_txt)
        self.assertIn("[PDF Page 20]", prompt_txt)
        self.assertNotIn("DETAILS OF CHAPTERS", prompt_txt)
        for tbl in ("users", "restaurants", "customer_addresses", "menu_items", "orders", "order_items"):
            self.assertIn(tbl, prompt_txt)
        top_two_pages = {s["page"] for s in res["sources"][:2]}
        self.assertEqual(top_two_pages, {19, 20})

        # Out-of-bounds physical page returns honest non-existence disclosure without LLM hallucination
        with mock.patch("qa_engine.generate_answer") as mock_llm:
            missing_res = qa_engine.answer_question("What is on page 99?", top_k=4, storage_dir=str(self.vec_dir))
        mock_llm.assert_not_called()
        self.assertEqual(missing_res["sources"], [])
        self.assertIn("do not exist", missing_res["answer"].lower())

    def test_09_requested_pages_zero_wide_ranges_abbreviations_mixed_and_printed_vs_physical(self) -> None:
        # 1. Abbreviations: p. N, pp. N-M, pg N
        self.assertEqual(qa_engine._extract_requested_pages("See p. 18."), [18])
        self.assertEqual(qa_engine._extract_requested_pages("Summarize pp. 19-21."), [19, 20, 21])
        self.assertEqual(qa_engine._extract_requested_pages("Check pg 25 and p.1."), [25, 1])
        self.assertEqual(qa_engine.classify_question_intent("Summarize p. 18"), "focused")
        self.assertEqual(qa_engine.classify_question_intent("Overview of pp. 19-21"), "focused")
        self.assertEqual(qa_engine.classify_question_intent("What is on pg 25?"), "focused")

        # 2. Page 0 and wide out-of-range page ranges short-circuit cleanly without calling LLM
        self.assertEqual(qa_engine._extract_requested_pages("What is on page 0?"), [0])
        self.assertEqual(qa_engine._extract_requested_pages("What is on pages 50-70?"), [50, 51, 52, 53, 54, 55, 56, 70])
        with mock.patch("qa_engine.generate_answer") as mock_llm:
            zero_res = qa_engine.answer_question("What is on page 0?", top_k=4, storage_dir=str(self.vec_dir))
            wide_res = qa_engine.answer_question("What is on pages 50-70?", top_k=4, storage_dir=str(self.vec_dir))
        mock_llm.assert_not_called()
        self.assertEqual(zero_res["sources"], [])
        self.assertIn("do not exist", zero_res["answer"].lower())
        self.assertEqual(wide_res["sources"], [])
        self.assertIn("50–70", wide_res["answer"])

        # 3. Mixed valid and invalid ranges retrieve only valid pages and disclose out-of-range pages
        captured: dict[str, str] = {}

        def _capture_gen(prompt: str):
            captured["prompt"] = prompt
            return ("Page 25 covers deployment; page 99 does not exist.", "Gemini")

        with mock.patch("qa_engine.generate_answer", side_effect=_capture_gen):
            mixed_res = qa_engine.answer_question(
                "Explain pages 24-30 and p. 99.",
                top_k=4,
                storage_dir=str(self.vec_dir),
            )
        prompt_txt = captured["prompt"]
        self.assertIn("[PDF Page 24]", prompt_txt)
        self.assertIn("[PDF Page 25]", prompt_txt)
        self.assertIn("Out-of-range requested page(s)", prompt_txt)
        self.assertIn("26–30", prompt_txt)
        self.assertIn("99", prompt_txt)
        self.assertTrue({24, 25}.issubset({s["page"] for s in mixed_res["sources"]}))
        self.assertTrue(all(1 <= s["page"] <= 25 for s in mixed_res["sources"]))

        # 4. Printed page vs physical PDF page distinction in metadata note
        with mock.patch("qa_engine.generate_answer", side_effect=_capture_gen):
            qa_engine.answer_question(
                "What is on printed page 18?",
                top_k=4,
                storage_dir=str(self.vec_dir),
            )
        self.assertIn("physical 1-based PDF pages", captured["prompt"])
        self.assertIn("printed page", captured["prompt"].lower())

    def test_10_long_document_batch_outline_preserves_all_batches_proportionally(self) -> None:
        batches = [
            {
                "batch_index": idx,
                "page_start": (idx - 1) * 5 + 1,
                "page_end": idx * 5,
                "status": "completed",
                "summary": (
                    f"## Section {idx}: Topic {idx} Overview\n"
                    f"- Key definitions and detailed architectural discussion for module {idx} covering pages {(idx - 1) * 5 + 1} to {idx * 5}."
                ),
            }
            for idx in range(1, 46)
        ]
        outline = qa_engine._extract_cached_batch_outline({"batches": batches}, max_words=900)
        lines = [ln for ln in outline.splitlines() if ln.strip()]
        self.assertEqual(len(lines), 45, "All 45 batches must appear in the outline without trailing truncation.")
        self.assertIn("[Pages 1–5]", lines[0])
        self.assertIn("[Pages 221–225]", lines[-1])
        self.assertLessEqual(len(outline.split()), 960)

    def test_11_page_retrieval_removes_artificial_floor_and_ranks_best_chunk_on_page(self) -> None:
        # 1. Pure page lookup must preserve genuine similarity scores (< 0.85 when query has no lexical terms)
        direct_hits = vector_database.search_chunks_for_pages(
            [20],
            question="What is on page 20?",
            storage_dir=str(self.vec_dir),
        )
        self.assertGreaterEqual(len(direct_hits), 1)
        self.assertTrue(all(h["score"] < 0.85 for h in direct_hits))

        # 2. Multi-chunk page: best-matching chunk (chunk #5 out of 6) must be selected and used for source excerpt
        dense_page_dir = self.tmp_root / "dense_page_vec"
        dense_page_dir.mkdir(parents=True, exist_ok=True)
        dense_chunks = [
            {"page": 1, "text": "General introductory remarks about history, logistics, and administrative schedules."},
            {"page": 1, "text": "Secondary administrative overview regarding office timings and attendance policies."},
            {"page": 1, "text": "General meeting notes about weekly standups and team calendar updates."},
            {"page": 1, "text": "Miscellaneous appendix notes covering office supplies and parking permits."},
            {"page": 1, "text": "Cryptographic signature verification uses SHA-256 HMAC digests with rotating signing keys."},
            {"page": 1, "text": "Closing footer notes and document revision log information."},
        ]
        embs = vector_database.generate_embeddings(dense_chunks)
        vector_database.save_vector_database(dense_chunks, embs, storage_dir=str(dense_page_dir))

        top_page_chunks = vector_database.search_chunks_for_pages(
            [1],
            question="How does SHA-256 HMAC cryptographic signature verification work on page 1?",
            storage_dir=str(dense_page_dir),
            max_chunks_per_page=2,
        )
        self.assertEqual(len(top_page_chunks), 2)
        self.assertTrue(
            any("SHA-256 HMAC" in c["text"] for c in top_page_chunks),
            "Best-matching chunk (#5) must be selected even when max_chunks_per_page=2.",
        )

        # Source deduplication selects the highest-scoring chunk's excerpt rather than arbitrarily keeping chunk 0
        sources = qa_engine._deduplicate_sources(
            top_page_chunks,
            document_id="doc123",
            total_pages=1,
            priority_pages={1},
        )
        self.assertEqual(len(sources), 1)
        self.assertIn("SHA-256 HMAC", sources[0]["excerpt"])
        self.assertEqual(sources[0]["score"], round(max(c["score"] for c in top_page_chunks), 4))
        self.assertLessEqual(sources[0]["score"], 1.0)

    def test_12_format_friendly_error_precedence_and_upload_limit_consistency(self) -> None:
        import errno as _errno

        # PermissionError and EACCES OSError must not be misclassified as AI provider auth errors
        perm_msg = ui_services.format_friendly_error(
            PermissionError("Access is denied to workspace file"),
            operation="PDF upload and indexing",
        )
        self.assertIn("file permission", perm_msg.lower())
        self.assertNotIn("api configuration", perm_msg.lower())

        eacces_err = OSError(_errno.EACCES, "Permission denied")
        eacces_msg = ui_services.format_friendly_error(eacces_err, operation="question answering")
        self.assertIn("file permission", eacces_msg.lower())
        self.assertNotIn("credentials", eacces_msg.lower())

        # PDFValidationError containing keywords like 'not found' or 'permission' must preserve validation text
        val_err = document_manager.PDFValidationError("PDF file permission check failed: invalid header.")
        self.assertEqual(ui_services.format_friendly_error(val_err, operation="PDF upload"), str(val_err))

        # Provider auth errors still classify as provider credential errors
        prov_msg = ui_services.format_friendly_error(
            RuntimeError("403 PERMISSION_DENIED: invalid API key"),
            operation="question answering",
        )
        self.assertIn("credentials", prov_msg.lower())

        # UI upload size limit always matches backend document_manager limit
        with mock.patch("streamlit.get_option", return_value=None):
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("MAX_UPLOAD_SIZE_MB", None)
                self.assertEqual(
                    ui_services.get_max_upload_size_mb(),
                    document_manager.get_max_upload_size_bytes() // (1024 * 1024),
                )
                self.assertEqual(ui_services.get_max_upload_size_mb(), 150)

            with mock.patch.dict(os.environ, {"MAX_UPLOAD_SIZE_MB": "64"}, clear=False):
                self.assertEqual(ui_services.get_max_upload_size_mb(), 64)
                self.assertEqual(document_manager.get_max_upload_size_bytes(), 64 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main(verbosity=2)
