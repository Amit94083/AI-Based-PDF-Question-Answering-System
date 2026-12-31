"""
Comprehensive regression suite for Multi-Turn Conversation History & Workspace Rendering.

Covers all 10 required regression scenarios + retry/error cleanup + local-mode compatibility:
1. Single question (DB + UI persistence)
2. Multiple (5+) sequential questions in same conversation (monotonic order, DB + rendered DOM)
3. Conversation switch (isolated per-conversation history)
4. Return to previous conversation (restores full DB history even if memory cache was stale)
5. Streamlit rerun idempotency + failed AI request / Retry error cleanup
6. App refresh simulation (fresh st.session_state reloads full history from DB)
7. Multiple documents (separate histories, normalized UUIDs)
8. Cross-tenant isolation (User B blocked from reading/writing/deleting User A conversations)
9. Citations across multiple turns (each answer preserves its own source pages & buttons)
10. New Chat behavior (fresh empty conversation preserves previous 5-Q&A conversation)
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import fitz
import streamlit as st
from alembic import command
from alembic.config import Config
from streamlit.testing.v1 import AppTest

from auth.service import AuthenticatedUser
import db.config as db_config
import db.repositories as db_repos
import document_manager
import ui.services as ui_services
import ui.state as ui_state
from ui.views import workspace as ui_workspace


def _make_sample_pdf_bytes(num_pages: int = 5) -> bytes:
    doc = fitz.open()
    try:
        for idx in range(num_pages):
            page = doc.new_page()
            page.insert_text((72, 72), f"Sample page {idx + 1} content for testing.")
        return doc.tobytes()
    finally:
        doc.close()


class _AttrSessionState(dict):
    def __getattr__(self, name: str):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name: str, value) -> None:
        self[name] = value

    def __delattr__(self, name: str) -> None:
        self.pop(name, None)


class _FakeUpload:
    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data
        self.size = len(data)

    def getvalue(self) -> bytes:
        return self._data


class ConversationHistoryRegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_root = Path(tempfile.mkdtemp(prefix="conv_hist_test_"))
        self._orig_docs = document_manager.DOCUMENTS_FOLDER
        self._orig_data = document_manager.DOCUMENT_DATA_FOLDER
        self._orig_conv_store = ui_state.CONVERSATIONS_STORE
        document_manager.DOCUMENTS_FOLDER = self.tmp_root / "documents"
        document_manager.DOCUMENT_DATA_FOLDER = self.tmp_root / "document_data"
        ui_state.CONVERSATIONS_STORE = document_manager.DOCUMENT_DATA_FOLDER / "_chat_history.json"
        document_manager.DOCUMENTS_FOLDER.mkdir(parents=True, exist_ok=True)
        document_manager.DOCUMENT_DATA_FOLDER.mkdir(parents=True, exist_ok=True)

        self.db_path = self.tmp_root / "conv_hist.sqlite"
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
                    external_subject="auth0|alice-conv",
                    email="alice.conv@example.com",
                    full_name="Alice Conversation",
                    email_verified=True,
                )
                bob = db_repos.get_or_provision_oidc_user(
                    session,
                    auth_provider="auth0",
                    external_subject="auth0|bob-conv",
                    email="bob.conv@example.com",
                    full_name="Bob Isolation",
                    email_verified=True,
                )
                self.alice_id = alice.id
                self.bob_id = bob.id

        self.alice_user = AuthenticatedUser(
            id=self.alice_id,
            email="alice.conv@example.com",
            full_name="Alice Conversation",
            role="user",
            plan_tier="free",
            is_active=True,
            email_verified=True,
            auth_provider="auth0",
            external_subject="auth0|alice-conv",
        )
        self.bob_user = AuthenticatedUser(
            id=self.bob_id,
            email="bob.conv@example.com",
            full_name="Bob Isolation",
            role="user",
            plan_tier="free",
            is_active=True,
            email_verified=True,
            auth_provider="auth0",
            external_subject="auth0|bob-conv",
        )
        self.current_user = self.alice_user
        self.session_state = _AttrSessionState()

    def tearDown(self) -> None:
        db_config.reset_db_engine()
        document_manager.DOCUMENTS_FOLDER = self._orig_docs
        document_manager.DOCUMENT_DATA_FOLDER = self._orig_data
        ui_state.CONVERSATIONS_STORE = self._orig_conv_store
        shutil.rmtree(self.tmp_root, ignore_errors=True)

    @contextmanager
    def _pg_env(self):
        with ExitStack() as stack:
            stack.enter_context(
                mock.patch.dict(
                    os.environ,
                    {"APP_STORAGE_MODE": "postgres", "DATABASE_URL": self.db_url},
                    clear=False,
                )
            )
            stack.enter_context(mock.patch.object(st, "session_state", self.session_state))
            stack.enter_context(
                mock.patch("auth.service.require_authenticated_user", side_effect=lambda: self.current_user)
            )
            yield

    def _create_ready_doc_for_current_user(self, filename: str, total_pages: int = 5) -> dict:
        pdf_bytes = _make_sample_pdf_bytes(num_pages=total_pages)
        doc_uuid = uuid.uuid4()
        uid = self.current_user.id
        doc_dir = document_manager.get_tenant_document_dir(uid, doc_uuid)
        doc_dir.mkdir(parents=True, exist_ok=True)
        pdf_dir = document_manager.DOCUMENTS_FOLDER / "tenants" / uid.hex
        pdf_dir.mkdir(parents=True, exist_ok=True)
        pdf_path = pdf_dir / f"{doc_uuid.hex}.pdf"
        pdf_path.write_bytes(pdf_bytes)

        with db_config.get_db_session() as session:
            db_doc = db_repos.create_document(
                session,
                document_id=doc_uuid,
                user_id=uid,
                original_filename=filename,
                file_size_bytes=len(pdf_bytes),
                sha256_hash=f"hash-{doc_uuid.hex}",
                pdf_storage_key=f"tenants/{uid.hex}/{doc_uuid.hex}.pdf",
                status="completed",
                total_pages=total_pages,
            )
            return {
                "document_id": db_doc.id.hex,
                "original_filename": filename,
                "total_pages": total_pages,
                "storage_dir": str(doc_dir),
                "pdf_path": str(pdf_path),
                "status": "completed",
            }

    def _ask_mocked(self, question: str, doc: dict, conv: dict, *, page: int = 1, answer_prefix: str = "Answer"):
        req_id = uuid.uuid4().hex
        with mock.patch.object(
            ui_workspace,
            "ask_document_question",
            return_value={
                "answer": f"{answer_prefix}: grounded answer for '{question}'",
                "sources": [
                    {
                        "page": page,
                        "score_pct": 92,
                        "document_id": doc["document_id"],
                    }
                ],
                "provider": "Gemini",
            },
        ):
            ui_workspace._process_user_question(
                question,
                doc,
                conv,
                append_user=True,
                request_id=req_id,
            )
        return req_id

    def test_01_single_question_persisted_in_db_and_state(self) -> None:
        with self._pg_env():
            ui_state.init_session_state(user_id=self.alice_id)
            doc = self._create_ready_doc_for_current_user("single.pdf")
            conv = ui_state.create_conversation(doc)

            self._ask_mocked("What is this document about?", doc, conv, page=1)

            with db_config.get_db_session() as session:
                db_msgs = db_repos.list_messages_for_conversation(session, conv["id"], self.alice_id)
            self.assertEqual(len(db_msgs), 2)
            self.assertEqual([m.role for m in db_msgs], ["user", "assistant"])
            self.assertEqual(db_msgs[0].content, "What is this document about?")
            self.assertIn("grounded answer", db_msgs[1].content)
            self.assertEqual(len(conv["messages"]), 2)
            self.assertEqual(conv["messages"][0]["id"], str(db_msgs[0].id))
            self.assertEqual(conv["messages"][1]["id"], str(db_msgs[1].id))

    def test_02_five_questions_same_conversation_chronological_and_rendered(self) -> None:
        with self._pg_env():
            ui_state.init_session_state(user_id=self.alice_id)
            doc = self._create_ready_doc_for_current_user("multi.pdf", total_pages=5)
            conv = ui_state.create_conversation(doc)

            questions = [
                "Question 1: What is this document about?",
                "Question 2: Explain the important concepts.",
                "Question 3: What are the main topics?",
                "Question 4: Explain one specific concept.",
                "Question 5: Summarize key conclusions.",
            ]
            for idx, q in enumerate(questions, start=1):
                self._ask_mocked(q, doc, conv, page=idx, answer_prefix=f"Reply {idx}")

            # Verify DB contains all 10 messages in monotonic chronological order
            with db_config.get_db_session() as session:
                db_msgs = db_repos.list_messages_for_conversation(session, conv["id"], self.alice_id)
            self.assertEqual(len(db_msgs), 10)
            self.assertEqual([m.role for m in db_msgs], ["user", "assistant"] * 5)
            self.assertEqual([m.content for m in db_msgs if m.role == "user"], questions)
            for idx in range(len(db_msgs) - 1):
                self.assertLess(db_msgs[idx].created_at, db_msgs[idx + 1].created_at)

            # Verify rendered Workspace UI HTML output contains all 5 Qs and 5 As in order
            captured_html: list[str] = []
            captured_md: list[str] = []
            captured_buttons: list[str] = []

            class _Ctx:
                def __enter__(self): return self
                def __exit__(self, *a): return False

            with ExitStack() as stack:
                stack.enter_context(mock.patch.object(ui_workspace.st, "container", return_value=_Ctx()))
                stack.enter_context(mock.patch.object(ui_workspace.st, "columns", side_effect=lambda spec, **k: [_Ctx() for _ in range(spec if isinstance(spec, int) else len(spec))]))
                stack.enter_context(mock.patch.object(ui_workspace.st, "expander", return_value=_Ctx()))
                stack.enter_context(mock.patch.object(ui_workspace.st, "form", return_value=_Ctx()))
                stack.enter_context(mock.patch.object(ui_workspace.st, "segmented_control", return_value="AI Chat (RAG)"))
                stack.enter_context(mock.patch.object(ui_workspace.st, "text_input", return_value=""))
                stack.enter_context(mock.patch.object(ui_workspace.st, "form_submit_button", return_value=False))
                stack.enter_context(mock.patch.object(ui_workspace.st, "html", side_effect=lambda s: captured_html.append(str(s))))
                stack.enter_context(mock.patch.object(ui_workspace.st, "markdown", side_effect=lambda s, **k: captured_md.append(str(s))))
                stack.enter_context(mock.patch.object(ui_workspace.st, "button", side_effect=lambda label, **k: captured_buttons.append(str(label)) or False))
                stack.enter_context(mock.patch.object(ui_workspace, "get_active_job_for_document", return_value=None))
                stack.enter_context(mock.patch.object(ui_workspace, "get_failed_ocr_pages", return_value={}))
                stack.enter_context(mock.patch.object(ui_workspace, "get_page_chunk_excerpts", return_value={}))
                stack.enter_context(mock.patch.object(ui_workspace, "_render_copy_button"))
                ui_workspace._render_chat_assistant_column(doc)

            joined_html = "\n".join(captured_html)
            joined_md = "\n".join(captured_md)
            self.assertIn("5 questions", joined_html)
            positions = []
            for idx, q in enumerate(questions, start=1):
                pos = joined_html.find(q)
                self.assertGreaterEqual(pos, 0, f"Missing {q} in rendered chat HTML")
                positions.append(pos)
                self.assertIn(f"Reply {idx}: grounded answer", joined_md)
            self.assertEqual(positions, sorted(positions))

    def test_03_and_04_conversation_switch_and_restore_from_db(self) -> None:
        with self._pg_env():
            ui_state.init_session_state(user_id=self.alice_id)
            doc = self._create_ready_doc_for_current_user("switch.pdf", total_pages=5)

            conv_a = ui_state.create_conversation(doc)
            for i in range(1, 6):
                self._ask_mocked(f"ConvA Q{i}", doc, conv_a, page=i, answer_prefix=f"ConvA A{i}")

            conv_b = ui_state.create_conversation(doc)
            self._ask_mocked("ConvB Q1", doc, conv_b, page=2, answer_prefix="ConvB A1")

            self.assertEqual(ui_state.get_active_conversation()["id"], conv_b["id"])
            self.assertEqual(len(ui_state.get_active_conversation()["messages"]), 2)

            # Corrupt in-memory ConvA cache before switching back -> open_conversation MUST restore all 10 from DB
            self.session_state["conversations"][conv_a["id"]]["messages"] = []
            self.assertTrue(ui_state.open_conversation(conv_a["id"]))
            restored = ui_state.get_active_conversation()
            self.assertIsNotNone(restored)
            self.assertEqual(restored["id"], conv_a["id"])
            self.assertEqual(len(restored["messages"]), 10)
            self.assertEqual(
                [m["content"] for m in restored["messages"] if m["role"] == "user"],
                [f"ConvA Q{i}" for i in range(1, 6)],
            )

    def test_05_rerun_deduplication_and_retry_error_cleanup(self) -> None:
        with self._pg_env():
            ui_state.init_session_state(user_id=self.alice_id)
            doc = self._create_ready_doc_for_current_user("retry.pdf", total_pages=4)
            conv = ui_state.create_conversation(doc)

            # 1) Normal Q1 with replay of same request_id must NOT duplicate
            req_id = self._ask_mocked("First stable question", doc, conv, page=1, answer_prefix="Stable A1")
            with mock.patch.object(
                ui_workspace,
                "ask_document_question",
                return_value={"answer": "Duplicate reply", "sources": [], "provider": "Gemini"},
            ):
                ui_workspace._process_user_question(
                    "First stable question",
                    doc,
                    conv,
                    append_user=True,
                    request_id=req_id,
                )
            with db_config.get_db_session() as session:
                db_msgs = db_repos.list_messages_for_conversation(session, conv["id"], self.alice_id)
            self.assertEqual(len(db_msgs), 2)

            # 2) Failed AI call on Q2 retains Q1+A1 and saves error message
            req2 = uuid.uuid4().hex
            with mock.patch.object(ui_workspace, "ask_document_question", side_effect=RuntimeError("503 Unavailable")):
                ui_workspace._process_user_question("Second failed question", doc, conv, append_user=True, request_id=req2)
            self.assertEqual(len(conv["messages"]), 4)
            self.assertTrue(conv["messages"][3]["is_error"])

            # 3) Retry removes the error message from BOTH session state and PostgreSQL
            error_msg_id = conv["messages"][3]["id"]
            self.assertTrue(ui_state.remove_error_message(conv["id"], message_id=error_msg_id))
            retry_req = uuid.uuid4().hex
            with mock.patch.object(
                ui_workspace,
                "ask_document_question",
                return_value={"answer": "Recovered A2", "sources": [{"page": 2, "score_pct": 88, "document_id": doc["document_id"]}], "provider": "Gemini"},
            ):
                ui_workspace._process_user_question(
                    "Second failed question",
                    doc,
                    conv,
                    append_user=False,
                    request_id=retry_req,
                )

            # Simulated refresh after Retry must NOT resurrect deleted error entry
            self.session_state.clear()
            ui_state.init_session_state(user_id=self.alice_id)
            reloaded = self.session_state["conversations"][conv["id"]]
            self.assertEqual(len(reloaded["messages"]), 4)
            self.assertFalse(any(m["is_error"] for m in reloaded["messages"]))
            self.assertEqual(
                [m["role"] for m in reloaded["messages"]],
                ["user", "assistant", "user", "assistant"],
            )
            self.assertIn("Recovered A2", reloaded["messages"][3]["content"])

    def test_05b_streamlit_apptest_form_and_rerun_retention(self) -> None:
        """Exercise real Streamlit AppTest form submissions + reruns end-to-end."""
        app_code = """
import uuid
import streamlit as st

if "conversations" not in st.session_state:
    st.session_state.conversations = {
        "c1": {
            "id": "c1",
            "title": "New Chat",
            "document_id": "d1",
            "document_name": "doc.pdf",
            "messages": [],
        }
    }
    st.session_state.active_conversation_id = "c1"
    st.session_state.pending_question = None
    st.session_state.pending_question_id = None
    st.session_state._processed = set()

conv = st.session_state.conversations["c1"]
with st.container(key="ws_chat_stream", height=555, border=True, autoscroll=True):
    for idx, msg in enumerate(conv["messages"]):
        st.html(f'<div class="chat-msg-{idx}">{msg["role"]}: {msg["content"]}</div>')

q = st.session_state.pending_question
qid = st.session_state.pending_question_id
st.session_state.pending_question = None
st.session_state.pending_question_id = None
if q and qid not in st.session_state._processed:
    st.session_state._processed.add(qid)
    conv["messages"].append({"role": "user", "content": q})
    conv["messages"].append({"role": "assistant", "content": f"Ans to {q}"})
    st.rerun()

with st.form(key="chat_input_form_c1", clear_on_submit=True):
    val = st.text_input("Ask", key="chat_text_input_c1")
    sub = st.form_submit_button("Send")
if sub and val.strip():
    st.session_state.pending_question = val.strip()
    st.session_state.pending_question_id = uuid.uuid4().hex
    st.rerun()
"""
        at = AppTest.from_string(app_code)
        at.run()
        for q_num in range(1, 5):
            at.text_input(key="chat_text_input_c1").set_value(f"Question {q_num}")
            at.button[0].click().run()

        # Extra rerun must NOT duplicate messages
        at.run()
        rendered_html = "\n".join(el.value for el in at.get("html"))
        for q_num in range(1, 5):
            self.assertEqual(rendered_html.count(f"user: Question {q_num}"), 1)
            self.assertEqual(rendered_html.count(f"assistant: Ans to Question {q_num}"), 1)

    def test_06_app_refresh_reloads_all_history_from_postgres(self) -> None:
        with self._pg_env():
            ui_state.init_session_state(user_id=self.alice_id)
            doc = self._create_ready_doc_for_current_user("refresh.pdf", total_pages=5)
            conv = ui_state.create_conversation(doc)
            for i in range(1, 6):
                self._ask_mocked(f"Refresh Q{i}", doc, conv, page=i, answer_prefix=f"Refresh A{i}")

            # Full browser reload wipes Streamlit session_state completely
            self.session_state.clear()
            ui_state.init_session_state(user_id=self.alice_id)

            reloaded = self.session_state["conversations"].get(conv["id"])
            self.assertIsNotNone(reloaded)
            self.assertEqual(len(reloaded["messages"]), 10)
            self.assertEqual(
                [m["content"] for m in reloaded["messages"] if m["role"] == "user"],
                [f"Refresh Q{i}" for i in range(1, 6)],
            )

    def test_07_multiple_documents_isolated_and_uuid_normalized(self) -> None:
        with self._pg_env():
            ui_state.init_session_state(user_id=self.alice_id)
            doc1 = self._create_ready_doc_for_current_user("doc_one.pdf", total_pages=3)
            doc2 = self._create_ready_doc_for_current_user("doc_two.pdf", total_pages=4)

            conv1 = ui_state.create_conversation(doc1)
            self._ask_mocked("Doc1 Question A", doc1, conv1, page=1, answer_prefix="Doc1 A")
            self._ask_mocked("Doc1 Question B", doc1, conv1, page=2, answer_prefix="Doc1 B")

            conv2 = ui_state.create_conversation(doc2)
            self._ask_mocked("Doc2 Question X", doc2, conv2, page=3, answer_prefix="Doc2 X")

            # Pass hyphenated UUID variant to open_document_workspace -> must reuse conv1, NOT create empty chat
            doc1_hyphen = dict(doc1)
            doc1_hyphen["document_id"] = str(uuid.UUID(doc1["document_id"]))
            ui_state.open_document_workspace(doc1_hyphen)
            active = ui_state.get_active_conversation()
            self.assertEqual(active["id"], conv1["id"])
            self.assertEqual(len(active["messages"]), 4)

            # Switch to Doc2 and confirm Doc2's own thread is active without Doc1 messages
            ui_state.open_document_workspace(doc2)
            active2 = ui_state.get_active_conversation()
            self.assertEqual(active2["id"], conv2["id"])
            self.assertEqual(len(active2["messages"]), 2)
            self.assertEqual(active2["messages"][0]["content"], "Doc2 Question X")

    def test_08_cross_tenant_isolation(self) -> None:
        with self._pg_env():
            ui_state.init_session_state(user_id=self.alice_id)
            alice_doc = self._create_ready_doc_for_current_user("alice_secret.pdf", total_pages=3)
            alice_conv = ui_state.create_conversation(alice_doc)
            self._ask_mocked("Alice confidential question", alice_doc, alice_conv, page=1, answer_prefix="Alice secret")

            # Switch identity to Bob and reset session state
            ui_state.reset_user_session_state()
            self.current_user = self.bob_user
            ui_state.init_session_state(user_id=self.bob_id)

            self.assertNotIn(alice_conv["id"], self.session_state["conversations"])
            self.assertIsNone(ui_state.sync_conversation_from_db(alice_conv["id"], user_id=self.bob_id))
            self.assertFalse(ui_state.open_conversation(alice_conv["id"]))
            with self.assertRaises(db_repos.OwnershipViolationError):
                ui_state.append_message(alice_conv["id"], "user", "Bob tamper", user_id=self.bob_id)
            self.assertFalse(
                ui_state.remove_error_message(alice_conv["id"], msg_idx=1, user_id=self.bob_id)
            )
            with db_config.get_db_session() as session:
                self.assertEqual(
                    db_repos.list_messages_for_conversation(session, alice_conv["id"], self.bob_id),
                    [],
                )
                alice_msgs = db_repos.list_messages_for_conversation(
                    session, alice_conv["id"], self.alice_id
                )
            self.assertEqual(len(alice_msgs), 2)

    def test_09_citations_preserved_per_turn(self) -> None:
        with self._pg_env():
            ui_state.init_session_state(user_id=self.alice_id)
            doc = self._create_ready_doc_for_current_user("citations.pdf", total_pages=5)
            conv = ui_state.create_conversation(doc)

            for page in range(1, 6):
                self._ask_mocked(f"Cite page {page}", doc, conv, page=page, answer_prefix=f"Turn {page}")

            self.session_state.clear()
            ui_state.init_session_state(user_id=self.alice_id)
            reloaded = self.session_state["conversations"][conv["id"]]
            assistant_msgs = [m for m in reloaded["messages"] if m["role"] == "assistant"]
            self.assertEqual(len(assistant_msgs), 5)
            for idx, msg in enumerate(assistant_msgs, start=1):
                self.assertEqual(msg["sources"][0]["page"], idx)
                self.assertIn(f"Turn {idx}", msg["content"])

    def test_10_new_chat_preserves_previous_conversation(self) -> None:
        with self._pg_env():
            ui_state.init_session_state(user_id=self.alice_id)
            doc = self._create_ready_doc_for_current_user("new_chat.pdf", total_pages=5)
            conv1 = ui_state.create_conversation(doc)
            for i in range(1, 6):
                self._ask_mocked(f"Old Q{i}", doc, conv1, page=i, answer_prefix=f"Old A{i}")

            conv2 = ui_state.create_conversation(doc)
            self.assertNotEqual(conv2["id"], conv1["id"])
            self.assertEqual(conv2["messages"], [])
            self.assertEqual(ui_state.get_active_conversation()["id"], conv2["id"])

            # Previous 5-Q&A conversation remains intact in PostgreSQL and re-openable
            self.assertTrue(ui_state.open_conversation(conv1["id"]))
            reopened = ui_state.get_active_conversation()
            self.assertEqual(len(reopened["messages"]), 10)
            self.assertEqual(
                [m["content"] for m in reopened["messages"] if m["role"] == "user"],
                [f"Old Q{i}" for i in range(1, 6)],
            )

    def test_11_local_mode_backward_compatibility(self) -> None:
        local_state = _AttrSessionState()
        with ExitStack() as stack:
            stack.enter_context(mock.patch.dict(os.environ, {"APP_STORAGE_MODE": "local"}, clear=False))
            stack.enter_context(mock.patch.object(st, "session_state", local_state))
            ui_state.init_session_state()
            doc = {
                "document_id": "local_doc_1",
                "original_filename": "local.pdf",
                "total_pages": 3,
                "storage_dir": str(self.tmp_root / "local_storage"),
            }
            conv = ui_state.create_conversation(doc)
            for i in range(1, 5):
                self._ask_mocked(f"Local Q{i}", doc, conv, page=1, answer_prefix=f"Local A{i}")

            local_state.clear()
            ui_state.init_session_state()
            reloaded = local_state["conversations"][conv["id"]]
            self.assertEqual(len(reloaded["messages"]), 8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
