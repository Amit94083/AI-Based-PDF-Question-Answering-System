"""
Session state and conversation persistence helpers for PDF AI Assistant.
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import streamlit as st

from app_logging import get_logger

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONVERSATIONS_STORE = PROJECT_ROOT / "document_data" / "_chat_history.json"
APP_VERSION = "v1.0.0"

logger = get_logger("ui.state")

WELCOME_MESSAGE = (
    "Hello! I've analyzed your document. What would you like to know?"
)

SUGGESTED_QUESTIONS = [
    "Summarize this document.",
    "What are the key points?",
    "Explain the important concepts.",
    "Find specific information.",
    "Generate questions from this document.",
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_persisted_conversations() -> dict[str, dict[str, Any]]:
    store_path = Path(CONVERSATIONS_STORE)
    if not store_path.exists():
        return {}
    try:
        with open(store_path, "r", encoding="utf-8") as file:
            data = json.load(file)
        if isinstance(data, dict):
            return data
        logger.warning("Ignoring malformed conversation history root type: %s.", type(data).__name__)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to load persisted conversations (%s).", type(exc).__name__)
    return {}


def _save_persisted_conversations(conversations: dict[str, dict[str, Any]]) -> None:
    dest_path = Path(CONVERSATIONS_STORE)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(dest_path.parent),
            prefix=f".{dest_path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            json.dump(conversations, tmp_file, ensure_ascii=False, indent=2)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, dest_path)
    except Exception as exc:
        logger.error("Failed to persist conversation history atomically (%s).", type(exc).__name__)
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def init_session_state() -> None:
    """Initialize all Streamlit session state keys cleanly."""
    if "conversations" not in st.session_state:
        st.session_state.conversations = _load_persisted_conversations()

    defaults: dict[str, Any] = {
        "current_page": "Dashboard",
        "selected_document_id": None,
        "active_conversation_id": None,
        "viewer_page": {},
        "viewer_zoom": 1.0,
        "viewer_mode": "pdf",
        "retrieval_top_k": 4,
        "pending_question": None,
        "pending_retry_question": None,
        "confirm_clear_history": False,
        "history_search_query": "",
        "docs_search_query": "",
        "new_chat_notice": False,
        "pending_delete_doc_id": None,
        "workspace_right_tab": "chat",
        "workspace_layout_mode": "Split",
        "trigger_full_summary": False,
        "force_refresh_summary": False,
        "provider_live_status": {
            "gemini": "Not verified",
            "openrouter": "Not verified",
        },
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def get_conversations_sorted() -> list[dict[str, Any]]:
    """Return conversations sorted most-recent first."""
    convs = list(st.session_state.conversations.values())
    convs.sort(key=lambda item: item.get("updated_at", ""), reverse=True)
    return convs


def get_active_conversation() -> dict[str, Any] | None:
    """Return the currently active conversation dict if it exists."""
    conv_id = st.session_state.get("active_conversation_id")
    if not conv_id:
        return None
    return st.session_state.conversations.get(conv_id)


def clear_transient_workspace_actions() -> None:
    """Clear pending QA/summary triggers so they cannot leak across switches."""
    st.session_state.pending_question = None
    st.session_state.pending_retry_question = None
    st.session_state.trigger_full_summary = False
    st.session_state.force_refresh_summary = False


def sync_workspace_right_mode(doc_id: str | None, mode: str = "chat") -> None:
    """Keep workspace_right_tab synchronized and queue per-doc mode control sync."""
    normalized = "summary" if mode == "summary" else "chat"
    st.session_state.workspace_right_tab = normalized
    if doc_id:
        st.session_state["_sync_right_mode_doc"] = doc_id


def create_conversation(document: dict[str, Any]) -> dict[str, Any]:
    """Create and activate a new conversation bound to a document."""
    doc_id = document["document_id"]
    clear_transient_workspace_actions()
    conv_id = uuid.uuid4().hex[:12]
    now = _utc_now_iso()
    conv = {
        "id": conv_id,
        "title": f"New Chat · {document['original_filename']}",
        "document_id": doc_id,
        "document_name": document["original_filename"],
        "created_at": now,
        "updated_at": now,
        "messages": [],
    }
    st.session_state.conversations[conv_id] = conv
    st.session_state.active_conversation_id = conv_id
    st.session_state.selected_document_id = doc_id
    st.session_state["_sync_conv_switcher"] = True
    st.session_state.viewer_page.setdefault(doc_id, 1)
    sync_workspace_right_mode(doc_id, "chat")
    _save_persisted_conversations(st.session_state.conversations)
    return conv


def open_document_workspace(
    document: dict[str, Any],
    force_new_chat: bool = False,
) -> None:
    """Switch to Document Workspace for the selected PDF."""
    doc_id = document["document_id"]
    prev_doc_id = st.session_state.get("selected_document_id")
    prev_conv_id = st.session_state.get("active_conversation_id")

    if force_new_chat:
        create_conversation(document)
        st.session_state.current_page = "Workspace"
        return

    # Re-use most recent conversation for this document if one exists
    matching = [
        conv
        for conv in get_conversations_sorted()
        if conv.get("document_id") == doc_id
    ]
    target_conv_id = matching[0]["id"] if matching else None
    if prev_doc_id != doc_id or (target_conv_id is not None and prev_conv_id != target_conv_id):
        clear_transient_workspace_actions()

    st.session_state.selected_document_id = doc_id
    st.session_state.current_page = "Workspace"
    st.session_state.viewer_page.setdefault(doc_id, 1)

    if matching:
        st.session_state.active_conversation_id = matching[0]["id"]
        st.session_state["_sync_conv_switcher"] = True
        sync_workspace_right_mode(doc_id, "chat")
    else:
        create_conversation(document)


def open_conversation(conv_id: str) -> bool:
    """Open an existing conversation inside the Document Workspace."""
    conv = st.session_state.conversations.get(conv_id)
    if not conv:
        return False
    prev_conv_id = st.session_state.get("active_conversation_id")
    prev_doc_id = st.session_state.get("selected_document_id")
    target_doc_id = conv.get("document_id")

    if prev_conv_id != conv_id or prev_doc_id != target_doc_id:
        clear_transient_workspace_actions()

    st.session_state.active_conversation_id = conv_id
    st.session_state.selected_document_id = target_doc_id
    st.session_state.current_page = "Workspace"
    st.session_state["_sync_conv_switcher"] = True
    sync_workspace_right_mode(target_doc_id, "chat")
    if target_doc_id:
        st.session_state.viewer_page.setdefault(target_doc_id, 1)
    return True


def append_message(
    conv_id: str,
    role: str,
    content: str,
    sources: list[dict[str, Any]] | None = None,
    provider: str | None = None,
    is_error: bool = False,
) -> None:
    """Append a message to a conversation and persist it."""
    conv = st.session_state.conversations.get(conv_id)
    if not conv:
        return

    now = _utc_now_iso()
    conv["messages"].append(
        {
            "role": role,
            "content": content,
            "sources": sources or [],
            "provider": provider,
            "is_error": bool(is_error),
            "timestamp": now,
        }
    )
    conv["updated_at"] = now

    # Auto-title conversation from the first user prompt
    if role == "user":
        user_msgs = [m for m in conv["messages"] if m.get("role") == "user"]
        if len(user_msgs) == 1:
            clean = " ".join(content.strip().split())
            conv["title"] = clean[:52] + ("..." if len(clean) > 52 else "")

    _save_persisted_conversations(st.session_state.conversations)


def delete_conversation(conv_id: str) -> None:
    """Delete a single conversation by ID."""
    if conv_id in st.session_state.conversations:
        del st.session_state.conversations[conv_id]
        if st.session_state.active_conversation_id == conv_id:
            st.session_state.active_conversation_id = None
        _save_persisted_conversations(st.session_state.conversations)


def delete_conversations_for_document(doc_id: str) -> None:
    """Remove conversations tied to a deleted document."""
    to_remove = [
        cid
        for cid, conv in st.session_state.conversations.items()
        if conv.get("document_id") == doc_id
    ]
    for cid in to_remove:
        del st.session_state.conversations[cid]
    if st.session_state.active_conversation_id in to_remove:
        st.session_state.active_conversation_id = None
    if to_remove:
        _save_persisted_conversations(st.session_state.conversations)


def clear_all_conversations() -> None:
    """Delete all conversations from memory and disk."""
    st.session_state.conversations = {}
    st.session_state.active_conversation_id = None
    _save_persisted_conversations({})


def set_viewer_page(doc_id: str, page_number: int, total_pages: int) -> None:
    """Clamp and set the current page for the PDF viewer and its input widget."""
    clamped = max(1, min(int(page_number), max(1, int(total_pages))))
    st.session_state.viewer_page[doc_id] = clamped
    st.session_state[f"pdf_page_num_{doc_id}"] = clamped


def navigate_to_citation_page(doc_id: str, page_number: int, total_pages: int) -> None:
    """Navigate to a cited page and switch Chat-only layout to Split so the PDF is visible."""
    if st.session_state.get("workspace_layout_mode") == "Chat":
        st.session_state.workspace_layout_mode = "Split"
    set_viewer_page(doc_id, page_number, total_pages)
