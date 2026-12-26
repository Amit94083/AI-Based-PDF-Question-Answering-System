"""
Session state and conversation persistence helpers for PDF AI Assistant.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import streamlit as st

CONVERSATIONS_STORE = Path("document_data") / "_chat_history.json"
APP_VERSION = "v1.0.0"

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
    if not CONVERSATIONS_STORE.exists():
        return {}
    try:
        with open(CONVERSATIONS_STORE, "r", encoding="utf-8") as file:
            data = json.load(file)
        if isinstance(data, dict):
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {}


def _save_persisted_conversations(conversations: dict[str, dict[str, Any]]) -> None:
    CONVERSATIONS_STORE.parent.mkdir(parents=True, exist_ok=True)
    with open(CONVERSATIONS_STORE, "w", encoding="utf-8") as file:
        json.dump(conversations, file, ensure_ascii=False, indent=2)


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
        "confirm_clear_history": False,
        "history_search_query": "",
        "docs_search_query": "",
        "new_chat_notice": False,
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


def create_conversation(document: dict[str, Any]) -> dict[str, Any]:
    """Create and activate a new conversation bound to a document."""
    conv_id = uuid.uuid4().hex[:12]
    now = _utc_now_iso()
    conv = {
        "id": conv_id,
        "title": f"New Chat · {document['original_filename']}",
        "document_id": document["document_id"],
        "document_name": document["original_filename"],
        "created_at": now,
        "updated_at": now,
        "messages": [],
    }
    st.session_state.conversations[conv_id] = conv
    st.session_state.active_conversation_id = conv_id
    st.session_state.selected_document_id = document["document_id"]
    st.session_state.viewer_page.setdefault(document["document_id"], 1)
    _save_persisted_conversations(st.session_state.conversations)
    return conv


def open_document_workspace(
    document: dict[str, Any],
    force_new_chat: bool = False,
) -> None:
    """Switch to Document Workspace for the selected PDF."""
    doc_id = document["document_id"]
    st.session_state.selected_document_id = doc_id
    st.session_state.current_page = "Workspace"
    st.session_state.viewer_page.setdefault(doc_id, 1)

    if force_new_chat:
        create_conversation(document)
        return

    # Re-use most recent conversation for this document if one exists
    matching = [
        conv
        for conv in get_conversations_sorted()
        if conv.get("document_id") == doc_id
    ]
    if matching:
        st.session_state.active_conversation_id = matching[0]["id"]
    else:
        create_conversation(document)


def open_conversation(conv_id: str) -> bool:
    """Open an existing conversation inside the Document Workspace."""
    conv = st.session_state.conversations.get(conv_id)
    if not conv:
        return False
    st.session_state.active_conversation_id = conv_id
    st.session_state.selected_document_id = conv.get("document_id")
    st.session_state.current_page = "Workspace"
    if conv.get("document_id"):
        st.session_state.viewer_page.setdefault(conv["document_id"], 1)
    return True


def append_message(
    conv_id: str,
    role: str,
    content: str,
    sources: list[dict[str, Any]] | None = None,
    provider: str | None = None,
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
