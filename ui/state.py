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
from db.config import get_db_session, is_postgres_mode
from db.repositories import (
    OwnershipViolationError,
    clear_conversations_for_user,
    create_conversation_for_user,
    create_message_for_user,
    delete_conversation_for_user,
    delete_conversations_for_document_for_user,
    delete_error_message_for_user,
    get_conversation_for_user,
    get_document_for_user,
    list_conversations_for_user,
    list_messages_for_conversation,
    update_conversation_title_for_user,
)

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


def _resolve_active_pg_user_id(explicit_user_id: uuid.UUID | str | None = None) -> uuid.UUID:
    """
    Resolve and enforce the authoritative authenticated PostgreSQL user UUID.
    Always verifies identity via `require_authenticated_user()`.
    Rejects malformed or mismatched `explicit_user_id` values and never trusts
    `st.session_state` for user identity or ownership.
    """
    from auth.service import AuthError, require_authenticated_user

    authenticated_uid = require_authenticated_user().id
    if explicit_user_id is not None:
        try:
            parsed_uid = (
                explicit_user_id
                if isinstance(explicit_user_id, uuid.UUID)
                else uuid.UUID(str(explicit_user_id).strip())
            )
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("Invalid user identifier format.") from exc
        if parsed_uid != authenticated_uid:
            raise AuthError("Supplied user_id does not match the authenticated user.")
    return authenticated_uid


def _serialize_db_message(msg: Any) -> dict[str, Any]:
    """Serialize a persisted ORM Message into the UI session dict format."""
    return {
        "id": str(msg.id),
        "role": msg.role,
        "content": msg.content,
        "sources": list(msg.sources_json or []),
        "provider": msg.provider,
        "is_error": bool(msg.is_error),
        "timestamp": msg.created_at.isoformat(),
    }


def _serialize_db_conversation(
    conv: Any,
    doc_name: str,
    msgs: list[Any],
) -> dict[str, Any]:
    """Serialize a persisted ORM Conversation and all ordered messages."""
    cid = conv.id.hex
    return {
        "id": cid,
        "title": conv.title,
        "document_id": conv.document_id.hex,
        "document_name": doc_name,
        "user_id": str(conv.user_id),
        "created_at": conv.created_at.isoformat(),
        "updated_at": conv.updated_at.isoformat(),
        "messages": [_serialize_db_message(msg) for msg in msgs],
    }


def _load_user_conversations_from_db(user_id: uuid.UUID) -> dict[str, dict[str, Any]]:
    """Load all conversations and ordered messages strictly belonging to `user_id`."""
    loaded: dict[str, dict[str, Any]] = {}
    with get_db_session() as session:
        doc_names: dict[uuid.UUID, str] = {}
        offset = 0
        page_size = 200
        while True:
            convs = list_conversations_for_user(
                session,
                user_id,
                limit=page_size,
                offset=offset,
            )
            if not convs:
                break
            for conv in convs:
                if conv.document_id not in doc_names:
                    doc = get_document_for_user(session, conv.document_id, user_id)
                    doc_names[conv.document_id] = (
                        doc.original_filename if doc is not None else "Document"
                    )
                msgs = list_messages_for_conversation(session, conv.id, user_id)
                serialized = _serialize_db_conversation(
                    conv,
                    doc_names[conv.document_id],
                    msgs,
                )
                loaded[serialized["id"]] = serialized
            if len(convs) < page_size:
                break
            offset += len(convs)
    return loaded


def sync_conversation_from_db(
    conv_id: str,
    user_id: uuid.UUID | str | None = None,
) -> dict[str, Any] | None:
    """Reload one owned conversation and all its messages from PostgreSQL."""
    if not is_postgres_mode():
        convs = st.session_state.get("conversations")
        if isinstance(convs, dict):
            return convs.get(conv_id)
        return None

    uid = _resolve_active_pg_user_id(user_id)
    canonical_conv_id = _normalize_pg_uuid(conv_id)
    if canonical_conv_id is None:
        return None

    with get_db_session() as session:
        db_conv = get_conversation_for_user(session, canonical_conv_id, uid)
        if db_conv is None:
            convs = st.session_state.get("conversations")
            if isinstance(convs, dict):
                convs.pop(canonical_conv_id, None)
            return None
        doc = get_document_for_user(session, db_conv.document_id, uid)
        doc_name = doc.original_filename if doc is not None else "Document"
        msgs = list_messages_for_conversation(session, db_conv.id, uid)
        serialized = _serialize_db_conversation(db_conv, doc_name, msgs)

    convs = st.session_state.get("conversations")
    if not isinstance(convs, dict):
        convs = {}
        st.session_state.conversations = convs
    convs[serialized["id"]] = serialized
    st.session_state["_conversations_owner_id"] = str(uid)
    return serialized


def _normalize_pg_uuid(raw_id: Any) -> str | None:
    """Normalize a UUID string/object to lowercase 32-char canonical hex, or return None."""
    if raw_id is None or isinstance(raw_id, bool):
        return None
    try:
        text = str(raw_id).strip()
        if not text:
            return None
        return uuid.UUID(text).hex
    except (ValueError, TypeError, AttributeError):
        return None


def _clear_conversation_widget_keys(conv_id: str) -> None:
    """Remove per-conversation widget keys without clearing unrelated global state."""
    exact_keys = {
        f"chat_text_input_{conv_id}",
        f"chat_input_form_{conv_id}",
        f"recent_conv_{conv_id}",
        f"hist_open_{conv_id}",
        f"hist_del_{conv_id}",
    }
    prefixes = (
        f"suggest_{conv_id}_",
        f"retry_qa_{conv_id}_",
        f"src_jump_{conv_id}_",
        f"sum_src_jump_{conv_id}_",
    )
    for key in list(st.session_state.keys()):
        if isinstance(key, str) and (key in exact_keys or key.startswith(prefixes)):
            st.session_state.pop(key, None)


def _clear_all_conversation_widget_state() -> None:
    """Remove transient QA actions and per-conversation widget keys cleanly."""
    clear_transient_workspace_actions()
    st.session_state.pop("_sync_conv_switcher", None)
    st.session_state.pop("confirm_clear_history", None)
    conv_prefixes = (
        "workspace_conv_switcher_",
        "chat_text_input_",
        "chat_input_form_",
        "suggest_",
        "retry_qa_",
        "src_jump_",
        "sum_src_jump_",
        "recent_conv_",
        "hist_open_",
        "hist_del_",
    )
    for key in list(st.session_state.keys()):
        if isinstance(key, str) and key.startswith(conv_prefixes):
            st.session_state.pop(key, None)


def reset_user_session_state() -> None:
    """Clear all user-scoped Streamlit session state keys cleanly on logout or user switch."""
    fixed_keys = (
        "conversations",
        "_conversations_owner_id",
        "current_page",
        "selected_document_id",
        "active_conversation_id",
        "viewer_page",
        "viewer_zoom",
        "viewer_mode",
        "retrieval_top_k",
        "pending_question",
        "pending_retry_question",
        "confirm_clear_history",
        "history_search_query",
        "history_search_box",
        "docs_search_query",
        "docs_filter_input",
        "docs_refresh_status",
        "docs_open_jobs",
        "docs_live_prev_active",
        "jobs_status_filter",
        "jobs_type_filter",
        "jobs_refresh_btn",
        "jobs_live_prev_active",
        "dash_jobs_refresh",
        "dash_open_jobs",
        "dash_live_prev_active",
        "new_chat_notice",
        "upload_queued_notice",
        "pending_delete_doc_id",
        "workspace_right_tab",
        "workspace_layout_mode",
        "workspace_doc_switcher",
        "trigger_full_summary",
        "force_refresh_summary",
        "provider_live_status",
        "dashboard_pdf_uploader",
        "dashboard_pdf_uploader_process_btn",
        "documents_page_uploader",
        "documents_page_uploader_process_btn",
        "dash_view_all_docs",
        "sidebar_new_chat",
        "sidebar_active_nav",
        "sidebar_active_conv",
        "sidebar_sign_out",
        "settings_verify_providers",
        "settings_retrieval_top_k",
        "settings_viewer_zoom",
        "settings_clear_btn",
        "settings_clear_confirm",
        "settings_clear_cancel",
        "_sync_right_mode_doc",
        "_sync_conv_switcher",
        "_processed_message_requests",
        "_processed_qa_requests",
        "_pdf_viewer_page",
        "_pdf_viewer_zoom",
        "_auth_identity_key",
    )
    for key in fixed_keys:
        st.session_state.pop(key, None)

    dynamic_prefixes = (
        "ws_mode_seg_",
        "ws_",
        "pdf_page_num_",
        "pdf_",
        "workspace_conv_switcher_",
        "chat_text_input_",
        "chat_input_form_",
        "src_jump_",
        "sum_src_jump_",
        "sum_ref_jump_",
        "batch_jump_",
        "suggest_",
        "retry_qa_",
        "retry_reduce_sum_",
        "resume_sum_",
        "start_sum_",
        "regen_sum_",
        "sum_cancel_",
        "sum_retry_",
        "sum_refresh_",
        "job_",
        "jobs_",
        "recent_conv_",
        "hist_",
        "dash_",
        "doc_card_",
        "nav_",
    )
    for key in list(st.session_state.keys()):
        if isinstance(key, str) and key.startswith(dynamic_prefixes):
            st.session_state.pop(key, None)


def init_session_state(user_id: uuid.UUID | str | None = None) -> None:
    """Initialize all Streamlit session state keys cleanly."""
    if is_postgres_mode():
        uid = _resolve_active_pg_user_id(user_id)
        owner_marker = str(uid)
        if (
            "conversations" not in st.session_state
            or st.session_state.get("_conversations_owner_id") != owner_marker
        ):
            st.session_state.conversations = _load_user_conversations_from_db(uid)
            st.session_state["_conversations_owner_id"] = owner_marker
    elif "conversations" not in st.session_state:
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
        "pending_question_id": None,
        "pending_retry_question": None,
        "pending_retry_id": None,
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
    convs = st.session_state.get("conversations")
    if not isinstance(convs, dict):
        convs = {}
        st.session_state.conversations = convs
    if is_postgres_mode():
        canonical = _normalize_pg_uuid(conv_id)
        if canonical is None:
            return None
        if canonical != conv_id:
            st.session_state.active_conversation_id = canonical
        conv = convs.get(canonical)
        if conv is None:
            return sync_conversation_from_db(canonical)
        return conv
    return convs.get(conv_id)


def clear_transient_workspace_actions() -> None:
    """Clear pending QA/summary triggers so they cannot leak across switches."""
    st.session_state.pending_question = None
    st.session_state.pending_question_id = None
    st.session_state.pending_retry_question = None
    st.session_state.pending_retry_id = None
    st.session_state.trigger_full_summary = False
    st.session_state.force_refresh_summary = False


def sync_workspace_right_mode(doc_id: str | None, mode: str = "chat") -> None:
    """Keep workspace_right_tab synchronized and queue per-doc mode control sync."""
    normalized = "summary" if mode == "summary" else "chat"
    st.session_state.workspace_right_tab = normalized
    if doc_id:
        st.session_state["_sync_right_mode_doc"] = doc_id


def create_conversation(
    document: dict[str, Any],
    user_id: uuid.UUID | str | None = None,
) -> dict[str, Any]:
    """Create and activate a new conversation bound to a document."""
    doc_id = document["document_id"]
    clear_transient_workspace_actions()
    now = _utc_now_iso()
    title = f"New Chat · {document['original_filename']}"

    if is_postgres_mode():
        uid = _resolve_active_pg_user_id(user_id)
        normalized_doc_id = _normalize_pg_uuid(doc_id)
        if normalized_doc_id is None:
            raise ValueError("Invalid document ID format.")
        conv_uuid = uuid.uuid4()
        conv_id = conv_uuid.hex
        with get_db_session() as session:
            db_conv = create_conversation_for_user(
                session,
                user_id=uid,
                document_id=normalized_doc_id,
                title=title,
                conversation_id=conv_uuid,
            )
            now = db_conv.created_at.isoformat()
        conv = {
            "id": conv_id,
            "title": title,
            "document_id": normalized_doc_id,
            "document_name": document["original_filename"],
            "user_id": str(uid),
            "created_at": now,
            "updated_at": now,
            "messages": [],
        }
        st.session_state.conversations[conv_id] = conv
        st.session_state.active_conversation_id = conv_id
        st.session_state.selected_document_id = normalized_doc_id
        st.session_state["_sync_conv_switcher"] = True
        st.session_state.viewer_page.setdefault(normalized_doc_id, 1)
        sync_workspace_right_mode(normalized_doc_id, "chat")
        return conv

    conv_id = uuid.uuid4().hex[:12]
    conv = {
        "id": conv_id,
        "title": title,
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
    raw_doc_id = document["document_id"]
    doc_id = (_normalize_pg_uuid(raw_doc_id) or raw_doc_id) if is_postgres_mode() else raw_doc_id
    prev_doc_id = st.session_state.get("selected_document_id")
    prev_doc_cmp = (_normalize_pg_uuid(prev_doc_id) or prev_doc_id) if is_postgres_mode() else prev_doc_id
    prev_conv_id = st.session_state.get("active_conversation_id")
    prev_conv_cmp = (
        (_normalize_pg_uuid(prev_conv_id) or prev_conv_id) if is_postgres_mode() else prev_conv_id
    )

    if force_new_chat:
        create_conversation(document)
        st.session_state.current_page = "Workspace"
        return

    # Re-use most recent conversation for this document if one exists
    matching = [
        conv
        for conv in get_conversations_sorted()
        if (
            (_normalize_pg_uuid(conv.get("document_id")) == doc_id)
            if is_postgres_mode()
            else (conv.get("document_id") == doc_id)
        )
    ]
    target_conv_id = matching[0]["id"] if matching else None
    if prev_doc_cmp != doc_id or (target_conv_id is not None and prev_conv_cmp != target_conv_id):
        clear_transient_workspace_actions()

    st.session_state.selected_document_id = doc_id
    st.session_state.current_page = "Workspace"
    st.session_state.viewer_page.setdefault(doc_id, 1)

    if matching:
        if is_postgres_mode():
            synced = sync_conversation_from_db(matching[0]["id"])
            st.session_state.active_conversation_id = (
                synced["id"] if synced is not None else matching[0]["id"]
            )
        else:
            st.session_state.active_conversation_id = matching[0]["id"]
        st.session_state["_sync_conv_switcher"] = True
        sync_workspace_right_mode(doc_id, "chat")
    else:
        create_conversation(document)


def open_conversation(conv_id: str) -> bool:
    """Open an existing conversation inside the Document Workspace."""
    if is_postgres_mode():
        conv = sync_conversation_from_db(conv_id)
        if not conv:
            return False
        canonical_conv_id = conv["id"]
        target_doc_id = conv.get("document_id")
    else:
        canonical_conv_id = conv_id
        conv = st.session_state.conversations.get(canonical_conv_id)
        if not conv:
            return False
        target_doc_id = conv.get("document_id")

    prev_conv_id = st.session_state.get("active_conversation_id")
    prev_doc_id = st.session_state.get("selected_document_id")

    if prev_conv_id != canonical_conv_id or prev_doc_id != target_doc_id:
        clear_transient_workspace_actions()

    st.session_state.active_conversation_id = canonical_conv_id
    st.session_state.selected_document_id = target_doc_id
    st.session_state.current_page = "Workspace"
    st.session_state["_sync_conv_switcher"] = True
    sync_workspace_right_mode(target_doc_id, "chat")
    if target_doc_id:
        st.session_state.viewer_page.setdefault(target_doc_id, 1)
    return True


def _record_processed_request(request_key: str) -> bool:
    """Return True if `request_key` is new and mark it processed; False if duplicate."""
    processed = st.session_state.get("_processed_message_requests")
    if not isinstance(processed, dict):
        processed = {}
        st.session_state["_processed_message_requests"] = processed
    if request_key in processed:
        return False
    if len(processed) >= 200:
        oldest_key = next(iter(processed))
        processed.pop(oldest_key, None)
    processed[request_key] = True
    return True


def append_message(
    conv_id: str,
    role: str,
    content: str,
    sources: list[dict[str, Any]] | None = None,
    provider: str | None = None,
    is_error: bool = False,
    user_id: uuid.UUID | str | None = None,
    request_id: str | None = None,
) -> dict[str, Any] | None:
    """Append a message to a conversation and persist it without duplicating retries/reruns."""
    now = _utc_now_iso()

    if is_postgres_mode():
        uid = _resolve_active_pg_user_id(user_id)
        canonical_conv_id = _normalize_pg_uuid(conv_id)
        if canonical_conv_id is None:
            raise ValueError("Invalid conversation ID format.")

        if request_id:
            dedup_key = f"pg:{canonical_conv_id}:{role}:{request_id}"
            if not _record_processed_request(dedup_key):
                return None

        new_title: str | None = None
        msg_payload: dict[str, Any]
        with get_db_session() as session:
            owned_conv = get_conversation_for_user(session, canonical_conv_id, uid)
            if owned_conv is None:
                raise OwnershipViolationError(
                    "Conversation does not exist or belongs to another user."
                )

            prior_msgs = list_messages_for_conversation(session, canonical_conv_id, uid)
            if role == "user" and not any(m.role == "user" for m in prior_msgs):
                clean = " ".join(content.strip().split())
                new_title = clean[:52] + ("..." if len(clean) > 52 else "")

            db_msg = create_message_for_user(
                session,
                user_id=uid,
                conversation_id=canonical_conv_id,
                role=role,
                content=content,
                sources_json=sources or [],
                provider=provider,
                is_error=bool(is_error),
            )
            now = db_msg.created_at.isoformat()
            msg_payload = _serialize_db_message(db_msg)
            if new_title is not None:
                update_conversation_title_for_user(session, canonical_conv_id, uid, new_title)

        convs = st.session_state.get("conversations")
        if not isinstance(convs, dict) or canonical_conv_id not in convs:
            synced = sync_conversation_from_db(canonical_conv_id, user_id=uid)
            if synced and new_title is not None:
                st.session_state["_sync_conv_switcher"] = True
            return msg_payload

        conv = convs[canonical_conv_id]
        existing_ids = {m.get("id") for m in conv.get("messages", []) if m.get("id")}
        if msg_payload["id"] not in existing_ids:
            conv["messages"].append(msg_payload)
        conv["updated_at"] = now
        if new_title is not None:
            conv["title"] = new_title
            st.session_state["_sync_conv_switcher"] = True
        return msg_payload

    conv = st.session_state.conversations.get(conv_id)
    if not conv:
        return None

    if request_id:
        dedup_key = f"local:{conv_id}:{role}:{request_id}"
        if not _record_processed_request(dedup_key):
            return None

    new_title = None
    existing_user_msgs = [m for m in conv["messages"] if m.get("role") == "user"]
    if role == "user" and len(existing_user_msgs) == 0:
        clean = " ".join(content.strip().split())
        new_title = clean[:52] + ("..." if len(clean) > 52 else "")

    msg_payload = {
        "id": uuid.uuid4().hex,
        "role": role,
        "content": content,
        "sources": sources or [],
        "provider": provider,
        "is_error": bool(is_error),
        "timestamp": now,
    }
    conv["messages"].append(msg_payload)
    conv["updated_at"] = now

    if new_title is not None:
        conv["title"] = new_title
        st.session_state["_sync_conv_switcher"] = True

    _save_persisted_conversations(st.session_state.conversations)
    return msg_payload


def remove_error_message(
    conv_id: str,
    *,
    message_id: str | None = None,
    msg_idx: int | None = None,
    user_id: uuid.UUID | str | None = None,
) -> bool:
    """Remove a failed (`is_error=True`) assistant message cleanly before retrying."""
    convs = st.session_state.get("conversations")
    if not isinstance(convs, dict):
        return False

    canonical_id = (_normalize_pg_uuid(conv_id) or conv_id) if is_postgres_mode() else conv_id
    conv = convs.get(canonical_id)
    if not conv:
        return False

    msgs = conv.get("messages", [])
    target_idx: int | None = None
    target_msg: dict[str, Any] | None = None
    if message_id:
        for idx, item in enumerate(msgs):
            if item.get("id") == str(message_id):
                target_idx = idx
                target_msg = item
                break
    elif msg_idx is not None and 0 <= msg_idx < len(msgs):
        target_idx = msg_idx
        target_msg = msgs[msg_idx]

    if target_msg is None or not target_msg.get("is_error"):
        return False

    if is_postgres_mode():
        uid = _resolve_active_pg_user_id(user_id)
        db_msg_id = message_id or target_msg.get("id")
        if db_msg_id and _normalize_pg_uuid(db_msg_id) is not None:
            with get_db_session() as session:
                delete_error_message_for_user(
                    session,
                    user_id=uid,
                    conversation_id=canonical_id,
                    message_id=db_msg_id,
                )
        sync_conversation_from_db(canonical_id, user_id=uid)
        return True

    if target_idx is not None:
        msgs.pop(target_idx)
        _save_persisted_conversations(convs)
        return True
    return False


def delete_conversation(
    conv_id: str,
    user_id: uuid.UUID | str | None = None,
) -> bool:
    """Delete a single conversation by ID."""
    convs = st.session_state.get("conversations")
    if not isinstance(convs, dict):
        convs = {}
        st.session_state.conversations = convs

    if is_postgres_mode():
        uid = _resolve_active_pg_user_id(user_id)
        canonical_conv_id = _normalize_pg_uuid(conv_id)
        if canonical_conv_id is None:
            return False

        with get_db_session() as session:
            deleted = delete_conversation_for_user(session, canonical_conv_id, uid)

        if deleted:
            convs.pop(canonical_conv_id, None)
            _clear_conversation_widget_keys(canonical_conv_id)
            active_cid = st.session_state.get("active_conversation_id")
            if active_cid == canonical_conv_id or _normalize_pg_uuid(active_cid) == canonical_conv_id:
                st.session_state.active_conversation_id = None
        return deleted

    if conv_id in convs:
        del convs[conv_id]
        _clear_conversation_widget_keys(conv_id)
        if st.session_state.get("active_conversation_id") == conv_id:
            st.session_state.active_conversation_id = None
        _save_persisted_conversations(convs)
        return True
    return False


def delete_conversations_for_document(
    doc_id: str,
    user_id: uuid.UUID | str | None = None,
) -> int:
    """Remove conversations tied to a deleted document."""
    convs = st.session_state.get("conversations")
    if not isinstance(convs, dict):
        convs = {}
        st.session_state.conversations = convs

    if is_postgres_mode():
        uid = _resolve_active_pg_user_id(user_id)
        normalized_doc = _normalize_pg_uuid(doc_id)
        if normalized_doc is None:
            return 0

        with get_db_session() as session:
            deleted_count = delete_conversations_for_document_for_user(session, normalized_doc, uid)

        to_remove = [
            cid
            for cid, conv in convs.items()
            if _normalize_pg_uuid(conv.get("document_id")) == normalized_doc
            or conv.get("document_id") == doc_id
        ]
        for cid in to_remove:
            del convs[cid]
            _clear_conversation_widget_keys(cid)
        active_cid = st.session_state.get("active_conversation_id")
        if active_cid in to_remove or _normalize_pg_uuid(active_cid) in to_remove:
            st.session_state.active_conversation_id = None
        st.session_state.pop(f"workspace_conv_switcher_{normalized_doc}", None)
        st.session_state.pop(f"ws_mode_seg_{normalized_doc}", None)
        clear_document_workspace_state(normalized_doc)
        return deleted_count

    to_remove = [
        cid
        for cid, conv in convs.items()
        if conv.get("document_id") == doc_id
    ]
    for cid in to_remove:
        del convs[cid]
        _clear_conversation_widget_keys(cid)
    if st.session_state.get("active_conversation_id") in to_remove:
        st.session_state.active_conversation_id = None
    st.session_state.pop(f"workspace_conv_switcher_{doc_id}", None)
    st.session_state.pop(f"ws_mode_seg_{doc_id}", None)
    clear_document_workspace_state(doc_id)
    if to_remove:
        _save_persisted_conversations(convs)
    return len(to_remove)


def clear_document_workspace_state(doc_id: str | None) -> None:
    """Remove per-document viewer, summary, switcher, and selection state safely."""
    if not doc_id:
        return
    candidates = {str(doc_id)}
    norm = _normalize_pg_uuid(doc_id)
    if norm:
        candidates.add(norm)

    viewer_pages = st.session_state.get("viewer_page")
    if isinstance(viewer_pages, dict):
        for cand in candidates:
            viewer_pages.pop(cand, None)

    exact_keys: set[str] = set()
    prefix_keys: tuple[str, ...] = tuple(
        prefix
        for cand in candidates
        for prefix in (
            f"sum_cancel_{cand}_",
            f"sum_retry_{cand}_",
            f"sum_refresh_{cand}_",
            f"ws_summarize_entire_doc_{cand}",
        )
    )
    for cand in candidates:
        exact_keys.update(
            {
                f"pdf_page_num_{cand}",
                f"pdf_prev_{cand}",
                f"pdf_next_{cand}",
                f"pdf_zout_{cand}",
                f"pdf_zin_{cand}",
                f"pdf_view_mode_{cand}",
                f"workspace_conv_switcher_{cand}",
                f"ws_mode_seg_{cand}",
                f"start_sum_{cand}",
                f"regen_sum_{cand}",
                f"resume_sum_{cand}",
                f"retry_reduce_sum_{cand}",
            }
        )

    for key in list(st.session_state.keys()):
        if isinstance(key, str) and (key in exact_keys or (prefix_keys and key.startswith(prefix_keys))):
            st.session_state.pop(key, None)

    sel_id = st.session_state.get("selected_document_id")
    if sel_id in candidates or _normalize_pg_uuid(sel_id) in candidates:
        st.session_state.selected_document_id = None
        clear_transient_workspace_actions()
        st.session_state.pop("workspace_right_tab", None)
        st.session_state.pop("_sync_right_mode_doc", None)

    if st.session_state.get("workspace_doc_switcher") in candidates:
        st.session_state.pop("workspace_doc_switcher", None)

    pending_del = st.session_state.get("pending_delete_doc_id")
    if pending_del in candidates or _normalize_pg_uuid(pending_del) in candidates:
        st.session_state.pending_delete_doc_id = None


def reconcile_workspace_state(documents: list[dict[str, Any]]) -> dict[str, Any] | None:
    """
    Reconcile Workspace selection, active conversation, and cached state after
    document deletion, background status changes, or page refresh.
    """
    if not documents:
        prev_sel = st.session_state.get("selected_document_id")
        if prev_sel:
            clear_document_workspace_state(prev_sel)
        st.session_state.selected_document_id = None
        st.session_state.active_conversation_id = None
        st.session_state.pop("workspace_doc_switcher", None)
        clear_transient_workspace_actions()
        return None

    docs_by_id = {d["document_id"]: d for d in documents}
    prev_sel = st.session_state.get("selected_document_id")
    selected_id = prev_sel
    if selected_id not in docs_by_id and is_postgres_mode():
        norm_prev = _normalize_pg_uuid(prev_sel)
        for did in docs_by_id:
            if _normalize_pg_uuid(did) == norm_prev and norm_prev is not None:
                selected_id = did
                st.session_state.selected_document_id = did
                break

    if selected_id not in docs_by_id:
        if prev_sel:
            clear_document_workspace_state(prev_sel)
            if is_postgres_mode():
                uid = _resolve_active_pg_user_id()
                st.session_state.conversations = _load_user_conversations_from_db(uid)
                st.session_state["_conversations_owner_id"] = str(uid)
        clear_transient_workspace_actions()
        selected_id = documents[0]["document_id"]
        st.session_state.selected_document_id = selected_id
        st.session_state.pop("workspace_doc_switcher", None)

    convs = st.session_state.get("conversations")
    if not isinstance(convs, dict):
        convs = {}
        st.session_state.conversations = convs

    selected_cmp = (_normalize_pg_uuid(selected_id) or selected_id) if is_postgres_mode() else selected_id
    active_cid = st.session_state.get("active_conversation_id")
    canonical_active_cid = (
        (_normalize_pg_uuid(active_cid) or active_cid) if is_postgres_mode() and active_cid else active_cid
    )
    active_conv = convs.get(canonical_active_cid) if canonical_active_cid else None
    active_conv_doc_cmp = (
        (_normalize_pg_uuid(active_conv.get("document_id")) or active_conv.get("document_id"))
        if active_conv and is_postgres_mode()
        else (active_conv.get("document_id") if active_conv else None)
    )
    if active_conv is None or active_conv_doc_cmp != selected_cmp:
        matching = [
            conv
            for conv in get_conversations_sorted()
            if (
                (_normalize_pg_uuid(conv.get("document_id")) == selected_cmp)
                if is_postgres_mode()
                else (conv.get("document_id") == selected_cmp)
            )
        ]
        st.session_state.active_conversation_id = matching[0]["id"] if matching else None
        st.session_state["_sync_conv_switcher"] = True
        if prev_sel != selected_id or canonical_active_cid != st.session_state.active_conversation_id:
            clear_transient_workspace_actions()
    elif canonical_active_cid and canonical_active_cid != active_cid:
        st.session_state.active_conversation_id = canonical_active_cid

    return docs_by_id[selected_id]


def clear_all_conversations(user_id: uuid.UUID | str | None = None) -> None:
    """Delete all conversations from memory and active store."""
    if is_postgres_mode():
        uid = _resolve_active_pg_user_id(user_id)
        with get_db_session() as session:
            clear_conversations_for_user(session, uid)
        st.session_state.conversations = {}
        st.session_state.active_conversation_id = None
        _clear_all_conversation_widget_state()
        return

    st.session_state.conversations = {}
    st.session_state.active_conversation_id = None
    _clear_all_conversation_widget_state()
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
