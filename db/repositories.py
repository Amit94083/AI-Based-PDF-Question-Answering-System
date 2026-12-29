"""
Tenant-Aware Data Repositories (strictly decoupled from Streamlit UI).

Every document, conversation, message, and processing job query requires and
filters explicitly by `user_id` — no unscoped lookup functions exist here.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

from sqlalchemy import delete, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from db.models import (
    AuthSession,
    Conversation,
    Document,
    Message,
    ProcessingJob,
    UsageRecord,
    User,
    utc_now,
)


class OwnershipViolationError(PermissionError):
    """Raised when a caller attempts to attach or access a resource owned by another user."""


class IdentityConflictError(PermissionError):
    """Raised when an external OIDC identity collides with an existing different account."""


class InactiveUserError(PermissionError):
    """Raised when an authenticated identity resolves to a disabled user account."""


def _as_uuid(value: uuid.UUID | str) -> uuid.UUID:
    return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))


def _normalize_email(email: str) -> str:
    if not isinstance(email, str):
        raise ValueError("A valid email address is required.")
    clean_email = email.strip().lower()
    if (
        not clean_email
        or len(clean_email) > 255
        or any(ch.isspace() for ch in clean_email)
        or "@" not in clean_email
    ):
        raise ValueError("A valid email address is required.")
    local, domain = clean_email.split("@", 1)
    if not local or "." not in domain or domain.startswith(".") or domain.endswith("."):
        raise ValueError("A valid email address is required.")
    return clean_email


VALID_MESSAGE_ROLES = frozenset({"user", "assistant"})
MAX_MESSAGE_CONTENT_LENGTH = 100_000
MAX_MESSAGE_SOURCES_COUNT = 200
MAX_MESSAGE_SOURCES_BYTES = 200_000


def _validate_message_inputs(
    role: str,
    content: str,
    sources_json: list[dict[str, Any]] | None,
) -> tuple[str, str, list[dict[str, Any]]]:
    """Validate message role, string content bounds, and JSON-serializable dict list."""
    if not isinstance(role, str) or role not in VALID_MESSAGE_ROLES:
        raise ValueError("Unsupported message role. Expected 'user' or 'assistant'.")
    if not isinstance(content, str):
        raise ValueError("Message content must be a string.")
    if not content.strip():
        raise ValueError("Message content cannot be empty.")
    if len(content) > MAX_MESSAGE_CONTENT_LENGTH:
        raise ValueError(
            f"Message content exceeds maximum allowed length of {MAX_MESSAGE_CONTENT_LENGTH} characters."
        )

    if sources_json is None:
        normalized_sources: list[dict[str, Any]] = []
    else:
        if not isinstance(sources_json, list):
            raise ValueError("sources_json must be a list of dictionaries.")
        if len(sources_json) > MAX_MESSAGE_SOURCES_COUNT:
            raise ValueError(
                f"sources_json exceeds maximum of {MAX_MESSAGE_SOURCES_COUNT} entries."
            )
        normalized_sources = []
        for idx, entry in enumerate(sources_json):
            if not isinstance(entry, dict):
                raise ValueError(f"sources_json[{idx}] must be a dictionary.")
            normalized_sources.append(dict(entry))
        try:
            serialized = json.dumps(normalized_sources, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("sources_json contains non-JSON-serializable values.") from exc
        if len(serialized.encode("utf-8")) > MAX_MESSAGE_SOURCES_BYTES:
            raise ValueError("sources_json serialized payload exceeds allowed size.")

    return role, content, normalized_sources


def _normalize_identity_pair(auth_provider: str, external_subject: str) -> tuple[str, str]:
    if not isinstance(auth_provider, str) or not isinstance(external_subject, str):
        raise ValueError("auth_provider and external_subject must be non-empty strings.")
    clean_provider = auth_provider.strip().lower()
    clean_subject = external_subject.strip()
    if (
        not clean_provider
        or len(clean_provider) > 64
        or any(ch.isspace() for ch in clean_provider)
    ):
        raise ValueError("Invalid auth_provider value.")
    if not clean_subject or len(clean_subject) > 255:
        raise ValueError("Invalid external_subject value.")
    return clean_provider, clean_subject


# ==========================================
# USER REPOSITORY
# ==========================================

def create_user(
    session: Session,
    *,
    email: str,
    password_hash: str,
    full_name: str,
    role: str = "user",
    plan_tier: str = "free",
) -> User:
    """Create a new user with normalized lowercase email."""
    clean_email = (email or "").strip().lower()
    if not clean_email or "@" not in clean_email:
        raise ValueError("A valid email address is required.")
    user = User(
        email=clean_email,
        password_hash=password_hash,
        full_name=(full_name or "").strip(),
        role=role,
        plan_tier=plan_tier,
    )
    session.add(user)
    session.flush()
    return user


def get_user_by_id(session: Session, user_id: uuid.UUID | str) -> User | None:
    """Retrieve a user record by primary UUID."""
    return session.get(User, _as_uuid(user_id))


def get_user_by_email(session: Session, email: str) -> User | None:
    """Retrieve a user record by normalized email address."""
    clean_email = (email or "").strip().lower()
    if not clean_email:
        return None
    stmt = select(User).where(User.email == clean_email)
    return session.execute(stmt).scalar_one_or_none()


def get_user_by_identity(
    session: Session,
    auth_provider: str,
    external_subject: str,
) -> User | None:
    """
    Retrieve a user strictly by validated `(auth_provider, external_subject)`.
    Rejects malformed provider/subject values consistently via `_normalize_identity_pair()`.
    """
    clean_provider, clean_subject = _normalize_identity_pair(auth_provider, external_subject)
    stmt = select(User).where(
        User.auth_provider == clean_provider,
        User.external_subject == clean_subject,
    )
    return session.execute(stmt).scalar_one_or_none()


def get_or_provision_oidc_user(
    session: Session,
    auth_provider: str,
    external_subject: str,
    email: str,
    full_name: str = "",
    email_verified: bool = False,
) -> User:
    """
    Resolve an OIDC identity `(auth_provider, external_subject)` to one internal `User` UUID.

    - Never links an existing account solely because `email` matches.
    - Always assigns server-controlled defaults (`role='user'`, `plan_tier='free'`).
    - Handles concurrent provisioning races via savepoint + uniqueness constraints.
    - Rejects inactive accounts (`is_active=False`) and malformed claims.
    """
    clean_provider, clean_subject = _normalize_identity_pair(auth_provider, external_subject)
    clean_email = _normalize_email(email)
    if not isinstance(email_verified, bool):
        raise ValueError("email_verified must be a boolean.")
    clean_name = (full_name.strip() if isinstance(full_name, str) else "")[:120]
    if not clean_name:
        clean_name = clean_email.split("@", 1)[0][:120]

    existing = get_user_by_identity(session, clean_provider, clean_subject)
    if existing is not None:
        if not existing.is_active:
            raise InactiveUserError("User account is inactive.")
        return existing

    try:
        with session.begin_nested():
            user = User(
                email=clean_email,
                password_hash=None,
                auth_provider=clean_provider,
                external_subject=clean_subject,
                full_name=clean_name,
                role="user",
                plan_tier="free",
                is_active=True,
                email_verified=email_verified,
            )
            session.add(user)
            session.flush()
            return user
    except IntegrityError as exc:
        concurrent_user = get_user_by_identity(session, clean_provider, clean_subject)
        if concurrent_user is not None:
            if not concurrent_user.is_active:
                raise InactiveUserError("User account is inactive.") from exc
            return concurrent_user
        raise IdentityConflictError(
            "An account with this email already exists under a different identity."
        ) from exc


def revoke_user_sessions(session: Session, user_id: uuid.UUID | str) -> int:
    """Revoke all active `AuthSession` rows belonging strictly to `user_id`."""
    uid = _as_uuid(user_id)
    now = utc_now()
    stmt = (
        update(AuthSession)
        .where(AuthSession.user_id == uid, AuthSession.revoked_at.is_(None))
        .values(revoked_at=now)
    )
    result = session.execute(stmt)
    session.flush()
    return int(result.rowcount or 0)


# ==========================================
# DOCUMENT REPOSITORY (TENANT-SCOPED)
# ==========================================

def create_document(
    session: Session,
    *,
    user_id: uuid.UUID | str,
    original_filename: str,
    pdf_storage_key: str,
    file_size_bytes: int,
    sha256_hash: str,
    document_id: uuid.UUID | str | None = None,
    total_pages: int = 0,
    successful_pages: int = 0,
    failed_pages: int = 0,
    total_chunks: int = 0,
    status: str = "pending",
    index_storage_key: str | None = None,
    chunks_storage_key: str | None = None,
    extracted_text_key: str | None = None,
    summary_cache_key: str | None = None,
) -> Document:
    """Create a document strictly bound to `user_id`."""
    uid = _as_uuid(user_id)
    doc_kwargs: dict[str, Any] = {
        "user_id": uid,
        "original_filename": original_filename,
        "pdf_storage_key": pdf_storage_key,
        "index_storage_key": index_storage_key,
        "chunks_storage_key": chunks_storage_key,
        "extracted_text_key": extracted_text_key,
        "summary_cache_key": summary_cache_key,
        "file_size_bytes": int(file_size_bytes),
        "sha256_hash": sha256_hash,
        "total_pages": int(total_pages),
        "successful_pages": int(successful_pages),
        "failed_pages": int(failed_pages),
        "total_chunks": int(total_chunks),
        "status": status,
    }
    if document_id is not None:
        doc_kwargs["id"] = _as_uuid(document_id)

    doc = Document(**doc_kwargs)
    session.add(doc)
    session.flush()
    return doc


def get_document_for_user(
    session: Session,
    document_id: uuid.UUID | str,
    user_id: uuid.UUID | str,
) -> Document | None:
    """Retrieve a single document enforcing `(Document.id, Document.user_id)` match."""
    stmt = select(Document).where(
        Document.id == _as_uuid(document_id),
        Document.user_id == _as_uuid(user_id),
    )
    return session.execute(stmt).scalar_one_or_none()


def list_documents_for_user(
    session: Session,
    user_id: uuid.UUID | str,
    *,
    limit: int = 100,
    offset: int = 0,
) -> list[Document]:
    """List documents owned by `user_id`, ordered newest first."""
    stmt = (
        select(Document)
        .where(Document.user_id == _as_uuid(user_id))
        .order_by(Document.created_at.desc())
        .limit(limit)
        .offset(offset)
    )
    return list(session.execute(stmt).scalars().all())


# ==========================================
# CONVERSATION & MESSAGE REPOSITORIES
# ==========================================

def create_conversation_for_user(
    session: Session,
    *,
    user_id: uuid.UUID | str,
    document_id: uuid.UUID | str,
    title: str,
    conversation_id: uuid.UUID | str | None = None,
) -> Conversation:
    """
    Create a conversation under an owned document.
    Enforces ownership in Python AND via composite FK `(document_id, user_id)`.
    """
    uid = _as_uuid(user_id)
    did = _as_uuid(document_id)
    owned_doc = get_document_for_user(session, did, uid)
    if owned_doc is None:
        raise OwnershipViolationError("Document does not exist or belongs to another user.")

    kwargs: dict[str, Any] = {
        "user_id": uid,
        "document_id": did,
        "title": (title or "New Chat").strip()[:160],
    }
    if conversation_id is not None:
        kwargs["id"] = _as_uuid(conversation_id)

    conv = Conversation(**kwargs)
    session.add(conv)
    session.flush()
    return conv


def get_conversation_for_user(
    session: Session,
    conversation_id: uuid.UUID | str,
    user_id: uuid.UUID | str,
) -> Conversation | None:
    """Retrieve a single conversation enforcing `(Conversation.id, Conversation.user_id)` match."""
    stmt = select(Conversation).where(
        Conversation.id == _as_uuid(conversation_id),
        Conversation.user_id == _as_uuid(user_id),
    )
    return session.execute(stmt).scalar_one_or_none()


def list_conversations_for_user(
    session: Session,
    user_id: uuid.UUID | str,
    *,
    document_id: uuid.UUID | str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> list[Conversation]:
    """List conversations owned by `user_id`, optionally filtered by `document_id`."""
    stmt = select(Conversation).where(Conversation.user_id == _as_uuid(user_id))
    if document_id is not None:
        stmt = stmt.where(Conversation.document_id == _as_uuid(document_id))
    stmt = stmt.order_by(Conversation.updated_at.desc()).limit(limit).offset(offset)
    return list(session.execute(stmt).scalars().all())


def create_message_for_user(
    session: Session,
    *,
    user_id: uuid.UUID | str,
    conversation_id: uuid.UUID | str,
    role: str,
    content: str,
    sources_json: list[dict[str, Any]] | None = None,
    provider: str | None = None,
    retrieval_mode: str | None = None,
    is_error: bool = False,
) -> Message:
    """Append a validated message strictly inside a conversation owned by `user_id`."""
    clean_role, clean_content, normalized_sources = _validate_message_inputs(
        role,
        content,
        sources_json,
    )
    uid = _as_uuid(user_id)
    cid = _as_uuid(conversation_id)
    conv = get_conversation_for_user(session, cid, uid)
    if conv is None:
        raise OwnershipViolationError("Conversation does not exist or belongs to another user.")

    msg = Message(
        conversation_id=cid,
        user_id=uid,
        role=clean_role,
        content=clean_content,
        sources_json=normalized_sources,
        provider=provider,
        retrieval_mode=retrieval_mode,
        is_error=bool(is_error),
    )
    session.add(msg)
    conv.updated_at = utc_now()
    session.flush()
    return msg


def list_messages_for_conversation(
    session: Session,
    conversation_id: uuid.UUID | str,
    user_id: uuid.UUID | str,
) -> list[Message]:
    """List messages for a conversation only if owned by `user_id`."""
    stmt = (
        select(Message)
        .where(
            Message.conversation_id == _as_uuid(conversation_id),
            Message.user_id == _as_uuid(user_id),
        )
        .order_by(Message.created_at.asc())
    )
    return list(session.execute(stmt).scalars().all())


# ==========================================
# PROCESSING JOBS & USAGE REPOSITORIES
# ==========================================

def create_processing_job_for_user(
    session: Session,
    *,
    user_id: uuid.UUID | str,
    document_id: uuid.UUID | str,
    job_type: str,
    total_units: int = 0,
    status: str = "queued",
) -> ProcessingJob:
    """Create a processing job strictly bound to an owned document."""
    uid = _as_uuid(user_id)
    did = _as_uuid(document_id)
    owned_doc = get_document_for_user(session, did, uid)
    if owned_doc is None:
        raise OwnershipViolationError("Document does not exist or belongs to another user.")

    job = ProcessingJob(
        user_id=uid,
        document_id=did,
        job_type=job_type,
        status=status,
        total_units=int(total_units),
    )
    session.add(job)
    session.flush()
    return job


def list_processing_jobs_for_user(
    session: Session,
    user_id: uuid.UUID | str,
    *,
    document_id: uuid.UUID | str | None = None,
    status: str | None = None,
    limit: int = 100,
) -> list[ProcessingJob]:
    """List processing jobs owned by `user_id`."""
    stmt = select(ProcessingJob).where(ProcessingJob.user_id == _as_uuid(user_id))
    if document_id is not None:
        stmt = stmt.where(ProcessingJob.document_id == _as_uuid(document_id))
    if status is not None:
        stmt = stmt.where(ProcessingJob.status == status)
    stmt = stmt.order_by(ProcessingJob.created_at.desc()).limit(limit)
    return list(session.execute(stmt).scalars().all())


def record_usage_for_user(
    session: Session,
    *,
    user_id: uuid.UUID | str,
    action_type: str,
    units: int,
    document_id: uuid.UUID | str | None = None,
    provider: str | None = None,
) -> UsageRecord:
    """Persist an auditable tenant usage event."""
    uid = _as_uuid(user_id)
    did = _as_uuid(document_id) if document_id is not None else None
    if did is not None and get_document_for_user(session, did, uid) is None:
        raise OwnershipViolationError("Document does not exist or belongs to another user.")

    rec = UsageRecord(
        user_id=uid,
        document_id=did,
        action_type=action_type,
        units=int(units),
        provider=provider,
    )
    session.add(rec)
    session.flush()
    return rec


def delete_document_for_user(
    session: Session,
    document_id: uuid.UUID | str,
    user_id: uuid.UUID | str,
) -> bool:
    """Delete a document strictly owned by `user_id`."""
    stmt = delete(Document).where(
        Document.id == _as_uuid(document_id),
        Document.user_id == _as_uuid(user_id),
    )
    result = session.execute(stmt)
    session.flush()
    return int(result.rowcount or 0) > 0


def update_conversation_title_for_user(
    session: Session,
    conversation_id: uuid.UUID | str,
    user_id: uuid.UUID | str,
    title: str,
) -> bool:
    """Update title on a conversation strictly owned by `user_id`."""
    clean_title = (title or "New Chat").strip()[:160]
    stmt = (
        update(Conversation)
        .where(
            Conversation.id == _as_uuid(conversation_id),
            Conversation.user_id == _as_uuid(user_id),
        )
        .values(title=clean_title, updated_at=utc_now())
    )
    result = session.execute(stmt)
    session.flush()
    return int(result.rowcount or 0) > 0


def delete_conversation_for_user(
    session: Session,
    conversation_id: uuid.UUID | str,
    user_id: uuid.UUID | str,
) -> bool:
    """Delete a conversation strictly owned by `user_id`."""
    stmt = delete(Conversation).where(
        Conversation.id == _as_uuid(conversation_id),
        Conversation.user_id == _as_uuid(user_id),
    )
    result = session.execute(stmt)
    session.flush()
    return int(result.rowcount or 0) > 0


def delete_conversations_for_document_for_user(
    session: Session,
    document_id: uuid.UUID | str,
    user_id: uuid.UUID | str,
) -> int:
    """Delete all conversations for an owned document belonging to `user_id`."""
    stmt = delete(Conversation).where(
        Conversation.document_id == _as_uuid(document_id),
        Conversation.user_id == _as_uuid(user_id),
    )
    result = session.execute(stmt)
    session.flush()
    return int(result.rowcount or 0)


def clear_conversations_for_user(
    session: Session,
    user_id: uuid.UUID | str,
) -> int:
    """Delete all conversations strictly owned by `user_id`."""
    stmt = delete(Conversation).where(Conversation.user_id == _as_uuid(user_id))
    result = session.execute(stmt)
    session.flush()
    return int(result.rowcount or 0)
