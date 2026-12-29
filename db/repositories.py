"""
Tenant-Aware Data Repositories (strictly decoupled from Streamlit UI).

Every document, conversation, message, and processing job query requires and
filters explicitly by `user_id` — no unscoped lookup functions exist here.
"""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from db.models import (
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


def _as_uuid(value: uuid.UUID | str) -> uuid.UUID:
    return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))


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
    """Append a message strictly inside a conversation owned by `user_id`."""
    uid = _as_uuid(user_id)
    cid = _as_uuid(conversation_id)
    conv = get_conversation_for_user(session, cid, uid)
    if conv is None:
        raise OwnershipViolationError("Conversation does not exist or belongs to another user.")

    msg = Message(
        conversation_id=cid,
        user_id=uid,
        role=role,
        content=content,
        sources_json=list(sources_json or []),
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
