"""
Tenant-Aware Data Repositories (strictly decoupled from Streamlit UI).

Every document, conversation, message, and processing job query requires and
filters explicitly by `user_id` — no unscoped lookup functions exist here.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import delete, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app_logging import redact_sensitive_text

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


class InvalidJobStateError(ValueError):
    """Raised when a background job operation violates valid state or lease transitions."""


class DuplicateActiveJobError(ValueError):
    """Raised when an active job already exists for a document and job type."""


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
    stmt = stmt.order_by(Conversation.updated_at.desc(), Conversation.id.desc()).limit(limit).offset(offset)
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

    latest_stmt = (
        select(Message.created_at)
        .where(
            Message.conversation_id == cid,
            Message.user_id == uid,
        )
        .order_by(Message.created_at.desc(), Message.id.desc())
        .limit(1)
    )
    latest_ts = _normalize_utc(session.execute(latest_stmt).scalar_one_or_none())
    msg_ts = utc_now()
    if latest_ts is not None and msg_ts <= latest_ts:
        msg_ts = latest_ts + timedelta(microseconds=1)

    msg = Message(
        conversation_id=cid,
        user_id=uid,
        role=clean_role,
        content=clean_content,
        sources_json=normalized_sources,
        provider=provider,
        retrieval_mode=retrieval_mode,
        is_error=bool(is_error),
        created_at=msg_ts,
    )
    session.add(msg)
    conv.updated_at = msg_ts
    session.flush()
    return msg


def list_messages_for_conversation(
    session: Session,
    conversation_id: uuid.UUID | str,
    user_id: uuid.UUID | str,
) -> list[Message]:
    """List all messages for a conversation owned by `user_id` in chronological order."""
    stmt = (
        select(Message)
        .where(
            Message.conversation_id == _as_uuid(conversation_id),
            Message.user_id == _as_uuid(user_id),
        )
        .order_by(Message.created_at.asc(), Message.id.asc())
    )
    return list(session.execute(stmt).scalars().all())


def delete_error_message_for_user(
    session: Session,
    *,
    user_id: uuid.UUID | str,
    conversation_id: uuid.UUID | str,
    message_id: uuid.UUID | str,
) -> bool:
    """Delete a failed (`is_error=True`) message strictly inside an owned conversation."""
    stmt = delete(Message).where(
        Message.id == _as_uuid(message_id),
        Message.conversation_id == _as_uuid(conversation_id),
        Message.user_id == _as_uuid(user_id),
        Message.is_error.is_(True),
    )
    result = session.execute(stmt)
    session.flush()
    return int(result.rowcount or 0) > 0


# ==========================================
# PROCESSING JOBS & USAGE REPOSITORIES
# ==========================================

VALID_JOB_TYPES = frozenset({"ocr_index", "summarize"})
VALID_JOB_STATUSES = frozenset(
    {"queued", "running", "retry_scheduled", "completed", "failed", "cancelled"}
)
ACTIVE_JOB_STATUSES = frozenset({"queued", "running", "retry_scheduled"})
TERMINAL_JOB_STATUSES = frozenset({"completed", "failed", "cancelled"})
VALID_SUMMARY_STATUSES = frozenset({"partial", "mapping_done", "reduce_failed", "completed"})

WORKER_LEASE_ACTIVE = "active"
WORKER_LEASE_CANCEL_REQUESTED = "cancel_requested"
WORKER_LEASE_LOST_OR_EXPIRED = "lease_lost"
WORKER_LEASE_DELETED = "deleted"

DEFAULT_JOB_MAX_ATTEMPTS = 3
MAX_ALLOWED_JOB_ATTEMPTS = 10
MIN_JOB_LEASE_SECONDS = 5
MAX_JOB_LEASE_SECONDS = 86_400
MAX_JOB_OPTIONS_BYTES = 16_384
MAX_JOB_ERROR_SUMMARY_LENGTH = 1_000

_FORBIDDEN_JOB_OPTION_KEYS = frozenset(
    {
        "pdf_path",
        "storage_dir",
        "assigned_dir",
        "file_path",
        "index_path",
        "chunks_path",
        "extracted_text_path",
        "summary_cache_path",
        "output_folder",
    }
)


def _normalize_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _validate_int_bound(
    value: int,
    name: str,
    *,
    minimum: int = 0,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer.")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}.")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}.")
    return value


def _validate_job_type(job_type: str) -> str:
    if not isinstance(job_type, str) or job_type not in VALID_JOB_TYPES:
        raise ValueError("Unsupported job_type. Expected 'ocr_index' or 'summarize'.")
    return job_type


def _validate_job_status(status: str) -> str:
    if not isinstance(status, str) or status not in VALID_JOB_STATUSES:
        raise ValueError("Unsupported processing job status.")
    return status


def _validate_worker_id(worker_id: str) -> str:
    if not isinstance(worker_id, str):
        raise ValueError("worker_id must be a non-empty string.")
    clean = worker_id.strip()
    if not clean or len(clean) > 128 or any((ord(ch) < 0x20) or (0x7F <= ord(ch) <= 0x9F) for ch in clean):
        raise ValueError("Invalid worker_id value.")
    return clean


def _validate_stage(stage: str | None) -> str | None:
    if stage is None:
        return None
    if not isinstance(stage, str):
        raise ValueError("stage must be a string.")
    clean = stage.strip()
    if not clean or len(clean) > 32 or any((ord(ch) < 0x20) or (0x7F <= ord(ch) <= 0x9F) for ch in clean):
        raise ValueError("Invalid processing job stage.")
    return clean


def _sanitize_job_error_summary(error_summary: str | None) -> str | None:
    if error_summary is None:
        return None
    collapsed = " ".join(str(error_summary).split())
    if not collapsed:
        return None
    redacted = redact_sensitive_text(collapsed)
    if len(redacted) > MAX_JOB_ERROR_SUMMARY_LENGTH:
        return redacted[:MAX_JOB_ERROR_SUMMARY_LENGTH] + "..."
    return redacted


def _sanitize_error_code(error_code: str | None) -> str | None:
    if error_code is None:
        return None
    if not isinstance(error_code, str):
        raise ValueError("error_code must be a string.")
    clean = error_code.strip()
    if not clean:
        return None
    if len(clean) > 64 or any((ord(ch) < 0x20) or (0x7F <= ord(ch) <= 0x9F) for ch in clean):
        raise ValueError("Invalid error_code value.")
    return clean


def _validate_job_options(options_json: dict[str, Any] | None) -> dict[str, Any]:
    if options_json is None:
        return {}
    if not isinstance(options_json, dict):
        raise ValueError("options_json must be a dictionary.")

    def _check_nested(obj: Any) -> None:
        if isinstance(obj, dict):
            for key, val in obj.items():
                if not isinstance(key, str):
                    raise ValueError("options_json keys must be strings.")
                if key.strip().lower() in _FORBIDDEN_JOB_OPTION_KEYS:
                    raise ValueError(f"Forbidden filesystem path option: {key!r}.")
                _check_nested(val)
        elif isinstance(obj, list):
            for item in obj:
                _check_nested(item)

    _check_nested(options_json)
    try:
        serialized = json.dumps(options_json, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("options_json contains non-JSON-serializable values.") from exc
    if len(serialized.encode("utf-8")) > MAX_JOB_OPTIONS_BYTES:
        raise ValueError("options_json exceeds maximum allowed size.")
    return dict(options_json)


def _compute_backoff_seconds(
    attempt_count: int,
    *,
    backoff_seconds: int | None = None,
    base_delay_seconds: int = 30,
    max_delay_seconds: int = 900,
) -> int:
    if backoff_seconds is not None:
        return _validate_int_bound(backoff_seconds, "backoff_seconds", minimum=0, maximum=86_400)
    base = _validate_int_bound(base_delay_seconds, "base_delay_seconds", minimum=1, maximum=86_400)
    cap = _validate_int_bound(max_delay_seconds, "max_delay_seconds", minimum=base, maximum=86_400)
    exponent = max(0, int(attempt_count) - 1)
    return min(cap, int(base * (2 ** exponent)))


def _sync_document_terminal_failure(
    session: Session,
    job: ProcessingJob,
    now: datetime,
) -> None:
    """Mark owning document failed if an ocr_index job fails terminally while pending/processing."""
    if job.job_type != "ocr_index":
        return
    doc = get_document_for_user(session, job.document_id, job.user_id)
    if doc is not None and doc.status in ("pending", "processing"):
        doc.status = "failed"
        doc.updated_at = now


def _require_active_worker_lease(
    job: ProcessingJob | None,
    worker_id: str,
    current_time: datetime,
    *,
    action: str,
) -> ProcessingJob:
    """
    Validate that `job` exists, is `running`, is currently held by `worker_id`,
    and has an unexpired `lease_expires_at` strictly greater than `current_time`.
    """
    if job is None:
        raise InvalidJobStateError("Processing job does not exist.")
    if job.status != "running" or job.worker_id != worker_id:
        raise InvalidJobStateError(
            f"Cannot {action}: job is not actively running under this worker."
        )
    lease_expires = _normalize_utc(job.lease_expires_at)
    if lease_expires is None or lease_expires <= current_time:
        raise InvalidJobStateError(
            f"Cannot {action}: worker lease is missing or expired."
        )
    return job


def create_processing_job_for_user(
    session: Session,
    *,
    user_id: uuid.UUID | str,
    document_id: uuid.UUID | str,
    job_type: str,
    total_units: int = 0,
    status: str = "queued",
    max_attempts: int = DEFAULT_JOB_MAX_ATTEMPTS,
    options_json: dict[str, Any] | None = None,
) -> ProcessingJob:
    """Create a validated processing job strictly bound to an owned document."""
    uid = _as_uuid(user_id)
    did = _as_uuid(document_id)
    clean_type = _validate_job_type(job_type)
    clean_status = _validate_job_status(status)
    clean_total = _validate_int_bound(total_units, "total_units", minimum=0)
    clean_max_attempts = _validate_int_bound(
        max_attempts,
        "max_attempts",
        minimum=1,
        maximum=MAX_ALLOWED_JOB_ATTEMPTS,
    )
    clean_options = _validate_job_options(options_json)

    owned_doc = get_document_for_user(session, did, uid)
    if owned_doc is None:
        raise OwnershipViolationError("Document does not exist or belongs to another user.")

    now = utc_now()
    job = ProcessingJob(
        user_id=uid,
        document_id=did,
        job_type=clean_type,
        status=clean_status,
        stage=clean_status,
        total_units=clean_total,
        completed_units=0,
        attempt_count=0,
        max_attempts=clean_max_attempts,
        next_run_at=now if clean_status in ("queued", "retry_scheduled") else None,
        options_json=clean_options,
        created_at=now,
        updated_at=now,
    )
    session.add(job)
    session.flush()
    return job


def enqueue_processing_job(
    session: Session,
    *,
    user_id: uuid.UUID | str,
    document_id: uuid.UUID | str,
    job_type: str,
    total_units: int = 0,
    max_attempts: int = DEFAULT_JOB_MAX_ATTEMPTS,
    options_json: dict[str, Any] | None = None,
    return_existing_active: bool = False,
    now: datetime | None = None,
) -> ProcessingJob:
    """
    Enqueue a background job for an owned document while enforcing canonical statuses,
    valid job types, path-free options, and at most one active job per `(document_id, job_type)`.
    """
    uid = _as_uuid(user_id)
    did = _as_uuid(document_id)
    clean_type = _validate_job_type(job_type)
    clean_total = _validate_int_bound(total_units, "total_units", minimum=0)
    clean_max_attempts = _validate_int_bound(
        max_attempts,
        "max_attempts",
        minimum=1,
        maximum=MAX_ALLOWED_JOB_ATTEMPTS,
    )
    clean_options = _validate_job_options(options_json)

    owned_doc = get_document_for_user(session, did, uid)
    if owned_doc is None:
        raise OwnershipViolationError("Document does not exist or belongs to another user.")

    existing = session.execute(
        select(ProcessingJob)
        .where(
            ProcessingJob.user_id == uid,
            ProcessingJob.document_id == did,
            ProcessingJob.job_type == clean_type,
            ProcessingJob.status.in_(tuple(ACTIVE_JOB_STATUSES)),
        )
        .order_by(ProcessingJob.created_at.desc())
        .limit(1)
    ).scalar_one_or_none()
    if existing is not None:
        if return_existing_active:
            return existing
        raise DuplicateActiveJobError(
            f"An active '{clean_type}' job is already in progress for this document."
        )

    current_time = _normalize_utc(now) or utc_now()
    job = ProcessingJob(
        user_id=uid,
        document_id=did,
        job_type=clean_type,
        status="queued",
        stage="queued",
        total_units=clean_total,
        completed_units=0,
        attempt_count=0,
        max_attempts=clean_max_attempts,
        next_run_at=current_time,
        options_json=clean_options,
        created_at=current_time,
        updated_at=current_time,
    )
    try:
        with session.begin_nested():
            session.add(job)
            session.flush()
        return job
    except IntegrityError as exc:
        concurrent = session.execute(
            select(ProcessingJob)
            .where(
                ProcessingJob.user_id == uid,
                ProcessingJob.document_id == did,
                ProcessingJob.job_type == clean_type,
                ProcessingJob.status.in_(tuple(ACTIVE_JOB_STATUSES)),
            )
            .order_by(ProcessingJob.created_at.desc())
            .limit(1)
        ).scalar_one_or_none()
        if concurrent is not None:
            if return_existing_active:
                return concurrent
            raise DuplicateActiveJobError(
                f"An active '{clean_type}' job is already in progress for this document."
            ) from exc
        raise


def claim_next_processing_job(
    session: Session,
    *,
    worker_id: str,
    job_types: Sequence[str] | tuple[str, ...] | list[str] | set[str] | None = None,
    lease_seconds: int = 120,
    now: datetime | None = None,
) -> ProcessingJob | None:
    """
    Atomically claim the next eligible `queued` or `retry_scheduled` job using
    PostgreSQL `SELECT ... FOR UPDATE SKIP LOCKED` and establish a worker lease.
    """
    clean_worker = _validate_worker_id(worker_id)
    clean_lease = _validate_int_bound(
        lease_seconds,
        "lease_seconds",
        minimum=MIN_JOB_LEASE_SECONDS,
        maximum=MAX_JOB_LEASE_SECONDS,
    )
    validated_types: tuple[str, ...] | None = None
    if job_types is not None:
        validated_types = tuple(_validate_job_type(jt) for jt in job_types)
        if not validated_types:
            return None

    current_time = _normalize_utc(now) or utc_now()
    stmt = (
        select(ProcessingJob)
        .where(
            ProcessingJob.status.in_(("queued", "retry_scheduled")),
            or_(ProcessingJob.next_run_at.is_(None), ProcessingJob.next_run_at <= current_time),
            ProcessingJob.cancel_requested_at.is_(None),
            ProcessingJob.attempt_count < ProcessingJob.max_attempts,
        )
        .order_by(ProcessingJob.created_at.asc(), ProcessingJob.id.asc())
        .limit(1)
        .with_for_update(skip_locked=True)
    )
    if validated_types is not None:
        stmt = stmt.where(ProcessingJob.job_type.in_(validated_types))

    job = session.execute(stmt).scalar_one_or_none()
    if job is None:
        return None

    job.status = "running"
    job.stage = "starting"
    job.worker_id = clean_worker
    job.attempt_count = int(job.attempt_count) + 1
    if job.started_at is None:
        job.started_at = current_time
    job.locked_at = current_time
    job.last_heartbeat_at = current_time
    job.lease_expires_at = current_time + timedelta(seconds=clean_lease)
    job.next_run_at = None
    job.updated_at = current_time

    if job.job_type == "ocr_index":
        doc = get_document_for_user(session, job.document_id, job.user_id)
        if doc is not None and doc.status in ("pending", "failed"):
            doc.status = "processing"
            doc.updated_at = current_time

    session.flush()
    return job


def renew_job_lease(
    session: Session,
    *,
    job_id: uuid.UUID | str,
    worker_id: str,
    lease_seconds: int = 120,
    now: datetime | None = None,
) -> ProcessingJob | None:
    """
    Extend an active worker lease while verifying the job is still `running`,
    owned by `worker_id`, has an unexpired lease (`lease_expires_at > now`),
    and is not marked for cancellation. Returns `None` if the lease is expired,
    lost, cancelled, or the job no longer exists.
    """
    jid = _as_uuid(job_id)
    clean_worker = _validate_worker_id(worker_id)
    clean_lease = _validate_int_bound(
        lease_seconds,
        "lease_seconds",
        minimum=MIN_JOB_LEASE_SECONDS,
        maximum=MAX_JOB_LEASE_SECONDS,
    )
    current_time = _normalize_utc(now) or utc_now()

    job = session.execute(
        select(ProcessingJob).where(ProcessingJob.id == jid).with_for_update()
    ).scalar_one_or_none()
    if (
        job is None
        or job.status != "running"
        or job.worker_id != clean_worker
        or job.cancel_requested_at is not None
    ):
        return None

    lease_expires = _normalize_utc(job.lease_expires_at)
    if lease_expires is None or lease_expires <= current_time:
        return None

    job.last_heartbeat_at = current_time
    job.lease_expires_at = current_time + timedelta(seconds=clean_lease)
    job.updated_at = current_time
    session.flush()
    return job


def mark_job_progress(
    session: Session,
    *,
    job_id: uuid.UUID | str,
    worker_id: str,
    completed_units: int,
    total_units: int | None = None,
    stage: str | None = None,
    now: datetime | None = None,
) -> ProcessingJob:
    """
    Update unit progress and stage for an actively leased `running` job held by
    `worker_id`, enforcing monotonic progress and consistent total bounds.
    """
    jid = _as_uuid(job_id)
    clean_worker = _validate_worker_id(worker_id)
    clean_completed = _validate_int_bound(completed_units, "completed_units", minimum=0)
    clean_total = (
        _validate_int_bound(total_units, "total_units", minimum=0)
        if total_units is not None
        else None
    )
    clean_stage = _validate_stage(stage)
    current_time = _normalize_utc(now) or utc_now()

    raw_job = session.execute(
        select(ProcessingJob).where(ProcessingJob.id == jid).with_for_update()
    ).scalar_one_or_none()
    job = _require_active_worker_lease(
        raw_job,
        clean_worker,
        current_time,
        action="update progress",
    )

    stored_completed = int(job.completed_units)
    if clean_completed < stored_completed:
        raise ValueError("completed_units cannot decrease.")

    stored_total = int(job.total_units)
    if clean_total is not None and stored_total > 0 and clean_total == 0:
        raise ValueError("total_units cannot be reset to 0 after a positive total was set.")

    effective_total = clean_total if clean_total is not None else stored_total
    if effective_total > 0 and clean_completed > effective_total:
        raise ValueError("completed_units cannot exceed total_units.")

    if clean_total is not None:
        job.total_units = clean_total
    job.completed_units = clean_completed
    if clean_stage is not None:
        job.stage = clean_stage
    job.last_heartbeat_at = current_time
    job.updated_at = current_time
    session.flush()
    return job


def _validate_optional_storage_key(value: str | None, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    clean = value.strip()
    if not clean:
        return None
    if any((ord(ch) < 0x20) or (0x7F <= ord(ch) <= 0x9F) for ch in clean):
        raise ValueError(f"{field_name} contains invalid control characters.")
    if ".." in clean.replace("\\", "/").split("/"):
        raise ValueError(f"{field_name} cannot contain path traversal segments.")
    return clean


def _validate_summary_status(summary_status: str) -> str:
    if not isinstance(summary_status, str) or summary_status not in VALID_SUMMARY_STATUSES:
        raise ValueError("Unsupported document summary_status.")
    return summary_status


def _lock_and_complete_worker_job(
    session: Session,
    *,
    job_id: uuid.UUID | str,
    worker_id: str,
    expected_job_type: str | None = None,
    total_units: int | None = None,
    completed_units: int | None = None,
    stage: str = "completed",
    now: datetime | None = None,
) -> tuple[ProcessingJob, datetime]:
    """
    Shared leased job-completion transition helper enforcing running state,
    worker ownership, unexpired lease, absence of cancellation, and unit bounds.
    """
    jid = _as_uuid(job_id)
    clean_worker = _validate_worker_id(worker_id)
    clean_stage = _validate_stage(stage) or "completed"
    clean_total = (
        _validate_int_bound(total_units, "total_units", minimum=0)
        if total_units is not None
        else None
    )
    clean_completed = (
        _validate_int_bound(completed_units, "completed_units", minimum=0)
        if completed_units is not None
        else None
    )
    current_time = _normalize_utc(now) or utc_now()

    raw_job = session.execute(
        select(ProcessingJob).where(ProcessingJob.id == jid).with_for_update()
    ).scalar_one_or_none()
    job = _require_active_worker_lease(
        raw_job,
        clean_worker,
        current_time,
        action="complete job",
    )
    if expected_job_type is not None and job.job_type != expected_job_type:
        raise InvalidJobStateError(
            f"Cannot complete job: expected job_type '{expected_job_type}', got '{job.job_type}'."
        )
    if job.cancel_requested_at is not None:
        raise InvalidJobStateError(
            "Cannot complete job: cancellation was requested while running."
        )

    final_total = clean_total if clean_total is not None else int(job.total_units)
    final_completed = (
        clean_completed
        if clean_completed is not None
        else (final_total if final_total > 0 else int(job.completed_units))
    )
    if final_completed < int(job.completed_units):
        raise ValueError("completed_units cannot decrease.")
    if final_total > 0 and final_completed > final_total:
        raise ValueError("completed_units cannot exceed total_units.")

    job.status = "completed"
    job.stage = clean_stage
    job.total_units = final_total
    job.completed_units = final_completed
    job.completed_at = current_time
    job.updated_at = current_time
    job.worker_id = None
    job.locked_at = None
    job.lease_expires_at = None
    job.next_run_at = None
    job.error_code = None
    job.error_summary = None
    return job, current_time


def complete_job(
    session: Session,
    *,
    job_id: uuid.UUID | str,
    worker_id: str,
    total_units: int | None = None,
    completed_units: int | None = None,
    stage: str = "completed",
    now: datetime | None = None,
) -> ProcessingJob:
    """Transition an actively leased `running` job cleanly to `completed`."""
    job, _ = _lock_and_complete_worker_job(
        session,
        job_id=job_id,
        worker_id=worker_id,
        total_units=total_units,
        completed_units=completed_units,
        stage=stage,
        now=now,
    )
    session.flush()
    return job


def complete_ocr_index_job_for_worker(
    session: Session,
    *,
    job_id: uuid.UUID | str,
    worker_id: str,
    total_pages: int,
    successful_pages: int,
    failed_pages: int,
    total_chunks: int,
    vector_dimensions: int = 384,
    index_storage_key: str | None = None,
    chunks_storage_key: str | None = None,
    extracted_text_key: str | None = None,
    total_units: int | None = None,
    completed_units: int | None = None,
    stage: str = "completed",
    now: datetime | None = None,
) -> tuple[Document, ProcessingJob]:
    """
    Atomically mark an `ocr_index` job completed and update the owning Document's
    status and verified artifact metadata inside the same transaction.
    Never reads filesystem paths from `options_json`.
    """
    clean_total_pages = _validate_int_bound(total_pages, "total_pages", minimum=0)
    clean_ok_pages = _validate_int_bound(successful_pages, "successful_pages", minimum=0)
    clean_bad_pages = _validate_int_bound(failed_pages, "failed_pages", minimum=0)
    if clean_ok_pages + clean_bad_pages > clean_total_pages:
        raise ValueError("successful_pages + failed_pages cannot exceed total_pages.")
    clean_chunks = _validate_int_bound(total_chunks, "total_chunks", minimum=0)
    clean_dims = _validate_int_bound(vector_dimensions, "vector_dimensions", minimum=1)

    clean_index_key = _validate_optional_storage_key(index_storage_key, "index_storage_key")
    clean_chunks_key = _validate_optional_storage_key(chunks_storage_key, "chunks_storage_key")
    clean_text_key = _validate_optional_storage_key(extracted_text_key, "extracted_text_key")

    job, current_time = _lock_and_complete_worker_job(
        session,
        job_id=job_id,
        worker_id=worker_id,
        expected_job_type="ocr_index",
        total_units=total_units,
        completed_units=completed_units,
        stage=stage,
        now=now,
    )

    doc = session.execute(
        select(Document)
        .where(
            Document.id == job.document_id,
            Document.user_id == job.user_id,
        )
        .with_for_update()
    ).scalar_one_or_none()
    if doc is None:
        raise OwnershipViolationError("Owning document does not exist or belongs to another user.")

    doc.status = "completed"
    doc.index_storage_key = clean_index_key
    doc.chunks_storage_key = clean_chunks_key
    doc.extracted_text_key = clean_text_key
    doc.total_pages = clean_total_pages
    doc.successful_pages = clean_ok_pages
    doc.failed_pages = clean_bad_pages
    doc.total_chunks = clean_chunks
    doc.vector_dimensions = clean_dims
    doc.updated_at = current_time

    session.flush()
    return doc, job


def complete_summarization_job_for_worker(
    session: Session,
    *,
    job_id: uuid.UUID | str,
    worker_id: str,
    summary_status: str,
    summary_fingerprint: str,
    final_summary: str | None = None,
    summary_cache_key: str | None = None,
    total_units: int | None = None,
    completed_units: int | None = None,
    stage: str = "completed",
    now: datetime | None = None,
) -> tuple[Document, ProcessingJob]:
    """
    Atomically mark a `summarize` job completed and update the owning Document's
    summarization metadata inside the same transaction.
    """
    clean_sum_status = _validate_summary_status(summary_status)
    if not isinstance(summary_fingerprint, str) or not summary_fingerprint.strip():
        raise ValueError("summary_fingerprint must be a non-empty string.")
    clean_fingerprint = summary_fingerprint.strip()
    if len(clean_fingerprint) > 512 or any(
        (ord(ch) < 0x20) or (0x7F <= ord(ch) <= 0x9F) for ch in clean_fingerprint
    ):
        raise ValueError("summary_fingerprint contains invalid characters or exceeds limit.")

    if final_summary is not None and not isinstance(final_summary, str):
        raise ValueError("final_summary must be a string.")
    if clean_sum_status == "completed" and (final_summary is None or not final_summary.strip()):
        raise ValueError("final_summary is required when summary_status is 'completed'.")

    clean_cache_key = _validate_optional_storage_key(summary_cache_key, "summary_cache_key")

    job, current_time = _lock_and_complete_worker_job(
        session,
        job_id=job_id,
        worker_id=worker_id,
        expected_job_type="summarize",
        total_units=total_units,
        completed_units=completed_units,
        stage=stage,
        now=now,
    )

    doc = session.execute(
        select(Document)
        .where(
            Document.id == job.document_id,
            Document.user_id == job.user_id,
        )
        .with_for_update()
    ).scalar_one_or_none()
    if doc is None:
        raise OwnershipViolationError("Owning document does not exist or belongs to another user.")

    doc.summary_status = clean_sum_status
    doc.summary_fingerprint = clean_fingerprint
    doc.final_summary = final_summary
    doc.summary_cache_key = clean_cache_key
    doc.updated_at = current_time

    session.flush()
    return doc, job


def inspect_worker_job_lease(
    session: Session,
    *,
    job_id: uuid.UUID | str,
    worker_id: str,
    now: datetime | None = None,
) -> dict[str, Any]:
    """
    Inspect current lease & cancellation status for a worker without side effects,
    distinguishing active leases, pending cancellation requests, lost/expired leases,
    and deleted jobs or documents.
    """
    jid = _as_uuid(job_id)
    clean_worker = _validate_worker_id(worker_id)
    current_time = _normalize_utc(now) or utc_now()

    job = session.execute(
        select(ProcessingJob).where(ProcessingJob.id == jid)
    ).scalar_one_or_none()
    if job is None:
        return {
            "state": WORKER_LEASE_DELETED,
            "job_status": None,
            "worker_id": None,
            "lease_expires_at": None,
            "cancel_requested_at": None,
        }

    doc = get_document_for_user(session, job.document_id, job.user_id)
    if doc is None:
        return {
            "state": WORKER_LEASE_DELETED,
            "job_status": job.status,
            "worker_id": job.worker_id,
            "lease_expires_at": _normalize_utc(job.lease_expires_at),
            "cancel_requested_at": _normalize_utc(job.cancel_requested_at),
        }

    lease_expires = _normalize_utc(job.lease_expires_at)
    cancel_requested = _normalize_utc(job.cancel_requested_at)

    if (
        job.status != "running"
        or job.worker_id != clean_worker
        or lease_expires is None
        or lease_expires <= current_time
    ):
        state = WORKER_LEASE_LOST_OR_EXPIRED
    elif cancel_requested is not None:
        state = WORKER_LEASE_CANCEL_REQUESTED
    else:
        state = WORKER_LEASE_ACTIVE

    return {
        "state": state,
        "job_status": job.status,
        "worker_id": job.worker_id,
        "lease_expires_at": lease_expires,
        "cancel_requested_at": cancel_requested,
    }


def fail_or_retry_job(
    session: Session,
    *,
    job_id: uuid.UUID | str,
    worker_id: str,
    error_summary: str | None,
    error_code: str | None = None,
    retryable: bool = True,
    backoff_seconds: int | None = None,
    base_delay_seconds: int = 30,
    max_delay_seconds: int = 900,
    now: datetime | None = None,
) -> ProcessingJob:
    """
    Handle worker failure for an actively leased `running` job:
    - Transitions to `cancelled` if `cancel_requested_at` is set.
    - Schedules `retry_scheduled` with exponential backoff if `retryable` and attempts remain.
    - Transitions to terminal `failed` if permanent or `attempt_count >= max_attempts`.
    """
    jid = _as_uuid(job_id)
    clean_worker = _validate_worker_id(worker_id)
    safe_summary = _sanitize_job_error_summary(error_summary) or "Processing job failed."
    safe_code = _sanitize_error_code(error_code)
    current_time = _normalize_utc(now) or utc_now()

    raw_job = session.execute(
        select(ProcessingJob).where(ProcessingJob.id == jid).with_for_update()
    ).scalar_one_or_none()
    job = _require_active_worker_lease(
        raw_job,
        clean_worker,
        current_time,
        action="fail or retry job",
    )

    job.worker_id = None
    job.locked_at = None
    job.lease_expires_at = None
    job.updated_at = current_time
    job.error_summary = safe_summary

    if job.cancel_requested_at is not None:
        job.status = "cancelled"
        job.stage = "cancelled"
        job.error_code = safe_code or "USER_CANCELLED"
        job.next_run_at = None
        job.completed_at = current_time
        session.flush()
        return job

    if bool(retryable) and int(job.attempt_count) < int(job.max_attempts):
        delay = _compute_backoff_seconds(
            int(job.attempt_count),
            backoff_seconds=backoff_seconds,
            base_delay_seconds=base_delay_seconds,
            max_delay_seconds=max_delay_seconds,
        )
        job.status = "retry_scheduled"
        job.stage = "retry_scheduled"
        job.error_code = safe_code or "TRANSIENT_ERROR"
        job.next_run_at = current_time + timedelta(seconds=delay)
        session.flush()
        return job

    job.status = "failed"
    job.stage = "failed"
    job.error_code = safe_code or (
        "MAX_ATTEMPTS_EXHAUSTED"
        if bool(retryable) and int(job.attempt_count) >= int(job.max_attempts)
        else "PERMANENT_ERROR"
    )
    job.next_run_at = None
    job.completed_at = current_time
    _sync_document_terminal_failure(session, job, current_time)
    session.flush()
    return job


def reclaim_stale_jobs(
    session: Session,
    *,
    base_delay_seconds: int = 30,
    max_delay_seconds: int = 900,
    limit: int = 100,
    now: datetime | None = None,
) -> list[ProcessingJob]:
    """
    Reclaim `running` jobs whose `lease_expires_at` has expired, scheduling a retry
    when attempts remain or marking them terminally `failed`/`cancelled`.
    """
    clean_limit = _validate_int_bound(limit, "limit", minimum=1, maximum=1000)
    current_time = _normalize_utc(now) or utc_now()

    stale_jobs = list(
        session.execute(
            select(ProcessingJob)
            .where(
                ProcessingJob.status == "running",
                ProcessingJob.lease_expires_at.is_not(None),
                ProcessingJob.lease_expires_at <= current_time,
            )
            .order_by(ProcessingJob.lease_expires_at.asc(), ProcessingJob.id.asc())
            .limit(clean_limit)
            .with_for_update(skip_locked=True)
        )
        .scalars()
        .all()
    )

    reclaimed: list[ProcessingJob] = []
    for job in stale_jobs:
        job.worker_id = None
        job.locked_at = None
        job.lease_expires_at = None
        job.updated_at = current_time

        if job.cancel_requested_at is not None:
            job.status = "cancelled"
            job.stage = "cancelled"
            job.error_code = "CANCELLED_ON_EXPIRED_LEASE"
            job.error_summary = "Job cancelled after worker lease expired."
            job.next_run_at = None
            job.completed_at = current_time
        elif int(job.attempt_count) < int(job.max_attempts):
            delay = _compute_backoff_seconds(
                int(job.attempt_count),
                base_delay_seconds=base_delay_seconds,
                max_delay_seconds=max_delay_seconds,
            )
            job.status = "retry_scheduled"
            job.stage = "retry_scheduled"
            job.error_code = "WORKER_LEASE_EXPIRED"
            job.error_summary = "Worker lease expired before completion; retry scheduled."
            job.next_run_at = current_time + timedelta(seconds=delay)
        else:
            job.status = "failed"
            job.stage = "failed"
            job.error_code = "WORKER_LEASE_EXPIRED"
            job.error_summary = "Worker lease expired and maximum retry attempts were exhausted."
            job.next_run_at = None
            job.completed_at = current_time
            _sync_document_terminal_failure(session, job, current_time)

        reclaimed.append(job)

    session.flush()
    return reclaimed


def request_job_cancellation(
    session: Session,
    *,
    job_id: uuid.UUID | str,
    user_id: uuid.UUID | str,
    now: datetime | None = None,
) -> ProcessingJob:
    """
    Request cancellation on a processing job strictly owned by `user_id`.
    - `queued` / `retry_scheduled` -> transitions immediately to `cancelled`.
    - `running` -> sets `cancel_requested_at` for cooperative worker cancellation.
    - Terminal statuses -> raises `InvalidJobStateError`.
    """
    jid = _as_uuid(job_id)
    uid = _as_uuid(user_id)
    current_time = _normalize_utc(now) or utc_now()

    job = session.execute(
        select(ProcessingJob)
        .where(
            ProcessingJob.id == jid,
            ProcessingJob.user_id == uid,
        )
        .with_for_update()
    ).scalar_one_or_none()
    if job is None:
        raise OwnershipViolationError("Processing job does not exist or belongs to another user.")

    if job.status in TERMINAL_JOB_STATUSES:
        raise InvalidJobStateError(
            f"Cannot cancel job in terminal status '{job.status}'."
        )

    if job.status in ("queued", "retry_scheduled"):
        job.status = "cancelled"
        job.stage = "cancelled"
        job.cancel_requested_at = current_time
        job.completed_at = current_time
        job.next_run_at = None
        job.worker_id = None
        job.locked_at = None
        job.lease_expires_at = None
        job.error_code = "USER_CANCELLED"
        job.error_summary = "Job cancelled by user."
        job.updated_at = current_time
    elif job.status == "running":
        if job.cancel_requested_at is None:
            job.cancel_requested_at = current_time
        job.stage = "cancelling"
        job.updated_at = current_time

    session.flush()
    return job


def mark_job_cancelled(
    session: Session,
    *,
    job_id: uuid.UUID | str,
    worker_id: str,
    now: datetime | None = None,
) -> ProcessingJob:
    """Finalize cooperative cancellation (`running` -> `cancelled`) inside an actively leased worker."""
    jid = _as_uuid(job_id)
    clean_worker = _validate_worker_id(worker_id)
    current_time = _normalize_utc(now) or utc_now()

    raw_job = session.execute(
        select(ProcessingJob).where(ProcessingJob.id == jid).with_for_update()
    ).scalar_one_or_none()
    job = _require_active_worker_lease(
        raw_job,
        clean_worker,
        current_time,
        action="finalize cancellation",
    )
    if job.cancel_requested_at is None:
        raise InvalidJobStateError(
            "Cannot finalize cancellation without cancel_requested_at set."
        )

    job.status = "cancelled"
    job.stage = "cancelled"
    job.error_code = job.error_code or "USER_CANCELLED"
    job.error_summary = job.error_summary or "Job cancelled by user."
    job.completed_at = current_time
    job.next_run_at = None
    job.worker_id = None
    job.locked_at = None
    job.lease_expires_at = None
    job.updated_at = current_time
    session.flush()
    return job


def get_job_for_user(
    session: Session,
    job_id: uuid.UUID | str,
    user_id: uuid.UUID | str,
) -> ProcessingJob | None:
    """Retrieve a single processing job strictly owned by `user_id`."""
    stmt = select(ProcessingJob).where(
        ProcessingJob.id == _as_uuid(job_id),
        ProcessingJob.user_id == _as_uuid(user_id),
    )
    return session.execute(stmt).scalar_one_or_none()


def list_processing_jobs_for_user(
    session: Session,
    user_id: uuid.UUID | str,
    *,
    document_id: uuid.UUID | str | None = None,
    status: str | None = None,
    job_type: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> list[ProcessingJob]:
    """List processing jobs strictly owned by `user_id`."""
    clean_limit = _validate_int_bound(limit, "limit", minimum=1, maximum=1000)
    clean_offset = _validate_int_bound(offset, "offset", minimum=0)
    stmt = select(ProcessingJob).where(ProcessingJob.user_id == _as_uuid(user_id))
    if document_id is not None:
        stmt = stmt.where(ProcessingJob.document_id == _as_uuid(document_id))
    if status is not None:
        stmt = stmt.where(ProcessingJob.status == _validate_job_status(status))
    if job_type is not None:
        stmt = stmt.where(ProcessingJob.job_type == _validate_job_type(job_type))
    stmt = (
        stmt.order_by(ProcessingJob.created_at.desc(), ProcessingJob.id.desc())
        .limit(clean_limit)
        .offset(clean_offset)
    )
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
