"""
PostgreSQL database foundation package for PDF AI Assistant.
Importing this package does NOT open any database connection automatically.
"""

from db.config import (
    DEFAULT_STORAGE_MODE,
    DatabaseConfigError,
    get_database_url,
    get_db_session,
    get_engine,
    get_session_factory,
    get_storage_mode,
    is_postgres_mode,
    normalize_database_url,
    reset_db_engine,
)
from db.models import (
    AuthSession,
    Base,
    Conversation,
    Document,
    Message,
    PasswordResetToken,
    ProcessingJob,
    UsageRecord,
    User,
)

__all__ = [
    "AuthSession",
    "Base",
    "Conversation",
    "DEFAULT_STORAGE_MODE",
    "DatabaseConfigError",
    "Document",
    "Message",
    "PasswordResetToken",
    "ProcessingJob",
    "UsageRecord",
    "User",
    "get_database_url",
    "get_db_session",
    "get_engine",
    "get_session_factory",
    "get_storage_mode",
    "is_postgres_mode",
    "normalize_database_url",
    "reset_db_engine",
]
