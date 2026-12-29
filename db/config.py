"""
Centralized PostgreSQL & SQLAlchemy 2.x configuration, pooling, and session lifecycle.
"""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from typing import Iterator

from dotenv import load_dotenv
from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import NullPool

from app_logging import get_logger

load_dotenv()

logger = get_logger("db.config")

DEFAULT_STORAGE_MODE = "local"
VALID_STORAGE_MODES = frozenset({"local", "postgres"})

_DB_LOCK = threading.Lock()
_ENGINE: Engine | None = None
_ENGINE_URL: str | None = None
_SESSION_FACTORY: sessionmaker[Session] | None = None


class DatabaseConfigError(ValueError):
    """Raised when storage mode or PostgreSQL connection configuration is invalid."""


def get_storage_mode() -> str:
    """Return configured APP_STORAGE_MODE ('local' default or 'postgres')."""
    raw = (os.getenv("APP_STORAGE_MODE") or DEFAULT_STORAGE_MODE).strip().lower()
    if raw not in VALID_STORAGE_MODES:
        raise DatabaseConfigError(
            f"Unsupported APP_STORAGE_MODE {raw!r}. Expected one of: local, postgres."
        )
    return raw


def is_postgres_mode() -> bool:
    """Return True only when APP_STORAGE_MODE is explicitly set to 'postgres'."""
    return get_storage_mode() == "postgres"


def normalize_database_url(raw_url: str) -> str:
    """
    Normalize standard PostgreSQL URLs to use psycopg 3 (`postgresql+psycopg://`),
    without altering explicit dialect drivers or isolated test SQLite URLs.
    """
    url = (raw_url or "").strip()
    if not url:
        raise DatabaseConfigError("DATABASE_URL is empty.")
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://") :]
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://") :]
    return url


def get_database_url(*, required: bool = False) -> str | None:
    """
    Read DATABASE_URL from the environment without hardcoding credentials.
    Raises DatabaseConfigError cleanly if missing when required or in postgres mode.
    """
    raw = (os.getenv("DATABASE_URL") or "").strip()
    if not raw:
        if required or is_postgres_mode():
            raise DatabaseConfigError(
                "DATABASE_URL is not configured. Set DATABASE_URL in your environment "
                "or keep APP_STORAGE_MODE=local."
            )
        return None
    return normalize_database_url(raw)


def _int_env(name: str, default: int, minimum: int = 1) -> int:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        parsed = int(raw)
        return parsed if parsed >= minimum else default
    except ValueError:
        logger.warning("Invalid %s=%r ignored; using default %s.", name, raw, default)
        return default


def _build_engine(url: str) -> Engine:
    normalized = normalize_database_url(url)
    if normalized.startswith("sqlite"):
        kwargs: dict[str, object] = {"future": True}
        if ":memory:" not in normalized:
            kwargs["poolclass"] = NullPool
        engine = create_engine(normalized, **kwargs)

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, connection_record) -> None:
            del connection_record
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        return engine

    return create_engine(
        normalized,
        future=True,
        pool_pre_ping=True,
        pool_size=_int_env("DB_POOL_SIZE", 5, minimum=1),
        max_overflow=_int_env("DB_MAX_OVERFLOW", 10, minimum=0),
        pool_timeout=_int_env("DB_POOL_TIMEOUT", 30, minimum=1),
        pool_recycle=_int_env("DB_POOL_RECYCLE", 1800, minimum=60),
    )


def get_engine(database_url: str | None = None) -> Engine:
    """
    Lazily initialize and cache the SQLAlchemy Engine.
    Does not connect to the database until an actual session or connection is requested.
    """
    global _ENGINE, _ENGINE_URL, _SESSION_FACTORY
    resolved_url = (
        normalize_database_url(database_url)
        if database_url is not None
        else get_database_url(required=True)
    )
    assert resolved_url is not None

    with _DB_LOCK:
        if _ENGINE is not None and _ENGINE_URL == resolved_url:
            return _ENGINE
        if _ENGINE is not None:
            _ENGINE.dispose()
        _ENGINE = _build_engine(resolved_url)
        _ENGINE_URL = resolved_url
        _SESSION_FACTORY = sessionmaker(
            bind=_ENGINE,
            autoflush=False,
            expire_on_commit=False,
            class_=Session,
        )
        return _ENGINE


def get_session_factory(database_url: str | None = None) -> sessionmaker[Session]:
    """Return the configured SQLAlchemy sessionmaker factory."""
    get_engine(database_url=database_url)
    with _DB_LOCK:
        assert _SESSION_FACTORY is not None
        return _SESSION_FACTORY


def reset_db_engine() -> None:
    """Dispose the cached SQLAlchemy engine and reset session factory cleanly."""
    global _ENGINE, _ENGINE_URL, _SESSION_FACTORY
    with _DB_LOCK:
        if _ENGINE is not None:
            _ENGINE.dispose()
        _ENGINE = None
        _ENGINE_URL = None
        _SESSION_FACTORY = None


@contextmanager
def get_db_session(database_url: str | None = None) -> Iterator[Session]:
    """
    Context-managed transactional database session:
    commits on clean exit, rolls back on exception, and always closes.
    """
    factory = get_session_factory(database_url=database_url)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
