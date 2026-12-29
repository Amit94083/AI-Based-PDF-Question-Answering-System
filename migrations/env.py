from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

from db.config import get_database_url
from db.models import Base

# Alembic Config object
config = context.config

# Interpret Python logging config if present
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _resolve_url() -> str:
    """
    Resolve database URL cleanly from environment (DATABASE_URL) or explicit
    Alembic config override (used only in isolated tests), falling back to a
    PostgreSQL dialect URL strictly in offline --sql DDL generation mode.
    """
    env_url = get_database_url(required=False)
    if env_url:
        return env_url
    cfg_url = (config.get_main_option("sqlalchemy.url") or "").strip()
    if cfg_url:
        return cfg_url
    if context.is_offline_mode():
        return "postgresql+psycopg://localhost/pdf_ai_assistant"
    return get_database_url(required=True) or ""


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode (emits PostgreSQL SQL DDL without live DB)."""
    url = _resolve_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        compare_type=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode using the resolved DATABASE_URL."""
    url = _resolve_url()
    section = dict(config.get_section(config.config_ini_section, {}))
    section["sqlalchemy.url"] = url

    connectable = engine_from_config(
        section,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    try:
        with connectable.connect() as connection:
            context.configure(
                connection=connection,
                target_metadata=target_metadata,
                compare_type=True,
            )

            with context.begin_transaction():
                context.run_migrations()
    finally:
        connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
