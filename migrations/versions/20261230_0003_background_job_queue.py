"""Extend processing_jobs for durable PostgreSQL background job queue

Revision ID: 20261230_0003
Revises: 20261229_0002
Create Date: 2026-12-30 10:15:00+00:00
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "20261230_0003"
down_revision: Union[str, Sequence[str], None] = "20261229_0002"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


_JSONVariant = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")


def upgrade() -> None:
    # 1. Add queue, lease, retry, cancellation, and diagnostic columns additively
    # Drop the Stage 5A status check constraint first so legacy/duplicate rows can
    # transition cleanly to canonical 'failed'/'cancelled' statuses without deletion.
    with op.batch_alter_table("processing_jobs", schema=None) as batch_op:
        batch_op.drop_constraint(
            "ck_processing_jobs_valid_job_status",
            type_="check",
        )
        batch_op.add_column(sa.Column("stage", sa.String(length=32), nullable=True))
        batch_op.add_column(
            sa.Column("attempt_count", sa.Integer(), server_default="0", nullable=False)
        )
        batch_op.add_column(
            sa.Column("max_attempts", sa.Integer(), server_default="3", nullable=False)
        )
        batch_op.add_column(sa.Column("next_run_at", sa.DateTime(timezone=True), nullable=True))
        batch_op.add_column(sa.Column("worker_id", sa.String(length=128), nullable=True))
        batch_op.add_column(sa.Column("locked_at", sa.DateTime(timezone=True), nullable=True))
        batch_op.add_column(
            sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True)
        )
        batch_op.add_column(
            sa.Column("last_heartbeat_at", sa.DateTime(timezone=True), nullable=True)
        )
        batch_op.add_column(
            sa.Column("cancel_requested_at", sa.DateTime(timezone=True), nullable=True)
        )
        batch_op.add_column(sa.Column("error_code", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("options_json", _JSONVariant, nullable=True))
        batch_op.add_column(sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True))

    # 2. Migrate existing data safely without deleting rows
    # Backfill JSON options and updated_at on pre-existing rows
    op.execute(
        sa.text(
            """
            UPDATE processing_jobs
            SET options_json = COALESCE(options_json, '{}'),
                updated_at = COALESCE(updated_at, completed_at, started_at, created_at)
            WHERE options_json IS NULL OR updated_at IS NULL
            """
        )
    )

    # Map legacy summarization checkpoint statuses ('partial', 'reduce_failed') to canonical 'failed'
    op.execute(
        sa.text(
            """
            UPDATE processing_jobs
            SET error_code = COALESCE(error_code, 'LEGACY_INCOMPLETE'),
                error_summary = COALESCE(
                    error_summary,
                    CASE
                        WHEN status = 'partial' THEN 'Migrated from legacy partial job status.'
                        ELSE 'Migrated from legacy reduce_failed job status.'
                    END
                ),
                completed_at = COALESCE(completed_at, updated_at, created_at),
                status = 'failed'
            WHERE status IN ('partial', 'reduce_failed')
            """
        )
    )

    # Resolve any pre-existing duplicate active jobs per (document_id, job_type) without deleting rows
    op.execute(
        sa.text(
            """
            UPDATE processing_jobs
            SET cancel_requested_at = COALESCE(cancel_requested_at, updated_at, created_at),
                completed_at = COALESCE(completed_at, updated_at, created_at),
                error_code = COALESCE(error_code, 'SUPERSEDED_DUPLICATE'),
                error_summary = COALESCE(
                    error_summary,
                    'Marked cancelled during migration due to a newer active job.'
                ),
                status = 'cancelled'
            WHERE status IN ('queued', 'running', 'retry_scheduled')
              AND EXISTS (
                  SELECT 1
                  FROM processing_jobs AS newer
                  WHERE newer.document_id = processing_jobs.document_id
                    AND newer.job_type = processing_jobs.job_type
                    AND newer.status IN ('queued', 'running', 'retry_scheduled')
                    AND (
                        (CASE WHEN newer.status = 'running' THEN 1 ELSE 0 END)
                        > (CASE WHEN processing_jobs.status = 'running' THEN 1 ELSE 0 END)
                        OR (
                            (CASE WHEN newer.status = 'running' THEN 1 ELSE 0 END)
                            = (CASE WHEN processing_jobs.status = 'running' THEN 1 ELSE 0 END)
                            AND (
                                newer.created_at > processing_jobs.created_at
                                OR (
                                    newer.created_at = processing_jobs.created_at
                                    AND newer.id > processing_jobs.id
                                )
                            )
                        )
                    )
              )
            """
        )
    )

    # 3. Tighten NOT NULL constraints and apply canonical status/attempt check constraints
    with op.batch_alter_table("processing_jobs", schema=None) as batch_op:
        batch_op.alter_column(
            "options_json",
            existing_type=_JSONVariant,
            nullable=False,
        )
        batch_op.alter_column(
            "updated_at",
            existing_type=sa.DateTime(timezone=True),
            nullable=False,
        )
        batch_op.create_check_constraint(
            "valid_job_status",
            "status IN ('queued', 'running', 'retry_scheduled', 'completed', 'failed', 'cancelled')",
        )
        batch_op.create_check_constraint(
            "valid_attempt_bounds",
            "attempt_count >= 0 AND max_attempts >= 1",
        )

    # 4. Create queue polling, lease recovery, and partial unique indexes
    op.create_index(
        "ix_processing_jobs_poll",
        "processing_jobs",
        ["status", "next_run_at", "created_at"],
        unique=False,
    )
    op.create_index(
        "ix_processing_jobs_lease",
        "processing_jobs",
        ["lease_expires_at"],
        unique=False,
        postgresql_where=sa.text("status = 'running'"),
        sqlite_where=sa.text("status = 'running'"),
    )
    op.create_index(
        "uq_processing_jobs_active_doc_type",
        "processing_jobs",
        ["document_id", "job_type"],
        unique=True,
        postgresql_where=sa.text("status IN ('queued', 'running', 'retry_scheduled')"),
        sqlite_where=sa.text("status IN ('queued', 'running', 'retry_scheduled')"),
    )


def downgrade() -> None:
    op.drop_index("uq_processing_jobs_active_doc_type", table_name="processing_jobs")
    op.drop_index("ix_processing_jobs_lease", table_name="processing_jobs")
    op.drop_index("ix_processing_jobs_poll", table_name="processing_jobs")

    with op.batch_alter_table("processing_jobs", schema=None) as batch_op:
        batch_op.drop_constraint("valid_attempt_bounds", type_="check")
        batch_op.drop_constraint("valid_job_status", type_="check")

    # Preserve rows using Stage 6 statuses before restoring Stage 5A check constraint
    op.execute(
        sa.text(
            """
            UPDATE processing_jobs
            SET status = 'failed'
            WHERE status IN ('retry_scheduled', 'cancelled')
            """
        )
    )

    with op.batch_alter_table("processing_jobs", schema=None) as batch_op:
        batch_op.create_check_constraint(
            "ck_processing_jobs_valid_job_status",
            "status IN ('queued', 'running', 'partial', 'reduce_failed', 'completed', 'failed')",
        )
        batch_op.drop_column("updated_at")
        batch_op.drop_column("options_json")
        batch_op.drop_column("error_code")
        batch_op.drop_column("cancel_requested_at")
        batch_op.drop_column("last_heartbeat_at")
        batch_op.drop_column("lease_expires_at")
        batch_op.drop_column("locked_at")
        batch_op.drop_column("worker_id")
        batch_op.drop_column("next_run_at")
        batch_op.drop_column("max_attempts")
        batch_op.drop_column("attempt_count")
        batch_op.drop_column("stage")
