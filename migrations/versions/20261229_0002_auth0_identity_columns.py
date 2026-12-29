"""Add Auth0 / OIDC external identity columns to users

Revision ID: 20261229_0002
Revises: 20261229_0001
Create Date: 2026-12-29 16:45:00+00:00
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "20261229_0002"
down_revision: Union[str, Sequence[str], None] = "20261229_0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("users", schema=None) as batch_op:
        batch_op.add_column(sa.Column("auth_provider", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("external_subject", sa.String(length=255), nullable=True))
        batch_op.alter_column(
            "password_hash",
            existing_type=sa.Text(),
            nullable=True,
        )
        batch_op.create_unique_constraint(
            "uq_users_provider_subject",
            ["auth_provider", "external_subject"],
        )
        batch_op.create_check_constraint(
            "valid_external_identity_pair",
            "(auth_provider IS NULL AND external_subject IS NULL) "
            "OR (auth_provider IS NOT NULL AND external_subject IS NOT NULL)",
        )


def downgrade() -> None:
    with op.batch_alter_table("users", schema=None) as batch_op:
        batch_op.drop_constraint("valid_external_identity_pair", type_="check")
        batch_op.drop_constraint("uq_users_provider_subject", type_="unique")
        batch_op.alter_column(
            "password_hash",
            existing_type=sa.Text(),
            nullable=False,
        )
        batch_op.drop_column("external_subject")
        batch_op.drop_column("auth_provider")
