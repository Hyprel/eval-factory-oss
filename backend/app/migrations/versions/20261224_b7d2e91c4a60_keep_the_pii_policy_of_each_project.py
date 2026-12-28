# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""keep the PII policy of each project

One new table, `pii_policies` (backend/app/routers/pii_policy.py). The previous release never reads or writes it.

Revision ID: b7d2e91c4a60
Revises: a41c6e90d2f7
Create Date: 2026-12-24 12:00:00.000000
"""
import sqlalchemy as sa
from alembic import op

revision = "b7d2e91c4a60"
down_revision = "a41c6e90d2f7"


def upgrade() -> None:
    op.create_table(
        "pii_policies",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("project_id", sa.Integer(), nullable=False),
        sa.Column("policy", sa.JSON(), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("project_id"),
    )
