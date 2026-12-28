# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""save the provider payloads before parsing them

A new table, `raw_payloads`: one row per provider payload that arrived, with the address of its saved body (secrets
removed) and what became of it, so a payload the parser read wrongly can be parsed again (backend/app/raw_payloads.py).
Nothing existing changes. The previous release never writes the table, and the CHECK constraints are on the new table
only. `format` is an open set (backend/app/payload_formats.py), so it has none; the status set is a frozen copy of PayloadStatus (backend/app/enums.py).

Revision ID: c7e2ba02c7cb
Revises: 3f8d2b6c91ae
Create Date: 2026-12-22 12:33:44.000613
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "c7e2ba02c7cb"
down_revision = "3f8d2b6c91ae"

STATUSES = ("received", "stored", "not_stored", "failed", "deleted")


def _in(column: str, values: tuple[str, ...]) -> str:
    return f'"{column}" IN ({", ".join(repr(v) for v in values)})'


def upgrade() -> None:
    op.create_table(
        "raw_payloads",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("project_id", sa.Integer(), nullable=False),
        sa.Column("agent_id", sa.Integer(), nullable=True),
        sa.Column("source", sa.String(length=30), nullable=False),
        sa.Column("format", sa.String(length=50), nullable=False),
        sa.Column("refs", postgresql.ARRAY(sa.Text()), server_default="{}", nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("note", sa.Text(), nullable=False),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("size", sa.Integer(), nullable=False),
        sa.Column("uri", sa.String(length=500), nullable=False),
        sa.Column("received_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.CheckConstraint(_in("status", STATUSES), name="ck_raw_payloads_status"),
    )
    op.create_index(op.f("ix_raw_payloads_project_id"), "raw_payloads", ["project_id"], unique=False)
    op.create_index(op.f("ix_raw_payloads_received_at"), "raw_payloads", ["received_at"], unique=False)
    op.create_index("ix_raw_payloads_refs", "raw_payloads", ["refs"], unique=False, postgresql_using="gin")
    op.create_index(op.f("ix_raw_payloads_sha256"), "raw_payloads", ["sha256"], unique=False)
