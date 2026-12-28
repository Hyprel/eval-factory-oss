# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""API keys have a scope: ingest (send conversations and traces) or admin

Every key that exists becomes `admin`: it could do everything until now, and what uses it must keep working. A row written
without a scope afterwards is `ingest`, the smaller right.

Revision ID: 7c1d5e0b9a42
Revises: 45718c42191f
"""
import sqlalchemy as sa
from alembic import op

revision = "7c1d5e0b9a42"
down_revision = "45718c42191f"

SAFE_WITH_PREVIOUS_RELEASE = (
    "the release before this one never writes the column, so the row gets the default, which the CHECK allows, and it never "
    "reads it. A key that release makes after a rollback is an ingest key once this one runs again."
)


def upgrade() -> None:
    op.add_column("api_keys", sa.Column("scope", sa.String(20), nullable=False, server_default="admin"))
    op.alter_column("api_keys", "scope", server_default="ingest")
    op.execute("ALTER TABLE api_keys ADD CONSTRAINT ck_api_keys_scope CHECK (scope IN ('ingest', 'admin'))")
