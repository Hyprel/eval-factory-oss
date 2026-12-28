# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""whether a conversation came through the intake API, so that an Ingest key can only send its own kind again

NULL for the conversations that exist: nothing recorded it, and calls.from_intake decides from their source.

Revision ID: 9e4b2f7a6c13
Revises: 7c1d5e0b9a42
"""
import sqlalchemy as sa
from alembic import op

revision = "9e4b2f7a6c13"
down_revision = "7c1d5e0b9a42"


def upgrade() -> None:
    op.add_column("call_logs", sa.Column("intake", sa.Boolean(), nullable=True))
