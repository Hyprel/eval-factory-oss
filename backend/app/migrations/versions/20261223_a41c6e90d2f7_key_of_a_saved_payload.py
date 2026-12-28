# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""which type of API key a saved payload was sent with

`raw_payloads.sent_with` is NULL for a webhook, a sync and every row that exists. A re-parse changes no more than that key could.

Revision ID: a41c6e90d2f7
Revises: 5b8e3d7f1a26
"""
import sqlalchemy as sa
from alembic import op

revision = "a41c6e90d2f7"
down_revision = "5b8e3d7f1a26"


def upgrade() -> None:
    op.add_column("raw_payloads", sa.Column("sent_with", sa.String(20), nullable=True))
    op.execute("ALTER TABLE raw_payloads ADD CONSTRAINT ck_raw_payloads_sent_with CHECK (sent_with IN ('ingest', 'admin'))")
