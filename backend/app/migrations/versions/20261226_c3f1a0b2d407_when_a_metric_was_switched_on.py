# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""when a metric was last switched on, and what an alert notice said

A conversation that came before the metric was switched on is missing coverage, not overdue (bucket3-contract.md §11).
A notice keeps its message, so sending it again says what it said (§12).

Revision ID: c3f1a0b2d407
Revises: c3f1a0b2d406
Create Date: 2026-12-26 18:00:00.000000
"""
import sqlalchemy as sa
from alembic import op

revision = "c3f1a0b2d407"
down_revision = "c3f1a0b2d406"

SAFE_WITH_PREVIOUS_RELEASE = "three new columns that may be NULL, which the previous release neither reads nor writes"


def upgrade() -> None:
    op.add_column("metrics", sa.Column("switched_on_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("alert_deliveries", sa.Column("body", sa.JSON(), nullable=True))
    op.add_column("agents", sa.Column("metrics_on_at", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("agents", "metrics_on_at")
    op.drop_column("alert_deliveries", "body")
    op.drop_column("metrics", "switched_on_at")
