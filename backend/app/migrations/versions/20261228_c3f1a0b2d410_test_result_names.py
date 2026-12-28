# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""test suite results keep the names of their persona and test profile

Revision ID: c3f1a0b2d410
Revises: c3f1a0b2d409
Create Date: 2026-12-28 09:00:00.000000
"""
import sqlalchemy as sa
from alembic import op

revision = "c3f1a0b2d410"
down_revision = "c3f1a0b2d409"


def upgrade() -> None:
    for name in ("persona_name", "profile_name"):
        op.add_column("test_run_results", sa.Column(name, sa.String(length=200), server_default="", nullable=False))


def downgrade() -> None:
    for name in ("profile_name", "persona_name"):
        op.drop_column("test_run_results", name)
