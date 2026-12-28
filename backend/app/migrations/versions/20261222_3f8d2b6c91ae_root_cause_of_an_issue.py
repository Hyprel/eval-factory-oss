# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""root cause of an issue

`issues.root_cause`: what the root cause analysis found for the issue, and a person's review of it (app/root_cause.py).
Nullable with no default: existing issues stay null, no table rewrite, and the previous release, which does not know the
column, runs on the result.

Revision ID: 3f8d2b6c91ae
Revises: 7c1e5a90b3d4
Create Date: 2026-12-22 19:30:00
"""
import sqlalchemy as sa
from alembic import op

revision = "3f8d2b6c91ae"
down_revision = "7c1e5a90b3d4"


def upgrade() -> None:
    op.add_column("issues", sa.Column("root_cause", sa.JSON(none_as_null=True), nullable=True))
