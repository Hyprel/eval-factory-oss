# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""keep the agent of each call

`call_logs.agent_snapshot`: the prompt, model, version and tools the agent ran on during the call, as its platform
reported them. Nullable with no default: existing calls stay null, no table rewrite, and the previous release, which
does not know the column, runs on the result.

Revision ID: 7c1e5a90b3d4
Revises: 45718c42191f
Create Date: 2026-12-22 17:10:00
"""
import sqlalchemy as sa
from alembic import op

revision = "7c1e5a90b3d4"
down_revision = "45718c42191f"


def upgrade() -> None:
    op.add_column("call_logs", sa.Column("agent_snapshot", sa.JSON(none_as_null=True), nullable=True))
