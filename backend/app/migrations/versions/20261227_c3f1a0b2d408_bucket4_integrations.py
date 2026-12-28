# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""where an agent's code is, and which ticket stands for a problem

Two new tables: agent_repositories (one per agent) and tracker_links (no ticket text is kept).

Revision ID: c3f1a0b2d408
Revises: c3f1a0b2d407
Create Date: 2026-12-27 12:00:00.000000
"""
import sqlalchemy as sa
from alembic import op

revision = "c3f1a0b2d408"
down_revision = "c3f1a0b2d407"

STATES = ("draft", "filed", "in_progress", "ready_for_test", "retesting", "verified_uat", "watching", "closed", "suppressed")


def upgrade() -> None:
    op.create_table(
        "agent_repositories",
        sa.Column("agent_id", sa.Integer(), autoincrement=False, nullable=False),
        sa.Column("project_id", sa.Integer(), nullable=False),
        sa.Column("source", sa.String(10), nullable=False),
        sa.Column("repository", sa.Text(), nullable=False),
        sa.Column("branch", sa.Text(), server_default="", nullable=False),
        sa.Column("path", sa.Text(), server_default="", nullable=False),
        sa.Column("send_code", sa.Boolean(), server_default="false", nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("source IN ('github','local')", name="ck_agent_repositories_source"),
        sa.ForeignKeyConstraint(["agent_id"], ["agents.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("agent_id"),
    )
    op.create_index("ix_agent_repositories_project_id", "agent_repositories", ["project_id"])
    op.create_table(
        "tracker_links",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("project_id", sa.Integer(), nullable=False),
        sa.Column("agent_id", sa.Integer(), nullable=False),
        sa.Column("issue_id", sa.Integer(), nullable=True),
        sa.Column("tracker", sa.Text(), nullable=False),
        sa.Column("fingerprint", sa.Text(), nullable=False),
        sa.Column("state", sa.String(20), server_default="draft", nullable=False),
        sa.Column("project_key", sa.Text(), nullable=False),
        sa.Column("issue_type_id", sa.Text(), nullable=False),
        sa.Column("board_id", sa.Text(), nullable=True),
        sa.Column("external_key", sa.Text(), nullable=True),
        sa.Column("url", sa.Text(), nullable=True),
        sa.Column("created_by", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("state IN (%s)" % ",".join(f"'{s}'" for s in STATES), name="ck_tracker_links_state"),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["agent_id"], ["agents.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["issue_id"], ["issues.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("project_id", "tracker", "fingerprint"),
    )
    op.create_index("ix_tracker_links_agent_id", "tracker_links", ["agent_id"])
    op.create_index("ix_tracker_links_issue_id", "tracker_links", ["issue_id"])


def downgrade() -> None:
    op.drop_table("tracker_links")
    op.drop_table("agent_repositories")
