# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""test suites: personas, profiles, suites, cases, runs and results

Six new tables, and call_logs.environment may now be "test".

Revision ID: c3f1a0b2d409
Revises: c3f1a0b2d408
Create Date: 2026-12-27 18:00:00.000000
"""
from datetime import datetime

import sqlalchemy as sa
from alembic import op

revision = "c3f1a0b2d409"
down_revision = "c3f1a0b2d408"
SAFE_WITH_PREVIOUS_RELEASE = ("ck_call_logs_environment only widens, by 'test': every value the previous release writes is still allowed, and it "
                              "reads an unknown one as plain text (enums.EnumString).")


def _in(column: str, values: tuple[str, ...], name: str) -> sa.CheckConstraint:
    return sa.CheckConstraint("%s IN (%s)" % (column, ",".join(f"'{v}'" for v in values)), name=name)


def _environments(values: str, checked: str = "") -> None:
    op.execute("ALTER TABLE call_logs DROP CONSTRAINT ck_call_logs_environment")
    op.execute(f"ALTER TABLE call_logs ADD CONSTRAINT ck_call_logs_environment CHECK (environment IN ({values})) {checked}")


def _table(name: str, *columns: sa.schema.SchemaItem) -> None:
    """A table with id, project_id (indexed) and created_at around its own columns."""
    op.create_table(
        name,
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("project_id", sa.Integer(), nullable=False),
        *columns,
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(f"ix_{name}_project_id", name, ["project_id"])


def _updated_at() -> sa.Column[datetime]:
    return sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False)


def _parent(column: str, table: str, ondelete: str, *, nullable: bool = False) -> tuple[sa.Column[int], sa.ForeignKeyConstraint]:
    return sa.Column(column, sa.Integer(), nullable=nullable), sa.ForeignKeyConstraint([column], [f"{table}.id"], ondelete=ondelete)


def upgrade() -> None:
    _environments("'production','uat','simulation','test','unknown'", "NOT VALID")  # wider than the check it replaces, so the rows on record need no scan under the lock
    _table(
        "test_personas",
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("behavior", sa.Text(), nullable=False),
        sa.Column("language", sa.String(20), server_default="en", nullable=False),
        sa.Column("is_starter", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("voice_config", sa.JSON(), nullable=True),
        _updated_at(),
        sa.UniqueConstraint("project_id", "name"),
    )
    _table(
        "test_profiles",
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("main_agent_variables", sa.JSON(), nullable=False),
        sa.Column("testing_agent_variables", sa.JSON(), nullable=False),
        _updated_at(),
        sa.UniqueConstraint("project_id", "name"),
    )
    _table(
        "test_suites",
        *_parent("agent_id", "agents", "CASCADE"),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        _updated_at(),
    )
    op.create_index("ix_test_suites_agent_id", "test_suites", ["agent_id"])
    _table(
        "test_cases",
        *_parent("suite_id", "test_suites", "CASCADE"),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("mode", sa.String(20), nullable=False),
        sa.Column("goal", sa.Text(), nullable=False),
        sa.Column("script", sa.JSON(), nullable=False),
        sa.Column("expected_outcome", sa.JSON(), nullable=False),
        sa.Column("metric_ids", sa.JSON(), nullable=False),
        *_parent("persona_id", "test_personas", "SET NULL", nullable=True),
        *_parent("profile_id", "test_profiles", "SET NULL", nullable=True),
        sa.Column("language", sa.String(20), server_default="en", nullable=False),
        sa.Column("max_turns", sa.Integer(), server_default=sa.text("15"), nullable=False),
        sa.Column("exit_phrases", sa.JSON(), nullable=False),
        sa.Column("stop_on_transfer", sa.Boolean(), server_default=sa.text("true"), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        _updated_at(),
        _in("mode", ("goal", "script"), "ck_test_cases_mode"),
    )
    for column in ("suite_id", "persona_id", "profile_id"):
        op.create_index(f"ix_test_cases_{column}", "test_cases", [column])
    _table(
        "test_suite_runs",
        *_parent("suite_id", "test_suites", "CASCADE"),
        *_parent("agent_id", "agents", "CASCADE"),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("execution_mode", sa.String(20), nullable=False),
        sa.Column("channel", sa.String(10), server_default="chat", nullable=False),
        sa.Column("snapshot", sa.JSON(), nullable=False),
        sa.Column("total", sa.Integer(), nullable=False),
        sa.Column("error", sa.Text(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        _in("status", ("queued", "running", "completed", "failed"), "ck_test_suite_runs_status"),
        _in("execution_mode", ("live_http", "prompt_simulation"), "ck_test_suite_runs_execution_mode"),
        _in("channel", ("voice", "chat"), "ck_test_suite_runs_channel"),
    )
    for column in ("suite_id", "agent_id"):
        op.create_index(f"ix_test_suite_runs_{column}", "test_suite_runs", [column])
    _table(
        "test_run_results",
        *_parent("run_id", "test_suite_runs", "CASCADE"),
        *_parent("case_id", "test_cases", "SET NULL", nullable=True),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("repeat", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(20), nullable=False),
        *_parent("call_log_id", "call_logs", "SET NULL", nullable=True),
        sa.Column("checks", sa.JSON(), nullable=False),
        sa.Column("metrics", sa.JSON(), nullable=False),
        sa.Column("error", sa.Text(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.UniqueConstraint("run_id", "position"),
        _in("status", ("queued", "running", "pass", "fail", "inconclusive", "no_verdict"), "ck_test_run_results_status"),
    )
    for column in ("case_id", "call_log_id"):
        op.create_index(f"ix_test_run_results_{column}", "test_run_results", [column])


def downgrade() -> None:
    for name in ("test_run_results", "test_suite_runs", "test_cases", "test_suites", "test_profiles", "test_personas"):
        op.drop_table(name)
    op.execute("UPDATE call_logs SET environment = 'simulation' WHERE environment = 'test'")
    _environments("'production','uat','simulation','unknown'")
