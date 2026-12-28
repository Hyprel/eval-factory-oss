# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""baseline: the database as the app has always built it

Creates what is missing and nothing else, so the same revision builds an empty database and leaves a complete one as
it is: production needs no manual stamp, and a database that is some releases behind is brought up to date exactly as
the startup code did before migrations (create_all, then add the missing columns, then the missing indexes).

It looks at the database first and only then acts. `CREATE INDEX IF NOT EXISTS` takes a ShareLock on a table that
already has the index, and `ADD COLUMN IF NOT EXISTS` an AccessExclusiveLock on one that already has the column, so
asking the database about each one would lock every table for the whole migration on a database that is complete.

META is a frozen copy of the tables in models.py and insights_models.py when migrations began. It is never edited and
never imports the live models: a later change to the schema is a new revision.

A column the startup code added to a table that already had rows kept its DEFAULT, and lost NOT NULL when there was no
default to give it (a column cannot be NOT NULL on rows that have no value). add_ddl keeps that rule, so a database
that is behind ends up as it would have, not stricter.

Revision ID: ababfabf3a95
Revises:
"""
from typing import Any

import sqlalchemy as sa
from alembic import op
from sqlalchemy.schema import CreateColumn, CreateIndex, CreateTable

revision = "ababfabf3a95"
down_revision = None

META = sa.MetaData()

sa.Table(
    "activity",
    META,
    sa.Column("id", sa.Integer(), primary_key=True),
    sa.Column("project_id", sa.Integer(), nullable=False, index=True),
    sa.Column("trace_id", sa.String(32), nullable=False, index=True),
    sa.Column("parent_trace_id", sa.String(32)),
    sa.Column("kind", sa.String(20), nullable=False),
    sa.Column("level", sa.String(10), nullable=False, default="info"),
    sa.Column("message", sa.Text()),
    sa.Column("agent_id", sa.Integer()),
    sa.Column("name", sa.String(300), nullable=False),
    sa.Column("user", sa.String(200)),
    sa.Column("started_at", sa.DateTime(timezone=True), nullable=False, index=True),
    sa.Column("duration_ms", sa.Float(), nullable=False, default=0.0),
    sa.Column("status", sa.String(10), nullable=False, default="ok"),
    sa.Column("http_status", sa.Integer()),
    sa.Column("spans", sa.Integer(), nullable=False, default=0),
    sa.Column("errors", sa.Integer(), nullable=False, default=0),
    sa.Column("llm_calls", sa.Integer(), nullable=False, default=0),
    sa.Column("llm_errors", sa.Integer(), nullable=False, default=0),
    sa.Column("tokens", sa.Integer(), nullable=False, default=0),
    sa.Column("models", sa.JSON(), nullable=False),
    sa.Column("error", sa.String(300)),
)

sa.Table(
    "projects",
    META,
    sa.Column("id", sa.Integer(), primary_key=True),
    sa.Column("name", sa.String(200), nullable=False),
    sa.Column("org_id", sa.String(64)),
    sa.Column("settings", sa.JSON(), nullable=False),
    sa.Column("timezone", sa.String(64), nullable=False, server_default="Asia/Kolkata", default="Asia/Kolkata"),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    sa.Index("ix_projects_org_id", "org_id", unique=True),
)

sa.Table(
    "api_keys",
    META,
    sa.Column("id", sa.Integer(), primary_key=True),
    sa.Column("project_id", sa.Integer(), sa.ForeignKey("projects.id"), nullable=False, index=True),
    sa.Column("name", sa.String(200), nullable=False),
    sa.Column("prefix", sa.String(16), nullable=False),
    sa.Column("key_hash", sa.String(64), nullable=False, unique=True, index=True),
    sa.Column("last_used_at", sa.DateTime(timezone=True)),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
)

sa.Table(
    "credentials",
    META,
    sa.Column("id", sa.Integer(), primary_key=True),
    sa.Column("project_id", sa.Integer(), sa.ForeignKey("projects.id"), nullable=False, index=True),
    sa.Column("provider", sa.String(40), nullable=False, index=True),
    sa.Column("name", sa.String(200), nullable=False, default="default"),
    sa.Column("secret_enc", sa.Text(), nullable=False),
    sa.Column("hint", sa.String(40), nullable=False, default=""),
    sa.Column("meta", sa.JSON(), nullable=False),
    sa.Column("source", sa.String(20), nullable=False, default="ui"),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    sa.UniqueConstraint("project_id", "provider", "name"),
)

sa.Table(
    "harvester_runs",
    META,
    sa.Column("id", sa.Integer(), primary_key=True),
    sa.Column("project_id", sa.Integer(), sa.ForeignKey("projects.id"), nullable=False, index=True),
    sa.Column("industry", sa.String(80), nullable=False),
    sa.Column("status", sa.String(20), nullable=False, default="running"),
    sa.Column("stage", sa.String(40), nullable=False, default=""),
    sa.Column("log", sa.Text(), nullable=False, default=""),
    sa.Column("error", sa.Text(), nullable=False, default=""),
    sa.Column("intents", sa.JSON(), nullable=False),
    sa.Column("stats", sa.JSON(), nullable=False),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    sa.Column("finished_at", sa.DateTime(timezone=True)),
)

sa.Table(
    "insight_facets",
    META,
    sa.Column("id", sa.Integer(), primary_key=True),
    sa.Column("project_id", sa.Integer(), sa.ForeignKey("projects.id"), nullable=False, index=True),
    sa.Column("key", sa.String(80), nullable=False),
    sa.Column("name", sa.String(120), nullable=False),
    sa.Column("instruction", sa.Text(), nullable=False, default=""),
    sa.Column("kind", sa.String(20), nullable=False, default="custom"),
    sa.Column("auto", sa.Boolean(), nullable=False, default=False),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    sa.UniqueConstraint("project_id", "key"),
)

sa.Table(
    "agents",
    META,
    sa.Column("id", sa.Integer(), primary_key=True),
    sa.Column("project_id", sa.Integer(), sa.ForeignKey("projects.id"), nullable=False, index=True),
    sa.Column("name", sa.String(200), nullable=False),
    sa.Column("description", sa.Text(), nullable=False, default=""),
    sa.Column("language", sa.String(20), nullable=False, default="en"),
    sa.Column("provider", sa.String(40), nullable=False, default="vapi"),
    sa.Column("provider_config", sa.JSON(), nullable=False),
    sa.Column("credential_id", sa.Integer(), sa.ForeignKey("credentials.id", ondelete="SET NULL")),
    sa.Column("loop_jobs", sa.JSON(), nullable=False),
    sa.Column("platform_prompt", sa.Text()),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
)

sa.Table(
    "insight_maps",
    META,
    sa.Column("id", sa.Integer(), primary_key=True),
    sa.Column("project_id", sa.Integer(), sa.ForeignKey("projects.id"), nullable=False, index=True),
    sa.Column("facet_id", sa.Integer(), sa.ForeignKey("insight_facets.id", ondelete="CASCADE"), nullable=False, unique=True),
    sa.Column("model", sa.String(160), nullable=False, default=""),
    sa.Column("item_count", sa.Integer(), nullable=False, default=0),
    sa.Column("groups", sa.JSON(), nullable=False),
    sa.Column("loose_below", sa.Float(), nullable=False, default=0.0),
    sa.Column("none_below", sa.Float(), nullable=False, default=0.0),
    sa.Column("named_by", sa.String(160), nullable=False, default=""),
    sa.Column("arrays", sa.LargeBinary(), nullable=False, default=b""),
    sa.Column("built_at", sa.DateTime(timezone=True), nullable=False),
)

sa.Table(
    "agent_versions",
    META,
    sa.Column("id", sa.Integer(), primary_key=True),
    sa.Column("project_id", sa.Integer(), sa.ForeignKey("projects.id"), nullable=False, index=True),
    sa.Column("agent_id", sa.Integer(), sa.ForeignKey("agents.id", ondelete="CASCADE"), nullable=False, index=True),
    sa.Column("number", sa.Integer(), nullable=False),
    sa.Column("prompt", sa.Text(), nullable=False, default=""),
    sa.Column("status", sa.String(20), nullable=False, default="draft"),
    sa.Column("source", sa.String(20), nullable=False, default="manual"),
    sa.Column("note", sa.String(300), nullable=False, default=""),
    sa.Column("issue_ids", sa.JSON(), nullable=False),
    sa.Column("hunks", sa.JSON(), nullable=False),
    sa.Column("rationale", sa.Text(), nullable=False, default=""),
    sa.Column("set_aside", sa.JSON(), nullable=False),
    sa.Column("first_message", sa.Text()),
    sa.Column("test", sa.JSON(), nullable=False),
    sa.Column("released_at", sa.DateTime(timezone=True)),
    sa.Column("created_by", sa.String(200), nullable=False, default=""),
    sa.Column("released_by", sa.String(200), nullable=False, default=""),
    sa.Column("base_prompt", sa.Text()),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    sa.UniqueConstraint("agent_id", "number"),
)

sa.Table(
    "call_logs",
    META,
    sa.Column("id", sa.Integer(), primary_key=True),
    sa.Column("project_id", sa.Integer(), sa.ForeignKey("projects.id"), nullable=False, index=True),
    sa.Column("agent_id", sa.Integer(), sa.ForeignKey("agents.id", ondelete="SET NULL"), index=True),
    sa.Column("source", sa.String(30), nullable=False, default="api"),
    sa.Column("external_id", sa.String(200), nullable=False, default=""),
    sa.Column("status", sa.String(20), nullable=False, default="received"),
    sa.Column("success", sa.Boolean()),
    sa.Column("unscored", sa.Integer(), nullable=False, default=0),
    sa.Column("transcript", sa.JSON(), nullable=False),
    sa.Column("duration_s", sa.Float(), nullable=False, default=0.0),
    sa.Column("ended_reason", sa.String(80), nullable=False, default=""),
    sa.Column("recording_url", sa.String(1000), nullable=False, default=""),
    sa.Column("recording_path", sa.String(500), nullable=False, default=""),
    sa.Column("customer_number", sa.String(60), nullable=False, default=""),
    sa.Column("latency", sa.JSON(), nullable=False),
    sa.Column("metadata", sa.JSON(), nullable=False),
    sa.Column("dynamic_variables", sa.JSON(), nullable=False),
    sa.Column("error", sa.Text(), nullable=False, default=""),
    sa.Column("environment", sa.String(20)),
    sa.Column("call_started_at", sa.DateTime(timezone=True)),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    sa.UniqueConstraint("project_id", "source", "external_id"),
    sa.Index("ix_call_logs_project_stamp", "project_id", sa.func.coalesce(sa.literal_column("call_started_at"), sa.literal_column("created_at"))),
)

sa.Table(
    "memories",
    META,
    sa.Column("id", sa.Integer(), primary_key=True),
    sa.Column("project_id", sa.Integer(), sa.ForeignKey("projects.id"), nullable=False, index=True),
    sa.Column("agent_id", sa.Integer(), sa.ForeignKey("agents.id", ondelete="CASCADE"), index=True),
    sa.Column("text", sa.Text(), nullable=False, default=""),
    sa.Column("applies_to", sa.String(10), nullable=False, default="both"),
    sa.Column("note_ids", sa.JSON(), nullable=False),
    sa.Column("enabled", sa.Boolean(), nullable=False, default=True),
    sa.Column("batch", sa.Integer(), nullable=False, default=1),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
)

sa.Table(
    "metrics",
    META,
    sa.Column("id", sa.Integer(), primary_key=True),
    sa.Column("project_id", sa.Integer(), sa.ForeignKey("projects.id"), nullable=False, index=True),
    sa.Column("agent_id", sa.Integer(), sa.ForeignKey("agents.id", ondelete="CASCADE")),
    sa.Column("name", sa.String(200), nullable=False),
    sa.Column("slug", sa.String(200), nullable=False),
    sa.Column("description", sa.Text(), nullable=False, default=""),
    sa.Column("type", sa.String(20), nullable=False, default="llm_judge"),
    sa.Column("eval_type", sa.String(20), nullable=False, default="binary"),
    sa.Column("enum_values", sa.JSON(), nullable=False),
    sa.Column("prompt", sa.Text(), nullable=False, default=""),
    sa.Column("code", sa.Text(), nullable=False, default=""),
    sa.Column("trigger", sa.String(20), nullable=False, default="always"),
    sa.Column("trigger_prompt", sa.Text(), nullable=False, default=""),
    sa.Column("trigger_code", sa.Text(), nullable=False, default=""),
    sa.Column("pass_condition", sa.JSON(), nullable=False),
    sa.Column("model", sa.JSON(), nullable=False),
    sa.Column("enabled", sa.Boolean(), nullable=False, default=True),
    sa.Column("version", sa.Integer(), nullable=False, default=1),
    sa.Column("builtin_key", sa.String(80)),
    sa.Column("category", sa.String(60), nullable=False, default=""),
    sa.Column("criteria", sa.Text(), nullable=False, default=""),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    sa.UniqueConstraint("project_id", "slug"),
)

sa.Table(
    "sim_runs",
    META,
    sa.Column("id", sa.Integer(), primary_key=True),
    sa.Column("project_id", sa.Integer(), sa.ForeignKey("projects.id"), nullable=False, index=True),
    sa.Column("agent_id", sa.Integer(), sa.ForeignKey("agents.id", ondelete="CASCADE"), nullable=False, index=True),
    sa.Column("environment", sa.String(20), nullable=False, default="production"),
    sa.Column("purpose", sa.String(20), nullable=False, default="manual"),
    sa.Column("version_number", sa.Integer()),
    sa.Column("scenario", sa.Text(), nullable=False, default=""),
    sa.Column("script", sa.JSON(), nullable=False),
    sa.Column("variables", sa.JSON(), nullable=False),
    sa.Column("source_call_id", sa.Integer()),
    sa.Column("status", sa.String(20), nullable=False, default="queued"),
    sa.Column("log", sa.JSON(), nullable=False),
    sa.Column("external_id", sa.String(200), nullable=False, default=""),
    sa.Column("call_log_id", sa.Integer()),
    sa.Column("error", sa.Text(), nullable=False, default=""),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    sa.Column("finished_at", sa.DateTime(timezone=True)),
)

sa.Table(
    "agent_metric_off",
    META,
    sa.Column("id", sa.Integer(), primary_key=True),
    sa.Column("agent_id", sa.Integer(), sa.ForeignKey("agents.id", ondelete="CASCADE"), nullable=False, index=True),
    sa.Column("metric_id", sa.Integer(), sa.ForeignKey("metrics.id", ondelete="CASCADE"), nullable=False, index=True),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    sa.UniqueConstraint("agent_id", "metric_id"),
)

sa.Table(
    "alert_rules",
    META,
    sa.Column("id", sa.Integer(), primary_key=True),
    sa.Column("project_id", sa.Integer(), sa.ForeignKey("projects.id"), nullable=False, index=True),
    sa.Column("name", sa.String(200), nullable=False),
    sa.Column("metric_id", sa.Integer(), sa.ForeignKey("metrics.id", ondelete="CASCADE"), nullable=False, index=True),
    sa.Column("agent_id", sa.Integer(), sa.ForeignKey("agents.id", ondelete="CASCADE")),
    sa.Column("window_hours", sa.Integer(), nullable=False, default=24),
    sa.Column("threshold", sa.Float(), nullable=False, default=0.9),
    sa.Column("min_evaluations", sa.Integer(), nullable=False, default=10),
    sa.Column("enabled", sa.Boolean(), nullable=False, default=True),
    sa.Column("webhook_url", sa.String(1000), nullable=False, default=""),
    sa.Column("last_status", sa.String(20), nullable=False, default=""),
    sa.Column("last_fired_at", sa.DateTime(timezone=True)),
    sa.Column("last_error", sa.Text(), nullable=False, default=""),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
)

sa.Table(
    "feedback",
    META,
    sa.Column("id", sa.Integer(), primary_key=True),
    sa.Column("project_id", sa.Integer(), sa.ForeignKey("projects.id"), nullable=False, index=True),
    sa.Column("metric_id", sa.Integer(), sa.ForeignKey("metrics.id", ondelete="CASCADE"), nullable=False, index=True),
    sa.Column("call_log_id", sa.Integer(), sa.ForeignKey("call_logs.id", ondelete="CASCADE")),
    sa.Column("agrees", sa.Boolean(), nullable=False),
    sa.Column("judged_value", sa.JSON()),
    sa.Column("expected_value", sa.JSON()),
    sa.Column("comment", sa.Text(), nullable=False, default=""),
    sa.Column("reviewer", sa.String(320), nullable=False, default=""),
    sa.Column("reviewer_email", sa.String(320)),
    sa.Column("history", sa.JSON(), nullable=False),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    sa.Column("updated_at", sa.DateTime(timezone=True)),
    sa.UniqueConstraint("metric_id", "call_log_id"),
)

sa.Table(
    "insight_items",
    META,
    sa.Column("id", sa.Integer(), primary_key=True),
    sa.Column("project_id", sa.Integer(), sa.ForeignKey("projects.id"), nullable=False, index=True),
    sa.Column("facet_id", sa.Integer(), sa.ForeignKey("insight_facets.id", ondelete="CASCADE"), nullable=False, index=True),
    sa.Column("call_log_id", sa.Integer(), sa.ForeignKey("call_logs.id", ondelete="CASCADE"), nullable=False, index=True),
    sa.Column("text", sa.Text(), nullable=False, default=""),
    sa.Column("source_hash", sa.String(40), nullable=False, default=""),
    sa.Column("vector", sa.LargeBinary()),
    sa.Column("model", sa.String(160), nullable=False, default=""),
    sa.Column("map_id", sa.Integer()),
    sa.Column("group_no", sa.Integer()),
    sa.Column("sub_no", sa.Integer()),
    sa.Column("x", sa.Float()),
    sa.Column("y", sa.Float()),
    sa.Column("sim", sa.Float()),
    sa.Column("fit", sa.String(10)),
    sa.Column("live", sa.Boolean()),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    sa.UniqueConstraint("facet_id", "call_log_id"),
)

sa.Table(
    "issues",
    META,
    sa.Column("id", sa.Integer(), primary_key=True),
    sa.Column("project_id", sa.Integer(), sa.ForeignKey("projects.id"), nullable=False, index=True),
    sa.Column("agent_id", sa.Integer(), sa.ForeignKey("agents.id", ondelete="CASCADE"), nullable=False, index=True),
    sa.Column("title", sa.String(200), nullable=False),
    sa.Column("kind", sa.String(20), nullable=False, default="business"),
    sa.Column("cause", sa.String(80), nullable=False),
    sa.Column("metric_id", sa.Integer(), sa.ForeignKey("metrics.id", ondelete="SET NULL")),
    sa.Column("metric_name", sa.String(200), nullable=False, default=""),
    sa.Column("status", sa.String(20), nullable=False, default="open"),
    sa.Column("evidence", sa.JSON(), nullable=False),
    sa.Column("verified_at", sa.DateTime(timezone=True)),
    sa.Column("reopened", sa.Integer(), default=0),
    sa.Column("escalated_reason", sa.Text()),
    sa.Column("escalated_at", sa.DateTime(timezone=True)),
    sa.Column("escalated_version", sa.Integer()),
    sa.Column("escalated_by", sa.String(200)),
    sa.Column("reopened_by", sa.String(20)),
    sa.Column("resolved_at", sa.DateTime(timezone=True)),
    sa.Column("resolved_by", sa.String(200)),
    sa.Column("resolved_note", sa.Text()),
    sa.Column("reopened_manually_at", sa.DateTime(timezone=True)),
    sa.Column("reopened_manually_by", sa.String(200)),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    sa.UniqueConstraint("agent_id", "cause", "metric_name"),
)

sa.Table(
    "metric_versions",
    META,
    sa.Column("id", sa.Integer(), primary_key=True),
    sa.Column("metric_id", sa.Integer(), sa.ForeignKey("metrics.id", ondelete="CASCADE"), nullable=False, index=True),
    sa.Column("version", sa.Integer(), nullable=False),
    sa.Column("snapshot", sa.JSON(), nullable=False),
    sa.Column("note", sa.String(300), nullable=False, default=""),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
)

sa.Table(
    "scores",
    META,
    sa.Column("id", sa.Integer(), primary_key=True),
    sa.Column("project_id", sa.Integer(), sa.ForeignKey("projects.id"), nullable=False, index=True),
    sa.Column("call_log_id", sa.Integer(), sa.ForeignKey("call_logs.id", ondelete="CASCADE"), index=True),
    sa.Column("metric_id", sa.Integer(), sa.ForeignKey("metrics.id", ondelete="SET NULL"), index=True),
    sa.Column("metric_name", sa.String(200), nullable=False),
    sa.Column("metric_slug", sa.String(200), nullable=False, default=""),
    sa.Column("metric_version", sa.Integer(), nullable=False, default=1),
    sa.Column("metric_type", sa.String(20), nullable=False, default="llm_judge"),
    sa.Column("eval_type", sa.String(20), nullable=False, default="binary"),
    sa.Column("status", sa.String(20), nullable=False, default="ok"),
    sa.Column("value", sa.JSON()),
    sa.Column("passed", sa.Boolean()),
    sa.Column("explanation", sa.Text(), nullable=False, default=""),
    sa.Column("evidence", sa.JSON(), nullable=False),
    sa.Column("details", sa.JSON(), nullable=False),
    sa.Column("latency_ms", sa.Integer(), nullable=False, default=0),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
)

sa.Table(
    "sme_notes",
    META,
    sa.Column("id", sa.Integer(), primary_key=True),
    sa.Column("project_id", sa.Integer(), sa.ForeignKey("projects.id"), nullable=False, index=True),
    sa.Column("agent_id", sa.Integer(), sa.ForeignKey("agents.id", ondelete="SET NULL"), index=True),
    sa.Column("call_log_id", sa.Integer(), sa.ForeignKey("call_logs.id", ondelete="CASCADE"), nullable=False, index=True),
    sa.Column("reason", sa.Text(), nullable=False, default=""),
    sa.Column("author", sa.String(200), nullable=False, default=""),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
)

sa.Table(
    "spans",
    META,
    sa.Column("id", sa.Integer(), primary_key=True),
    sa.Column("project_id", sa.Integer(), sa.ForeignKey("projects.id"), nullable=False, index=True),
    sa.Column("call_log_id", sa.Integer(), sa.ForeignKey("call_logs.id", ondelete="CASCADE"), index=True),
    sa.Column("agent_id", sa.Integer(), index=True),
    sa.Column("source", sa.String(20), nullable=False, default="otel"),
    sa.Column("source_call_id", sa.Integer(), index=True),
    sa.Column("trace_id", sa.String(32), nullable=False, index=True),
    sa.Column("span_id", sa.String(16), nullable=False),
    sa.Column("parent_span_id", sa.String(16), nullable=False, default=""),
    sa.Column("name", sa.String(300), nullable=False, default=""),
    sa.Column("kind", sa.String(20), nullable=False, default="OTHER"),
    sa.Column("start_time", sa.DateTime(timezone=True), nullable=False),
    sa.Column("end_time", sa.DateTime(timezone=True), nullable=False),
    sa.Column("duration_ms", sa.Float(), nullable=False, default=0.0),
    sa.Column("status", sa.String(10), nullable=False, default="unset"),
    sa.Column("status_message", sa.Text(), nullable=False, default=""),
    sa.Column("model", sa.String(200), nullable=False, default=""),
    sa.Column("input", sa.Text(), nullable=False, default=""),
    sa.Column("output", sa.Text(), nullable=False, default=""),
    sa.Column("prompt_tokens", sa.Integer()),
    sa.Column("completion_tokens", sa.Integer()),
    sa.Column("total_tokens", sa.Integer()),
    sa.Column("attributes", sa.JSON(), nullable=False),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    sa.UniqueConstraint("project_id", "trace_id", "span_id"),
    sa.Index("ix_spans_project_agent_start", "project_id", "agent_id", "start_time"),
)


def add_ddl(col: sa.Column[Any]) -> str:
    ddl = str(CreateColumn(col).compile(dialect=op.get_bind().dialect))
    if col.server_default is not None:
        return ddl  # the compiled DDL already carries its DEFAULT
    if not col.nullable and isinstance(col.default, sa.ColumnDefault) and col.default.is_scalar:
        value = col.default.arg
        literal = {True: "TRUE", False: "FALSE"}[value] if isinstance(value, bool) else (str(value) if isinstance(value, (int, float)) else "'" + str(value).replace("'", "''") + "'")
        return ddl + f" DEFAULT {literal}"
    return ddl.replace(" NOT NULL", "") if not col.nullable else ddl


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    existing = set(inspector.get_table_names())
    for table in META.sorted_tables:
        if table.name not in existing:
            op.execute(CreateTable(table, if_not_exists=True))
            for index in table.indexes:
                op.execute(CreateIndex(index, if_not_exists=True))
            continue
        have = {c["name"] for c in inspector.get_columns(table.name)}
        for col in table.columns:
            if col.name not in have:
                op.execute(f'ALTER TABLE "{table.name}" ADD COLUMN IF NOT EXISTS {add_ddl(col)}')
        have_indexes = {i["name"] for i in inspector.get_indexes(table.name)}
        for index in table.indexes:
            if index.name not in have_indexes:
                op.execute(CreateIndex(index, if_not_exists=True))
