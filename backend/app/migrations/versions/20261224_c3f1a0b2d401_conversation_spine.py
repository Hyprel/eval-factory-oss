# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""the conversation spine: new columns on call_logs and the tables Bucket 2 writes

Conversation content moves to ClickHouse (app/analytics_store.py); Postgres keeps what changes. A conversation stays one per
project, source and external id.

Revision ID: c3f1a0b2d401
Revises: b7d2e91c4a60
Create Date: 2026-12-24 13:00:00.000000
"""
from alembic import op

revision = "c3f1a0b2d401"
down_revision = "b7d2e91c4a60"

SAFE_WITH_PREVIOUS_RELEASE = ("there is no deployed database to run the previous release against (contract §2), so this revision tightens "
                              "call_logs without a rolling-upgrade step: the previous release cannot insert conversations after it")

STATEMENTS = (
    """CREATE SEQUENCE content_version_seq AS BIGINT""",
    """ALTER TABLE call_logs
  ADD COLUMN started_at        TIMESTAMPTZ,
  ADD COLUMN started_at_source VARCHAR(10),
  ADD COLUMN external_id_source VARCHAR(20) NOT NULL DEFAULT 'provided',
  ADD COLUMN agent_version     VARCHAR(200),
  ADD COLUMN channel           VARCHAR(10) NOT NULL DEFAULT 'voice',
  ADD COLUMN capabilities      TEXT[] NOT NULL DEFAULT '{}',
  ADD COLUMN tags              TEXT[] NOT NULL DEFAULT '{}',
  ADD COLUMN content_version   BIGINT NOT NULL DEFAULT 0,
  ADD COLUMN last_ingested_at  TIMESTAMPTZ""",
    """UPDATE call_logs SET started_at = COALESCE(call_started_at, created_at),
  started_at_source = CASE WHEN call_started_at IS NULL THEN 'received' ELSE 'provided' END,
  environment = COALESCE(environment, 'production'),
  external_id = CASE WHEN external_id = '' THEN 'call-' || gen_random_uuid() ELSE external_id END""",
    """ALTER TABLE call_logs DROP CONSTRAINT ck_call_logs_environment""",
    """ALTER TABLE call_logs
  ALTER COLUMN started_at SET NOT NULL,
  ALTER COLUMN started_at_source SET NOT NULL,
  ALTER COLUMN environment SET NOT NULL,
  ALTER COLUMN environment SET DEFAULT 'unknown',
  ADD CONSTRAINT ck_call_logs_environment CHECK (environment IN ('production','uat','simulation','unknown')),
  ADD CONSTRAINT ck_call_logs_started_at_source CHECK (started_at_source IN ('provided','received')),
  ADD CONSTRAINT ck_call_logs_external_id_source CHECK (external_id_source IN ('provided','trace_fallback','generated')),
  ADD CONSTRAINT ck_call_logs_channel CHECK (channel IN ('voice','chat')),
  ADD CONSTRAINT ck_call_logs_external_id CHECK (external_id <> '')""",
    """CREATE INDEX ix_call_logs_project_external ON call_logs (project_id, external_id)""",
    """CREATE INDEX ix_call_logs_project_started ON call_logs (project_id, started_at DESC, id DESC)""",
    """CREATE TABLE conversation_sources (
  conversation_id INTEGER NOT NULL REFERENCES call_logs(id) ON DELETE CASCADE,
  source          VARCHAR(30) NOT NULL,
  first_seen_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
  last_seen_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
  PRIMARY KEY (conversation_id, source))""",
    """INSERT INTO conversation_sources SELECT id, source, created_at, created_at FROM call_logs""",
    """CREATE TABLE deleted_conversations (
  id              BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  project_id      INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  source          VARCHAR(30) NOT NULL DEFAULT '',
  external_id_sha256 VARCHAR(64) NOT NULL,
  conversation_id INTEGER NOT NULL,
  started_at      TIMESTAMPTZ NOT NULL,
  reason          VARCHAR(20) NOT NULL CONSTRAINT ck_deleted_conversations_reason CHECK (reason IN ('user','retention','agent','merged')),
  deleted_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
  files_removed_at TIMESTAMPTZ,
  purged_at       TIMESTAMPTZ)""",
    """CREATE INDEX ix_deleted_conversations_ref ON deleted_conversations (project_id, source, external_id_sha256)""",
    """CREATE INDEX ix_deleted_conversations_unpurged ON deleted_conversations (deleted_at) WHERE purged_at IS NULL""",
    """ALTER TABLE agents ADD COLUMN channel VARCHAR(10) NOT NULL DEFAULT 'voice'
  CONSTRAINT ck_agents_channel CHECK (channel IN ('voice','chat'))""",
    """ALTER TABLE projects ADD COLUMN retention_days INTEGER CONSTRAINT ck_projects_retention_days CHECK (retention_days >= 1)""",
    """ALTER TABLE metrics ADD COLUMN scoring_version INTEGER, ADD COLUMN archived_at TIMESTAMPTZ""",
    """UPDATE metrics SET scoring_version = version""",
    """CREATE UNIQUE INDEX uq_metric_versions_metric_version ON metric_versions (metric_id, version)""",
    """CREATE TABLE eval_runs (
  id             BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  project_id     INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  kind           VARCHAR(20) NOT NULL CONSTRAINT ck_eval_runs_kind CHECK (kind IN ('live','rescore','manual')),
  status         VARCHAR(20) NOT NULL CONSTRAINT ck_eval_runs_status CHECK (status IN ('open','running','done','failed')),
  live_key       VARCHAR(64),
  engine_version VARCHAR(40) NOT NULL,
  metric_versions JSON NOT NULL,
  scope          JSON NOT NULL DEFAULT '{}',
  total          INTEGER NOT NULL DEFAULT 0,
  requested_by   VARCHAR(320) NOT NULL DEFAULT '',
  error          TEXT NOT NULL DEFAULT '',
  created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
  finished_at    TIMESTAMPTZ,
  UNIQUE (project_id, live_key))""",
    """CREATE TABLE human_labels (
  id              BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  project_id      INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  conversation_id INTEGER REFERENCES call_logs(id) ON DELETE SET NULL,
  metric_id       INTEGER NOT NULL REFERENCES metrics(id) ON DELETE CASCADE,
  metric_version  INTEGER NOT NULL,
  reviewer_key    VARCHAR(320) NOT NULL,
  reviewer        VARCHAR(320) NOT NULL DEFAULT '',
  reviewer_email  VARCHAR(320),
  agrees          BOOLEAN NOT NULL,
  judged_state    VARCHAR(20) CONSTRAINT ck_human_labels_judged_state CHECK (judged_state IN ('pass','fail','not_applicable','not_derivable','error')),
  judged_value    JSON,
  expected_value  JSON,
  comment         TEXT NOT NULL DEFAULT '',
  pinned_text     TEXT,
  pinned_sha256   VARCHAR(64),
  created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
  archived_at     TIMESTAMPTZ,
  archived_reason VARCHAR(20) CONSTRAINT ck_human_labels_archived_reason CHECK (archived_reason IN ('replaced','removed','conversation_deleted')))""",
    """CREATE UNIQUE INDEX uq_human_labels_active ON human_labels (conversation_id, metric_id, metric_version, reviewer_key) WHERE archived_at IS NULL""",
    """CREATE INDEX ix_human_labels_metric ON human_labels (metric_id) WHERE archived_at IS NULL""",
    """CREATE TABLE issue_conversations (
  issue_id        INTEGER NOT NULL REFERENCES issues(id) ON DELETE CASCADE,
  conversation_id INTEGER NOT NULL REFERENCES call_logs(id) ON DELETE CASCADE,
  quote           TEXT NOT NULL DEFAULT '',
  span            VARCHAR(200) NOT NULL DEFAULT '',
  note            TEXT NOT NULL DEFAULT '',
  metrics         JSON NOT NULL DEFAULT '[]',
  added_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
  detached_at     TIMESTAMPTZ,
  PRIMARY KEY (issue_id, conversation_id))""",
    """CREATE INDEX ix_issue_conversations_conversation ON issue_conversations (conversation_id)""",
    """CREATE TABLE sources (
  id            INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  project_id    INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  agent_id      INTEGER REFERENCES agents(id) ON DELETE SET NULL,
  name          VARCHAR(200) NOT NULL,
  connector     VARCHAR(30) NOT NULL,                       -- PullConnector.name
  config        JSON NOT NULL DEFAULT '{}',                 -- valid against the connector's Config; never a secret
  credential_id INTEGER REFERENCES credentials(id) ON DELETE SET NULL,
  poll_interval_minutes INTEGER NOT NULL DEFAULT 120 CONSTRAINT ck_sources_poll_interval CHECK (poll_interval_minutes >= 5),
  quiet_window_minutes  INTEGER NOT NULL DEFAULT 20 CONSTRAINT ck_sources_quiet_window CHECK (quiet_window_minutes >= 1),
  cursor        JSONB NOT NULL,                             -- {"last_cutoff": "2026-12-24T08:40:00Z"}
  enabled       BOOLEAN NOT NULL DEFAULT false,
  evaluate      BOOLEAN NOT NULL DEFAULT true,
  created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
  UNIQUE (project_id, name))""",
    """CREATE TABLE source_runs (
  id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  source_id   INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
  started_by  VARCHAR(10) NOT NULL CONSTRAINT ck_source_runs_started_by CHECK (started_by IN ('schedule','manual')),
  status      VARCHAR(10) NOT NULL CONSTRAINT ck_source_runs_status CHECK (status IN ('done','failed')),
  last_cutoff TIMESTAMPTZ NOT NULL,                         -- the window read: (last_cutoff, cutoff]
  cutoff      TIMESTAMPTZ NOT NULL,
  accepted    INTEGER NOT NULL DEFAULT 0,
  updated     INTEGER NOT NULL DEFAULT 0,
  skipped     INTEGER NOT NULL DEFAULT 0,
  rejected    INTEGER NOT NULL DEFAULT 0,
  rejections  JSON NOT NULL DEFAULT '[]',                   -- Rejection[], the first 500
  warnings    JSON NOT NULL DEFAULT '[]',
  error       TEXT NOT NULL DEFAULT '',
  started_at  TIMESTAMPTZ NOT NULL,
  duration_ms INTEGER NOT NULL)""",
    """CREATE INDEX ix_source_runs_source ON source_runs (source_id, started_at DESC)""",
)


def upgrade() -> None:
    for statement in STATEMENTS:
        op.get_bind().exec_driver_sql(statement.replace("%", "%%"))
