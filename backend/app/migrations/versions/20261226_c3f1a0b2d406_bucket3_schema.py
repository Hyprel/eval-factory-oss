# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""the Bucket 3 schema: metric roles, context snapshots, knowledge documents, alert deliveries (bucket3-contract.md §5.4)

A conversation's channel is set by the rule it is stored by, from its metadata or, when that names none, its agent
(bucket3-contract.md §2.8), and the knowledge base an agent holds in `provider_config` moves to its first knowledge document, masked as an upload is (§7).

Revision ID: c3f1a0b2d406
Revises: c3f1a0b2d405
Create Date: 2026-12-26 12:00:00.000000
"""
import hashlib
import logging

import sqlalchemy as sa
from alembic import op

log = logging.getLogger("app.migrate")

revision = "c3f1a0b2d406"
down_revision = "c3f1a0b2d405"

SAFE_WITH_PREVIOUS_RELEASE = ("there is no deployed database to run the previous release against (bucket3-contract.md §5.1). The widened "
                              "CHECKs only allow more values, the new columns have defaults or are NULL, and the updates and inserts write "
                              "what the previous release reads as before. Its knowledge base box reads empty afterwards: no judge "
                              "read it, and its text is in knowledge_documents")

SCHEMA = (
    """ALTER TABLE metrics
  ADD COLUMN role           VARCHAR(20) NOT NULL DEFAULT 'observational'
    CONSTRAINT ck_metrics_role CHECK (role IN ('deciding','observational','informational')),
  ADD COLUMN uses_knowledge BOOLEAN NOT NULL DEFAULT false,
  ADD COLUMN extraction     JSON NOT NULL DEFAULT '[]'""",
    """ALTER TABLE metrics DROP CONSTRAINT ck_metrics_type,
  ADD CONSTRAINT ck_metrics_type CHECK (type IN ('llm_judge','custom_code','deepeval','extract_code'))""",
    """ALTER TABLE scores DROP CONSTRAINT ck_scores_metric_type,
  ADD CONSTRAINT ck_scores_metric_type CHECK (metric_type IN ('llm_judge','custom_code','deepeval','extract_code','sme'))""",
    """ALTER TABLE eval_runs DROP CONSTRAINT ck_eval_runs_kind,
  ADD CONSTRAINT ck_eval_runs_kind CHECK (kind IN ('live','rescore','calibration','draft','replay','manual'))""",
    """CREATE TABLE context_snapshots (
  id           BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  project_id   INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  agent_id     INTEGER,
  sha256       VARCHAR(64) NOT NULL,
  agent_prompt TEXT NOT NULL DEFAULT '',
  knowledge    JSON NOT NULL DEFAULT '[]',
  created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
  CONSTRAINT uq_context_snapshots_agent_sha256 UNIQUE NULLS NOT DISTINCT (project_id, agent_id, sha256))""",
    """ALTER TABLE call_logs ADD COLUMN context_snapshot_id BIGINT REFERENCES context_snapshots(id) ON DELETE SET NULL""",
    """CREATE INDEX ix_call_logs_context_snapshot ON call_logs (context_snapshot_id)""",
    """CREATE TABLE knowledge_documents (
  id         BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  agent_id   INTEGER NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
  name       VARCHAR(200) NOT NULL,
  kind       VARCHAR(10) NOT NULL CONSTRAINT ck_knowledge_documents_kind CHECK (kind IN ('pdf','docx','txt','md','text')),
  text       TEXT NOT NULL,
  bytes      INTEGER NOT NULL,
  sha256     VARCHAR(64) NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now())""",
    """CREATE INDEX ix_knowledge_documents_agent ON knowledge_documents (agent_id, id)""",
    """CREATE TABLE alert_deliveries (
  id         BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  alert_id   INTEGER NOT NULL REFERENCES alert_rules(id) ON DELETE CASCADE,
  event      VARCHAR(20) NOT NULL CONSTRAINT ck_alert_deliveries_event CHECK (event IN ('breached','recovered','cannot_measure','no_data','test')),
  at         TIMESTAMPTZ NOT NULL DEFAULT now(),
  status     VARCHAR(20) NOT NULL CONSTRAINT ck_alert_deliveries_status CHECK (status IN ('sent','retrying','failed')),
  attempts   INTEGER NOT NULL DEFAULT 0,
  last_error TEXT NOT NULL DEFAULT '')""",
    """CREATE INDEX ix_alert_deliveries_alert ON alert_deliveries (alert_id, id)""",
    """ALTER TABLE alert_rules
  ADD COLUMN last_state      VARCHAR(20) CONSTRAINT ck_alert_rules_last_state
    CHECK (last_state IN ('off','insufficient_data','failing','passing','cannot_measure','no_data')),
  ADD COLUMN last_checked_at TIMESTAMPTZ,
  ADD COLUMN noticed_state   VARCHAR(20) CONSTRAINT ck_alert_rules_noticed_state
    CHECK (noticed_state IN ('off','insufficient_data','failing','passing','cannot_measure','no_data'))""",
)

CHANNEL = """UPDATE call_logs SET channel = 'chat'
WHERE channel <> 'chat' AND metadata ->> 'channel' IN ('chat','text','sms','email','whatsapp')"""
# one that names no channel takes its agent's
AGENT_CHANNEL = """UPDATE call_logs AS c SET channel = 'chat' FROM agents AS a
WHERE a.id = c.agent_id AND a.channel = 'chat' AND c.channel <> 'chat' AND coalesce(c.metadata ->> 'channel', '') = ''"""

BOXES = """SELECT id, project_id, btrim(provider_config ->> 'knowledge_base', E' \\n\\r\\t') AS typed FROM agents
WHERE provider_config ->> 'knowledge_base' IS NOT NULL ORDER BY id"""
DOCUMENT = """INSERT INTO knowledge_documents (project_id, agent_id, name, kind, text, bytes, sha256)
VALUES (:project, :agent, 'Knowledge base', 'text', :text, :bytes, :sha256)"""
POLICY = """SELECT policy FROM pii_policies WHERE project_id = :project"""
EMPTIED = """UPDATE agents SET provider_config = (provider_config::jsonb - 'knowledge_base')::json WHERE id = :agent"""


# Every metric starts Observational, so only an expert's review makes an outcome until one is made Deciding (contract §6)
OUTCOMES = """UPDATE call_logs c SET unscored = 0,
success = (SELECT bool_and(s.passed) FROM scores s WHERE s.call_log_id = c.id AND s.metric_id IS NULL AND s.metric_type = 'sme' AND s.status = 'ok')
WHERE c.success IS NOT NULL OR c.unscored > 0"""


def _move_knowledge(conn: sa.Connection) -> None:
    """Only masked text is kept, so the box's leaves the agent's configuration, which the API answers with. A text that cannot
    be masked stays where it was, for a person to add as documents; a masking setup that works for none stops the upgrade."""
    from app import intake_mask  # late: most revisions, and most databases, mask nothing

    boxes = conn.execute(sa.text(BOXES)).all()
    if boxes:
        intake_mask.mask_with({}, "ready")
    for agent in boxes:
        policy = conn.scalar(sa.text(POLICY), {"project": agent.project_id}) or {}
        try:
            masked = intake_mask.mask_with(policy, agent.typed).strip()
        except intake_mask.MaskingQuarantinedError as exc:  # its words name no input
            log.warning("agent %s: its knowledge base stays in its configuration, add it as documents: %s", agent.id, exc)
            continue
        if masked:
            encoded = masked.encode()
            conn.execute(sa.text(DOCUMENT), {"project": agent.project_id, "agent": agent.id, "text": masked, "bytes": len(encoded),
                                             "sha256": hashlib.sha256(encoded).hexdigest()})
        conn.execute(sa.text(EMPTIED), {"agent": agent.id})


def upgrade() -> None:
    conn = op.get_bind()
    for statement in (*SCHEMA, CHANNEL, AGENT_CHANNEL):
        conn.exec_driver_sql(statement)
    _move_knowledge(conn)
    conn.exec_driver_sql(OUTCOMES)
