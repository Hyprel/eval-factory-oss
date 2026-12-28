# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""system of record: an append-only, hash-chained audit ledger per project

One new table, sor_audit_events, and a trigger that refuses UPDATE and DELETE on it.

Revision ID: c3f1a0b2d411
Revises: c3f1a0b2d410
Create Date: 2026-12-28 12:00:00.000000
"""
import sqlalchemy as sa
from alembic import op

revision = "c3f1a0b2d411"
down_revision = "c3f1a0b2d410"


def upgrade() -> None:
    op.create_table(
        "sor_audit_events",
        sa.Column("id", sa.BigInteger(), nullable=False),
        sa.Column("project_id", sa.Integer(), nullable=False),
        sa.Column("seq", sa.BigInteger(), nullable=False),
        sa.Column("occurred_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("actor_type", sa.String(16), nullable=False),
        sa.Column("actor_id", sa.String(128), nullable=True),
        sa.Column("actor_email", sa.String(320), nullable=True),
        sa.Column("actor_role", sa.String(32), nullable=True),
        sa.Column("action", sa.String(64), nullable=False),
        sa.Column("category", sa.String(20), nullable=False),
        sa.Column("entity_type", sa.String(64), nullable=False),
        sa.Column("entity_id", sa.String(128), nullable=True),
        sa.Column("entity_name", sa.Text(), nullable=True),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("before_state", sa.JSON(), nullable=True),
        sa.Column("after_state", sa.JSON(), nullable=True),
        sa.Column("client_ip", sa.String(64), nullable=True),
        sa.Column("request_id", sa.String(128), nullable=True),
        sa.Column("prev_hash", sa.String(64), nullable=False),
        sa.Column("entry_hash", sa.String(64), nullable=False),
        sa.CheckConstraint("actor_type IN ('user','api_key','system')", name="ck_sor_audit_events_actor_type"),
        sa.CheckConstraint("category IN ('auth','configuration','evaluation','governance','ingestion')", name="ck_sor_audit_events_category"),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("project_id", "seq", name="uq_sor_audit_events_project_id_seq"),
    )
    op.create_index("ix_sor_audit_events_project_id", "sor_audit_events", ["project_id"])
    op.create_index("ix_sor_audit_events_project_occurred", "sor_audit_events", ["project_id", "occurred_at"])
    op.create_index("ix_sor_audit_events_project_category", "sor_audit_events", ["project_id", "category"])
    # deleting a whole project (demo_project.delete_project) names it in sor.purge_project for its own transaction
    op.execute("""
        CREATE FUNCTION sor_audit_events_immutable() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            IF TG_OP = 'DELETE' THEN
                IF current_setting('sor.purge_project', true) = OLD.project_id::text THEN
                    RETURN OLD;
                END IF;
            END IF;
            RAISE EXCEPTION 'sor_audit_events is append-only' USING ERRCODE = '55000';
        END
        $$""")
    op.execute("CREATE TRIGGER sor_audit_events_immutable BEFORE UPDATE OR DELETE ON sor_audit_events "
               "FOR EACH ROW EXECUTE FUNCTION sor_audit_events_immutable()")


def downgrade() -> None:
    op.execute("DROP TRIGGER sor_audit_events_immutable ON sor_audit_events")
    op.execute("DROP FUNCTION sor_audit_events_immutable()")
    op.drop_table("sor_audit_events")
