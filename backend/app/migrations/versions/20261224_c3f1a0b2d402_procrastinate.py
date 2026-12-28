# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""the Procrastinate 3.12.0 job queue schema

Saved with `procrastinate schema --read`. The app never applies it at run time: a later Procrastinate schema change is a
new revision.

Revision ID: c3f1a0b2d402
Revises: c3f1a0b2d401
Create Date: 2026-12-24 13:01:00.000000
"""
from pathlib import Path

from alembic import op

revision = "c3f1a0b2d402"
down_revision = "c3f1a0b2d401"

SAFE_WITH_PREVIOUS_RELEASE = "adds only new procrastinate_* objects; UPDATE and DELETE appear only inside function bodies"
SQL = Path(__file__).parent.parent / "sql" / "procrastinate_3_12_0.sql"


def upgrade() -> None:
    op.get_bind().exec_driver_sql(SQL.read_text(encoding="utf-8").replace("%", "%%"))  # psycopg reads a bare % as a placeholder
