# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""${message}

Revision ID: ${up_revision}
Revises: ${down_revision | comma,n}
Create Date: ${create_date}
"""
import sqlalchemy as sa
from alembic import op
${imports if imports else ""}
revision = ${repr(up_revision)}
down_revision = ${repr(down_revision)}

# A release only adds, so the previous release can run on the result. A drop, rename, type change, SET NOT NULL, new NOT
# NULL column without a default, or constraint or unique index on an existing table fails tests/test_migrations.py
# unless this line says why it is safe with the previous release (docs/backend/app/db.md).
# SAFE_WITH_PREVIOUS_RELEASE = "..."


def upgrade() -> None:
    ${upgrades if upgrades else "pass"}
