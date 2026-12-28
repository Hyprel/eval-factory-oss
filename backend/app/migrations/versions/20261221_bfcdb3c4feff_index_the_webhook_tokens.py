# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
r"""index the webhook tokens

A webhook address carries a token, and the route that receives it finds the owner from the token: a Bolna agent's
`provider_config.webhook_token`, and the ElevenLabs and Sarvam rows' `meta.token`. Each lookup used to read every row of its table in
Python. These three indexes answer it from the database, over the tokens already stored: no new column, no copy of the
data, nothing to backfill, and the previous release runs on the result (an index changes no query's answer; the one exception is below).
Not unique: a token that two rows share today must still load.

CREATE INDEX blocks writes to its table while it builds, inside the migration's transaction (docs/backend/app/db.md).

`json`, unlike `jsonb`, can hold text that Postgres cannot read back: a \u0000 escape, or half of an emoji (\ud83d). On
such a row, or on a token of more than about 2,700 characters, the build fails and the whole migration rolls back; its
error quotes the start of the row, which can include the token. Before this release run the indexed expressions
themselves. An error, or a length over 2,700, is a row to repair first:
select count(provider_config ->> 'webhook_token'), max(length(provider_config ->> 'webhook_token')) from agents where provider = 'bolna'
select count(meta ->> 'token'), max(length(meta ->> 'token')) from credentials where provider in ('elevenlabs_webhook', 'sarvam_webhook')

Revision ID: bfcdb3c4feff
Revises: ababfabf3a95
Create Date: 2026-12-21 12:05:57.510989
"""
import sqlalchemy as sa
from alembic import op

revision = "bfcdb3c4feff"
down_revision = "ababfabf3a95"


def upgrade() -> None:
    op.create_index("ix_agents_bolna_webhook_token", "agents", [sa.literal_column("(provider_config ->> 'webhook_token')")],
                    unique=False, postgresql_where=sa.text("provider = 'bolna'"))
    op.create_index("ix_credentials_elevenlabs_webhook_token", "credentials", [sa.literal_column("(meta ->> 'token')")],
                    unique=False, postgresql_where=sa.text("provider = 'elevenlabs_webhook'"))
    op.create_index("ix_credentials_sarvam_webhook_token", "credentials", [sa.literal_column("(meta ->> 'token')")],
                    unique=False, postgresql_where=sa.text("provider = 'sarvam_webhook'"))
