# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Reference connector: a Postgres table with one row per user message and bot reply. Copy this file for a new source.

Check it on a laptop:  python -m hyprel_ingest.cli check turn_pairs.py
The credential holds     {"dsn": "postgresql://reader:password@host:5432/database"}
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, SecretStr

from hyprel_ingest import Conversation, Cursor, PairColumns, PullConnector, group_rows, parse_timestamp, turns_from_pairs, window_params


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    table: str  # "table" or "schema.table"
    id_column: str = "session_id"  # one value per conversation
    columns: PairColumns = Field(default_factory=PairColumns)


class TurnPairs(PullConnector[Config]):
    name = "turn_pairs"
    display_name = "Postgres table"
    description = "A Postgres table with one row per user message and bot reply"
    Config = Config
    secret_names = ("dsn",)
    secret_labels = {"dsn": "Connection string"}
    sample_rows = [
        {"session_id": "demo-1", "user_message": "How do I reset my password?", "bot_response": "Use the reset link on the sign-in page.",
         "event_time": "2026-01-05T10:00:00+00:00"},
        {"session_id": "demo-1", "user_message": "The link did not arrive.", "bot_response": "I will pass this on.\n\n(live agent) I have sent it again.",
         "event_time": "2026-01-05T10:02:00+00:00"},
        {"session_id": "demo-2", "user_message": "(bot-initiated)", "bot_response": "Do you still need help?",
         "event_time": "2026-01-05T11:00:00+00:00"},
    ]

    def fetch(self, config: Config, secrets: Mapping[str, SecretStr], cursor: Cursor, cutoff: datetime) -> Iterator[Conversation]:
        import psycopg
        from psycopg import sql
        from psycopg.rows import dict_row

        query = sql.SQL(
            "SELECT t.* FROM {table} t JOIN ("
            " SELECT {id} FROM {table} WHERE {time} > %(last_cutoff)s"
            " GROUP BY {id} HAVING MAX({time}) <= %(cutoff)s) due USING ({id})"
            " ORDER BY {id}, {time}"
        ).format(table=sql.Identifier(*config.table.split(".")), id=sql.Identifier(config.id_column), time=sql.Identifier(config.columns.time))
        with psycopg.connect(secrets["dsn"].get_secret_value(), row_factory=dict_row) as conn:
            conn.read_only = True
            conn.execute("SET TIME ZONE 'UTC'")  # a column without a time zone is read as UTC
            with conn.cursor(name="turn_pairs") as rows:  # server side: the table is read as it is used
                rows.execute(query, window_params(cursor, cutoff))
                yield from self.build(rows, config)

    def build(self, rows: Iterable[Mapping[str, Any]], config: Config) -> Iterator[Conversation]:
        for external_id, group in group_rows(rows, config.id_column):
            times = [parse_timestamp(row[config.columns.time]) for row in group]
            started_at = min(times)
            yield Conversation(source_type=self.name, external_id=external_id, channel="chat", started_at=started_at, ended_at=max(times),
                               steps=list(turns_from_pairs(group, started_at=started_at, columns=config.columns)))
