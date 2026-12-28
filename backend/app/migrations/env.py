# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Alembic's environment. migrate() hands over its connection; the `alembic` command, used to write a revision
(`alembic revision --autogenerate -m ...`), connects with the app's own engine."""
from alembic import context
from alembic.runtime.migration import MigrationContext, MigrationInfo
from app import insights_models, models, tracker_models  # noqa: F401  registers every table, for --autogenerate and `check`
from app.db import Base, engine
from sqlalchemy import text
from sqlalchemy.engine import Connection


def include_name(name: str | None, type_: str, parent_names: object) -> bool:
    """Better Auth's tables share this database and belong to the auth server: never reflected, never reported."""
    return type_ != "table" or name in Base.metadata.tables


def record(ctx: MigrationContext, step: MigrationInfo, heads: object, run_args: object) -> None:
    """alembic_version holds only the newest revision. This keeps every one that ran, so a release that does not know the
    newest can still tell whether its own did (app/migrate.py)."""
    assert ctx.connection is not None
    ctx.connection.execute(text("CREATE TABLE IF NOT EXISTS migrations_run (revision varchar(32) PRIMARY KEY)"))
    ctx.connection.execute(text("INSERT INTO migrations_run VALUES (:revision) ON CONFLICT DO NOTHING"), {"revision": step.up_revision_id})


def run(connection: Connection) -> None:
    context.configure(connection=connection, target_metadata=Base.metadata, include_name=include_name, on_version_apply=record, compare_type=True, compare_server_default=True)
    with context.begin_transaction():
        context.run_migrations()


if context.is_offline_mode():
    raise SystemExit("offline SQL is not supported: a revision looks at the database before it acts")
if (shared := context.config.attributes.get("connection")) is not None:
    run(shared)
else:
    with engine.connect() as connection:
        run(connection)
