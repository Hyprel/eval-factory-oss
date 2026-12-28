# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Bring the database up to date: `python -m app.migrate` (docs/backend/app/db.md, "Changing the schema").

The app calls migrate() at every start, and the release script runs this module as a step of its own before it
replaces the running containers, so a migration that fails leaves the old release serving. All of it is one
transaction under a Postgres advisory lock: two starts at once cannot race, and a failure changes nothing.

A database at a revision this code does not know was migrated by another release (a rollback, or a laptop on another
branch). Releases only add, so this code runs on it as it is, with a warning, as long as every migration it brings ran
there once (migrations/env.py records each one in `migrations_run`). If one did not, it cannot run now, and this code stops.
It stops for the same reason when a revision was put in front of one that already ran: Alembic would skip it in silence.
"""
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from alembic.util import CommandError
from sqlalchemy import inspect, text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.orm import Session

from . import analytics_store, database_check, insights_models, models, tracker_models  # noqa: F401  registers every table
from .db import Base, engine

SCRIPTS = Path(__file__).parent / "migrations"
LOCK_TIMEOUT = "5s"
LOCK_KEY = 7262020001  # any number, the same in every release: the advisory lock that starts queue on
log = logging.getLogger("app.migrate")


def alembic_config(conn: Connection | None = None) -> Config:
    config = Config()
    config.set_main_option("script_location", str(SCRIPTS))
    if conn is not None:
        config.attributes["connection"] = conn  # migrations/env.py runs on this connection and leaves its transaction alone
    return config


def missing(conn: Connection) -> list[str]:
    """The tables and columns of the models that the database does not have."""
    insp = inspect(conn)
    have = {table: {c["name"] for c in insp.get_columns(table)} for table in insp.get_table_names()}
    return sorted(t.name for t in Base.metadata.sorted_tables if t.name not in have) + sorted(
        f"{t.name}.{c.name}" for t in Base.metadata.sorted_tables if t.name in have for c in t.columns if c.name not in have[t.name])


@dataclass(frozen=True)
class State:
    current: list[str]  # none: an empty database
    pending: list[str] = field(default_factory=list)  # this release's migrations that have not run, oldest first
    newer: str = ""  # a revision this release does not have: a newer one migrated the database, and nothing can be pending


def state(conn: Connection) -> State:
    """Where the database is, read only. RuntimeError when this release cannot bring it up to date."""
    scripts = ScriptDirectory.from_config(alembic_config())
    current = MigrationContext.configure(conn).get_current_heads()
    ran = set(conn.execute(text("SELECT revision FROM migrations_run")).scalars()) if current else set()
    for revision in current:
        try:
            scripts.get_revision(revision)
        except CommandError:
            if never_ran := [r.revision for r in scripts.walk_revisions() if r.revision not in ran]:
                raise RuntimeError(
                    f"the database is at revision {revision}, which this release does not have, so this release's own "
                    f"{', '.join(reversed(never_ran))} cannot run. A release was reverted together with its migration: put that "
                    "file back (a migration that ran anywhere stays), and make it the parent of this release's first new one") from None
            return State(list(current), newer=revision)
    behind = [r.revision for r in scripts.iterate_revisions(current, "base")] if current else []
    if skipped := [r for r in behind if r not in ran]:
        raise RuntimeError(
            f"the database is at revision {', '.join(current)}, but {', '.join(reversed(skipped))} never ran on it: put in front of a "
            "revision that already had. Rebuild a development database. On production, give the skipped one the newest "
            "revision there as its parent instead")
    return State(list(current), [r.revision for r in scripts.walk_revisions() if r.revision not in behind][::-1])


def migrate(bind: Engine = engine) -> None:
    with bind.begin() as conn:
        if not conn.scalar(text(f"SELECT pg_try_advisory_xact_lock({LOCK_KEY})")):
            log.info("waiting for another start that is migrating the database")
            conn.execute(text(f"SELECT pg_advisory_xact_lock({LOCK_KEY})"))  # before the timeout: that migration may take longer
        # ALTER TABLE takes an exclusive lock: behind a long query it would queue every request on the table, so give
        # up after LOCK_TIMEOUT (this transaction only; the next start tries again)
        conn.execute(text(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'"))
        config = alembic_config(conn)
        found = state(conn)
        if found.newer:
            log.warning("the database is at revision %s, which this release does not know: a newer release migrated it. "
                        "Releases only add, so this one runs on it as it is; nothing was changed", found.newer)
            if gone := missing(conn):
                log.error("the newer release dropped what this one may still use: %s. Queries on them fail", ", ".join(gone))
            return
        if found.pending:
            log.info("migrating the database from %s to %s", ", ".join(found.current) or "empty",
                     ", ".join(ScriptDirectory.from_config(config).get_heads()))
            command.upgrade(config, "head")
        _fix_versions(conn)


def _fix_versions(conn: Connection) -> None:
    """Which version of each metric its older results count as, in the migration's own transaction. A release that cannot
    decide it would show wrong numbers, so it does not start."""
    from .services import backfill  # late: it imports most of the app

    try:
        with Session(bind=conn, autoflush=False, join_transaction_mode="create_savepoint") as db:
            backfill.fix_versions(db, serving=False)
            db.commit()
    except Exception as exc:
        raise RuntimeError(f"could not decide which version of each metric the older results count as ({type(exc).__name__}); nothing was changed") from exc


def init_analytics(bind: Engine = engine) -> None:
    """The ClickHouse tables, under the lock migrations take: of two starts moving eval_scores at once, one would drop the
    table the other is filling."""
    with bind.begin() as conn:
        conn.execute(text(f"SELECT pg_advisory_xact_lock({LOCK_KEY})"))
        analytics_store.init_schema(conn.scalars(text("SELECT id FROM agents WHERE channel = 'chat'")).all())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    try:
        database_check.check_startup()
        migrate()
        init_analytics()
    except Exception:
        log.exception("the migration failed: Postgres is as it was, or ClickHouse (CLICKHOUSE_URL) could not be set up")
        sys.exit(1)
