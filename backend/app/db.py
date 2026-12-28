# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import asyncio
from collections.abc import Iterator
from contextlib import contextmanager

from typing import Any

from sqlalchemy import Connection, Engine, create_engine, event, text
from sqlalchemy.engine.interfaces import DBAPIConnection
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from sqlalchemy.pool import ConnectionPoolEntry, QueuePool

from .config import settings
from .services.errors import Invalid


def _settle(connection: DBAPIConnection, _record: ConnectionPoolEntry) -> None:
    """The same on every server: times read back in UTC, and only the schema our tables are created in (the first one on
    the user's search path). In a database shared with another application, its `projects` or `agents` table further along
    the path would otherwise be taken for ours."""
    cursor = connection.cursor()
    cursor.execute("SET TIME ZONE 'UTC'")
    cursor.execute("SELECT set_config('search_path', quote_ident(current_schema()), false) WHERE current_schema() IS NOT NULL")
    cursor.close()
    connection.commit()


class _Pool(QueuePool):
    _sqla_logger_namespace = "sqlalchemy.pool.impl.QueuePool"  # not under "app", whose INFO a worker prints

    def sized(self, size: int) -> QueuePool:
        """An empty pool like this one, for at most `size` connections."""
        return type(self)(self._creator, pool_size=size, max_overflow=0, timeout=self._timeout, recycle=self._recycle, pre_ping=self._pre_ping,
                          reset_on_return=self._reset_on_return, _dispatch=self.dispatch, dialect=self._dialect)


_engines: list[Engine] = []
OTHER_ENGINE = 2  # what limit_connections leaves an engine that is not `engine`


def make_engine(**pool: Any) -> Engine:
    """An engine on the app's database, with its TLS settings and session settings. hide_parameters: an error lands in traces
    and logs, and SQLAlchemy must not add the values (webhook tokens) to it."""
    made = create_engine(settings.database.url, connect_args=settings.database.tls, pool_pre_ping=True, hide_parameters=True, poolclass=_Pool, **pool)
    event.listen(made, "connect", _settle)
    _engines.append(made)
    return made


# A connection for each of the 40 request threads (anyio's default), so no thread waits for one. With SQLAlchemy's 5 + 10, threads
# waited for connections held by requests that were waiting for a thread, and the server stood still until the 30 s pool timeout.
engine = make_engine(max_overflow=40)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)


def limit_connections(total: int) -> None:
    """For a worker, before its jobs start: from now on all engines of this process together open at most `total`
    connections. `engine` gets what the others leave. More waits for a free one."""
    others = [made for made in _engines if made is not engine]
    for made, size in [(engine, total - OTHER_ENGINE * len(others)), *((made, OTHER_ENGINE) for made in others)]:
        old = made.pool
        assert isinstance(old, _Pool)
        made.pool = old.sized(size)
        old.dispose()


class Base(DeclarativeBase):
    pass


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def session_scope():
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


LIST_LIMIT_S = 20  # a statement behind a page of the web server; nobody waits longer, and it holds one of the few turns
LONG_LIST_MEM = "64MB"


class TookTooLong(Invalid):
    """The database stopped a page's query at LIST_LIMIT_S."""


@contextmanager
def page_queries(db: Session) -> Iterator[None]:
    """Statements in this block are stopped after LIST_LIMIT_S. For routes only: a worker's job, a migration or the copy of
    older results may take longer."""
    db.execute(text(f"SET LOCAL statement_timeout = '{LIST_LIMIT_S}s'"))
    try:
        yield
    except OperationalError as exc:
        if getattr(exc.orig, "sqlstate", "") != "57014":
            raise
        db.rollback()
        raise TookTooLong("This took too long and was stopped. Choose a shorter period or a rarer word.") from exc
    db.execute(text("SET LOCAL statement_timeout TO DEFAULT"))


@contextmanager
def long_list(db: Session) -> Iterator[None]:
    """For a query that is given a long list of ids from ClickHouse. If Postgres expects that a hash table of them does not fit
    into work_mem (4 MB by default), it compares every row with the whole list, which takes minutes."""
    db.execute(text(f"SET LOCAL work_mem = '{LONG_LIST_MEM}'"))
    yield
    db.execute(text("SET LOCAL work_mem TO DEFAULT"))


LOOP_WAITS = "2s"


@contextmanager
def short_waits_on_the_event_loop() -> Iterator[None]:
    """While this is open, a statement sent from an event loop gives up on a lock after LOOP_WAITS (main.py answers 503).
    Sessions are synchronous: one that waits stops the loop, and with it the very request that holds the lock and would
    let it go. Without a limit the web server then stands still for good. For the web process only: a worker's job that gave
    up here would end a UAT or a release."""

    def wait_shortly(conn: Connection) -> None:  # one of its own each time: tests start several servers in one process
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return  # a thread: it keeps nobody else waiting
        conn.exec_driver_sql(f"SET LOCAL lock_timeout = '{LOOP_WAITS}'")

    event.listen(engine, "begin", wait_shortly)
    try:
        yield
    finally:
        event.remove(engine, "begin", wait_shortly)


@contextmanager
def let_go_on_error(db: Session) -> Iterator[None]:
    """Around what an async route does under a lock: a refusal lets the lock go at once. The request's session closes only
    when the event loop gets to it, and by then the next press may be waiting for that lock on the same loop."""
    try:
        yield
    except BaseException:
        db.rollback()
        raise
