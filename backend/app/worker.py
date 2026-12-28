# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Does the background work (contract §5.5): `python -m app.worker --queue fast|slow|long [--concurrency N]`.

SIGTERM stops it taking jobs; those running get GRACE_S, then a job that may be repeated goes back to the queue and any
other is marked as interrupted. `--check` is the container's healthcheck: did this lane's worker give a sign of life in
the last minute?"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import signal
import sys
import tempfile
import threading
import time
from collections.abc import Coroutine, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .services.jobs import Queue

CONCURRENCY: dict[Queue, int] = {"fast": 8, "slow": 4, "long": 4}
CONNECTIONS = 20  # the most one worker process opens to Postgres, Procrastinate's included (contract B3 §4.1)
LONG_AT_MOST = 10  # each pull holds a connection of its own: with 12 at once the 13 of CONNECTIONS run out and runs fail
GRACE_S = 30
BEAT_S = 10
HUNG_EXIT = 71
HUNG_S = 120.0  # as tasks.STALLED_S: from then on the other worker takes this one for dead
log = logging.getLogger("app.worker")


def name_of(queue: Queue) -> str:
    """What this lane's database connections are called (pg_stat_activity), which is how `doctor` finds its worker."""
    return f"voice-bench worker {queue}"


def alive_file(queue: Queue) -> Path:
    return Path(tempfile.gettempdir()) / f"voice-bench-worker-{queue}"


def check(queue: Queue) -> int:
    try:
        return 0 if time.time() - alive_file(queue).stat().st_mtime < 60 else 1
    except FileNotFoundError:
        return 1


def _wait_for_schema() -> None:
    from . import migrate
    from .db import engine

    waiting = False
    while True:
        try:
            with engine.connect() as conn:
                found = migrate.state(conn)
            if found.current and not found.pending:
                return
            why = "the database is not migrated yet"
        except Exception as exc:  # noqa: BLE001 - Postgres is not there yet, or another release is migrating it
            why = f"{type(exc).__name__}: {exc}"
        if not waiting:
            log.info("waiting for the database: %s", why)
            waiting = True
        time.sleep(2)


async def _say_alive(queue: Queue) -> None:
    """For the healthcheck: the database still answers this worker, and its loop still turns."""
    from . import tasks

    while True:
        try:
            await tasks.app.connector.execute_query_one_async("SELECT 1 AS alive")
            alive_file(queue).touch()
        except Exception:  # noqa: BLE001 - the database is away; the check fails if it stays away
            log.warning("no sign of life could be given", exc_info=True)
        await asyncio.sleep(BEAT_S)


@contextmanager
def watchdog() -> Iterator[None]:
    """While this is open, a thread ends the process once the running event loop has not turned for HUNG_S: the loop that takes
    jobs, gives the sign of life and enforces the time limits cannot do that for itself. The container starts again, and
    recover_stalled decides about the jobs. A database that is away does not stop the loop."""
    loop, turned, ended = asyncio.get_running_loop(), [time.monotonic()], threading.Event()

    def turn() -> None:
        turned[0] = time.monotonic()
        timer[0] = loop.call_later(1, turn)

    def watch() -> None:
        while not ended.wait(1):
            if time.monotonic() - turned[0] > HUNG_S:
                log.critical("the event loop has not turned for %g s: ending this worker", HUNG_S)
                os._exit(HUNG_EXIT)

    timer = [loop.call_later(1, turn)]
    threading.Thread(target=watch, daemon=True, name="watchdog").start()
    try:
        yield
    finally:
        ended.set()
        timer[0].cancel()


async def _until_told_to_stop(worker: Coroutine[Any, Any, None]) -> None:
    """Procrastinate's own handling of SIGINT and SIGTERM, with one thing before it: the connector processes of running pulls
    are killed at once. A second signal ends the process."""
    from . import tasks

    loop, told = asyncio.get_running_loop(), []
    running = asyncio.create_task(worker)

    def stop() -> None:
        for number in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(number)
        told.append(True)
        tasks.stop_pulls()
        running.cancel()  # takes no more jobs, and gives those running GRACE_S

    for number in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(number, stop)
    try:
        await running
    except asyncio.CancelledError:
        if not told:
            raise


async def work(queue: Queue, concurrency: int) -> None:
    from . import tasks

    with watchdog(), tasks.jobs_loop():
        async with tasks.app.open_async():
            log.info("the %s worker takes jobs, %s at once", queue, concurrency)
            alive = asyncio.create_task(_say_alive(queue))
            try:
                await _until_told_to_stop(tasks.app.run_worker_async(
                    queues=[queue], name=queue, concurrency=concurrency, update_heartbeat_interval=BEAT_S, stalled_worker_timeout=tasks.STALLED_S,
                    shutdown_graceful_timeout=GRACE_S, worker_middleware=[tasks.guard], install_signal_handlers=False))
            finally:
                alive.cancel()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.worker", description=(__doc__ or "").partition("\n")[0])
    parser.add_argument("--queue", choices=list(CONCURRENCY), required=True)
    parser.add_argument("--concurrency", type=int, default=0, help="jobs at once (default: fast 8, slow 4, long 4)")
    parser.add_argument("--check", action="store_true", help="exit 0 when this lane's worker is alive")
    args = parser.parse_args(argv)
    if args.check:
        return check(args.queue)
    if args.queue == "long" and args.concurrency > LONG_AT_MOST:
        parser.error(f"--concurrency {args.concurrency}: the long worker runs at most {LONG_AT_MOST} jobs at once, or its database connections run out")
    os.environ["PGAPPNAME"] = name_of(args.queue)  # read by libpq at every connection

    from . import activity, database_check, intake_mask, recording_store, telemetry
    from .config import settings
    from .db import limit_connections
    from .services import jobs

    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    logging.getLogger("app").setLevel(logging.INFO)
    intake_mask.check_startup()  # masks what it transcribes: never without the key that makes tags stable
    if settings.hardened:
        database_check.check_startup()
    recording_store.check_startup()
    _wait_for_schema()
    from . import tasks  # noqa: F401 - every module with an engine of its own is loaded before they are limited

    limit_connections(CONNECTIONS - jobs.POOL - 1)  # less the queue's pool and the connection it listens on
    telemetry.setup()
    activity.install()
    asyncio.run(work(args.queue, args.concurrency or CONCURRENCY[args.queue]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
