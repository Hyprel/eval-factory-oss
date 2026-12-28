# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Two pieces of work at once in an order the test decides, by events and by asking Postgres who waits. Nothing sleeps for a guess."""
import asyncio
import inspect
import re
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from app.db import engine
from sqlalchemy import event, text


class Hold:
    """Stands in for something slow, such as a model. `hit` says that the work waits in it; `go` lets it go on with `answer`."""

    def __init__(self, answer=None):
        self.answer, self.hit, self.go = answer, threading.Event(), threading.Event()

    def _answer(self, args, kwargs):
        return self.answer(*args, **kwargs) if callable(self.answer) else self.answer

    async def __call__(self, *args, **kwargs):
        self.hit.set()
        assert await asyncio.to_thread(self.go.wait, 60), "never let go"
        return self._answer(args, kwargs)

    def wait(self, *args, **kwargs):
        """The same for a function that is not async."""
        self.hit.set()
        assert self.go.wait(60), "never let go"
        return self._answer(args, kwargs)


def at_once(answer) -> Hold:
    """The same, but it does not wait."""
    hold = Hold(answer)
    hold.go.set()
    return hold


class Work:
    """Runs `work` (async or not) in a thread of its own. `end` waits for it and raises what it raised."""

    def __init__(self, work: Callable):
        self.error, self.result = None, None

        def run():
            try:
                out = work()
                self.result = asyncio.run(out) if inspect.isawaitable(out) else out
            except BaseException as exc:  # noqa: BLE001 - raised by `end`
                self.error = exc

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def reaches(self, hold: Hold) -> None:
        if not hold.hit.wait(30):
            self.go_on_to_the_end(5)
            raise AssertionError("it did not get that far")

    def waits_or_ends(self) -> bool:
        """Until it waits for a lock (True) or has ended (False)."""
        end = time.monotonic() + 30
        while self.thread.is_alive():
            if waiting_for_a_lock():
                return True
            assert time.monotonic() < end, "it neither waits for a lock nor ends"
            time.sleep(0.02)
        return False

    def go_on_to_the_end(self, seconds: float) -> None:
        self.thread.join(seconds)
        if self.error is not None:
            raise self.error

    def end(self):
        self.go_on_to_the_end(60)
        assert not self.thread.is_alive(), "it does not end"
        return self.result


@contextmanager
def after_statement(pattern: str) -> Iterator[Hold]:
    """Holds whoever is the first to run a statement that matches, right after it: with the locks the statement took."""
    hold, wanted = Hold(), re.compile(pattern, re.S)

    def look(conn, cursor, statement, parameters, context, executemany):
        if wanted.search(statement) and not hold.hit.is_set():
            hold.wait()

    event.listen(engine, "after_cursor_execute", look)
    try:
        yield hold
    finally:
        hold.go.set()
        event.remove(engine, "after_cursor_execute", look)


def waiting_for_a_lock() -> bool:
    """Whether a session of this database waits for one. Every pytest-xdist worker has a database of its own."""
    with engine.connect() as conn:
        return bool(conn.scalar(text("SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() AND wait_event_type = 'Lock'")))
