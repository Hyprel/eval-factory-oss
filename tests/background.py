# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A worker for tests: `from background import worker` runs, for each test of the file, the real one (app.worker, contract §5)
in a thread of this process, so what a test replaced with monkeypatch is replaced in the jobs too.

It takes both lanes. A job that is tried again is so at once, and no periodic task starts by itself. `idle()` waits until
there is nothing left to do."""
import asyncio
import contextlib
import threading
import time

import pytest
from app import tasks
from app.db import engine
from app.services import jobs
from procrastinate.retry import RetryDecision
from procrastinate.worker import Worker
from sqlalchemy import inspect, text

OPEN = "SELECT count(*) FROM procrastinate_jobs WHERE status IN ('todo', 'doing')"


def idle(seconds: float = 30) -> None:
    end = time.monotonic() + seconds
    while True:
        with engine.connect() as conn:
            left = conn.scalar(text(OPEN))
        if not left:
            return
        assert time.monotonic() < end, f"{left} jobs are not done"
        time.sleep(0.02)


def empty() -> None:
    with engine.begin() as conn:
        if inspect(conn).has_table("procrastinate_jobs"):
            conn.execute(text("DELETE FROM procrastinate_jobs"))


async def _never(self) -> None:
    await asyncio.Event().wait()


def _again_at_once(self, *, exception, job):
    return RetryDecision(retry_in={"seconds": 0}) if self.attempts_left(job.attempts, dict(job.task_kwargs)) else None


@pytest.fixture(autouse=True)
def worker(monkeypatch):
    monkeypatch.setattr(jobs.Spec, "get_retry_decision", _again_at_once)
    monkeypatch.setattr(Worker, "_periodic_deferrer", _never)
    stop = threading.Event()
    empty()

    async def work() -> None:
        while not stop.is_set():  # a file's first test makes the tables
            if inspect(engine).has_table("procrastinate_jobs"):
                break
            await asyncio.sleep(0.02)
        else:
            return
        with tasks.jobs_loop():
            async with tasks.app.open_async():
                running = asyncio.create_task(tasks.app.run_worker_async(concurrency=10, install_signal_handlers=False, fetch_job_polling_interval=0.2,
                                                                         shutdown_graceful_timeout=2, worker_middleware=[tasks.guard]))
                while not stop.is_set() and not running.done():
                    await asyncio.sleep(0.01)
                running.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await running

    thread = threading.Thread(target=asyncio.run, args=(work(),), daemon=True)
    thread.start()
    yield
    stop.set()
    thread.join(20)
    empty()


def score_again(client, call_id: int, **body) -> dict:
    """Score again, and the conversation once that is done."""
    answer = client.post(f"/api/v1/calls/{call_id}/evaluate", json=body)
    assert answer.status_code == 202 and answer.json()["status"] == "evaluating", answer.text
    idle()
    return client.get(f"/api/v1/calls/{call_id}").json()


class Asked:
    """For a file without `worker`: the conversations whose scoring was asked for since this was made, in order. Asking
    again for one that still waits is no second scoring, so each is settled as it is read."""

    def __init__(self) -> None:
        empty()
        self.seen: list[int] = []

    def ids(self) -> list[int]:
        with engine.begin() as conn:
            rows = conn.execute(text("DELETE FROM procrastinate_jobs WHERE task_name IN ('score_conversation', 'fetch_recording') RETURNING id, task_name, args")).all()
        self.seen += [r.args["call_id"] for r in sorted(rows) if r.task_name == "score_conversation"]
        return self.seen

    def __eq__(self, other: object) -> bool:
        return self.ids() == other

    def __getitem__(self, i: int) -> int:
        return self.ids()[i]

    def __contains__(self, call_id: object) -> bool:
        return call_id in self.ids()

    def __bool__(self) -> bool:
        return bool(self.ids())

    def __repr__(self) -> str:
        return repr(self.seen)


def taken(task: str, seconds: float = 5) -> dict:
    """For a file without `worker`: take the next job of this task off the queue; its arguments."""
    end = time.monotonic() + seconds
    while True:
        with engine.begin() as conn:
            row = conn.execute(text("DELETE FROM procrastinate_jobs WHERE id = (SELECT min(id) FROM procrastinate_jobs WHERE task_name = :t) RETURNING args"), {"t": task}).first()
        if row:
            return row.args
        assert time.monotonic() < end, f"no {task} job came"
        time.sleep(0.02)
