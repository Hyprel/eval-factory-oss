# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Shared helpers for the B2-2 contract tests (contract §5.9). Holds no tests of its own: a database of the test's own,
and workers in processes of their own (b2_2_child.py) that can be killed."""
import json
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path

import pytest
from app.models import CallLog, Metric
from cryptography.fernet import Fernet
from process_groups import kill_group
from sqlalchemy.orm import sessionmaker
from test_b2_1_support import BACKEND, Stores, wait_until

HERE = Path(__file__).parent
TURNS = [{"role": "agent", "content": "Hello, how can I help?", "start_time": 0.0, "end_time": 1.5},
         {"role": "caller", "content": "My balance please.", "start_time": 2.0, "end_time": 3.0}]


class Lab(Stores):
    def __init__(self) -> None:
        super().__init__()
        self.calls_file = Path(self.data_dir) / "calls.txt"
        self.calls_file.touch()
        self.workers: list[subprocess.Popen] = []
        self.vault_key = Fernet.generate_key().decode()  # two workers that start together would both make one

    def worker(self, queue: str = "fast", *more: str, **over: str) -> subprocess.Popen:
        env = self.env(CALLS_FILE=str(self.calls_file), PYTHONPATH=os.pathsep.join([str(HERE), str(BACKEND)]), TMPDIR=self.data_dir, **{"VAULT_KEY": self.vault_key, **over})
        log = open(Path(self.data_dir) / "worker.log", "ab")  # noqa: SIM115 - the child keeps it
        made = subprocess.Popen([sys.executable, "-m", "b2_2_child", "--queue", queue, *more], cwd=BACKEND, env=env, stdout=log, stderr=log, start_new_session=True)
        log.close()
        self.workers.append(made)
        return made

    def log(self) -> str:
        return (Path(self.data_dir) / "worker.log").read_text()

    def kill(self, worker: subprocess.Popen) -> None:
        """kill -9: the worker gets no chance to say anything."""
        kill_group(worker)
        worker.wait(20)

    def recover(self) -> None:
        """What happens within minutes of a worker's death: its silence is noticed (STALLED_S is 3 s here), and the sweeper runs."""
        time.sleep(4)
        self.defer("recover_stalled")

    def calls(self, what: str = "") -> list[str]:
        return [line for line in self.calls_file.read_text().splitlines() if line.startswith(what)]

    def defer(self, task: str, queue: str = "fast", lock: str | None = None, **args) -> int:
        return self.one("INSERT INTO procrastinate_jobs (queue_name, task_name, lock, lock_mode, args) VALUES (:q, :t, :l, 'mutex', CAST(:a AS jsonb)) RETURNING id",
                        q=queue, t=task, l=lock, a=json.dumps(args))

    def job(self, job_id: int):
        return self.sql("SELECT status::text AS status, attempts FROM procrastinate_jobs WHERE id = :i", i=job_id)[0]

    def quiet(self) -> bool:
        """Nothing waits or runs in the fast lane, the periodic jobs aside."""
        return not self.sql("""SELECT 1 FROM procrastinate_jobs WHERE status IN ('todo', 'doing') AND queue_name = 'fast'
                               AND task_name NOT IN ('recover_stalled', 'poll_sources')""")

    def until(self, check, seconds: float = 40.0, what: str = "the expected state"):
        try:
            return wait_until(check, seconds, what)
        except AssertionError as exc:
            raise AssertionError(f"{exc}\n{self.log()[-4000:]}\n{self.sql('SELECT id, task_name, status::text, attempts, lock, args FROM procrastinate_jobs')}") from None

    def add(self, row) -> int:
        with sessionmaker(self.engine)() as db:
            db.add(row)
            db.commit()
            return row.id

    def metric(self, project: int, name: str) -> int:
        """A judge metric; its name is in the prompt, and so in the stand-in judge's list of calls."""
        return self.add(Metric(project_id=project, name=name, slug=name.lower(), prompt=f"{name} : was the caller helped?"))

    def conversation(self, project: int, **fields) -> int:
        return self.add(CallLog(**{"project_id": project, "source": "api", "external_id": secrets.token_hex(6), "status": "received", "transcript": TURNS, **fields}))

    def call(self, call_id: int):
        return self.sql("SELECT status, error, success, unscored FROM call_logs WHERE id = :i", i=call_id)[0]

    def close(self) -> None:
        for worker in self.workers:
            self.kill(worker)
        super().close()


@pytest.fixture()
def lab():
    made = Lab()
    try:
        made.migrate()
        yield made
    finally:
        made.close()
