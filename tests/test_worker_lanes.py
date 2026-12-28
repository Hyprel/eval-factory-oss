# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The three lanes and the connector's process (contract B3 §4), with real workers in processes of their own that hang,
are stopped and are killed."""
import asyncio
import json
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent / "contract"))

from app import tasks  # noqa: E402
from app.models import Agent, AgentVersion, Issue, SimRun, Source  # noqa: E402
from app.services import backfill, deletion, jobs, pull, retention, scores  # noqa: E402
from test_b2_1_support import wait_until  # noqa: E402
from test_b2_2_support import Lab  # noqa: E402

# A connector that never comes back: it ignores SIGTERM and has a process of its own, and writes both pids down.
HANGS = '''
import os
import signal
import subprocess
import time

from pydantic import BaseModel, ConfigDict

from hyprel_ingest import PullConnector


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pids: str
    hang: bool = True


class Hangs(PullConnector[Config]):
    name = "hangs"
    Config = Config
    sample_rows = [{}]

    def fetch(self, config, secrets, cursor, cutoff):
        if not config.hang:
            return
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        helper = subprocess.Popen(["sleep", "3600"])
        with open(config.pids, "a") as f:
            f.write(f"{os.getpid()} {helper.pid}\\n")
        time.sleep(3600)
        yield

    def build(self, rows, config):
        return iter(())
'''


def alive(pid: int) -> bool:
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(state) and not state.startswith("Z")


class Pulls(Lab):
    def __init__(self) -> None:
        super().__init__()
        self.folder = Path(self.data_dir) / "connectors"
        self.folder.mkdir()
        (self.folder / "hangs.py").write_text(HANGS)

    def pids_file(self, source_id: int) -> Path:
        return Path(self.data_dir) / f"pids-{source_id}"

    def hanging_source(self, project_id: int, name: str) -> int:
        made = self.add(Source(project_id=project_id, name=name, connector="hangs", config={}, cursor={"last_cutoff": "2026-01-01T00:00:00+00:00"}))
        self.settle(made, hang=True)
        return made

    def settle(self, source_id: int, *, hang: bool) -> None:
        self.sql("UPDATE sources SET config = CAST(:c AS json) WHERE id = :i", i=source_id,
                 c=json.dumps({"pids": str(self.pids_file(source_id)), "hang": hang}))

    def lane(self, queue: str, **over: str) -> subprocess.Popen:
        return self.worker(queue, CONNECTORS_PATH=str(self.folder), **over)

    def agent_with_draft(self, project: int, metric: int) -> int:
        """An agent whose draft carries one issue, so that a UAT of it places a call."""
        made = self.add(Agent(project_id=project, name="Helpline", provider="elevenlabs", provider_config={"agent_id": "live", "uat": {"agent_id": "copy"}}))
        call = self.conversation(project, agent_id=made, status="completed")
        issue = self.add(Issue(project_id=project, agent_id=made, title="Wrong balance", cause="balance", metric_id=metric, metric_name="CHECK-A", status="open",
                               evidence=[{"call_id": call, "quote": "", "span": "", "note": "", "metrics": ["CHECK-A"]}]))
        self.add(AgentVersion(project_id=project, agent_id=made, number=2, prompt="Check the balance.", status="draft", source="fix", issue_ids=[issue],
                              test={"uat": {"status": "running", "steps": [], "sim_ids": []}, "confirm": {"status": "running", "steps": [], "sim_ids": []}}))
        return made

    def pull(self, source_id: int) -> int:
        return self.defer("pull_source", queue="long", lock=f"source:{source_id}", source_id=source_id, started_by="manual")

    def pids(self, source_id: int) -> list[int]:
        """The connector's process and the one it started, once both are written down."""
        path = self.pids_file(source_id)
        self.until(lambda: path.exists() and path.read_text().endswith("\n"), what="the connector to hang")
        found = [int(p) for p in path.read_text().split()]
        assert all(alive(p) for p in found), found
        return found

    def runs(self, source_id: int) -> list:
        return self.sql("SELECT status, error FROM source_runs WHERE source_id = :i ORDER BY id", i=source_id)

    def held(self) -> int:
        return self.one("SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND database = (SELECT oid FROM pg_database WHERE datname = current_database())")

    def close(self):
        for worker in self.workers:  # before their connectors, so that none starts another
            self.kill(worker)
        for path in Path(self.data_dir).glob("pids-*"):
            for pid in path.read_text().split():
                if alive(int(pid)):
                    os.kill(int(pid), signal.SIGKILL)
        super().close()


@pytest.fixture()
def lab():
    made = Pulls()
    try:
        made.migrate()
        yield made
    finally:
        made.close()


def test_a_job_that_may_take_an_hour_waits_in_the_long_lane_only():
    assert sorted(name for name, spec in jobs.JOBS.items() if (spec.limit_s >= 60 * 60) != (spec.queue == "long")) == ["retention"]
    assert jobs.JOBS["run_uat"].first and jobs.JOBS["run_confirm"].first  # a person waits for them; a pull does not


@pytest.mark.parametrize("abort", [False, True])
def test_a_stopped_thread_job_ends_only_when_its_thread_has(abort):
    """Its lock must not be free while the thread still writes."""
    release = threading.Event()

    async def cancelled():
        job = asyncio.create_task(tasks._in_thread(SimpleNamespace(should_abort=lambda: abort), release.wait))
        await asyncio.sleep(0.1)
        job.cancel()
        await asyncio.sleep(0.3)
        assert not job.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await job

    asyncio.run(cancelled())


def test_a_hung_connector_is_killed_at_the_limit_and_the_next_run_succeeds(lab):
    source_id = lab.hanging_source(lab.project(), "hung")
    lab.lane("long", LIMIT="pull_source:5")
    job = lab.pull(source_id)
    pids = lab.pids(source_id)
    lab.settle(source_id, hang=False)  # the run in hand has its request; the retry reads this
    lab.until(lambda: lab.job(job).status == "succeeded", what="the retry")
    assert [tuple(r) for r in lab.runs(source_id)] == [("failed", "Stopped: the connector did not finish within 5 seconds"), ("done", "")]
    assert not any(alive(p) for p in pids) and lab.held() == 0


def test_a_killed_worker_takes_its_connector_with_it(lab):
    source_id = lab.hanging_source(lab.project(), "orphan")
    worker = lab.lane("long")
    job = lab.pull(source_id)
    pids = lab.pids(source_id)
    lab.kill(worker)
    wait_until(lambda: not any(alive(p) for p in pids), 10, "the connector to end with its worker")
    lab.settle(source_id, hang=False)
    lab.lane("long")
    lab.lane("fast")
    lab.recover()
    lab.until(lambda: lab.job(job).status == "succeeded", what="the pull to be taken up again")
    assert [r.status for r in lab.runs(source_id)].count("done") == 1


def test_a_stop_kills_the_pull_and_records_it_as_interrupted(lab):
    source_id = lab.hanging_source(lab.project(), "stopped")
    worker = lab.lane("long")
    job = lab.pull(source_id)
    pids = lab.pids(source_id)
    worker.send_signal(signal.SIGTERM)
    assert worker.wait(20) == 0, lab.log()[-4000:]  # well under the 30 s given to jobs, and the 40 s of Compose
    assert [tuple(r) for r in lab.runs(source_id)] == [("failed", pull.INTERRUPTED)]
    assert lab.job(job).status == "todo" and not any(alive(p) for p in pids) and lab.held() == 0


def test_a_full_long_lane_keeps_no_short_job_waiting_and_stays_within_its_connections(lab):
    """Four test runs that hang and ten pulls behind them: a test call, a re-score and a conversation's scoring finish."""
    project = lab.project()
    metric = lab.metric(project, "CHECK-A")
    hung = [lab.defer("run_uat", queue="long", lock=f"agent:{agent_id}", agent_id=agent_id, number=2)
            for agent_id in (lab.agent_with_draft(project, metric) for _ in range(4))]
    lab.lane("long", HANG="phone:0")
    lab.until(lambda: len(lab.calls("phone")) == 4, what="four test runs to hang")
    waiting = [lab.pull(lab.hanging_source(project, f"s{i}")) for i in range(10)]
    agent_id = lab.add(Agent(project_id=project, name="Caller", provider="elevenlabs", provider_config={"agent_id": "live"}))
    sim = lab.add(SimRun(project_id=project, agent_id=agent_id, environment="production", purpose="manual", scenario="", script=["Hello"], variables={}))
    call = lab.conversation(project)
    lab.lane("slow")
    short = [lab.defer("run_simulation", queue="slow", lock=f"agent:{agent_id}", sim_id=sim), lab.defer("bulk_rescore", queue="slow", run_id=0),
             lab.defer("score_conversation", queue="slow", lock=f"conv:{call}", call_id=call)]
    lab.until(lambda: all(lab.job(j).status == "succeeded" for j in short), what="the slow lane to move")
    assert lab.call(call).status == "completed"
    assert [lab.job(j).status for j in hung + waiting] == ["doing"] * 4 + ["todo"] * 10
    open_now = lab.one("SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() AND pid <> pg_backend_pid()")
    assert open_now <= 2 * 20 + lab.engine.pool.checkedin(), open_now
    assert " app.db." not in lab.log()  # SQLAlchemy names a pool's logger after its class


def test_the_long_worker_refuses_more_jobs_at_once_than_its_connections_carry():
    ran = subprocess.run([sys.executable, "-m", "app.worker", "--queue", "long", "--concurrency", "11"], cwd=Path(__file__).parents[1] / "backend",
                         capture_output=True, text=True, timeout=30)
    assert ran.returncode == 2 and "at most 10 jobs at once" in ran.stderr, ran.stderr


def test_a_limited_pool_still_connects_in_utc_and_in_our_schema():
    """In a process of its own: the limit stays with the engines. The server's own defaults are set to something else."""
    script = """
from sqlalchemy import text
from app import db, raw_payloads
db.limit_connections(5)
for made in db._engines:
    with made.connect() as conn:
        print(conn.execute(text("SHOW TimeZone")).scalar_one(), conn.execute(text("SHOW search_path")).scalar_one(), sep="|")
print(len(db._engines))
"""
    ran = subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).parents[1] / "backend", capture_output=True, text=True, timeout=60,
                         env={**os.environ, "PGOPTIONS": "-c TimeZone=Asia/Kolkata -c search_path=public,pg_catalog"})
    assert ran.returncode == 0, ran.stderr
    *found, engines = ran.stdout.split()
    assert found == ["UTC|public"] * int(engines) and int(engines) >= 2, ran.stdout


@pytest.mark.parametrize("task, module, function, args", [
    ("restate_metric", scores, "restate_metric", {"metric_id": 1, "from_version": 1, "to_version": 2}),
    ("copy_results", backfill, "step", {"project_id": 1}),
    ("purge_conversation", deletion, "purge_conversation", {"deleted_id": 1}),
    ("erase_deleted", retention, "purge_deleted", {}),
    ("retention", retention, "delete_expired", {}),
])
def test_a_job_that_is_told_to_stop_tells_its_thread(monkeypatch, task, module, function, args):
    began, told = threading.Event(), []

    def work(*given, **named):
        halt = named.get("halt") or given[-1]
        began.set()
        told.append(halt.wait(5))

    monkeypatch.setattr(module, function, work)
    monkeypatch.setattr(tasks, "CLEANING", (work,))
    context = SimpleNamespace(should_abort=lambda: True, job=SimpleNamespace(id=1, task_name=task, lock="conv:1", attempts=0))

    async def cancelled():
        job = asyncio.create_task(tasks.app.tasks[task].func(context, **args))
        assert await asyncio.to_thread(began.wait, 5)
        job.cancel()
        with pytest.raises(asyncio.CancelledError):
            await job

    asyncio.run(cancelled())
    assert told == [True]


def test_recover_stalled_past_its_limit_ends_only_when_its_thread_has(monkeypatch):
    release, began = threading.Event(), threading.Event()

    async def nobody(**_):
        return []

    def held():
        began.set()
        release.wait(5)

    monkeypatch.setattr(tasks.sim_jobs, "reconcile", held)
    monkeypatch.setattr(tasks.features, "enabled", lambda _name: True)
    context = SimpleNamespace(should_abort=lambda: False, app=SimpleNamespace(job_manager=SimpleNamespace(get_stalled_jobs=nobody)))

    async def cancelled():
        job = asyncio.create_task(tasks.app.tasks["recover_stalled"].func(context))
        assert await asyncio.to_thread(began.wait, 5)
        job.cancel()
        await asyncio.sleep(0.3)
        assert not job.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await job

    asyncio.run(cancelled())
