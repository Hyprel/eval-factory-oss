# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Contract §5.4: what places a call, changes an agent on its platform or spends a harvest is never done twice. Each worker
here dies (kill -9) in the middle; the record says so, and the outside saw one request."""
import json
from datetime import datetime, timezone

import pytest
from app.models import Agent, AgentVersion, Issue, SimRun
from app.services.jobs import INTERRUPTED
from app.services.loop_jobs import JOB_INTERRUPTED
from sqlalchemy.orm import sessionmaker
from test_b2_1_support import Proxy, wait_until
from test_b2_2_support import lab  # noqa: F401


@pytest.fixture()
def agent(lab):  # noqa: F811
    """An ElevenLabs agent with a draft that carries one issue: (project, agent)."""
    project = lab.project()
    made = lab.add(Agent(project_id=project, name="Helpline", provider="elevenlabs", description="Answer questions.", provider_config={"agent_id": "live-agent", "uat": {"agent_id": "uat-copy"}}))
    metric = lab.metric(project, "CHECK-A")
    call = lab.conversation(project, agent_id=made, status="completed")
    issue = lab.add(Issue(project_id=project, agent_id=made, title="Wrong balance", cause="balance", metric_id=metric, metric_name="CHECK-A", status="open",
                          evidence=[{"call_id": call, "quote": "", "span": "", "note": "", "metrics": ["CHECK-A"]}]))
    lab.add(AgentVersion(project_id=project, agent_id=made, number=2, prompt="Answer questions. Check the balance.", status="draft", source="fix", issue_ids=[issue],
                         test={"uat": {"status": "running", "steps": [], "sim_ids": []}, "confirm": {"status": "running", "steps": [], "sim_ids": []}}))
    return project, made


def record_of(lab, agent_id) -> dict:  # noqa: F811
    return lab.one("SELECT test FROM agent_versions WHERE agent_id = :a", a=agent_id)


def hold_sweep(lab) -> None:  # noqa: F811
    """The slow lane's `sweep` (every 5 minutes, and at a worker's start) settles what a dead job left too. Its lock is held,
    as by a sweep that runs elsewhere, so that only `recover_stalled` can. Call it before the first slow worker starts."""
    alive = lab.one("INSERT INTO procrastinate_workers (last_heartbeat) VALUES (now() + interval '1 hour') RETURNING id")
    held = lab.defer("sweep", queue="nobody", lock="sweep")
    lab.sql("UPDATE procrastinate_jobs SET status = 'doing', worker_id = :w WHERE id = :i", w=alive, i=held)


def killed(lab, job: int, what: str, seen: int = 1, queue: str = "slow") -> None:  # noqa: F811
    """Run the job until it has made its request, kill its worker, and let the next ones find it and work the queue empty."""
    hold_sweep(lab)
    first = lab.worker(queue, HANG=f"{what}:0")
    lab.until(lambda: len(lab.calls(what)) >= seen, what="the request")
    assert lab.job(job).status == "doing"
    lab.kill(first)
    lab.worker("slow")
    lab.worker("fast")
    lab.recover()
    lab.until(lambda: lab.job(job).status == "failed", what="the recovery")
    after = lab.defer("bulk_rescore", queue="slow", run_id=0)  # the lane goes on
    lab.until(lambda: lab.job(after).status == "succeeded", what="the next job of the lane")
    assert len(lab.calls(what)) == seen


def written(lab, status) -> None:  # noqa: F811
    """A killed job is "failed" before its record is written (tasks.recover_stalled): wait for the record."""
    lab.until(lambda: status() not in ("queued", "calling", "running"), 10, "the record of the killed job")


def test_05_a_test_call_is_never_placed_twice(lab, agent):  # noqa: F811
    project, agent_id = agent
    sim = lab.add(SimRun(project_id=project, agent_id=agent_id, environment="production", purpose="manual", scenario="", script=["Hello"], variables={}))
    job = lab.defer("run_simulation", queue="slow", lock=f"agent:{agent_id}", sim_id=sim)
    killed(lab, job, "phone")
    written(lab, lambda: lab.one("SELECT status FROM sim_runs"))
    row = lab.sql("SELECT status, error, finished_at FROM sim_runs WHERE id = :i", i=sim)[0]
    assert (row.status, row.error) == ("failed", INTERRUPTED) and row.finished_at
    again = lab.defer("run_simulation", queue="slow", lock=f"agent:{agent_id}", sim_id=sim)  # even a second job for it
    lab.until(lambda: lab.job(again).status == "succeeded")
    assert len(lab.calls("phone")) == 1


@pytest.mark.parametrize("task, key, args, calls", [("run_uat", "uat", {}, 1), ("run_confirm", "confirm", {"count": 3}, 3)])
def test_05_a_run_of_calls_is_never_placed_twice(lab, agent, task, key, args, calls):  # noqa: F811
    _, agent_id = agent
    job = lab.defer(task, queue="slow", lock=f"agent:{agent_id}", agent_id=agent_id, number=2, **args)
    killed(lab, job, "phone", calls)
    written(lab, lambda: record_of(lab, agent_id)[key]["status"])
    block = record_of(lab, agent_id)[key]
    assert block["status"] == "failed" and block["error"] == INTERRUPTED and block["finished_at"]
    assert {(r.status, r.error) for r in lab.sql("SELECT status, error FROM sim_runs")} == {("failed", INTERRUPTED)}


def test_a_stop_of_the_worker_ends_a_call_for_good(lab, agent):  # noqa: F811
    """A release: the worker gets SIGTERM and its seconds, and the call is not placed again by the next one."""
    project, agent_id = agent
    sim = lab.add(SimRun(project_id=project, agent_id=agent_id, environment="production", purpose="manual", scenario="", script=["Hello"], variables={}))
    job = lab.defer("run_simulation", queue="slow", lock=f"agent:{agent_id}", sim_id=sim)
    first = lab.worker("slow", HANG="phone:0", GRACE="1")
    lab.until(lambda: lab.calls("phone"), what="the call")
    first.terminate()
    first.wait(20)
    assert lab.job(job).status == "aborted"
    assert lab.sql("SELECT status, error FROM sim_runs WHERE id = :i", i=sim)[0] == ("failed", INTERRUPTED)
    lab.worker("slow")
    after = lab.defer("bulk_rescore", queue="slow", lock=f"agent:{agent_id}", run_id=0)
    lab.until(lambda: lab.job(after).status == "succeeded")
    assert len(lab.calls("phone")) == 1


def recovered(lab) -> None:  # noqa: F811
    job = lab.defer("recover_stalled")
    lab.until(lambda: lab.job(job).status == "succeeded", what="the look for lost work")


def test_a_call_that_ended_while_the_database_was_away_is_settled_soon(lab, agent):  # noqa: F811
    project, agent_id = agent
    sim = lab.add(SimRun(project_id=project, agent_id=agent_id, environment="production", purpose="manual", scenario="", script=["Hello"], variables={}))
    job = lab.defer("run_simulation", queue="slow", lock=f"agent:{agent_id}", sim_id=sim)
    hold_sweep(lab)  # or the sweep can settle the call before the look at "calling" below
    database = Proxy(f"http://127.0.0.1:{lab.pg_url.port}")
    database.start()
    lab.worker("slow", HANG="phone:0", LIMIT="run_simulation:4", DATABASE_URL=lab.pg_url.set(port=database.port).render_as_string(hide_password=False))
    lab.until(lambda: lab.calls("phone"), what="the call")
    database.stop()
    lab.until(lambda: "could not record how job" in lab.log(), what="the call to end")
    database.start()
    lab.until(lambda: lab.job(job).status == "failed", what="its job to end")
    assert lab.one("SELECT status FROM sim_runs") == "calling"
    lab.worker("fast")
    recovered(lab)
    row = lab.sql("SELECT status, error, finished_at FROM sim_runs")[0]
    assert (row.status, row.error) == ("failed", INTERRUPTED) and row.finished_at and len(lab.calls("phone")) == 1


@pytest.mark.parametrize("status, left", [("todo", True), ("doing", True), ("succeeded", False), ("failed", False), ("aborted", False), (None, True)])
def test_a_call_is_settled_only_when_its_job_has_ended(lab, agent, status, left):  # noqa: F811
    """A test call, and the calls and records of a UAT run and of a check. None: a script's call, which has no job. An
    earlier job for the same version has ended in any case, and says nothing about this run."""
    project, agent_id = agent
    fields = {"project_id": project, "agent_id": agent_id, "environment": "production", "scenario": "", "script": [], "variables": {}, "status": "calling"}
    sims = {purpose: lab.add(SimRun(purpose=purpose, version_number=None if purpose == "manual" else 2, **fields)) for purpose in ("manual", "uat", "confirm")}
    running = {"status": "running", "started_at": datetime.now(timezone.utc).isoformat()}
    lab.sql("UPDATE agent_versions SET test = CAST(:t AS json)", t=json.dumps({"uat": running, "confirm": running}))
    alive = lab.one("INSERT INTO procrastinate_workers (last_heartbeat) VALUES (now() + interval '1 hour') RETURNING id")
    if status:
        for task, args in (("run_simulation", {"sim_id": sims["manual"]}), ("run_uat", {"agent_id": agent_id, "number": 2}), ("run_confirm", {"agent_id": agent_id, "number": 2, "count": 3})):
            for state in ("succeeded", status):
                job = lab.defer(task, queue="nobody", **args)
                lab.sql("UPDATE procrastinate_jobs SET status = CAST(:s AS procrastinate_job_status), worker_id = :w WHERE id = :i", s=state, w=alive, i=job)
    lab.worker("fast")
    recovered(lab)
    expected = {("calling", "")} if left else {("failed", INTERRUPTED)}
    assert {(r.status, r.error) for r in lab.sql("SELECT status, error FROM sim_runs")} == expected
    assert {record_of(lab, agent_id)[key]["status"] for key in ("uat", "confirm")} == {"running" if left else "failed"}
    assert not lab.calls("phone")


async def test_no_call_of_a_run_goes_on_after_its_job(monkeypatch):
    """One call cannot record how it ended; the run still waits for the others."""
    import asyncio
    from contextlib import nullcontext
    from types import SimpleNamespace

    from app.services import sim_jobs

    ended = []

    async def call(sim_id):
        if sim_id == 1:
            raise RuntimeError("the database is away")
        await asyncio.sleep(0.05)
        ended.append(sim_id)
        return sim_id * 10

    def add_all(rows):
        for number, row in enumerate(rows, 1):
            row.id = number

    db = SimpleNamespace(get=lambda *a: SimpleNamespace(project_id=1), add_all=add_all, flush=lambda: None, scalars=lambda *a: [7, 8, 9])
    monkeypatch.setattr(sim_jobs, "session_scope", lambda: nullcontext(db))
    monkeypatch.setattr(sim_jobs, "_patch_test", lambda *a: None)
    monkeypatch.setattr(sim_jobs, "run_sim", call)
    assert await sim_jobs._call_batch(1, 2, "uat", "uat", "uat", [(7, "", {}), (8, "", {}), (9, "", {})]) == [(8, 20), (9, 30)]
    assert ended == [2, 3]


def test_two_presses_start_one_run(lab, agent):  # noqa: F811
    import asyncio
    from concurrent.futures import ThreadPoolExecutor

    from app.models import Project
    from app.principal import Principal
    from app.services import sim_jobs
    from app.services.errors import Conflict

    project, agent_id = agent
    lab.sql("UPDATE agent_versions SET test = '{\"rows\": [{\"issue_id\": 1, \"passed\": 1, \"total\": 1}], \"controls\": {}}'")

    def press(_):
        with sessionmaker(lab.engine, autoflush=False, expire_on_commit=False)() as db:
            try:
                asyncio.run(sim_jobs.start_uat(agent_id, 2, Principal(project=db.get(Project, project)), db))
                return "started"
            except Conflict as exc:
                return exc.detail

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sim_jobs, "_version_out", lambda version: {"green": True})
        patch.setattr(sim_jobs.stack, "require_secret", lambda *args, **kwargs: None)
        with ThreadPoolExecutor(4) as pool:
            said = list(pool.map(press, range(4)))
    assert sorted(said) == ["UAT is already running for this version"] * 3 + ["started"]
    assert wait_until(lambda: lab.one("SELECT count(*) FROM procrastinate_jobs WHERE task_name = 'run_uat'")) == 1


WORK_ON_AN_AGENT = {"run_uat": {"number": 2}, "loop_job": {"step": "fix", "args": {"issue_ids": [1]}}, "publish_version": {"number": 2}}


@pytest.mark.parametrize("first, seen", [("run_uat", "phone"), ("loop_job", "loop model"), ("publish_version", "prompt")])
def test_uat_the_loop_and_publishing_keep_apart_on_one_agent(lab, agent, first, seen):  # noqa: F811
    """Asked for as the app does, so with the locks that JOBS gives them; those of another agent do not wait."""
    from app.services import jobs

    project, agent_id = agent
    other = lab.add(Agent(project_id=project, name="Other", provider="elevenlabs", provider_config={"agent_id": "other-agent"}))
    lab.sql("UPDATE agent_versions SET test = CAST(:t AS json)", t=json.dumps({"uat": {"status": "running", "steps": [], "sim_ids": []}, "publish": {"status": "running", "by": "a", "sent": False}}))
    lab.sql("UPDATE agents SET loop_jobs = CAST(:j AS json)", j=json.dumps({"fix": {"status": "running", "started_at": "2026-12-01T10:00:00+00:00"}}))

    def ask(task, number):
        with sessionmaker(lab.engine, autoflush=False)() as db:
            assert jobs.enqueue(db, task, agent_id=number, **WORK_ON_AN_AGENT[task])
            db.commit()

    lab.worker("slow", "--concurrency", "4", HANG=f"{seen}:0")
    lab.worker("long", HANG=f"{seen}:0")  # where run_uat runs
    lab.worker("fast", HANG=f"{seen}:0")
    ask(first, agent_id)
    lab.until(lambda: lab.calls(seen), what="the first")
    for task in WORK_ON_AN_AGENT:
        if task != first:
            ask(task, agent_id)
    for task in WORK_ON_AN_AGENT:
        ask(task, other)
    lab.until(lambda: not lab.sql("SELECT 1 FROM procrastinate_jobs WHERE (args->>'agent_id')::int = :o AND status = 'todo'", o=other), what="the other agent's")
    found = {r.task_name: r.status for r in lab.sql("SELECT task_name, status::text FROM procrastinate_jobs WHERE (args->>'agent_id')::int = :a", a=agent_id)}
    assert found == {task: "doing" if task == first else "todo" for task in WORK_ON_AN_AGENT}


@pytest.mark.parametrize("step, args", [("fix", {"issue_ids": [1]}), ("replay", {"number": 2}), ("auto", {})])
def test_17_a_killed_step_of_the_loop_is_not_run_again(lab, agent, step, args):  # noqa: F811
    """Whatever the step: one task name covers those that go on to place calls."""
    _, agent_id = agent
    now = "2026-12-01T10:00:00+00:00"
    lab.sql("UPDATE agents SET loop_jobs = CAST(:j AS json)", j=json.dumps({"fix": {"status": "running", "started_at": now}} if step == "fix" else {}))
    if step == "replay":
        lab.sql("UPDATE agent_versions SET test = CAST(:t AS json)", t=json.dumps({"call_ids": [1], "replay": {"status": "running", "started_at": now}}))
    if step == "auto":
        lab.sql("DELETE FROM agent_versions")
    job = lab.defer("loop_job", queue="slow", lock=f"agent:{agent_id}", agent_id=agent_id, step=step, args=args)
    killed(lab, job, "loop model")

    def of_the_step() -> dict:
        return record_of(lab, agent_id)["replay"] if step == "replay" else lab.one("SELECT loop_jobs FROM agents WHERE id = :a", a=agent_id)["fix"]

    written(lab, lambda: of_the_step()["status"])
    steps = lab.one("SELECT loop_jobs FROM agents WHERE id = :a", a=agent_id)
    record = of_the_step()
    assert record["status"] == "failed" and record["error"] == JOB_INTERRUPTED
    if step == "auto":
        assert steps["auto"]["state"] == "stopped" and steps["auto"]["text"] == JOB_INTERRUPTED


def test_a_step_that_fails_is_tried_once_more_and_then_says_why(lab, agent):  # noqa: F811
    _, agent_id = agent
    lab.sql("UPDATE agents SET loop_jobs = CAST(:j AS json)", j=json.dumps({"fix": {"status": "running", "started_at": "2026-12-01T10:00:00+00:00", "by": "a@example.test"}}))
    lab.worker("slow")
    job = lab.defer("loop_job", queue="slow", lock=f"agent:{agent_id}", agent_id=agent_id, step="fix", args={"issue_ids": [1]})
    lab.until(lambda: lab.job(job).status == "succeeded", what="both attempts")  # the record says how it ended
    assert len(lab.calls("loop model")) == 2
    record = lab.one("SELECT loop_jobs FROM agents WHERE id = :a", a=agent_id)["fix"]
    assert record["status"] == "failed" and "the model is away" in record["error"]


def test_05_a_release_to_a_platform_is_never_written_twice(lab, agent):  # noqa: F811
    _, agent_id = agent
    lab.sql("UPDATE agent_versions SET test = CAST(:t AS json)", t=json.dumps({"publish": {"status": "running", "by": "a@example.test", "sent": False}}))
    job = lab.defer("publish_version", lock=f"agent:{agent_id}", agent_id=agent_id, number=2)
    killed(lab, job, "prompt", queue="fast")
    written(lab, lambda: record_of(lab, agent_id)["publish"]["status"])
    record = record_of(lab, agent_id)["publish"]
    assert record["status"] == "failed" and record["error"].startswith("It is not known whether v2 reached ElevenLabs.")
    assert lab.one("SELECT status FROM agent_versions") == "draft"
    again = lab.defer("publish_version", lock=f"agent:{agent_id}", agent_id=agent_id, number=2)  # even a second job for it
    lab.until(lambda: lab.job(again).status == "succeeded")
    assert len(lab.calls("prompt")) == 1


@pytest.fixture()
def release_ready(lab, agent):  # noqa: F811
    project, agent_id = agent
    lab.sql("UPDATE agent_versions SET source = 'manual', issue_ids = '[]', test = '{}'")
    return f"/api/v1/agents/{agent_id}/versions/2/deploy", {"X-API-Key": lab.api_key(project)}


def test_a_release_answers_as_before_once_the_worker_has_written_it(lab, agent, release_ready):  # noqa: F811
    url, headers = release_ready
    lab.worker("fast")
    with lab.server(ELEVENLABS_API_BASE="http://127.0.0.1:9") as (client, _):
        answer = client.post(url, json={"push": True}, headers=headers)
    assert answer.status_code == 200, answer.text
    assert answer.json()["pushed"] is True and answer.json()["version"]["status"] == "live" and answer.json()["reopened"] == []
    assert lab.calls("prompt") == ["prompt live-agent"] and lab.one("SELECT description FROM agents") == "Answer questions. Check the balance."


def test_a_release_that_cannot_begin_is_withdrawn(lab, agent, release_ready, monkeypatch):  # noqa: F811
    """Nobody is told "not published" about something that is published later."""
    import asyncio

    from app.models import Project
    from app.services import loop_jobs, releases
    from app.services.errors import Conflict

    monkeypatch.setattr(loop_jobs, "RUN_INLINE", False)
    monkeypatch.setattr(releases, "WAIT_S", 0.5)
    monkeypatch.setattr(releases, "session_scope", sessionmaker(lab.engine, autoflush=False).begin)
    project, agent_id = agent
    with sessionmaker(lab.engine, autoflush=False, expire_on_commit=False)() as db:
        assert db.get(Project, project)
        version = db.query(AgentVersion).one()
        with pytest.raises(Conflict, match="background worker did not get to it in time, so nothing was published"):
            asyncio.run(releases.publish(db, db.get(Agent, agent_id), version, "a@example.test", False))
    lab.worker("fast")
    after = lab.defer("evaluate_alerts", lock=f"agent:{agent_id}", project_id=project)
    lab.until(lambda: lab.job(after).status == "succeeded")
    assert not lab.calls("prompt") and record_of(lab, agent_id)["publish"]["status"] == "failed"


def test_a_second_version_waits_beside_the_first(lab, agent, release_ready, monkeypatch):  # noqa: F811
    """Two versions of one agent are two requests: the second gets a job of its own, and can be published later."""
    import asyncio

    from app.services import loop_jobs, releases
    from app.services.errors import Conflict

    project, agent_id = agent
    lab.add(AgentVersion(project_id=project, agent_id=agent_id, number=3, prompt="Three.", status="draft", source="manual", issue_ids=[], test={}))
    monkeypatch.setattr(loop_jobs, "RUN_INLINE", False)
    monkeypatch.setattr(releases, "WAIT_S", 1.5)
    monkeypatch.setattr(releases, "session_scope", sessionmaker(lab.engine, autoflush=False).begin)

    async def press(number):
        with sessionmaker(lab.engine, autoflush=False, expire_on_commit=False)() as db:
            version = db.query(AgentVersion).filter_by(agent_id=agent_id, number=number).one()
            try:
                return (await releases.publish(db, db.get(Agent, agent_id), version, "a@example.test", False))[0].status
            except Conflict as exc:
                return exc.detail

    async def both():
        return await asyncio.gather(press(2), press(3))

    assert all("nothing was published" in said for said in asyncio.run(both()))
    assert [r.s for r in lab.sql("SELECT test->'publish'->>'status' AS s FROM agent_versions")] == ["failed", "failed"]
    lab.worker("fast")
    monkeypatch.setattr(releases, "WAIT_S", 30)
    assert asyncio.run(press(3)) == "live" and len(lab.calls("prompt")) == 1


@pytest.mark.parametrize("sent, said", [(True, "It is not known whether v2 reached ElevenLabs."), (False, "Interrupted by a server restart. Nothing was written to the platform")])
def test_a_release_without_a_job_is_ended_and_not_made(lab, agent, sent, said):  # noqa: F811
    _, agent_id = agent
    record = {"status": "running", "by": "a@example.test", "sent": sent}
    lab.sql("UPDATE agent_versions SET test = CAST(:t AS json)", t=json.dumps({"publish": {**record, "started_at": "2026-12-01T10:00:00+00:00"}}))
    waits = lab.defer("publish_version", queue="nobody", agent_id=agent_id, number=2)
    lab.worker("slow")
    lab.worker("fast")

    def swept() -> dict:
        job = lab.defer("sweep", queue="slow", lock="sweep")
        lab.until(lambda: lab.job(job).status == "succeeded", what="the sweep")
        return record_of(lab, agent_id)["publish"]

    assert swept()["status"] == "running"  # its job waits
    lab.sql("DELETE FROM procrastinate_jobs WHERE id = :i", i=waits)
    ended = swept()
    assert ended["status"] == "failed" and ended["error"].startswith(said) and ended["finished_at"]
    assert not lab.calls("prompt")


def test_a_release_that_was_sent_is_not_written_by_another_job(lab, agent):  # noqa: F811
    """The mark alone: the record still says "running", as when its worker died just now."""
    _, agent_id = agent
    lab.sql("UPDATE agent_versions SET test = CAST(:t AS json)", t=json.dumps({"publish": {"status": "running", "by": "a@example.test", "sent": True}}))
    lab.worker("fast")
    job = lab.defer("publish_version", lock=f"agent:{agent_id}", agent_id=agent_id, number=2)
    lab.until(lambda: lab.job(job).status == "succeeded")
    assert not lab.calls("prompt")
