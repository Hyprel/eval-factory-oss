# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""What the other B2-2 contract tests leave out: a refused or late press, work that ends badly on its last try, and the nightly
clean-up."""
import asyncio
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from app.models import Agent, AgentVersion, AlertRule, EvalRun, Project
from real_audio import mp3
from sqlalchemy import text
from sqlalchemy.orm import sessionmaker
from test_b2_1_support import Proxy
from test_b2_2_once_contract import agent, record_of, release_ready  # noqa: F401
from test_b2_2_support import lab  # noqa: F401

NOW = "2026-12-01T10:00:00+00:00"


# presses


@pytest.mark.parametrize("what", ["uat", "confirm"])
def test_presses_at_the_same_moment_leave_the_server_answering(lab, agent, what):  # noqa: F811
    """Every press is answered, the refused ones too, and so is everybody else."""
    project, agent_id = agent
    if what == "confirm":
        lab.sql("UPDATE agents SET provider = 'other'")  # checked by replay: no key is needed
    url, headers = f"/api/v1/agents/{agent_id}/versions/2/{what}", {"X-API-Key": lab.api_key(project)}

    def press(client):
        try:
            return client.post(url, json={}, headers=headers, timeout=15).status_code
        except httpx.TimeoutException:
            return "no answer"

    with lab.server() as (client, process):
        assert client.get(f"/api/v1/agents/{agent_id}", headers=headers).status_code == 200
        with ThreadPoolExecutor(12) as pool:
            said = list(pool.map(press, [client] * 12))
        if "no answer" in said:
            process.kill()  # it would not hear a SIGTERM either
        assert "no answer" not in said


@pytest.mark.parametrize("what, key", [("uat", "elevenlabs"), ("confirm", "other")])
def test_a_refusal_for_a_missing_key_keeps_no_lock(lab, agent, monkeypatch, what, key):  # noqa: F811
    from app.principal import Principal
    from app.routers import simulate
    from app.services import sim_jobs
    from app.services.errors import Invalid

    project, agent_id = agent
    lab.sql("UPDATE agents SET provider = :p", p=key)
    lab.sql("UPDATE agent_versions SET test = '{}', status = :s", s="draft" if what == "uat" else "live")
    monkeypatch.setattr(sim_jobs, "_version_out", lambda version: {"green": True})
    with sessionmaker(lab.engine, autoflush=False, expire_on_commit=False)() as db:
        who = Principal(project=db.get(Project, project))
        with pytest.raises(Invalid):
            asyncio.run(sim_jobs.start_uat(agent_id, 2, who, db) if what == "uat" else simulate.confirm(agent_id, 2, who, db))
        assert lab.sql("SELECT id FROM agent_versions FOR UPDATE NOWAIT")


HELD = {"uat": "SELECT id FROM agent_versions FOR UPDATE", "confirm": "SELECT id FROM agent_versions FOR UPDATE", "deploy": "SELECT id FROM agent_versions FOR UPDATE",
        "recording": "SELECT id FROM call_logs FOR UPDATE"}


@pytest.mark.parametrize("what", HELD)
def test_a_lock_that_is_not_let_go_does_not_stop_the_server(lab, agent, release_ready, what):  # noqa: F811
    """Whoever holds it: three presses are told to try again, and everybody else is answered meanwhile."""
    project, agent_id = agent
    headers = {"X-API-Key": lab.api_key(project)}
    call = lab.one("SELECT id FROM call_logs LIMIT 1")
    if what == "confirm":
        lab.sql("UPDATE agents SET provider = 'other'")  # checked by replay: no key is needed
    send = {"recording": (f"/api/v1/calls/{call}/recording", {"files": {"file": ("a.mp3", mp3())}}),
            "deploy": (f"/api/v1/agents/{agent_id}/versions/2/deploy", {"json": {"push": True}})}
    url, body = send.get(what, (f"/api/v1/agents/{agent_id}/versions/2/{what}", {"json": {}}))
    with lab.server(ELEVENLABS_API_BASE="http://127.0.0.1:9", ANTHROPIC_API_KEY="not-a-key") as (client, process), lab.engine.connect() as holder:
        assert client.get(f"/api/v1/agents/{agent_id}", headers=headers).status_code == 200
        holder.execute(text(HELD[what]))
        try:
            with ThreadPoolExecutor(6) as pool:
                presses = [pool.submit(client.post, url, headers=headers, timeout=30, **body) for _ in range(3)]
                others = [pool.submit(client.get, f"/api/v1/agents/{agent_id}", headers=headers, timeout=30) for _ in range(3)]
                assert [o.result().status_code for o in others] == [200] * 3
                said = [(p.result().status_code, p.result().json()["detail"]) for p in presses]
        except httpx.TimeoutException:
            process.kill()
            raise
    assert said == [(503, "This is being changed by another request right now. Try again in a moment.")] * 3


def in_process(lab, monkeypatch, wait: float = 30.0):  # noqa: F811
    """releases.publish as the route calls it, on the lab's database: a function that makes a session of its own."""
    from app.services import loop_jobs, releases

    monkeypatch.setattr(loop_jobs, "RUN_INLINE", False)
    monkeypatch.setattr(releases, "WAIT_S", wait)
    monkeypatch.setattr(releases, "session_scope", sessionmaker(lab.engine, autoflush=False).begin)
    return sessionmaker(lab.engine, autoflush=False, expire_on_commit=False)


async def publish(db, agent_id: int, version: AgentVersion | None = None):
    from app.services import releases
    from app.services.errors import DomainError

    version = version or db.query(AgentVersion).filter_by(agent_id=agent_id, number=2).one()
    try:
        return (await releases.publish(db, db.get(Agent, agent_id), version, "a@example.test", False))[0].status
    except DomainError as exc:
        return exc.status, str(exc)


def test_a_press_that_comes_late_does_not_write_the_release_again(lab, agent, release_ready, monkeypatch):  # noqa: F811
    """Two people press Publish. The second one's request has read the draft, asks the platform for its prompt, and gets on when
    the first release is done."""
    _, agent_id = agent
    session = in_process(lab, monkeypatch)
    lab.worker("fast")
    with session() as late, session() as first:
        draft = late.query(AgentVersion).one()
        late.commit()
        assert asyncio.run(publish(first, agent_id)) == "live" and draft.status == "draft"
        status, said = asyncio.run(publish(late, agent_id, draft))
    assert status == 409 and "a moment ago" in said and len(lab.calls("prompt")) == 1


def test_a_press_after_a_release_that_failed_meanwhile_is_not_a_second_write(lab, agent, release_ready, monkeypatch):  # noqa: F811
    """The version is a draft before and after; that somebody tried is what the late press did not know."""
    _, agent_id = agent
    session = in_process(lab, monkeypatch)
    with session() as late:
        draft = late.query(AgentVersion).one()
        late.commit()
        lab.sql("UPDATE agent_versions SET test = CAST(:t AS json)", t=json.dumps({"publish": {"status": "failed", "sent": True, "started_at": NOW}}))
        status, _ = asyncio.run(publish(late, agent_id, draft))
        assert status == 409 and not lab.sql("SELECT 1 FROM procrastinate_jobs")


def test_what_an_interrupted_release_may_have_written_is_not_an_edit_made_there(lab, agent):  # noqa: F811
    from app.services import releases

    _, agent_id = agent
    with sessionmaker(lab.engine)() as db:
        version, who = db.query(AgentVersion).one(), db.get(Agent, agent_id)
        assert not releases.ours(db, who, version.prompt)
        version.test = {"publish": {"status": "failed", "sent": True}}
        assert releases.ours(db, who, version.prompt) and not releases.ours(db, who, "Written by somebody there.")


def test_a_release_whose_agent_was_busy_until_just_now_says_so(lab, agent, release_ready, monkeypatch):  # noqa: F811
    """A worker needs some seconds to notice that the agent is free: it is not to blame."""
    _, agent_id = agent
    session = in_process(lab, monkeypatch, wait=2)
    busy = lab.defer("run_uat", queue="slow", lock=f"agent:{agent_id}", agent_id=agent_id, number=2)
    lab.sql("UPDATE procrastinate_jobs SET status = 'doing' WHERE id = :i", i=busy)

    async def both(db):
        said = asyncio.create_task(publish(db, agent_id))
        await asyncio.sleep(1)
        lab.sql("UPDATE procrastinate_jobs SET status = 'succeeded' WHERE id = :i", i=busy)
        return await said

    with session() as db:
        status, said = asyncio.run(both(db))
    assert status == 409 and "Other work on this agent" in said


def test_a_release_that_has_begun_is_not_withdrawn(lab, agent, release_ready, monkeypatch):  # noqa: F811
    """The platform is slow: the person is told that it is not known yet, not that nothing was published. A second press is
    refused and makes no job."""
    _, agent_id = agent
    session = in_process(lab, monkeypatch, wait=6)
    lab.worker("fast", HANG="prompt:0")
    with session() as db:
        status, said = asyncio.run(publish(db, agent_id))
    assert status == 503 and "has not answered yet" in said
    with session() as db:
        status, said = asyncio.run(publish(db, agent_id))
    assert status == 409 and "already being published" in said
    assert [r.s for r in lab.sql("SELECT status::text AS s FROM procrastinate_jobs WHERE task_name = 'publish_version'")] == ["doing"]
    assert len(lab.calls("prompt")) == 1 and record_of(lab, agent_id)["publish"]["status"] == "running"


def test_a_platform_that_never_answers_leaves_a_reason(lab, agent, monkeypatch):  # noqa: F811
    from app import stack
    from app.integrations.elevenlabs import ElevenLabsClient
    from app.services import releases

    async def silent(self, agent_id, prompt):
        raise httpx.ReadTimeout("")  # what httpx raises after its 90 s

    in_process(lab, monkeypatch)
    monkeypatch.setattr(ElevenLabsClient, "set_system_prompt", silent)
    monkeypatch.setattr(stack, "require_secret", lambda *a, **k: SimpleNamespace(value="not-a-key", meta={}))
    _, agent_id = agent
    lab.sql("UPDATE agent_versions SET test = CAST(:t AS json)", t=json.dumps({"publish": {"status": "running", "by": "", "sent": False}}))
    asyncio.run(releases.run(agent_id, 2))
    record = record_of(lab, agent_id)["publish"]
    assert record["status"] == "failed" and record["code"] == 424
    assert record["error"].startswith("It is not known whether v2 reached ElevenLabs. Check the agent's prompt there") and "ReadTimeout" in record["error"]


def test_two_presses_start_one_automatic_chain(lab, agent, monkeypatch):  # noqa: F811
    from app.services import loop_jobs

    project, agent_id = agent
    monkeypatch.setattr(loop_jobs, "session_scope", sessionmaker(lab.engine, autoflush=False).begin)
    with ThreadPoolExecutor(4) as pool:
        said = list(pool.map(lambda _: loop_jobs.start_auto(agent_id, project), range(4)))
    assert sorted(said) == [False, False, False, True]
    assert lab.one("SELECT count(*) FROM procrastinate_jobs WHERE task_name = 'loop_job'") == 1


def test_the_automatic_chain_waits_for_a_uat_that_runs(lab, agent):  # noqa: F811
    """It drafts nothing and phones nobody while a draft is being tested."""
    _, agent_id = agent
    lab.worker("slow")
    job = lab.defer("loop_job", queue="slow", lock=f"agent:{agent_id}", agent_id=agent_id, step="auto", args={})
    lab.until(lambda: lab.job(job).status == "succeeded")
    said = lab.one("SELECT loop_jobs FROM agents WHERE id = :a", a=agent_id)["auto"]
    assert said["state"] == "stopped" and "UAT is running on draft v2" in said["text"]
    assert lab.one("SELECT count(*) FROM agent_versions") == 1 and not lab.calls()


def test_the_automatic_chain_drafts_nothing_for_an_agent_without_a_prompt(lab, agent):  # noqa: F811
    """An agent that runs in the customer's own code (§6.5): Draft fix answers 409, and the chain says the same."""
    _, agent_id = agent
    lab.sql("DELETE FROM agent_versions")
    lab.sql("UPDATE agents SET provider = 'custom', description = ''")
    lab.worker("slow")
    job = lab.defer("loop_job", queue="slow", lock=f"agent:{agent_id}", agent_id=agent_id, step="auto", args={})
    lab.until(lambda: lab.job(job).status == "succeeded")
    said = lab.one("SELECT loop_jobs FROM agents WHERE id = :a", a=agent_id)["auto"]
    assert said["state"] == "stopped" and "Add this agent's prompt" in said["text"] and not lab.calls()


def test_an_automatic_chain_whose_step_fails_stops_and_is_not_tried_again(lab, agent):  # noqa: F811
    """A second attempt of the whole chain could phone people again."""
    _, agent_id = agent
    lab.sql("DELETE FROM agent_versions")
    lab.worker("slow")
    job = lab.defer("loop_job", queue="slow", lock=f"agent:{agent_id}", agent_id=agent_id, step="auto", args={})
    lab.until(lambda: lab.job(job).status == "succeeded")
    steps = lab.one("SELECT loop_jobs FROM agents WHERE id = :a", a=agent_id)
    assert steps["auto"]["state"] == "stopped" and "the model is away" in steps["auto"]["text"]
    assert steps["fix"]["status"] == "failed" and len(lab.calls("loop model")) == 1


# the last try


def test_a_re_score_that_fails_for_good_can_be_started_again(lab):  # noqa: F811
    """Its worker dies on the last attempt of whatever it was doing for the run: the run's own job, or the job of one
    conversation (bucket3-contract.md §5.1). Until the run is over, the metric answers 409 to everyone."""
    project = lab.project()
    metric, call = lab.metric(project, "CHECK-A"), lab.conversation(project, status="completed")
    headers, backfill = {"X-API-Key": lab.api_key(project)}, f"/api/v1/metrics/{metric}/backfill"
    with lab.server() as (client, _):
        run = client.post(backfill, json={}, headers=headers).json()["progress"]["run"]
        first = lab.worker("slow", HANG="judge:0")
        lab.until(lambda: lab.calls("judge"), what="the judge")
        assert client.post(backfill, json={}, headers=headers).status_code == 409
        lab.sql("UPDATE procrastinate_jobs SET attempts = 100 WHERE status = 'doing'")  # past every job's last attempt
        lab.kill(first)
        lab.worker("fast")
        lab.recover()
        lab.until(lambda: lab.sql("SELECT finished_at FROM eval_runs WHERE id = :i", i=run)[0].finished_at, what="the run to be over")
        again = client.post(backfill, json={}, headers=headers)
    assert again.status_code == 200, again.text
    assert again.json()["progress"]["run"] != run and again.json()["queued"]["calls"] == 1
    assert lab.sql("SELECT status FROM eval_runs WHERE id = :i", i=run)[0].status != "running"


def swept(lab) -> None:  # noqa: F811
    job = lab.defer("sweep", queue="slow", lock="sweep")
    lab.until(lambda: lab.job(job).status == "succeeded", what="the sweep")


def test_the_sweep_ends_what_has_no_job(lab, agent):  # noqa: F811
    """A re-score and a step of the loop whose jobs are gone. None is done again. (A harvest's is no longer swept: the feature is off.)"""
    project, agent_id = agent
    old = datetime.now(timezone.utc) - timedelta(minutes=30)
    run = lab.add(EvalRun(project_id=project, kind="rescore", status="running", engine_version=1, metric_versions={}, total=1, created_at=old,
                          scope={"metric_id": 1, "call_ids": [1], "finished": [], "failed": 0}, requested_by=""))
    lab.sql("UPDATE agents SET loop_jobs = CAST(:j AS json)", j=json.dumps({"fix": {"status": "running", "started_at": NOW}}))
    lab.sql("UPDATE agent_versions SET test = CAST(:t AS json)", t=json.dumps({"replay": {"status": "running", "started_at": NOW}}))
    lab.worker("slow")
    swept(lab)
    assert lab.one("SELECT status FROM eval_runs WHERE id = :i", i=run) == "failed"
    assert lab.one("SELECT loop_jobs FROM agents WHERE id = :a", a=agent_id)["fix"]["status"] == "failed"
    assert record_of(lab, agent_id)["replay"]["status"] == "failed"
    assert not lab.calls()


async def test_one_look_that_fails_does_not_stop_the_sweep(monkeypatch):
    from app import loop_stages, tasks
    from app.services import loop_jobs, releases, rescore, scoring, sim_jobs

    looked = []

    def broken():
        looked.append("conversations")
        raise RuntimeError("a record that cannot be read")

    monkeypatch.setattr(scoring, "reconcile", broken)
    for module in (rescore, sim_jobs, loop_jobs, releases):
        monkeypatch.setattr(module, "reconcile", lambda name=module.__name__: looked.append(name) or 0)
    monkeypatch.setattr(loop_stages, "sweep", lambda: looked.append("loop_stages") or 0)
    await tasks.app.tasks["sweep"].func(None, timestamp=0)
    assert len(looked) == 6


@pytest.mark.parametrize("delivered", [False, True])
def test_an_alert_whose_last_try_is_cut_off_says_so(lab, monkeypatch, delivered):  # noqa: F811
    from app.services import alerts

    monkeypatch.setattr(alerts, "session_scope", sessionmaker(lab.engine).begin)
    fired = datetime.now(timezone.utc)
    project = lab.project()
    rule = lab.add(AlertRule(project_id=project, name="Rate", metric_id=lab.metric(project, "CHECK-A"), webhook_url="https://example.test/hook",
                             last_fired_at=fired + timedelta(seconds=1) if delivered else None))
    alerts.delivery_stopped(rule, fired.isoformat(), alerts.INTERRUPTED, True)
    assert not lab.one("SELECT last_error FROM alert_rules")  # another try follows
    alerts.delivery_stopped(rule, fired.isoformat(), alerts.INTERRUPTED, False)
    assert (lab.one("SELECT last_error FROM alert_rules") or "") == ("" if delivered else alerts.INTERRUPTED)


# the worker


def test_a_worker_waits_for_a_database_that_is_away_and_is_healthy_after(lab):  # noqa: F811
    database = Proxy(f"http://127.0.0.1:{lab.pg_url.port}")  # not started: nothing answers
    away = lab.pg_url.set(port=database.port).render_as_string(hide_password=False)
    worker = lab.worker("slow", DATABASE_URL=away)
    lab.until(lambda: "waiting for the database" in lab.log(), what="the worker to look")

    def check() -> int:
        return lab.run("app.worker", "--queue", "slow", "--check", TMPDIR=lab.data_dir)[0]

    assert worker.poll() is None and check() == 1
    database.start()
    job = lab.defer("bulk_rescore", queue="slow", run_id=0)
    lab.until(lambda: lab.job(job).status == "succeeded", what="the first job")
    lab.until(lambda: check() == 0, what="the health check")
    lab.kill(worker)
    os.utime(Path(lab.data_dir) / "voice-bench-worker-slow", (0, 0))  # its last sign of life is long ago
    assert check() == 1


def test_the_nightly_clean_up_keeps_what_waits_and_what_failed_lately(lab):  # noqa: F811
    kept = {("todo", 90), ("succeeded", 1), ("failed", 20), ("aborted", 20)}
    gone = {("succeeded", 8), ("failed", 31), ("cancelled", 31), ("aborted", 31)}
    ids = {}
    for status, days in kept | gone:
        ids[status, days] = job = lab.defer("bulk_rescore", queue="nobody", run_id=0)
        lab.sql("UPDATE procrastinate_jobs SET status = CAST(:s AS procrastinate_job_status) WHERE id = :i", s=status, i=job)
        lab.sql("UPDATE procrastinate_events SET at = now() - make_interval(days => :d) WHERE job_id = :i", d=days, i=job)
    lab.worker("slow")
    night = lab.defer("retention", queue="slow", lock="retention")
    lab.until(lambda: lab.job(night).status == "succeeded", what="the clean-up")
    left = {r.id for r in lab.sql("SELECT id FROM procrastinate_jobs")}
    assert {key for key, job in ids.items() if job in left} == kept


async def test_a_job_that_ended_after_all_does_not_stop_the_recovery(monkeypatch):
    """Its worker was slow, not dead, and it is settled meanwhile. The jobs after it are still looked at."""
    from app import tasks
    from app.services import sim_jobs

    decided, recorded = [], []

    class Manager:
        async def get_stalled_jobs(self, **_):
            return [SimpleNamespace(id=i, task_name="run_simulation", attempts=0, task_kwargs={"sim_id": i}) for i in (1, 2)]

        async def finish_job(self, job, **_):
            if job.id == 1:
                raise RuntimeError("Job was not found or not in \"doing\" or \"todo\" status")
            decided.append(job.id)

    monkeypatch.setattr(sim_jobs, "reconcile", lambda: 0)
    monkeypatch.setattr(sim_jobs, "call_stopped", lambda sim, reason: recorded.append(sim))
    await tasks.app.tasks["recover_stalled"].func(SimpleNamespace(app=SimpleNamespace(job_manager=Manager())), timestamp=0)
    assert decided == recorded == [2]


def test_a_check_by_replay_that_is_interrupted_does_not_speak_of_calls(lab, agent, monkeypatch):  # noqa: F811
    from app.services import jobs, loop_jobs, sim_jobs

    _, agent_id = agent
    monkeypatch.setattr(sim_jobs, "session_scope", sessionmaker(lab.engine, autoflush=False).begin)
    lab.sql("UPDATE agent_versions SET test = CAST(:t AS json)", t=json.dumps({"uat": {"status": "running", "mode": "voice"}, "confirm": {"status": "running", "mode": "replay"}}))
    for key in ("uat", "confirm"):
        sim_jobs.run_stopped(agent_id, 2, key, jobs.INTERRUPTED)
    record = record_of(lab, agent_id)
    assert (record["uat"]["error"], record["confirm"]["error"]) == (jobs.INTERRUPTED, loop_jobs.JOB_INTERRUPTED)


def test_check_calls_end_when_the_model_was_taken_away(lab, agent, monkeypatch):  # noqa: F811
    """Between the press and the job someone removed the key: the run says so and does not stay "running"."""
    from app.services import sim_jobs
    from app.services.errors import Invalid

    def gone(db, project):
        raise Invalid("No model")

    _, agent_id = agent
    lab.sql("UPDATE agents SET provider = 'other'")
    monkeypatch.setattr(sim_jobs, "session_scope", sessionmaker(lab.engine, autoflush=False).begin)
    monkeypatch.setattr(sim_jobs, "_replay_llm", gone)
    asyncio.run(sim_jobs.run_confirm(agent_id, 2, 3))
    block = record_of(lab, agent_id)["confirm"]
    assert (block["status"], block["error"]) == ("failed", "No model")
