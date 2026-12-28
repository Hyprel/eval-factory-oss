# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""What the workers do is on the Logs and Traces pages: under the project and the agent it is about, and with its source."""
import json
import logging
import secrets

import pytest
from app import activity, insights, tasks, telemetry
from app.db import session_scope
from app.eval import judge
from app.main import app
from app.models import Activity, Agent, AlertRule, ApiKey, CallLog, DeletedConversation, EvalRun, Metric, Project, SimRun, Source, Span, Suite, SuiteRun, utcnow
from app.providers import llm
from app.security import hash_token, new_token
from app.services import alerts, backfill, conversations, deletion, jobs, loop_jobs, pull, recording, releases, rescore, scores, scoring, sim_jobs
from app.test_suites import runner as test_runner
from background import idle, worker  # noqa: F401
from fastapi.testclient import TestClient
from model_server import judged
from opentelemetry import trace
from sqlalchemy import select

LOG = logging.getLogger("app.test_worker_activity")


@pytest.fixture(scope="module")
def client():
    telemetry.setup()
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def project(client):
    key = new_token("cb_")
    with session_scope() as db:
        made = Project(name=secrets.token_hex(4), settings={})
        db.add(made)
        db.flush()
        db.add(ApiKey(project_id=made.id, name="k", prefix=key[:7], key_hash=hash_token(key), scope="admin"))
        client.headers["X-API-Key"] = key
        return made.id


def add(row) -> int:
    with session_scope() as db:
        db.add(row)
        db.flush()
        return row.id


def seen(project_id: int):
    """The project's rows for jobs and for logged warnings, and its stored spans."""
    trace.get_tracer_provider().force_flush()
    for handler in logging.getLogger("app").handlers:
        if isinstance(handler, activity.DBHandler):
            handler.queue.join()
    with session_scope() as db:
        rows = db.scalars(select(Activity).where(Activity.project_id == project_id).order_by(Activity.id)).all()
        spans = db.scalars(select(Span).where(Span.project_id == project_id).order_by(Span.id)).all()
        db.expunge_all()
        return [r for r in rows if r.kind == "job"], [r for r in rows if r.kind == "log"], spans


def call_a_model() -> None:
    with telemetry.generation("test", "mock", "mock", []) as span:
        telemetry.generation_output(span, "ok")


def test_scoring_an_upload_is_seen(client, project, monkeypatch):
    async def verdict(cfg, messages, tools=None, **kwargs):
        call_a_model()
        return judged()

    monkeypatch.setattr(judge, "chat_turn", verdict)
    monkeypatch.setattr("app.stack.judge_llm", lambda db, project, override=None: llm.LLMConfig("mock", "mock"))
    add(Metric(project_id=project, name="Helped", slug="helped", prompt="Was the caller helped?"))
    answer = client.post("/api/v1/calls/add", data={"transcript": "Agent: Hi\nCaller: Hello", "external_id": secrets.token_hex(4), "evaluate": "true"})
    idle()
    job_rows, _, spans = seen(project)
    assert {"job: score conversation", "score conversation", "job: evaluate alerts"} <= {r.name for r in job_rows}
    assert {s.source for s in spans} == {"eval"} and {s.source_call_id for s in spans} == {answer.json()["id"]}
    assert "LLM" in {s.kind for s in spans}


def test_every_way_in_reaches_insights_once(client, project, monkeypatch):
    """Insights is told by the scoring job alone, whatever route a conversation came through; a repeat is not a new one."""
    told = []

    async def note(call_id):
        told.append(call_id)

    monkeypatch.setattr(insights.cfg, "live", True)
    monkeypatch.setattr(insights, "_on_conversation", note)
    add(Agent(project_id=project, name="Ravi", provider="bolna", provider_config={"agent_id": "b-1", "webhook_token": f"hook-{project}"}))
    said = [{"role": "agent", "content": "Hello.", "start_time": 0.0, "end_time": 1.0}, {"role": "caller", "content": "My balance please.", "start_time": 2.0, "end_time": 3.0}]
    vapi = {"message": {"type": "end-of-call-report", "call": {"id": f"v-{project}"}, "artifact": {"messages": [
        {"role": "bot", "message": "Hello.", "secondsFromStart": 0}, {"role": "user", "message": "My balance please.", "secondsFromStart": 2}]}}}
    for _ in range(2):
        for path, body in (("/api/v1/hooks/bolna/" + f"hook-{project}", {"json": {"id": f"b-{project}", "status": "completed", "agent_id": "b-1", "transcript": "assistant: Hello.\nuser: My balance please."}}),
                           ("/api/v1/calls/add", {"data": {"transcript": json.dumps(said), "external_id": f"a-{project}"}}),
                           ("/observability/v1/vapi/observe", {"json": vapi})):
            answer = client.post(path, **body)
            assert answer.status_code in (200, 201), answer.text
        idle()
    with session_scope() as db:
        assert sorted(told) == sorted(db.scalars(select(CallLog.id).where(CallLog.project_id == project))) and len(told) == 3


# Of each task: the function that does its work, and the source its model calls are listed under.
WORK = {
    "score_conversation": (scoring, "run", "eval"), "fetch_recording": (recording, "fetch", "eval"), "transcribe": (recording, "transcribe", "eval"),
    "finish_elevenlabs": (recording, "finish_elevenlabs", "eval"), "bulk_rescore": (rescore, "step", "eval"),
    "restate_metric": (scores, "restate_metric", "eval"),
    "copy_results": (backfill, "step", "platform"), "settle_move": (conversations, "settle_move", "platform"),
    "evaluate_alerts": (alerts, "evaluate", "platform"), "deliver_alert": (alerts, "deliver", "platform"),
    "loop_job": (loop_jobs, "run_step", "loop"), "publish_version": (releases, "run", "loop"),
    "run_simulation": (sim_jobs, "run_sim", "simulate"), "run_uat": (sim_jobs, "_run_uat", "simulate"), "run_confirm": (sim_jobs, "run_confirm", "simulate"),
    "pull_source": (pull, "pull_source", "platform"),
    "run_test_suite": (test_runner, "run", "simulate"),
    "purge_conversation": (deletion, "purge_conversation", "platform"),
}
NOT_A_PROJECTS = {"erase_deleted"}


def test_every_job_is_listed_here():
    registered = {name for name in tasks.app.tasks if name in jobs.JOBS and not jobs.JOBS[name].cron}
    assert registered == set(WORK) | NOT_A_PROJECTS


@pytest.mark.parametrize("task", WORK)
def test_a_job_is_seen_under_its_project_agent_and_source(client, project, monkeypatch, task):
    module, function, source = WORK[task]

    def did():
        call_a_model()
        LOG.warning("said during %s", task)

    async def work(*args, **kwargs):
        did()

    monkeypatch.setattr(module, function, (lambda *args, **kwargs: did()) if task in ("evaluate_alerts", "pull_source", "restate_metric", "copy_results", "settle_move", "purge_conversation") else work)
    agent = add(Agent(project_id=project, name="Helpline", provider="vapi"))
    metric = add(Metric(project_id=project, name="Helped", slug="helped", prompt="?"))
    if task in ("score_conversation", "fetch_recording", "transcribe", "finish_elevenlabs", "settle_move"):
        args = {"call_id": add(CallLog(project_id=project, agent_id=agent, source="api", external_id=secrets.token_hex(4)))} | ({"evaluate": True} if task == "transcribe" else {})
    elif task == "deliver_alert":
        args = {"alert_id": add(AlertRule(project_id=project, agent_id=agent, name="Rule", metric_id=metric, threshold=0.9)), "fired_at": "2026-12-01T10:00:00+00:00"}
    elif task == "bulk_rescore":
        args = {"run_id": add(EvalRun(project_id=project, kind="rescore", status="running", engine_version="1", metric_versions={}, scope={})), "lock": f"metric:{metric}"}
    elif task == "restate_metric":
        args = {"metric_id": metric, "from_version": 1, "to_version": 2}
    elif task == "run_simulation":
        args = {"sim_id": add(SimRun(project_id=project, agent_id=agent, environment="production", purpose="manual", scenario="", script=[], variables={})), "lock": f"agent:{agent}"}
    elif task == "pull_source":
        args = {"source_id": add(Source(project_id=project, agent_id=agent, name="Lake", connector="test", cursor={})), "started_by": "schedule"}
    elif task in ("evaluate_alerts", "copy_results"):
        args = {"project_id": project}
    elif task == "purge_conversation":
        args = {"deleted_id": add(DeletedConversation(project_id=project, source="api", external_id_sha256="0" * 64, conversation_id=1, started_at=utcnow(), reason="user")),
                "lock": "conv:1"}
    elif task == "run_test_suite":
        suite = add(Suite(project_id=project, agent_id=agent, name="Booking"))
        args = {"suite_run_id": add(SuiteRun(project_id=project, suite_id=suite, agent_id=agent, execution_mode="prompt_simulation"))}
    else:
        args = {"agent_id": agent} | ({"step": "fix", "args": {}} if task == "loop_job" else {"number": 1}) | ({"count": 1} if task == "run_confirm" else {})
    with session_scope() as db:
        assert jobs.enqueue(db, task, **args)
    idle()
    (job,), (said,), spans = seen(project)
    assert job.name == ("job: loop fix" if task == "loop_job" else f"job: {task.replace('_', ' ')}") and job.llm_calls == 1
    assert said.message == f"said during {task}" and said.trace_id == job.trace_id
    assert {(s.kind, s.source) for s in spans} == {("AGENT", source), ("LLM", source)}
    about = None if task in ("evaluate_alerts", "bulk_rescore", "restate_metric", "copy_results", "purge_conversation") else agent
    assert job.agent_id == about and {s.agent_id for s in spans} == {about}
