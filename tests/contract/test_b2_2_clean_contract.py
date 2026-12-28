# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Contract §5.1, §5.7: the workers know no web framework, what used to run in the web process is gone, and work without a job
is found."""
import ast
import json
import re
import subprocess
import sys
import uuid
from datetime import timedelta

import pytest
from app.models import Agent, EvalRun, RawPayload, utcnow
from sqlalchemy.orm import sessionmaker
from test_b2_1_support import BACKEND, Proxy, otlp_json
from test_b2_2_support import TURNS, lab  # noqa: F401

LOADED = """
import importlib, pathlib, sys
from app.services import jobs
for name in ["app.worker", "app.tasks", *sorted(f"app.services.{p.stem}" for p in pathlib.Path("app/services").glob("*.py") if p.stem != "__init__")]:
    importlib.import_module(name)
print(sorted(m for m in sys.modules if m == "fastapi" or m.startswith("app.routers")))
"""


@pytest.mark.xfail(reason="features.py, intake_body.py, connectors/records.py, raw_payloads.py (deps.py), agent_traces.py and services/pull.py (routers/otel.py) are not B2-2's to change", strict=True)
def test_01_workers_and_services_load_no_web_framework(lab):  # noqa: F811
    ran = subprocess.run([sys.executable, "-c", LOADED], cwd=BACKEND, env=lab.env(), capture_output=True, text=True, timeout=120)
    assert ran.returncode == 0, ran.stderr[-2000:]
    assert ran.stdout.strip() == "[]"


def test_01_no_worker_or_service_imports_one_itself():
    app, found = BACKEND / "app", {}
    for file in (app / "worker.py", app / "tasks.py", *(app / "services").glob("*.py")):
        for node in ast.walk(ast.parse(file.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or "", *(a.name for a in node.names)] if isinstance(node, ast.ImportFrom) else []
            if web := [n for n in names if n.split(".")[0] in ("fastapi", "starlette", "routers", "deps")]:
                found[file.name] = web
    # B2-4's: a pulled trace is stored by the span writer, which lives in routers/otel.py (B2-3)
    assert found == {"pull.py": ["routers"]}


# Files of the live connectors (B2-3) and of nobody that still start work themselves, and the functions they call for it.
LEFT = {"routers/calls_intake.py", "elevenlabs_import.py", "services/ingest.py", "services/trace_scoring.py", "insights.py",
        "services/scoring.py", "services/recording.py"}
GONE = r"\b(_fail_in_flight|_prune_daily|_sweep_loop|resume_waiting|_spawn\w*|_bg|_pending|_rescoring|_progress|_job_tasks|fail_interrupted_\w+)\b|\brecover\(\)|\binflight\b"


def test_15_what_ran_in_the_web_process_is_gone():
    assert not (BACKEND / "app" / "inflight.py").exists()
    found = {p.relative_to(BACKEND / "app").as_posix() for p in (BACKEND / "app").rglob("*.py") if re.search(GONE, p.read_text())}
    assert found == LEFT  # a file that no longer does leaves the list


@pytest.mark.xfail(reason="the files in LEFT are not B2-2's to change", strict=True)
def test_15_nothing_is_left():
    assert not [p for p in (BACKEND / "app").rglob("*.py") if re.search(GONE, p.read_text())]


def test_conversations_that_waited_at_the_upgrade_are_taken_over(lab):  # noqa: F811
    """A release without a queue leaves them without a job; so does a crash between a commit and its job."""
    project = lab.project()
    lab.metric(project, "CHECK-A")
    old = {"created_at": utcnow() - timedelta(hours=1)}
    waiting, scoring = lab.conversation(project, **old), lab.conversation(project, status="evaluating", **old)
    stt, seed = lab.conversation(project, status="transcribing", transcript=[], **old), lab.conversation(project, source="seed", **old)
    synced = lab.conversation(project, source="elevenlabs", **old)
    young, empty = lab.conversation(project), lab.conversation(project, transcript=[], **old)
    queued = lab.conversation(project, **old)
    lab.defer("score_conversation", queue="nobody", lock=f"conv:{queued}", call_id=queued)
    lab.worker("slow")
    lab.worker("fast")
    for _ in range(2):  # one that looks as if it were being scored is taken at the second look
        job = lab.defer("sweep", queue="slow", lock="sweep")
        lab.until(lambda job=job: lab.job(job).status == "succeeded", what="the sweep")
    lab.until(lambda: {lab.call(c).status for c in (waiting, scoring, synced)} == {"completed"}, what="the conversations")
    assert (lab.call(stt).status, lab.call(seed).status, lab.call(empty).status) == ("failed", "stored", "stored")
    assert lab.call(young).status == "received" and lab.call(queued).status == "received"
    assert len(lab.calls("judge CHECK")) == 3


@pytest.mark.parametrize("task", ["bulk_rescore", "run_simulation", "run_uat", "run_confirm"])
def test_what_a_running_job_scores_itself_is_left_alone(lab, task):  # noqa: F811
    """Re-scores and test calls score conversations without a job for each: those must not be queued beside them."""
    project = lab.project()
    call = lab.conversation(project, status="evaluating", created_at=utcnow() - timedelta(hours=1))
    running = lab.defer(task, queue="nobody")
    lab.sql("UPDATE procrastinate_jobs SET status = 'doing' WHERE id = :i", i=running)
    lab.worker("slow")

    def looked(times):
        for _ in range(times):
            job = lab.defer("sweep", queue="slow", lock="sweep")
            lab.until(lambda job=job: lab.job(job).status == "succeeded", what="the sweep")
        return lab.one("SELECT count(*) FROM procrastinate_jobs WHERE task_name = 'score_conversation' AND (args->>'call_id')::int = :c", c=call)

    assert looked(3) == 0
    lab.sql("UPDATE procrastinate_jobs SET status = 'succeeded' WHERE id = :i", i=running)
    assert looked(2) == 1


def test_a_rescore_without_a_job_does_not_block_its_metric(lab):  # noqa: F811
    project = lab.project()
    metrics = [lab.metric(project, f"CHECK-{name}") for name in "ABC"]
    old = utcnow() - timedelta(hours=1)

    def run(metric, **fields):
        return lab.add(EvalRun(**{"project_id": project, "kind": "rescore", "status": "running", "engine_version": "1", "metric_versions": {}, "created_at": old,
                                  "scope": {"metric_id": metric, "call_ids": [1], "finished": [], "failed": 0}, "total": 1, **fields}))

    lost, waiting, young = run(metrics[0]), run(metrics[1]), run(metrics[2], created_at=utcnow())
    lab.defer("bulk_rescore", queue="nobody", run_id=waiting)
    lab.worker("slow")
    job = lab.defer("sweep", queue="slow", lock="sweep")
    lab.until(lambda: lab.job(job).status == "succeeded", what="the sweep")
    found = {r.id: r for r in lab.sql("SELECT id, status, error, finished_at FROM eval_runs")}
    assert found[lost].status == "failed" and "Interrupted" in found[lost].error and found[lost].finished_at
    assert found[waiting].status == found[young].status == "running"


def test_a_synced_conversation_is_scored_once_whoever_gets_to_it(lab, monkeypatch):  # noqa: F811
    """Sync still finishes conversations in the web process, a few at a time. One that waits its turn there is left alone for
    a while; one that a worker did get is not scored again when its turn comes."""
    import asyncio

    from app import elevenlabs_import
    from app.services import scoring

    monkeypatch.setattr(scoring, "session_scope", sessionmaker(lab.engine, autoflush=False, expire_on_commit=False).begin)
    project = lab.project()
    lab.metric(project, "CHECK-A")
    waits = lab.conversation(project, source="elevenlabs", created_at=utcnow() - timedelta(minutes=20))
    taken = lab.conversation(project, source="elevenlabs", created_at=utcnow() - timedelta(hours=1))
    monkeypatch.setattr(elevenlabs_import, "_in_flight", {waits, taken})
    lab.worker("slow")
    lab.worker("fast")
    job = lab.defer("sweep", queue="slow", lock="sweep")
    lab.until(lambda: lab.job(job).status == "succeeded", what="the sweep")
    lab.until(lambda: lab.call(taken).status == "completed", what="the one taken over")
    assert lab.call(waits).status == "received" and len(lab.calls("judge CHECK")) == 1
    for call in (taken, waits):  # what elevenlabs_import.complete does when their turn comes
        asyncio.run(scoring._score_and_alert(call))
    lab.until(lambda: lab.call(waits).status == "completed", what="the one that waited")
    lab.until(lab.quiet)
    assert len(lab.calls("judge CHECK")) == 2
    monkeypatch.setattr(elevenlabs_import, "_in_flight", set())
    asyncio.run(scoring._score_and_alert(taken))  # a later request, from anything else, is one of its own
    lab.until(lambda: len(lab.calls("judge CHECK")) == 3, what="the later request")


@pytest.fixture()
def bolna(lab):  # noqa: F811
    """A Bolna agent, and deliveries to its webhook that were saved but not stored: (project, agent, deliver(id), headers)."""
    project = lab.project()
    lab.metric(project, "CHECK-A")
    platform_agent = str(uuid.uuid4())
    agent = lab.add(Agent(project_id=project, name="Ravi", provider="bolna", provider_config={"agent_id": platform_agent, "webhook_token": "hook-token-1"}))

    def deliver(client, external_id: str) -> None:
        said = {"id": external_id, "status": "completed", "agent_id": platform_agent, "transcript": "assistant: Hello, how can I help?\nuser: My balance please."}
        answer = client.post("/api/v1/hooks/bolna/hook-token-1", json=said)
        assert answer.status_code in (200, 503), answer.text

    return project, agent, deliver, {"X-API-Key": lab.api_key(project)}


OLD_ENOUGH = "UPDATE raw_payloads SET status = 'received', received_at = now() - interval '6 minutes' WHERE status <> 'deleted'"


def replayed(lab) -> None:  # noqa: F811
    job = lab.defer("replay_unstored", queue="slow", lock="replay_unstored")
    lab.until(lambda: lab.job(job).status == "succeeded", what="the replay")


def test_what_arrived_while_clickhouse_was_down_is_stored_and_scored_once(lab, bolna):  # noqa: F811
    _, agent, deliver, _ = bolna
    store = Proxy(lab.ch_url)
    store.start()
    with lab.server(CLICKHOUSE_URL=store.url, CLICKHOUSE_TIMEOUT_S="1") as (client, _process):
        store.stop()
        deliver(client, "exec-1")
    assert not lab.sql("SELECT 1 FROM call_logs") and lab.sql("SELECT status FROM raw_payloads") == [("received",)]
    lab.sql(OLD_ENOUGH)
    lab.worker("slow")
    lab.worker("fast")
    replayed(lab)
    lab.until(lambda: lab.sql("SELECT external_id, agent_id, status FROM call_logs") == [("exec-1", agent, "completed")], what="the scoring")
    replayed(lab)
    lab.until(lab.quiet)
    assert lab.sql("SELECT status FROM raw_payloads") == [("stored",)] and len(lab.calls("judge CHECK")) == 1


def test_the_replay_leaves_pulled_conversations_to_the_next_pull(lab):  # noqa: F811
    """Its run did not end, so its cursor stayed and the source is read again: stored here as well, there would be two writers."""
    project = lab.project()
    lab.add(RawPayload(project_id=project, source="turn_pairs", format="canonical", refs=["pulled-1"], status="received", sha256="0" * 64))
    lab.sql(OLD_ENOUGH)
    lab.worker("slow")
    replayed(lab)
    assert lab.sql("SELECT status FROM raw_payloads") == [("received",)] and not lab.sql("SELECT 1 FROM call_logs")


def test_no_job_brings_a_deleted_conversation_back(lab, bolna):  # noqa: F811
    """Its original waits to be read again, and its own jobs wait or come late: all end quietly."""
    _, _, deliver, headers = bolna
    with lab.server() as (client, _process):
        deliver(client, "exec-1")
        assert client.post("/api/v1/calls/add", data={"transcript": json.dumps(TURNS), "external_id": "added-1"}, headers=headers).status_code == 200
        assert client.post("/v1/traces", content=otlp_json("session-1", "a" * 32), headers={**headers, "content-type": "application/json"}).status_code == 200
        ids = [r.id for r in lab.sql("SELECT id FROM call_logs ORDER BY id")]
        assert len(ids) == 3
        lab.sql("UPDATE raw_payloads SET refs = '{}'")  # so the deletion does not find them, as one that is just arriving
        for call in ids:
            assert client.delete(f"/api/v1/calls/{call}", headers=headers).status_code in (200, 204)
    assert lab.sql("SELECT count(*) FROM raw_payloads WHERE status <> 'deleted'")[0].count == 3
    lab.sql(OLD_ENOUGH)
    late = [lab.defer(task, lock=f"conv:{call}", call_id=call, **more) for call in ids
            for task, more in (("score_conversation", {}), ("fetch_recording", {}), ("transcribe", {"evaluate": True}), ("finish_elevenlabs", {}))]
    lab.worker("slow")
    lab.worker("fast")
    replayed(lab)
    lab.until(lambda: {lab.job(j).status for j in late} == {"succeeded"}, what="the late jobs")
    lab.until(lab.quiet)
    assert not lab.sql("SELECT 1 FROM call_logs") and not lab.calls("judge")
    assert not lab.sql("SELECT 1 FROM procrastinate_jobs WHERE status = 'failed'")


def test_the_nightly_clean_up_keeps_recent_jobs(lab):  # noqa: F811
    old = [lab.defer("evaluate_alerts", queue="done", project_id=i) for i in range(2)]
    for status, job in zip(("succeeded", "failed"), old):
        lab.sql("UPDATE procrastinate_jobs SET status = 'doing' WHERE id = :i", i=job)
        lab.sql("UPDATE procrastinate_jobs SET status = CAST(:s AS procrastinate_job_status) WHERE id = :i", s=status, i=job)
    lab.sql("UPDATE procrastinate_events SET at = now() - interval '10 days'")
    fresh = lab.defer("evaluate_alerts", queue="done", project_id=3)
    lab.worker("slow")
    job = lab.defer("retention", queue="slow")
    lab.until(lambda: lab.job(job).status == "succeeded", what="the clean-up")
    left = {r.id for r in lab.sql("SELECT id FROM procrastinate_jobs WHERE queue_name = 'done'")}
    assert left == {old[1], fresh}
