# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The connector registry and what intake does around it: refused payloads are kept for review, and what was never stored
is stored later."""
import asyncio
import json
import secrets
import threading
import time
from datetime import timedelta
from types import SimpleNamespace
from typing import Optional

import pytest
from app import raw_payloads, reparse, tasks
from app.connectors import registry
from app.connectors.base import ConnectorPlugin, SourceConfig
from app.db import session_scope
from app.main import app
from app.models import CallLog, ConversationSource, DeletedConversation, RawPayload, utcnow
from app.services import ingest as ingestion
from app.services import jobs, recording, scoring
from app.services.deletion import delete_conversation
from app.services.errors import AnalyticsUnavailable
from fastapi.testclient import TestClient
from sqlalchemy import select, text, update

from conftest import sign_in

NAMES = {"vapi_report", "vapi_call", "elevenlabs_event", "elevenlabs_conversation", "bolna_execution", "koreai_session", "sarvam_event",
         "sarvam_interaction", "observe", "calls_add", "otlp_traces_json", "otlp_traces_protobuf"}


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, f"Connectors {secrets.token_hex(3)}")
        c.pid = c.get("/api/v1/auth/me").json()["project"]["id"]
        yield c


def payloads(client):
    with session_scope() as db:
        return list(db.scalars(select(RawPayload).where(RawPayload.project_id == client.pid).order_by(RawPayload.id)))


def calls(client):
    with session_scope() as db:
        return list(db.scalars(select(CallLog).where(CallLog.project_id == client.pid)))


def test_the_registry_holds_every_format_and_only_traces_enrich():
    assert set(registry.PLUGINS) == NAMES
    assert all(isinstance(p, ConnectorPlugin) and p.name == name for name, p in registry.PLUGINS.items())
    assert {p.name for p in registry.PLUGINS.values() if p.enriches_existing} == {"otlp_traces_json", "otlp_traces_protobuf"}


def test_an_empty_id_is_refused_by_every_plugin_but_calls_add():
    said = [{"role": "user", "content": "hi"}]
    config = SourceConfig(options={"generated_id": "call-1"})
    observed = registry.PLUGINS["observe"].parse(json.dumps({"transcript_json": said}).encode(), config)
    added = registry.PLUGINS["calls_add"].parse(json.dumps({"transcript": said}).encode(), config)
    assert [r.reason_code for r in observed.report.rejected] == ["missing_external_id"]
    assert added.conversations[0].external_id == "call-1"


@pytest.mark.parametrize("path", ["add", "observe"])
def test_an_unknown_speaker_is_refused_and_kept_without_its_words(client, path):
    text = "Client: my secret is 4111\nAdvisor: noted"
    if path == "add":
        r = client.post("/api/v1/calls/add", data={"transcript": text, "external_id": "u1"})
    else:
        r = client.post("/observability/v1/observe/", json={"call_id": "u1", "transcript_json": [{"role": "Client", "content": "my secret is 4111"}]})
    assert (r.status_code, r.json()["reason_code"]) == (422, "unknown_role"), r.text
    (row,) = payloads(client)
    assert row.status == "failed" and row.note.startswith("unknown_role: ") and "secret" not in row.note + r.text
    assert calls(client) == []


def test_analytics_down_keeps_the_payload_and_replay_stores_it_once(client, monkeypatch):
    def down(*args, **kwargs):
        raise AnalyticsUnavailable("down")

    with monkeypatch.context() as m:
        m.setattr("app.analytics_store.write_steps", down)
        r = client.post("/api/v1/calls/add", data={"transcript": "agent: Hi\nuser: Hello", "external_id": "later"})
    assert (r.status_code, r.headers["retry-after"]) == (503, "5")
    assert [p.status for p in payloads(client)] == ["received"] and calls(client) == []
    with session_scope() as db:
        assert ingestion.replay_unstored(db)["replayed"] == 0  # too new: the sender may send it again
        db.execute(update(RawPayload).where(RawPayload.project_id == client.pid).values(received_at=utcnow() - timedelta(minutes=6)))
    with session_scope() as db:
        counts = ingestion.replay_unstored(db)
    assert counts["stored"] >= 1 and [c.external_id for c in calls(client)] == ["later"]
    assert [p.status for p in payloads(client)] == ["stored"]
    with session_scope() as db:
        assert ingestion.replay_unstored(db)["stored"] == 0
    assert len(calls(client)) == 1


def test_replay_gives_up_after_a_day(client):
    client.post("/api/v1/calls/add", data={"transcript": "agent: Hi", "external_id": "old", "evaluate": "false"})
    with session_scope() as db:
        db.execute(update(RawPayload).where(RawPayload.project_id == client.pid).values(status="received", received_at=utcnow() - timedelta(hours=25)))
    with session_scope() as db:
        assert ingestion.replay_unstored(db)["failed"] >= 1
    assert [p.status for p in payloads(client)] == ["failed"]


def test_a_trace_adds_its_tool_results_to_a_platform_conversation_without_touching_its_turns(client):
    report = {"message": {"type": "end-of-call-report", "call": {"id": "both"},
                          "artifact": {"messages": [{"role": "user", "message": "Balance?", "secondsFromStart": 0, "duration": 1000},
                                                    {"role": "bot", "message": "It is ten.", "secondsFromStart": 3, "duration": 1000}]}}}
    key = client.post("/api/v1/api-keys", json={"name": "k"}).json()["key"]
    assert client.post("/observability/v1/vapi/observe/", json=report, headers={"X-API-Key": key}).status_code == 201
    tool = {"traceId": "ab" * 16, "spanId": "01" * 8, "name": "lookup", "startTimeUnixNano": "1700000001000000000",
            "endTimeUnixNano": "1700000002000000000",
            "attributes": [{"key": k, "value": {"stringValue": v}} for k, v in (
                ("session.id", "both"), ("openinference.span.kind", "TOOL"), ("tool.name", "lookup"), ("output.value", "ten"))]}
    body = {"resourceSpans": [{"scopeSpans": [{"spans": [tool]}]}]}
    assert client.post("/v1/traces", json=body, headers={"X-API-Key": key}).status_code == 200
    (call,) = calls(client)
    assert call.source == "vapi"
    assert [t["content"] for t in call.transcript if t["role"] in ("caller", "agent")] == ["Balance?", "It is ten."]
    assert [t["role"] for t in call.transcript if t["role"].startswith("tool")] == ["tool_call", "tool_result"]


def test_a_hook_redelivering_a_deleted_conversation_is_answered_200_and_stores_nothing(client):
    report = {"message": {"type": "end-of-call-report", "call": {"id": "gone"}, "artifact": {"messages": [{"role": "user", "message": "Hi"}]}}}
    key = client.post("/api/v1/api-keys", json={"name": "k"}).json()["key"]
    first = client.post("/observability/v1/vapi/observe/", json=report, headers={"X-API-Key": key})
    assert first.status_code == 201
    assert client.delete(f"/api/v1/calls/{first.json()['id']}").status_code == 200
    again = client.post("/observability/v1/vapi/observe/", json=report, headers={"X-API-Key": key})
    assert (again.status_code, again.json()) == (200, {"ignored": "deleted"}), again.text
    assert calls(client) == []


@pytest.mark.parametrize(("reason", "marked"), [("user", ["api", "otel"]), ("merged", [])])
def test_a_deletion_marks_every_source_but_a_merge_marks_none(client, reason, marked):
    made = client.post("/api/v1/calls/add", data={"transcript": "agent: Hi", "external_id": "two-ways", "evaluate": "false"}).json()["id"]
    with session_scope() as db:
        db.add(ConversationSource(conversation_id=made, source="otel"))
    with session_scope() as db:
        delete_conversation(db, made, reason=reason)
    with session_scope() as db:
        rows = db.scalars(select(DeletedConversation).where(DeletedConversation.project_id == client.pid)).all()
    assert sorted(r.source for r in rows) == marked


def two_waiting_payloads(client, monkeypatch):
    def down(*args, **kwargs):
        raise AnalyticsUnavailable("down")

    with monkeypatch.context() as m:
        m.setattr("app.analytics_store.write_steps", down)
        for external_id in ("one", "two"):
            client.post("/api/v1/calls/add", data={"transcript": "agent: Hi\nuser: Hello", "external_id": external_id})
    with session_scope() as db:
        db.execute(update(RawPayload).where(RawPayload.project_id == client.pid, RawPayload.status == "received")
                   .values(received_at=utcnow() - timedelta(minutes=6)))


def test_a_replay_cancelled_at_its_limit_takes_no_further_payload(client, monkeypatch):
    """A long backlog with ClickHouse silent must end the job, not the worker."""
    two_waiting_payloads(client, monkeypatch)
    tried, started, release = [], threading.Event(), threading.Event()

    def slow(db, row, *args):
        tried.append(row.id)
        started.set()
        release.wait(10)
        raise AnalyticsUnavailable("no answer")

    monkeypatch.setattr(reparse, "_process", slow)

    async def cancelled():
        job = asyncio.create_task(tasks.app.tasks["replay_unstored"].func(SimpleNamespace(should_abort=lambda: False)))
        assert await asyncio.to_thread(started.wait, 10)
        job.cancel()
        await asyncio.sleep(0.1)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await job

    asyncio.run(cancelled())
    assert len(tried) == 1


def new_words_waiting(client, monkeypatch) -> int:
    """A scored conversation, and a delivery with new words for it that was not stored."""
    made = client.post("/api/v1/calls/add", data={"transcript": "agent: Hi\nuser: Hello", "external_id": "again", "evaluate": "false"}).json()["id"]
    with session_scope() as db:
        db.execute(update(CallLog).where(CallLog.id == made).values(status="completed", success=True))

    def down(*args, **kwargs):
        raise AnalyticsUnavailable("down")

    with monkeypatch.context() as m:
        m.setattr("app.analytics_store.write_steps", down)
        client.post("/api/v1/calls/add", data={"transcript": "agent: Hi\nuser: Cancel my order", "external_id": "again"})
    with session_scope() as db:  # both, so that the one to replay stays the newer
        db.execute(update(RawPayload).where(RawPayload.project_id == client.pid).values(received_at=RawPayload.received_at - timedelta(minutes=6)))
    return made


def queued_for(call_id: int) -> list[tuple[str, dict]]:
    """(task, arguments) of the jobs that name this conversation, in the order their lock lets them run."""
    with session_scope() as db:
        rows = db.execute(text("SELECT task_name, args FROM procrastinate_jobs WHERE args->>'call_id' = :c ORDER BY id"), {"c": str(call_id)})
        return [(task, args) for task, args in rows]


def test_a_stopped_replay_still_queues_scoring_for_a_scored_conversation_with_new_words(client, monkeypatch):
    """Nothing else would: it keeps its status and its verdict, the payload is stored, and it is not marked stale."""
    made = new_words_waiting(client, monkeypatch)
    stop, process = threading.Event(), reparse._process

    def stopped_meanwhile(db, row, *args):
        if row.project_id == client.pid:  # others' payloads may wait in this database too
            stop.set()  # the limit passes while the payload is stored
        return process(db, row, *args)

    monkeypatch.setattr(reparse, "_process", stopped_meanwhile)
    with session_scope() as db:
        ingestion.replay_unstored(db, stop)
    [call] = calls(client)
    assert call.transcript[-1]["content"] == "Cancel my order"
    assert queued_for(made) == [("score_conversation", {"call_id": made})]


def test_a_replay_killed_after_it_stored_a_payload_has_its_scoring_queued(client, monkeypatch):
    two_waiting_payloads(client, monkeypatch)
    process, seen = reparse._process, []

    def killed_at_the_second(db, row, *args):
        if row.project_id == client.pid:  # others' payloads may wait in this database too
            if seen:
                raise KeyboardInterrupt
            seen.append(row.id)
        return process(db, row, *args)

    monkeypatch.setattr(reparse, "_process", killed_at_the_second)
    with pytest.raises(KeyboardInterrupt), session_scope() as db:
        ingestion.replay_unstored(db)
    [call] = calls(client)
    assert queued_for(call.id) == [("score_conversation", {"call_id": call.id})]


@pytest.mark.parametrize("waits", [False, True])
def test_a_replay_has_one_scoring_job_time_the_conversation_once_its_audio_is_here(client, monkeypatch, waits):
    """Also when a scoring waits already, which would otherwise score the new words without their times."""
    made = new_words_waiting(client, monkeypatch)
    monkeypatch.setattr(registry, "retimes", lambda _format: True)
    monkeypatch.setattr(recording, "_has_recording", lambda _call: True)
    if waits:
        with session_scope() as db:
            jobs.enqueue(db, "score_conversation", call_id=made)
    with session_scope() as db:
        ingestion.replay_unstored(db)
    scoring_job = ("score_conversation", {"call_id": made, "retime": "calls_add"})
    fetch = ("fetch_recording", {"call_id": made})
    assert queued_for(made) == ([scoring_job, fetch] if waits else [fetch, scoring_job])


def worker_takes(queueing_lock: str) -> Optional[int]:
    """What a worker's fetch does to the job that waits under this lock, in a transaction of its own: locked rows are passed
    over (procrastinate_fetch_job_v2: FOR UPDATE OF jobs SKIP LOCKED)."""
    with session_scope() as db:
        return db.scalar(text("""UPDATE procrastinate_jobs SET status = 'doing' WHERE id = (SELECT id FROM procrastinate_jobs
                                 WHERE queueing_lock = :q AND status = 'todo' FOR UPDATE SKIP LOCKED) RETURNING id"""), {"q": queueing_lock})


@pytest.mark.parametrize("retimes", [False, True])
@pytest.mark.parametrize("when", ["once the replay's own was refused", "just before the replay commits"])
def test_a_worker_that_wants_the_waiting_scoring_cannot_leave_the_new_words_without_one(client, monkeypatch, retimes, when):
    """Taken before the commit it reads the old words. So it is either passed over until then, or another one waits."""
    made = new_words_waiting(client, monkeypatch)
    monkeypatch.setattr(registry, "retimes", lambda _format: retimes)
    with session_scope() as db:
        jobs.enqueue(db, "score_conversation", call_id=made)
    enqueue, process, taken, stored = jobs.enqueue, reparse._process, [], []

    def processed(db, row, *args):  # others' payloads may wait in this database too: only this one's commit counts
        stored[:] = [row.project_id == client.pid]
        return process(db, row, *args)

    monkeypatch.setattr(reparse, "_process", processed)

    def refused_then_taken(db, task, **args):
        queued = enqueue(db, task, **args)
        if task == "score_conversation" and args["call_id"] == made and not queued and not taken:
            taken.append(worker_takes(f"score:{made}"))
        return queued

    try:
        with session_scope() as db:
            commit = db.commit
            if when.startswith("once"):
                monkeypatch.setattr(jobs, "enqueue", refused_then_taken)
            else:
                def taken_then_committed():
                    if stored == [True] and not taken:
                        taken.append(worker_takes(f"score:{made}"))
                    commit()

                monkeypatch.setattr(db, "commit", taken_then_committed)
            ingestion.replay_unstored(db)
        assert taken and (taken[0] is not None) == when.startswith("once")
        with session_scope() as db:
            waiting = list(db.scalars(text("SELECT args FROM procrastinate_jobs WHERE queueing_lock = :q AND status = 'todo'"), {"q": f"score:{made}"}))
        assert waiting == [{"call_id": made} | ({"retime": "calls_add"} if retimes else {})]
    finally:
        with session_scope() as db:
            db.execute(text("DELETE FROM procrastinate_jobs WHERE status = 'doing' AND queueing_lock = :q"), {"q": f"score:{made}"})


def test_the_scoring_job_times_first_and_scores_although_the_timing_does_not_answer(monkeypatch):
    done = []

    async def silent(format, call_id):
        done.append((format, call_id))
        await asyncio.sleep(20)

    async def run(call_id, *args, **kwargs):
        done.append("scored")

    assert any(registry.retimes(name) for name in registry.PLUGINS) and not registry.retimes("calls_add")
    monkeypatch.setattr(registry, "retime", silent)
    monkeypatch.setattr(scoring, "run", run)
    monkeypatch.setattr(tasks, "RETIME_S", 0.1)
    began = time.monotonic()
    context = SimpleNamespace(job=SimpleNamespace(attempts=0, id=1))
    asyncio.run(tasks.app.tasks["score_conversation"].func(context, call_id=7, retime="elevenlabs_sync"))
    assert done == [("elevenlabs_sync", 7), "scored"] and time.monotonic() - began < 15


def test_a_prune_told_to_stop_leaves_the_rest_for_the_next_night(client):
    client.post("/api/v1/calls/add", data={"transcript": "agent: Hi", "external_id": "kept", "evaluate": "false"})
    with session_scope() as db:
        db.execute(update(RawPayload).where(RawPayload.project_id == client.pid).values(received_at=utcnow() - timedelta(days=40)))
    stop = threading.Event()
    stop.set()
    assert raw_payloads.prune(30, stop) == 0 and len(payloads(client)) == 1
    assert raw_payloads.prune(30) >= 1 and payloads(client) == []
