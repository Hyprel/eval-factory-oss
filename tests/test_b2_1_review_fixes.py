# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Regressions found reviewing the ClickHouse spine: writes that stalled the server, survived a rollback, landed in the
wrong environment, were dropped, or never reached ClickHouse."""
from __future__ import annotations

import asyncio
import json
import secrets
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from background import worker  # noqa: F401
from app import analytics_store, netguard, recording_store, stack, voicesim
from app.config import settings
from app.db import engine, session_scope
from app.enums import CallStatus
from app.evalcore.schema import Conversation, Span, Turn
from app.main import app
from app.models import Agent, CallLog, SimRun
from app.models import Span as SpanRow
from app.private_hosts import BadSetting
from app.services import backfill, conversations, scoring, sim_jobs
from app.services import ingest as ingestion
from app.services import recording as recording_service
from app.services import scores as score_store
from conftest import sign_in
from fastapi.testclient import TestClient
from real_audio import mp3
from sqlalchemy import select, text

STARTED = datetime(2026, 5, 6, 9, 0, tzinfo=timezone.utc)


@pytest.fixture()
def client(monkeypatch):
    with TestClient(app) as c:
        sign_in(c, f"Review fixes {secrets.token_hex(4)}")
        c.pid = c.get("/api/v1/auth/me").json()["project"]["id"]
        monkeypatch.setattr(scoring, "_spawn_eval", lambda call_id: None)
        monkeypatch.setattr(recording_service, "_spawn_recording_fetch", lambda call_id: None)
        yield c


def agent(client, name: str, provider: str = "vapi", **fields) -> int:
    made = client.post("/api/v1/agents", json={"name": f"{name} {secrets.token_hex(3)}", "provider": provider, **fields})
    assert made.status_code in (200, 201), made.text
    return made.json()["id"]


def conversation(source: str, external_id: str, **fields) -> Conversation:
    steps = fields.pop("steps", [Turn(idx=1, role="user", content="Where is synthetic order 17?", start_ms=0, end_ms=900),
                                 Turn(idx=2, role="assistant", content="It shipped.", start_ms=1000, end_ms=1900)])
    return Conversation(source_type=source, external_id=external_id, steps=steps, started_at=STARTED, **fields)


def deliver(pid: int, conv: Conversation, via: str = "webhook") -> int:
    with session_scope() as db:
        result = ingestion.ingest_canonical(db, pid, conv, via=via, by=None, policy_version=None, evaluate=False)  # type: ignore[arg-type]
        assert result.call is not None, result.rejection
        return result.call.id


def stored(call_id: int) -> CallLog:
    with session_scope() as db:
        call = db.get_one(CallLog, call_id)
        db.expunge(call)
        return call


def summary(call_id: int):
    """The ClickHouse summary of the version Postgres points at, after a merge has had its chance."""
    analytics_store._command("OPTIMIZE TABLE conversations FINAL")
    return analytics_store.read_fact(conversations.ref_of(stored(call_id)))


def add(client, **data):
    files = data.pop("files", None)
    return client.post("/api/v1/calls/add", data={"evaluate": "false", **data}, files=files)


def test_two_uploads_for_one_conversation_do_not_stall_the_server(client, monkeypatch):
    external_id = f"busy-{secrets.token_hex(4)}"
    words = json.dumps([{"role": "user", "content": "hello"}, {"role": "agent", "content": "hi"}])
    assert add(client, external_id=external_id, transcript=words).status_code in (200, 201)
    put = recording_store.put

    async def slow_put(*args):
        await asyncio.sleep(0.6)
        return await put(*args)

    monkeypatch.setattr(recording_store, "put", slow_put)
    with ThreadPoolExecutor(3) as pool:
        began = time.monotonic()
        uploads = [pool.submit(add, client, external_id=external_id, transcript=words, files={"file": ("a.mp3", mp3(), "audio/mpeg")})
                   for _ in range(2)]
        time.sleep(0.2)
        health = pool.submit(client.get, "/api/health")
        assert health.result(timeout=2).status_code in (200, 503)  # 503: no sign-in service here; it answered
        answers = [u.result(timeout=15) for u in uploads]
    assert [a.status_code for a in answers] in ([200, 200], [201, 201]), [a.text for a in answers]
    assert time.monotonic() - began < 4  # neither waited out the lock timeout


def test_a_summary_change_that_does_not_commit_leaves_the_committed_one(client):
    first = conversation("vapi", "roll-1", metadata={"plan": "free"}, end_reason="hangup", agent_version="v1")
    call_id = deliver(client.pid, first)
    with session_scope() as db:
        changed = first.model_copy(update={"metadata": {"plan": "paid"}, "end_reason": "transfer", "agent_version": "v2"})
        ingestion.ingest_canonical(db, client.pid, changed, via="webhook", by=None, policy_version=None, evaluate=False)
        db.rollback()
    fact = summary(call_id)
    assert fact is not None
    assert (fact.metadata, fact.end_reason, fact.agent_version) == ({"plan": "free"}, "hangup", "v1")


def otlp(session: str, span_id: str, tokens: int) -> dict:
    values = {"session.id": session, "openinference.span.kind": "LLM", "llm.token_count.prompt": tokens}
    attrs = [{"key": k, "value": {"intValue": str(v)} if isinstance(v, int) else {"stringValue": v}} for k, v in values.items()]
    span = {"traceId": "c" * 32, "spanId": span_id, "name": "llm", "kind": 1, "startTimeUnixNano": "1778000000000000000",
            "endTimeUnixNano": "1778000001000000000", "attributes": attrs}
    return {"resourceSpans": [{"resource": {"attributes": []}, "scopeSpans": [{"spans": [span]}]}]}


def test_trace_tokens_that_do_not_commit_leave_the_committed_summary(client, monkeypatch):
    key = client.post("/api/v1/api-keys", json={"name": "traces", "scope": "admin"}).json()["key"]
    session = f"otel-{secrets.token_hex(4)}"
    headers = {"X-API-Key": key}
    assert client.post("/v1/traces", json=otlp(session, "1" * 16, 10), headers=headers).status_code == 200
    with session_scope() as db:
        call_id = db.scalars(select(CallLog.id).where(CallLog.project_id == client.pid, CallLog.external_id == session)).one()
    assert summary(call_id).tokens_in == 10  # type: ignore[union-attr]
    write_fact = conversations.write_fact

    def written_then_lost(*args, **kwargs):
        write_fact(*args, **kwargs)
        raise RuntimeError("the commit never happens")

    monkeypatch.setattr(conversations, "write_fact", written_then_lost)
    with pytest.raises(RuntimeError):
        client.post("/v1/traces", json=otlp(session, "2" * 16, 25), headers=headers)
    assert summary(call_id).tokens_in == 10  # type: ignore[union-attr]


def test_a_change_of_only_the_summary_keeps_results_current(client):
    first = conversation("vapi", "carry-1", metadata={"plan": "free"})
    call_id = deliver(client.pid, first)
    with session_scope() as db:
        call = db.get_one(CallLog, call_id)
        run_id = score_store.manual_run(db, client.pid)
        score_store.publish_results(db, call, [{"metric_id": 7, "status": "ok", "passed": True, "metric_version": 1}], run_id)
    before = stored(call_id).content_version
    deliver(client.pid, first.model_copy(update={"agent_version": "v9"}))
    after = stored(call_id)
    assert after.content_version != before
    (score,) = analytics_store.read_scores([conversations.ref_of(after)])[call_id]
    assert score.content_version == after.content_version
    deliver(client.pid, first.model_copy(update={"agent_version": "v9"}))  # the same again writes nothing
    assert stored(call_id).content_version == after.content_version


@pytest.mark.parametrize("environment, purpose, expected", [("uat", "uat", "uat"), ("production", "confirm", "simulation")])
def test_placed_test_calls_are_never_production_in_clickhouse(client, monkeypatch, environment, purpose, expected):
    agent_id = agent(client, "Voice", "elevenlabs", description="x")
    with session_scope() as db:
        db.get_one(Agent, agent_id).provider_config = {"agent_id": "prod_agent", "uat": {"agent_id": "uat_agent"}}
        sim = SimRun(project_id=client.pid, agent_id=agent_id, environment=environment, purpose=purpose, script=["Refund?"], variables={})  # scripted: no model needed
        db.add(sim)
        db.flush()
        sim_id = sim.id

    async def place_call(*_a, **_k):
        return {"conversation_id": f"conv_{secrets.token_hex(4)}"}

    async def wait_for_conversation(_c, conversation_id, _log=None):
        return {"conversation_id": conversation_id, "agent_id": "prod_agent", "status": "done", "metadata": {"call_duration_secs": 5},
                "transcript": [{"role": "agent", "message": "Hello.", "time_in_call_secs": 0},
                               {"role": "user", "message": "Refund?", "time_in_call_secs": 2}]}

    async def nothing(*_a, **_k):
        return None

    monkeypatch.setattr(voicesim, "place_call", place_call)
    monkeypatch.setattr(voicesim, "wait_for_conversation", wait_for_conversation)
    monkeypatch.setattr(recording_service, "_fetch_recording", nothing)
    monkeypatch.setattr(scoring, "_score_and_alert", nothing)
    monkeypatch.setattr(stack, "require_secret", lambda *_a, **_k: SimpleNamespace(value="k"))
    call_id = asyncio.run(sim_jobs.run_sim(sim_id))
    assert call_id is not None
    assert stored(call_id).environment == expected
    assert summary(call_id).environment == expected  # type: ignore[union-attr]


def test_a_bolna_call_is_kept_when_another_agents_trace_has_its_id(client):
    other = agent(client, "Other")
    bolna = agent(client, "Bolna", "bolna", provider_config={"agent_id": "bolna-agent-1"})
    token = client.get(f"/api/v1/agents/{bolna}/webhook").json()["token"]
    external_id = f"exec-{secrets.token_hex(4)}"
    trace = Span(trace_id="d" * 32, span_id="e" * 16, started_at=STARTED)
    otel = deliver(client.pid, conversation("otel", external_id, steps=[trace], agent_id=other), via="otel")

    answer = client.post(f"/api/v1/hooks/bolna/{token}", json={"id": external_id, "agent_id": "bolna-agent-1", "status": "completed",
                                                              "transcript": "assistant: Hello\nuser: My order?"})
    assert answer.status_code == 200 and answer.json()["stored"] is True, answer.text
    assert answer.json()["id"] != otel
    assert (stored(otel).source, stored(otel).agent_id) == ("otel", other)
    assert (stored(answer.json()["id"]).source, stored(answer.json()["id"]).agent_id) == ("bolna", bolna)


@pytest.mark.parametrize("fields", [{"duration_s": "5000000"}, {"started_at": "1950-01-01T00:00:00Z"}, {"started_at": "2150-01-01T00:00:00Z"}],
                         ids=["duration", "1950", "2150"])
def test_a_time_clickhouse_cannot_hold_is_refused_as_invalid(client, fields):
    words = json.dumps([{"role": "user", "content": "hello"}])
    answer = add(client, external_id=f"far-{secrets.token_hex(4)}", transcript=words, **fields)
    assert answer.status_code == 422, answer.text


def test_the_backfill_cuts_an_impossible_time_and_copies_every_row(client):
    words = [{"role": "caller", "content": "hello", "start_time": 0.0, "end_time": 1.0}]
    with session_scope() as db:
        rows = [CallLog(project_id=client.pid, source="api", external_id=f"old-{i}-{secrets.token_hex(3)}", transcript=words, **fields)
                for i, fields in enumerate([{"duration_s": 5_000_000.0}, {"started_at": datetime(1950, 1, 1, tzinfo=timezone.utc)},
                                            {"started_at": datetime(2150, 1, 1, tzinfo=timezone.utc)}, {"duration_s": 3.0}])]
        db.add_all(rows)
        db.flush()
        ids = [r.id for r in rows]
    assert backfill.run(client.pid) == 4
    durations = [summary(i).duration_ms for i in ids]  # type: ignore[union-attr]
    assert durations == [2**32 - 1, 0, 0, 3000]
    assert summary(ids[1]).started_at.year == 1970 and summary(ids[2]).started_at.year == 2106  # type: ignore[union-attr]


def test_a_trace_only_fills_what_a_platform_left_empty(client):
    agent_id = agent(client, "Vapi agent")
    ended = STARTED + timedelta(seconds=30)
    platform = conversation("vapi", "merge-1", end_reason="hangup", customer_number="+15550001111", agent_version="v1",
                            metadata={"plan": "paid"}, latency={"p50": 1.0}, ended_at=ended, agent_id=agent_id)
    call_id = deliver(client.pid, platform)
    said = stored(call_id)
    trace = conversation("otel", "merge-1", end_reason="error", customer_number="+15559998888", agent_version="v2",
                         metadata={"plan": "free", "region": "eu"}, latency={"p50": 9.0},
                         steps=[Span(trace_id="f" * 32, span_id="a" * 16, started_at=STARTED)])
    for _ in range(2):  # the second delivery is a repeat from a source the conversation already has
        assert deliver(client.pid, trace, via="otel") == call_id
        call = stored(call_id)
        assert (call.ended_reason, call.customer_number, call.agent_version) == ("hangup", "+15550001111", "v1")
        assert (call.call_metadata["plan"], call.call_metadata["region"]) == ("paid", "eu")
        assert (call.latency, call.duration_s, call.source, call.transcript) == ({"p50": 1.0}, said.duration_s, "vapi", said.transcript)


def test_loading_the_demo_writes_its_results_to_clickhouse(client, monkeypatch):
    monkeypatch.setattr(settings, "env", "selfhost")  # where the demo is offered
    assert client.post("/api/v1/demo").status_code == 200
    with session_scope() as db:
        calls = list(db.scalars(select(CallLog).where(CallLog.project_id == client.pid)))
        kept = sum(s.metric_id is not None for s in score_store.rows(db, call_ids=[c.id for c in calls]))
        refs = [conversations.ref_of(c) for c in calls]
    assert kept and sum(len(found) for found in analytics_store.read_scores(refs).values()) == kept


def test_a_retried_scoring_asks_only_for_what_the_run_has_not_decided(client, monkeypatch):
    from app.eval import engine

    call_id = deliver(client.pid, conversation("api", "retry-1"), via="api")
    asked: list[int] = []
    score_one = engine.score_one

    decided: list[int] = []  # the one metric that gets a verdict; the rest error, as with no model

    async def one_verdict(metric, data, llm, err=""):
        asked.append(metric["id"])
        result = await score_one(metric, data, None, "no model here")
        if not decided:
            decided.append(metric["id"])
        return {**result, "status": "ok", "passed": True, "value": True} if metric["id"] == decided[0] else {**result, "status": "error"}

    monkeypatch.setattr(engine, "score_one", one_verdict)
    asyncio.run(engine.evaluate_call(call_id))
    first = list(asked)  # the judged ones: code metrics go to the sandbox together, not through score_one
    assert len(first) > 1
    with session_scope() as db:
        scored = {s.metric_id for s in score_store.rows(db, call_ids=[call_id])}
    assert set(first) < scored
    with session_scope() as db:
        db.get_one(CallLog, call_id).status = CallStatus.FAILED  # as a scoring that stopped half way leaves it
    asked.clear()
    asyncio.run(engine.evaluate_call(call_id))
    assert sorted(asked) == sorted(set(first) - set(decided))  # the errored ones are asked again
    with session_scope() as db:
        assert {s.metric_id for s in score_store.rows(db, call_ids=[call_id])} == scored  # none is lost


CHANGES = {"metadata": {"plan": "paid"}, "dynamic_variables": {"balance": "20"}, "end_reason": "transfer"}
BEFORE = {"metadata": {"plan": "free"}, "dynamic_variables": {"balance": "10"}, "end_reason": "hangup"}


@pytest.mark.parametrize("field", list(CHANGES))
@pytest.mark.parametrize("stopped_by", ["restart", "exception"])
def test_a_retry_never_reuses_a_verdict_made_on_other_inputs(client, monkeypatch, field, stopped_by):
    """Scored, changed the same day, the new scoring stopped before its first verdict, retried: every metric is asked
    about the new inputs."""
    from app.eval import engine

    conv = conversation("api", f"stale-{field}-{stopped_by}", **{field: BEFORE[field]})
    call_id = deliver(client.pid, conv, via="api")
    asked: list[int] = []
    said = {"now": "old", "fails": False}
    score_one = engine.score_one

    async def verdict(metric, data, llm, err=""):
        if said["fails"]:
            raise RuntimeError("stopped")
        asked.append(metric["id"])
        result = await score_one(metric, data, None, "no model here")
        return {**result, "status": "ok", "passed": True, "value": True, "explanation": said["now"]}

    async def batch(rules, data):  # the code metrics go to the sandbox together, not through score_one
        if said["fails"]:
            raise RuntimeError("stopped")
        return {key: {"result": True, "explanation": said["now"]} for key in rules}

    monkeypatch.setattr(engine, "score_one", verdict)
    monkeypatch.setattr(engine, "run_batch", batch)
    asyncio.run(engine.evaluate_call(call_id))
    metrics = sorted(asked)
    assert metrics
    deliver(client.pid, conv.model_copy(update={field: CHANGES[field]}), via="api")

    if stopped_by == "exception":
        said["fails"] = True
        with pytest.raises(RuntimeError):
            asyncio.run(engine.evaluate_call(call_id))
    else:
        with session_scope() as db:
            db.get_one(CallLog, call_id).status = CallStatus.EVALUATING  # the server went down while it was scored

    asked.clear()
    said.update(now="new", fails=False)
    asyncio.run(scoring.run(call_id, again=True))  # what the next attempt of the job does
    assert sorted(asked) == metrics
    with session_scope() as db:
        assert {s.explanation for s in score_store.rows(db, call_ids=[call_id])} == {"new"}


def test_results_are_not_carried_to_a_version_with_other_inputs(client):
    first = conversation("vapi", "no-carry", metadata={"plan": "free"})
    call_id = deliver(client.pid, first)
    with session_scope() as db:
        run_id = score_store.manual_run(db, client.pid)
        score_store.publish_results(db, db.get_one(CallLog, call_id), [{"metric_id": 7, "status": "ok", "passed": True, "metric_version": 1}], run_id)
    before = stored(call_id).content_version
    deliver(client.pid, first.model_copy(update={"metadata": {"plan": "paid"}}))
    after = stored(call_id)
    (score,) = analytics_store.read_scores([conversations.ref_of(after)])[call_id]
    assert (score.content_version, after.content_version != before) == (before, True)


def committed_spans(pid: int, call_id: int) -> set[str]:
    return {s.span_id for s in analytics_store.read_steps([conversations.ref_of(stored(call_id))])[call_id] if isinstance(s, Span)}


def lose_the_commit(monkeypatch, send):
    write_fact = conversations.write_fact

    def written_then_lost(*args, **kwargs):
        write_fact(*args, **kwargs)
        raise RuntimeError("the commit never happens")

    with monkeypatch.context() as patched:
        patched.setattr(conversations, "write_fact", written_then_lost)
        with pytest.raises(RuntimeError):
            send()


def test_spans_of_a_write_that_never_committed_are_not_counted(client, monkeypatch):
    key = client.post("/api/v1/api-keys", json={"name": "traces", "scope": "admin"}).json()["key"]
    session = f"count-{secrets.token_hex(4)}"

    def send(span_id: str, tokens: int):
        assert client.post("/v1/traces", json=otlp(session, span_id, tokens), headers={"X-API-Key": key}).status_code == 200

    send("1" * 16, 10)
    lose_the_commit(monkeypatch, lambda: send("2" * 16, 1000))
    send("3" * 16, 5)
    with session_scope() as db:
        call_id = db.scalars(select(CallLog.id).where(CallLog.project_id == client.pid, CallLog.external_id == session)).one()
    assert summary(call_id).tokens_in == 15  # type: ignore[union-attr]


def test_a_move_that_does_not_commit_keeps_the_spans_where_they_were(client, monkeypatch):
    key = client.post("/api/v1/api-keys", json={"name": "traces", "scope": "admin"}).json()["key"]
    session = f"move-{secrets.token_hex(4)}"
    body = otlp(session, "4" * 16, 10)
    unnamed = json.loads(json.dumps(body))
    attrs = unnamed["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    attrs["attributes"] = [a for a in attrs["attributes"] if a["key"] != "session.id"]
    later = otlp(session, "5" * 16, 5)

    def send(payload):
        assert client.post("/v1/traces", json=payload, headers={"X-API-Key": key}).status_code == 200

    send(unnamed)  # no session id yet: filed under its trace id
    with session_scope() as db:
        first = db.scalars(select(CallLog.id).where(CallLog.project_id == client.pid, CallLog.external_id == "c" * 32)).one()
    lose_the_commit(monkeypatch, lambda: send(later))
    assert committed_spans(client.pid, first) == {"4" * 16}
    send(later)
    with session_scope() as db:
        moved = db.scalars(select(CallLog.id).where(CallLog.project_id == client.pid, CallLog.external_id == session)).one()
    assert committed_spans(client.pid, moved) == {"4" * 16, "5" * 16}


def test_a_row_held_too_long_says_try_again(client):
    external_id = f"held-{secrets.token_hex(4)}"
    words = json.dumps([{"role": "user", "content": "hello"}])
    assert add(client, external_id=external_id, transcript=words).status_code in (200, 201)
    with engine.connect() as other:
        other.execute(text("SELECT id FROM call_logs WHERE project_id = :p AND external_id = :e FOR UPDATE"), {"p": client.pid, "e": external_id})
        answer = add(client, external_id=external_id, transcript=words)
        other.rollback()
    assert answer.status_code == 503 and answer.headers.get("retry-after"), answer.text


def traces(*spans: tuple[str, str, str, str]) -> dict:
    """One OTLP batch of (trace id, span id, session, what was said)."""
    def one(trace: str, span_id: str, session: str, said: str) -> dict:
        values = {"session.id": session, "openinference.span.kind": "LLM", "input.value": said, "output.value": "ok"}
        return {"traceId": trace, "spanId": span_id, "name": "llm", "kind": 1, "startTimeUnixNano": "1778000000000000000",
                "endTimeUnixNano": "1778000001000000000", "attributes": [{"key": k, "value": {"stringValue": v}} for k, v in values.items()]}

    return {"resourceSpans": [{"resource": {"attributes": []}, "scopeSpans": [{"spans": [one(*s) for s in spans]}]}]}


def test_an_ingest_key_batch_that_touches_a_platform_call_is_not_dropped(client):
    platform, other = f"vapi-{secrets.token_hex(4)}", f"otel-{secrets.token_hex(4)}"
    call_id = deliver(client.pid, conversation("vapi", platform, recording_url="https://recordings.example/synthetic.mp3"))
    before = stored(call_id)
    said = [(s.role, s.content) for s in analytics_store.read_steps([conversations.ref_of(before)])[call_id] if isinstance(s, Turn) and s.role in ("agent", "caller")]
    key = client.post("/api/v1/api-keys", json={"name": "traces", "scope": "ingest"}).json()["key"]
    headers = {"X-API-Key": key, "cookie": ""}
    mine, theirs = secrets.token_hex(16), secrets.token_hex(16)

    r = client.post("/v1/traces", json=traces((mine, "1" * 16, platform, "first"), (theirs, "2" * 16, other, "unrelated")), headers=headers)
    assert r.status_code == 200, r.text
    with session_scope() as db:
        assert db.scalars(select(CallLog.id).where(CallLog.project_id == client.pid, CallLog.external_id == other)).one() != call_id

    # the exporter's next batch of the same trace resends a span, changed, beside a new one
    r = client.post("/v1/traces", json=traces((mine, "1" * 16, platform, "rewritten"), (mine, "3" * 16, platform, "second")), headers=headers)
    assert r.status_code == 200, r.text
    with session_scope() as db:
        rows = {row.span_id: row for row in db.scalars(select(SpanRow).where(SpanRow.project_id == client.pid, SpanRow.trace_id == mine))}
        assert {k: row.call_log_id for k, row in rows.items()} == {"1" * 16: call_id, "3" * 16: call_id}
        assert "first" in json.dumps(rows["1" * 16].attributes) and "rewritten" not in json.dumps(rows["1" * 16].attributes)
    assert {"1" * 16, "3" * 16} <= committed_spans(client.pid, call_id)
    after = stored(call_id)
    assert (after.source, after.agent_id, after.transcript, after.recording_url, after.call_metadata) == (
        "vapi", before.agent_id, before.transcript, before.recording_url, before.call_metadata)
    assert [(s.role, s.content) for s in analytics_store.read_steps([conversations.ref_of(after)])[call_id] if isinstance(s, Turn) and s.role in ("agent", "caller")] == said


def test_a_conversation_score_and_a_span_score_both_survive_a_merge(client):
    call_id = deliver(client.pid, conversation("vapi", f"span-score-{secrets.token_hex(4)}"))
    ref = conversations.ref_of(stored(call_id))
    whole = analytics_store.ScoreRecord(
        project_id=ref.project_id, conversation_id=ref.id, conversation_started_at=ref.started_at, metric_id=7, scoring_version=1,
        run_id=1, content_version=1, state="pass", has_rule=False, metric_slug="m", metric_name="M", metric_type="boolean",
        eval_type="code", engine_version="1", environment="production", channel="voice", source="vapi", created_at=STARTED)
    analytics_store.write_scores([whole, whole.model_copy(update={"target_span_id": "a" * 16})])
    analytics_store._command("OPTIMIZE TABLE eval_scores FINAL")
    assert sorted(s.target_span_id for s in analytics_store.read_scores([ref])[call_id]) == ["", "a" * 16]


def test_clickhouse_stays_closed_when_the_docker_range_is_allowed(monkeypatch):
    addresses = {"clickhouse": "172.18.0.6", "neighbour.example": "172.18.0.9"}

    def resolve(host, port, *a, **kw):
        ip = addresses.get(host, host)
        try:
            socket.inet_aton(ip)
        except OSError:
            raise socket.gaierror(8, "not known") from None
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))]

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    for name in ("http_proxy", "https_proxy", "no_proxy"):
        monkeypatch.setattr(settings, name, "")
    monkeypatch.setattr(settings, "allow_private_provider_urls", False)
    monkeypatch.setattr(settings, "allowed_private_hosts", "172.16.0.0/12")
    netguard._own_cache.clear()
    for url in ("http://clickhouse:8123/", "http://172.18.0.6:8123/"):
        with pytest.raises(netguard.UnsafeURL):
            netguard.check(url)
    assert netguard.check("http://neighbour.example:8123/").ips  # the range does work
    monkeypatch.setattr(settings, "allowed_private_hosts", "127.0.0.1:8123")  # nor on this machine's loopback
    netguard._own_cache.clear()
    with pytest.raises(BadSetting, match="own services"):
        netguard.check("http://127.0.0.1:8123/")
    netguard._own_cache.clear()
