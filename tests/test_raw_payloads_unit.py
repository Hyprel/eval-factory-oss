# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Saved provider payloads: redaction, the fields a parser does not read, saving that never fails a request, the rules of
re-parse, and the rule that every intake path saves the original first."""
import ast
import asyncio
import json
import re
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import pytest
from app.services import scoring
from app.services import trace_scoring
from app import raw_payloads, reparse, unread_fields
from app.db import engine, session_scope
from app.enums import ActivityKind, PayloadStatus
from app.integrations.vapi import call_to_record
from app.main import app
from app.models import Activity, Agent, CallLog, RawPayload
from app.connectors import records
from app.connectors.base import ConnectorPlugin, SourceConfig
from app.connectors.registry import PLUGINS
from app.raw_payloads import REMOVED, redact
from app.recording_store import LocalStore
from conftest import sign_in
from fastapi.testclient import TestClient
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from sqlalchemy import select
from sqlalchemy.exc import TimeoutError as PoolTimeout

JSON = "vapi_call"
BEARER = "Bearer abcdefghijklmnopqrstuvwx"


def removed(body: dict, format: str = JSON) -> dict:
    return json.loads(redact(json.dumps(body).encode(), format))


def test_secret_keys_lose_their_strings_and_numbers_stay():
    body = {"apiKey": "k1", "X-Auth-Token": "t1", "tokens": 7, "token": 9, "password": None, "name": "Asha",
            "request_headers": {"X-Custom": "abc", "n": 3}, "credentials": [{"user": "u", "key": "v"}], "nested": {"client_secret": "s", "max": 1}}
    assert removed(body) == {"apiKey": REMOVED, "X-Auth-Token": REMOVED, "tokens": 7, "token": 9, "password": None, "name": "Asha",
                             "request_headers": {"X-Custom": REMOVED, "n": 3}, "credentials": [{"user": REMOVED, "key": REMOVED}], "nested": {"client_secret": REMOVED, "max": 1}}


def test_secrets_inside_other_strings_go_and_recording_links_stay():
    link = "https://storage.example.com/rec.wav?X-Goog-Signature=abc123"
    tool_arguments = json.dumps({"api_key": "live-key-1", "city": "Pune"})
    body = {"a": f"sent {BEARER} today", "b": "key sk-abcdefghijklmnop1234", "c": "https://x.example/api/v1/hooks/bolna/AbCd_123-xyz", "d": tool_arguments, "recording": link}
    out = removed(body)
    assert out["a"] == f"sent Bearer {REMOVED} today"
    assert out["b"] == f"key {REMOVED}"
    assert out["c"] == f"https://x.example/api/v1/hooks/bolna/{REMOVED}"
    assert json.loads(out["d"]) == {"api_key": REMOVED, "city": "Pune"}
    assert out["recording"] == link


def test_secret_variables_named_headers_and_url_keys_go_and_look_alikes_stay():
    body = {"dynamic_variables": {"secret__crm": "eyJhbGciOi", "secretary": "Asha"}, "tool": '{"secret__crm": "eyJhbGciOi"}', "url": "https://x.example/a?api_key=abc123&city=Pune",
            "list": [{"name": "Authorization", "value": "Basic dXNlcg=="}, {"name": "city", "value": "Pune"}, {"key": "x", "name": "Authorization", "value": "Basic dXNlcg=="}]}
    assert removed(body) == {"dynamic_variables": {"secret__crm": REMOVED, "secretary": "Asha"}, "tool": json.dumps({"secret__crm": REMOVED}), "url": f"https://x.example/a?api_key={REMOVED}&city=Pune",
                             "list": [{"name": "Authorization", "value": REMOVED}, {"name": "city", "value": "Pune"}, {"key": "x", "name": "Authorization", "value": REMOVED}]}


def test_a_real_value_stays_when_a_parser_fix_adds_a_turn():
    call = {"role": "tool", "arguments": {"api_key": "live-key-1"}}
    hidden = {"role": "tool", "arguments": {"api_key": REMOVED}}
    added = {"role": "agent", "content": "Hi"}
    assert raw_payloads.keep_real([call], [added, hidden]) == [added, call]
    other = {"role": "tool", "arguments": {"api_key": "live-key-2"}}
    assert raw_payloads.keep_real([call, other], [added, {**hidden, "time": 3}, hidden]) == [added, {**call, "time": 3}, other]
    assert raw_payloads.keep_real([call], [hidden, hidden]) == [hidden, hidden]  # which one is it? never a guess
    crm, pay = {"name": "crm", "api_key": "KEY-A"}, {"name": "pay", "api_key": "KEY-B"}
    assert "KEY-A" not in str(raw_payloads.keep_real([crm, pay], [{**pay, "api_key": REMOVED}, {"name": "sms", "api_key": REMOVED}]))
    assert raw_payloads.keep_real([{**crm, "at": 1}], [{**crm, "at": 2, "api_key": REMOVED}]) == [{**crm, "at": 2}]


def test_a_body_with_nothing_to_remove_comes_back_byte_for_byte():
    for body in (b'{ "a" :  [1, 2.50, "x"] }\n', b"not json {at all", b"", b'"Bearer short"'):
        assert redact(body, JSON) == body


def test_a_body_that_is_not_json_gets_the_text_rules():
    assert redact(f"Authorization: {BEARER}\nraw".encode(), JSON) == f"Authorization: Bearer {REMOVED}\nraw".encode()


def test_otlp_header_attributes_and_protobuf_are_redacted():
    attributes = [{"key": "http.request.header.x-trace", "value": {"stringValue": "secret-thing"}}, {"key": "llm.model", "value": {"stringValue": "gpt"}},
                  {"key": "db.password", "value": {"kvlistValue": {"values": [{"key": "a", "value": {"stringValue": "b"}}]}}}]
    doc = {"resourceSpans": [{"scopeSpans": [{"spans": [{"traceId": "ab" * 16, "attributes": attributes}]}]}]}
    got = removed(doc, "otlp_traces_json")["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["attributes"]
    assert got[0]["value"] == {"stringValue": REMOVED}
    assert got[1]["value"] == {"stringValue": "gpt"}
    assert got[2]["value"]["kvlistValue"]["values"][0]["value"] == {"stringValue": REMOVED}

    request = ExportTraceServiceRequest()
    span = request.resource_spans.add().scope_spans.add().spans.add()
    span.trace_id, span.span_id = bytes([1] * 16), bytes([2] * 8)
    span.attributes.add(key="http.response.header.set-cookie", value={"string_value": "sid=1"})
    span.attributes.add(key="gen_ai.usage.input_tokens", value={"int_value": 12})
    saved = ExportTraceServiceRequest.FromString(redact(request.SerializeToString(), "otlp_traces_protobuf"))
    a = saved.resource_spans[0].scope_spans[0].spans[0].attributes
    assert a[0].value.string_value == REMOVED and a[1].value.int_value == 12
    assert redact(b"\xff\xff\xff", "otlp_traces_protobuf") is None
    assert raw_payloads.refs_in(request.SerializeToString(), "otlp_traces_protobuf") == ["01" * 16]


def test_unread_fields_are_named_by_path_and_values_stored_whole_count_as_read():
    execution = {"id": "e1", "status": "completed", "transcript": "assistant: hi", "extracted_data": {"deep": {"x": 1}},
                 "telephony_data": {"duration": 3, "new_leg": {"id": 9}}, "brand_new": True}
    assert unread_fields.unread("bolna_execution", execution) == ["brand_new", "telephony_data.new_leg"]
    conversation = {"conversation_id": "c1", "transcript": [{"role": "agent", "message": "hi", "time_in_call_secs": 0, "interrupted": False}, {"role": "user", "message": "yo"}]}
    assert unread_fields.unread("elevenlabs_conversation", conversation) == ["transcript[].interrupted"]


def test_a_new_field_is_logged_once_per_process_without_its_value(caplog, monkeypatch):
    monkeypatch.setattr(unread_fields, "_named", set())
    body = json.dumps({"id": "e1", "status": "completed", "brand_new": "SECRET-VALUE"}).encode()
    with caplog.at_level("WARNING", logger="app.unread_fields"):
        unread_fields.warn("bolna_execution", body)
        unread_fields.warn("bolna_execution", body)
    assert [r.getMessage() for r in caplog.records if "brand_new" in r.getMessage()] and len(caplog.records) == 1
    assert "SECRET-VALUE" not in caplog.text


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, f"Raw {secrets.token_hex(3)}")
        c.pid = c.get("/api/v1/auth/me").json()["project"]["id"]
        yield c


def save(pid: int, format: str, source: str, body: dict, status: PayloadStatus = PayloadStatus.FAILED, agent_id: int | None = None) -> int:
    async def go() -> int:
        async with raw_payloads.keep(pid, source, format, json.dumps(body).encode(), agent_id=agent_id) as original:
            original.status = status
        return original.id

    return asyncio.run(go())


def vapi_call(cid: str, number: str = "+919800000001", said: str = "Hello") -> dict:
    return {"id": cid, "status": "ended", "customer": {"number": number},
            "artifact": {"messages": [{"role": "bot", "message": said, "secondsFromStart": 0, "duration": 1000}, {"role": "user", "message": "Hi", "secondsFromStart": 2, "duration": 500}]}}


def call_of(pid: int, source: str, cid: str) -> CallLog:
    with session_scope() as db:
        return db.scalars(select(CallLog).where(CallLog.project_id == pid, CallLog.source == source, CallLog.external_id == cid)).one()


def make_agent(client, provider: str = "vapi", config: dict | None = None) -> int:
    return client.post("/api/v1/agents", json={"name": f"A{secrets.token_hex(3)}", "provider": provider, "description": "x", **({"provider_config": config} if config else {})}).json()["id"]


def saved_rows(pid: int) -> list[RawPayload]:
    with session_scope() as db:
        return list(db.scalars(select(RawPayload).where(RawPayload.project_id == pid).order_by(RawPayload.id)))


def test_routes_save_what_they_receive_and_say_how_it_ended(client, monkeypatch):
    monkeypatch.setattr(trace_scoring, "_schedule", lambda call_id: None)
    monkeypatch.setattr(scoring, "_spawn_eval", lambda call_id: None)
    key = client.post("/api/v1/api-keys", json={"name": "raw"}).json()["key"]
    hdr = {"X-API-Key": key, "Authorization": ""}
    report = {"message": {"type": "end-of-call-report", "call": {"id": "vapi-raw-1", "type": "webCall", "headers": {"x-secret": "abc"}},
                          "artifact": {"messages": [{"role": "bot", "message": "Hi", "secondsFromStart": 0, "duration": 500}]}}}
    assert client.post("/observability/v1/vapi/observe/", json={"message": {"type": "status-update"}}, headers=hdr).json() == {"ignored": "status-update"}
    assert client.post("/observability/v1/vapi/observe/", json=report, headers=hdr).status_code == 201
    assert client.post("/observability/v1/observe/", json={"transcript_type": "vapi", "transcript_json": [], "call_id": "obs-1"}, headers=hdr).status_code == 422
    span = {"traceId": "ab" * 16, "spanId": "cd" * 8, "name": "turn", "startTimeUnixNano": "1", "endTimeUnixNano": "2"}
    assert client.post("/v1/traces", json={"resourceSpans": [{"scopeSpans": [{"spans": [span]}]}]}, headers=hdr).status_code == 200
    got = [(r.source, r.format, r.status, r.refs) for r in saved_rows(client.pid)]
    assert got == [("vapi", "vapi_report", PayloadStatus.STORED, ["vapi-raw-1"]),
                   ("vapi", "observe", PayloadStatus.FAILED, ["obs-1"]),
                   ("otel", "otlp_traces_json", PayloadStatus.STORED, ["ab" * 16])]
    kept = json.loads(raw_payloads.load(saved_rows(client.pid)[0]))
    assert kept["message"]["call"]["headers"] == {"x-secret": REMOVED} and kept["message"]["call"]["id"] == "vapi-raw-1"


def test_a_store_that_fails_costs_the_request_nothing_and_alerts_once(client, monkeypatch):
    def broken(self, uri, data, timeout=0):
        raise OSError("disk full")

    monkeypatch.setattr(LocalStore, "write", broken)
    cid = f"v-{secrets.token_hex(3)}"
    rid = save(client.pid, JSON, "vapi", vapi_call(cid))
    with session_scope() as db:
        row = db.get(RawPayload, rid)
        alerts = db.scalars(select(Activity).where(Activity.project_id == client.pid, Activity.kind == ActivityKind.LOG, Activity.message.like("%could not save%"))).all()
        assert (row.uri, row.status) == ("", PayloadStatus.FAILED)
        assert len(alerts) == 1


def test_an_upload_that_timed_out_here_but_finished_is_still_deleted(client, monkeypatch):
    write, written = LocalStore.write, []

    def late(self, uri, data, timeout=0):
        write(self, uri, data)
        written.append(Path(uri))
        raise TimeoutError("timed out")

    monkeypatch.setattr(LocalStore, "write", late)
    body = vapi_call(f"v-{secrets.token_hex(3)}")
    rid = save(client.pid, JSON, "vapi", body)
    monkeypatch.setattr(LocalStore, "write", write)
    assert written[0].exists() and saved_rows(client.pid)[0].uri == ""
    raw_payloads.purge([rid])
    assert not written[0].exists() and saved_rows(client.pid) == []

    monkeypatch.setattr(LocalStore, "write", late)
    save(client.pid, JSON, "vapi", body)
    monkeypatch.setattr(LocalStore, "write", write)
    save(client.pid, JSON, "vapi", body)  # sent again: saved over the late copy
    (row,) = saved_rows(client.pid)
    assert json.loads(raw_payloads.load(row)) == body


def test_saving_does_not_wait_for_a_connection_of_the_busy_main_pool(client, monkeypatch):
    monkeypatch.setattr(engine.pool, "_max_overflow", 0)
    monkeypatch.setattr(engine.pool, "_timeout", 0.2)
    held = []
    try:
        with pytest.raises(PoolTimeout):
            while True:
                held.append(engine.connect())
        rid = save(client.pid, JSON, "vapi", vapi_call(f"v-{secrets.token_hex(3)}"))
    finally:
        for connection in held:
            connection.close()
    (row,) = saved_rows(client.pid)
    assert (row.id, row.status) == (rid, PayloadStatus.FAILED) and row.uri


def test_no_route_holds_a_connection_of_the_main_pool_while_it_saves(client, monkeypatch):
    """Held, a slow upload during steady traffic takes all of them and the whole app stands still."""
    from app.integrations.vapi import VapiClient
    from app import stack

    async def list_calls(self, assistant_id=None, limit=25):
        return [vapi_call(f"v-{secrets.token_hex(3)}") for _ in range(2)]

    monkeypatch.setattr(VapiClient, "list_calls", list_calls)
    monkeypatch.setattr(stack, "require_secret", lambda *_a, **_k: type("S", (), {"value": "k"})())
    monkeypatch.setattr(scoring, "_spawn_eval", lambda call_id: None)
    monkeypatch.setattr(trace_scoring, "_schedule", lambda call_id: None)
    write, held = LocalStore.write, []

    def watched(self, uri, data, timeout=0):
        until = time.monotonic() + 1
        while engine.pool.checkedout() and time.monotonic() < until:
            time.sleep(0.01)
        held.append(engine.pool.checkedout())
        write(self, uri, data)

    token = secrets.token_urlsafe(24)
    bolna = make_agent(client, "bolna", {"agent_id": "b", "webhook_token": token})
    with session_scope() as db:
        token = db.get(Agent, bolna).provider_config["webhook_token"]
    vapi = make_agent(client, "vapi", {"assistant_id": "3f1c2a9e-1b2c-4d5e-8f90-123456789abc"})
    hdr = {"X-API-Key": client.post("/api/v1/api-keys", json={"name": "raw"}).json()["key"], "Authorization": ""}
    span = {"traceId": "ab" * 16, "spanId": "cd" * 8, "name": "turn", "startTimeUnixNano": "1", "endTimeUnixNano": "2"}
    monkeypatch.setattr(LocalStore, "write", watched)
    answers = [
        client.post(f"/api/v1/hooks/bolna/{token}", json={"id": "e1", "agent_id": "b", "status": "in-progress"}),
        client.post("/observability/v1/observe/", json={"transcript_type": "vapi", "transcript_json": vapi_call("x")["artifact"]["messages"], "call_id": "o1", "agent": vapi}, headers=hdr),
        client.post("/observability/v1/vapi/observe/", json={"message": {"type": "end-of-call-report", "call": vapi_call("r1")}}, headers=hdr),
        client.post(f"/v1/traces?agent_id={vapi}", json={"resourceSpans": [{"scopeSpans": [{"spans": [span]}]}]}, headers=hdr),
        client.post("/api/v1/calls/sync", json={"agent_id": vapi, "evaluate": False}),
    ]
    assert [a.status_code for a in answers] == [200, 201, 201, 200, 200]
    assert held == [0] * 6


def test_a_payload_that_waited_too_long_for_a_thread_is_not_uploaded(client, monkeypatch):
    monkeypatch.setattr(raw_payloads, "QUEUE_S", -1.0)
    save(client.pid, JSON, "vapi", vapi_call(f"v-{secrets.token_hex(3)}"))
    (row,) = saved_rows(client.pid)
    assert (row.uri, row.status) == ("", PayloadStatus.FAILED)


def test_the_same_payload_again_during_an_outage_raises_no_alert(client, monkeypatch):
    body = vapi_call(f"v-{secrets.token_hex(3)}")
    save(client.pid, JSON, "vapi", body)
    monkeypatch.setattr(raw_payloads, "QUEUE_S", -1.0)
    monkeypatch.setattr(raw_payloads, "_alert", lambda *a: pytest.fail("the first copy is saved"))
    save(client.pid, JSON, "vapi", body)
    (row,) = saved_rows(client.pid)
    assert json.loads(raw_payloads.load(row)) == body


def test_slow_work_on_the_apps_other_threads_does_not_hold_up_an_answer(client):
    release = threading.Event()

    async def go() -> None:
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(1))
        busy = loop.run_in_executor(None, release.wait, 20)  # a recording upload that hangs
        try:
            async with asyncio.timeout(5):
                async with raw_payloads.keep(client.pid, "vapi", JSON, vapi_call("busy-1")) as original:
                    original.stored()
        finally:
            release.set()
            await busy

    asyncio.run(go())
    assert [r.status for r in saved_rows(client.pid)] == [PayloadStatus.STORED]


def test_reparse_writes_nothing_without_apply_and_stores_with_it(client):
    cid = f"v-{secrets.token_hex(3)}"
    rid = save(client.pid, JSON, "vapi", vapi_call(cid))
    assert reparse.run(project=client.pid) == {"read": 1, "stored": 1, "not_stored": 0, "failed": 0, "unavailable": 0}
    with session_scope() as db:
        assert db.scalars(select(CallLog).where(CallLog.project_id == client.pid)).first() is None
        assert db.get(RawPayload, rid).status == PayloadStatus.FAILED
    reparse.run(project=client.pid, apply=True)
    assert call_of(client.pid, "vapi", cid).status == "stored"
    with session_scope() as db:
        assert db.get(RawPayload, rid).status == PayloadStatus.STORED


def test_reparse_scores_only_with_score_and_awaits_it(client, monkeypatch):
    scored = []

    async def score(call_id):
        scored.append(call_id)

    monkeypatch.setattr(scoring, "_score_and_alert", score)
    save(client.pid, JSON, "vapi", vapi_call(f"v-{secrets.token_hex(3)}"))
    reparse.run(project=client.pid, apply=True)
    assert scored == []
    cid = f"v-{secrets.token_hex(3)}"
    save(client.pid, JSON, "vapi", vapi_call(cid))
    reparse.run(project=client.pid, apply=True, score=True, status="failed")
    assert scored == [call_of(client.pid, "vapi", cid).id]


def test_reparse_marks_a_payload_that_fails_again_and_goes_on(client):
    bad = save(client.pid, "koreai_session", "koreai", {"unexpected": 1}, PayloadStatus.RECEIVED)
    good = save(client.pid, JSON, "vapi", vapi_call(f"v-{secrets.token_hex(3)}"))
    counts = reparse.run(project=client.pid, apply=True)
    assert (counts["failed"], counts["stored"]) == (1, 1)
    with session_scope() as db:
        assert db.get(RawPayload, bad).status == PayloadStatus.FAILED and "session" in db.get(RawPayload, bad).note
        assert db.get(RawPayload, good).status == PayloadStatus.STORED


def test_reparse_never_makes_a_stored_conversation_worse(client):
    mine, other = make_agent(client), make_agent(client)
    cid = f"v-{secrets.token_hex(3)}"
    save(client.pid, JSON, "vapi", vapi_call(cid), agent_id=mine)
    reparse.run(project=client.pid, apply=True)
    with session_scope() as db:
        db.get(CallLog, call_of(client.pid, "vapi", cid).id).agent_id = other
    save(client.pid, JSON, "vapi", vapi_call(cid, number=REMOVED, said="Hello again"), agent_id=mine)
    reparse.run(project=client.pid, apply=True)
    call = call_of(client.pid, "vapi", cid)
    assert call.agent_id == other
    assert call.customer_number == "+919800000001"
    assert call.transcript[0]["content"] == "Hello again"


def test_reparse_keeps_the_prompt_a_call_ran_on_when_the_saved_copy_lost_a_secret(client):
    body = vapi_call(f"v-{secrets.token_hex(3)}")
    prompt = f"Send {BEARER} with every request."
    body["artifact"]["messages"].insert(0, {"role": "system", "message": prompt})
    save(client.pid, JSON, "vapi", body)
    reparse.run(project=client.pid, apply=True)
    call_id = call_of(client.pid, "vapi", body["id"]).id
    with session_scope() as db:
        assert REMOVED in db.get(CallLog, call_id).agent_snapshot["system_prompt"]
        db.get(CallLog, call_id).agent_snapshot = {"system_prompt": prompt}
    reparse.run(project=client.pid, apply=True)
    with session_scope() as db:
        assert db.get(CallLog, call_id).agent_snapshot == {"system_prompt": prompt}


def test_a_nul_in_an_id_or_an_error_does_not_cost_the_original(client):
    async def go() -> None:
        async with raw_payloads.keep(client.pid, "vapi", JSON, {"id": "v-\x001"}):
            raise ValueError("bad \x00 byte")

    with pytest.raises(ValueError):
        asyncio.run(go())
    (row,) = saved_rows(client.pid)
    assert (row.refs, row.status, row.note) == (["v-1"], PayloadStatus.FAILED, "bad  byte") and raw_payloads.load(row)


def test_an_older_payload_does_not_overwrite_a_conversation_a_newer_one_became(client):
    cid = f"v-{secrets.token_hex(3)}"
    newer = save(client.pid, JSON, "vapi", vapi_call(cid, said="new words"))
    reparse.run(project=client.pid, apply=True)
    older = save(client.pid, JSON, "vapi", vapi_call(cid, said="old words"))
    with session_scope() as db:
        db.get(RawPayload, older).received_at = db.get(RawPayload, newer).received_at - timedelta(hours=1)
    counts = reparse.run(project=client.pid, apply=True, status="failed")
    assert counts["read"] == 1 and counts["stored"] == 0
    assert call_of(client.pid, "vapi", cid).transcript[0]["content"] == "new words"
    with session_scope() as db:
        assert db.get(RawPayload, older).status == PayloadStatus.FAILED


def elevenlabs(cid: str, said: str = "How can I help?") -> dict:
    return {"conversation_id": cid, "agent_id": "agent_x", "status": "done", "metadata": {"call_duration_secs": 9},
            "transcript": [{"role": "agent", "message": said, "time_in_call_secs": 0}, {"role": "user", "message": "My card", "time_in_call_secs": 4}]}


def test_elevenlabs_times_stay_while_the_words_are_the_same_and_go_when_they_change(client):
    agent, cid = make_agent(client, "elevenlabs", {"agent_id": "agent_x"}), f"c-{secrets.token_hex(3)}"
    save(client.pid, "elevenlabs_conversation", "elevenlabs", elevenlabs(cid), agent_id=agent)
    reparse.run(project=client.pid, apply=True)
    with session_scope() as db:
        call = db.get(CallLog, call_of(client.pid, "elevenlabs", cid).id)
        call.transcript = [{**t, "end_time": t["start_time"] + 2.0} for t in call.transcript]
        call.latency = {"source": "audio", "avg_ms": 800}
        call.call_metadata = {**call.call_metadata, "timings": {"source": "audio"}}
    save(client.pid, "elevenlabs_conversation", "elevenlabs", {**elevenlabs(cid), "again": 1}, agent_id=agent)
    reparse.run(project=client.pid, apply=True, status="failed")
    call = call_of(client.pid, "elevenlabs", cid)
    assert call.transcript[0]["end_time"] == 2.0 and call.latency == {"source": "audio", "avg_ms": 800} and "timings" in call.call_metadata
    save(client.pid, "elevenlabs_conversation", "elevenlabs", elevenlabs(cid, "A different greeting"), agent_id=agent)
    reparse.run(project=client.pid, apply=True, status="failed")
    call = call_of(client.pid, "elevenlabs", cid)
    assert call.transcript[0]["content"] == "A different greeting" and call.transcript[0]["end_time"] is None and "timings" not in call.call_metadata


def test_a_deleted_conversation_is_not_brought_back(client):
    agent, cid = make_agent(client), f"v-{secrets.token_hex(3)}"
    rid = save(client.pid, JSON, "vapi", vapi_call(cid), agent_id=agent)
    reparse.run(project=client.pid, apply=True)
    assert client.delete(f"/api/v1/calls/{call_of(client.pid, 'vapi', cid).id}").status_code == 200
    with session_scope() as db:
        assert db.get(RawPayload, rid) is None
    assert reparse.run(project=client.pid, apply=True, status=["stored", "deleted"])["read"] == 0
    with session_scope() as db:
        assert db.scalars(select(CallLog).where(CallLog.project_id == client.pid, CallLog.external_id == cid)).first() is None


def test_reparse_of_traces_stores_the_spans_without_scheduling_a_score(client, monkeypatch):
    monkeypatch.setattr(trace_scoring, "_schedule", lambda call_id: pytest.fail("scheduled a score"))
    attributes = [{"key": "session.id", "value": {"stringValue": "sess-raw-1"}}, {"key": "input.value", "value": {"stringValue": "hi"}},
                  {"key": "output.value", "value": {"stringValue": "hello"}}, {"key": "openinference.span.kind", "value": {"stringValue": "LLM"}}]
    span = {"traceId": "ef" * 16, "spanId": "01" * 8, "name": "turn", "startTimeUnixNano": "1700000000000000000", "endTimeUnixNano": "1700000001000000000", "attributes": attributes}
    rid = save(client.pid, "otlp_traces_json", "otel", {"resourceSpans": [{"scopeSpans": [{"spans": [span]}]}]})
    assert reparse.run(project=client.pid, apply=True)["stored"] == 1
    assert call_of(client.pid, "otel", "sess-raw-1").status == "stored"
    with session_scope() as db:
        assert db.get(RawPayload, rid).status == PayloadStatus.STORED


INTAKE = {"ingest_canonical", "store_synced", "_store", "_attach"}  # _attach is part of otel._store


def test_every_intake_path_saves_the_original_first():
    """A call to `calls.ingest`, `elevenlabs_import.store_synced` or `otel._store` sits in a function that opens
    `raw_payloads.keep` or is handed the `original` it opened; `reparse` is the one place that stores without saving."""
    app_dir = Path(__file__).resolve().parent.parent / "backend" / "app"
    loose = []
    for path in sorted(app_dir.rglob("*.py")):
        if path.name == "reparse.py" or "migrations" in path.parts:
            continue
        tree = ast.parse(path.read_text())
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            own = [n for n in ast.walk(fn) if isinstance(n, ast.Call)]
            named = [c for c in own if isinstance(c.func, (ast.Name, ast.Attribute)) and (c.func.id if isinstance(c.func, ast.Name) else c.func.attr) in INTAKE]
            named = [c for c in named if path.name == "otel.py" or (c.func.id if isinstance(c.func, ast.Name) else c.func.attr) != "_store"]
            if not named or fn.name in INTAKE:
                continue
            opens = any(isinstance(c.func, ast.Name) and c.func.id == "keep" and "db" in {k.arg for k in c.keywords} for c in own)
            handed = "original" in {a.arg for a in fn.args.args}
            if not (opens or handed):
                loose.append(f"{path.relative_to(app_dir)}:{fn.name}")
    assert not loose, f"{', '.join(loose)} store a conversation without saving the original first: open `async with raw_payloads.keep(..., db=db)` or take the `original` it gives"


ZEN = "zenvoice_call"


def zen_call(cid: str, said: str = "Hello") -> dict:
    return {"call": vapi_call(cid, said=said), "api_key": "zen-key-1234567890", "brand_new": True}


def keep_zen(pid: int, body: dict, agent_id: int | None = None) -> int:
    async def go() -> int:
        async with raw_payloads.keep(pid, "zenvoice", ZEN, json.dumps(body).encode(), agent_id=agent_id) as original:
            original.add_ref(body["call"]["id"])
        return original.id

    return asyncio.run(go())


def test_a_platform_with_no_registration_is_saved_redacted_deleted_and_pruned(client):
    cid = f"z-{secrets.token_hex(3)}"
    first = keep_zen(client.pid, zen_call(cid))
    with session_scope() as db:
        row = db.get(RawPayload, first)
        assert (row.format, row.refs) == (ZEN, [cid])
        assert json.loads(raw_payloads.load(row))["api_key"] == REMOVED
    assert redact(b"\xff\xfe\x00", ZEN) is None
    with session_scope() as db:
        before = db.get(RawPayload, first).status
    counts = reparse.run(project=client.pid, apply=True)
    assert counts["unavailable"] == 1 and counts["read"] == 0
    with session_scope() as db:
        assert db.get(RawPayload, first).status == before
        ids = raw_payloads.forget(db, client.pid, "zenvoice", [cid])
    assert ids == [first]
    raw_payloads.purge(ids)
    other = keep_zen(client.pid, zen_call(f"z-{secrets.token_hex(3)}"))
    with session_scope() as db:
        db.get(RawPayload, other).received_at -= timedelta(days=31)
    assert raw_payloads.prune(30) >= 1
    assert saved_rows(client.pid) == []


class Zen(ConnectorPlugin):
    name = ZEN
    source = "zenvoice"
    declares = frozenset()

    def refs(self, raw: bytes) -> list[str]:
        return [self.decode_json(raw)["call"]["id"]]

    def parse(self, raw: bytes, config: SourceConfig):
        data = self.decode_json(raw)
        return records.one(lambda: call_to_record(data["call"]), source=self.source, config=config, what="a call")

    def inspect(self, data):
        return call_to_record(data["call"])


def test_the_same_platform_with_one_registration_is_parsed_again_and_checked_for_unread_fields(client, monkeypatch, caplog):
    monkeypatch.setitem(PLUGINS, ZEN, Zen())
    monkeypatch.setattr(unread_fields, "_named", set())
    cid = f"z-{secrets.token_hex(3)}"
    with caplog.at_level("WARNING", logger="app.unread_fields"):
        row_id = keep_zen(client.pid, zen_call(cid))
    assert "brand_new" in caplog.text and "zen-key" not in caplog.text
    counts = reparse.run(project=client.pid, apply=True)
    assert counts["stored"] == 1
    assert call_of(client.pid, "zenvoice", cid).transcript[0]["content"] == "Hello"
    with session_scope() as db:
        assert db.get(RawPayload, row_id).status == PayloadStatus.STORED


def test_storage_and_re_parse_name_no_platform():
    backend = Path(__file__).resolve().parent.parent / "backend" / "app"
    files = [backend / "raw_payloads.py", backend / "unread_fields.py", backend / "reparse.py", *backend.glob("migrations/versions/*save_the_provider_payloads*.py")]
    assert len(files) == 4
    names = re.compile(r"vapi|eleven|bolna|kore|sarvam|otel|otlp|opentelemetry|retell", re.IGNORECASE)
    assert {f.name: names.findall(f.read_text()) for f in files if names.search(f.read_text())} == {}


def test_sync_saves_each_object_before_parsing_it_and_a_parse_error_still_answers_424(client, monkeypatch):
    from app.integrations.vapi import VapiClient
    from app import stack

    good, bad = f"v-{secrets.token_hex(3)}", f"v-{secrets.token_hex(3)}"

    async def list_calls(self, assistant_id=None, limit=25):
        return [vapi_call(good), {"id": bad, "status": "ended", "new_shape": True}]

    class Broken(type(PLUGINS["vapi_call"])):
        def parse(self, raw: bytes, config: SourceConfig):
            if self.decode_json(raw)["id"] == bad:
                raise ValueError("cannot read this call")
            return super().parse(raw, config)

    monkeypatch.setattr(VapiClient, "list_calls", list_calls)
    monkeypatch.setattr(stack, "require_secret", lambda *_a, **_k: type("S", (), {"value": "k"})())
    monkeypatch.setitem(PLUGINS, "vapi_call", Broken())
    agent = make_agent(client, "vapi", {"assistant_id": "3f1c2a9e-1b2c-4d5e-8f90-123456789abc"})
    resp = client.post("/api/v1/calls/sync", json={"agent_id": agent, "evaluate": False})
    assert resp.status_code == 424 and resp.json()["detail"] == "cannot read this call"
    got = {r.refs[0] if r.refs else json.loads(raw_payloads.load(r))["id"]: r.status for r in saved_rows(client.pid)}
    assert got == {good: PayloadStatus.STORED, bad: PayloadStatus.FAILED}
