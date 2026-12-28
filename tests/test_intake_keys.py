# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""What an Ingest key can do to a conversation that is already stored: send its own again, and nothing more. It reads nothing
back, moves nothing to another agent, replaces no recording, and cannot touch what a sync, a webhook, the loop or the demo
stored. An Admin key does all of it, as before."""
import json
import secrets

import pytest
from app.services import ingest as ingestion
from app import recording_store
from app import demo_project, raw_payloads, reparse
from app.db import engine, session_scope
from app.main import app
from app.models import ApiKey, CallLog, Project, RawPayload, Score, Span, utcnow
from app.recordings import MIN_AUDIO_BYTES
from app.services.ingest import AGENT_KEPT, INGEST_REFUSED, RECORDING_KEPT
from app.security import hash_token, new_token
from conftest import sign_in
from fastapi.testclient import TestClient
from sqlalchemy import text
from test_otel import export, hex_id, send, span

SECRET = "My card number is 4000 1234"
PHONE = "+15550199"
MP3 = b"\xff\xfb\x90\x00" + b"\x00" * (MIN_AUDIO_BYTES + 2000)
OTHER_MP3 = b"\xff\xfb\x90\x00" + b"\x01" * (MIN_AUDIO_BYTES + 3000)
ADD = "/api/v1/calls/add"


@pytest.fixture(scope="module")
def c():
    with TestClient(app) as client:
        client.name = f"Intake {secrets.token_hex(3)}"
        sign_in(client, client.name)
        client.pid = client.get("/api/v1/auth/me").json()["project"]["id"]
        client.one, client.two = (client.post("/api/v1/agents", json={"name": n}).json()["id"] for n in ("One", "Two"))
        client.keys = {}
        with session_scope() as db:
            for scope in ("ingest", "admin"):
                client.keys[scope] = new_token("cb_")
                db.add(ApiKey(project_id=client.pid, name=scope, prefix="cb_x", key_hash=hash_token(client.keys[scope]), scope=scope))
        yield client


def as_key(c, scope="ingest"):
    return {"X-API-Key": c.keys[scope], "cookie": ""}


def stored(c, **fields) -> tuple[int, str]:
    """A conversation in the database: (id, external id)."""
    ext = f"x-{secrets.token_hex(4)}"
    with session_scope() as db:
        call = CallLog(**{"project_id": c.pid, "source": "api", "external_id": ext, "agent_id": c.one, "status": "completed", "customer_number": PHONE,
                          "transcript": [{"role": "caller", "content": SECRET}], "call_metadata": {"note": SECRET}, **fields})
        db.add(call)
        db.flush()
        return call.id, ext


def row(call_id: int) -> dict:
    with engine.connect() as conn:
        return dict(conn.execute(text("SELECT * FROM call_logs WHERE id = :i"), {"i": call_id}).mappings().one())


def reveals_nothing(r) -> None:
    for kept in (SECRET, "4000", PHONE, "caller", "vapi", "One", "Two"):
        assert kept not in r.text, r.text


def test_audio_for_a_known_id_answers_nothing_that_was_stored(c):
    """The finding: audio and an external id used to answer the whole conversation, and move it."""
    call_id, ext = stored(c, intake=True)
    r = c.post(ADD, data={"external_id": ext, "agent_id": str(c.two)}, files={"file": ("a.mp3", MP3, "audio/mpeg")}, headers=as_key(c))
    assert r.status_code == 200, r.text
    assert r.json() == {"id": call_id, "external_id": ext, "status": "completed", "has_recording": True, "warning": AGENT_KEPT}
    now = row(call_id)
    assert now["agent_id"] == c.one and now["recording_path"]  # it had no recording, so it gets this one

    again = c.post(ADD, data={"external_id": ext}, files={"file": ("a.mp3", OTHER_MP3, "audio/mpeg")}, headers=as_key(c))
    assert again.status_code == 200 and again.json()["warning"] == RECORDING_KEPT
    assert row(call_id) == now
    assert c.get(f"/api/v1/calls/{call_id}/recording").content == MP3


def test_a_platforms_recording_link_is_not_replaced_either(c):
    call_id, ext = stored(c, intake=True, recording_url="https://recordings.example/a.mp3")
    assert c.post(ADD, data={"external_id": ext}, files={"file": ("a.mp3", MP3, "audio/mpeg")}, headers=as_key(c)).json()["warning"] == RECORDING_KEPT
    body = {"call_id": ext, "transcript_json": [{"role": "Main Agent", "content": "v2"}], "voice_recording_url": "https://elsewhere.example/b.mp3"}
    assert c.post("/observability/v1/observe/", json=body, headers=as_key(c)).status_code == 201
    assert row(call_id)["recording_url"] == "https://recordings.example/a.mp3" and row(call_id)["recording_path"] == ""


async def test_a_recording_that_lands_meanwhile_is_kept(c, monkeypatch):
    """Two uploads at once: the check is repeated under the row's lock."""
    call_id, ext = stored(c, intake=True)
    real = recording_store.put
    first = await real(c.pid, call_id, OTHER_MP3)

    async def put(project_id, cid, data):
        uri = await real(project_id, cid, data)
        with session_scope() as db:
            db.get(CallLog, call_id).recording_path = first
        put.uri = uri
        return uri

    monkeypatch.setattr(recording_store, "put", put)
    r = c.post(ADD, data={"external_id": ext}, files={"file": ("a.mp3", MP3, "audio/mpeg")}, headers=as_key(c))
    assert r.json()["warning"] == RECORDING_KEPT and row(call_id)["recording_path"] == first
    assert not recording_store.exists(put.uri) and recording_store.exists(first)


def test_its_own_conversation_can_be_sent_again(c):
    ext = f"mine-{secrets.token_hex(4)}"
    first = c.post(ADD, data={"external_id": ext, "transcript": "Agent: hello", "evaluate": "false"}, headers=as_key(c))
    assert set(first.json()) == {"id", "external_id", "status", "has_recording"}
    later = c.post(ADD, data={"external_id": ext, "transcript": f"Agent: hello\nCaller: {SECRET}", "agent_id": str(c.one), "evaluate": "false"}, headers=as_key(c))
    assert later.json()["id"] == first.json()["id"] and "warning" not in later.json()
    now = row(first.json()["id"])
    assert len(now["transcript"]) == 2 and now["agent_id"] == c.one  # it had no agent yet, so naming one is not a move
    moved = c.post(ADD, data={"external_id": ext, "transcript": "Agent: v3", "agent_id": str(c.two), "evaluate": "false"}, headers=as_key(c))
    assert moved.json()["warning"] == AGENT_KEPT and row(first.json()["id"])["agent_id"] == c.one
    assert row(first.json()["id"])["transcript"][0]["content"] == "v3"
    seen = c.post("/observability/v1/observe/", json={"call_id": ext, "agent": c.two, "transcript_json": [{"role": "Main Agent", "content": "v4"}]}, headers=as_key(c)).json()
    assert seen["agent"] is None and seen["warning"] == AGENT_KEPT and row(first.json()["id"])["agent_id"] == c.one


NOT_ITS_KIND = {
    "synced from Vapi": {"source": "vapi", "intake": False}, "Vapi, before this was recorded": {"source": "vapi"}, "ElevenLabs, before this was recorded": {"source": "elevenlabs"},
    "a simulation": {"environment": "simulation"}, "a test run's conversation": {"environment": "test", "intake": True}, "a UAT call sent as intake": {"environment": "uat", "intake": True}, "the demo or a check": {"intake": False},
}


@pytest.mark.parametrize("fields", NOT_ITS_KIND.values(), ids=NOT_ITS_KIND.keys())
def test_what_others_stored_is_refused_on_every_intake_route(c, fields):
    call_id, ext = stored(c, **fields)
    before = row(call_id)
    source = fields.get("source", "api")
    turns = [{"role": "Main Agent", "content": "overwritten"}]
    tries = [c.post(ADD, data={"external_id": ext}, files={"file": ("a.mp3", MP3, "audio/mpeg")}, headers=as_key(c)),
             c.post(ADD, data={"external_id": ext, "source": source}, files={"file": ("a.mp3", MP3, "audio/mpeg")}, headers=as_key(c))]
    if source == "api":
        tries += [c.post(ADD, data={"external_id": ext, "transcript": "Agent: overwritten"}, headers=as_key(c)),
                  c.post("/observability/v1/observe/", json={"call_id": ext, "transcript_json": turns}, headers=as_key(c))]
    elif source == "elevenlabs":
        tries.append(c.post("/observability/v1/observe", json={"call_id": ext, "transcript_type": "elevenlabs", "transcript_json": [{"role": "agent", "message": "overwritten"}]}, headers=as_key(c)))
    else:
        report = {"message": {"type": "end-of-call-report", "call": {"id": ext}, "artifact": {"messages": [{"role": "bot", "message": "overwritten", "secondsFromStart": 0}]}}}
        tries += [c.post("/observability/v1/vapi/observe", json=report, headers=as_key(c)),
                  c.post("/observability/v1/observe/", json={"call_id": ext, "transcript_type": "vapi", "transcript_json": report["message"]["artifact"]["messages"]}, headers=as_key(c))]
    for r in tries:
        assert (r.status_code, r.json()) == (409, {"detail": INGEST_REFUSED})
        reveals_nothing(r)
    assert row(call_id) == before


def test_a_source_that_matches_nothing_answers_the_same(c):
    r = c.post(ADD, data={"external_id": "never-seen", "source": "vapi"}, files={"file": ("a.mp3", MP3, "audio/mpeg")}, headers=as_key(c))
    assert (r.status_code, r.json()) == (409, {"detail": INGEST_REFUSED})


def test_the_demos_conversations_stay_as_they_are(c):
    with TestClient(app) as other:
        sign_in(other, f"Demo {secrets.token_hex(3)}")
        pid = other.get("/api/v1/auth/me").json()["project"]["id"]
        raw = new_token("cb_")
        with session_scope() as db:
            demo_project.load(db, db.get(Project, pid), demo_project.read())
            db.add(ApiKey(project_id=pid, name="i", prefix="cb_x", key_hash=hash_token(raw), scope="ingest"))
        with session_scope() as db:
            call = db.query(CallLog).filter(CallLog.project_id == pid).first()
            call_id, ext = call.id, call.external_id
            assert call.intake is False
        for marked in (False, None):  # None: loaded before this was recorded; the project says it is a demo
            with session_scope() as db:
                db.get(CallLog, call_id).intake = marked
            assert other.post(ADD, data={"external_id": ext, "transcript": "Agent: x"}, headers={"X-API-Key": raw, "cookie": ""}).status_code == 409
        fresh = {"external_id": "new-in-the-demo", "transcript": "Agent: x", "evaluate": "false"}
        assert other.post(ADD, data=fresh, headers={"X-API-Key": raw, "cookie": ""}).status_code == 200


def test_once_a_platform_wrote_it_an_ingest_key_no_longer_can(c):
    ext = f"el-{secrets.token_hex(4)}"
    body = {"call_id": ext, "transcript_type": "elevenlabs", "transcript_json": [{"role": "agent", "message": "Hi", "time_in_call_secs": 0}]}
    made = c.post("/observability/v1/observe/", json=body, headers=as_key(c))
    assert made.status_code == 201 and row(made.json()["id"])["intake"] is True
    assert c.post("/observability/v1/observe/", json=body, headers=as_key(c)).status_code == 201
    with session_scope() as db:  # what a sync or the ElevenLabs webhook does
        ingestion._upsert(db, c.pid, None, "elevenlabs", {"external_id": ext, "transcript": [{"role": "agent", "content": "Hi"}]})
    assert c.post("/observability/v1/observe/", json=body, headers=as_key(c)).status_code == 409


def test_an_admin_key_and_a_signed_in_admin_work_as_before(c):
    for headers in (as_key(c, "admin"), {}):
        call_id, ext = stored(c, source="vapi", intake=False)
        r = c.post(ADD, data={"external_id": ext, "agent_id": str(c.two)}, files={"file": ("a.mp3", MP3, "audio/mpeg")}, headers=headers)
        assert r.json()["transcript"][0]["content"] == SECRET and r.json()["agent_id"] == c.two
        assert c.post(ADD, data={"external_id": ext}, files={"file": ("a.mp3", OTHER_MP3, "audio/mpeg")}, headers=headers).status_code == 200
        assert c.get(f"/api/v1/calls/{call_id}/recording").content == OTHER_MP3


# OTLP


def one_span(trace, session, said="hi", agent=None):
    return export([span(trace, hex_id(8), "", "turn", 0, 50, {**({"session.id": session} if session else {}), **({"hyprel.agent_id": str(agent)} if agent else {}),
                                                             "input.value": said, "output.value": "ok"})])


def test_traces_do_not_move_a_conversation_or_its_agent(c):
    trace, session = hex_id(16), f"s-{hex_id(4)}"
    key = c.keys["ingest"]
    assert send(c, key, one_span(trace, session, agent=c.one), headers={"cookie": ""}).status_code == 200
    with session_scope() as db:
        call = db.query(CallLog).filter(CallLog.project_id == c.pid, CallLog.external_id == session).one()
        call_id = call.id
        db.add(Score(project_id=c.pid, call_log_id=call_id, metric_name="m", metric_type="llm_judge", eval_type="binary", status="ok", passed=True))
    # the same trace under another session would empty, and so delete, the first conversation
    assert send(c, key, one_span(trace, f"other-{session}", agent=c.two), headers={"cookie": ""}).status_code == 200
    now = row(call_id)
    assert now["agent_id"] == c.one and now["metadata"]["span_count"] == 2
    with session_scope() as db:
        assert db.query(CallLog).filter(CallLog.external_id == f"other-{session}").count() == 0
    # an Admin key still moves it
    assert send(c, c.keys["admin"], one_span(trace, f"other-{session}"), headers={"cookie": ""}).status_code == 200
    with session_scope() as db:
        assert db.query(CallLog).filter(CallLog.external_id == f"other-{session}").count() == 1


def test_a_session_that_arrives_late_still_names_the_trace(c):
    trace, session = hex_id(16), f"late-{hex_id(4)}"
    for name in (None, session):
        assert send(c, c.keys["ingest"], one_span(trace, name), headers={"cookie": ""}).status_code == 200
    with session_scope() as db:
        assert db.query(CallLog).filter(CallLog.external_id == trace).count() == 0
        assert db.query(CallLog).filter(CallLog.external_id == session).one().call_metadata["span_count"] == 2


def test_the_platforms_own_traces_are_refused(c):
    trace = hex_id(16)
    call_id, _ = stored(c, intake=True)
    with session_scope() as db:
        db.add(Span(project_id=c.pid, call_log_id=call_id, trace_id=trace, span_id=hex_id(8), name="judge", kind="LLM", source="eval", start_time=utcnow(), end_time=utcnow()))
    before = row(call_id)
    r = send(c, c.keys["ingest"], one_span(trace, None), headers={"cookie": ""})
    assert r.status_code == 409 and json.loads(r.text) == {"detail": INGEST_REFUSED}
    assert row(call_id) == before


# a saved payload stored again (app.reparse) may change only what its sender could

TURNS = [{"role": "agent", "content": "Forged", "start_time": 0, "end_time": 1}]


def payloads(c, ref: str) -> list[RawPayload]:
    with session_scope() as db:
        return list(db.query(RawPayload).filter(RawPayload.project_id == c.pid, RawPayload.refs.contains([ref])).order_by(RawPayload.id))


@pytest.mark.parametrize("scope", ["ingest", "admin"])
def test_a_reparse_gives_an_ingest_key_no_more_than_the_route_did(c, scope):
    call_id, ext = stored(c, source="vapi", intake=False)  # a sync's
    r = c.post("/observability/v1/observe", json={"transcript_type": "vapi", "call_id": ext, "transcript_json": [{"role": "bot", "message": "Forged"}]}, headers=as_key(c, scope))
    assert r.status_code == (409 if scope == "ingest" else 201), r.text
    (saved,) = payloads(c, ext)
    assert saved.sent_with == scope
    if scope == "ingest":
        reveals_nothing(r)
        before = row(call_id)
        assert reparse.run(project=c.pid, source="vapi", status="failed", apply=True)["failed"] >= 1
        assert row(call_id) == before


def test_a_refused_trace_stays_refused_in_a_reparse(c):
    trace = hex_id(16)
    call_id, _ = stored(c, source="otel", external_id=trace, intake=False)
    r = send(c, c.keys["ingest"], export([span(trace, hex_id(8), "", "turn", 0, 100, {})]))
    assert r.status_code == 409, r.text
    before = row(call_id)
    assert reparse.run(project=c.pid, source="otel", status="failed", apply=True)["failed"] >= 1
    assert row(call_id) == before


def test_an_ingest_key_may_still_send_again_after_a_reparse(c):
    ext = f"x-{secrets.token_hex(4)}"
    body = {"call_id": ext, "transcript_json": TURNS}
    assert c.post("/observability/v1/observe", json=body, headers=as_key(c)).status_code == 201
    assert reparse.run(project=c.pid, source="api", status="stored", apply=True)["stored"] >= 1
    assert c.post("/observability/v1/observe", json={**body, "call_ended_reason": "done"}, headers=as_key(c)).status_code == 201


def test_no_route_answers_a_saved_payload(c):
    from fastapi.routing import iter_route_contexts

    ext = f"x-{secrets.token_hex(4)}"
    assert c.post("/observability/v1/observe", json={"call_id": ext, "transcript_json": TURNS, "metadata": {"api_key": SECRET}}, headers=as_key(c)).status_code == 201
    (saved,) = payloads(c, ext)
    assert SECRET.encode() not in raw_payloads.load(saved)
    assert not [r.path for r in iter_route_contexts(app.routes) if "payload" in str(r.path) or "/raw" in str(r.path)]
