# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Phase 3 Conversations fixes: literal search, no re-score on an identical re-post, has_recording
for a missing stored file, audio attached to a platform conversation by external id, and the
list's verdict coverage ("Passed" on 1 of 25 metrics). Nothing here calls a model or the network."""
import json
import secrets
from pathlib import Path

import pytest
from background import Asked
from app import recording_store
from app.db import session_scope
from app.eval import engine
from app.main import app
from app.models import CallLog, Metric, Score
from fastapi.testclient import TestClient

from conftest import sign_in
from real_audio import mp3

MP3 = mp3(frames=40)
TURNS = [{"role": "agent", "content": "Hello, how can I help?", "start_time": 0.0, "end_time": 1.5},
         {"role": "caller", "content": "My balance please.", "start_time": 2.0, "end_time": 3.0}]


@pytest.fixture()
def client(monkeypatch):
    with TestClient(app) as c:
        sign_in(c, f"Calls ph3 {secrets.token_hex(3)}")
        c.pid = c.get("/api/v1/auth/me").json()["project"]["id"]
        c.key = c.post("/api/v1/api-keys", json={"name": "forwarder"}).json()["key"]
        c.scored = Asked()
        yield c


def make_call(pid, external_id, *, source="api", transcript=None, **kw):
    with session_scope() as db:
        call = CallLog(project_id=pid, source=source, external_id=external_id, status="completed",
                       transcript=TURNS if transcript is None else transcript, **kw)
        db.add(call)
        db.flush()
        return call.id




def test_search_treats_percent_and_underscore_literally(client):
    tag = secrets.token_hex(3)
    plain = make_call(client.pid, f"axb-{tag}")
    under = make_call(client.pid, f"a_b-{tag}")
    pct = make_call(client.pid, f"100%-{tag}")

    def found(q):
        return {c["id"] for c in client.get("/api/v1/calls", params={"q": q}).json()}

    assert found(f"a_b-{tag}") == {under}  # not axb too
    assert plain not in found("a_b")
    assert found("%") >= {pct} and plain not in found("%") and under not in found("%")
    assert found(f"100%-{tag}") == {pct}




def observe(client, call_id, transcript, **extra):
    body = {"transcript_type": "generic", "call_id": call_id, "transcript_json": transcript, "metadata": {"queue": "front"}, **extra}
    r = client.post("/observability/v1/observe/", json=body, headers={"X-API-Key": client.key, "Authorization": ""})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _finish(cid, **kw):
    with session_scope() as db:
        call = db.get(CallLog, cid)
        call.status, call.success, call.unscored = kw.get("status", "completed"), kw.get("success", True), kw.get("unscored", 0)


def test_an_identical_observe_repost_is_not_scored_again(client):
    ext = f"obs-{secrets.token_hex(4)}"
    raw = [{"role": "Main Agent", "content": "Hello there", "start_time": 0.0, "end_time": 1.0},
           {"role": "Testing Agent", "content": "Hi, my balance", "start_time": 1.5, "end_time": 2.5}]
    cid = observe(client, ext, raw)
    assert client.scored == [cid]
    _finish(cid)

    assert observe(client, ext, raw) == cid
    assert client.scored == [cid]  # same transcript and inputs: no second scoring

    # the transcript changed: scored again
    changed = raw + [{"role": "Main Agent", "content": "Your balance is 10.", "start_time": 3.0, "end_time": 4.0}]
    assert observe(client, ext, changed) == cid
    assert client.scored == [cid, cid]
    _finish(cid)

    # the metadata changed (metrics read it): scored again
    assert observe(client, ext, changed, metadata={"queue": "back"}) == cid
    assert client.scored == [cid, cid, cid]


def test_an_identical_repost_of_an_unfinished_score_is_scored_again(client):
    ext = f"obs-{secrets.token_hex(4)}"
    raw = [{"role": "Main Agent", "content": "Hello there", "start_time": 0.0, "end_time": 1.0}]
    cid = observe(client, ext, raw)
    assert client.scored == [cid]
    _finish(cid, status="failed", success=None)
    observe(client, ext, raw)
    assert client.scored == [cid, cid]  # the earlier scoring failed: a repeat retries it
    _finish(cid, success=None, unscored=2)
    observe(client, ext, raw)
    assert client.scored == [cid, cid, cid]  # incomplete (judge errors): retried


RAW = [{"role": "Main Agent", "content": "Hello there", "start_time": 0.0, "end_time": 1.0},
       {"role": "Testing Agent", "content": "Hi, my balance", "start_time": 1.5, "end_time": 2.5}]


@pytest.mark.parametrize("ts", ["2026-12-01T10:00:00", "2026-12-01T10:00:00.123456+05:30", "2026-12-01T04:30:00.123456Z"])
def test_a_repost_with_a_timestamp_is_not_scored_again(client, ts):
    """The stored start time reads back in UTC; the sender's keeps its offset, or has none (taken as UTC)."""
    ext = f"ts-{secrets.token_hex(4)}"
    cid = observe(client, ext, RAW, timestamp=ts)
    _finish(cid)
    assert observe(client, ext, RAW, timestamp=ts) == cid
    assert client.scored == [cid]
    observe(client, ext, RAW, timestamp="2026-12-01T10:00:01+05:30")  # a real change is still scored
    assert client.scored == [cid, cid]


def test_a_repeat_during_scoring_is_retried_if_that_scoring_fails(client):
    """An identical repeat while the call is being scored is skipped; the scoring then ends failed or incomplete,
    which `_scored_already` does not count, so the next delivery scores it again."""
    ext = f"ev-{secrets.token_hex(4)}"
    cid = observe(client, ext, RAW)
    _finish(cid, status="evaluating", success=None)
    observe(client, ext, RAW)
    assert client.scored == [cid]  # skipped: the scoring in flight reads the same inputs
    _finish(cid, status="failed", success=None)  # what scoring writes when it fails (or a restart: INTERRUPTED)
    observe(client, ext, RAW)
    assert client.scored == [cid, cid]


def test_identical_otel_spans_are_not_scored_again(client, monkeypatch):
    from app.services import trace_scoring
    from test_otel import export, openinference_exchange, send

    scheduled = []
    monkeypatch.setattr(trace_scoring, "_schedule", scheduled.append)
    session = f"sess-{secrets.token_hex(4)}"
    _, spans = openinference_exchange(session, "Where is my order?", "It has shipped.")
    assert send(client, client.key, export(spans)).status_code == 200
    cid, = scheduled
    _finish(cid)
    assert send(client, client.key, export(spans)).status_code == 200
    assert scheduled == [cid]  # the same spans again: nothing to score
    _, more = openinference_exchange(session, "When will it arrive?", "Tomorrow.", at_ms=5000)
    assert send(client, client.key, export(more)).status_code == 200
    assert scheduled == [cid, cid]  # a new turn: scored




def test_audio_upload_attaches_to_a_platform_conversation(client):
    ext = f"vapi-{secrets.token_hex(4)}"
    cid = make_call(client.pid, ext, source="vapi")
    before = client.get("/api/v1/calls", params={"q": ext}).json()
    r = client.post("/api/v1/calls/add", data={"external_id": ext}, files={"file": ("call.mp3", MP3, "audio/mpeg")})
    assert r.status_code == 200, r.text
    assert r.json()["id"] == cid and r.json()["has_recording"] is True
    assert len(client.get("/api/v1/calls", params={"q": ext}).json()) == len(before) == 1  # no second conversation
    with session_scope() as db:
        call = db.get(CallLog, cid)
        assert call.source == "vapi" and call.call_metadata["recording_source"] == "upload" and call.transcript == TURNS
        recording_store.remove(call.recording_path)
    assert client.scored == []  # it already has a transcript: attaching audio does not score it again


def test_audio_upload_with_an_ambiguous_external_id_names_the_source(client):
    ext = f"dup-{secrets.token_hex(4)}"
    vapi = make_call(client.pid, ext, source="vapi")
    bolna = make_call(client.pid, ext, source="bolna")
    r = client.post("/api/v1/calls/add", data={"external_id": ext}, files={"file": ("call.mp3", MP3, "audio/mpeg")})
    assert r.status_code == 409 and "source" in r.json()["detail"]
    r = client.post("/api/v1/calls/add", data={"external_id": ext, "source": "bolna"}, files={"file": ("call.mp3", MP3, "audio/mpeg")})
    assert r.status_code == 200 and r.json()["id"] == bolna
    with session_scope() as db:
        assert not db.get(CallLog, vapi).recording_path
        recording_store.remove(db.get(CallLog, bolna).recording_path)


def test_upload_audio_then_transcript_with_one_external_id_is_one_conversation(client):
    """what the upload dialog now sends."""
    ext = f"up-{secrets.token_hex(4)}"
    first = client.post("/api/v1/calls/add", data={"external_id": ext}, files={"file": ("call.mp3", MP3, "audio/mpeg")}).json()
    second = client.post("/api/v1/calls/add", data={"external_id": ext, "transcript": json.dumps(TURNS)}).json()
    assert first["id"] == second["id"] and second["external_id"] == ext
    too_long = client.post("/api/v1/calls/add", data={"external_id": "x" * 201, "transcript": json.dumps(TURNS)})
    assert too_long.status_code == 422 and "200" in too_long.json()["detail"]
    with session_scope() as db:
        recording_store.remove(db.get(CallLog, first["id"]).recording_path)




def test_has_recording_is_false_for_a_missing_stored_file(client):
    folder = Path(recording_store.settings.recordings_dir)
    gone = str(folder / f"call-0-{secrets.token_hex(4)}.mp3")
    lost = make_call(client.pid, f"lost-{secrets.token_hex(3)}", recording_path=gone)
    got = client.get(f"/api/v1/calls/{lost}").json()
    assert got["has_recording"] is False and got["recording_missing"] is True

    # the platform can give it again: still playable (the player fetches it)
    refetch = make_call(client.pid, f"lost-{secrets.token_hex(3)}", recording_path=gone, recording_url="https://storage.example.com/a.mp3")
    got = client.get(f"/api/v1/calls/{refetch}").json()
    assert got["has_recording"] is True and not got.get("recording_missing")

    # a file that is there
    path = recording_store.LocalStore(folder).put(client.pid, lost, MP3)
    with session_scope() as db:
        db.get(CallLog, lost).recording_path = path
    got = client.get(f"/api/v1/calls/{lost}").json()
    assert got["has_recording"] is True and not got.get("recording_missing")
    recording_store.remove(path)


def test_the_list_says_how_many_metrics_a_pass_covers(client):
    ext = f"cov-{secrets.token_hex(4)}"
    with session_scope() as db:
        call = CallLog(project_id=client.pid, source="api", external_id=ext, status="completed", transcript=TURNS)
        db.add(call)
        db.flush()
        m = Metric(project_id=client.pid, name=f"M {secrets.token_hex(3)}", slug=f"m_{secrets.token_hex(4)}", type="llm_judge",
                   eval_type="binary", prompt="Fine?", pass_condition={"op": "==", "value": True}, role="deciding")
        db.add(m)
        db.flush()
        db.add(Score(project_id=client.pid, call_log_id=call.id, metric_id=m.id, metric_name=m.name, metric_slug=m.slug,
                     metric_type="llm_judge", eval_type="binary", status="ok", value=True, passed=True))
        engine.reconcile_calls(db, [call.id])
        cid = call.id
    detail = client.get(f"/api/v1/calls/{cid}").json()
    assert detail["success"] is True and len(detail["unscored_metrics"]) > 0
    row, = [c for c in client.get("/api/v1/calls", params={"q": ext}).json() if c["id"] == cid]
    assert row["metrics_scored"] == 1
    assert row["metrics_not_scored"] == len(detail["unscored_metrics"])
    paged = client.get("/api/v1/calls", params={"q": ext, "paged": "true"}).json()["items"][0]
    assert paged["metrics_not_scored"] == row["metrics_not_scored"]
