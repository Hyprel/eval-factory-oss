# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Details of the loop, conversations and metrics: no re-score of an identical /calls/add re-post, search on the turns'
text (not the transcript's JSON), a transcript clearing a stale failure, and recordings sent with no-store.
Nothing here calls a model or the network."""
import json
import secrets
from pathlib import Path

import pytest
from background import Asked
from app import recording_store
from app.db import session_scope
from app.main import app
from app.models import CallLog
from fastapi.testclient import TestClient
from sqlalchemy import text

from conftest import sign_in
from real_audio import mp3

MP3 = mp3(frames=40)
TURNS = [{"role": "agent", "content": "Hello, how can I help?", "start_time": 0.0, "end_time": 1.5},
         {"role": "caller", "content": "My balance please.", "start_time": 2.0, "end_time": 3.0}]


@pytest.fixture()
def client(monkeypatch):
    with TestClient(app) as c:
        sign_in(c, f"Calls p3b {secrets.token_hex(3)}")
        c.pid = c.get("/api/v1/auth/me").json()["project"]["id"]
        c.scored = Asked()
        yield c


def add(client, ext, turns=TURNS, **fields):
    r = client.post("/api/v1/calls/add", data={"external_id": ext, "transcript": json.dumps(turns), **fields})
    assert r.status_code == 200, r.text
    return r.json()


def _set(cid, **kw):
    with session_scope() as db:
        call = db.get(CallLog, cid)
        for k, v in kw.items():
            setattr(call, k, v)


# /calls/add re-posts


def test_an_identical_calls_add_repost_is_not_scored_again(client):
    ext = f"add-{secrets.token_hex(4)}"
    cid = add(client, ext)["id"]
    assert client.scored == [cid]
    _set(cid, status="completed", success=True, unscored=0)
    assert add(client, ext)["id"] == cid
    assert client.scored == [cid]  # same transcript and inputs: no second scoring

    changed = TURNS + [{"role": "agent", "content": "Your balance is 10.", "start_time": 3.5, "end_time": 4.5}]
    add(client, ext, changed)
    assert client.scored == [cid, cid]  # a changed turn: scored again

    _set(cid, status="failed", success=None)
    add(client, ext, changed)
    assert client.scored == [cid, cid, cid]  # the earlier scoring failed: retried
    _set(cid, status="completed", success=None, unscored=2)
    add(client, ext, changed)
    assert client.scored == [cid, cid, cid, cid]  # incomplete (judge errors): retried


# search on the turns' text


def test_search_reads_the_turns_text_not_the_json(client):
    tag = secrets.token_hex(3)
    hindi = add(client, f"hi-{tag}", [{"role": "caller", "content": f"मेरा बैलेंस क्या है {tag}"}], evaluate="false")["id"]
    plain = add(client, f"en-{tag}", [{"role": "agent", "content": f"hello 100% sure a_b {tag}"}], evaluate="false")["id"]
    other = add(client, f"xx-{tag}", [{"role": "agent", "content": f"axb {tag}"}], evaluate="false")["id"]

    def found(q):
        return {c["id"] for c in client.get("/api/v1/calls", params={"q": q}).json()} & {hindi, plain, other}

    assert found("बैलेंस") == {hindi}
    assert found("role") == set() and found("content") == set() and found("start_time") == set()  # JSON keys
    assert found("100%") == {plain} and found("a_b") == {plain}  # literal, not wildcards
    assert found("HELLO 100% SURE") == {plain}  # case-insensitive
    assert found(f"hi-{tag}") == {hindi}  # the id is still searched


def test_search_survives_a_transcript_that_is_not_a_list(client):
    tag = secrets.token_hex(3)
    with session_scope() as db:
        db.add(CallLog(project_id=client.pid, source="api", external_id=f"none-{tag}", status="completed", transcript=None))
        odd = CallLog(project_id=client.pid, source="api", external_id=f"odd-{tag}", status="completed", transcript=[])
        db.add(odd)
        db.flush()
        db.execute(text("UPDATE call_logs SET transcript = '\"text\"'::json WHERE id = :id"), {"id": odd.id})
    r = client.get("/api/v1/calls", params={"q": "something else entirely"})
    assert r.status_code == 200  # json_array_elements on a non-array would raise


# a transcript clears a stale failure


def test_a_transcript_clears_a_failed_transcription(client):
    ext = f"stt-{secrets.token_hex(4)}"
    cid = client.post("/api/v1/calls/add", data={"external_id": ext}, files={"file": ("call.mp3", MP3, "audio/mpeg")}).json()["id"]
    _set(cid, status="failed", error="Transcription found no speech in the recording")
    got = add(client, ext, evaluate="false")
    assert got["id"] == cid and got["status"] == "stored" and got["error"] == ""
    _set(cid, status="failed", error="Transcription found no speech in the recording")
    got = add(client, ext + "", TURNS + [{"role": "caller", "content": "Thanks."}])
    assert got["status"] == "received" and got["error"] == "" and client.scored[-1] == cid
    with session_scope() as db:
        recording_store.remove(db.get(CallLog, cid).recording_path)


def test_an_identical_transcript_keeps_a_scoring_failure_when_not_scored(client):
    """Only a new transcript clears it: re-sending the same one with evaluate=false keeps the scoring error."""
    ext = f"keep-{secrets.token_hex(4)}"
    cid = add(client, ext, evaluate="false")["id"]
    _set(cid, status="failed", error="Scoring failed: boom")
    got = add(client, ext, evaluate="false")
    assert got["status"] == "failed" and got["error"] == "Scoring failed: boom"


# recordings are not cached


def test_recording_responses_are_not_stored_by_the_browser(client):
    ext = f"rec-{secrets.token_hex(4)}"
    cid = client.post("/api/v1/calls/add", data={"external_id": ext}, files={"file": ("call.mp3", MP3, "audio/mpeg")}).json()["id"]
    whole = client.get(f"/api/v1/calls/{cid}/recording")
    part = client.get(f"/api/v1/calls/{cid}/recording", headers={"Range": "bytes=0-9"})
    assert whole.status_code == 200 and part.status_code == 206
    for r in (whole, part):
        assert r.headers["cache-control"] == "private, no-store"
    with session_scope() as db:
        path = db.get(CallLog, cid).recording_path
    recording_store.remove(path)
    assert not Path(path).exists()
