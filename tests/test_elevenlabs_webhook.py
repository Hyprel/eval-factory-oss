# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""ElevenLabs post-call webhook (POST /api/v1/hooks/elevenlabs/<token>). ElevenLabs is never called: its client and
audio download are patched, scoring is stubbed to a recorder."""
import json
import secrets
import time

import pytest
from app.services import scoring
from app import recordings
from app import elevenlabs_import
from app.db import session_scope
from app.integrations.elevenlabs import ElevenLabsClient
from app.main import app
from app.models import CallLog, Credential
from app.recordings import RecordingError
from app.routers import el_webhook
from conftest import sign_in
from fastapi.testclient import TestClient
from sqlalchemy import func, select

EL_ID = "agent_01webhooktest0000000000"
HMAC_SECRET = "wsec_" + "ab12" * 8 + "WXYZ"


def conversation(cid: str, agent: str = EL_ID, turns: bool = True) -> dict:
    return {
        "conversation_id": cid, "agent_id": agent, "status": "done", "has_audio": False,
        "metadata": {"call_duration_secs": 12, "start_time_unix_secs": 1765000000},
        "transcript": [
            {"role": "agent", "message": "Hello, this is Asha. How can I help?", "time_in_call_secs": 0},
            {"role": "user", "message": "I lost my card.", "time_in_call_secs": 4},
        ] if turns else [],
    }


def event(conv: dict, kind: str = "post_call_transcription") -> bytes:
    return json.dumps({"type": kind, "event_timestamp": int(time.time()), "data": conv}).encode()


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    scored = []

    async def score(call_id):
        scored.append(call_id)
        with session_scope() as db:  # what scoring leaves behind
            db.get(CallLog, call_id).status = "completed"

    async def no_audio(url, headers=None):
        raise RecordingError("no audio in tests")

    monkeypatch.setattr(scoring, "_score_and_alert", score)
    monkeypatch.setattr(recordings, "download", no_audio)
    monkeypatch.setattr(elevenlabs_import, "RETRY_DELAYS_S", ())
    monkeypatch.setattr(elevenlabs_import, "_in_flight", set())  # not the ids another file's background work left behind
    monkeypatch.setattr(ElevenLabsClient, "get_conversation", lambda self, cid: (_ for _ in ()).throw(AssertionError("network")))
    return scored


@pytest.fixture()
def scored(offline):
    return offline


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, f"EL hook {secrets.token_hex(3)}")
        c.agent = c.post("/api/v1/agents", json={"name": "Asha", "provider": "elevenlabs", "provider_config": {"agent_id": EL_ID}}).json()["id"]
        c.hook = c.get("/api/v1/integrations/elevenlabs-webhook").json()
        assert c.put("/api/v1/integrations/elevenlabs-webhook/secret", json={"secret": HMAC_SECRET}).status_code == 200
        yield c


def post(client, body: bytes, header="auto", path=None, secret=HMAC_SECRET):
    headers = {"content-type": "application/json"}
    if header == "auto":
        header = el_webhook.sign(secret, body)
    if header is not None:
        headers["ElevenLabs-Signature"] = header
    return client.post(path or client.hook["path"], content=body, headers=headers)


def until(check, what, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if got := check():
            return got
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


def test_valid_signature_stores_and_scores(client, scored):
    r = post(client, event(conversation("hook_1")))
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["call_id"] == "hook_1"
    call = client.get(f"/api/v1/calls/{body['id']}").json()
    assert call["source"] == "elevenlabs" and call["agent_id"] == client.agent and len(call["transcript"]) == 2
    until(lambda: body["id"] in scored, "scoring")


def test_bad_missing_and_stale_signatures_are_refused(client):
    body = event(conversation("hook_2"))
    assert post(client, body, header=None).status_code == 401
    assert post(client, body, header="t=abc,v0=00").status_code == 401
    assert post(client, body, secret="wsec_other").status_code == 401
    tampered = el_webhook.sign(HMAC_SECRET, body)
    assert post(client, body + b" ", header=tampered).status_code == 401
    stale = el_webhook.sign(HMAC_SECRET, body, at=int(time.time()) - 31 * 60)
    r = post(client, body, header=stale)
    assert r.status_code == 401 and "30 minutes" in r.json()["detail"]
    assert post(client, body, header=el_webhook.sign(HMAC_SECRET, body, at=int(time.time()) - 29 * 60)).status_code == 201


def test_unknown_token_is_404(client):
    r = post(client, event(conversation("hook_3")), path=f"/api/v1/hooks/elevenlabs/{secrets.token_urlsafe(24)}")
    assert r.status_code == 404 and r.json()["detail"] == "Unknown webhook address"


def test_no_secret_saved_yet_is_401_with_a_message():
    with TestClient(app) as c:
        sign_in(c, f"EL nosecret {secrets.token_hex(3)}")
        path = c.get("/api/v1/integrations/elevenlabs-webhook").json()["path"]
        r = c.post(path, content=b"{}", headers={"ElevenLabs-Signature": el_webhook.sign("x", b"{}")})
        assert r.status_code == 401 and "No ElevenLabs webhook secret" in r.json()["detail"]


def test_unlinked_agent_is_200_and_not_stored(client):
    r = post(client, event(conversation("hook_4", agent="agent_other")))
    assert r.status_code == 200 and r.json() == {"stored": False, "reason": "no agent linked to agent_other"}
    with session_scope() as db:
        assert db.scalar(select(func.count()).select_from(CallLog).where(CallLog.external_id == "hook_4")) == 0


def test_several_agents_prefer_the_one_in_the_url_else_the_lowest(client):
    second = client.post("/api/v1/agents", json={"name": "Asha 2", "provider": "elevenlabs", "provider_config": {"agent_id": EL_ID}}).json()["id"]
    a = post(client, event(conversation("hook_5a"))).json()["id"]
    b = post(client, event(conversation("hook_5b")), path=f"{client.hook['path']}?agent_id={second}").json()["id"]
    assert client.get(f"/api/v1/calls/{a}").json()["agent_id"] == client.agent
    assert client.get(f"/api/v1/calls/{b}").json()["agent_id"] == second


def test_webhook_then_sync_and_sync_then_webhook_give_one_row(client, monkeypatch):
    async def listing(self, agent_id=None, limit=50):
        return [{"conversation_id": c, "status": "done"} for c in ("hook_6a", "hook_6b")]

    async def get(self, cid):
        return conversation(cid)

    monkeypatch.setattr(ElevenLabsClient, "list_conversations", listing)
    monkeypatch.setattr(ElevenLabsClient, "get_conversation", get)
    client.post("/api/v1/credentials", json={"provider": "elevenlabs", "secret": "sk_test"})
    first = post(client, event(conversation("hook_6a"))).json()["id"]  # webhook, then Sync
    until(lambda: not elevenlabs_import._in_flight, "the background work")
    synced = client.post("/api/v1/calls/sync", json={"agent_id": client.agent, "evaluate": False}).json()
    assert first not in synced["ids"] and len(synced["ids"]) == 1  # hook_6b is new; hook_6a is known
    until(lambda: not elevenlabs_import._in_flight, "the background work")
    again = post(client, event(conversation("hook_6b"))).json()["id"]  # Sync, then webhook
    assert again == synced["ids"][0]
    with session_scope() as db:
        assert db.scalar(select(func.count()).select_from(CallLog).where(CallLog.external_id.in_(["hook_6a", "hook_6b"]))) == 2


def test_a_retried_delivery_is_not_scored_twice(client, scored):
    body = event(conversation("hook_7"))
    one = post(client, body).json()["id"]
    until(lambda: one in scored, "scoring")
    until(lambda: not elevenlabs_import._in_flight, "the background work")
    two = post(client, body).json()["id"]
    time.sleep(0.2)
    assert one == two and scored.count(one) == 1


@pytest.mark.parametrize("kind", ["post_call_audio", "call_initiation_failure", "something_new"])
def test_other_types_are_ignored(client, kind):
    r = post(client, event(conversation("hook_8"), kind))
    assert r.status_code == 200 and r.json() == {"ignored": kind}


def test_a_huge_audio_event_is_ignored_unread(client):
    body = b'{"type": "post_call_audio", "data": {"full_audio": "' + b"A" * (3 * 1024 * 1024) + b'"}}'
    r = client.post(client.hook["path"], content=body, headers={"content-type": "application/json"})
    assert r.status_code == 200 and r.json() == {"ignored": "post_call_audio"}
    big = b'{"type": "post_call_transcription", "data": "' + b"A" * (3 * 1024 * 1024) + b'"}'
    assert client.post(client.hook["path"], content=big, headers={"content-type": "application/json"}).status_code == 413


def test_empty_transcript_is_ignored(client):
    r = post(client, event(conversation("hook_9", turns=False)))
    assert r.status_code == 200 and r.json()["ignored"] == "post_call_transcription"


def test_the_secret_is_never_returned(client):
    texts = [client.get("/api/v1/integrations/elevenlabs-webhook").text, client.get("/api/v1/credentials").text,
             client.get("/api/v1/settings").text, client.get(f"/api/v1/agents/{client.agent}").text,
             client.put("/api/v1/integrations/elevenlabs-webhook/secret", json={"secret": HMAC_SECRET}).text]
    for t in texts:
        assert HMAC_SECRET not in t and "secret_enc" not in t
    info = client.get("/api/v1/integrations/elevenlabs-webhook").json()
    assert info["secret_saved"] is True and info["secret_hint"] == "…WXYZ" and info["secret_saved_at"]
    assert not any(c["provider"] == "elevenlabs_webhook" for c in client.get("/api/v1/credentials").json())
    with session_scope() as db:
        assert HMAC_SECRET not in " ".join(db.scalars(select(Credential.secret_enc).where(Credential.provider == "elevenlabs_webhook")))


def test_token_is_stable_regeneratable_and_admin_only(client):
    again = client.get("/api/v1/integrations/elevenlabs-webhook").json()
    assert again["path"] == client.hook["path"] and again["path"].startswith("/api/v1/hooks/elevenlabs/")
    new = client.post("/api/v1/integrations/elevenlabs-webhook/token").json()
    assert new["path"] != client.hook["path"] and new["secret_saved"] is True
    assert post(client, event(conversation("hook_10")), path=client.hook["path"]).status_code == 404
    assert post(client, event(conversation("hook_10")), path=new["path"]).status_code == 201


def test_viewers_do_not_see_the_webhook(client):
    org = f"EL members {secrets.token_hex(3)}"
    with TestClient(app) as owner, TestClient(app) as member:
        sign_in(owner, org)
        full = owner.get("/api/v1/integrations/elevenlabs-webhook").json()
        sign_in(member, org, role="viewer")
        for call in (lambda: member.get("/api/v1/integrations/elevenlabs-webhook"),
                     lambda: member.put("/api/v1/integrations/elevenlabs-webhook/secret", json={"secret": "x"}),
                     lambda: member.post("/api/v1/integrations/elevenlabs-webhook/token")):
            assert call().status_code == 403
        assert owner.get("/api/v1/integrations/elevenlabs-webhook").json() == full
