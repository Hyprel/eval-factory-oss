# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Sarvam webhook (POST /api/v1/hooks/sarvam/<token>). Sarvam is never called; scoring and recording fetches are stubbed.
The payload is shaped from docs.sarvam.ai (deployments/webhooks/webhook-payload)."""
import json
import secrets
import time

import httpx
import pytest
from background import worker  # noqa: F401
from app.services import recording as recording_service
from app.services import scoring
from app.db import session_scope
from app.integrations import sarvam
from app.main import app
from app.models import CallLog, Credential
from app.routers import sarvam_webhook
from conftest import sign_in
from fastapi.testclient import TestClient
from sqlalchemy import func, select

APP_ID = "agent-hook-1"
SIGNING_SECRET = "whsec_" + "ab12" * 8 + "WXYZ"


def payload(iid, app_id=APP_ID, turns=True, **extra):
    return {"app_id": app_id, "app_version": 3, "deployment_id": "dep-9", "interaction_id": iid, "user_phone_number": "+15550100",
            "agent_phone_number": "+15550199", "duration": 42.5, "final_agent_variables": {"city": "Pune"},
            "output_agent_variables": {"intent": "card"}, "start_datetime": "2026-12-01T10:00:00Z", "end_datetime": "2026-12-01T10:00:43Z",
            "interaction_transcript": [
                {"role": "agent", "en_text": "Hello, how can I help?", "indic_text": "नमस्ते, मैं कैसे मदद करूँ?"},
                {"role": "user", "en_text": "I lost my card.", "indic_text": None},
            ] if turns else [], "metadata": {"ref": "x"}, **extra}


def body_of(p) -> bytes:
    return json.dumps(p).encode()


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    scored, fetched = [], []

    async def score(call_id, only_ids=None):
        scored.append(call_id)
        with session_scope() as db:
            db.get(CallLog, call_id).status = "completed"

    monkeypatch.setattr(scoring, "_score", score)
    monkeypatch.setattr(recording_service, "_spawn_recording_fetch", lambda call_id: fetched.append(call_id))

    async def no_network(*a, **k):
        raise AssertionError("network")
    monkeypatch.setattr(sarvam.netguard, "request", no_network)
    return scored


@pytest.fixture()
def scored(offline):
    return offline


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, f"Sarvam hook {secrets.token_hex(3)}")
        c.agent = c.post("/api/v1/agents", json={"name": "Asha", "provider": "sarvam", "provider_config": {"app_id": APP_ID}}).json()["id"]
        c.hook = c.get("/api/v1/integrations/sarvam-webhook").json()
        assert c.put("/api/v1/integrations/sarvam-webhook/secret", json={"secret": SIGNING_SECRET}).status_code == 200
        yield c


def post(client, body: bytes, headers="auto", path=None, secret=SIGNING_SECRET):
    h = {"content-type": "application/json"}
    h.update(sarvam_webhook.sign(secret, body) if headers == "auto" else (headers or {}))
    return client.post(path or client.hook["path"], content=body, headers=h)


def until(check, what, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if got := check():
            return got
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


def test_valid_signature_stores_and_scores(client, scored):
    r = post(client, body_of(payload("20261201/h1")))
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["stored"] is True and out["call_id"] == "h1"
    call = client.get(f"/api/v1/calls/{out['id']}").json()
    assert call["source"] == "sarvam" and call["agent_id"] == client.agent and call["customer_number"] == "+15550100"
    assert [(t["role"], t["content"]) for t in call["transcript"]] == [("agent", "Hello, how can I help?"), ("caller", "I lost my card.")]
    assert call["transcript"][0]["indic_text"].startswith("नमस्ते") and call["transcript"][0]["start_time"] is None
    assert call["duration_s"] == 42.5 and call["dynamic_variables"] == {"city": "Pune"}
    assert call["metadata"]["deployment_id"] == "dep-9" and call["metadata"]["channel_direction"] == "inbound"
    until(lambda: out["id"] in scored, "scoring")


def test_signature_good_bad_stale_missing_and_unsigned(client):
    body = body_of(payload("20261201/h2"))
    assert post(client, body, headers={}).status_code == 401 and "stored webhook config" in post(client, body, headers={}).json()["detail"]
    good = sarvam_webhook.sign(SIGNING_SECRET, body)
    assert post(client, body, headers={"Sarvam-Signature": good["Sarvam-Signature"]}).status_code == 401  # no timestamp
    assert post(client, body, headers={"Sarvam-Timestamp": good["Sarvam-Timestamp"]}).status_code == 401  # no signature
    assert post(client, body, headers={"Sarvam-Signature": "sha256=00", "Sarvam-Timestamp": good["Sarvam-Timestamp"]}).status_code == 401
    assert post(client, body, headers={"Sarvam-Signature": "nope", "Sarvam-Timestamp": "abc"}).status_code == 401
    assert post(client, body, secret="whsec_other").status_code == 401
    assert post(client, body + b" ", headers=good).status_code == 401  # tampered body
    wrong_ts = {"Sarvam-Signature": good["Sarvam-Signature"], "Sarvam-Timestamp": str(int(good["Sarvam-Timestamp"]) + 1)}
    assert post(client, body, headers=wrong_ts).status_code == 401  # the timestamp is part of what is signed
    stale = sarvam_webhook.sign(SIGNING_SECRET, body, at=int(time.time()) - 301)
    r = post(client, body, headers=stale)
    assert r.status_code == 401 and "5 minutes" in r.json()["detail"]
    assert post(client, body, headers=sarvam_webhook.sign(SIGNING_SECRET, body, at=int(time.time()) - 290)).status_code == 200
    assert post(client, body, headers=good).status_code == 200  # the plain-signature path, hex in either case
    upper = {"Sarvam-Timestamp": good["Sarvam-Timestamp"], "Sarvam-Signature": "sha256=" + good["Sarvam-Signature"][7:].upper()}
    assert post(client, body, headers=upper).status_code == 200
    with session_scope() as db:
        assert db.scalar(select(func.count()).select_from(CallLog).where(CallLog.external_id == "h2")) == 1


def test_signature_matches_the_documented_construction():
    body = b'{"a":1}'
    import hashlib
    import hmac
    want = hmac.new(b"s3cret", b"1700000000." + body, hashlib.sha256).hexdigest()
    assert sarvam_webhook.sign("s3cret", body, at=1700000000) == {"Sarvam-Timestamp": "1700000000", "Sarvam-Signature": f"sha256={want}"}
    assert sarvam_webhook.signature_problem("s3cret", f"sha256={want}", "1700000000", body, now=1700000100) == ""


def test_unknown_token_is_404(client):
    r = post(client, body_of(payload("20261201/h3")), path=f"/api/v1/hooks/sarvam/{secrets.token_urlsafe(24)}")
    assert r.status_code == 404 and r.json()["detail"] == "Unknown webhook address"


def test_an_elevenlabs_token_does_not_open_the_sarvam_hook(client):
    el = client.get("/api/v1/integrations/elevenlabs-webhook").json()["token"]
    assert post(client, body_of(payload("20261201/h3b")), path=f"/api/v1/hooks/sarvam/{el}").status_code == 404


def test_no_secret_saved_yet_is_401_with_a_message():
    with TestClient(app) as c:
        sign_in(c, f"Sarvam nosecret {secrets.token_hex(3)}")
        path = c.get("/api/v1/integrations/sarvam-webhook").json()["path"]
        r = c.post(path, content=b"{}", headers=sarvam_webhook.sign("x", b"{}"))
        assert r.status_code == 401 and "No Sarvam signing secret" in r.json()["detail"]


def test_unlinked_agent_is_200_and_not_stored(client):
    r = post(client, body_of(payload("20261201/h4", app_id="agent-other")))
    assert r.status_code == 200 and r.json() == {"stored": False, "reason": "no agent linked to agent-other"}
    with session_scope() as db:
        assert db.scalar(select(func.count()).select_from(CallLog).where(CallLog.external_id == "h4")) == 0


def test_bad_bodies(client):
    assert post(client, b"not json").status_code == 400
    assert post(client, b"[1]").status_code == 422
    nameless = post(client, body_of({"app_id": APP_ID}))  # refused, with a 200 so that Sarvam does not retry it
    assert (nameless.status_code, nameless.json()) == (200, {"stored": False, "reason": "missing_external_id"})
    big = b'{"interaction_id": "x", "app_id": "' + b"A" * (3 * 1024 * 1024) + b'"}'
    assert client.post(client.hook["path"], content=big, headers={"content-type": "application/json"}).status_code == 413


def test_empty_transcript_is_not_stored(client):
    r = post(client, body_of(payload("20261201/h5", turns=False)))
    assert r.status_code == 200 and r.json() == {"stored": False, "reason": "no conversation took place"}


def test_webhook_then_sync_and_sync_then_webhook_give_one_row(client, monkeypatch):
    # one interaction, delivered by webhook with its date prefix and listed by Sync with it: same stored id
    first = post(client, body_of(payload("20261201/h6a"))).json()
    assert client.post("/api/v1/credentials", json={"provider": "sarvam_agents", "secret": "sk_t", "meta": {"org_id": "o", "workspace_id": "w"}}).status_code == 200
    listed = [{"interaction_id": "20261201/h6a", "end_datetime": "2026-12-01T10:00:43Z", "start_datetime": "2026-12-01T10:00:00Z"},
              {"interaction_id": "20261201/h6b", "end_datetime": "2026-12-01T11:00:43Z", "start_datetime": "2026-12-01T11:00:00Z"}]

    async def fake(method, url, *, headers=None, params=None, **kw):
        if url.endswith("/interactions"):
            return httpx.Response(200, json={"items": listed, "total": 2, "next_page_uri": ""})
        return httpx.Response(200, json={"messages": [{"turn_id": 1, "role": "assistant", "content": "Hi"}, {"turn_id": 2, "role": "user", "content": "Hello"}]})

    monkeypatch.setattr(sarvam.netguard, "request", fake)
    synced = client.post("/api/v1/calls/sync", json={"agent_id": client.agent, "evaluate": False}).json()
    assert first["id"] not in synced["ids"] and len(synced["ids"]) == 1  # h6b is new; h6a is known
    again = post(client, body_of(payload("20261201/h6b"))).json()  # Sync, then webhook
    assert again["id"] == synced["ids"][0]
    with session_scope() as db:
        assert db.scalar(select(func.count()).select_from(CallLog).where(CallLog.external_id.in_(["h6a", "h6b"]))) == 2
    # the bare id, as docs examples show it, is the same conversation
    assert post(client, body_of(payload("h6a"))).json()["id"] == first["id"]


def test_a_retried_delivery_is_not_scored_twice(client, scored):
    body = body_of(payload("20261201/h7"))
    one = post(client, body).json()["id"]
    until(lambda: one in scored, "scoring")
    two = post(client, body).json()
    time.sleep(0.2)
    assert one == two["id"] and two["duplicate"] is True and scored.count(one) == 1


def test_recording_link_needs_the_credential_and_uses_the_start_date_for_a_bare_id(client):
    first = post(client, body_of(payload("20261201/h8a"))).json()["id"]  # no Sarvam key saved yet: no link
    assert client.post("/api/v1/credentials", json={"provider": "sarvam_agents", "secret": "sk_t", "meta": {"org_id": "o1", "workspace_id": "w1"}}).status_code == 200
    second = post(client, body_of(payload("20261201/h8b"))).json()["id"]
    third = post(client, body_of(payload("h8c"))).json()["id"]
    with session_scope() as db:
        urls = {r.external_id: r.recording_url for r in db.scalars(select(CallLog).where(CallLog.id.in_([first, second, third])))}
    assert urls["h8a"] == ""
    assert urls["h8b"] == f"https://apps.sarvam.ai/api/analytics/v1/o1/w1/{APP_ID}/recordings/20261201%2Fh8b"
    assert urls["h8c"].endswith("/recordings/20261201%2Fh8c")  # date taken from start_datetime (UTC)


def test_the_signing_secret_is_never_returned(client):
    texts = [client.get("/api/v1/integrations/sarvam-webhook").text, client.get("/api/v1/credentials").text,
             client.get("/api/v1/settings").text, client.get(f"/api/v1/agents/{client.agent}").text,
             client.put("/api/v1/integrations/sarvam-webhook/secret", json={"secret": SIGNING_SECRET}).text]
    for t in texts:
        assert SIGNING_SECRET not in t and "secret_enc" not in t
    info = client.get("/api/v1/integrations/sarvam-webhook").json()
    assert info["secret_saved"] is True and info["secret_hint"] == "…WXYZ" and info["secret_saved_at"]
    assert not any(c["provider"] == "sarvam_webhook" for c in client.get("/api/v1/credentials").json())
    assert client.post("/api/v1/credentials", json={"provider": "sarvam_webhook", "secret": "x"}).status_code == 422
    with session_scope() as db:
        assert SIGNING_SECRET not in " ".join(db.scalars(select(Credential.secret_enc).where(Credential.provider == "sarvam_webhook")))


def test_token_is_stable_regeneratable_and_admin_only(client):
    again = client.get("/api/v1/integrations/sarvam-webhook").json()
    assert again["path"] == client.hook["path"] and again["path"].startswith("/api/v1/hooks/sarvam/")
    new = client.post("/api/v1/integrations/sarvam-webhook/token").json()
    assert new["path"] != client.hook["path"] and new["secret_saved"] is True
    assert post(client, body_of(payload("20261201/h10")), path=client.hook["path"]).status_code == 404
    assert post(client, body_of(payload("20261201/h10")), path=new["path"]).status_code == 200


def test_viewers_do_not_see_the_webhook(client):
    org = f"Sarvam members {secrets.token_hex(3)}"
    with TestClient(app) as owner, TestClient(app) as member:
        sign_in(owner, org)
        full = owner.get("/api/v1/integrations/sarvam-webhook").json()
        sign_in(member, org, role="viewer")
        for call in (lambda: member.get("/api/v1/integrations/sarvam-webhook"),
                     lambda: member.put("/api/v1/integrations/sarvam-webhook/secret", json={"secret": "x"}),
                     lambda: member.post("/api/v1/integrations/sarvam-webhook/token")):
            assert call().status_code == 403
        assert owner.get("/api/v1/integrations/sarvam-webhook").json() == full
