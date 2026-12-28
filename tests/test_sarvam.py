# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Sarvam Voice Agents conversation sync. Fixtures are shaped from the API docs (docs.sarvam.ai analytics: interactions,
transcripts, recordings); nothing reaches the network: netguard.request is replaced by a fake Sarvam."""
import httpx
import pytest
from app.services import recording as recording_service
from app.services import scoring
from app import recordings
from app.db import session_scope
from app.integrations import sarvam
from app.integrations.sarvam import SarvamClient, SarvamError
from app.main import app
from app.models import CallLog
from conftest import sign_in
from fastapi.testclient import TestClient
from sqlalchemy import select

ORG, WS, APP = "org_1", "ws_1", "agent-abc"


def item(iid, *, start="2026-12-01T10:00:00+00:00", end="2026-12-01T10:02:05+00:00", **extra):
    return {"interaction_id": iid, "user_contact": "+15550001111", "duration_in_seconds": 125.5, "start_datetime": start,
            "end_datetime": end, "language_name": "Hindi", "channel_type": "phone", "channel_direction": "inbound",
            "is_debug_call": 0, "has_log_issues": 0, "failure_reason": None, "ended_by": "user", "deployment_id": "dep-1",
            "agent_variables": {"city": "Pune"}, "audio_url": "https://undocumented.example/x.wav", **extra}


def turns():
    return [{"turn_id": 2, "role": "user", "content": "Mera card kho gaya.", "language_name": "Hindi"},
            {"turn_id": 1, "role": "assistant", "content": "Namaste, kaise madad karun?", "language_name": "Hindi"},
            {"turn_id": 3, "role": "assistant", "content": "", "language_name": "Hindi"},
            {"turn_id": 4, "role": "assistant", "content": "Main block kar deti hoon.", "language_name": "Hindi"}]


class FakeSarvam:
    """Stands in for netguard.request. Interactions come in pages of `page`; transcripts by interaction id."""

    def __init__(self, items, transcripts=None, page=2):
        self.items, self.transcripts, self.page = items, transcripts or {}, page
        self.calls = []
        self.script = []  # (status, headers) answered first, before the normal answers

    async def __call__(self, method, url, *, headers=None, params=None, **kw):
        self.calls.append((url, dict(headers or {}), dict(params or {})))
        if self.script:
            status, hdrs = self.script.pop(0)
            return httpx.Response(status, headers=hdrs, json={"detail": "no"})
        if url.endswith("/interactions"):
            off = int(params.get("offset", 0))
            rows = self.items[off:off + self.page]
            more = off + self.page < len(self.items)
            return httpx.Response(200, json={"items": rows, "total": len(self.items), "limit": self.page, "offset": off,
                                             "next_page_uri": f"?limit={self.page}&offset={off + self.page}" if more else "", "prev_page_uri": ""})
        iid = url.rsplit("/transcripts/", 1)[1].replace("%2F", "/")
        return httpx.Response(200, json={"interaction_id": iid, "messages": self.transcripts.get(iid, [])})


@pytest.fixture()
def fake(monkeypatch):
    sleeps = []

    async def no_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(sarvam, "_sleep", no_sleep)

    def install(items, transcripts=None, **kw):
        f = FakeSarvam(items, transcripts, **kw)
        f.sleeps = sleeps
        monkeypatch.setattr(sarvam.netguard, "request", f)
        return f
    return install


@pytest.fixture(autouse=True)
def no_background(monkeypatch):
    """Scoring and recording downloads are stubbed: nothing is scored or fetched."""
    monkeypatch.setattr(scoring, "_spawn_eval", lambda call_id: None)
    monkeypatch.setattr(recording_service, "_spawn_recording_fetch", lambda call_id: None)


# mapping


def test_interaction_to_record_maps_roles_fields_and_missing_timings():
    rec = sarvam.interaction_to_record(item("20261201/u1"), sorted(turns(), key=lambda m: m["turn_id"]), "https://apps.sarvam.ai/r")
    assert rec["external_id"] == "u1"  # the date prefix is not part of the stored id
    assert [(t["role"], t["content"]) for t in rec["transcript"]] == [
        ("agent", "Namaste, kaise madad karun?"), ("caller", "Mera card kho gaya."), ("agent", "Main block kar deti hoon.")]  # blank turn dropped
    assert all(t["start_time"] is None and t["end_time"] is None for t in rec["transcript"])
    assert rec["transcript"][0]["language"] == "Hindi"
    assert rec["duration_s"] == 125.5 and rec["customer_number"] == "+15550001111"
    assert rec["ended_reason"] == "user"
    assert rec["call_started_at"].isoformat().startswith("2026-12-01T10:00:00")
    assert rec["dynamic_variables"] == {"city": "Pune"} and rec["latency"] == {}
    assert rec["metadata"]["interaction_id"] == "20261201/u1" and rec["metadata"]["channel_direction"] == "inbound"
    assert rec["metadata"]["is_debug_call"] is False and "audio_url" not in rec and "audio_url" not in rec["metadata"]
    assert rec["recording_url"] == "https://apps.sarvam.ai/r"


def test_failure_reason_wins_and_debug_flag_is_kept_and_odd_fields_are_safe():
    rec = sarvam.interaction_to_record(item("20261201/u2", failure_reason="no_answer", is_debug_call=1, duration_in_seconds=None, user_contact=None,
                                            agent_variables=None, start_datetime=None), [{"turn_id": 1, "role": "user", "content": "hi"}])
    assert rec["ended_reason"] == "no_answer" and rec["metadata"]["is_debug_call"] is True
    assert rec["duration_s"] == 0.0 and rec["customer_number"] == "" and rec["dynamic_variables"] == {} and rec["call_started_at"] is None


def test_no_failure_reason_placeholder_falls_back_to_who_ended_the_call():
    # seen on production 21 Dec: a call that went fine had failure_reason "NO_FAILURE_REASON" and ended_by "AGENT_ENDS"
    rec = sarvam.interaction_to_record(item("20261221/u3", failure_reason="NO_FAILURE_REASON", ended_by="AGENT_ENDS"), [])
    assert rec["ended_reason"] == "AGENT_ENDS"
    assert rec["metadata"]["failure_reason"] == "NO_FAILURE_REASON"  # the raw value stays in the metadata


def test_is_final_and_bare_id_and_sends_key():
    assert sarvam.is_final(item("a")) and not sarvam.is_final(item("a", end=None))
    assert sarvam.bare_id("20261201/u1") == "u1" and sarvam.bare_id("u1") == "u1" and sarvam.bare_id(None) == ""
    link = sarvam.recording_url("o", "w", "a", "20261201/u1")
    assert link == "https://apps.sarvam.ai/api/analytics/v1/o/w/a/recordings/20261201%2Fu1" and sarvam.sends_key(link)
    assert not sarvam.sends_key("https://evil.example/api/analytics/v1/o/w/a/recordings/x")
    assert not sarvam.sends_key("http://apps.sarvam.ai/api/analytics/v1/o/w/a/recordings/x")
    assert not sarvam.sends_key("https://apps.sarvam.ai/api/analytics/v1/o/w/a/interactions")


# client


async def test_interactions_paginate_send_key_only_and_window(fake):
    f = fake([item(f"2026120{i}/u{i}", start=f"2026-12-0{i}T10:00:00+00:00") for i in range(1, 6)])
    out = await SarvamClient("sk_key", ORG, WS).list_interactions(APP)
    assert [r["interaction_id"].split("/")[1] for r in out] == ["u5", "u4", "u3", "u2", "u1"]  # 3 pages, newest first
    assert [c[2]["offset"] for c in f.calls] == [0, 2, 4]
    url, headers, params = f.calls[0]
    assert url == f"https://apps.sarvam.ai/api/analytics/v1/{ORG}/{WS}/{APP}/interactions"
    assert headers["X-API-Key"] == "sk_key" and "authorization" not in {k.lower() for k in headers}
    assert {"start_datetime", "end_datetime"} <= set(params) and params["start_datetime"].endswith("+00:00")


async def test_transcript_is_requested_with_the_slash_encoded_and_sorted(fake):
    f = fake([], {"20261201/u1": turns()})
    msgs = await SarvamClient("k", ORG, WS).get_transcript(APP, "20261201/u1")
    assert f.calls[0][0].endswith("/transcripts/20261201%2Fu1") and [m["turn_id"] for m in msgs] == [1, 2, 3, 4]
    assert await SarvamClient("k", ORG, WS).get_transcript(APP, "20261201/unknown") == []  # unknown id: 200 with no messages


def test_client_needs_org_and_workspace():
    with pytest.raises(SarvamError, match="organization id and workspace id"):
        SarvamClient("k", "", WS)


@pytest.mark.parametrize("status,words", [(401, "rejected the API key"), (403, "org id and workspace id"), (404, "agent's app id"), (422, "agent's app id"), (500, "returned 500")])
async def test_error_statuses_are_clear(fake, status, words):
    f = fake([])
    f.script = [(status, {})]
    with pytest.raises(SarvamError, match=words):
        await SarvamClient("k", ORG, WS).list_interactions(APP)


async def test_429_waits_once_then_succeeds(fake):
    f = fake([item("20261201/u1")], page=10)
    f.script = [(429, {"Retry-After": "7"})]
    assert len(await SarvamClient("k", ORG, WS).list_interactions(APP)) == 1
    assert f.sleeps == [7.0]


async def test_429_twice_stops_with_a_message(fake):
    f = fake([])
    f.script = [(429, {"Retry-After": "999"}), (429, {})]
    with pytest.raises(SarvamError, match="rate-limiting"):
        await SarvamClient("k", ORG, WS).list_interactions(APP)
    assert f.sleeps == [sarvam.MAX_RETRY_WAIT] and len(f.calls) == 2


async def test_unsafe_host_is_refused(monkeypatch):
    async def blocked(*a, **k):
        raise sarvam.netguard.UnsafeURL("resolves to a private address")
    monkeypatch.setattr(sarvam.netguard, "request", blocked)
    with pytest.raises(SarvamError, match="host not used"):
        await SarvamClient("k", ORG, WS).list_interactions(APP)


# the sync endpoint


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c, "Sarvam sync")
        yield c


def make_agent(client, name, **cfg):
    r = client.post("/api/v1/agents", json={"name": name, "provider": "sarvam", "provider_config": {"app_id": APP, **cfg}})
    assert r.status_code == 200, r.text
    return r.json()["id"]


def save_key(client, **meta):
    return client.post("/api/v1/credentials", json={"provider": "sarvam_agents", "secret": "sk_secret_value", "meta": {"org_id": ORG, "workspace_id": WS, **meta}})


def test_credential_validates_ids_and_never_returns_the_key(client):
    assert client.post("/api/v1/credentials", json={"provider": "sarvam_agents", "secret": "sk_x", "meta": {}}).status_code == 422
    assert client.post("/api/v1/credentials", json={"provider": "sarvam_agents", "secret": "sk_x", "meta": {"org_id": "a/b", "workspace_id": WS}}).status_code == 422
    assert save_key(client, app_id="bad id").status_code == 422
    r = save_key(client)
    assert r.status_code == 200 and r.json()["meta"]["org_id"] == ORG and "sk_secret_value" not in r.text
    assert "sarvam_agents" in client.get("/api/v1/settings").json()["options"]["credential_providers"]
    assert "sarvam_secret" not in client.get("/api/v1/credentials").text


def test_agent_needs_an_app_id(client):
    r = client.post("/api/v1/agents", json={"name": "No id", "provider": "sarvam", "provider_config": {}})
    assert r.status_code == 200
    s = client.post("/api/v1/calls/sync", json={"agent_id": r.json()["id"]})
    assert s.status_code == 422 and "Sarvam agent ID" in s.json()["detail"]


def test_sync_imports_dedupes_counts_other_agent_and_keeps_debug_flag(client, fake):
    save_key(client)
    items = [item("20261201/s1", start="2026-12-01T10:00:00+00:00"), item("20261202/s2", start="2026-12-02T10:00:00+00:00", is_debug_call=1),
             item("20261203/s3", start="2026-12-03T10:00:00+00:00", end=None), item("20261204/s4", start="2026-12-04T10:00:00+00:00")]
    f = fake(items, {"20261201/s1": turns(), "20261202/s2": turns()}, page=3)  # s4 has no transcript: not stored
    a = make_agent(client, "Sarvam A")
    r = client.post("/api/v1/calls/sync", json={"agent_id": a, "evaluate": False})
    assert r.status_code == 200, r.text
    assert r.json()["imported"] == 2 and r.json()["skipped_other_agent"] == 0  # s3 still running, s4 empty
    with session_scope() as db:
        rows = db.scalars(select(CallLog).where(CallLog.source == "sarvam", CallLog.external_id.in_(["s1", "s2", "s3", "s4"])).order_by(CallLog.external_id)).all()
        assert [c.external_id for c in rows] == ["s1", "s2"] and all(c.agent_id == a for c in rows)
        assert rows[0].transcript[1]["role"] == "caller" and rows[1].call_metadata["is_debug_call"] is True
        assert rows[0].recording_url == f"https://apps.sarvam.ai/api/analytics/v1/{ORG}/{WS}/{APP}/recordings/20261201%2Fs1"
        assert rows[0].latency == {} and rows[0].customer_number == "+15550001111"
    assert any("/transcripts/20261201%2Fs1" in c[0] for c in f.calls)
    again = client.post("/api/v1/calls/sync", json={"agent_id": a, "evaluate": False}).json()
    assert again["imported"] == 0
    b = make_agent(client, "Sarvam B")
    other = client.post("/api/v1/calls/sync", json={"agent_id": b, "evaluate": False}).json()
    assert other["imported"] == 0 and other["skipped_other_agent"] == 2


def test_sync_limit_takes_newest(client, fake):
    items = [item(f"2026110{i}/n{i}", start=f"2026-11-0{i}T10:00:00+00:00") for i in range(1, 4)]
    f = fake(items, {i["interaction_id"]: turns() for i in items}, page=10)
    a = make_agent(client, "Sarvam newest")
    r = client.post("/api/v1/calls/sync", json={"agent_id": a, "limit": 2, "evaluate": False}).json()
    assert r["imported"] == 2
    assert [c[0].rsplit("/transcripts/", 1)[1] for c in f.calls if "/transcripts/" in c[0]] == ["20261103%2Fn3", "20261102%2Fn2"]


@pytest.mark.parametrize("status,words", [(401, "rejected the API key"), (403, "org id and workspace id")])
def test_sync_errors_come_back_as_424_with_the_message(client, fake, status, words):
    f = fake([])
    f.script = [(status, {})]
    r = client.post("/api/v1/calls/sync", json={"agent_id": make_agent(client, f"Sarvam err {status}")})
    assert r.status_code == 424 and words in r.json()["detail"]


def test_sync_429_is_reported_after_one_wait(client, fake):
    f = fake([])
    f.script = [(429, {"Retry-After": "1"}), (429, {})]
    r = client.post("/api/v1/calls/sync", json={"agent_id": make_agent(client, "Sarvam 429")})
    assert r.status_code == 424 and "rate-limiting" in r.json()["detail"] and f.sleeps == [1.0]


def test_sync_without_a_key_says_so(fake):
    with TestClient(app) as c:
        sign_in(c, "Sarvam no key")
        a = c.post("/api/v1/agents", json={"name": "s", "provider": "sarvam", "provider_config": {"app_id": APP}}).json()["id"]
        r = c.post("/api/v1/calls/sync", json={"agent_id": a})
        assert r.status_code == 422 and "No Sarvam Voice Agents credential" in r.json()["detail"]


def test_prompt_sync_is_not_offered(client):
    a = make_agent(client, "Sarvam nosync")
    assert client.post(f"/api/v1/agents/{a}/sync").status_code == 422


def test_credential_test_uses_app_id_when_present(client, fake):
    f = fake([])
    cred = save_key(client, app_id=APP).json()
    ok = client.post(f"/api/v1/credentials/{cred['id']}/test").json()
    assert ok["ok"] is True and f.calls[-1][2]["limit"] == 1
    f.script = [(403, {})]
    assert client.post(f"/api/v1/credentials/{cred['id']}/test").json()["ok"] is False
    bare = client.post("/api/v1/credentials", json={"provider": "sarvam_agents", "secret": "sk_z", "name": "bare", "meta": {"org_id": ORG, "workspace_id": WS}}).json()
    assert client.post(f"/api/v1/credentials/{bare['id']}/test").json()["ok"] is False


async def test_recording_fetch_sends_the_key_to_the_sarvam_host_only(client, fake, monkeypatch):
    save_key(client)
    fake([item("20261201/r1")], {"20261201/r1": turns()}, page=10)
    a = make_agent(client, "Sarvam rec")
    assert client.post("/api/v1/calls/sync", json={"agent_id": a, "evaluate": False}).json()["imported"] == 1
    with session_scope() as db:
        call_id = db.scalar(select(CallLog.id).where(CallLog.source == "sarvam", CallLog.external_id == "r1"))
    seen = {}
    wav = b"RIFF" + (4000).to_bytes(4, "little") + b"WAVE" + b"data" + (4000).to_bytes(4, "little") + b"\0" * 4000

    async def download(url, headers=None):
        seen["url"], seen["headers"] = url, headers
        return wav

    monkeypatch.setattr(recordings, "download", download)
    uri = await recording_service._fetch_recording(call_id)
    assert uri and seen["url"].endswith("/recordings/20261201%2Fr1") and seen["headers"] == {"X-API-Key": "sk_secret_value"}
