# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Kore.ai Agent Platform conversation sync. Fixtures are shaped from the API docs; nothing reaches the network:
netguard.request is replaced by a fake Kore.ai."""
import httpx
import pytest
from app.config import settings
from app.db import session_scope
from app.integrations import koreai
from app.integrations.koreai import KoreAIClient, KoreAIError
from app.main import app
from app.models import Agent, CallLog
from conftest import sign_in
from fastapi.testclient import TestClient
from sqlalchemy import select

PROJECT = "proj_abc123"


def session(sid, *, created="2026-12-01T10:00:00Z", ended="2026-12-01T10:02:05Z", status="completed", containment="contained",
            channel_type="voice", **extra):
    return {"id": sid, "channel": "voice", "channelType": channel_type, "status": status, "containmentType": containment,
            "channelUId": "+15550001111", "createdAt": created, "endedAt": ended, "durationMs": 125000,
            "environment": "production", "voice": {"mos": 4.2, "e2eLatencyMs": None}, **extra}


def msg(sid, role, content, ts, seq=0, agent="Front desk", **extra):
    return {"id": f"{sid}-{seq}", "sessionId": sid, "type": "incoming" if role == "user" else "outgoing", "role": role,
            "content": content, "timestamp": ts, "sequence": seq, "agentName": None if role == "user" else agent, **extra}


def convo(sid):
    return [
        msg(sid, "assistant", "Thanks for calling.", "2026-12-01T10:00:02Z", 1),
        msg(sid, "user", "I lost my card.", "2026-12-01T10:00:07Z", 2),
        msg(sid, "tool", "{\"blocked\": true}", "2026-12-01T10:00:08Z", 3),
        msg(sid, "system", "internal", "2026-12-01T10:00:08Z", 4),
        msg(sid, "assistant", "I can block it now.", "2026-12-01T10:00:12.500Z", 5),
    ]


class FakeKore:
    """Stands in for netguard.request. Sessions come in pages of `page`; messages in pages of `mpage`."""

    def __init__(self, sessions, messages, page=2, mpage=3):
        self.sessions, self.messages, self.page, self.mpage = sessions, messages, page, mpage
        self.calls = []
        self.script = []  # status codes to answer first (with headers), before the normal answers

    async def __call__(self, method, url, *, headers=None, params=None, **kw):
        self.calls.append((url, dict(headers or {}), dict(params or {})))
        if self.script:
            status, hdrs = self.script.pop(0)
            return httpx.Response(status, headers=hdrs, json={"success": False, "error": {"code": "X", "message": "no"}})
        if url.endswith("/sessions"):
            off = int(params.get("offset", 0))
            rows = self.sessions[off:off + self.page]
            if params.get("channelType") == "voice":
                rows = [r for r in rows]  # the server filters; the client also checks
            return httpx.Response(200, json={"success": True, "sessions": rows, "total": len(self.sessions), "offset": off,
                                             "limit": self.page, "hasMore": off + self.page < len(self.sessions)})
        ids = params["sessionIds"].split(",")
        rows = [m for m in self.messages if m["sessionId"] in ids]
        start = int(params["cursor"]) if params.get("cursor") else 0
        part = rows[start:start + self.mpage]
        more = start + self.mpage < len(rows)
        return httpx.Response(200, json={"success": True, "messages": part, "hasMore": more, "nextCursor": str(start + self.mpage) if more else None})


@pytest.fixture()
def fake(monkeypatch):
    sleeps = []

    async def no_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(koreai, "_sleep", no_sleep)

    def install(sessions, messages, **kw):
        f = FakeKore(sessions, messages, **kw)
        f.sleeps = sleeps
        monkeypatch.setattr(koreai.netguard, "request", f)
        return f
    return install


# mapping


def test_session_to_record_maps_roles_timings_and_status():
    rec = koreai.session_to_record(session("s1", containment="escalated", status="escalated"), convo("s1"))
    assert rec["external_id"] == "s1"
    assert [(t["role"], t["content"]) for t in rec["transcript"]] == [
        ("agent", "Thanks for calling."), ("caller", "I lost my card."), ("agent", "I can block it now.")]  # tool/system skipped
    assert [t["start_time"] for t in rec["transcript"]] == [2.0, 7.0, 12.5]
    assert all(t["end_time"] is None for t in rec["transcript"])  # send times only: no invented latency
    assert rec["duration_s"] == 125.0
    assert rec["ended_reason"] == "escalated"
    assert rec["customer_number"] == "+15550001111"
    assert rec["call_started_at"].isoformat().startswith("2026-12-01T10:00:00")
    assert rec["latency"] == {} and "recording_url" not in rec
    assert rec["metadata"]["agent_names"] == ["Front desk"] and rec["metadata"]["voice_quality"] == {"mos": 4.2}


def test_ended_reason_falls_back_to_status_and_handles_odd_fields():
    rec = koreai.session_to_record({"id": "s2", "status": "failed", "durationMs": None, "createdAt": None}, [msg("s2", "user", "hi", "2026-12-01T10:00:01Z")])
    assert rec["ended_reason"] == "failed" and rec["duration_s"] == 0.0 and rec["transcript"][0]["start_time"] == 0.0


def test_messages_out_of_order_are_sorted_by_time_then_sequence():
    ms = list(reversed(convo("s1")))
    rec = koreai.session_to_record(session("s1"), ms)
    assert [t["content"] for t in rec["transcript"]][0] == "Thanks for calling."


def test_is_final():
    assert koreai.is_final(session("a"))
    assert not koreai.is_final(session("a", ended=None))
    assert not koreai.is_final(session("a", status="active"))


def test_normalize_host():
    assert koreai.normalize_host("") == "https://agents.kore.ai"
    assert koreai.normalize_host("eu.agents.example.com/") == "https://eu.agents.example.com"
    assert koreai.normalize_host("https://k.example.com:8443/api") == "https://k.example.com:8443"
    for bad in ("http://agents.kore.ai", "https://u:p@agents.kore.ai"):
        with pytest.raises(ValueError):
            koreai.normalize_host(bad)


# client


async def test_sessions_paginate_by_offset_and_send_voice_filter_and_key_only(fake):
    f = fake([session(f"s{i}", created=f"2026-12-0{i + 1}T10:00:00Z") for i in range(5)], [])
    out = await KoreAIClient("abl_key", "https://agents.example.com").list_sessions(PROJECT, environment="production")
    assert [s["id"] for s in out] == ["s4", "s3", "s2", "s1", "s0"]  # all 3 pages, newest first
    assert [c[2]["offset"] for c in f.calls] == [0, 2, 4]
    url, headers, params = f.calls[0]
    assert url == f"https://agents.example.com/api/public/analytics/projects/{PROJECT}/sessions"
    assert params["channelType"] == "voice" and params["environment"] == "production" and "fromDate" in params and "toDate" in params
    assert headers["x-api-key"] == "abl_key" and not {k.lower() for k in headers} & {"authorization"}


async def test_non_voice_sessions_are_dropped_even_if_the_server_returns_them(fake):
    fake([session("v"), session("c", channel_type="messaging"), session("n", channel_type=None)], [], page=10)
    out = await KoreAIClient("k").list_sessions(PROJECT)
    assert [s["id"] for s in out] == ["v"]


async def test_messages_follow_the_cursor_and_chunk_session_ids(fake, monkeypatch):
    monkeypatch.setattr(koreai, "SESSION_CHUNK", 2)
    f = fake([], convo("a") + convo("b") + convo("c"), mpage=4)
    out = await KoreAIClient("k").list_messages(PROJECT, ["a", "b", "c"])
    assert len(out) == 15
    assert [c[2].get("cursor") for c in f.calls] == [None, "4", "8", None, "4"]  # a+b (10 messages): 3 pages by cursor; c (5): 2 pages
    assert f.calls[0][2]["sessionIds"] == "a,b" and f.calls[-1][2]["sessionIds"] == "c"


@pytest.mark.parametrize("status,words", [(401, "rejected the API key"), (403, "session:read"), (404, "project id")])
async def test_auth_and_scope_errors_are_clear(fake, status, words):
    f = fake([], [])
    f.script = [(status, {})]
    with pytest.raises(KoreAIError, match=words):
        await KoreAIClient("k").list_sessions(PROJECT)


async def test_429_waits_once_then_succeeds(fake):
    f = fake([session("s")], [], page=10)
    f.script = [(429, {"Retry-After": "7"})]
    assert len(await KoreAIClient("k").list_sessions(PROJECT)) == 1
    assert f.sleeps == [7.0]


async def test_429_twice_stops_with_a_message(fake):
    f = fake([], [])
    f.script = [(429, {"Retry-After": "999"}), (429, {})]
    with pytest.raises(KoreAIError, match="rate-limiting"):
        await KoreAIClient("k").list_sessions(PROJECT)
    assert f.sleeps == [koreai.MAX_RETRY_WAIT] and len(f.calls) == 2


async def test_unsafe_host_is_refused(monkeypatch):
    async def blocked(*a, **k):
        raise koreai.netguard.UnsafeURL("resolves to a private address")
    monkeypatch.setattr(koreai.netguard, "request", blocked)
    with pytest.raises(KoreAIError, match="host not used"):
        await KoreAIClient("k", "https://internal.example.com").list_sessions(PROJECT)


# the sync endpoint


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c, "Kore sync")
        yield c


def make_agent(client, name, **cfg):
    r = client.post("/api/v1/agents", json={"name": name, "provider": "koreai", "provider_config": {"project_id": PROJECT, **cfg}})
    assert r.status_code == 200, r.text
    return r.json()["id"]


def test_credential_validates_and_normalizes_host(client, monkeypatch):
    monkeypatch.setattr(settings, "allow_private_provider_urls", False)
    assert client.post("/api/v1/credentials", json={"provider": "koreai", "secret": "abl_x", "meta": {"host": "http://agents.kore.ai"}}).status_code == 422
    assert client.post("/api/v1/credentials", json={"provider": "koreai", "secret": "abl_x", "meta": {"host": "https://127.0.0.1"}}).status_code == 422
    r = client.post("/api/v1/credentials", json={"provider": "koreai", "secret": "abl_x", "meta": {}})
    assert r.status_code == 200 and r.json()["meta"]["host"] == "https://agents.kore.ai"
    assert "koreai" in client.get("/api/v1/settings").json()["options"]["credential_providers"]


def test_agent_needs_a_project_id(client):
    r = client.post("/api/v1/agents", json={"name": "No id", "provider": "koreai", "provider_config": {}})
    assert r.status_code == 200
    s = client.post("/api/v1/calls/sync", json={"agent_id": r.json()["id"]})
    assert s.status_code == 422 and "Kore.ai project ID" in s.json()["detail"]


def test_sync_imports_dedupes_and_counts_other_agent(client, fake):
    client.post("/api/v1/credentials", json={"provider": "koreai", "secret": "abl_x", "meta": {}})
    sessions = [session("k1", created="2026-12-01T10:00:00Z"), session("k2", created="2026-12-02T10:00:00Z"),
                session("k3", created="2026-12-03T10:00:00Z", ended=None, status="active"), session("k4", channel_type="messaging")]
    fake(sessions, convo("k1") + convo("k2"))
    a = make_agent(client, "Kore A")
    r = client.post("/api/v1/calls/sync", json={"agent_id": a, "evaluate": False})
    assert r.status_code == 200, r.text
    assert r.json()["imported"] == 2 and r.json()["skipped_other_agent"] == 0  # k3 still running, k4 not voice
    with session_scope() as db:
        rows = db.scalars(select(CallLog).where(CallLog.source == "koreai").order_by(CallLog.external_id)).all()
        assert [c.external_id for c in rows] == ["k1", "k2"] and all(c.agent_id == a for c in rows)
        assert rows[0].transcript[1]["role"] == "caller" and rows[0].recording_url == ""
    again = client.post("/api/v1/calls/sync", json={"agent_id": a, "evaluate": False}).json()
    assert again["imported"] == 0
    b = make_agent(client, "Kore B")
    other = client.post("/api/v1/calls/sync", json={"agent_id": b, "evaluate": False}).json()
    assert other["imported"] == 0 and other["skipped_other_agent"] == 2


def test_sync_limit_takes_newest_and_agent_name_filters(client, fake):
    sessions = [session(f"n{i}", created=f"2026-11-0{i}T10:00:00Z") for i in range(1, 4)]
    messages = convo("n1") + convo("n2") + [{**m, "agentName": "Billing"} for m in convo("n3")]
    f = fake(sessions, messages, page=10)
    a = make_agent(client, "Kore newest", agent_name="front DESK")
    r = client.post("/api/v1/calls/sync", json={"agent_id": a, "limit": 2, "evaluate": False}).json()
    assert r["imported"] == 1  # newest two are n3 (Billing, dropped by the name filter) and n2
    assert f.calls[-1][2]["sessionIds"].split(",") == ["n3", "n2"]
    with session_scope() as db:
        assert db.scalars(select(CallLog.external_id).where(CallLog.external_id.in_(["n1", "n2", "n3"]))).all() == ["n2"]


def test_sync_errors_come_back_as_424_with_the_message(client, fake):
    f = fake([], [])
    f.script = [(401, {})]
    a = make_agent(client, "Kore err")
    r = client.post("/api/v1/calls/sync", json={"agent_id": a})
    assert r.status_code == 424 and "rejected the API key" in r.json()["detail"]


def test_sync_without_a_key_says_so(fake):
    with TestClient(app) as c:
        sign_in(c, "Kore no key")
        a = c.post("/api/v1/agents", json={"name": "k", "provider": "koreai", "provider_config": {"project_id": PROJECT}}).json()["id"]
        r = c.post("/api/v1/calls/sync", json={"agent_id": a})
        assert r.status_code == 422 and "No Kore.ai credential" in r.json()["detail"]


def test_prompt_sync_is_not_offered(client):
    a = make_agent(client, "Kore nosync")
    r = client.post(f"/api/v1/agents/{a}/sync")
    assert r.status_code == 422
    assert client.get("/api/v1/agents").status_code == 200
    assert Agent  # model import used above only for typing clarity


def test_credential_test_uses_project_id_when_present(client, fake):
    f = fake([], [])
    cred = client.post("/api/v1/credentials", json={"provider": "koreai", "secret": "abl_y", "name": "tested", "meta": {"project_id": PROJECT}}).json()
    ok = client.post(f"/api/v1/credentials/{cred['id']}/test").json()
    assert ok["ok"] is True and f.calls[-1][2]["limit"] == 1
    f.script = [(403, {})]
    assert client.post(f"/api/v1/credentials/{cred['id']}/test").json()["ok"] is False
    bare = client.post("/api/v1/credentials", json={"provider": "koreai", "secret": "abl_z", "name": "bare", "meta": {}}).json()
    assert client.post(f"/api/v1/credentials/{bare['id']}/test").json()["ok"] is False
