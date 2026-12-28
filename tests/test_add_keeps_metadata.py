# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A repeat /calls/add for the same external_id merges its metadata into what the call has, instead of replacing it.

Replacing it dropped what the server keeps there (`loop_examined`, `linked_at`, `moved_from` of a move between agents,
`stt_debug` of a mono transcription), and a repeat naming another agent ran `call_link.agent_changed` on the emptied
metadata, so the move could not see or keep the call's diagnosis. The sender's own keys still update; it cannot set the
server's keys."""
import json
import secrets

import pytest
from app import call_link
from app.db import session_scope
from app.main import app
from app.models import CallLog
from conftest import sign_in
from fastapi.testclient import TestClient

TRANSCRIPT = json.dumps([{"role": "agent", "content": "Hello, how can I help?"}, {"role": "caller", "content": "My balance."}])
KEPT = {"loop_examined": "2026-12-16T10:00:00+00:00", "linked_at": "2026-12-16T09:00:00+00:00",
        "moved_from": {"7": {"loop_examined": "x", "linked_at": None, "evidence": []}}, "stt_debug": {"fallback": {"reason": "", "used": False}}}


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, f"Add keeps metadata {secrets.token_hex(3)}")
        c.agents = [c.post("/api/v1/agents", json={"name": f"A{i} {secrets.token_hex(3)}", "provider": "vapi", "description": "x"}).json()["id"]
                    for i in range(2)]
        yield c


def add(client, agent_id, metadata):
    r = client.post("/api/v1/calls/add", data={"external_id": "repeat-1", "transcript": TRANSCRIPT, "agent_id": str(agent_id),
                                               "evaluate": "false", "metadata": json.dumps(metadata)})
    assert r.status_code == 200, r.text
    return r.json()["id"]


def meta(cid):
    with session_scope() as db:
        return dict(db.get(CallLog, cid).call_metadata or {})


def keep(cid):
    with session_scope() as db:
        call = db.get(CallLog, cid)
        call.call_metadata = {**(call.call_metadata or {}), **KEPT}


def test_a_repeat_for_the_same_agent_keeps_the_servers_keys(client):
    cid = add(client, client.agents[0], {"queue": "front", "tier": "gold"})
    keep(cid)
    assert add(client, client.agents[0], {"queue": "back", "loop_examined": None, "stt_debug": "forged"}) == cid
    got = meta(cid)
    assert got["queue"] == "back" and got["tier"] == "gold"  # the sender's keys update and merge
    assert {k: got[k] for k in KEPT} == KEPT  # the server's keys survive, and cannot be set by the sender


def test_a_repeat_naming_another_agent_moves_the_call_with_its_metadata(client, monkeypatch):
    seen = []
    real = call_link.agent_changed

    def spy(db, call, before):
        seen.append((before, dict(call.call_metadata or {})))
        return real(db, call, before)

    monkeypatch.setattr(call_link, "agent_changed", spy)
    cid = add(client, client.agents[0], {"queue": "front"})
    keep(cid)
    add(client, client.agents[1], {"queue": "back"})
    (before, at_move), = seen
    assert before == client.agents[0]
    assert {k: at_move[k] for k in KEPT} == KEPT and at_move["queue"] == "back"  # the move sees the real state
    got = meta(cid)
    # what the call carried survives; the move adds what it took from the agent it left (call_link.agent_changed)
    for agent, taken in KEPT["moved_from"].items():
        assert got["moved_from"][agent] == taken
    assert str(client.agents[0]) in got["moved_from"]
    assert got["stt_debug"] == KEPT["stt_debug"] and got["queue"] == "back"
