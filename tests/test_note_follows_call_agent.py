# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""an SME note follows its conversation's agent.

A note written on an unlinked conversation used to keep agent_id=null after the conversation was linked, so the loop
and memory (which read notes by agent) never saw it. Linking, moving or unlinking the conversation, through PATCH
/calls/{id} or a repeat /calls/add with the same external_id, now moves its notes too; a one-off script corrects
notes already out of step."""
import importlib.util
import secrets
from pathlib import Path

import pytest
from app import call_link
from app.db import session_scope
from app.main import app
from app.models import CallLog, SmeNote
from fastapi.testclient import TestClient
from conftest import needs_script, sign_in

TRANSCRIPT = [{"role": "agent", "content": "Hello, how can I help?"}, {"role": "caller", "content": "Checking my balance."}]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c, "Note follows call agent")
        yield c


def make_agent(client, name="Agent"):
    return client.post("/api/v1/agents", json={"name": f"{name} {secrets.token_hex(3)}", "provider": "vapi", "description": "x"}).json()["id"]


def add_call(client, external_id, agent_id=None):
    data = {"transcript": "Agent: Hello, how can I help?\nCaller: Checking my balance.", "external_id": external_id, "evaluate": "false"}
    if agent_id:
        data["agent_id"] = str(agent_id)
    r = client.post("/api/v1/calls/add", data=data)
    assert r.status_code == 200, r.text
    return r.json()["id"]


def note_agents(client, call_id):
    return [n["agent_id"] for n in client.get(f"/api/v1/calls/{call_id}/sme").json()["notes"]]


def test_notes_follow_patch(client):
    a, b = make_agent(client, "A"), make_agent(client, "B")
    call = add_call(client, f"n-{secrets.token_hex(4)}")
    for reason in ("Quoted policy to a caller in hardship.", "Never offered a payment plan."):
        assert client.post(f"/api/v1/calls/{call}/sme", json={"reason": reason}).status_code == 200
    assert note_agents(client, call) == [None, None]

    assert client.patch(f"/api/v1/calls/{call}", json={"agent_id": a}).status_code == 200
    assert note_agents(client, call) == [a, a]
    listed = client.get("/api/v1/sme/notes", params={"agent_id": a}).json()
    assert listed["total"] == 2 and {n["agent_name"] for n in listed["items"]} != {""}
    assert client.get("/api/v1/memories", params={"agent_id": a}).json()["notes"] == 2

    client.patch(f"/api/v1/calls/{call}", json={"agent_id": b})
    assert note_agents(client, call) == [b, b]
    assert client.get("/api/v1/sme/notes", params={"agent_id": a}).json()["total"] == 0

    client.patch(f"/api/v1/calls/{call}", json={"agent_id": None})
    assert note_agents(client, call) == [None, None]


def test_notes_follow_a_repeat_add(client):
    """The old workaround: sending the transcript again with the same external_id and an agent links the call."""
    a = make_agent(client)
    ext = f"n-{secrets.token_hex(4)}"
    call = add_call(client, ext)
    client.post(f"/api/v1/calls/{call}/sme", json={"reason": "Talked over the caller."})
    assert add_call(client, ext, a) == call
    assert note_agents(client, call) == [a]
    assert client.get("/api/v1/sme/notes", params={"agent_id": a}).json()["total"] == 1


def _script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "sync_note_agents.py"
    spec = importlib.util.spec_from_file_location("sync_note_agents", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@needs_script("sync_note_agents.py")
def test_backfill_corrects_notes_out_of_step(client, capsys):
    a, b = make_agent(client, "A"), make_agent(client, "B")
    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    with session_scope() as db:  # as left by the bug: notes kept the agent the call had when they were written
        calls = []
        for agent_id, note_agent in ((a, None), (a, None), (b, a), (None, b), (a, a)):
            c = CallLog(project_id=project_id, agent_id=agent_id, source="api", external_id=f"bf-{secrets.token_hex(4)}", status="completed",
                        transcript=TRANSCRIPT)
            db.add(c)
            db.flush()
            db.add(SmeNote(project_id=project_id, agent_id=note_agent, call_log_id=c.id, reason="Bad call."))
            calls.append(c.id)

    with session_scope() as db:
        report = call_link.sync_note_agents(db, dry_run=True)
    assert report[project_id] == 4
    with session_scope() as db:  # a dry run writes nothing
        assert db.query(SmeNote).filter(SmeNote.call_log_id == calls[0]).one().agent_id is None

    script = _script()
    script.main(["--dry-run"])
    assert f"project {project_id}: 4 notes" in capsys.readouterr().out

    script.main([])
    out = capsys.readouterr().out
    assert f"project {project_id}: 4 notes" in out
    with session_scope() as db:
        got = [db.query(SmeNote).filter(SmeNote.call_log_id == c).one().agent_id for c in calls]
    assert got == [a, a, b, None, a]

    with session_scope() as db:  # idempotent
        assert call_link.sync_note_agents(db).get(project_id, 0) == 0
    script.main([])
    assert "nothing to change" in capsys.readouterr().out
