# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""An expert's note goes round the loop on its own word: on a UAT call, and when the model can quote nothing for it."""
import secrets

import pytest
from app.services import loop_jobs
from app import fixer
from app.db import session_scope
from app.main import app
from app.models import CallLog, Issue, Metric, Score
from fastapi.testclient import TestClient
from conftest import sign_in

SEEN: list[list[str]] = []


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c)
        # a project of its own, so the agents made here do not show up in other tests' lists
        sign_in(c, f"Notes {secrets.token_hex(3)}")
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
        yield c


def test_a_note_becomes_a_root_cause_without_a_quote_and_on_a_uat_call(client, monkeypatch):
    async def nothing_to_quote(call, failed, llm, open_causes, guidance=""):
        SEEN.append([f["metric_name"] for f in failed])
        return []

    monkeypatch.setattr(fixer, "diagnose", nothing_to_quote)
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    created = client.post("/api/v1/agents", json={"name": f"Notes {secrets.token_hex(3)}", "provider": "vapi", "description": "Collect dues."})
    assert created.status_code == 200, created.text
    agent = created.json()
    transcript = [{"role": "agent", "content": "Hello.", "start_time": 0, "end_time": 1}, {"role": "caller", "content": "Hi.", "start_time": 2, "end_time": 3}]
    with session_scope() as db:
        other = Metric(project_id=pid, agent_id=agent["id"], name=f"Other {secrets.token_hex(3)}", slug=f"o_{secrets.token_hex(4)}", type="llm_judge", eval_type="binary", prompt="x {{transcript}}")
        live = CallLog(project_id=pid, agent_id=agent["id"], source="api", external_id=f"live-{secrets.token_hex(3)}", transcript=transcript, success=True)
        uat = CallLog(project_id=pid, agent_id=agent["id"], source="api", external_id=f"uat-{secrets.token_hex(3)}", transcript=transcript, success=False, environment="uat")
        db.add_all([other, live, uat])
        db.flush()
        db.add(Score(project_id=pid, call_log_id=uat.id, metric_id=other.id, metric_name=other.name, metric_slug=other.slug, metric_type="llm_judge", eval_type="binary", status="ok", value=False, passed=False))
        live_id, uat_id, other_name = live.id, uat.id, other.name

    assert client.post(f"/api/v1/calls/{live_id}/sme", json={"reason": "hbhjbjhbjh"}).status_code == 200
    assert client.post(f"/api/v1/calls/{uat_id}/sme", json={"reason": "Identity was not confirmed before the dues were read out."}).status_code == 200
    r = client.post(f"/api/v1/agents/{agent['id']}/loop/diagnose", json={"call_ids": [live_id, uat_id]})
    assert r.status_code == 200, r.text

    # the draft's own UAT failure is not sent for diagnosis; only the expert check is
    assert all(other_name not in names for names in SEEN) and len(SEEN) == 2
    with session_scope() as db:
        issues = db.query(Issue).filter(Issue.agent_id == agent["id"]).all()
        assert sorted(i.title for i in issues) == ["Identity was not confirmed before the dues were read out", "hbhjbjhbjh"]
        assert {e["call_id"] for i in issues for e in i.evidence} == {live_id, uat_id}
        assert all(i.metric_id and i.status == "open" for i in issues)
    notes = client.get("/api/v1/sme/notes", params={"agent_id": agent["id"]}).json()["items"]
    assert len(notes) == 2 and all(n["issue"] for n in notes)


def test_saving_a_note_starts_no_analysis(client, monkeypatch):
    """a note only marks the conversation failed. Finding its root cause is paid model work (and may set off the
    automatic fix chain), so it runs only when someone asks for it: saving a note calls no model and starts no job."""

    ran: list[str] = []

    async def diagnose(*a, **k):
        ran.append("diagnose")
        return []

    async def run_diagnose(*a, **k):
        ran.append("run_diagnose")

    monkeypatch.setattr(fixer, "diagnose", diagnose)
    monkeypatch.setattr(loop_jobs, "run_diagnose", run_diagnose)
    monkeypatch.setattr(loop_jobs, "start_auto", lambda *a, **k: ran.append("start_auto"))
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    agent = client.post("/api/v1/agents", json={"name": f"Quiet {secrets.token_hex(3)}", "provider": "vapi", "description": "Collect dues."}).json()
    with session_scope() as db:
        call = CallLog(project_id=pid, agent_id=agent["id"], source="api", external_id=f"q-{secrets.token_hex(3)}",
                       transcript=[{"role": "agent", "content": "Hello."}], success=True)
        db.add(call)
        db.flush()
        call_id = call.id

    r = client.post(f"/api/v1/calls/{call_id}/sme", json={"reason": "Read the dues out before confirming who it was."})
    assert r.status_code == 200, r.text
    assert r.json()["success"] is False  # the note fails the conversation
    assert ran == []
    with session_scope() as db:
        assert db.query(Issue).filter(Issue.agent_id == agent["id"]).count() == 0
    loop = client.get(f"/api/v1/agents/{agent['id']}/loop").json()
    assert not (loop.get("jobs") or {}).get("diagnose")
    # the note waits for a person: no root cause yet, and its next step is to find one
    note = client.get(f"/api/v1/calls/{call_id}/sme").json()["notes"][0]
    assert note["issue"] is None and note["progress"]
