"""A root cause goes on to a fix, a replay and UAT without a click, and stops before release."""
import asyncio
import secrets

import pytest
from app.services import loop_jobs
from app import fixer
from app.config import settings
from app.db import session_scope
from app.main import app
from app.models import CallLog, Issue
from fastapi.testclient import TestClient
from conftest import sign_in


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c)
        sign_in(c, f"Auto {secrets.token_hex(3)}")
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
        yield c


def test_a_new_root_cause_is_fixed_replayed_and_sent_to_uat(client, monkeypatch):
    async def nothing_to_quote(call, failed, llm, open_causes, guidance=""):
        return []

    started: list[tuple[int, int]] = []
    monkeypatch.setattr(fixer, "diagnose", nothing_to_quote)
    monkeypatch.setattr(settings, "loop_auto", True)
    monkeypatch.setattr(loop_jobs, "start_auto", lambda agent_id, project_id: started.append((agent_id, project_id)) or True)
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    agent = client.post("/api/v1/agents", json={"name": f"Auto {secrets.token_hex(3)}", "provider": "vapi", "description": "Collect dues."}).json()
    transcript = [{"role": "agent", "content": "Your balance is 4,000 rupees.", "start_time": 0, "end_time": 1}, {"role": "caller", "content": "Who is this?", "start_time": 2, "end_time": 3}]
    with session_scope() as db:
        call = CallLog(project_id=pid, agent_id=agent["id"], source="api", external_id=f"live-{secrets.token_hex(3)}", transcript=transcript, success=True)
        db.add(call)
        db.flush()
        call_id = call.id
    assert client.post(f"/api/v1/calls/{call_id}/sme", json={"reason": "Identity was not confirmed before the balance was read out."}).status_code == 200

    # finding the root cause is what starts the chain
    assert client.post(f"/api/v1/agents/{agent['id']}/loop/diagnose", json={"call_ids": [call_id]}).status_code == 200
    assert started == [(agent["id"], pid)]
    with session_scope() as db:
        issue = db.query(Issue).filter(Issue.agent_id == agent["id"]).one()
        issue_id, cause = issue.id, issue.cause
    hunk = {"target": "prompt", "before": "", "after": "Confirm the caller's identity before reading any balance.", "why": "The balance was read out before identity was confirmed."}

    async def propose(prompt, issues, llm, guidance="", findings="", first_message=""):
        return [{"issue_id": i.id, **hunk} for i in issues], "Confirm identity first."

    async def replay(db, calls, controls, issues, prompt, llm, first_message=""):
        rows = [{"issue_id": i.id, "title": i.title, "passed": len(i.evidence), "total": len(i.evidence), "failing": []} for i in issues]
        return {"call_ids": [c.id for c in calls], "control_ids": [c.id for c in controls], "rows": rows,
                "controls": {"passed": len(controls), "total": len(controls), "regressions": []}}

    monkeypatch.setattr(fixer, "propose", propose)
    monkeypatch.setattr(fixer, "test", replay)

    out = asyncio.run(loop_jobs.auto_chain(agent["id"], pid))
    assert out["state"] == "done" and "ready to release" in out["text"], out
    data = client.get(f"/api/v1/agents/{agent['id']}/loop").json()
    draft = data["versions"][-1]
    assert draft["status"] == "draft" and draft["issue_ids"] == [issue_id] and draft["green"] and draft["uat_status"] == "passed"
    assert next(i for i in data["issues"] if i["id"] == issue_id)["stage"] == "release"  # drafted, replayed, through UAT; not released
    assert data["auto"]["state"] == "done"

    # nothing is left without a draft, so a second run changes nothing
    again = asyncio.run(loop_jobs.auto_chain(agent["id"], pid))
    assert again["text"] == "Every open root cause already has a draft"
    assert len(client.get(f"/api/v1/agents/{agent['id']}/loop").json()["versions"]) == len(data["versions"])
