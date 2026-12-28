# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""before "Analyze failures" spends anything, the page can say how many failing conversations it will read
and roughly how many model calls that takes, and whether the automatic chain may go on from there. The person can cap
the run to the newest N."""
import secrets

import pytest
from app.services import loop_jobs
from app import fixer
from app.config import settings
from app.db import session_scope
from app.main import app
from app.models import CallLog, Metric, Score
from fastapi.testclient import TestClient
from conftest import sign_in


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c)
        sign_in(c, f"Estimate {secrets.token_hex(3)}")
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
        yield c


def _agent_with_failures(client, n: int) -> tuple[int, list[int]]:
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    agent = client.post("/api/v1/agents", json={"name": f"Est {secrets.token_hex(3)}", "provider": "vapi", "description": "Answer fee questions."}).json()
    ids = []
    with session_scope() as db:
        m = Metric(project_id=pid, agent_id=agent["id"], name="Exact fees", slug=f"m_{secrets.token_hex(4)}", type="llm_judge", eval_type="binary",
                   prompt="Exact fees?\n\n{{transcript}}", pass_condition={"op": "==", "value": True})
        db.add(m)
        db.flush()
        for _ in range(n):
            call = CallLog(project_id=pid, agent_id=agent["id"], source="seed", external_id=f"e-{secrets.token_hex(4)}", status="completed", success=False,
                           transcript=[{"role": "caller", "content": "What are the fees?"}, {"role": "agent", "content": "Some fees apply."}])
            db.add(call)
            db.flush()
            db.add(Score(project_id=pid, call_log_id=call.id, metric_id=m.id, metric_name=m.name, metric_type="llm_judge", eval_type="binary",
                         status="ok", value=False, passed=False))
            ids.append(call.id)
    return agent["id"], ids


def test_the_estimate_says_what_analyze_reads_and_roughly_what_it_costs(client, monkeypatch):
    monkeypatch.setattr(settings, "loop_auto", True)
    agent_id, _ = _agent_with_failures(client, 3)
    e = client.get(f"/api/v1/agents/{agent_id}/loop/diagnose/estimate").json()
    assert e["conversations"] == 3 and e["failing"] == 3 and e["batch"] == loop_jobs.DIAGNOSE_BATCH
    # one diagnosis per conversation, plus at most one call that groups what was found with the open root causes
    assert e["model_calls"] == {"min": 0, "max": 4}
    assert e["auto"] is True  # the chain may follow, and the page says so

    capped = client.get(f"/api/v1/agents/{agent_id}/loop/diagnose/estimate", params={"limit": 2}).json()
    assert capped["conversations"] == 2 and capped["failing"] == 3 and capped["model_calls"]["max"] == 3

    assert client.patch("/api/v1/loop/settings", json={"auto": False}).status_code == 200
    try:
        assert client.get(f"/api/v1/agents/{agent_id}/loop/diagnose/estimate").json()["auto"] is False
    finally:
        assert client.patch("/api/v1/loop/settings", json={"auto": True}).status_code == 200


def test_the_cap_limits_what_one_analyze_reads(client, monkeypatch):
    monkeypatch.setattr(settings, "loop_auto", False)
    read: list[int] = []

    async def diagnose(call, failed, llm, open_causes, guidance=""):
        read.append(call.id)
        return []

    monkeypatch.setattr(fixer, "diagnose", diagnose)
    agent_id, ids = _agent_with_failures(client, 3)
    r = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"limit": 2})
    assert r.status_code == 200, r.text
    assert len(read) == 2 and set(read) <= set(ids)
    assert r.json()["jobs"]["diagnose"]["text"].startswith("Analyzed 2 conversations")


def test_bad_caps_and_nothing_to_read(client):
    agent_id, _ = _agent_with_failures(client, 1)
    assert client.get(f"/api/v1/agents/{agent_id}/loop/diagnose/estimate", params={"limit": 0}).status_code == 422
    assert client.get(f"/api/v1/agents/{agent_id}/loop/diagnose/estimate", params={"limit": loop_jobs.DIAGNOSE_BATCH + 1}).status_code == 422
    assert client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"limit": 0}).status_code == 422
    empty = client.post("/api/v1/agents", json={"name": f"Calm {secrets.token_hex(3)}", "provider": "vapi", "description": "x"}).json()
    e = client.get(f"/api/v1/agents/{empty['id']}/loop/diagnose/estimate").json()
    assert e["conversations"] == 0 and e["model_calls"] == {"min": 0, "max": 0}
