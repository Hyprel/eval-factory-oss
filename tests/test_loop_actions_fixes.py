# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""What the Production loop buttons rely on from the server, after the review of the first version (rulings 5, 8 and the
release guard): a Draft fix job says which issues it drafts for, Find issues can be asked to read only what was never
read, and a Release made on a draft is refused once that version is no longer one. The jobs run for real (as in
test_loop_jobs.py); the models are stubbed, so nothing here calls one."""
import asyncio
import secrets
import time
from datetime import timedelta

import pytest
from background import worker  # noqa: F401
from app import fixer
from app.db import session_scope
from app.main import app
from app.models import AgentVersion, CallLog, Issue, Metric, Score, utcnow
from app.services import loop_jobs
from app.services.errors import Conflict
from conftest import sign_in
from fastapi.testclient import TestClient

BASE = "Greet the caller. Answer claim questions."
FAIL = {"propose": False}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c, f"Loop fixes {secrets.token_hex(3)}")
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
        yield c


@pytest.fixture(autouse=True)
def background(monkeypatch):
    monkeypatch.setattr(loop_jobs, "RUN_INLINE", False)
    FAIL["propose"] = False

    async def propose(prompt, issues, llm, guidance="", **kw):
        await asyncio.sleep(0)
        if FAIL["propose"]:
            raise Conflict("The fixer returned no patch for this root cause.")
        return [{"issue_id": i.id, "target": "prompt", "before": "", "after": "Quote exact fees.", "why": "."} for i in issues], "Exact fees."

    monkeypatch.setattr(fixer, "propose", propose)


def world(client, provider="vapi"):
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    agent = client.post("/api/v1/agents", json={"name": f"Fixes {secrets.token_hex(3)}", "provider": provider, "description": BASE}).json()
    with session_scope() as db:
        m = Metric(project_id=pid, agent_id=agent["id"], name="Check", slug=f"m_{secrets.token_hex(4)}", type="llm_judge", eval_type="binary",
                   prompt="Check?\n\n{{transcript}}", pass_condition={"op": "==", "value": True})
        db.add(m)
        db.flush()
        mid = m.id
        db.add(AgentVersion(project_id=pid, agent_id=agent["id"], number=1, prompt=BASE, status="live", source="manual", released_at=utcnow() - timedelta(days=3)))
    return pid, agent["id"], mid


def add_call(pid, aid, mid):
    with session_scope() as db:
        call = CallLog(project_id=pid, agent_id=aid, source="seed", external_id=f"lf-{secrets.token_hex(4)}", status="completed", success=False, transcript=[],
                       duration_s=8, call_started_at=utcnow() - timedelta(days=2))
        db.add(call)
        db.flush()
        db.add(Score(project_id=pid, call_log_id=call.id, metric_id=mid, metric_name="Check", metric_type="llm_judge", eval_type="binary", status="ok", value=False, passed=False))
        return call.id


def add_issue(pid, aid, mid, calls, title):
    with session_scope() as db:
        issue = Issue(project_id=pid, agent_id=aid, title=title, kind="business", cause=f"c_{secrets.token_hex(3)}", metric_id=mid, metric_name="Check",
                      evidence=[{"call_id": c, "quote": "q", "span": "", "note": ""} for c in calls], status="open")
        db.add(issue)
        db.flush()
        return issue.id


def until(client, agent_id, check, seconds=10.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        data = client.get(f"/api/v1/agents/{agent_id}/loop").json()
        if check(data):
            return data
        time.sleep(0.05)
    raise AssertionError(f"timed out; last state: {data.get('jobs')}")


def test_a_fix_job_says_which_issues_it_drafts_for_while_it_runs_and_after(client):
    pid, aid, mid = world(client)
    mine, other = add_issue(pid, aid, mid, [add_call(pid, aid, mid)], "Mine"), add_issue(pid, aid, mid, [add_call(pid, aid, mid)], "Other")
    r = client.post(f"/api/v1/agents/{aid}/loop/fix", json={"issue_ids": [mine], "fresh": True})
    assert r.status_code == 200
    assert r.json()["jobs"]["fix"]["issue_ids"] == [mine]  # the page marks this row only
    data = until(client, aid, lambda d: d["jobs"]["fix"]["status"] != "running")
    assert data["jobs"]["fix"]["status"] == "done" and data["jobs"]["fix"]["issue_ids"] == [mine]
    assert other not in data["jobs"]["fix"]["issue_ids"]


def test_a_failed_fix_job_keeps_its_issues_and_its_one_error(client):
    pid, aid, mid = world(client)
    issue = add_issue(pid, aid, mid, [add_call(pid, aid, mid)], "Mine")
    FAIL["propose"] = True
    client.post(f"/api/v1/agents/{aid}/loop/fix", json={"issue_ids": [issue], "fresh": True})
    job = until(client, aid, lambda d: d["jobs"]["fix"]["status"] != "running")["jobs"]["fix"]
    assert job["status"] == "failed" and job["issue_ids"] == [issue] and job["error"]


def test_find_issues_can_read_only_what_was_never_read(client):
    pid, aid, mid = world(client)
    cited = add_call(pid, aid, mid)
    add_issue(pid, aid, mid, [cited], "Known")  # its conversation is read already
    url = f"/api/v1/agents/{aid}/loop/diagnose/estimate"
    assert client.get(url).json()["conversations"] == 1  # today's pick fills the batch with what was read
    assert client.get(url, params={"only_new": "true"}).json()["conversations"] == 0
    assert client.post(f"/api/v1/agents/{aid}/loop/diagnose", json={"only_new": True}).status_code == 404  # nothing new: nothing starts, nothing is spent
    fresh = [add_call(pid, aid, mid) for _ in range(2)]
    e = client.get(url, params={"only_new": "true"}).json()
    assert e["conversations"] == 2 and e["model_calls"]["max"] == 3
    assert client.get(url).json()["conversations"] == 3  # without the flag nothing changed
    assert fresh


def test_a_release_made_on_a_draft_is_refused_once_the_version_is_not_one(client):
    pid, aid, mid = world(client)
    call = add_call(pid, aid, mid)
    issue = add_issue(pid, aid, mid, [call], "Ready")
    rows = [{"issue_id": issue, "title": "t", "passed": 1, "total": 1, "failing": [], "covers": [call]}]
    test = {"call_ids": [call], "control_ids": [], "locked_ids": [], "rows": rows, "controls": {"passed": 0, "total": 0, "regressions": []},
            "uat": {"status": "passed", "mode": "replay", "rows": rows, "regressions": [], "call_ids": []}}
    with session_scope() as db:
        db.add(AgentVersion(project_id=pid, agent_id=aid, number=2, prompt=BASE + " Fixed.", status="draft", source="fix", issue_ids=[issue],
                            hunks=[{"issue_id": issue, "before": "", "after": "Fixed.", "why": "w"}], base_prompt=BASE, test=test))
    url = f"/api/v1/agents/{aid}/versions/2/deploy"
    assert client.post(url, json={"draft_only": True}).status_code == 200  # a draft: released as asked
    again = client.post(url, json={"draft_only": True})  # a colleague's release came first: this dialog's press is refused
    assert again.status_code == 409 and "no longer a draft" in again.json()["detail"]
    # a rollback of the older version is a deliberate release of a version that is not a draft, and stays possible
    back = client.post(f"/api/v1/agents/{aid}/versions/1/deploy", json={})
    assert back.status_code == 200 and back.json()["version"]["status"] == "live"
    stale = client.post(url, json={"draft_only": True})
    assert stale.status_code == 409
