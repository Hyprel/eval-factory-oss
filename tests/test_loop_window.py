# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The loop summary on the Overview: GET /loop/summary never writes; with ?days=N it counts
the failing production conversations of the same window as the tiles, with no "newest 300" cap, and
says which period it covers; root-cause counts stay all-time and say so. Released issues move on after scoring and in
a periodic sweep instead."""
import secrets

import pytest
from app import loop_stages, windows
from app.db import session_scope
from app.services.scores import refresh_call_outcome
from app.main import app
from app.models import Agent, CallLog, Issue, Metric, Score
from fastapi.testclient import TestClient
from conftest import sign_in
from ovr_seed import seed


@pytest.fixture(scope="module")
def project():
    with TestClient(app) as c:
        sign_in(c, f"Loop window {secrets.token_hex(4)}")
        pid = c.get("/api/v1/auth/me").json()["project"]["id"]
        yield c, seed(pid), pid


def test_summary_counts_the_tiles_window(project):
    c, data, _ = project
    s = c.get("/api/v1/loop/summary", params={"days": 30}).json()
    mon = c.get("/api/v1/monitor", params={"days": 30}).json()
    # failing production conversations in the window: 5 on the tile, 1 of them has no agent, so 4 in the loop
    assert mon["totals"]["failed"] == 5
    assert s["total"] == 4 and s["window"]["failed_no_agent"] == 1
    assert s["total"] + s["window"]["failed_no_agent"] == mon["totals"]["failed"]
    w = windows.window(30, "Asia/Kolkata")
    assert s["window"]["days"] == 30 and s["window"]["all_time"] is False
    assert s["window"]["from"] == w.start.isoformat() and s["window"]["tz"] == "Asia/Kolkata"
    assert s["issues"]["window"] == "all_time" and s["issues"]["days"] == 30
    # not yet diagnosed, in the same window: never more than the loop counts
    assert s["issues"]["analyzed"] + s["issues"]["unanalyzed"] <= s["total"]
    assert {a["id"]: a["total"] for a in s["agents"]} == {data["asha"]: 3, data["meera"]: 1}

    assert c.get("/api/v1/loop/summary", params={"days": 90}).json()["total"] == 6
    every = c.get("/api/v1/loop/summary").json()
    assert every["total"] == 6 and every["window"]["all_time"] is True and every["window"]["days"] is None


def test_no_300_cap_on_the_counts():
    with TestClient(app) as c:
        sign_in(c, f"Loop cap {secrets.token_hex(4)}")
        pid = c.get("/api/v1/auth/me").json()["project"]["id"]
        with session_scope() as db:
            agent = Agent(project_id=pid, name="Ravi", provider="mock")
            db.add(agent)
            db.flush()
            m = Metric(project_id=pid, name="Rule", slug=f"rule_{secrets.token_hex(3)}", type="custom_code", eval_type="binary", code="result = True", enabled=True, role="deciding")
            db.add(m)
            db.flush()
            for i in range(305):
                call = CallLog(project_id=pid, agent_id=agent.id, source="api", external_id=f"cap-{i}", status="completed", transcript=[])
                db.add(call)
                db.flush()
                db.add(Score(project_id=pid, call_log_id=call.id, metric_id=m.id, metric_name=m.name, metric_slug=m.slug, metric_type="custom_code",
                             eval_type="binary", status="ok", value=False, passed=False))
                db.flush()
                refresh_call_outcome(db, call)
        s = c.get("/api/v1/loop/summary", params={"days": 30}).json()
        assert s["total"] == 305 and s["agents"][0]["total"] == 305
        items = c.get("/api/v1/loop/items", params={"limit": 50}).json()
        assert items["total"] == 305 and len(items["items"]) == 50  # the cap is on the list, not the count


def test_loop_reads_do_not_write(project, monkeypatch):
    """Opening the Overview or the Loop page moves nothing on: advance() is not called and nothing is committed."""
    c, data, pid = project
    with session_scope() as db:
        m = db.get(Metric, data["rule"])
        issue = Issue(project_id=pid, agent_id=data["asha"], title="Disclosure skipped", kind="business", cause=f"c_{secrets.token_hex(3)}",
                      metric_id=m.id, metric_name=m.name, evidence=[{"call_id": data["calls"][1], "quote": "q", "span": "", "note": ""}], status="fixed")
        db.add(issue)
        db.flush()
        issue_id = issue.id
    called = []
    monkeypatch.setattr(loop_stages, "advance", lambda db, agent_id: called.append(agent_id) or False)
    for path, params in (("/api/v1/loop/summary", {}), ("/api/v1/loop/summary", {"days": 30}), ("/api/v1/loop/issues", {}),
                         ("/api/v1/loop/items", {}), (f"/api/v1/loop/issues/{issue_id}", {}), (f"/api/v1/loop/items/{data['calls'][1]}", {})):
        r = c.get(path, params=params)
        assert r.status_code == 200, (path, r.text)
    assert called == []


def test_sweep_moves_released_issues_on(project, monkeypatch):
    c, data, pid = project
    with session_scope() as db:
        for agent, status in ((data["meera"], "fixed"), (data["asha"], "fixed"), (data["asha"], "open")):
            db.add(Issue(project_id=pid, agent_id=agent, title="Released", kind="business", cause=f"c_{secrets.token_hex(3)}",
                         metric_id=data["rule"], metric_name="Rule", evidence=[], status=status))
    called = []
    monkeypatch.setattr(loop_stages, "advance", lambda db, agent_id: called.append(agent_id) or True)
    loop_stages.sweep()
    # each agent with a released (fixed) issue, once
    assert called.count(data["asha"]) == 1 and called.count(data["meera"]) == 1
