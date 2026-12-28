# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""the loop counts exactly the production conversations that fail now (the stored verdict, which follows
verdict.score_counts), the same set /monitor counts. A conversation whose only failing metric is switched off leaves
the loop, even when an issue cites it, and comes back when the metric is switched on again."""
import secrets

import pytest
from app.db import session_scope
from app.services.scores import refresh_call_outcome
from app.main import app
from app.models import Agent, CallLog, Issue, Metric, Score
from fastapi.testclient import TestClient
from conftest import sign_in


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, f"Loop counts {secrets.token_hex(4)}")
        yield c


def _metric(db, pid, name):
    tag = secrets.token_hex(3)
    m = Metric(project_id=pid, name=f"{name} {tag}", slug=f"{name.lower()}_{tag}", type="custom_code", eval_type="binary", code="result = True", enabled=True, role="deciding")
    db.add(m)
    db.flush()
    return m


def _call(db, pid, agent_id, results, environment=None):
    c = CallLog(project_id=pid, agent_id=agent_id, source="api", external_id=f"lc-{secrets.token_hex(4)}", status="completed",
                transcript=[{"role": "agent", "content": "Hello"}], environment=environment)
    db.add(c)
    db.flush()
    for m, passed in results:
        db.add(Score(project_id=pid, call_log_id=c.id, metric_id=m.id, metric_name=m.name, metric_slug=m.slug, metric_type="custom_code",
                     eval_type="binary", status="ok", value=passed, passed=passed))
    db.flush()
    refresh_call_outcome(db, c)
    return c.id


def _setup(client):
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    with session_scope() as db:
        agent = Agent(project_id=pid, name="Asha", provider="mock")
        db.add(agent)
        db.flush()
        good, bad = _metric(db, pid, "Good"), _metric(db, pid, "Bad")
        only_bad = _call(db, pid, agent.id, [(good, True), (bad, False)])      # fails on the metric that gets switched off only
        both = _call(db, pid, agent.id, [(good, False), (bad, False)])         # fails either way
        plain = _call(db, pid, agent.id, [(good, False)])                      # fails, no issue cites it
        _call(db, pid, agent.id, [(good, True), (bad, True)])                  # passes
        _call(db, pid, agent.id, [(good, False)], environment="uat")           # not production: never in the loop
        db.add(Issue(project_id=pid, agent_id=agent.id, title="Bad cause", kind="business", cause=f"c_{secrets.token_hex(3)}", metric_id=bad.id,
                     metric_name=bad.name, evidence=[{"call_id": only_bad, "quote": "q", "span": "", "note": ""}, {"call_id": both, "quote": "q", "span": "", "note": ""}], status="open"))
        return agent.id, bad.id, only_bad, both, plain


def _monitor_failed(client, agent_id):
    with session_scope() as db:
        from app.simulation import production
        from sqlalchemy import func, select
        return db.scalar(select(func.count(CallLog.id)).where(CallLog.agent_id == agent_id, CallLog.success.is_(False), production()))


def _loop(client, agent_id):
    s = client.get("/api/v1/loop/summary").json()
    items = client.get("/api/v1/loop/items").json()
    mine = next((a for a in s["agents"] if a["id"] == agent_id), {"total": 0})
    return s, items, mine


def test_switching_off_the_only_failing_metric_takes_the_call_out_of_the_loop(client):
    agent_id, bad, only_bad, both, plain = _setup(client)
    s, items, mine = _loop(client, agent_id)
    assert _monitor_failed(client, agent_id) == 3
    assert s["total"] == 3 and mine["total"] == 3 and items["total"] == 3
    assert s["issues"]["explained"] == 2  # failing conversations some root cause explains
    assert s["issues"]["analyzed"] == 2

    assert client.put(f"/api/v1/agents/{agent_id}/metrics/{bad}", json={"on": False}).status_code == 200
    s, items, mine = _loop(client, agent_id)
    assert _monitor_failed(client, agent_id) == 2
    assert s["total"] == 2 and mine["total"] == 2 and items["total"] == 2
    assert {it["id"] for it in items["items"]} == {both, plain}
    assert all(it["failed_metrics"] for it in items["items"])  # never "Failed the conversation verdict" with nothing behind it
    assert s["issues"]["explained"] == 1
    # "Root causes … from N conversations" counts the cited ones that still fail, like Flagged
    assert s["issues"]["analyzed"] == 1
    assert s["issues"]["analyzed"] + s["issues"]["unanalyzed"] <= s["total"]
    # the issue's own page still lists both conversations it cites, and the passing one can still be opened
    assert client.get(f"/api/v1/loop/items/{only_bad}").status_code == 200

    assert client.put(f"/api/v1/agents/{agent_id}/metrics/{bad}", json={"on": True}).status_code == 200
    s, items, mine = _loop(client, agent_id)
    assert s["total"] == 3 and mine["total"] == 3 and items["total"] == 3
    assert s["issues"]["explained"] == 2


def test_switching_a_metric_off_for_the_project_takes_the_call_out_of_the_loop(client):
    agent_id, bad, only_bad, both, plain = _setup(client)
    assert client.patch(f"/api/v1/metrics/{bad}", json={"enabled": False}).status_code == 200
    s, items, _ = _loop(client, agent_id)
    assert s["total"] == 2 and {it["id"] for it in items["items"]} == {both, plain}
    assert client.patch(f"/api/v1/metrics/{bad}", json={"enabled": True}).status_code == 200
    assert _loop(client, agent_id)[0]["total"] == 3


def test_loop_says_which_conversations_it_leaves_out(client):
    """the loop counts production conversations linked to an agent, with a completed score. The summary says how
    many it leaves out for having no agent or no completed score, so its numbers can be squared with the Overview's."""
    agent_id, *_ = _setup(client)
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    with session_scope() as db:
        m = _metric(db, pid, "Other")
        _call(db, pid, None, [(m, False)])                     # failing, no agent: left out
        _call(db, pid, None, [(m, False)])
        _call(db, pid, None, [(m, True)])                      # passing, no agent: left out
        _call(db, pid, agent_id, [])                           # linked, never scored: left out
        c = _call(db, pid, agent_id, [])                       # linked, only a judge error: left out
        db.add(Score(project_id=pid, call_log_id=c, metric_id=m.id, metric_name=m.name, metric_slug=m.slug, metric_type="custom_code",
                     eval_type="binary", status="error", value=None, passed=None))
        _call(db, pid, None, [(m, False)], environment="uat")  # not production: not mentioned at all

    s = client.get("/api/v1/loop/summary").json()
    i = s["issues"]
    assert i["scored"] == 4 and i["flagged"] == 3  # unchanged: what the loop counts does not move
    assert s["total"] == 3
    assert i["left_out"] == {"no_agent": 3, "no_score": 2, "failed_no_agent": 2}

    # one agent's loop: a conversation with no agent belongs to no agent, so only the unscored ones are left out of it
    a = client.get("/api/v1/loop/summary", params={"agent_id": agent_id}).json()["issues"]
    assert a["scored"] == 4 and a["left_out"] == {"no_agent": 0, "no_score": 2, "failed_no_agent": 0}
