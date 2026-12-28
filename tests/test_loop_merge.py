# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""One issue per root cause: diagnosis folds the metrics one mistake failed, and consolidate merges open duplicates."""
import asyncio
import secrets
from datetime import timedelta

import pytest
from app import fixer, issue_merge
from app.db import session_scope
from app.main import app
from app.models import Agent, AgentVersion, CallLog, Issue, Metric, Score, utcnow
from app.providers.llm import LLMConfig
from fastapi.testclient import TestClient
from conftest import sign_in

QUOTE = "I cannot accept that you were verified earlier."
TRANSCRIPT = [
    {"role": "caller", "content": "I was verified on the last call.", "start_time": 0},
    {"role": "agent", "content": QUOTE, "start_time": 3},
]
NAMES = ["Tone", "Sentiment", "Repetition"]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c)
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
        yield c


def setup_agent(client, calls=1, age_days=None):
    """An agent with three evals and `calls` failing conversations, each failing all three."""
    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    agent = client.post("/api/v1/agents", json={"name": f"Bank {secrets.token_hex(2)}", "provider": "vapi", "description": "Bank agent."}).json()
    with session_scope() as db:
        metrics = []
        for name in NAMES:
            m = Metric(project_id=project_id, agent_id=agent["id"], name=name, slug=f"m_{secrets.token_hex(4)}", type="llm_judge", eval_type="binary",
                       prompt=f"{name}?", pass_condition={"op": "==", "value": True})
            db.add(m)
            metrics.append(m)
        db.flush()
        ids = []
        for n in range(calls):
            call = CallLog(project_id=project_id, agent_id=agent["id"], source="seed", external_id=f"m-{secrets.token_hex(4)}", status="completed",
                           success=False, transcript=TRANSCRIPT, duration_s=5)
            if age_days is not None:
                call.created_at = utcnow() - timedelta(days=age_days[n])
            db.add(call)
            db.flush()
            for m in metrics:
                db.add(Score(project_id=project_id, call_log_id=call.id, metric_id=m.id, metric_name=m.name, metric_type="llm_judge", eval_type="binary",
                             status="ok", value=False, passed=False))
            ids.append(call.id)
        return project_id, agent["id"], [m.id for m in metrics], ids


def test_one_mistake_failing_three_metrics_is_one_issue(client, monkeypatch):
    _, agent_id, _, (call_id,) = setup_agent(client)
    seen = {}

    async def reply(llm, messages, **kw):
        seen["msg"] = messages[-1]["content"]
        # the old shape would have been three findings; the new one lists the metrics on one
        return {"findings": [{"cause": "refused_prior_verification", "title": "Refused earlier verification without a reason", "metrics": ["Sentiment", "Tone", "Repetition"],
                              "quote": QUOTE, "note": "No reason given."}]}

    monkeypatch.setattr(fixer, "chat_json", reply)
    out = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"call_ids": [call_id]}).json()
    issues = [i for i in out["issues"]]
    assert len(issues) == 1
    assert issues[0]["metric_name"] == "Sentiment"
    assert issues[0]["evidence"][0]["metrics"] == ["Sentiment", "Tone", "Repetition"]
    assert "Known causes:" in seen["msg"]


def test_old_reply_shape_and_split_findings_still_make_one_issue(client, monkeypatch):
    _, agent_id, _, (call_id,) = setup_agent(client)

    async def reply(llm, messages, **kw):
        return {"findings": [{"cause": "refused", "title": "Refused", "metric": n, "quote": QUOTE} for n in NAMES]}

    monkeypatch.setattr(fixer, "chat_json", reply)
    out = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"call_ids": [call_id]}).json()
    assert len(out["issues"]) == 1
    assert out["issues"][0]["evidence"][0]["metrics"] == NAMES


def test_consolidate_merges_open_duplicates_and_remaps_the_draft(client):
    project_id, agent_id, (m1, m2, _), calls = setup_agent(client, calls=4)
    with session_scope() as db:
        a = Issue(project_id=project_id, agent_id=agent_id, title="Refused earlier verification", cause="refused_a", metric_id=m1, metric_name="Tone",
                  evidence=[{"call_id": calls[0], "quote": QUOTE, "span": "", "note": ""}, {"call_id": calls[1], "quote": QUOTE, "span": "", "note": ""}], status="open", reopened=0)
        # one metric: issues on different metrics are never merged (production QA, 17 Dec)
        b = Issue(project_id=project_id, agent_id=agent_id, title="Refused  earlier verification!", cause="refused_b", metric_id=m1, metric_name="Tone",
                  evidence=[{"call_id": calls[1], "quote": QUOTE, "metrics": ["Sentiment"], "span": "", "note": ""}, {"call_id": calls[2], "quote": QUOTE, "span": "", "note": ""}], status="open", reopened=2)
        c = Issue(project_id=project_id, agent_id=agent_id, title="Refused earlier verification", cause="refused_c", metric_id=m1, metric_name="Tone",
                  evidence=[{"call_id": calls[3], "quote": QUOTE, "span": "", "note": ""}], status="fixed")
        db.add_all([a, b, c])
        db.flush()
        draft = AgentVersion(project_id=project_id, agent_id=agent_id, number=2, prompt="p", status="draft", source="fix", issue_ids=[a.id, b.id],
                             hunks=[{"issue_id": b.id, "before": "", "after": "Say why."}],
                             test={"call_ids": calls[:3], "control_ids": [], "rows": [{"issue_id": b.id, "passed": 1, "total": 1, "failing": []}]})
        db.add(draft)
        db.flush()
        ids = (a.id, b.id, c.id, draft.id)
    out = client.post(f"/api/v1/agents/{agent_id}/loop/consolidate").json()
    assert out["merged"] == 1 and "issues" in out and "stages" in out
    with session_scope() as db:
        a, b, c = (db.get(Issue, i) for i in ids[:3])
        assert b is None
        assert sorted(e["call_id"] for e in a.evidence) == calls[:3]
        shared = next(e for e in a.evidence if e["call_id"] == calls[1])
        assert shared["metrics"] == ["Tone", "Sentiment"]
        assert a.reopened == 2
        assert c.status == "fixed" and c.evidence == [{"call_id": calls[3], "quote": QUOTE, "span": "", "note": ""}]
        draft = db.get(AgentVersion, ids[3])
        assert draft.issue_ids == [a.id]
        assert draft.hunks[0]["issue_id"] == a.id
        assert not draft.test.get("rows") and draft.test["call_ids"] == calls[:3]


def test_fallback_groups_by_cause_or_title_without_a_model(client):
    project_id, agent_id, (m1, m2, m3), calls = setup_agent(client, calls=3)
    with session_scope() as db:
        x = Issue(project_id=project_id, agent_id=agent_id, title="Hold without reason", cause="hold", metric_id=m1, metric_name="Tone", evidence=[{"call_id": calls[0], "quote": "", "span": "", "note": ""}], status="open")
        y = Issue(project_id=project_id, agent_id=agent_id, title="Something else", cause="hold", metric_id=m1, metric_name="Sentiment",
                  evidence=[{"call_id": calls[1], "quote": "", "span": "", "note": ""}, {"call_id": calls[2], "quote": "", "span": "", "note": ""}], status="open")
        z = Issue(project_id=project_id, agent_id=agent_id, title="Wrong amount quoted", cause="amount", metric_id=m3, metric_name="Repetition", evidence=[{"call_id": calls[0], "quote": "", "span": "", "note": ""}], status="open")
        db.add_all([x, y, z])
        db.flush()
        agent = db.get(Agent, agent_id)
        merged = asyncio.run(issue_merge.consolidate(db, agent, None))
        assert merged == 1
        assert db.get(Issue, x.id) is None and db.get(Issue, z.id) is not None
        assert len(db.get(Issue, y.id).evidence) == 3  # the survivor cites the most conversations


def test_model_groups_are_validated(monkeypatch):
    issues = [Issue(id=n, title=f"t{n}", cause=f"c{n}", metric_name="m", evidence=[]) for n in (1, 2, 3, 4)]

    async def reply(llm, messages, **kw):
        return {"groups": [{"ids": [1, 2, 99], "title": "Same"}, {"ids": [2, 3], "title": "Dup"}, {"ids": ["4"]}]}

    monkeypatch.setattr(issue_merge, "chat_json", reply)
    groups = asyncio.run(issue_merge._model_groups(issues, LLMConfig(provider="anthropic", model="x")))
    assert groups == [([1, 2], "Same")]


def test_call_ids_reach_an_old_conversation(client, monkeypatch):
    # 30 failing conversations; the one asked for is the oldest, outside the newest 25
    _, agent_id, _, calls = setup_agent(client, calls=30, age_days=[40] + [1] * 29)
    old = calls[0]

    async def reply(llm, messages, **kw):
        return {"findings": [{"cause": "refused", "title": "Refused", "metrics": ["Tone"], "quote": QUOTE}]}

    monkeypatch.setattr(fixer, "chat_json", reply)
    r = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"call_ids": [old]})
    assert r.status_code == 200, r.text
    (issue,) = r.json()["issues"]
    assert [e["call_id"] for e in issue["evidence"]] == [old]
