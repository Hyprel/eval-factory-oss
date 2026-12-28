# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Details of the loop, conversations and metrics: cross-metric merges, merge naming, reopen and escalation who/when, the fix
rate, publish reasons and draft notes. The model is stubbed; nothing here leaves the process."""
import asyncio
import secrets
from types import SimpleNamespace

import pytest
from app import fixer, issue_merge, stack
from app.db import session_scope
from app.main import app
from app.models import Agent, AgentVersion, Issue
from fastapi.testclient import TestClient
from conftest import sign_in
from test_escalate import BASE, add_call, add_issue, new_agent, row

MODEL = SimpleNamespace(provider="anthropic", model="claude-haiku", api_key="x", base_url=None)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c, f"Phase3b loop {secrets.token_hex(3)}", name="Asha Rao")
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
        yield c


@pytest.fixture(autouse=True)
def stubs(monkeypatch):
    monkeypatch.setattr(stack, "require_secret", lambda *_a, **_k: SimpleNamespace(value="test-key"))


def loop_of(client, agent_id):
    return client.get(f"/api/v1/agents/{agent_id}/loop").json()


def consolidate(agent_id, monkeypatch, groups):
    async def model_groups(issues, llm):
        return groups

    monkeypatch.setattr(issue_merge, "_model_groups", model_groups)
    with session_scope() as db:
        return asyncio.run(issue_merge.consolidate(db, db.get(Agent, agent_id), MODEL))


# merges never cross metrics; a merge voids a draft's verdict


def test_the_model_cannot_merge_issues_on_different_metrics(client, monkeypatch):
    project_id, agent_id, (ma, mb) = new_agent(client, ("No Made-Up Information", "Due Date Mentioned"))
    a = add_issue(project_id, agent_id, ma, "No Made-Up Information")
    b = add_issue(project_id, agent_id, mb, "Due Date Mentioned")
    assert consolidate(agent_id, monkeypatch, [([a, b], "One merged title")]) == 0
    with session_scope() as db:
        assert db.get(Issue, b) is not None and db.get(Issue, a).title == "Issue on No Made-Up Information"


def _green_v2(project_id, agent_id, a, covers):
    passed = {**row(a, len(covers), len(covers)), "covers": covers}
    with session_scope() as db:
        db.add(AgentVersion(project_id=project_id, agent_id=agent_id, number=2, prompt=BASE + " Rule A.", status="draft", source="fix", issue_ids=[a],
                            hunks=[{"issue_id": a, "before": "", "after": "Rule A."}], base_prompt=BASE,
                            test={"call_ids": list(covers), "control_ids": [], "locked_ids": [], "rows": [passed],
                                  "controls": {"passed": 0, "total": 0, "regressions": []},
                                  "uat": {"status": "passed", "mode": "replay", "rows": [passed], "regressions": [], "call_ids": []}}))


def test_a_merge_that_adds_nothing_new_keeps_the_draft_releasable(client, monkeypatch):
    """Review: a restatement whose calls the replay already covered must not force a paid replay and UAT again."""
    project_id, agent_id, (ma, _) = new_agent(client)
    call_a = add_call(project_id, agent_id, ma, "Check A", False)
    call_b = add_call(project_id, agent_id, ma, "Check A", False)
    a = add_issue(project_id, agent_id, ma, "Check A", calls=[call_a, call_b])
    b = add_issue(project_id, agent_id, ma, "Check A", calls=[call_b])
    _green_v2(project_id, agent_id, a, [call_a, call_b])
    assert next(v for v in loop_of(client, agent_id)["versions"] if v["number"] == 2)["releasable"]
    assert consolidate(agent_id, monkeypatch, [([a, b], "A different, wider root cause")]) == 1
    v2 = next(v for v in loop_of(client, agent_id)["versions"] if v["number"] == 2)
    assert v2["green"] and v2["releasable"] and v2["unreplayed"] == 0


def test_a_merge_that_brings_a_new_conversation_needs_a_replay(client, monkeypatch):
    project_id, agent_id, (ma, _) = new_agent(client)
    call_a = add_call(project_id, agent_id, ma, "Check A", False)
    call_c = add_call(project_id, agent_id, ma, "Check A", False)
    a = add_issue(project_id, agent_id, ma, "Check A", calls=[call_a])
    b = add_issue(project_id, agent_id, ma, "Check A", calls=[call_c])
    _green_v2(project_id, agent_id, a, [call_a])
    assert consolidate(agent_id, monkeypatch, [([a, b], "A wider root cause")]) == 1
    v2 = next(v for v in loop_of(client, agent_id)["versions"] if v["number"] == 2)
    assert not v2["green"] and not v2["releasable"] and v2["unreplayed"] > 0
    assert client.post(f"/api/v1/agents/{agent_id}/versions/2/deploy", json={}).status_code == 409


# who reopened a resolved issue, and when


def test_the_dossier_says_who_reopened_it(client):
    project_id, agent_id, (ma, _) = new_agent(client)
    a = add_issue(project_id, agent_id, ma, "Check A", status="escalated")
    client.post(f"/api/v1/agents/{agent_id}/issues/{a}/resolve", json={})
    client.post(f"/api/v1/agents/{agent_id}/issues/{a}/reopen")
    d = client.get(f"/api/v1/loop/issues/{a}").json()
    assert d["reopened_manually_by"] and d["reopened_manually_at"]


# the fix rate counts confirmations only


def test_confirmed_counts_production_confirmations_only(client):
    project_id, agent_id, (ma, _) = new_agent(client)
    add_issue(project_id, agent_id, ma, "Check A", status="verified")
    b = add_issue(project_id, agent_id, ma, "Check A", status="escalated")
    client.post(f"/api/v1/agents/{agent_id}/issues/{b}/resolve", json={})
    s = client.get(f"/api/v1/loop/summary?agent_id={agent_id}").json()["issues"]
    assert s["confirmed"] == 1 and s["resolved"] == 1 and s["closed"] == 2


# why Publish cannot work, in publish words


def test_publish_block_speaks_of_publishing(client):
    agent = client.post("/api/v1/agents", json={"name": "V", "provider": "vapi"}).json()
    reason = loop_of(client, agent["id"])["publish_block"]
    assert "imported" not in reason and "publish" in reason.lower() and "Vapi assistant ID" in reason


# who handed it to a person, and when


def test_needs_a_person_says_who_and_when(client):
    project_id, agent_id, (ma, _) = new_agent(client)
    a = add_issue(project_id, agent_id, ma, "Check A")
    loop = client.post(f"/api/v1/agents/{agent_id}/issues/{a}/escalate", json={"reason": "Needs a tool."}).json()
    esc = next(e for e in loop["escalated"] if e["id"] == a)
    assert esc["by"] and esc["at"]


# the summary names what merged


def test_the_diagnose_summary_names_the_merge(client, monkeypatch):
    project_id, agent_id, (ma, _) = new_agent(client)
    a = add_issue(project_id, agent_id, ma, "Check A", calls=[add_call(project_id, agent_id, ma, "Check A", False), add_call(project_id, agent_id, ma, "Check A", False)])
    b = add_issue(project_id, agent_id, ma, "Check A")
    with session_scope() as db:
        db.get(Issue, a).title = "Never stated the exact due date"
        db.get(Issue, b).title = "Never stated the exact due date"
        cause_a = db.get(Issue, a).cause
    new_call = add_call(project_id, agent_id, ma, "Check A", False)

    async def diagnose(call, failed, llm, open_causes, guidance=""):
        return [{"cause": cause_a, "title": "Never stated the exact due date", "kind": "business", "metric_id": failed[0]["metric_id"],
                 "metric_name": failed[0]["metric_name"], "quote": "q", "span": "00:01", "note": "n"}]

    monkeypatch.setattr(fixer, "diagnose", diagnose)
    job = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"call_ids": [new_call]}).json()["jobs"]["diagnose"]
    assert job["merged_ids"] == [[b, a]], job
    assert f"merged #{b} (Never stated the exact due date) into #{a}" in job["text"], job["text"]


# a draft's note follows its issues


def test_a_draft_note_drops_an_issue_taken_out_of_it(client):
    project_id, agent_id, (ma, mb) = new_agent(client)
    a = add_issue(project_id, agent_id, ma, "Check A")
    b = add_issue(project_id, agent_id, mb, "Check B")
    with session_scope() as db:
        db.add(AgentVersion(project_id=project_id, agent_id=agent_id, number=2, prompt="p2", status="draft", source="fix", issue_ids=[a, b], hunks=[],
                            note=f"Fix for #{a}, #{b}", test={"call_ids": []}))
        db.add(AgentVersion(project_id=project_id, agent_id=agent_id, number=3, prompt="p3", status="draft", source="fix", issue_ids=[a], hunks=[],
                            note=f"Fix for #{a}", test={"call_ids": []}))
    client.post(f"/api/v1/agents/{agent_id}/issues/{b}/escalate", json={"reason": "x"})
    loop = client.post(f"/api/v1/agents/{agent_id}/issues/{b}/reopen").json()
    v2 = next(v for v in loop["versions"] if v["number"] == 2)
    assert v2["issue_ids"] == [a] and v2["note"] == f"Fix for #{a}"
