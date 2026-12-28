# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A root cause whose only conversation was deleted has a blank title (services/deletion.py). The server never writes that blank
into step text or the timeline (it writes `Root cause #<id>`), and the recheck after a release refills it as Find issues does.
Real Postgres and ClickHouse, the model stubbed as in test_loop_stages.py."""
import asyncio

from app import loop_stages
from app.db import session_scope
from app.enums import VersionSource
from app.models import AgentVersion, Issue
from app.routers.loop import _default_reason
from app.services import evidence as evidence_store
from test_loop_stages import STATE, add_call, client, new_agent, release, stub_fixer  # noqa: F401


def blank_root_cause(client, project_id, agent_id, metric_id, cause):
    """A root cause found in one conversation, then that conversation deleted: it keeps its number and loses its title."""
    STATE["cause"] = cause
    call = add_call(project_id, agent_id, metric_id, False)
    issue = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"call_ids": [call]}).json()["issues"][-1]
    assert issue["title"], "setup: Find issues should have titled the root cause"
    assert client.delete(f"/api/v1/calls/{call}").status_code == 200
    with session_scope() as db:
        assert db.get(Issue, issue["id"]).title == "", "setup: a root cause left with no conversation loses its title"
    return issue["id"]


def test_the_server_writes_root_cause_number_where_the_title_is_blank(client):
    project_id, agent_id, metric_id = new_agent(client)
    issue_id = blank_root_cause(client, project_id, agent_id, metric_id, "ignored_caller")
    fallback = f"Root cause #{issue_id}"

    row = next(i for i in client.get(f"/api/v1/loop/issues?agent_id={agent_id}").json()["items"] if i["id"] == issue_id)
    assert {m["key"]: m["detail"] for m in row["progress"]}["rca"] == fallback

    # a conversation that cites it (as one does after a recheck that matched it): its steps and timeline say the same
    other = add_call(project_id, agent_id, metric_id, False)
    with session_scope() as db:
        evidence_store.add_evidence(db, issue_id, [{"call_id": other, "quote": "", "span": "", "note": "", "metrics": []}])
    detail = client.get(f"/api/v1/loop/items/{other}").json()
    assert {m["key"]: m["detail"] for m in detail["progress"]}["rca"] == fallback
    assert f"Root cause logged: {fallback}" in [e["text"] for e in detail["events"]]
    assert "Eval failed: Payment Date Captured" in [e["text"] for e in detail["events"]]


def test_the_recheck_after_a_release_refills_a_blank_title_it_matches(client):
    project_id, agent_id, metric_id = new_agent(client)
    blank_id = blank_root_cause(client, project_id, agent_id, metric_id, "ignored_caller")
    STATE["cause"] = "payment_date"
    release(client, agent_id, add_call(project_id, agent_id, metric_id, False))
    add_call(project_id, agent_id, metric_id, True)

    # a live conversation fails after the release for the blank root cause's cause: the recheck files it there
    STATE["cause"] = "ignored_caller"
    again = add_call(project_id, agent_id, metric_id, False)
    asyncio.run(loop_stages.recheck(agent_id, call_ids=[again]))

    with session_scope() as db:
        blank = db.get(Issue, blank_id)
        assert [e["call_id"] for e in evidence_store.entries(blank)] == [again], "the finding should have joined the blank root cause"
        assert blank.title == "ignored caller"


def test_steps_and_timeline_say_expert_review_for_an_experts_own_verdict(client):
    """It is stored as "SME review", also on root causes found before notes had checks of their own."""
    project_id, agent_id, metric_id = new_agent(client)
    call = add_call(project_id, agent_id, metric_id, False)
    issue_id = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"call_ids": [call]}).json()["issues"][-1]["id"]
    with session_scope() as db:
        db.get(Issue, issue_id).metric_name = "SME review"

    row = next(i for i in client.get(f"/api/v1/loop/issues?agent_id={agent_id}").json()["items"] if i["id"] == issue_id)
    assert {m["key"]: m["detail"] for m in row["progress"]}["flagged"] == "Failed Expert review on 1 conversation"


def test_a_conversation_an_expert_marked_wrong_says_expert_review(client):
    project_id, agent_id, metric_id = new_agent(client)
    call = add_call(project_id, agent_id, metric_id, True)
    assert client.post(f"/api/v1/calls/{call}/sme", json={"reason": "It named no price."}).status_code == 200

    detail = client.get(f"/api/v1/loop/items/{call}").json()
    assert {m["key"]: m["detail"] for m in detail["progress"]}["flagged"] == "Failed Expert review"


def test_the_suggested_hand_over_reason_says_expert_review():
    issue = Issue(id=7, metric_name="SME review")
    version = AgentVersion(number=3, source=VersionSource.FIX, issue_ids=[7], test={"rows": [{"issue_id": 7, "passed": 1, "total": 4}]})
    assert _default_reason(None, issue, None, [version]) == "Still failed Expert review on replay of v3: 1 of 4 conversations passed."
