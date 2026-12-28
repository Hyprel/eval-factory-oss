# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Evidence of an issue: one row per conversation, written with whatever the loop does to its list."""
import secrets

import pytest
from app.db import session_scope
from app.main import app
from app.models import Agent, CallLog, Issue, IssueConversation
from app.services import evidence
from conftest import sign_in
from fastapi.testclient import TestClient
from sqlalchemy import delete, select, update


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


def make(client, n):
    """(issue id, conversation ids) in a project of its own."""
    sign_in(client, f"Evidence {secrets.token_hex(4)}")
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    with session_scope() as db:
        agent = Agent(project_id=pid, name="a")
        calls = [CallLog(project_id=pid, external_id=f"e-{secrets.token_hex(4)}", status="completed", transcript=[]) for _ in range(n)]
        db.add_all([agent, *calls])
        db.flush()
        issue = Issue(project_id=pid, agent_id=agent.id, title="t", cause="c", evidence=[])
        db.add(issue)
        db.flush()
        return issue.id, [c.id for c in calls]


def cite(call_id, quote="q", metrics=("M",)):
    return {"call_id": call_id, "quote": quote, "span": "00:01", "note": "", "metrics": list(metrics)}


def rows(issue_id, detached=False):
    with session_scope() as db:
        q = select(IssueConversation.conversation_id).where(IssueConversation.issue_id == issue_id, IssueConversation.detached_at.is_not(None) if detached else IssueConversation.detached_at.is_(None))
        return set(db.scalars(q))


def test_an_issue_keeps_150_conversations(client):
    issue_id, calls = make(client, 150)
    with session_scope() as db:
        for c in calls:
            evidence.add_evidence(db, issue_id, [cite(c)])
    with session_scope() as db:
        assert evidence.evidence_totals(db, [issue_id, 0]) == {issue_id: 150, 0: 0}
        page = evidence.evidence_of(db, [issue_id], limit=60)[issue_id]
        assert [e["call_id"] for e in page] == calls[::-1][:60] and len(evidence.evidence_of(db, [issue_id])[issue_id]) == 150
    out = client.get(f"/api/v1/loop/issues/{issue_id}").json()
    assert out["evidence_total"] == 150 and [m["call_id"] for m in out["members"]] == calls[::-1][:60]


def test_the_rows_follow_the_list(client):
    issue_id, (a, b, c) = make(client, 3)
    with session_scope() as db:
        db.get(Issue, issue_id).evidence = [cite(a), {"call_id": str(b)}, cite(a, "again", ["N"]), cite(10**9), {"call_id": None}, "x"]  # as the loop sets it
        assert evidence.evidence_of(db, [issue_id])[issue_id][1]["metrics"] == ["M", "N"]
    assert rows(issue_id) == {a, b}
    with session_scope() as db:
        issue = db.get(Issue, issue_id)
        evidence.set_entries(issue, [e for e in evidence.entries(issue) if isinstance(e, dict) and e["call_id"] != a] + [cite(c)])
    assert rows(issue_id) == {b, c} and rows(issue_id, detached=True) == {a}
    with session_scope() as db:
        evidence.add_evidence(db, issue_id, [cite(a, "back")])
    assert rows(issue_id) == {a, b, c} and rows(issue_id, detached=True) == set()
    with session_scope() as db:
        assert [e["call_id"] for e in evidence.evidence_of(db, [issue_id])[issue_id]] == [a, c, b]  # newest first


def test_a_list_replaced_without_being_read(client):
    issue_id, (a, b) = make(client, 2)
    with session_scope() as db:
        evidence.add_evidence(db, issue_id, [cite(a)])
    with session_scope() as db:
        issue = db.get(Issue, issue_id)
        db.expire(issue, ["evidence"])
        issue.evidence = [cite(b)]
    assert rows(issue_id) == {b}


def test_the_same_conversation_again(client):
    issue_id, (a, b) = make(client, 2)
    with session_scope() as db:
        evidence.add_evidence(db, issue_id, [cite(a), cite(b)])
    with session_scope() as db:
        evidence.add_evidence(db, issue_id, [cite(a, "newer", ["N"])])
        [first, second] = evidence.evidence_of(db, [issue_id])[issue_id]
        assert (first["call_id"], first["quote"], first["metrics"]) == (a, "newer", ["M", "N"]) and second["call_id"] == b


def test_what_two_sessions_add_is_both_kept(client):
    issue_id, (a, b) = make(client, 2)
    with session_scope() as one:
        evidence.entries(one.get(Issue, issue_id))
        with session_scope() as two:
            evidence.add_evidence(two, issue_id, [cite(a)])
        evidence.add_evidence(one, issue_id, [cite(b)])
    assert rows(issue_id) == {a, b}


def test_taking_a_conversation_out(client):
    issue_id, (a, b) = make(client, 2)
    with session_scope() as db:
        evidence.add_evidence(db, issue_id, [cite(a, "mine"), cite(b)])
    with session_scope() as db:
        db.execute(update(Issue).where(Issue.id == issue_id).values(evidence=[cite(b)]))  # a row the list no longer has
        [out] = evidence.detach_evidence(db, [issue_id], a)
        assert (out["call_id"], out["quote"]) == (a, "mine") and evidence.detach_evidence(db, [issue_id], a) == []
        evidence.detach_evidence(db, [issue_id], b)
        assert evidence.entries(db.get(Issue, issue_id)) == []
    assert rows(issue_id) == set() and rows(issue_id, detached=True) == {a, b}


def test_nothing_crosses_projects_and_deleted_conversations_go(client):
    _, (theirs,) = make(client, 1)
    issue_id, (mine, gone) = make(client, 2)
    with session_scope() as db:
        evidence.add_evidence(db, issue_id, [cite(theirs), cite(mine), cite(gone)])
    assert rows(issue_id) == {mine, gone}
    with session_scope() as db:
        db.execute(delete(CallLog).where(CallLog.id == gone))
    assert rows(issue_id) == {mine}
