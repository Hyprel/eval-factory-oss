# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""PATCH /calls/{id} links a conversation to an agent, relinks or unlinks it.

The agent must be one of the project's own. Changing the agent re-decides which results count (an agent's own
metrics, metrics switched off for it, "own metrics only"), recomputes the verdict without model calls, and lists the
metrics that now apply but have no result, for the user to score on an explicit click. Loop calls (UAT, simulated
checks) belong to the agent they were placed for and cannot be moved."""
import secrets
from datetime import datetime, timedelta, timezone

import pytest
from background import idle, worker  # noqa: F401
from app.db import session_scope
from app.eval import engine
from app.main import app
from app import loop_stages
from app.models import Agent, AgentMetricOff, AgentVersion, CallLog, Issue, Metric, Score, Span, utcnow
from fastapi.testclient import TestClient
from conftest import sign_in

TRANSCRIPT = [{"role": "agent", "content": "Hello, how can I help?"}, {"role": "caller", "content": "Checking my balance."}]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c, "Call agent link")
        yield c


@pytest.fixture(autouse=True)
def no_scoring(monkeypatch):
    """Linking never scores by itself: any model or metric run here fails the test."""
    async def boom(*a, **kw):
        raise AssertionError("linking a conversation must not score it")

    monkeypatch.setattr(engine, "evaluate_call", boom)
    from app.services import scoring
    monkeypatch.setattr(scoring, "evaluate_call", boom)


def project_id(client):
    return client.get("/api/v1/auth/me").json()["project"]["id"]


def make_agent(client, name="Agent"):
    return client.post("/api/v1/agents", json={"name": f"{name} {secrets.token_hex(3)}", "provider": "vapi", "description": "x"}).json()["id"]


def make_metric(pid, agent_id=None, name="M", role="deciding"):
    with session_scope() as db:
        m = Metric(project_id=pid, agent_id=agent_id, name=f"{name} {secrets.token_hex(3)}", slug=f"m_{secrets.token_hex(4)}", type="llm_judge",
                   eval_type="binary", prompt="Was it fine?", pass_condition={"op": "==", "value": True}, role=role)
        db.add(m)
        db.flush()
        return m.id


def make_call(pid, agent_id=None, results=(), **kw):
    """A conversation with stored results [(metric_id, passed)], its verdict computed as scoring would."""
    with session_scope() as db:
        call = CallLog(project_id=pid, agent_id=agent_id, source="api", external_id=f"link-{secrets.token_hex(4)}", status="completed",
                       transcript=TRANSCRIPT, **kw)
        db.add(call)
        db.flush()
        for mid, passed in results:
            m = db.get(Metric, mid)
            db.add(Score(project_id=pid, call_log_id=call.id, metric_id=mid, metric_name=m.name, metric_slug=m.slug, metric_type="llm_judge",
                         eval_type="binary", status="ok", value=passed, passed=passed))
        engine.reconcile_calls(db, [call.id])
        return call.id


def offered(r, *mine):
    """The offered metrics among the ones this test made (the project also has its starter metrics)."""
    return [m["id"] for m in r["unscored_metrics"] if m["id"] in mine]


def link(client, call_id, agent_id):
    return client.patch(f"/api/v1/calls/{call_id}", json={"agent_id": agent_id})


def test_link_relink_and_unlink(client):
    pid = project_id(client)
    a, b = make_agent(client, "A"), make_agent(client, "B")
    call = make_call(pid)
    with session_scope() as db:
        db.add(Span(project_id=pid, call_log_id=call, trace_id=secrets.token_hex(8), span_id=secrets.token_hex(4), name="turn",
                    start_time=datetime.now(timezone.utc), end_time=datetime.now(timezone.utc)))

    r = link(client, call, a)
    assert r.status_code == 200, r.text
    assert r.json()["agent_id"] == a and "scores" in r.json()
    assert client.get(f"/api/v1/calls/{call}").json()["agent_id"] == a
    assert [c["id"] for c in client.get("/api/v1/calls", params={"agent_id": a}).json()] == [call]
    with session_scope() as db:  # its trace follows, so the agent's Traces tab shows it
        assert {s.agent_id for s in db.query(Span).filter(Span.call_log_id == call)} == {a}

    assert link(client, call, b).json()["agent_id"] == b
    assert client.get("/api/v1/calls", params={"agent_id": a}).json() == []

    assert link(client, call, None).json()["agent_id"] is None
    with session_scope() as db:
        assert db.get(CallLog, call).agent_id is None
        assert {s.agent_id for s in db.query(Span).filter(Span.call_log_id == call)} == {None}


def test_rejects_other_projects_and_loop_calls(client):
    pid = project_id(client)
    call = make_call(pid)
    with TestClient(app) as other:
        sign_in(other, "Call agent link elsewhere")
        foreign_agent = make_agent(other, "Foreign")
        foreign_call = make_call(project_id(other))
        assert link(other, call, None).status_code == 404  # another project's conversation
    assert link(client, foreign_call, None).status_code == 404
    r = link(client, call, foreign_agent)
    assert r.status_code == 422 and "agent" in r.json()["detail"].lower()
    assert link(client, call, 99_999_999).status_code == 422
    assert client.patch("/api/v1/calls/99999999", json={"agent_id": None}).status_code == 404
    with session_scope() as db:
        assert db.get(CallLog, call).agent_id is None

    a = make_agent(client)
    for env in ("simulation", "uat"):
        loop_call = make_call(pid, a, environment=env)
        r = link(client, loop_call, make_agent(client))
        assert r.status_code == 409, (env, r.text)
        with session_scope() as db:
            assert db.get(CallLog, loop_call).agent_id == a
    # a body without agent_id changes nothing
    linked = make_call(pid, a)
    assert client.patch(f"/api/v1/calls/{linked}", json={}).json()["agent_id"] == a


def test_relinking_recounts_results_and_lists_what_now_applies(client):
    pid = project_id(client)
    a, b = make_agent(client, "A"), make_agent(client, "B")
    shared = make_metric(pid, name="Shared")
    own_a = make_metric(pid, a, name="Only A")
    own_b = make_metric(pid, b, name="Only B", role="observational")  # never run here: a Deciding one would leave it incomplete
    call = make_call(pid, None, [(shared, True), (own_a, False)])
    with session_scope() as db:  # unlinked: A's metric does not apply, so the shared pass decides
        assert db.get(CallLog, call).success is True

    r = link(client, call, a).json()
    assert r["success"] is False  # A's own metric failed and now counts
    assert {s["metric_id"]: s["counts"] for s in r["scores"]} == {shared: True, own_a: True}
    assert offered(r, shared, own_a, own_b) == []  # every metric of A has a result

    r = link(client, call, b).json()
    assert r["success"] is True  # A's failure is kept but no longer counts
    assert {s["metric_id"]: s["counts"] for s in r["scores"]} == {shared: True, own_a: False}
    assert offered(r, shared, own_a, own_b) == [own_b]  # offered, not run
    # the call page reads them too, to show a pass with its coverage ("1 not scored yet")
    assert offered(client.get(f"/api/v1/calls/{call}").json(), shared, own_a, own_b) == [own_b]
    assert next(m["name"] for m in r["unscored_metrics"] if m["id"] == own_b).startswith("Only B")
    with session_scope() as db:
        assert db.get(CallLog, call).success is True
        assert db.query(Score).filter(Score.call_log_id == call, Score.metric_id == own_b).count() == 0

    # B scored on its own metrics only: the shared result stops counting, the verdict has nothing left
    with session_scope() as db:
        db.get(Agent, b).provider_config = {"eval_scope": "agent"}
    r = link(client, call, b).json()
    assert r["success"] is None and {s["metric_id"]: s["counts"] for s in r["scores"]} == {shared: False, own_a: False}
    assert offered(r, shared, own_a, own_b) == [own_b]

    # a metric switched off for the agent is neither counted nor offered
    c = make_agent(client, "C")
    with session_scope() as db:
        db.add(AgentMetricOff(agent_id=c, metric_id=shared))
    r = link(client, call, c).json()
    assert r["success"] is None and offered(r, shared, own_a, own_b) == []

    # back to A: its earlier failure counts again, without scoring
    assert link(client, call, a).json()["success"] is False


def test_the_offered_metrics_score_only_when_asked(client, monkeypatch):
    pid = project_id(client)
    a = make_agent(client)
    shared = make_metric(pid, name="Shared")
    own = make_metric(pid, a, name="Own")
    call = make_call(pid, None, [(shared, True)])
    r = link(client, call, a).json()
    assert offered(r, shared, own) == [own]

    asked = []

    async def fake_score(call_id, only_ids=None):
        asked.append((call_id, only_ids))

    from app.services import scoring
    monkeypatch.setattr(scoring, "_score", fake_score)
    r = client.post(f"/api/v1/calls/{call}/evaluate", json={"metric_ids": [own]})
    assert r.status_code == 202, r.text
    idle()
    assert asked == [(call, [own])]


def test_no_transcript_offers_nothing(client):
    pid = project_id(client)
    a = make_agent(client)
    make_metric(pid, a)
    with session_scope() as db:
        row = CallLog(project_id=pid, source="api", external_id=f"audio-{secrets.token_hex(4)}", status="completed", transcript=[])
        db.add(row)
        db.flush()
        call = row.id
    r = link(client, call, a).json()
    assert r["agent_id"] == a and r["unscored_metrics"] == []


def released_issue(pid, agent, mid):
    """An issue on `mid` released in a version two days ago: the loop now watches live conversations for it."""
    with session_scope() as db:
        issue = Issue(project_id=pid, agent_id=agent, title="t", cause=f"c{secrets.token_hex(3)}", metric_id=mid, metric_name="m", status="fixed")
        db.add(issue)
        db.flush()
        db.add(AgentVersion(project_id=pid, agent_id=agent, number=1, status="live", source="fix", issue_ids=[issue.id],
                            released_at=utcnow() - timedelta(days=2)))
        return issue.id


def test_link_old_failure_waits_for_diagnosis(client):
    """A failure scored an hour ago, linked now, has only just arrived on the agent: it waits for diagnosis like any new
    failure instead of reopening the released issue as undiagnosed straight away."""
    pid = project_id(client)
    agent = make_agent(client)
    mid = make_metric(pid)
    iid = released_issue(pid, agent, mid)
    now = utcnow()
    cid = make_call(pid, None, results=[(mid, False)], call_started_at=now - timedelta(days=1))
    with session_scope() as db:
        for s in db.query(Score).filter(Score.call_log_id == cid):
            s.created_at = now - timedelta(hours=1)
    assert link(client, cid, agent).status_code == 200
    with session_scope() as db:
        issue = db.get(Issue, iid)
        assert (issue.status, issue.reopened or 0) == ("fixed", 0)
        meta = db.get(CallLog, cid).call_metadata or {}
        assert "loop_recheck" not in meta and meta.get("linked_at")
        assert cid in loop_stages.waiting(db, agent)  # "Diagnose N waiting failures" covers it

    # ten minutes after the link, an undiagnosed failure counts against the issue, as for any other
    with session_scope() as db:
        call = db.get(CallLog, cid)
        call.call_metadata = {**call.call_metadata, "linked_at": (now - timedelta(minutes=11)).isoformat()}
    with session_scope() as db:
        loop_stages.advance(db, agent)
    with session_scope() as db:
        assert db.get(Issue, iid).status == "open"


def test_a_diagnosis_from_the_old_agent_does_not_carry_over(client):
    """'Diagnosis read it and found nothing' was about the old agent's issues: on the new agent it waits again."""
    pid = project_id(client)
    a, b = make_agent(client, "A"), make_agent(client, "B")
    mid = make_metric(pid)
    iid = released_issue(pid, b, mid)
    cid = make_call(pid, a, results=[(mid, False)], call_started_at=utcnow() - timedelta(days=1))
    with session_scope() as db:
        loop_stages.mark_examined(db, db.get(CallLog, cid))
    assert link(client, cid, b).status_code == 200
    with session_scope() as db:
        assert db.get(Issue, iid).status == "fixed"
        assert "loop_examined" not in (db.get(CallLog, cid).call_metadata or {})
        assert cid in loop_stages.waiting(db, b)


def test_a_moved_call_leaves_the_old_agents_open_issues(client):
    pid = project_id(client)
    a, b = make_agent(client, "A"), make_agent(client, "B")
    mid = make_metric(pid)
    cid = make_call(pid, a, results=[(mid, False)])
    other = make_call(pid, a, results=[(mid, False)])
    ev = lambda c: {"call_id": c, "quote": "q", "span": ""}  # noqa: E731
    with session_scope() as db:
        rows = {
            "open": Issue(project_id=pid, agent_id=a, title="o", cause="open", metric_id=mid, metric_name="m", status="open", evidence=[ev(cid), ev(other)]),
            "only": Issue(project_id=pid, agent_id=a, title="s", cause="only", metric_id=mid, metric_name="m2", status="open", evidence=[ev(cid)]),
            "fixed": Issue(project_id=pid, agent_id=a, title="f", cause="fixed", metric_id=mid, metric_name="m3", status="fixed", evidence=[ev(cid), ev(other)]),
        }
        db.add_all(rows.values())
        db.flush()
        ids = {k: v.id for k, v in rows.items()}
    assert link(client, cid, b).status_code == 200
    with session_scope() as db:
        got = {k: (db.get(Issue, i).status, [e["call_id"] for e in db.get(Issue, i).evidence]) for k, i in ids.items()}
    assert got["open"] == ("open", [other])
    assert got["only"] == ("open", [cid])  # its only evidence: kept, so the issue (and any draft or replay on it) keeps a conversation
    assert got["fixed"] == ("fixed", [cid, other])


def test_moving_a_diagnosed_call_away_and_back_restores_its_diagnosis(client):
    """Moving a conversation to another agent and back is undoable: a failure the loop already diagnosed on its agent
    (read and found nothing, or cited by an open issue) is still diagnosed when it returns, and its stale timer does not
    start again. Only a genuinely new agent waits for diagnosis afresh."""
    pid = project_id(client)
    a, b = make_agent(client, "A"), make_agent(client, "B")
    mid = make_metric(pid)
    cid = make_call(pid, a, results=[(mid, False)], call_started_at=utcnow() - timedelta(days=1))
    other = make_call(pid, a, results=[(mid, False)])
    ev = lambda c: {"call_id": c, "quote": f"q{c}", "span": "s"}  # noqa: E731
    with session_scope() as db:
        rows = {
            "open": Issue(project_id=pid, agent_id=a, title="o", cause="open", metric_id=mid, metric_name="m", status="open", evidence=[ev(cid), ev(other)]),
            "closed_later": Issue(project_id=pid, agent_id=a, title="c", cause="closed", metric_id=mid, metric_name="m2", status="open", evidence=[ev(other), ev(cid)]),
        }
        db.add_all(rows.values())
        db.flush()
        ids = {k: v.id for k, v in rows.items()}
        loop_stages.mark_examined(db, db.get(CallLog, cid))
        examined = db.get(CallLog, cid).call_metadata["loop_examined"]
    with session_scope() as db:
        assert cid not in loop_stages.waiting(db, a)

    assert link(client, cid, b).status_code == 200
    with session_scope() as db:
        assert [e["call_id"] for e in db.get(Issue, ids["open"]).evidence] == [other]
        db.get(Issue, ids["closed_later"]).status = "resolved"  # an issue that is no longer open does not get it back

    assert link(client, cid, a).status_code == 200
    with session_scope() as db:
        meta = db.get(CallLog, cid).call_metadata or {}
        assert meta.get("loop_examined") == examined
        assert "linked_at" not in meta  # no fresh stale timer: it was diagnosed here before
        assert not (meta.get("moved_from") or {}).get(str(a))
        assert db.get(Issue, ids["open"]).evidence == [ev(other), ev(cid)]
        assert [e["call_id"] for e in db.get(Issue, ids["closed_later"]).evidence] == [other]
        assert cid not in loop_stages.waiting(db, a)

    # moving again to B, which never diagnosed it, still waits there as before
    assert link(client, cid, b).status_code == 200
    with session_scope() as db:
        meta = db.get(CallLog, cid).call_metadata or {}
        assert "loop_examined" not in meta and meta.get("linked_at")


def test_a_return_to_an_agent_that_never_diagnosed_it_waits_as_before(client):
    pid = project_id(client)
    a, b = make_agent(client, "A"), make_agent(client, "B")
    mid = make_metric(pid)
    cid = make_call(pid, a, results=[(mid, False)])
    assert link(client, cid, b).status_code == 200
    with session_scope() as db:
        first = db.get(CallLog, cid).call_metadata["linked_at"]
    assert link(client, cid, a).status_code == 200
    with session_scope() as db:
        meta = db.get(CallLog, cid).call_metadata
        assert meta["linked_at"] >= first and "loop_examined" not in meta and not meta.get("moved_from")


def test_unlinking_and_relinking_a_diagnosed_call_restores_it(client):
    pid = project_id(client)
    a = make_agent(client, "A")
    mid = make_metric(pid)
    cid = make_call(pid, a, results=[(mid, False)])
    with session_scope() as db:
        call = db.get(CallLog, cid)
        call.call_metadata = {"linked_at": "2026-12-01T00:00:00+00:00"}
        db.flush()
        loop_stages.mark_examined(db, call)
    assert link(client, cid, None).status_code == 200
    assert link(client, cid, a).status_code == 200
    with session_scope() as db:
        meta = db.get(CallLog, cid).call_metadata
        assert meta.get("loop_examined") and meta["linked_at"] == "2026-12-01T00:00:00+00:00"


def test_a_call_still_cited_on_its_old_agent_returns_without_a_fresh_timer(client):
    """An open issue whose only evidence is the conversation keeps citing it after the move: it was diagnosed there,
    so going back does not restart the stale timer."""
    pid = project_id(client)
    a, b = make_agent(client, "A"), make_agent(client, "B")
    mid = make_metric(pid)
    cid = make_call(pid, a, results=[(mid, False)])
    with session_scope() as db:
        db.add(Issue(project_id=pid, agent_id=a, title="s", cause="only", metric_id=mid, metric_name="m", status="open",
                     evidence=[{"call_id": cid, "quote": "q", "span": "", "note": ""}]))
    assert link(client, cid, b).status_code == 200
    assert link(client, cid, a).status_code == 200
    with session_scope() as db:
        meta = db.get(CallLog, cid).call_metadata or {}
        assert "linked_at" not in meta and not meta.get("moved_from")
