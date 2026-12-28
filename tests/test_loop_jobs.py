# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Find issues, Draft fix and Replay run as background jobs: the request answers "running" at once, the page
polls the loop state, a second run of the same step is refused, and a failure or a restart is recorded on the job.

The other loop tests run these jobs inside the request (conftest sets loop_jobs.RUN_INLINE); these run them for real."""
import asyncio
import secrets
import threading
import time

import pytest
from background import worker  # noqa: F401
from sqlalchemy import func, select
from app.services import loop_jobs
from app import fixer
from app.db import session_scope
from app.main import app
from app.models import Agent, AgentVersion, CallLog, Issue, Metric, Score
from app.providers.llm import ModelOutputError
from conftest import sign_in
from fastapi.testclient import TestClient

QUOTE = "Fees are roughly a few hundred."
GATE = threading.Event()  # a stubbed step holds until the test opens the gate


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c, f"Jobs {secrets.token_hex(3)}")
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
        yield c


@pytest.fixture(autouse=True)
def background(monkeypatch):
    monkeypatch.setattr(loop_jobs, "RUN_INLINE", False)
    GATE.clear()

    async def held():
        while not GATE.is_set():
            await asyncio.sleep(0.01)

    async def diagnose(call, failed, llm, open_causes, guidance=""):
        await held()
        return [{"cause": "vague_fees", "title": "Vague fees", "kind": "business", "metric_id": failed[0]["metric_id"], "metric_name": failed[0]["metric_name"],
                 "metric_names": [failed[0]["metric_name"]], "quote": QUOTE, "span": "00:01", "note": "Vague."}]

    async def propose(prompt, issues, llm, guidance="", **kw):
        await held()
        return [{"issue_id": i.id, "target": "prompt", "before": "", "after": "Quote exact fees.", "why": "."} for i in issues], "Exact fees."

    async def replay(db, calls, controls, issues, prompt, llm, first_message=""):
        await held()
        rows = [{"issue_id": i.id, "title": i.title, "passed": 1, "total": 1, "failing": []} for i in issues]
        return {"call_ids": [c.id for c in calls], "control_ids": [], "rows": rows, "controls": {"passed": 0, "total": 0, "regressions": []}}

    monkeypatch.setattr(fixer, "diagnose", diagnose)
    monkeypatch.setattr(fixer, "propose", propose)
    monkeypatch.setattr(fixer, "test", replay)
    yield
    GATE.set()  # nothing stays parked after a test


def until(client, agent_id, check, seconds=10.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        data = client.get(f"/api/v1/agents/{agent_id}/loop").json()
        if check(data):
            return data
        time.sleep(0.05)
    raise AssertionError(f"timed out; last state: {data.get('jobs')}")


def failing_agent(client):
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    agent = client.post("/api/v1/agents", json={"name": f"Jobs {secrets.token_hex(3)}", "provider": "vapi", "description": "Answer fee questions."}).json()
    with session_scope() as db:
        m = Metric(project_id=pid, agent_id=agent["id"], name="Exact fees", slug=f"m_{secrets.token_hex(4)}", type="llm_judge", eval_type="binary",
                   prompt="Exact fees?\n\n{{transcript}}", pass_condition={"op": "==", "value": True})
        db.add(m)
        db.flush()
        call = CallLog(project_id=pid, agent_id=agent["id"], source="seed", external_id=f"j-{secrets.token_hex(4)}", status="completed", success=False,
                       transcript=[{"role": "caller", "content": "What are the fees?", "start_time": 0}, {"role": "agent", "content": QUOTE, "start_time": 1}])
        db.add(call)
        db.flush()
        db.add(Score(project_id=pid, call_log_id=call.id, metric_id=m.id, metric_name=m.name, metric_type="llm_judge", eval_type="binary", status="ok", value=False, passed=False))
    return agent["id"]


def test_find_issues_answers_at_once_refuses_a_second_run_and_finishes_in_the_background(client):
    agent_id = failing_agent(client)
    r = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={})
    assert r.status_code == 200 and r.json()["jobs"]["diagnose"]["status"] == "running"
    assert r.json()["issues"] == []  # the model has not answered yet
    second = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={})
    assert second.status_code == 409 and "already" in second.json()["detail"].lower()
    GATE.set()
    data = until(client, agent_id, lambda d: d["jobs"]["diagnose"]["status"] != "running")
    assert data["jobs"]["diagnose"]["status"] == "done" and [i["title"] for i in data["issues"]] == ["Vague fees"]
    assert data["jobs"]["diagnose"]["finished_at"]


def test_draft_fix_and_replay_run_in_the_background(client):
    agent_id = failing_agent(client)
    GATE.set()
    client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={})
    issue_id = until(client, agent_id, lambda d: d["issues"])["issues"][0]["id"]
    GATE.clear()

    r = client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [issue_id]})
    assert r.status_code == 200 and r.json()["jobs"]["fix"]["status"] == "running" and r.json()["version"] is None
    assert client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [issue_id]}).status_code == 409
    GATE.set()
    data = until(client, agent_id, lambda d: d["jobs"]["fix"]["status"] != "running")
    assert data["jobs"]["fix"]["status"] == "done"
    draft = data["versions"][-1]
    assert draft["source"] == "fix" and "Quote exact fees." in draft["prompt"]

    GATE.clear()
    r = client.post(f"/api/v1/agents/{agent_id}/versions/{draft['number']}/test")
    assert r.status_code == 200 and r.json()["version"]["test"]["replay"]["status"] == "running"
    assert not r.json()["version"]["green"]  # an earlier scorecard is not shown as current while the replay runs
    assert client.post(f"/api/v1/agents/{agent_id}/versions/{draft['number']}/test").status_code == 409
    assert client.post(f"/api/v1/agents/{agent_id}/versions/{draft['number']}/uat").status_code == 409  # not until replay is done
    GATE.set()
    data = until(client, agent_id, lambda d: d["versions"][-1]["test"]["replay"]["status"] != "running")
    tested = data["versions"][-1]
    assert tested["test"]["replay"]["status"] == "done" and tested["green"] and tested["test"]["rows"][0]["passed"] == 1


def test_a_failed_job_is_recorded_with_a_readable_error(client, monkeypatch):
    agent_id = failing_agent(client)
    GATE.set()
    client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={})
    issue_id = until(client, agent_id, lambda d: d["issues"])["issues"][0]["id"]

    async def broken(prompt, issues, llm, guidance="", **kw):
        raise ModelOutputError("The model's reply could not be read as JSON (not valid JSON).")

    monkeypatch.setattr(fixer, "propose", broken)
    assert client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [issue_id]}).status_code == 200
    data = until(client, agent_id, lambda d: d["jobs"]["fix"]["status"] != "running")
    job = data["jobs"]["fix"]
    assert job["status"] == "failed" and "could not be read" in job["error"] and "ModelOutputError" not in job["error"]
    assert not [v for v in data["versions"] if v["source"] == "fix"]
    # the step can run again after a failure
    monkeypatch.setattr(fixer, "propose", lambda *a, **k: asyncio.sleep(0, ([{"issue_id": issue_id, "target": "prompt", "before": "", "after": "Exact.", "why": "."}], "")))
    assert client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [issue_id]}).status_code == 200
    assert until(client, agent_id, lambda d: d["jobs"]["fix"]["status"] != "running")["jobs"]["fix"]["status"] == "done"


def test_a_job_left_running_by_a_restart_reads_as_failed(client):
    agent_id = failing_agent(client)
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    with session_scope() as db:
        agent = db.get(Agent, agent_id)
        agent.loop_jobs = {"diagnose": {"status": "running", "started_at": "2026-01-01T10:00:00+00:00"}}
        issue = Issue(project_id=pid, agent_id=agent_id, title="T", kind="business", cause=f"c_{secrets.token_hex(3)}", metric_name="M", evidence=[], status="open")
        db.add(issue)
        db.flush()
        db.add(AgentVersion(project_id=pid, agent_id=agent_id, number=1, prompt="p", status="live", source="manual"))
        db.add(AgentVersion(project_id=pid, agent_id=agent_id, number=2, prompt="p2", status="draft", source="fix", issue_ids=[issue.id],
                            test={"call_ids": [], "replay": {"status": "running", "started_at": "2026-01-01T10:00:00+00:00"}}))
    # on read: no task in this process runs it, so it was cut off
    data = client.get(f"/api/v1/agents/{agent_id}/loop").json()
    assert data["jobs"]["diagnose"]["status"] == "failed" and "restarted" in data["jobs"]["diagnose"]["error"]
    assert data["versions"][-1]["test"]["replay"]["status"] == "failed"
    # and the step is free to run again
    GATE.set()
    assert client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={}).status_code == 200


def test_startup_marks_running_jobs_failed(client):
    agent_id = failing_agent(client)
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    with session_scope() as db:
        db.get(Agent, agent_id).loop_jobs = {"fix": {"status": "running"}}
        db.add(AgentVersion(project_id=pid, agent_id=agent_id, number=1, prompt="p", status="draft", source="fix", test={"replay": {"status": "running"}}))
    assert loop_jobs.reconcile() >= 2
    with session_scope() as db:
        assert db.get(Agent, agent_id).loop_jobs["fix"]["status"] == "failed"
        v = db.query(AgentVersion).filter(AgentVersion.agent_id == agent_id).one()
        assert v.test["replay"]["status"] == "failed" and "restarted" in v.test["replay"]["error"]


def test_a_young_running_job_without_a_task_is_left_alone(client):
    """Only startup or age decides a job was cut off: a poll never fails a run that may still be starting."""
    agent_id = failing_agent(client)
    with session_scope() as db:
        db.get(Agent, agent_id).loop_jobs = {"fix": {"status": "running", "started_at": loop_jobs.utcnow().isoformat()}}
    assert client.get(f"/api/v1/agents/{agent_id}/loop").json()["jobs"]["fix"]["status"] == "running"


def blocked_poll(client, monkeypatch, agent_id):
    """A GET /loop that stops halfway, after it read the job, until `go` is set; returns (thread, result holder, go)."""
    entered, go, out = threading.Event(), threading.Event(), {}
    real = loop_jobs.loop_stages.summarize

    def summarize(db, issues, versions, failing):
        if not entered.is_set():
            loop_jobs._job_of(db.get(Agent, agent_id), "fix")  # the poll has read the job (running) before it finishes
            entered.set()
            go.wait(10)
        return real(db, issues, versions, failing)

    monkeypatch.setattr(loop_jobs.loop_stages, "summarize", summarize)
    t = threading.Thread(target=lambda: out.update(r=client.get(f"/api/v1/agents/{agent_id}/loop")))
    t.start()
    assert entered.wait(10)
    return t, out, go


def test_a_poll_during_the_end_of_a_replay_keeps_its_scorecard(client, monkeypatch):
    agent_id = failing_agent(client)
    GATE.set()
    client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={})
    issue_id = until(client, agent_id, lambda d: d["issues"])["issues"][0]["id"]
    client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [issue_id]})
    number = until(client, agent_id, lambda d: d["jobs"]["fix"]["status"] == "done")["versions"][-1]["number"]
    GATE.clear()
    assert client.post(f"/api/v1/agents/{agent_id}/versions/{number}/test").status_code == 200
    t, out, go = blocked_poll(client, monkeypatch, agent_id)
    GATE.set()  # the replay finishes while the poll sits halfway
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        with session_scope() as db:
            v = db.query(AgentVersion).filter(AgentVersion.agent_id == agent_id, AgentVersion.number == number).one()
            if (v.test.get("replay") or {}).get("status") == "done":
                break
        time.sleep(0.05)
    go.set()
    t.join(10)
    assert out["r"].status_code == 200
    v = client.get(f"/api/v1/agents/{agent_id}/loop").json()["versions"][-1]
    assert v["test"]["replay"]["status"] == "done" and v["test"]["rows"][0]["passed"] == 1 and v["green"]


def test_a_poll_during_the_end_of_a_fix_keeps_it_done(client, monkeypatch):
    agent_id = failing_agent(client)
    GATE.set()
    client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={})
    issue_id = until(client, agent_id, lambda d: d["issues"])["issues"][0]["id"]
    GATE.clear()
    client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [issue_id]})
    t, out, go = blocked_poll(client, monkeypatch, agent_id)
    GATE.set()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        with session_scope() as db:
            if (db.get(Agent, agent_id).loop_jobs.get("fix") or {}).get("status") == "done":
                break
        time.sleep(0.05)
    go.set()
    t.join(10)
    assert out["r"].status_code == 200
    data = client.get(f"/api/v1/agents/{agent_id}/loop").json()
    assert data["jobs"]["fix"]["status"] == "done" and data["versions"][-1]["source"] == "fix"


def test_a_note_while_find_issues_runs_is_queued_and_analysed_next(client):
    agent_id = failing_agent(client)
    assert client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={}).status_code == 200
    with session_scope() as db:
        call_id = db.query(CallLog).filter(CallLog.agent_id == agent_id).first().id
    r = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"call_ids": [call_id]})
    assert r.status_code == 200 and r.json()["jobs"]["diagnose"]["queued"] == [call_id]
    GATE.set()
    data = until(client, agent_id, lambda d: d["jobs"]["diagnose"]["status"] == "done" and not d["jobs"]["diagnose"].get("queued"))
    assert data["issues"]


def test_a_fix_request_while_find_issues_waits_on_the_grouping_model_does_not_hang(client, monkeypatch):
    """Find issues commits its findings before it asks the model to group them, so a Draft fix (and the advance() of
    its answer, run off the event loop) never waits on a row the job holds across that call."""
    from app import issue_merge
    from app.providers.llm import LLMConfig

    agent_id = failing_agent(client)
    with session_scope() as db:
        agent = db.get(Agent, agent_id)
        call = db.query(CallLog).filter(CallLog.agent_id == agent_id).first()
        other = Issue(project_id=agent.project_id, agent_id=agent_id, title="Other", kind="business", cause="other_cause", metric_name="Exact fees",
                      evidence=[{"call_id": call.id, "quote": QUOTE, "span": "00:01", "note": ""}], status="open")
        db.add(other)
        db.flush()
        other_id = other.id
    grouping, done = threading.Event(), threading.Event()

    async def slow_groups(issues, llm):
        grouping.set()
        while not done.is_set():
            await asyncio.sleep(0.01)
        return []

    monkeypatch.setattr(loop_jobs, "_llm", lambda db, p: LLMConfig("anthropic", "claude-sonnet-5-5", "k"))
    monkeypatch.setattr(issue_merge, "_model_groups", slow_groups)
    GATE.set()
    assert client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={}).status_code == 200
    assert grouping.wait(10)
    out = {}
    t = threading.Thread(target=lambda: out.update(r=client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [other_id]})))
    t.start()
    t.join(10)
    hung = t.is_alive()
    done.set()
    t.join(10)
    assert not hung, "the fix request waited on the Find issues job"
    assert out["r"].status_code == 200
    until(client, agent_id, lambda d: d["jobs"]["diagnose"]["status"] != "running" and d["jobs"]["fix"]["status"] != "running")


def test_a_finished_find_issues_says_what_it_found(client, monkeypatch):
    agent_id = failing_agent(client)

    async def nothing(call, failed, llm, open_causes, guidance=""):
        return []

    monkeypatch.setattr(fixer, "diagnose", nothing)
    client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={})
    job = until(client, agent_id, lambda d: d["jobs"]["diagnose"]["status"] != "running")["jobs"]["diagnose"]
    assert job["status"] == "done" and job["text"] == "Analyzed 1 conversation: no root cause found"
    assert (job["new"], job["updated"], job["returning"]) == (0, 0, 0)
    assert job["failing"] == 1  # the page shows the summary while the failing count is still this


def _finding(cause, title):
    async def diagnose(call, failed, llm, open_causes, guidance=""):
        return [{"cause": cause, "title": title, "kind": "business", "metric_id": failed[0]["metric_id"], "metric_name": failed[0]["metric_name"],
                 "metric_names": [failed[0]["metric_name"]], "quote": QUOTE, "span": "00:01", "note": "Vague."}]
    return diagnose


def _existing_issue(agent_id, status="open", cause="vague_fees", title="Vague fees"):
    with session_scope() as db:
        agent = db.get(Agent, agent_id)
        m = db.scalars(select(Metric).where(Metric.agent_id == agent_id)).first()
        issue = Issue(project_id=agent.project_id, agent_id=agent_id, title=title, kind="business", cause=cause, metric_id=m.id,
                      metric_name=m.name, evidence=[], status=status)
        db.add(issue)
        db.flush()
        return issue.id


def _find_issues(client, agent_id):
    client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={})
    return until(client, agent_id, lambda d: d["jobs"]["diagnose"]["status"] != "running")["jobs"]["diagnose"]


def test_find_issues_counts_a_new_issue(client, monkeypatch):
    """the summary says how many issues are new, updated and returning."""
    monkeypatch.setattr(loop_jobs.settings, "loop_auto", False)
    agent_id = failing_agent(client)
    monkeypatch.setattr(fixer, "diagnose", _finding("vague_fees", "Vague fees"))
    job = _find_issues(client, agent_id)
    assert job["text"] == "Analyzed 1 conversation: found 1 new issue"
    assert (job["new"], job["updated"], job["returning"]) == (1, 0, 0)


def test_find_issues_that_only_renamed_an_issue_says_it_updated_it(client, monkeypatch):
    """A finding under a new cause slug that merges into an open issue is not a new root cause."""
    monkeypatch.setattr(loop_jobs.settings, "loop_auto", False)
    agent_id = failing_agent(client)
    _existing_issue(agent_id)
    monkeypatch.setattr(fixer, "diagnose", _finding("fees_not_exact", "Vague fees"))
    job = _find_issues(client, agent_id)
    assert job["text"] == "Analyzed 1 conversation: updated 1 issue"
    assert (job["new"], job["updated"], job["returning"]) == (0, 1, 0)
    with session_scope() as db:
        assert db.scalar(select(func.count()).select_from(Issue).where(Issue.agent_id == agent_id)) == 1


def test_find_issues_counts_a_returning_issue(client, monkeypatch):
    monkeypatch.setattr(loop_jobs.settings, "loop_auto", False)
    agent_id = failing_agent(client)
    _existing_issue(agent_id, status="fixed")
    monkeypatch.setattr(fixer, "diagnose", _finding("vague_fees", "Vague fees"))
    job = _find_issues(client, agent_id)
    assert job["text"] == "Analyzed 1 conversation: updated 1 issue (1 returning)"
    assert (job["new"], job["updated"], job["returning"]) == (0, 1, 1)


def test_find_issues_reports_issues_it_merged(client, monkeypatch):
    """Find issues merged one open issue into another (3 open issues became 2) and the summary did not say so."""
    monkeypatch.setattr(loop_jobs.settings, "loop_auto", False)
    agent_id = failing_agent(client)
    kept = _existing_issue(agent_id)
    gone = _existing_issue(agent_id, cause="fees_unclear", title="Vague fees")  # an open duplicate from an earlier run
    monkeypatch.setattr(fixer, "diagnose", _finding("vague_fees", "Vague fees"))
    job = _find_issues(client, agent_id)
    # which issue went into which, by id and title (production QA)
    assert job["text"] == f"Analyzed 1 conversation: updated 1 issue, merged #{gone} (Vague fees) into #{kept}"
    assert (job["new"], job["updated"], job["returning"], job["merged"]) == (0, 1, 0, 1) and job["merged_ids"] == [[gone, kept]]
    with session_scope() as db:
        assert db.get(Issue, kept) is not None and db.get(Issue, gone) is None


def test_find_issues_summary_wording():
    s = loop_jobs.diagnose_summary
    assert s(3, {"new": 2, "updated": 2, "returning": 1}) == "Analyzed 3 conversations: found 2 new issues, updated 2 issues (1 returning)"
    assert s(1, {"new": 0, "updated": 0, "returning": 0}) == "Analyzed 1 conversation: no root cause found"
    assert s(4, {"new": 0, "updated": 2, "returning": 0, "merged": 1}) == "Analyzed 4 conversations: updated 2 issues, merged 1 issue into another"
    assert s(4, {"new": 1, "updated": 0, "returning": 0, "merged": 2}) == "Analyzed 4 conversations: found 1 new issue, merged 2 issues into others"
