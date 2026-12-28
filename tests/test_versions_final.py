# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
# ruff: noqa: F811 - pytest fixtures imported from test_prompt_versions are named as test arguments
"""Prompt versioning and loop-job scenarios from the final review of phase 1: false 412s, edits that drop a
released fix, re-publishing a manual version, changes during a background Draft fix, and simultaneous clicks."""
import asyncio
import secrets
import threading
import time

import pytest
from background import worker  # noqa: F401
from app.services import loop_jobs, sim_jobs
from app.services import scoring
from app import fixer
from app.db import session_scope
from app.deps import Principal
from app.models import Agent, AgentVersion, CallLog, Issue, Project
from app.providers.llm import LLMConfig
from app.routers import loop
from test_prompt_versions import (  # noqa: F401
    PLATFORM,
    add_issue,
    client,
    drafter,
    new_agent,
    platform,
    release,
    versions,
)

A = "/api/v1/agents"


def fix(client, agent_id, ids, base=None):
    r = client.post(f"{A}/{agent_id}/loop/fix", json={"issue_ids": ids, **({"base_version": base} if base else {})})
    assert r.status_code == 200, r.text
    return r.json()["version"]["number"]


def ready(client, agent_id, n):
    assert client.post(f"{A}/{agent_id}/versions/{n}/test").status_code == 200
    assert client.post(f"{A}/{agent_id}/versions/{n}/uat").status_code == 200


def status(issue_id):
    with session_scope() as db:
        return db.get(Issue, issue_id).status


# 412 after a Copy-prompt release that the user then pasted into Vapi (the normal Copy flow)
def test_412_after_copy_release_pasted_on_platform(client, drafter):
    agent_id = new_agent(client, "Platform prompt.")
    assert client.post(f"{A}/{agent_id}/sync").status_code == 200  # baseline
    n = fix(client, agent_id, [add_issue(agent_id, "One")])
    ready(client, agent_id, n)
    assert client.post(f"{A}/{agent_id}/versions/{n}/deploy", json={"push": False, "accept_untested": True}).status_code == 200
    with session_scope() as db:
        PLATFORM["prompt"] = db.get(Agent, agent_id).description  # the user pasted the copied prompt into Vapi
    m = fix(client, agent_id, [add_issue(agent_id, "Two")])
    ready(client, agent_id, m)
    r = client.post(f"{A}/{agent_id}/versions/{m}/deploy", json={"push": True, "accept_untested": True})
    assert r.status_code == 200, r.json()


# a Setup edit that drops a released fix: the issue stays 'fixed', no version watches it
def test_setup_edit_dropping_a_released_fix(client, drafter):
    agent_id = new_agent(client, "Base.")
    a = add_issue(agent_id, "A")
    n = fix(client, agent_id, [a])
    release(client, agent_id, n)
    assert status(a) == "fixed"
    client.patch(f"{A}/{agent_id}", json={"description": "Base. Something else."})  # the fix text is gone
    live = versions(agent_id)[-1]
    with session_scope() as db:
        v = db.query(AgentVersion).filter_by(agent_id=agent_id, number=live[0]).one()
        ids = v.issue_ids
    print("after dropping fix: status", status(a), "live issue_ids", ids)
    assert status(a) == "open" or ids == [a], "issue stays fixed but no live version carries or watches it"


# manual edit after a release keeps the fix: checks (/confirm) run on the manual version (no voice platform)
def test_confirm_after_manual_edit_no_platform(client, drafter, monkeypatch):
    agent_id = client.post(A, json={"name": f"NP {secrets.token_hex(3)}", "description": "Base."}).json()["id"]
    a = add_issue(agent_id, "A")
    with session_scope() as db:  # give the evidence call caller turns so the replay has something
        call = db.get(CallLog, db.get(Issue, a).evidence[0]["call_id"])
        call.transcript = [{"role": "caller", "content": "Fees?", "start_time": 0}, {"role": "agent", "content": "Roughly.", "start_time": 1}]
    n = fix(client, agent_id, [a])
    release(client, agent_id, n)
    client.patch(f"{A}/{agent_id}", json={"description": f"Fix A. Also be kind. {versions(agent_id)[-1][4]}"})
    live = versions(agent_id)[-1]
    assert live[1:3] == ("live", "manual")
    loopd = client.get(f"{A}/{agent_id}/loop").json()
    lv = [v for v in loopd["versions"] if v["status"] == "live"][0]
    assert lv["issue_ids"] == [a]

    monkeypatch.setattr(sim_jobs, "_replay_llm", lambda db, project: LLMConfig("anthropic", "claude-sonnet-5-5", "k"))

    async def replay(llm, prompt, source, opening=""):
        return [{"role": "caller", "content": "Fees?", "start_time": 0}, {"role": "agent", "content": "Exactly 10.", "start_time": 1}]

    scored = []

    async def score(call_id):
        scored.append(call_id)

    monkeypatch.setattr(fixer, "_replay", replay)
    monkeypatch.setattr(scoring, "score_now", score)
    monkeypatch.setattr(scoring, "_score", lambda call_id, only_ids=None: score(call_id))
    r = client.post(f"{A}/{agent_id}/versions/{lv['number']}/confirm")
    assert r.status_code == 200, r.text
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        with session_scope() as db:
            v = db.query(AgentVersion).filter_by(agent_id=agent_id, number=lv["number"]).one()
            st = (v.test.get("confirm") or {}).get("status")
        if st != "running":
            break
        time.sleep(0.05)
    assert st == "done", v.test.get("confirm")
    assert scored


# re-publishing the live manual version turns a reopened watched issue back to 'fixed'
def test_redeploy_live_manual_version_does_not_close_reopened_issue(client, drafter):
    agent_id = new_agent(client, "Base.")
    a = add_issue(agent_id, "A")
    n = fix(client, agent_id, [a])
    release(client, agent_id, n)
    client.patch(f"{A}/{agent_id}", json={"description": f"{versions(agent_id)[-1][4]} Be kind."})
    live = versions(agent_id)[-1][0]
    with session_scope() as db:
        db.get(Issue, a).status = "open"  # failed again in production (advance)
    r = client.post(f"{A}/{agent_id}/versions/{live}/deploy", json={"push": True, "accept_untested": True})
    assert r.status_code == 200, r.text
    assert status(a) == "open", "re-publishing a manual version marked a reopened issue fixed"


# rollback reopening by content, extra shapes
def test_rollback_to_baseline_with_fix_text_kept_by_hand(client, drafter):
    agent_id = new_agent(client, "Base.")
    a = add_issue(agent_id, "A")
    n = fix(client, agent_id, [a])           # prompt: Base.\n\nFix A.
    release(client, agent_id, n)
    client.patch(f"{A}/{agent_id}", json={"description": "Base. Fix A. Extra."})
    extra = versions(agent_id)[-1][0]
    client.patch(f"{A}/{agent_id}", json={"description": "Totally new."})
    r = client.post(f"{A}/{agent_id}/versions/{extra}/deploy", json={"accept_untested": True})  # back to a manual version that carries the fix
    assert r.status_code == 200 and r.json()["reopened"] == [] and status(a) == "fixed"
    r = client.post(f"{A}/{agent_id}/versions/1/deploy", json={"accept_untested": True})  # back to before the fix
    assert r.json()["reopened"] == [a] and status(a) == "open"


# Sync and rollback while a background Draft fix waits on the model
@pytest.mark.parametrize("what", ["sync", "rollback", "setup"])
def test_change_during_background_fix(client, monkeypatch, what):
    monkeypatch.setattr(loop_jobs, "RUN_INLINE", False)
    agent_id = new_agent(client, "Base.")
    PLATFORM["prompt"] = "Base."
    client.patch(f"{A}/{agent_id}", json={"description": "Base two."})  # v1 Base., v2 Base two.
    issue = add_issue(agent_id)
    gate, started = threading.Event(), threading.Event()

    async def propose(prompt, issues, llm, guidance="", **kw):
        started.set()
        while not gate.is_set():
            await asyncio.sleep(0.01)
        return [{"issue_id": i.id, "target": "prompt", "before": "", "after": "Fix.", "why": "."} for i in issues], "."

    monkeypatch.setattr(fixer, "propose", propose)
    assert client.post(f"{A}/{agent_id}/loop/fix", json={"issue_ids": [issue]}).status_code == 200
    assert started.wait(10)
    PLATFORM["prompt"] = "Remote edit."
    if what == "sync":
        r = client.post(f"{A}/{agent_id}/sync")
    elif what == "rollback":
        r = client.post(f"{A}/{agent_id}/versions/1/deploy", json={"accept_untested": True})
    else:
        r = client.patch(f"{A}/{agent_id}", json={"description": "Setup meanwhile."})
    assert r.status_code == 200, r.text
    # a poll while it runs
    assert client.get(f"{A}/{agent_id}/loop").json()["jobs"]["fix"]["status"] == "running"
    gate.set()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        data = client.get(f"{A}/{agent_id}/loop").json()
        if data["jobs"]["fix"]["status"] != "running":
            break
        time.sleep(0.05)
    assert data["jobs"]["fix"]["status"] == "done", data["jobs"]["fix"]
    rows = versions(agent_id)
    assert [r[0] for r in rows] == list(range(1, len(rows) + 1))
    assert sum(1 for r in rows if r[1] == "live") == 1
    draft = data["versions"][-1]
    assert draft["source"] == "fix" and draft["stale"] is True
    assert client.post(f"{A}/{agent_id}/versions/{draft['number']}/deploy", json={"accept_untested": True}).status_code in (409,)


# two Draft fix clicks at the same moment (threads): one job
def test_two_simultaneous_fix_clicks(client, monkeypatch):
    monkeypatch.setattr(loop_jobs, "RUN_INLINE", False)
    agent_id = new_agent(client, "Base.")
    issue = add_issue(agent_id)
    gate = threading.Event()

    async def propose(prompt, issues, llm, guidance="", **kw):
        while not gate.is_set():
            await asyncio.sleep(0.01)
        return [{"issue_id": i.id, "target": "prompt", "before": "", "after": "Fix.", "why": "."} for i in issues], "."

    monkeypatch.setattr(fixer, "propose", propose)
    out = []
    ts = [threading.Thread(target=lambda: out.append(client.post(f"{A}/{agent_id}/loop/fix", json={"issue_ids": [issue]}).status_code)) for _ in range(4)]
    [t.start() for t in ts]
    [t.join(15) for t in ts]
    gate.set()
    assert sorted(out) == [200, 409, 409, 409], out
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and client.get(f"{A}/{agent_id}/loop").json()["jobs"]["fix"]["status"] == "running":
        time.sleep(0.05)
    assert len([v for v in versions(agent_id) if v[2] == "fix"]) == 1


# a poll in the window between _start_job's commit and _launch
def test_poll_between_start_and_launch(client, monkeypatch):
    monkeypatch.setattr(loop_jobs, "RUN_INLINE", False)
    agent_id = new_agent(client, "Base.")
    issue = add_issue(agent_id)
    real_launch = loop_jobs._launch
    seen = {}

    async def launch(make, aid, step, number=None, **args):
        def poll():
            with session_scope() as db:
                agent = db.get(Agent, aid)
                p = Principal(project=db.get(Project, agent.project_id))
                seen["jobs"] = loop.get_loop(aid, p, db)["jobs"]
        t = threading.Thread(target=poll)
        t.start()
        t.join(10)
        return await real_launch(make, aid, step, number, **args)

    async def propose(prompt, issues, llm, guidance="", **kw):
        return [{"issue_id": i.id, "target": "prompt", "before": "", "after": "Fix.", "why": "."} for i in issues], "."

    monkeypatch.setattr(loop_jobs, "_launch", launch)
    monkeypatch.setattr(fixer, "propose", propose)
    assert client.post(f"{A}/{agent_id}/loop/fix", json={"issue_ids": [issue]}).status_code == 200
    assert seen["jobs"]["fix"]["status"] == "running"
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        job = client.get(f"{A}/{agent_id}/loop").json()["jobs"]["fix"]
        if job["status"] != "running":
            break
        time.sleep(0.05)
    assert job["status"] == "done", job


# a long (>30 min) job whose task is alive is never failed by a poll; one with an old started_at in another worker would be
def test_long_running_job_with_task_alive(client, monkeypatch):
    monkeypatch.setattr(loop_jobs, "RUN_INLINE", False)
    monkeypatch.setattr(loop_jobs, "JOB_STALE_AFTER", loop_jobs.timedelta(seconds=0))
    agent_id = new_agent(client, "Base.")
    issue = add_issue(agent_id)
    gate = threading.Event()

    async def propose(prompt, issues, llm, guidance="", **kw):
        while not gate.is_set():
            await asyncio.sleep(0.01)
        return [{"issue_id": i.id, "target": "prompt", "before": "", "after": "Fix.", "why": "."} for i in issues], "."

    monkeypatch.setattr(fixer, "propose", propose)
    assert client.post(f"{A}/{agent_id}/loop/fix", json={"issue_ids": [issue]}).status_code == 200
    time.sleep(0.2)
    assert client.get(f"{A}/{agent_id}/loop").json()["jobs"]["fix"]["status"] == "running"
    gate.set()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        job = client.get(f"{A}/{agent_id}/loop").json()["jobs"]["fix"]
        if job["status"] != "running":
            break
        time.sleep(0.05)
    assert job["status"] == "done", job


# the job saves its result and ends between the page reading the row and asking whether the job is alive
def test_long_job_that_ends_while_the_page_loads_is_not_shown_as_failed(client, monkeypatch):
    monkeypatch.setattr(loop_jobs, "JOB_STALE_AFTER", loop_jobs.timedelta(seconds=0))
    agent_id = new_agent(client, "Base.")
    started = "2026-01-01T00:00:00+00:00"
    with session_scope() as db:
        db.get(Agent, agent_id).loop_jobs = {"fix": {"status": "running", "started_at": started}}

    def ends_now(agent, step, number):
        with session_scope() as db:
            db.get(Agent, agent).loop_jobs = {"fix": {"status": "done", "started_at": started}}
        return False

    monkeypatch.setattr(loop_jobs, "_task_alive", ends_now)
    assert client.get(f"{A}/{agent_id}/loop").json()["jobs"]["fix"]["status"] == "done"


# bca1164: a simulated check call (what /confirm's replay writes) must not be a control
def test_simulated_check_call_is_not_a_control(client, drafter):
    agent_id = new_agent(client, "Base.")
    issue = add_issue(agent_id)
    with session_scope() as db:
        agent = db.get(Agent, agent_id)
        # exactly the shape sim_jobs._run_confirm_replay stores: source api, environment None (production), metadata simulated
        sim = CallLog(project_id=agent.project_id, agent_id=agent_id, source="api", external_id=f"check-v2-1-0-{secrets.token_hex(3)}", success=True,
                      environment=None, metadata_={"check": True, "simulated": True, "replayed_from": 1, "prompt_version": 2},
                      transcript=[{"role": "agent", "content": "Exactly.", "start_time": 0}]) if hasattr(CallLog, "metadata_") else None
        if sim is None:
            col = [c.key for c in CallLog.__mapper__.column_attrs if "meta" in c.key][0]
            sim = CallLog(project_id=agent.project_id, agent_id=agent_id, source="api", external_id=f"check-v2-1-0-{secrets.token_hex(3)}", success=True,
                          environment=None, transcript=[{"role": "agent", "content": "Exactly.", "start_time": 0}], **{col: {"check": True, "simulated": True}})
        db.add(sim)
        db.flush()
        sim_id = sim.id
    n = fix(client, agent_id, [issue])
    with session_scope() as db:
        controls = db.query(AgentVersion).filter_by(agent_id=agent_id, number=n).one().test["control_ids"]
    assert sim_id not in controls, "the simulated check call was picked as a known-good control"
