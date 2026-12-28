# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Every change to an agent's prompt is a version with who and when: a Setup edit,
a Sync from the platform and a rollback. Drafts build on the agent's current prompt, a draft built on an older one
cannot be released, publishing warns when the platform's prompt was edited there, and a rollback reopens the issues
only later versions fixed."""
import secrets

import pytest
from app import fixer, prompt_versions, stack
from app.db import session_scope
from app.integrations.vapi import VapiClient
from app.main import app
from app.models import Agent, AgentVersion, CallLog, Issue
from fastapi.testclient import TestClient
from conftest import sign_in

EMAIL = f"editor-{secrets.token_hex(3)}@example.test"
PLATFORM = {"prompt": "Platform prompt."}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c, f"Versions {secrets.token_hex(3)}", email=EMAIL, name="Asha Editor")
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
        yield c


@pytest.fixture(autouse=True)
def platform(monkeypatch):
    PLATFORM["prompt"] = "Platform prompt."
    PLATFORM["pushed"] = []

    async def get_assistant(self, assistant_id):
        return {"id": assistant_id, "name": "Meera", "model": {"model": "gpt-4.1", "messages": [{"role": "system", "content": PLATFORM["prompt"]}]}, "firstMessage": "Hello."}

    async def set_system_prompt(self, assistant_id, prompt):
        PLATFORM["pushed"].append(prompt)
        PLATFORM["prompt"] = prompt
        return {}

    monkeypatch.setattr(VapiClient, "get_assistant", get_assistant)
    monkeypatch.setattr(VapiClient, "set_system_prompt", set_system_prompt)
    monkeypatch.setattr(stack, "require_secret", lambda *_a, **_k: type("S", (), {"value": "k"})())


def new_agent(client, prompt="Be brief."):
    return client.post("/api/v1/agents", json={"name": f"V {secrets.token_hex(3)}", "provider": "vapi", "description": prompt,
                                               "provider_config": {"assistant_id": "3f1c2a9e-1b2c-4d5e-8f90-123456789abc"}}).json()["id"]


def versions(agent_id):
    with session_scope() as db:
        return [(v.number, v.status, v.source, v.note, v.prompt, v.created_by) for v in db.query(AgentVersion).filter(AgentVersion.agent_id == agent_id).order_by(AgentVersion.number)]


def new_agent_with_no_platform(client, prompt):
    """Its replay stands as its UAT run, so its draft can pass UAT here."""
    agent_id = new_agent(client, prompt)
    with session_scope() as db:
        db.get(Agent, agent_id).provider_config = {}
    return agent_id


def test_a_setup_edit_is_a_version_with_who_and_when(client):
    agent_id = new_agent(client, "Be brief.")
    assert client.patch(f"/api/v1/agents/{agent_id}", json={"name": "Renamed"}).status_code == 200
    assert versions(agent_id) == []  # no prompt change, no version
    assert client.patch(f"/api/v1/agents/{agent_id}", json={"description": "Be brief and kind."}).status_code == 200
    (v1, v2) = versions(agent_id)
    assert v1[:3] == (1, "retired", "manual") and v1[4] == "Be brief."  # what it said before, kept
    assert v2[:5] == (2, "live", "manual", "Edited in Setup", "Be brief and kind.") and v2[5] == EMAIL
    assert client.patch(f"/api/v1/agents/{agent_id}", json={"description": "Be kind."}).status_code == 200
    assert [(n, s) for n, s, *_ in versions(agent_id)] == [(1, "retired"), (2, "retired"), (3, "live")]
    out = client.get(f"/api/v1/agents/{agent_id}/loop").json()
    assert out["versions"][-1]["created_by"] == EMAIL and out["versions"][-1]["created_at"]
    assert out["prompt_drift"] is False


def test_sync_from_the_platform_keeps_the_local_prompt_as_a_version(client):
    agent_id = new_agent(client, "Local edit.")
    PLATFORM["prompt"] = "Platform prompt."
    assert client.post(f"/api/v1/agents/{agent_id}/sync").status_code == 200
    rows = versions(agent_id)
    assert [r[4] for r in rows] == ["Local edit.", "Platform prompt."]
    assert rows[-1][1:4] == ("live", "manual", "Synced from Vapi") and rows[-1][5] == EMAIL
    assert client.post(f"/api/v1/agents/{agent_id}/sync").status_code == 200
    assert len(versions(agent_id)) == 2  # same prompt again: nothing new


def add_issue(agent_id, title="Vague fees"):
    with session_scope() as db:
        agent = db.get(Agent, agent_id)
        call = CallLog(project_id=agent.project_id, agent_id=agent_id, source="seed", external_id=f"pv-{secrets.token_hex(4)}", success=False,
                       transcript=[{"role": "agent", "content": "Roughly.", "start_time": 0}])
        db.add(call)
        db.flush()
        issue = Issue(project_id=agent.project_id, agent_id=agent_id, title=title, kind="business", cause=f"c_{secrets.token_hex(3)}", metric_name="M",
                      evidence=[{"call_id": call.id, "quote": "Roughly.", "span": "00:00", "note": ""}], status="open")
        db.add(issue)
        db.flush()
        return issue.id


@pytest.fixture()
def drafter(monkeypatch):
    seen = []

    async def propose(prompt, issues, llm, guidance="", **kw):
        seen.append(prompt)
        return [{"issue_id": i.id, "target": "prompt", "before": "", "after": f"Fix {i.title}.", "why": "."} for i in issues], "."

    async def replay(db, calls, controls, issues, prompt, llm, first_message=""):
        rows = [{"issue_id": i.id, "title": i.title, "passed": 1, "total": 1, "failing": []} for i in issues]
        return {"call_ids": [c.id for c in calls], "control_ids": [], "rows": rows, "controls": {"passed": 0, "total": 0, "regressions": []}}

    monkeypatch.setattr(fixer, "propose", propose)
    monkeypatch.setattr(fixer, "test", replay)
    return seen


def release(client, agent_id, number):
    assert client.post(f"/api/v1/agents/{agent_id}/versions/{number}/test").status_code == 200
    assert client.post(f"/api/v1/agents/{agent_id}/versions/{number}/uat").status_code == 200
    r = client.post(f"/api/v1/agents/{agent_id}/versions/{number}/deploy", json={"accept_untested": True})
    assert r.status_code == 200, r.text


def test_a_draft_builds_on_the_current_prompt_and_a_stale_draft_cannot_be_released(client, drafter):
    agent_id = new_agent(client, "Old prompt.")
    issue = add_issue(agent_id)
    client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [issue]})  # v1 baseline, v2 draft
    client.patch(f"/api/v1/agents/{agent_id}", json={"description": "Edited prompt."})  # v3, live
    other = add_issue(agent_id, "Did not restate")
    live = client.get(f"/api/v1/agents/{agent_id}/loop").json()["versions"][-1]
    assert live["status"] == "live" and live["prompt"] == "Edited prompt."
    r = client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [other], "base_version": live["number"]})
    assert drafter[-1] == "Edited prompt." and r.json()["version"]["prompt"].startswith("Edited prompt.")

    # v2 was drafted on the old prompt: releasing it would throw the Setup edit away
    stale = client.get(f"/api/v1/agents/{agent_id}/loop").json()["versions"][1]
    assert stale["number"] == 2 and stale["stale"] is True
    client.post(f"/api/v1/agents/{agent_id}/versions/2/test")
    client.post(f"/api/v1/agents/{agent_id}/versions/2/uat")
    r = client.post(f"/api/v1/agents/{agent_id}/versions/2/deploy", json={"accept_untested": True})
    assert r.status_code == 409 and "older prompt" in r.json()["detail"]

    # revising it rebuilds it on the current prompt, keeping its change
    r = client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [issue], "base_version": 2})
    assert drafter[-1] == "Edited prompt."
    assert r.json()["version"]["stale"] is False


def test_rollback_is_a_new_version_and_reopens_what_only_later_versions_fixed(client, drafter):
    agent_id = new_agent(client, "Base.")
    first, second = add_issue(agent_id, "First"), add_issue(agent_id, "Second")
    n = client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [first]}).json()["version"]["number"]
    release(client, agent_id, n)
    m = client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [second]}).json()["version"]["number"]
    release(client, agent_id, m)
    with session_scope() as db:
        assert {i.id: i.status for i in db.query(Issue).filter(Issue.agent_id == agent_id)} == {first: "fixed", second: "fixed"}
        db.get(Issue, second).status = "verified"

    r = client.post(f"/api/v1/agents/{agent_id}/versions/{n}/deploy", json={"accept_untested": True})
    assert r.status_code == 200
    rows = versions(agent_id)
    newest = rows[-1]
    assert newest[1:4] == ("live", "manual", f"Rolled back to v{n}") and newest[5] == EMAIL
    assert newest[4] == next(r[4] for r in rows if r[0] == n)
    assert [r[1] for r in rows if r[0] in (n, m)] == ["retired", "retired"]
    with session_scope() as db:
        assert db.get(Agent, agent_id).description == newest[4]
        assert {i.id: i.status for i in db.query(Issue).filter(Issue.agent_id == agent_id)} == {first: "fixed", second: "open"}
    assert r.json()["reopened"] == [second]


def test_publishing_warns_when_the_platform_prompt_was_edited_there(client, drafter):
    agent_id = new_agent(client, "Base.")
    PLATFORM["prompt"] = "Base."
    assert client.post(f"/api/v1/agents/{agent_id}/sync").status_code == 200  # what Vapi holds, as of now
    issue = add_issue(agent_id)
    n = client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [issue]}).json()["version"]["number"]
    client.post(f"/api/v1/agents/{agent_id}/versions/{n}/test")
    client.post(f"/api/v1/agents/{agent_id}/versions/{n}/uat")
    PLATFORM["prompt"] = "Someone edited this on Vapi."
    r = client.post(f"/api/v1/agents/{agent_id}/versions/{n}/deploy", json={"push": True, "accept_untested": True})
    assert r.status_code == 412 and "edited on Vapi" in r.json()["detail"] and PLATFORM["pushed"] == []
    r = client.post(f"/api/v1/agents/{agent_id}/versions/{n}/deploy", json={"push": True, "overwrite": True, "accept_untested": True})
    assert r.status_code == 200 and PLATFORM["pushed"] and PLATFORM["pushed"][-1].startswith("Base.")
    assert r.json()["version"]["released_by"] == EMAIL


def test_an_unrecorded_prompt_shows_as_drift_and_the_script_records_it(client):
    agent_id = new_agent(client, "Recorded.")
    client.patch(f"/api/v1/agents/{agent_id}", json={"description": "Recorded twice."})
    with session_scope() as db:  # an edit from before versions were kept
        db.get(Agent, agent_id).description = "Edited before this fix."
    assert client.get(f"/api/v1/agents/{agent_id}/loop").json()["prompt_drift"] is True
    with session_scope() as db:
        assert prompt_versions.record_unversioned(db, dry_run=True).get(db.get(Agent, agent_id).project_id) == 1
    assert versions(agent_id)[-1][4] == "Recorded twice."  # dry run wrote nothing
    with session_scope() as db:
        prompt_versions.record_unversioned(db)
    with session_scope() as db:
        assert not prompt_versions.record_unversioned(db).get(db.get(Agent, agent_id).project_id)  # idempotent
    last = versions(agent_id)[-1]
    assert last[1:5] == ("live", "manual", prompt_versions.UNRECORDED_NOTE, "Edited before this fix.")
    assert client.get(f"/api/v1/agents/{agent_id}/loop").json()["prompt_drift"] is False


def test_recording_the_current_prompt_has_its_own_note(client):
    agent_id = new_agent(client, "Recorded.")
    client.patch(f"/api/v1/agents/{agent_id}", json={"description": "Recorded twice."})
    with session_scope() as db:  # an edit from before versions were kept
        db.get(Agent, agent_id).description = "Edited long ago."
    r = client.patch(f"/api/v1/agents/{agent_id}", json={"description": "Edited long ago.", "prompt_note": "recorded"})
    assert r.status_code == 200
    assert versions(agent_id)[-1][3] == "Recorded from the agent's current prompt"


def test_a_draft_that_passed_uat_is_not_releasable_once_a_setup_edit_makes_it_stale(client, drafter):
    """the loop reported a stale draft as releasable (the deploy refused it, the flag did not)."""
    agent_id = new_agent_with_no_platform(client, "Old prompt.")
    issue = add_issue(agent_id)
    n = client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [issue]}).json()["version"]["number"]
    assert client.post(f"/api/v1/agents/{agent_id}/versions/{n}/test").status_code == 200
    assert client.post(f"/api/v1/agents/{agent_id}/versions/{n}/uat").status_code == 200
    draft = next(v for v in client.get(f"/api/v1/agents/{agent_id}/loop").json()["versions"] if v["number"] == n)
    assert draft["uat_status"] == "passed" and draft["releasable"] is True and draft["stale"] is False

    client.patch(f"/api/v1/agents/{agent_id}", json={"description": "Edited prompt."})
    draft = next(v for v in client.get(f"/api/v1/agents/{agent_id}/loop").json()["versions"] if v["number"] == n)
    assert draft["stale"] is True and draft["uat_status"] == "passed"
    assert draft["releasable"] is False


def test_a_stale_draft_that_passed_uat_is_not_placed_as_ready_to_release(client, drafter):
    """the issue of a stale draft sat under Release, "passed UAT, ready to release"."""
    agent_id = new_agent_with_no_platform(client, "Old prompt.")
    issue = add_issue(agent_id)
    n = client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [issue]}).json()["version"]["number"]
    client.post(f"/api/v1/agents/{agent_id}/versions/{n}/test")
    client.post(f"/api/v1/agents/{agent_id}/versions/{n}/uat")
    loop = client.get(f"/api/v1/agents/{agent_id}/loop").json()
    row = next(i for i in loop["issues"] if i["id"] == issue)
    assert row["stage"] == "release" and next(st["count"] for st in loop["stages"] if st["key"] == "release") == 1

    client.patch(f"/api/v1/agents/{agent_id}", json={"description": "Edited prompt."})
    loop = client.get(f"/api/v1/agents/{agent_id}/loop").json()
    row = next(i for i in loop["issues"] if i["id"] == issue)
    assert row["stage"] == "fix" and "older prompt" in row["note"]
    assert next(st["count"] for st in loop["stages"] if st["key"] == "release") == 0
