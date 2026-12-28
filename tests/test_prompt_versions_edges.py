# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Prompt versioning edge cases from the independent review of fix/prompt-versioning: false 412s, rollbacks after
a re-fix, edits during a background Draft fix, and every sequence keeping one live version and losing nothing."""
import secrets

from background import worker  # noqa: F401
from app.services import loop_jobs
from app import fixer, prompt_versions
from app.db import session_scope
from app.integrations.elevenlabs import ElevenLabsClient
from app.integrations.vapi import VapiClient
from app.models import Agent, AgentVersion, Issue
from test_prompt_versions import PLATFORM, add_issue, client, drafter, new_agent, platform, release, versions  # noqa: F401

A = "/api/v1/agents"


def live_count(agent_id):
    return sum(1 for v in versions(agent_id) if v[1] == "live")


def ready(client, agent_id, n):
    assert client.post(f"{A}/{agent_id}/versions/{n}/test").status_code == 200
    assert client.post(f"{A}/{agent_id}/versions/{n}/uat").status_code == 200


def fix(client, agent_id, ids, base=None):
    body = {"issue_ids": ids, **({"base_version": base} if base else {})}
    r = client.post(f"{A}/{agent_id}/loop/fix", json=body)
    assert r.status_code == 200, r.text
    return r.json()["version"]["number"]


# 412 false positives: the local prompt differs from the platform's for reasons that are not a platform edit

def test_412_false_positive_after_setup_edit(client, drafter):
    agent_id = new_agent(client, "Platform prompt.")  # in sync with the platform
    client.patch(f"{A}/{agent_id}", json={"description": "Local edit."})  # Setup edit, never pushed
    n = fix(client, agent_id, [add_issue(agent_id)])
    ready(client, agent_id, n)
    r = client.post(f"{A}/{agent_id}/versions/{n}/deploy", json={"push": True, "accept_untested": True})
    # nobody touched Vapi; the prompt there is what was last synced
    assert r.status_code == 200, r.json()


def test_412_false_positive_after_copy_release(client, drafter):
    agent_id = new_agent(client, "Platform prompt.")
    n = fix(client, agent_id, [add_issue(agent_id, "One")])
    ready(client, agent_id, n)
    assert client.post(f"{A}/{agent_id}/versions/{n}/deploy", json={"push": False, "accept_untested": True}).status_code == 200  # "Copy prompt"
    m = fix(client, agent_id, [add_issue(agent_id, "Two")])
    ready(client, agent_id, m)
    r = client.post(f"{A}/{agent_id}/versions/{m}/deploy", json={"push": True, "accept_untested": True})
    assert r.status_code == 200, r.json()


def test_platform_read_failure_publishes_without_warning(client, drafter, monkeypatch):
    agent_id = new_agent(client, "Platform prompt.")
    n = fix(client, agent_id, [add_issue(agent_id)])
    ready(client, agent_id, n)

    async def boom(self, assistant_id):
        raise RuntimeError("vapi down")

    monkeypatch.setattr(VapiClient, "get_assistant", boom)
    r = client.post(f"{A}/{agent_id}/versions/{n}/deploy", json={"push": True, "accept_untested": True})
    # a read failure does not block publishing, but says the check could not run
    assert r.status_code == 200 and PLATFORM["pushed"] and "could not be read" in r.json()["platform_check"]


def test_elevenlabs_412_and_overwrite(client, drafter, monkeypatch):
    remote = {"prompt": "EL prompt.", "pushed": []}

    async def get_agent(self, agent_id):
        return {"agent_id": agent_id, "conversation_config": {"agent": {"prompt": {"prompt": remote["prompt"]}, "first_message": "Hi"}}}

    async def set_system_prompt(self, agent_id, prompt):
        remote["pushed"].append(prompt)
        return {}

    async def set_first_message(self, agent_id, text):
        return {}

    monkeypatch.setattr(ElevenLabsClient, "get_agent", get_agent)
    monkeypatch.setattr(ElevenLabsClient, "set_system_prompt", set_system_prompt)
    monkeypatch.setattr(ElevenLabsClient, "set_first_message", set_first_message)
    agent_id = client.post(A, json={"name": f"E {secrets.token_hex(3)}", "provider": "elevenlabs", "description": "EL prompt.",
                                    "provider_config": {"agent_id": "agent_abc123"}}).json()["id"]
    n = fix(client, agent_id, [add_issue(agent_id)])
    assert client.post(f"{A}/{agent_id}/versions/{n}/test").status_code == 200
    with session_scope() as db:  # a voice agent's UAT phones it; mark it passed instead
        v = db.query(AgentVersion).filter_by(agent_id=agent_id, number=n).one()
        v.test = {**v.test, "uat": {"status": "passed", "rows": []}}
    assert client.post(f"{A}/{agent_id}/sync").status_code == 200  # the baseline: what ElevenLabs held
    remote["prompt"] = "Edited on ElevenLabs."
    r = client.post(f"{A}/{agent_id}/versions/{n}/deploy", json={"push": True, "accept_untested": True})
    assert r.status_code == 412 and "ElevenLabs" in r.json()["detail"] and not remote["pushed"]
    r = client.post(f"{A}/{agent_id}/versions/{n}/deploy", json={"push": True, "overwrite": True, "accept_untested": True})
    assert r.status_code == 200 and remote["pushed"]


def test_bolna_push_is_422_not_412(client, drafter):
    agent_id = client.post(A, json={"name": f"B {secrets.token_hex(3)}", "provider": "bolna", "description": "Bolna.",
                                    "provider_config": {"agent_id": "bolna-1"}}).json()["id"]
    n = fix(client, agent_id, [add_issue(agent_id)])
    ready(client, agent_id, n)
    r = client.post(f"{A}/{agent_id}/versions/{n}/deploy", json={"push": True, "accept_untested": True})
    assert r.status_code == 422
    assert live_count(agent_id) == 1 and versions(agent_id)[-1][1] == "draft"  # nothing changed locally


# sequences: exactly one live, nothing lost

def test_sequences_keep_one_live_and_lose_nothing(client, drafter):
    agent_id = new_agent(client, "P0.")
    # non-prompt edits: no versions
    client.patch(f"{A}/{agent_id}", json={"name": "Renamed", "language": "hi"})
    client.patch(f"{A}/{agent_id}", json={"name": "Renamed2", "description": "P0."})  # same prompt sent along (the Setup form does this)
    assert versions(agent_id) == []
    # a whitespace-only edit is kept but is not a version, and an explicit null changes nothing
    client.patch(f"{A}/{agent_id}", json={"description": "P0. "})
    client.patch(f"{A}/{agent_id}", json={"description": None})
    assert versions(agent_id) == []
    with session_scope() as db:
        assert db.get(Agent, agent_id).description == "P0. "
    # two edits in a row
    client.patch(f"{A}/{agent_id}", json={"description": "P1."})
    client.patch(f"{A}/{agent_id}", json={"description": "P2."})
    assert live_count(agent_id) == 1 and versions(agent_id)[-1][4] == "P2."
    # edit -> draft -> release
    n = fix(client, agent_id, [add_issue(agent_id)])
    assert versions(agent_id)[-1][4].startswith("P2.")
    release(client, agent_id, n)
    assert live_count(agent_id) == 1
    # sync -> rollback
    PLATFORM["prompt"] = "Remote."
    assert client.post(f"{A}/{agent_id}/sync").status_code == 200
    assert live_count(agent_id) == 1
    r = client.post(f"{A}/{agent_id}/versions/{n}/deploy", json={"accept_untested": True})
    assert r.status_code == 200 and live_count(agent_id) == 1
    with session_scope() as db:
        assert db.get(Agent, agent_id).description == next(v[4] for v in versions(agent_id) if v[0] == n)
    # rollback -> edit -> release
    client.patch(f"{A}/{agent_id}", json={"description": "After rollback."})
    m = fix(client, agent_id, [add_issue(agent_id, "B")])
    release(client, agent_id, m)
    assert live_count(agent_id) == 1
    with session_scope() as db:
        assert db.get(Agent, agent_id).description.startswith("After rollback.")
    # every prompt ever used is still a version
    prompts = {v[4] for v in versions(agent_id)}
    assert {"P0. ", "P1.", "P2.", "Remote.", "After rollback."} <= prompts
    numbers = [v[0] for v in versions(agent_id)]
    assert numbers == list(range(1, len(numbers) + 1))


def test_rollback_to_same_prompt_twice(client, drafter):
    agent_id = new_agent(client, "Base.")
    a = add_issue(agent_id, "A")
    n = fix(client, agent_id, [a])
    release(client, agent_id, n)
    assert client.post(f"{A}/{agent_id}/versions/1/deploy", json={"accept_untested": True}).status_code == 200
    before = versions(agent_id)
    r = client.post(f"{A}/{agent_id}/versions/1/deploy", json={"accept_untested": True})  # v1 is retired; its prompt is already current
    assert r.status_code == 200 and live_count(agent_id) == 1
    assert len(versions(agent_id)) == len(before)


# rollback reopening by version number

def test_rollback_after_refix_reopens(client, drafter):
    agent_id = new_agent(client, "Base.")
    a = add_issue(agent_id, "A")
    n = fix(client, agent_id, [a])          # v2 fixes A
    release(client, agent_id, n)
    r = client.post(f"{A}/{agent_id}/versions/1/deploy", json={"accept_untested": True})   # rollback: v3 = Base., A reopened
    assert r.json()["reopened"] == [a]
    rb = versions(agent_id)[-1][0]
    m = fix(client, agent_id, [a])          # fix A again, on Base.
    release(client, agent_id, m)
    with session_scope() as db:
        assert db.get(Issue, a).status == "fixed"
    client.patch(f"{A}/{agent_id}", json={"description": "Unrelated edit."})  # so the rollback target's prompt is not current
    r = client.post(f"{A}/{agent_id}/versions/{rb}/deploy", json={"accept_untested": True})  # back to v3 = Base., which lacks A's fix
    with session_scope() as db:
        assert db.get(Issue, a).status == "open", f"A stays {db.get(Issue, a).status}; reopened={r.json()['reopened']}"


# race: a Setup edit while Draft fix runs in the background

def test_setup_edit_during_draft_job(client, monkeypatch):
    agent_id = new_agent(client, "Base.")
    client.patch(f"{A}/{agent_id}", json={"description": "Base 2."})  # v1, v2 exist and are committed
    issue = add_issue(agent_id)

    async def propose(prompt, issues, llm, guidance="", **kw):
        with session_scope() as db:  # someone saves the prompt in Setup meanwhile
            prompt_versions.record(db, db.get(Agent, agent_id), "Edited meanwhile.", "Edited in Setup", "x")
        return [{"issue_id": i.id, "target": "prompt", "before": "", "after": "Fix.", "why": "."} for i in issues], "."

    monkeypatch.setattr(fixer, "propose", propose)
    r = client.post(f"{A}/{agent_id}/loop/fix", json={"issue_ids": [issue]})
    job = client.get(f"{A}/{agent_id}/loop").json()["jobs"]["fix"]
    assert r.status_code == 200 and r.json()["version"] is not None, (r.status_code, r.text[:300], job)


def test_drift_notice_advice_save_in_setup_clears_it(client):
    agent_id = new_agent(client, "Recorded.")
    client.patch(f"{A}/{agent_id}", json={"description": "Recorded twice."})
    with session_scope() as db:
        db.get(Agent, agent_id).description = "Legacy edit."
    assert client.get(f"{A}/{agent_id}/loop").json()["prompt_drift"] is True
    # the notice says "saving it in Setup records it": the Setup form re-sends the same prompt
    client.patch(f"{A}/{agent_id}", json={"name": "Same", "description": "Legacy edit."})
    assert client.get(f"{A}/{agent_id}/loop").json()["prompt_drift"] is False


def test_setup_save_while_a_background_draft_fix_waits_on_the_model(client, monkeypatch):
    """On a fresh agent (no versions yet) a Setup save during a background Draft fix neither blocks nor breaks it."""
    import asyncio
    import time


    monkeypatch.setattr(loop_jobs, "RUN_INLINE", False)
    agent_id = new_agent(client, "Fresh.")
    issue = add_issue(agent_id)
    started, release_model = [], []

    async def propose(prompt, issues, llm, guidance="", **kw):
        started.append(True)
        while not release_model:
            await asyncio.sleep(0.01)
        return [{"issue_id": i.id, "target": "prompt", "before": "", "after": "Fix.", "why": "."} for i in issues], "."

    monkeypatch.setattr(fixer, "propose", propose)
    assert client.post(f"{A}/{agent_id}/loop/fix", json={"issue_ids": [issue]}).status_code == 200
    deadline = time.monotonic() + 10
    while not started and time.monotonic() < deadline:
        time.sleep(0.01)
    assert client.patch(f"{A}/{agent_id}", json={"description": "Saved meanwhile."}).status_code == 200  # not blocked
    release_model.append(True)
    while time.monotonic() < deadline:
        job = client.get(f"{A}/{agent_id}/loop").json()["jobs"]["fix"]
        if job["status"] != "running":
            break
        time.sleep(0.05)
    assert job["status"] == "done", job
    rows = versions(agent_id)
    assert [r[0] for r in rows] == list(range(1, len(rows) + 1)) and live_count(agent_id) == 1
    assert client.get(f"{A}/{agent_id}/loop").json()["versions"][-1]["stale"] is True  # drafted on the older prompt
