# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Draft fix scoped to chosen issues: a new issue gets a draft of its own, built on the agent's prompt, and an
issue whose fix is ready to release is not drafted again. The set-up is Ravi's from tests/test_loop_release_scope.py."""
import pytest
from app import fixer
from test_loop_release_scope import PROMPT, _issue, _loop, _version, client, setup  # noqa: F401 - client is a fixture


@pytest.fixture()
def drafter(monkeypatch):
    seen = []

    async def propose(prompt, issues, llm, guidance="", **_kw):
        seen.append({"prompt": prompt, "issues": [i.id for i in issues]})
        return [{"issue_id": i.id, "before": "", "after": f"Rule for #{i.id}."} for i in issues], "Drafted."

    monkeypatch.setattr(fixer, "propose", propose)
    return seen


def test_draft_fix_for_one_issue_builds_on_the_live_prompt_and_leaves_the_others_alone(client, drafter):
    s = setup(client)
    r = client.post(f"/api/v1/agents/{s['agent']}/loop/fix", json={"issue_ids": [s["d"]], "fresh": True})
    assert r.status_code == 200, r.text
    v = r.json()["version"]
    assert v["issue_ids"] == [s["d"]]
    # built on the agent's prompt now, not on a draft
    assert drafter[-1] == {"prompt": PROMPT, "issues": [s["d"]]}
    assert v["prompt"].startswith(PROMPT) and f"Rule for #{s['d']}." in v["prompt"]
    assert "Rule A" not in v["prompt"]
    # replayed on its own issue's conversations only (no closed issues on this agent)
    assert v["test"]["call_ids"] == [s["calls"][3]]
    assert not v["releasable"] and not v["stale"]
    data = _loop(client, s["agent"])
    # the ready fix is still offered, and the redraft still carries its issues
    assert _version(data, s["ready"])["releasable"] and _issue(data, s["a"])["stage"] == "release"
    assert _version(data, s["redraft"])["issue_ids"] == [s["a"], s["b"], s["c"]]
    assert _issue(data, s["d"])["version"] == v["number"]


def test_draft_fix_for_chosen_issues_skips_ones_with_a_fix_ready_to_release(client, drafter):
    s = setup(client)
    r = client.post(f"/api/v1/agents/{s['agent']}/loop/fix", json={"issue_ids": [s["a"], s["d"]], "fresh": True})
    assert r.status_code == 200, r.text
    assert r.json()["version"]["issue_ids"] == [s["d"]]
    assert drafter[-1]["issues"] == [s["d"]]
    refused = client.post(f"/api/v1/agents/{s['agent']}/loop/fix", json={"issue_ids": [s["a"]], "fresh": True})
    assert refused.status_code == 409 and "ready to release" in refused.json()["detail"]


def test_a_fresh_draft_ignores_a_draft_named_as_its_base(client, drafter):
    s = setup(client)
    r = client.post(f"/api/v1/agents/{s['agent']}/loop/fix", json={"issue_ids": [s["d"]], "fresh": True, "base_version": s["redraft"]})
    assert r.status_code == 200, r.text
    v = r.json()["version"]
    # not a revision of the redraft: its issues do not travel with it
    assert v["issue_ids"] == [s["d"]] and drafter[-1]["prompt"] == PROMPT


def test_redraft_for_all_still_drafts_every_issue_asked(client, drafter):
    s = setup(client)
    r = client.post(f"/api/v1/agents/{s['agent']}/loop/fix", json={"issue_ids": [s["a"], s["b"], s["c"], s["d"]], "base_version": s["live"]})
    assert r.status_code == 200, r.text
    assert r.json()["version"]["issue_ids"] == [s["a"], s["b"], s["c"], s["d"]]
