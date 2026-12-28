# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The fix drafter stays inside the issues it was given and drafts many issues in small batches.

The model is stubbed at chat_json: these tests check what is done with its reply."""
import asyncio
import secrets
from types import SimpleNamespace

import pytest
from app import fixer
from app.db import session_scope
from app.main import app
from app.models import AgentVersion, CallLog, Issue
from app.providers.llm import LLMConfig, ModelOutputError
from fastapi.testclient import TestClient
from conftest import sign_in

REAL_PROPOSE = fixer.propose
PROMPT = "You are Meera from Kaveri Bank.\nGive a rough answer about fees.\nCheck identity with the date of birth."
FEES = SimpleNamespace(id=1, kind="business", title="Quoted vague fees", evidence=[{"span": "00:10", "quote": "It is roughly a few hundred rupees."}])
RESTATE = SimpleNamespace(id=2, kind="business", title="Did not restate the request", evidence=[{"span": "00:04", "quote": "Okay, anything else?"}])


def stub(monkeypatch, reply, sent=None):
    async def chat_json(llm, messages, **kw):
        if sent is not None:
            sent.append({"messages": messages, **kw})
        return reply

    monkeypatch.setattr(fixer, "chat_json", chat_json)


def test_the_drafter_is_asked_for_a_schema_and_to_cite_its_evidence(monkeypatch):
    sent = []
    stub(monkeypatch, {"hunks": [], "suggestions": [], "rationale": ""}, sent)
    asyncio.run(REAL_PROPOSE(PROMPT, [FEES], LLMConfig("mock", "mock")))
    schema = sent[0]["schema"]
    assert schema is fixer.ProposeReply
    assert "evidence" in fixer._Hunk.model_fields and "suggestions" in schema.model_fields
    system = sent[0]["messages"][0]["content"]
    assert "suggestions" in system and "evidence" in system


def test_an_edit_whose_before_is_not_in_the_prompt_is_set_aside_not_appended(monkeypatch):
    stub(monkeypatch, {"hunks": [
        {"issue_id": 1, "target": "prompt", "evidence": "It is roughly a few hundred rupees.", "before": "Quote rough fees.", "after": "Quote the exact fee schedule.", "why": "Vague."},
        # the same line with different spacing still matches
        {"issue_id": 1, "target": "prompt", "evidence": "It is roughly a few hundred rupees.", "before": "Give a rough   answer about fees.", "after": "Give the exact fee.", "why": "Vague."},
    ], "suggestions": [], "rationale": "Exact fees."})
    hunks, _ = asyncio.run(REAL_PROPOSE(PROMPT, [FEES], LLMConfig("mock", "mock")))
    unmatched, matched = hunks
    assert unmatched["set_aside"] and "not in the current prompt" in unmatched["set_aside"]
    assert not matched.get("set_aside") and matched["before"] == "Give a rough answer about fees."
    out = fixer.apply_hunks(PROMPT, hunks)
    assert "Quote the exact fee schedule." not in out  # never turned into an extra, conflicting rule
    assert "Give the exact fee." in out and "rough answer" not in out


def test_an_edit_filed_under_the_wrong_issue_moves_to_the_issue_it_cites(monkeypatch):
    stub(monkeypatch, {"hunks": [
        {"issue_id": 2, "target": "prompt", "evidence": "It is roughly a few hundred rupees", "before": "Give a rough answer about fees.", "after": "Quote the exact fee.", "why": "Fees."},
    ], "suggestions": [], "rationale": ""})
    (hunk,), _ = asyncio.run(REAL_PROPOSE(PROMPT, [FEES, RESTATE], LLMConfig("mock", "mock")))
    assert hunk["issue_id"] == 1 and hunk["moved_from"] == 2 and not hunk.get("set_aside")


def test_an_edit_outside_the_selected_issues_is_set_aside(monkeypatch):
    stub(monkeypatch, {"hunks": [
        {"issue_id": 2, "target": "prompt", "evidence": "Okay, anything else?", "before": "", "after": "Restate what the caller asked for.", "why": "Restate."},
        # cites nothing from the selected issues: a change nobody chose to make
        {"issue_id": 2, "target": "prompt", "evidence": "Please hold while I verify you.", "before": "Check identity with the date of birth.", "after": "Check identity with the PAN.", "why": "Stronger."},
    ], "suggestions": [{"before": "Give a rough answer about fees.", "after": "Quote exact fees.", "why": "Also vague."}], "rationale": ""})
    hunks, _ = asyncio.run(REAL_PROPOSE(PROMPT, [RESTATE], LLMConfig("mock", "mock")))
    applied = [h for h in hunks if not h.get("set_aside")]
    aside = [h for h in hunks if h.get("set_aside")]
    assert [h["after"] for h in applied] == ["Restate what the caller asked for."]
    assert {h["after"] for h in aside} == {"Check identity with the PAN.", "Quote exact fees."}
    out = fixer.apply_hunks(PROMPT, hunks)
    assert "date of birth" in out and "PAN" not in out and "Quote exact fees." not in out


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c, f"Scope {secrets.token_hex(3)}")
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
        yield c


def agent_with_issues(client, n):
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    agent = client.post("/api/v1/agents", json={"name": f"Scope {secrets.token_hex(3)}", "provider": "vapi", "description": PROMPT}).json()
    ids = []
    with session_scope() as db:
        for k in range(n):
            call = CallLog(project_id=pid, agent_id=agent["id"], source="seed", external_id=f"sc-{secrets.token_hex(4)}", success=False,
                           transcript=[{"role": "agent", "content": f"Mistake {k}.", "start_time": 0}])
            db.add(call)
            db.flush()
            issue = Issue(project_id=pid, agent_id=agent["id"], title=f"Mistake {k}", kind="business", cause=f"mistake_{k}", metric_name="M",
                          evidence=[{"call_id": call.id, "quote": f"Mistake {k}.", "span": "00:00", "note": ""}], status="open")
            db.add(issue)
            db.flush()
            ids.append(issue.id)
    return agent["id"], ids


def test_a_fix_for_many_issues_is_drafted_in_batches_of_five(client, monkeypatch):
    agent_id, ids = agent_with_issues(client, 12)
    seen = []

    async def propose(prompt, issues, llm, guidance="", **kw):
        seen.append(([i.id for i in issues], prompt))
        return [{"issue_id": i.id, "target": "prompt", "before": "", "after": f"Never say mistake {i.title[-1]}.", "why": "."} for i in issues], f"Batch {len(seen)}."

    monkeypatch.setattr(fixer, "propose", propose)
    r = client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": ids})
    assert r.status_code == 200, r.text
    assert [len(b) for b, _ in seen] == [5, 5, 2]
    assert sorted(i for b, _ in seen for i in b) == sorted(ids)
    # each batch builds on the prompt the earlier batches produced, and the draft carries all of it
    assert "Never say mistake 0." in seen[1][1] and "Never say mistake 5." in seen[2][1]
    version = r.json()["version"]
    assert len(version["hunks"]) == 12 and sorted(version["issue_ids"]) == sorted(ids)
    assert version["prompt"].count("Never say mistake") == 12


def test_set_aside_edits_are_kept_on_the_draft_but_not_applied(client, monkeypatch):
    agent_id, ids = agent_with_issues(client, 1)

    async def propose(prompt, issues, llm, guidance="", **kw):
        return [{"issue_id": ids[0], "target": "prompt", "before": "", "after": "Apply me.", "why": "."},
                {"issue_id": ids[0], "target": "prompt", "before": "Missing line.", "after": "Not me.", "why": ".", "set_aside": "Its line is not in the current prompt."}], ""

    monkeypatch.setattr(fixer, "propose", propose)
    version = client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": ids}).json()["version"]
    assert [h["after"] for h in version["hunks"]] == ["Apply me."]
    assert [h["after"] for h in version["set_aside"]] == ["Not me."]
    assert "Not me." not in version["prompt"]


def test_only_set_aside_edits_is_a_readable_422(client, monkeypatch):
    agent_id, ids = agent_with_issues(client, 1)

    async def propose(prompt, issues, llm, guidance="", **kw):
        return [{"issue_id": ids[0], "target": "prompt", "before": "Missing.", "after": "Not me.", "why": ".", "set_aside": "Its line is not in the current prompt."}], ""

    monkeypatch.setattr(fixer, "propose", propose)
    r = client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": ids})
    assert r.status_code == 422 and "set aside" in r.json()["detail"]
    assert [h["after"] for h in r.json()["set_aside"]] == ["Not me."]  # kept visible, not thrown away


def test_an_unreadable_model_reply_is_a_readable_424_and_changes_nothing(client, monkeypatch):
    agent_id, ids = agent_with_issues(client, 1)

    async def propose(prompt, issues, llm, guidance="", **kw):
        raise ModelOutputError("The model's reply could not be read as JSON (not valid JSON).")

    monkeypatch.setattr(fixer, "propose", propose)
    r = client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": ids})
    assert r.status_code == 424 and "could not be read" in r.json()["detail"]
    with session_scope() as db:
        # no draft; the baseline of today's prompt is recorded before the model is asked, in a short transaction
        assert db.query(AgentVersion).filter(AgentVersion.agent_id == agent_id, AgentVersion.source == "fix").count() == 0


def test_evidence_matching_allows_uat_findings_elisions_and_any_script(monkeypatch):
    hindi = SimpleNamespace(id=3, kind="business", title="शुल्क गलत बताया", evidence=[{"span": "00:02", "quote": "शुल्क लगभग पाँच सौ रुपये है, सर।"}])
    stub(monkeypatch, {"hunks": [
        # a UAT finding the revision was shown
        {"issue_id": 1, "target": "prompt", "evidence": "said the fee was roughly 500 on the UAT call", "before": "", "after": "A.", "why": "."},
        # an elided quote
        {"issue_id": 1, "target": "prompt", "evidence": "It is roughly ... hundred rupees", "before": "", "after": "B.", "why": "."},
        # Devanagari, vowel signs included
        {"issue_id": 3, "target": "prompt", "evidence": "शुल्क लगभग पाँच सौ", "before": "", "after": "C.", "why": "."},
    ], "suggestions": [], "rationale": ""})
    findings = '- issue 1, check "Exact fees", on a UAT voice call: The agent said the fee was roughly 500 on the UAT call.'
    hunks, _ = asyncio.run(REAL_PROPOSE(PROMPT, [FEES, hindi], LLMConfig("mock", "mock"), findings=findings))
    assert [(h["after"], h.get("set_aside")) for h in hunks] == [("A.", None), ("B.", None), ("C.", None)]
    assert fixer._norm("पाँच") == "पाँच"


def test_a_hunk_citing_nothing_is_set_aside_unless_one_issue_was_chosen(monkeypatch):
    reply = {"hunks": [{"issue_id": 1, "target": "prompt", "evidence": "", "before": "", "after": "Quote exact fees.", "why": "."}], "suggestions": [], "rationale": ""}
    stub(monkeypatch, reply)
    (one,), _ = asyncio.run(REAL_PROPOSE(PROMPT, [FEES], LLMConfig("mock", "mock")))
    assert not one.get("set_aside")
    (two,), _ = asyncio.run(REAL_PROPOSE(PROMPT, [FEES, RESTATE], LLMConfig("mock", "mock")))
    assert two["set_aside"] == fixer.OUT_OF_SCOPE


def test_rebuilding_without_a_change_sets_aside_the_edits_that_depended_on_it():
    first = {"issue_id": 1, "target": "prompt", "before": "Give a rough answer about fees.", "after": "Quote the fee.", "why": "."}
    later = {"issue_id": 2, "target": "prompt", "before": "Quote the fee.", "after": "Quote the fee and restate the request.", "why": "."}
    other = {"issue_id": 2, "target": "prompt", "before": "", "after": "Restate the request.", "why": "."}
    prompt, applied, aside = fixer.rebuild(PROMPT, [later, other])  # #1's change was taken out
    assert applied == [other] and aside == [{**later, "set_aside": fixer.STALE_LINE}]
    assert "Restate the request." in prompt and "rough answer" in prompt


def test_a_failed_later_batch_keeps_the_batches_already_drafted(client, monkeypatch):
    agent_id, ids = agent_with_issues(client, 7)
    calls = []

    async def propose(prompt, issues, llm, guidance="", **kw):
        calls.append([i.id for i in issues])
        if len(calls) == 2:
            raise ModelOutputError("The model's reply could not be read as JSON (not valid JSON).")
        return [{"issue_id": i.id, "target": "prompt", "before": "", "after": f"Rule {i.id}.", "why": "."} for i in issues], "First five."

    monkeypatch.setattr(fixer, "propose", propose)
    r = client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": ids})
    assert r.status_code == 200, r.text
    version = r.json()["version"]
    assert version["issue_ids"] == sorted(ids)[:5] and len(version["hunks"]) == 5
    assert "not drafted" in version["note"] and all(f"#{i}" in version["note"] for i in sorted(ids)[5:])


def test_simulated_check_calls_are_never_picked_as_controls(client, monkeypatch):
    agent_id, ids = agent_with_issues(client, 1)
    pid = client.get("/api/v1/auth/me").json()["project"]["id"]
    with session_scope() as db:
        sim = CallLog(project_id=pid, agent_id=agent_id, source="replay", external_id=f"sim-{secrets.token_hex(4)}", success=True, environment="simulation", transcript=[])
        real = CallLog(project_id=pid, agent_id=agent_id, source="seed", external_id=f"ok-{secrets.token_hex(4)}", success=True, transcript=[])
        db.add_all([sim, real])
        db.flush()
        sim_id, real_id = sim.id, real.id

    async def propose(prompt, issues, llm, guidance="", **kw):
        return [{"issue_id": ids[0], "target": "prompt", "before": "", "after": "Rule.", "why": "."}], ""

    monkeypatch.setattr(fixer, "propose", propose)
    controls = client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": ids}).json()["version"]["test"]["control_ids"]
    assert real_id in controls and sim_id not in controls
