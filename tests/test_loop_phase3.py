# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Phase 3 loop fixes: Try again on a stale draft, restated causes, Mark resolved,
the caller brief on replays of uploads and the masked Bolna webhook token.

The model is stubbed; nothing here leaves the process.
"""
import secrets
from datetime import timedelta
from types import SimpleNamespace

import pytest
from app.services import loop_jobs, releases
from app import fixer, issue_merge, stack
from app.db import session_scope
from app.main import app
from app.models import AgentVersion, CallLog, Issue, utcnow
from app.routers import loop as loop_router
from fastapi.testclient import TestClient
from conftest import sign_in
from test_escalate import BASE, add_call, add_draft, add_issue, new_agent, row


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c, f"Phase3 loop {secrets.token_hex(3)}")
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
        yield c


@pytest.fixture(autouse=True)
def stubs(monkeypatch):
    async def propose(prompt, issues, llm, guidance="", findings="", first_message=""):
        return [{"issue_id": i.id, "before": "", "after": f"New rule for {i.title}."} for i in issues], "Drafted."

    monkeypatch.setattr(stack, "require_secret", lambda *_a, **_k: SimpleNamespace(value="test-key"))
    monkeypatch.setattr(fixer, "propose", propose)


def issue_of(loop, issue_id):
    return next(i for i in loop["issues"] if i["id"] == issue_id)


# Try again on an issue of a stale draft


def stale_draft_escalated(client):
    """#a was drafted in v2, then the prompt moved on (v3, a Setup edit, is live) and #a was handed to a person."""
    project_id, agent_id, (ma, _) = new_agent(client)
    a = add_issue(project_id, agent_id, ma, "Check A")
    add_draft(project_id, agent_id, 2, [a], [{"before": "", "after": "Rule A.", "issue_id": a}], rows=[row(a, 0, 1, [1])])
    # a Setup edit: the new prompt is saved as v3 and made live
    client.patch(f"/api/v1/agents/{agent_id}", json={"description": BASE + " Be brief."})
    with session_scope() as db:
        issue = db.get(Issue, a)
        issue.status, issue.escalated_reason, issue.escalated_at = "escalated", "Needs a tool.", utcnow()
    return project_id, agent_id, a


def test_try_again_on_an_issue_of_an_older_draft_leaves_it_without_a_fix(client):
    project_id, agent_id, a = stale_draft_escalated(client)
    loop = client.post(f"/api/v1/agents/{agent_id}/issues/{a}/reopen").json()
    issue = issue_of(loop, a)
    # before: tied to v2 ("Draft v2 was drafted on an older prompt"), so nothing drafted a new fix for it
    assert issue["status"] == "open" and issue["stage"] == "diagnose", issue
    v2 = next(v for v in loop["versions"] if v["number"] == 2)
    assert a not in v2["issue_ids"]
    # the failed attempt on v2 still counts
    assert issue["attempts"] == 1
    with session_scope() as db:
        agent = db.get(loop_router.Agent, agent_id)
        assert [i.id for i in loop_jobs._needs_draft(db, agent)] == [a]


def test_try_again_then_draft_builds_on_the_live_prompt(client):
    project_id, agent_id, a = stale_draft_escalated(client)
    client.post(f"/api/v1/agents/{agent_id}/issues/{a}/reopen")
    live = next(v["number"] for v in client.get(f"/api/v1/agents/{agent_id}/loop").json()["versions"] if v["status"] == "live")
    assert live > 2
    r = client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [a], "base_version": live})
    assert r.status_code == 200, r.text
    v = r.json()["version"]
    assert v["number"] == live + 1 and v["issue_ids"] == [a] and not v["stale"]
    assert v["prompt"].startswith(BASE + " Be brief.")


# a restated cause is the same issue


@pytest.mark.parametrize("old, new, same", [
    (("never_stated_exact_due_date", "Never stated the exact due date"), ("did_not_state_the_exact_due_date", "Did not state the exact due date"), True),
    (("never_stated_exact_due_date", "Never stated the exact due date"), ("no_exact_due_date_given", "The agent never gave the exact due date"), True),
    (("hold_without_reason", "Put on hold without a reason"), ("put_on_hold_without_reasons", "Put the caller on hold without reasons"), True),
    (("did_not_confirm_appointment_date", "Did not confirm the appointment date"), ("did_not_confirm_appointment_time", "Did not confirm the appointment time"), False),
    (("wrong_refund_amount", "Quoted the wrong refund amount"), ("refused_refund", "Refused a refund"), False),
    # an omission is not a wrong action, nor a mistimed one (verifier, 17 Dec)
    (("did_not_confirm_booking", "Did not confirm the booking"), ("confirmed_wrong_booking", "Confirmed the wrong booking"), False),
    (("never_quoted_refund_amount", "Never quoted the refund amount"), ("quoted_wrong_refund_amount", "Quoted the wrong refund amount"), False),
    (("did_not_offer_transfer_to_human", "Did not offer a transfer to a human"), ("offered_transfer_to_human_too_early", "Offered a transfer to a human too early"), False),
])
def test_same_cause(old, new, same):
    issue = SimpleNamespace(cause=old[0], title=old[1], metric_id=7)
    assert issue_merge.same_cause(issue, new[0], new[1], 7) is same


@pytest.mark.parametrize("old, new, same", [
    # negations spelled other ways fold into one, and stating/mentioning/giving are the same act (verifier, round 2)
    (("missed_refund_policy", "Missed the refund policy"), ("did_not_mention_the_refund_policy", "Did not mention the refund policy"), True),
    (("skipped_identity_verification", "Skipped identity verification"), ("did_not_verify_identity", "Did not verify identity"), True),
    (("unable_to_transfer_call", "Unable to transfer the call"), ("did_not_transfer_the_call", "Did not transfer the call"), True),
    (("didnt_give_due_date", "Didn't give the due date"), ("never_stated_due_date", "Never stated the due date"), True),
    (("bhugtan_tareekh_nahin_batai", "भुगतान की तारीख नहीं बताई"), ("bhugtan_tareekh_nahi_batai_gayi", "भुगतान की तारीख नहीं बताई गई"), True),
    # still apart: an omission and a wrong or mistimed action, and asking for something versus saying it
    (("failed_to_state_price", "Failed to state the price"), ("did_not_get_price", "Did not get the price"), False),
    (("did_not_confirm_booking", "Did not confirm the booking"), ("confirmed_wrong_booking", "Confirmed the wrong booking"), False),
    (("never_quoted_refund_amount", "Never quoted the refund amount"), ("quoted_wrong_refund_amount", "Quoted the wrong refund amount"), False),
    (("did_not_offer_transfer_to_human", "Did not offer a transfer to a human"), ("offered_transfer_to_human_too_early", "Offered a transfer to a human too early"), False),
])
def test_restatements_across_spellings_and_languages(old, new, same):
    issue = SimpleNamespace(cause=old[0], title=old[1], metric_id=7)
    assert issue_merge.same_cause(issue, new[0], new[1], 7) is same


@pytest.mark.parametrize("old, new, same", [
    # final round: short restatements, synonyms and Hinglish merge
    (("wrong_price_quoted", "Wrong price quoted"), ("quoted_incorrect_price", "Quoted incorrect price"), True),
    (("cant_hear_caller", "Can't hear caller"), ("cannot_hear_the_caller", "Cannot hear the caller"), True),
    (("agent_ne_date_confirm_nahi_kiya", "Agent ne date confirm nahi kiya"), ("agent_did_not_confirm_the_date", "Agent did not confirm the date"), True),
    (("did_not_ask_for_order_id", "Did not ask for order ID"), ("order_id_not_requested", "Order ID not requested"), True),
    # still apart: generic words alone, different acts, different things checked
    (("did_not_greet_caller", "Did not greet the caller"), ("did_not_thank_caller", "Did not thank the caller"), False),
    (("did_not_verify_identity", "Did not verify identity"), ("did_not_verify_address", "Did not verify address"), False),
    (("did_not_help_caller", "Did not help the caller"), ("agent_did_not_greet_customer", "Agent did not greet the customer"), False),
    (("caller_put_on_hold", "Caller was put on hold"), ("caller_not_told_wait_time", "Caller was not told the wait time"), False),
])
def test_short_restatements_synonyms_and_hinglish(old, new, same):
    issue = SimpleNamespace(cause=old[0], title=old[1], metric_id=7)
    assert issue_merge.same_cause(issue, new[0], new[1], 7) is same


def test_devanagari_titles_keep_their_words():
    assert issue_merge._words("भुगतान की तारीख नहीं बताई") >= {"भुगतान", "तारीख", "बताई", "not"}


def test_a_restated_cause_on_another_metric_is_not_the_same():
    issue = SimpleNamespace(cause="never_stated_exact_due_date", title="Never stated the exact due date", metric_id=7)
    assert issue_merge.same_cause(issue, "did_not_state_the_exact_due_date", "Did not state the exact due date", 8) is False
    # the exact slug is the same root cause whatever metric failed this time, as before
    assert issue_merge.same_cause(issue, "never_stated_exact_due_date", "", 8) is True
    assert issue_merge.find_issue([issue], "did_not_state_the_exact_due_date", "Did not state the exact due date", 8) is None
    assert issue_merge.find_issue([issue], "did_not_state_the_exact_due_date", "Did not state the exact due date", 7) is issue


def test_diagnose_counts_a_restated_closed_cause_as_returning(client, monkeypatch):
    project_id, agent_id, (ma, _) = new_agent(client)
    first = add_call(project_id, agent_id, ma, "Check A", False, started=utcnow() - timedelta(days=3))
    a = add_issue(project_id, agent_id, ma, "Check A", cause="never_stated_exact_due_date", status="fixed", calls=[first])
    with session_scope() as db:
        db.get(Issue, a).title = "Never stated the exact due date"
        db.add(AgentVersion(project_id=project_id, agent_id=agent_id, number=2, prompt="p", status="live", source="fix", issue_ids=[a], hunks=[],
                            released_at=utcnow() - timedelta(days=1), test={}))
    later = add_call(project_id, agent_id, ma, "Check A", False, started=utcnow())

    async def diagnose(call, failed, llm, open_causes, guidance=""):
        return [{"cause": "did_not_state_the_exact_due_date", "title": "Did not state the exact due date", "kind": "business", "metric_id": failed[0]["metric_id"],
                 "metric_name": failed[0]["metric_name"], "quote": "q", "span": "00:01", "note": "n"}]

    monkeypatch.setattr(fixer, "diagnose", diagnose)
    loop = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"call_ids": [later]}).json()
    assert [i["id"] for i in loop["issues"]] == [a]  # before: a second, "new" issue
    issue = issue_of(loop, a)
    assert issue["status"] == "open" and issue["reopened"] == 1 and later in {e["call_id"] for e in issue["evidence"]}
    job = loop["jobs"]["diagnose"]
    assert job["new"] == 0 and job["returning"] == 1, job


# Mark resolved


def test_mark_resolved_records_who_when_and_the_note(client):
    project_id, agent_id, (ma, _) = new_agent(client)
    a = add_issue(project_id, agent_id, ma, "Check A")
    assert client.post(f"/api/v1/agents/{agent_id}/issues/{a}/resolve", json={"note": "x"}).status_code == 409  # open: not with a person
    client.post(f"/api/v1/agents/{agent_id}/issues/{a}/escalate", json={"reason": "Needs a tool."})
    r = client.post(f"/api/v1/agents/{agent_id}/issues/{a}/resolve", json={"note": "  Added the refund tool on the platform.  "})
    assert r.status_code == 200, r.text
    loop = r.json()
    issue = issue_of(loop, a)
    assert issue["status"] == "resolved" and issue["stage"] == "closed"
    assert issue["resolved_note"] == "Added the refund tool on the platform." and issue["resolved_by"] and issue["resolved_at"]
    assert loop["escalated"] == [] and loop["counts"]["issues"] == 0
    assert "Resolved by" in issue["note"]
    agent = client.get(f"/api/v1/agents/{agent_id}").json()
    assert agent["issues"]["closed"] == 1 and agent["issues"]["needs_person"] == 0
    rows = client.get(f"/api/v1/loop/issues?agent_id={agent_id}").json()
    rows = rows["items"]
    assert next(x for x in rows if x["id"] == a)["state"] == "resolved"
    # not a permanent test: a person fixed it outside the prompt, so replaying its calls proves nothing
    with session_scope() as db:
        assert a not in [i.id for i in loop_router.loop_stages.locked_issues(db, agent_id)]
    # resolving twice is refused
    assert client.post(f"/api/v1/agents/{agent_id}/issues/{a}/resolve", json={}).status_code == 409


def test_a_resolved_cause_that_fails_again_later_comes_back(client, monkeypatch):
    project_id, agent_id, (ma, _) = new_agent(client)
    first = add_call(project_id, agent_id, ma, "Check A", False, started=utcnow() - timedelta(days=2))
    a = add_issue(project_id, agent_id, ma, "Check A", cause="hold_without_reason", status="escalated", calls=[first])
    client.post(f"/api/v1/agents/{agent_id}/issues/{a}/resolve", json={})
    later = add_call(project_id, agent_id, ma, "Check A", False, started=utcnow() + timedelta(seconds=5))

    async def diagnose(call, failed, llm, open_causes, guidance=""):
        return [{"cause": "hold_without_reason", "title": "Put on hold without a reason", "kind": "business", "metric_id": failed[0]["metric_id"],
                 "metric_name": failed[0]["metric_name"], "quote": "q", "span": "00:01", "note": "n"}]

    monkeypatch.setattr(fixer, "diagnose", diagnose)
    loop = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"call_ids": [later]}).json()
    issue = issue_of(loop, a)
    assert issue["status"] == "open" and issue["reopened"] == 1


# a caller brief for uploads


def test_uploaded_call_gets_a_brief_from_its_transcript():
    call = CallLog(transcript=[
        {"role": "agent", "content": "Hello, how can I help?"},
        {"role": "caller", "content": "Hi, I want to know why my claim is on hold."},
        {"role": "agent", "content": "Can I have your policy number?"},
        {"role": "caller", "content": "Sure, it is CH-48213."},
        {"role": "caller", "content": "Okay thanks."},
    ], call_metadata={}, dynamic_variables={"customer_name": "Asha", "system__call_sid": "x"})
    brief = fixer._caller_brief(call)
    assert "why my claim is on hold" in brief and "CH-48213" in brief and "Asha" in brief and "system__" not in brief
    # a test call's own brief wins
    call.call_metadata = {"scenario": "You are Ravi."}
    assert fixer._caller_brief(call) == "You are Ravi."
    # nothing to go on: the no-brief caller, as before
    assert fixer._caller_brief(CallLog(transcript=[], call_metadata={})) == ""


# the Bolna webhook token stays masked


def test_webhook_token_is_masked_everywhere_and_revealed_on_request(client):
    made = client.post("/api/v1/agents", json={"name": "Bolna p3", "provider": "bolna", "provider_config": {"agent_id": "b-p3"}}).json()
    assert "webhook_token" not in made["provider_config"] and made["provider_config"]["webhook_token_hint"].startswith("…")
    listed = next(a for a in client.get("/api/v1/agents").json() if a["id"] == made["id"])
    assert "webhook_token" not in listed["provider_config"]
    assert "webhook_token" not in client.get(f"/api/v1/agents/{made['id']}").json()["provider_config"]
    hook = client.get(f"/api/v1/agents/{made['id']}/webhook").json()
    token = hook["token"]
    assert len(token) > 20 and hook["path"] == f"/api/v1/hooks/bolna/{token}" and made["provider_config"]["webhook_token_hint"] == "…" + token[-4:]
    # a member may not read it
    member = sign_in(None, client.get("/api/v1/auth/me").json()["project"]["name"], role="viewer")
    assert client.get(f"/api/v1/agents/{made['id']}/webhook", headers=member).status_code == 403
    # saving the form (which carries the hint) keeps the token
    client.patch(f"/api/v1/agents/{made['id']}", json={"name": "Bolna p3b", "provider_config": listed["provider_config"]})
    assert client.get(f"/api/v1/agents/{made['id']}/webhook").json()["token"] == token
    # other platforms have none
    vapi = client.post("/api/v1/agents", json={"name": "V", "provider": "vapi"}).json()
    assert client.get(f"/api/v1/agents/{vapi['id']}/webhook").status_code == 404


# say why Publish cannot work


def test_publish_block_names_what_is_missing(client):
    no_id = client.post("/api/v1/agents", json={"name": "V0", "provider": "vapi"}).json()
    assert "no Vapi assistant ID" in client.get(f"/api/v1/agents/{no_id['id']}/loop").json()["publish_block"]
    good = client.post("/api/v1/agents", json={"name": "V1", "provider": "vapi", "provider_config": {"assistant_id": "00000000-0000-0000-0000-000000000001"}}).json()
    assert client.get(f"/api/v1/agents/{good['id']}/loop").json()["publish_block"].startswith("No Vapi credential")
    with session_scope() as db:
        from app.models import Credential
        db.add(Credential(project_id=good["project_id"], provider="vapi", name="default", secret_enc="x"))
    assert client.get(f"/api/v1/agents/{good['id']}/loop").json()["publish_block"] == ""
    # a stored id that is not a UUID (saved before ids were checked)
    with session_scope() as db:
        from app.models import Agent
        db.get(Agent, good["id"]).provider_config = {"assistant_id": "abc"}
    assert "UUID" in client.get(f"/api/v1/agents/{good['id']}/loop").json()["publish_block"]
    bolna = client.post("/api/v1/agents", json={"name": "B", "provider": "bolna", "provider_config": {"agent_id": "b-x"}}).json()
    assert "Copy the prompt" in client.get(f"/api/v1/agents/{bolna['id']}/loop").json()["publish_block"]


def test_nobody_can_set_the_webhook_token(client):
    """a submitted webhook_token is ignored on create and on every update, by an admin or an API key."""
    made = client.post("/api/v1/agents", json={"name": "Bolna t", "provider": "bolna", "provider_config": {"agent_id": "b-t", "webhook_token": "owner-chosen-token-123456"}}).json()
    token = client.get(f"/api/v1/agents/{made['id']}/webhook").json()["token"]
    assert token != "owner-chosen-token-123456" and len(token) > 20
    project = client.get("/api/v1/auth/me").json()["project"]["name"]
    admin = sign_in(None, project, role="admin")
    key = client.post("/api/v1/api-keys", json={"name": "p3 key", "scope": "admin"}).json()["key"]
    for who, headers in (("admin", admin), ("key", {"X-API-Key": key, "cookie": ""})):
        r = client.patch(f"/api/v1/agents/{made['id']}", headers=headers, json={"provider_config": {"agent_id": "b-t", "webhook_token": f"{who}-chosen-token-123456"}})
        assert r.status_code == 200, (who, r.text)
        assert client.get(f"/api/v1/agents/{made['id']}/webhook").json()["token"] == token, who


def solo_draft_passed_uat(client):
    """Draft v2 carries only #a and passed replay and UAT."""
    project_id, agent_id, (ma, _) = new_agent(client)
    a = add_issue(project_id, agent_id, ma, "Check A")
    add_draft(project_id, agent_id, 2, [a], [{"before": "", "after": "Rule A.", "issue_id": a}], rows=[row(a, 1, 1)],
              uat={"status": "passed", "mode": "replay", "rows": [row(a, 1, 1)], "regressions": [], "call_ids": []})
    return project_id, agent_id, a


def test_try_again_sets_aside_a_draft_left_with_no_issues_and_it_cannot_be_released(client):
    project_id, agent_id, a = solo_draft_passed_uat(client)
    client.post(f"/api/v1/agents/{agent_id}/issues/{a}/escalate", json={"reason": "x"})
    loop = client.post(f"/api/v1/agents/{agent_id}/issues/{a}/reopen").json()
    v2 = next(v for v in loop["versions"] if v["number"] == 2)
    assert v2["status"] == "set_aside" and v2["issue_ids"] == [] and not v2["releasable"] and v2["released_at"] is None
    r = client.post(f"/api/v1/agents/{agent_id}/versions/2/deploy", json={})
    assert r.status_code == 409, r.text
    loop = client.get(f"/api/v1/agents/{agent_id}/loop").json()
    assert next(v for v in loop["versions"] if v["status"] == "live")["number"] == 1
    assert issue_of(loop, a)["status"] == "open"


def test_deploy_refuses_a_fix_draft_with_no_issues(client):
    project_id, agent_id, a = solo_draft_passed_uat(client)
    with session_scope() as db:
        db.query(AgentVersion).filter(AgentVersion.agent_id == agent_id, AgentVersion.number == 2).one().issue_ids = []
    assert client.post(f"/api/v1/agents/{agent_id}/versions/2/deploy", json={}).status_code == 409


def test_a_resolved_issue_reaches_only_root_cause_and_is_counted_apart(client):
    """resolving is not a fix, a release or a confirmation in production. the "Confirmed in
    production" station counts confirmations only; a person's resolution is counted apart ("N resolved by a person")."""
    project_id, agent_id, (ma, _) = new_agent(client)
    a = add_issue(project_id, agent_id, ma, "Check A")
    client.post(f"/api/v1/agents/{agent_id}/issues/{a}/escalate", json={})
    client.post(f"/api/v1/agents/{agent_id}/issues/{a}/resolve", json={"note": "fixed the tool"})
    summary = client.get(f"/api/v1/loop/summary?agent_id={agent_id}").json()
    reached = summary["issues"]["reached"]
    assert reached["rca"] == 1 and reached["closed"] == 0 and reached["fix"] == 0 and reached["uat"] == 0 and reached["released"] == 0, reached
    assert summary["issues"]["resolved"] == 1 and summary["issues"]["confirmed"] == 0
    row_ = next(x for x in client.get(f"/api/v1/loop/issues?agent_id={agent_id}").json()["items"] if x["id"] == a)
    assert row_["state"] == "resolved" and row_["reached"] == ["rca"]
    with session_scope() as db:
        call_id = db.get(Issue, a).evidence[0]["call_id"]
    item = client.get(f"/api/v1/loop/items/{call_id}").json()
    assert item["position"] == "closed" and item["resolved"] is True
    steps = {s["key"]: s["status"] for s in item["progress"]}
    assert steps["replay"] not in ("passed", "complete") and steps["released"] not in ("passed", "complete") and steps["confirmed"] == "complete"
    counts = {m["key"]: m["count"] for m in client.get(f"/api/v1/loop/summary?agent_id={agent_id}").json()["milestones"]}
    assert counts["replay"] == 0 and counts["released"] == 0 and counts["confirmed"] == 0
    assert client.get(f"/api/v1/loop/summary?agent_id={agent_id}").json()["resolved"] == 1


def test_an_old_conversation_imported_after_the_resolve_does_not_reopen_it(client, monkeypatch):
    project_id, agent_id, (ma, _) = new_agent(client)
    first = add_call(project_id, agent_id, ma, "Check A", False, started=utcnow() - timedelta(days=5))
    a = add_issue(project_id, agent_id, ma, "Check A", cause="hold_without_reason", status="escalated", calls=[first])
    client.post(f"/api/v1/agents/{agent_id}/issues/{a}/resolve", json={})
    older = add_call(project_id, agent_id, ma, "Check A", False, started=utcnow() - timedelta(days=3))  # imported now, happened before
    undated = add_call(project_id, agent_id, ma, "Check A", False)  # no start time: its import time says nothing

    async def diagnose(call, failed, llm, open_causes, guidance=""):
        return [{"cause": "hold_without_reason", "title": "Put on hold without a reason", "kind": "business", "metric_id": failed[0]["metric_id"],
                 "metric_name": failed[0]["metric_name"], "quote": "q", "span": "00:01", "note": "n"}]

    monkeypatch.setattr(fixer, "diagnose", diagnose)
    loop = client.post(f"/api/v1/agents/{agent_id}/loop/diagnose", json={"call_ids": [older, undated]}).json()
    issue = issue_of(loop, a)
    assert issue["status"] == "resolved" and not issue["reopened"]
    assert {older, undated} <= {e["call_id"] for e in issue["evidence"]}


def test_a_resolved_issue_can_be_reopened_by_hand(client):
    project_id, agent_id, (ma, _) = new_agent(client)
    a = add_issue(project_id, agent_id, ma, "Check A", status="escalated")
    client.post(f"/api/v1/agents/{agent_id}/issues/{a}/resolve", json={"note": "n"})
    r = client.post(f"/api/v1/agents/{agent_id}/issues/{a}/reopen")
    assert r.status_code == 200, r.text
    issue = issue_of(r.json(), a)
    assert issue["status"] == "open" and issue["stage"] == "diagnose" and issue["resolved_at"] is None
    assert issue["reopened_manually_by"] and issue["reopened_manually_at"] and not issue["reopened"]


def test_reopen_of_a_resolved_issue_clears_its_old_draft_and_escalation(client):
    """draft v2 carried only #a; #a went to a person, was resolved, then reopened by hand."""
    project_id, agent_id, a = solo_draft_passed_uat(client)
    client.post(f"/api/v1/agents/{agent_id}/issues/{a}/escalate", json={"reason": "x"})
    with session_scope() as db:  # escalated before the draft was rebuilt without it (an older escalation)
        db.query(AgentVersion).filter(AgentVersion.agent_id == agent_id, AgentVersion.number == 2).one().issue_ids = [a]
    client.post(f"/api/v1/agents/{agent_id}/issues/{a}/resolve", json={})
    loop = client.post(f"/api/v1/agents/{agent_id}/issues/{a}/reopen").json()
    v2 = next(v for v in loop["versions"] if v["number"] == 2)
    assert v2["status"] == "set_aside" and v2["issue_ids"] == [] and not v2["releasable"]
    issue = issue_of(loop, a)
    assert issue["stage"] == "diagnose" and issue["escalated_reason"] is None and issue["escalated_at"] is None and issue["escalated_version"] is None
    assert client.post(f"/api/v1/agents/{agent_id}/versions/2/deploy", json={}).status_code == 409


def two_issues_on_one_call(client, other_status):
    project_id, agent_id, (ma, mb) = new_agent(client)
    shared = add_call(project_id, agent_id, ma, "Check A", False)
    from app.models import Score
    with session_scope() as db:
        db.add(Score(project_id=project_id, call_log_id=shared, metric_id=mb, metric_name="Check B", metric_type="llm_judge", eval_type="binary", status="ok", value=False, passed=False))
    a = add_issue(project_id, agent_id, ma, "Check A", status="escalated", calls=[shared])
    b = add_issue(project_id, agent_id, mb, "Check B", status=other_status, calls=[shared])
    client.post(f"/api/v1/agents/{agent_id}/issues/{a}/resolve", json={})
    return agent_id, shared, a, b


def test_a_resolved_issue_does_not_hold_back_its_conversation(client):
    agent_id, shared, a, b = two_issues_on_one_call(client, "verified")
    item = client.get(f"/api/v1/loop/items/{shared}").json()
    steps = {s["key"]: s["status"] for s in item["progress"]}
    assert steps["replay"] in ("passed", "complete") and steps["released"] in ("passed", "complete"), steps
    assert item["position"] == "closed"
    agent_id, shared, a, b = two_issues_on_one_call(client, "open")
    item = client.get(f"/api/v1/loop/items/{shared}").json()
    steps = {s["key"]: s for s in item["progress"]}
    assert steps["replay"]["status"] == "pending" and "No fix drafted" in steps["replay"]["detail"], steps["replay"]
    row_a = next(r for r in item["issue_rows"] if r["id"] == a)
    assert row_a["status"] == "resolved"


def test_a_fully_resolved_conversation_marks_fix_and_release_not_applicable(client):
    project_id, agent_id, (ma, _) = new_agent(client)
    a = add_issue(project_id, agent_id, ma, "Check A", status="escalated")
    client.post(f"/api/v1/agents/{agent_id}/issues/{a}/resolve", json={})
    with session_scope() as db:
        call_id = db.get(Issue, a).evidence[0]["call_id"]
    steps = {s["key"]: s["status"] for s in client.get(f"/api/v1/loop/items/{call_id}").json()["progress"]}
    assert steps["replay"] == "skipped" and steps["released"] == "skipped" and steps["confirmed"] == "complete"


def test_came_back_does_not_count_a_resolved_issue(client, monkeypatch):
    project_id, agent_id, (ma, _) = new_agent(client)
    a = add_issue(project_id, agent_id, ma, "Check A", status="escalated")
    with session_scope() as db:
        db.get(Issue, a).reopened = 1
    client.post(f"/api/v1/agents/{agent_id}/issues/{a}/resolve", json={})
    assert client.get(f"/api/v1/loop/summary?agent_id={agent_id}").json()["issues"]["reopened"] == 0


def test_a_set_aside_draft_opening_line_is_never_used_as_released(client):
    project_id, agent_id, a = solo_draft_passed_uat(client)
    with session_scope() as db:
        v2 = db.query(AgentVersion).filter(AgentVersion.agent_id == agent_id, AgentVersion.number == 2).one()
        v2.first_message = "Never released greeting"
    client.post(f"/api/v1/agents/{agent_id}/issues/{a}/escalate", json={"reason": "x"})
    with session_scope() as db:
        db.query(AgentVersion).filter(AgentVersion.agent_id == agent_id, AgentVersion.number == 2).one().issue_ids = [a]
    client.post(f"/api/v1/agents/{agent_id}/issues/{a}/reopen")
    import asyncio
    with session_scope() as db:
        agent = db.get(loop_router.Agent, agent_id)
        agent.provider = "elevenlabs"
        versions = list(loop_jobs._versions(db, agent))
        assert next(v for v in versions if v.number == 2).status == "set_aside"
        monkeypatch_free = asyncio.run(loop_jobs.current_first_message(db, agent, None, versions))
        assert monkeypatch_free != "Never released greeting"
        assert not releases.ours(db, agent, versions[1].prompt) or loop_router.prompt_versions.same(versions[1].prompt, agent.description)


def test_an_old_retired_fix_version_without_released_at_is_still_previous(client):
    """Fix versions released before released_at was recorded are retired with no released_at: still released ones."""
    project_id, agent_id, (ma, _) = new_agent(client)
    a = add_issue(project_id, agent_id, ma, "Check A", status="fixed")
    with session_scope() as db:
        db.add(AgentVersion(project_id=project_id, agent_id=agent_id, number=2, prompt="old fix", status="retired", source="fix", issue_ids=[a], hunks=[], test={}))
    loop = client.get(f"/api/v1/agents/{agent_id}/loop").json()
    v2 = next(v for v in loop["versions"] if v["number"] == 2)
    assert v2["status"] == "retired"
    assert issue_of(loop, a)["version"] == 2  # still the release that carried its fix

