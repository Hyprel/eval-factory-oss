# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A text replay is not a UAT run of an agent on a platform the loop cannot phone: such a draft is `untested` and goes
live only when a person says so. And a Vapi conversation keeps the prompt and version it ran on."""
import json
import secrets

import pytest
from background import idle, worker  # noqa: F401
from app.services import loop_jobs
from app import loop_stages, platform_ids
from app.db import session_scope
from app.integrations.vapi import agent_snapshot, call_to_record
from app.models import Agent, AgentVersion, CallLog
from test_prompt_versions import EMAIL, add_issue, client, drafter, new_agent, platform, versions  # noqa: F401

A = "/api/v1/agents"


def loop_of(client, agent_id):
    return client.get(f"{A}/{agent_id}/loop").json()


def version(client, agent_id, n):
    return next(v for v in loop_of(client, agent_id)["versions"] if v["number"] == n)


def replayed(client, agent_id):
    """A draft for one new issue that passed replay: (version number, issue id)."""
    issue = add_issue(agent_id)
    n = client.post(f"{A}/{agent_id}/loop/fix", json={"issue_ids": [issue]}).json()["version"]["number"]
    assert client.post(f"{A}/{agent_id}/versions/{n}/test").status_code == 200
    return n, issue


def set_agent(agent_id, **fields):
    with session_scope() as db:
        for key, value in fields.items():
            setattr(db.get(Agent, agent_id), key, value)


def test_a_replay_is_not_a_uat_pass_for_a_vapi_agent(client, drafter):
    agent_id = new_agent(client, "Be brief.")
    n, issue = replayed(client, agent_id)
    assert loop_of(client, agent_id)["no_uat"] == "Vapi"
    v = client.post(f"{A}/{agent_id}/versions/{n}/uat").json()["version"]
    assert v["uat_status"] == "untested" and v["test"]["uat"]["status"] == "untested" and v["releasable"] is True
    assert "Vapi" in v["test"]["uat"]["steps"][0]["text"]
    placed = next(i for i in loop_of(client, agent_id)["issues"] if i["id"] == issue)
    assert placed["stage"] == "uat" and "not tested" in placed["note"]


def test_an_untested_draft_is_released_only_on_a_persons_word(client, drafter):
    agent_id = new_agent(client, "Be brief.")
    n, issue = replayed(client, agent_id)
    url = f"{A}/{agent_id}/versions/{n}/deploy"
    # accepting does not replace the UAT step itself
    assert client.post(url, json={"accept_untested": True}).status_code == 409
    client.post(f"{A}/{agent_id}/versions/{n}/uat")
    refused = client.post(url, json={})
    assert refused.status_code == 409 and "not tested on Vapi" in refused.json()["detail"]
    assert version(client, agent_id, n)["status"] == "draft"
    r = client.post(url, json={"accept_untested": True})
    assert r.status_code == 200, r.text
    live = version(client, agent_id, n)
    assert live["status"] == "live" and live["test"]["uat"]["accepted_by"] == EMAIL and live["test"]["uat"]["accepted_at"]
    row = next(i for i in client.get("/api/v1/loop/issues", params={"agent_id": agent_id}).json()["items"] if i["id"] == issue)
    assert "uat" not in row["reached"] and "released" in row["reached"]
    assert "without a test" in next(s for s in row["progress"] if s["key"] == "replay")["detail"]


def test_accept_untested_does_not_get_a_failed_uat_released(client, drafter):
    agent_id = new_agent(client, "Be brief.")
    n, _ = replayed(client, agent_id)
    with session_scope() as db:
        v = db.query(AgentVersion).filter_by(agent_id=agent_id, number=n).one()
        v.test = {**v.test, "uat": {"status": "failed", "mode": "voice", "rows": []}}
    assert client.post(f"{A}/{agent_id}/versions/{n}/deploy", json={"accept_untested": True}).status_code == 409


def test_a_draft_passed_by_replay_before_this_release_reads_as_untested(client, drafter):
    agent_id = new_agent(client, "Be brief.")
    n, _ = replayed(client, agent_id)
    with session_scope() as db:
        v = db.query(AgentVersion).filter_by(agent_id=agent_id, number=n).one()
        v.test = {**v.test, "uat": {"status": "passed", "mode": "replay", "rows": []}}
    assert version(client, agent_id, n)["uat_status"] == "untested"
    assert client.post(f"{A}/{agent_id}/versions/{n}/deploy", json={}).status_code == 409


def test_with_no_platform_the_replay_still_stands_as_uat(client, drafter):
    agent_id = new_agent(client, "Be brief.")
    set_agent(agent_id, provider_config={})
    n, _ = replayed(client, agent_id)
    assert loop_of(client, agent_id)["no_uat"] == ""
    assert client.post(f"{A}/{agent_id}/versions/{n}/uat").json()["version"]["uat_status"] == "passed"
    assert client.post(f"{A}/{agent_id}/versions/{n}/deploy", json={}).status_code == 200


@pytest.mark.parametrize("provider,cfg,name", [
    ("vapi", {"assistant_id": "x"}, "Vapi"), ("bolna", {"agent_id": "x"}, "Bolna"), ("koreai", {"project_id": "x"}, "Kore.ai"),
    ("sarvam", {"app_id": "x"}, "Sarvam"), ("elevenlabs", {"agent_id": "x"}, ""), ("vapi", {}, ""), ("vapi", None, ""), ("websocket", {"agent_id": "x"}, ""),
])
def test_which_platforms_have_no_uat(provider, cfg, name):
    assert platform_ids.no_uat(provider, cfg) == name


def test_the_automatic_chain_stops_for_a_person(client, drafter):
    agent_id = new_agent(client, "Be brief.")
    add_issue(agent_id)
    client.post(f"{A}/{agent_id}/loop/auto")
    idle()
    with session_scope() as db:
        auto = loop_jobs.auto_of(db.get_one(Agent, agent_id))
    assert auto["state"] == "done" and "a person decides" in auto["text"], auto
    assert all(s != "live" or src != "fix" for _, s, src, *_ in versions(agent_id))


REPORT = {
    "id": "c-1", "assistantId": "a-1", "assistantVersion": "v6", "endedReason": "customer-ended-call",
    "assistantOverrides": {"server": {"url": "https://example.test", "headers": {"X-API-Key": "SECRET"}}, "variableValues": {"name": "Asha"}},
    "artifact": {"messages": [
        {"role": "system", "message": "You are Riley.", "secondsFromStart": 0},
        {"role": "bot", "message": "Hi.", "secondsFromStart": 0.5, "duration": 500},
    ]},
}
SENT_WITH_CALL = {"model": {"provider": "openai", "model": "gpt-4.1", "tools": [
    {"type": "function", "server": {"url": "https://example.test", "secret": "SECRET"},
     "function": {"name": "book", "description": "Book it.", "parameters": {"type": "object"}}},
    {"type": "endCall"}]}, "server": {"headers": {"Authorization": "SECRET"}}}


def test_a_vapi_call_keeps_the_prompt_and_version_it_ran_on():
    rec = call_to_record(REPORT)
    # a saved assistant: its tools are not in the report, so none are claimed
    assert rec["agent_snapshot"] == {"system_prompt": "You are Riley.", "assistant_version": "v6"}
    assert [t["role"] for t in rec["transcript"]] == ["agent"]  # the prompt is not a turn


def test_an_assistant_sent_with_the_call_keeps_its_model_and_tools_but_no_secret():
    snap = agent_snapshot({**REPORT, "assistant": SENT_WITH_CALL})
    assert snap["model"] == "openai/gpt-4.1"
    assert snap["tools"] == [{"name": "book", "description": "Book it.", "parameters": {"type": "object"}}]
    assert "SECRET" not in json.dumps(snap)


def test_a_report_that_says_nothing_about_the_agent_has_no_snapshot():
    assert agent_snapshot({"id": "c"}) is None
    assert agent_snapshot({"assistant": None, "artifact": None}) is None


def test_the_webhook_stores_it_keeps_it_on_a_bare_repeat_and_never_returns_it(client):
    key = client.post("/api/v1/api-keys", json={"name": "snap"}).json()["key"]
    hdr, cid = {"X-API-Key": key, "Authorization": ""}, f"snap-{secrets.token_hex(4)}"

    def report(messages, **call):
        body = {"message": {"type": "end-of-call-report", "call": {"id": cid, **call}, "artifact": {"messages": messages}}}
        r = client.post("/observability/v1/vapi/observe/", json=body, headers=hdr)
        assert r.status_code == 201, r.text
        return r.json()["id"]

    system, bot = REPORT["artifact"]["messages"]
    row_id = report([system, bot], assistantVersion="v6")
    assert report([bot]) == row_id
    with session_scope() as db:
        assert db.get(CallLog, row_id).agent_snapshot == {"system_prompt": "You are Riley.", "assistant_version": "v6"}
    assert "agent_snapshot" not in client.get(f"/api/v1/calls/{row_id}").json()


def test_a_released_untested_draft_keeps_saying_so(client, drafter):
    agent_id = new_agent(client, "Be brief.")
    n, _ = replayed(client, agent_id)
    client.post(f"{A}/{agent_id}/versions/{n}/uat")
    client.post(f"{A}/{agent_id}/versions/{n}/deploy", json={"accept_untested": True})
    with session_scope() as db:
        assert loop_stages.uat_untested(db.query(AgentVersion).filter_by(agent_id=agent_id, number=n).one())
