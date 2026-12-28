# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A fix may change the agent's opening line (ElevenLabs first_message) as well as its prompt.

The model, voice and ElevenLabs are stubbed; nothing here leaves the process.
"""
import asyncio
import secrets
from datetime import timedelta
from types import SimpleNamespace

import pytest
from app.services import sim_jobs
from app import fixer, stack
from app.db import session_scope
from app.integrations.elevenlabs import ElevenLabsClient, first_message_of
from app.integrations.vapi import VapiClient
from app.main import app
from app.models import Agent, AgentVersion, CallLog, Issue, Metric, Score, utcnow
from app.providers.llm import LLMConfig
from app.services import releases
from conftest import sign_in
from fastapi.testclient import TestClient

BASE = "You collect overdue EMIs for Shubh Finance. Be polite."
OLD_LINE = "Hello, this is the collections desk."
NEW_LINE = "Namaste, this is Shubh Finance collections. Am I speaking with the account holder?"
TRANSCRIPT = [
    {"role": "agent", "content": OLD_LINE, "start_time": 0, "end_time": 2},
    {"role": "caller", "content": "Haan, boliye. Kaun bol raha hai?", "start_time": 3, "end_time": 5},
    {"role": "agent", "content": "Your EMI of Rs 4,500 is overdue.", "start_time": 6, "end_time": 8},
]
SEEN: dict = {}
REAL_PROPOSE = fixer.propose  # the stubs below replace it for the HTTP tests
REAL_REPLAY = fixer._replay


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c)
        sign_in(c, f"Opening {secrets.token_hex(3)}")
        assert c.patch("/api/v1/settings", json={"settings": {"judge_llm": {"provider": "mock"}}}).status_code == 200
        yield c


@pytest.fixture(autouse=True)
def stubs(monkeypatch):
    SEEN.clear()
    SEEN.update(propose=[], test=[], prompts=[], lines=[], get_agent=0, platform_line=OLD_LINE)

    async def propose(prompt, issues, llm, guidance="", findings="", first_message=""):
        SEEN["propose"].append(first_message)
        if SEEN.get("propose_line"):
            return [{"issue_id": issues[0].id, "target": "first_message", "before": first_message, "after": NEW_LINE, "why": "Says the company name."}], "Opening line."
        return [{"issue_id": i.id, "target": "prompt", "before": "", "after": f"Rule for issue {i.id}.", "why": "x"} for i in issues], "Prompt."

    async def replay(db, calls, controls, issues, prompt, llm, first_message=""):
        SEEN["test"].append(first_message)
        rows = [{"issue_id": i.id, "title": i.title, "passed": 1, "total": 1, "failing": []} for i in issues]
        return {"call_ids": [c.id for c in calls], "control_ids": [], "rows": rows, "controls": {"passed": 0, "total": 0, "regressions": []}}

    async def get_agent(self, agent_id):
        SEEN["get_agent"] += 1
        return {"agent_id": agent_id, "conversation_config": {"agent": {"first_message": SEEN["platform_line"]}}}

    async def set_system_prompt(self, agent_id, prompt):
        SEEN["prompts"].append((agent_id, prompt))

    async def set_first_message(self, agent_id, text):
        SEEN["lines"].append((agent_id, text))

    async def vapi_prompt(self, assistant_id, prompt):
        SEEN["prompts"].append((assistant_id, prompt))

    monkeypatch.setattr(stack, "require_secret", lambda *_a, **_k: SimpleNamespace(value="test-key"))
    monkeypatch.setattr(fixer, "propose", propose)
    monkeypatch.setattr(fixer, "test", replay)
    monkeypatch.setattr(ElevenLabsClient, "get_agent", get_agent)
    monkeypatch.setattr(ElevenLabsClient, "set_system_prompt", set_system_prompt)
    monkeypatch.setattr(ElevenLabsClient, "set_first_message", set_first_message)
    monkeypatch.setattr(VapiClient, "set_system_prompt", vapi_prompt)


def new_agent(client, provider="elevenlabs", v1_line=None):
    project_id = client.get("/api/v1/auth/me").json()["project"]["id"]
    agent = client.post("/api/v1/agents", json={"name": f"Collections {secrets.token_hex(3)}", "provider": provider, "description": BASE}).json()
    with session_scope() as db:
        row = db.get(Agent, agent["id"])
        key = "agent_id" if provider == "elevenlabs" else "assistant_id"
        row.provider_config = {**(row.provider_config or {}), key: "prod_agent"}
        m = Metric(project_id=project_id, agent_id=agent["id"], name="Company Name Said", slug=f"cn_{secrets.token_hex(4)}", type="llm_judge", eval_type="binary",
                   prompt="Was the company named?\n\n{{transcript}}", pass_condition={"op": "==", "value": True})
        db.add(m)
        db.flush()
        db.add(AgentVersion(project_id=project_id, agent_id=agent["id"], number=1, prompt=BASE, status="live", source="manual",
                            first_message=v1_line, released_at=utcnow() - timedelta(days=1)))
        issues = []
        for _ in range(2):
            call = CallLog(project_id=project_id, agent_id=agent["id"], source="seed", external_id=f"ol-{secrets.token_hex(4)}", status="completed", success=False,
                           transcript=TRANSCRIPT, duration_s=8)
            db.add(call)
            db.flush()
            db.add(Score(project_id=project_id, call_log_id=call.id, metric_id=m.id, metric_name=m.name, metric_type="llm_judge", eval_type="binary", status="ok", value=False, passed=False))
            issue = Issue(project_id=project_id, agent_id=agent["id"], title="Company name not said", kind="business", cause=f"c_{secrets.token_hex(3)}",
                          metric_id=m.id, metric_name=m.name, evidence=[{"call_id": call.id, "quote": OLD_LINE, "span": "", "note": ""}], status="open")
            db.add(issue)
            db.flush()
            issues.append(issue.id)
    return project_id, agent["id"], issues


def get_version(agent_id, number):
    with session_scope() as db:
        v = db.query(AgentVersion).filter(AgentVersion.agent_id == agent_id, AgentVersion.number == number).one()
        return SimpleNamespace(prompt=v.prompt, first_message=v.first_message, hunks=v.hunks)


def test_propose_keeps_an_opening_line_hunk_and_apply_hunks_ignores_it(monkeypatch):
    sent = []

    async def chat_json(llm, messages, **kw):
        sent.append(messages)
        return {"hunks": [
            {"issue_id": 1, "target": "first_message", "before": OLD_LINE, "after": NEW_LINE, "why": "Name the company."},
            {"issue_id": 1, "before": "Be polite.", "after": "Be polite and calm.", "why": "Tone."},
        ], "rationale": "Both."}

    monkeypatch.setattr(fixer, "chat_json", chat_json)
    issue = SimpleNamespace(id=1, kind="business", title="Company name not said", evidence=[{"span": "00:00", "quote": OLD_LINE}])
    hunks, _ = asyncio.run(REAL_PROPOSE(BASE, [issue], LLMConfig("mock", "mock"), first_message=OLD_LINE))
    assert [h["target"] for h in hunks] == ["first_message", "prompt"]
    assert hunks[0]["before"] == OLD_LINE and hunks[0]["after"] == NEW_LINE
    user = sent[0][1]["content"]
    assert fixer.OPENING_LINE in user and OLD_LINE in user
    assert "first_message" in sent[0][0]["content"]
    assert fixer.apply_hunks(BASE, hunks) == BASE.replace("Be polite.", "Be polite and calm.")
    assert fixer.new_first_message(hunks) == NEW_LINE and fixer.new_first_message(hunks[1:]) is None

    # with no opening line known the message is as before
    sent.clear()
    asyncio.run(REAL_PROPOSE(BASE, [issue], LLMConfig("mock", "mock")))
    assert fixer.OPENING_LINE not in sent[0][1]["content"]


def test_replay_starts_with_the_opening_line(monkeypatch):
    agent_saw = []

    async def chat_turn(llm, messages, tools=None, max_tokens=400, **kw):  # the agent under test
        agent_saw.append([dict(m) for m in messages[1:]])
        return {"text": "Shubh Finance here. Your EMI of Rs 4,500 is due.", "tool_calls": [], "raw": None}

    async def chat(llm, messages, max_tokens=120, **kw):
        return fixer.REPLAY_END  # the caller hangs up after one exchange

    monkeypatch.setattr(fixer, "chat_turn", chat_turn)
    monkeypatch.setattr(fixer, "chat", chat)
    call = SimpleNamespace(id=None, agent_id=None, transcript=TRANSCRIPT, call_metadata={})
    out = asyncio.run(REAL_REPLAY(LLMConfig("mock", "mock"), BASE, call, OLD_LINE))
    assert out[0] == {"role": "agent", "content": OLD_LINE, "start_time": 0.0}
    assert out[1]["role"] == "caller" and out[1]["content"] == TRANSCRIPT[1]["content"]
    assert agent_saw[0][0] == {"role": "assistant", "content": OLD_LINE} and agent_saw[0][1]["role"] == "user"

    agent_saw.clear()
    out = asyncio.run(REAL_REPLAY(LLMConfig("mock", "mock"), BASE, call))
    assert out[0]["role"] == "caller" and agent_saw[0][0]["role"] == "user"


def test_a_draft_stores_the_new_opening_line_and_the_next_draft_carries_it(client):
    _, agent_id, (a, b) = new_agent(client)
    SEEN["propose_line"] = True
    r = client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [a]})
    assert r.status_code == 200, r.text
    assert r.json()["version"]["first_message"] == NEW_LINE
    assert SEEN["propose"] == [OLD_LINE] and SEEN["get_agent"] == 1  # read from the platform: no version set one
    v2 = get_version(agent_id, 2)
    assert v2.first_message == NEW_LINE and v2.prompt == BASE  # the prompt is untouched by an opening-line hunk

    # replay uses the draft's line, not the platform's
    assert client.post(f"/api/v1/agents/{agent_id}/versions/2/test", json={}).status_code == 200
    assert SEEN["test"] == [NEW_LINE]

    # revising v2 for another issue: the opening line travels on, and is what the fixer is shown
    SEEN["propose_line"] = False
    r = client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [b], "base_version": 2})
    assert r.status_code == 200, r.text
    assert SEEN["propose"][-1] == NEW_LINE and SEEN["get_agent"] == 1
    assert get_version(agent_id, 3).first_message == NEW_LINE


def test_a_base_versions_line_is_carried_and_none_stays_none(client):
    _, agent_id, (a, _) = new_agent(client, v1_line="Namaste from Shubh Finance.")
    assert client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [a]}).status_code == 200
    assert SEEN["propose"] == ["Namaste from Shubh Finance."] and SEEN["get_agent"] == 0
    assert get_version(agent_id, 2).first_message == "Namaste from Shubh Finance."

    _, agent_id, (a, _) = new_agent(client)
    assert client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [a]}).status_code == 200
    assert get_version(agent_id, 2).first_message is None
    # the draft sets no line, so replay is given the platform's
    assert client.post(f"/api/v1/agents/{agent_id}/versions/2/test", json={}).status_code == 200
    assert SEEN["test"] == [OLD_LINE]


def test_platform_errors_do_not_stop_drafting(client, monkeypatch):
    async def broken(self, agent_id):
        raise RuntimeError("ElevenLabs is down")

    monkeypatch.setattr(ElevenLabsClient, "get_agent", broken)
    _, agent_id, (a, _) = new_agent(client)
    assert client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [a]}).status_code == 200
    assert SEEN["propose"] == [""]


def test_a_non_elevenlabs_agent_is_unchanged(client):
    _, agent_id, (a, _) = new_agent(client, provider="vapi")
    assert client.post(f"/api/v1/agents/{agent_id}/loop/fix", json={"issue_ids": [a]}).status_code == 200
    assert client.post(f"/api/v1/agents/{agent_id}/versions/2/test", json={}).status_code == 200
    assert SEEN["propose"] == [""] and SEEN["test"] == [""] and SEEN["get_agent"] == 0
    assert get_version(agent_id, 2).first_message is None


def test_push_sets_the_opening_line_only_when_the_version_has_one():
    eleven = SimpleNamespace(project_id=1, provider="elevenlabs", provider_config={"agent_id": "prod_agent"}, credential_id=None)
    asyncio.run(releases.push(None, eleven, "prompt v2"))
    assert SEEN["prompts"] == [("prod_agent", "prompt v2")] and SEEN["lines"] == []
    asyncio.run(releases.push(None, eleven, "prompt v3", NEW_LINE))
    assert SEEN["lines"] == [("prod_agent", NEW_LINE)]

    asst = "3f2a9c1e-7b4d-4e8a-9c0f-1a2b3c4d5e6f"  # Vapi assistant ids are UUIDs; _push refuses anything else
    vapi = SimpleNamespace(project_id=1, provider="vapi", provider_config={"assistant_id": asst}, credential_id=None)
    asyncio.run(releases.push(None, vapi, "prompt v4", NEW_LINE))
    assert SEEN["prompts"][-1] == (asst, "prompt v4") and SEEN["lines"] == [("prod_agent", NEW_LINE)]


@pytest.mark.parametrize("line", [NEW_LINE, None])
def test_uat_copy_gets_the_opening_line_only_when_the_version_has_one(client, monkeypatch, line):
    project_id, agent_id, (a, _) = new_agent(client)
    with session_scope() as db:
        db.add(AgentVersion(project_id=project_id, agent_id=agent_id, number=2, prompt="draft prompt", status="draft", source="fix", issue_ids=[a],
                            hunks=[], first_message=line, test={"uat": {"status": "running", "steps": []}}))

    async def ensure(agent_id):
        return "uat_copy", False

    monkeypatch.setattr(sim_jobs, "ensure_uat_agent", ensure)
    monkeypatch.setattr(sim_jobs, "_uat_issue_sources", lambda db, version: [])  # stop right after loading the copy
    asyncio.run(sim_jobs._run_uat(agent_id, 2))
    assert SEEN["prompts"] == [("uat_copy", "draft prompt")]
    assert SEEN["lines"] == ([("uat_copy", line)] if line else [])


# client


def test_first_message_of_reads_the_get_agent_reply():
    assert first_message_of({"conversation_config": {"agent": {"first_message": OLD_LINE}}}) == OLD_LINE
    assert first_message_of({"conversation_config": {"agent": None}}) == ""
    assert first_message_of({}) == ""
