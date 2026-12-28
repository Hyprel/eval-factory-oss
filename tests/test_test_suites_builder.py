# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The builder chat proposes and stores nothing. The model is stubbed."""
from __future__ import annotations

import copy
import secrets

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.providers import llm
from conftest import sign_in

CASE = {"name": "Cancels late", "mode": "goal", "goal": "Cancel visit {{booking}}", "script": {"role": "", "first_message": "", "turns": []},
        "expected_outcome": ["The fee is stated"], "persona_name": "Terse", "profile_name": "Late booking", "max_turns": 8}
PROFILE = {"name": "Late booking", "main_agent_variables": [{"name": "fee", "value": "20"}], "testing_agent_variables": [{"name": "booking", "value": "AB1"}]}
GOOD = {"reply": "Here is a draft.", "proposal": {"profiles": [PROFILE], "cases": [CASE]}}
UNFILLED = {"reply": "Here is a draft.", "proposal": {"profiles": [], "cases": [{**CASE, "profile_name": None}]}}
STATE: dict = {}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def stubs(monkeypatch):
    STATE.clear()
    STATE.update(answers=[], asked=[])

    async def chat_json(cfg, messages, *, schema, data_class, **kw):
        STATE["asked"].append(copy.deepcopy(messages))
        return schema.model_validate(STATE["answers"].pop(0)).model_dump()

    monkeypatch.setattr(llm, "chat_json", chat_json)


@pytest.fixture
def admin(client):
    headers = sign_in(None, f"Builder {secrets.token_hex(4)}")
    assert client.post("/api/v1/credentials", json={"provider": "openai", "secret": "sk-model-0001"}, headers=headers).status_code == 200
    client.get("/api/v1/test-personas", headers=headers)
    return headers


def ask(client, admin, *answers, history=1):
    agent = client.post("/api/v1/agents", json={"name": "Dental desk", "provider": "custom", "channel": "chat", "description": "Books dental visits."}, headers=admin).json()["id"]
    STATE["answers"] = list(answers)
    messages = [{"role": "user" if i % 2 == 0 else "assistant", "content": "cancellations"} for i in range(history)]
    response = client.post("/api/v1/test-suites/builder/chat", json={"agent_id": agent, "messages": messages}, headers=admin)
    assert response.status_code == 200, response.text
    return response.json()


def stored(client, admin):
    return [client.get(f"/api/v1/{kind}", headers=admin).json() for kind in ("test-profiles", "test-suites", "test-runs")]


def test_a_question_carries_no_proposal(client, admin):
    assert ask(client, admin, {"reply": "Which calls matter most?", "proposal": None}) == {"reply": "Which calls matter most?", "proposal": None}
    assert "Books dental visits." in STATE["asked"][0][0]["content"] and "Terse" in STATE["asked"][0][0]["content"]


def test_a_proposal_is_answered_with_a_warning_and_nothing_is_stored(client, admin):
    answer = ask(client, admin, GOOD, history=5)
    assert "made up" in answer["reply"] and "propose now" in STATE["asked"][0][0]["content"]
    assert answer["proposal"]["profiles"] == [{"name": "Late booking", "main_agent_variables": {"fee": "20"}, "testing_agent_variables": {"booking": "AB1"}}]
    assert answer["proposal"]["cases"] == [CASE]
    assert stored(client, admin) == [[], [], []]


def test_a_proposal_that_cannot_run_is_repaired_once(client, admin):
    answer = ask(client, admin, UNFILLED, GOOD)
    assert answer["proposal"]["cases"][0]["profile_name"] == "Late booking"
    assert len(STATE["asked"]) == 2 and "{{booking}}" in STATE["asked"][1][-1]["content"]


def test_and_left_out_when_it_still_cannot(client, admin):
    answer = ask(client, admin, UNFILLED, UNFILLED)
    assert answer["proposal"] is None and "none is shown" in answer["reply"] and len(STATE["asked"]) == 2


@pytest.mark.parametrize("judge", [None, {"provider": "mock"}], ids=["no model", "the mock"])
def test_without_a_model_the_builder_and_a_launch_are_refused(client, judge):
    headers = sign_in(None, f"Unmodelled {secrets.token_hex(4)}")
    agent = client.post("/api/v1/agents", json={"name": "Desk", "provider": "custom", "channel": "chat"}, headers=headers).json()["id"]
    if judge:
        assert client.patch("/api/v1/settings", json={"settings": {"judge_llm": judge}}, headers=headers).status_code == 200
    suite = client.post("/api/v1/test-suites", json={"name": "S", "agent_id": agent}, headers=headers).json()["id"]
    assert client.post(f"/api/v1/test-suites/{suite}/cases", json={"name": "c", "goal": "g"}, headers=headers).status_code == 200
    for url, body in (("/api/v1/test-suites/builder/chat", {"agent_id": agent, "messages": [{"role": "user", "content": "x"}]}),
                      (f"/api/v1/test-suites/{suite}/runs", {})):
        refused = client.post(url, json=body, headers=headers)
        assert refused.status_code == 422 and ("mock model" if judge else "No LLM key") in refused.json()["detail"], refused.text
