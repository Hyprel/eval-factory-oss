# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Track 4b contract (agent form and first setup), the parts that need no browser.

Written from the contract alone (research/ui-audit/build/tracks/4-connect-and-agents.md, section 4b and "Added 26 Dec").
These are the API facts the screens read. The agent form and the first-setup card change no route, so every answer pinned here
must hold on main today and after the change: a save that leaves out Git link and Language keeps them; a conversation whose
judge errored has no verdict; no model key means no judge can run, even with a platform key; a viewer can read what the card
reads. They protect the card from reading a wrong number, and the form from sending a body that wipes a value. The shape of
the change (the component, the removed inputs, the test ids) is read from the source, in tests/test_page_source.py.

All data is synthetic."""
import secrets
from datetime import timedelta

import pytest
from app.db import session_scope
from app.main import app
from app.models import Agent, CallLog, Metric, Project, Score, utcnow
from conftest import sign_in
from fastapi.testclient import TestClient

GIT_URL = "https://github.com/meridian-bank/front-desk-agent"
KNOWLEDGE = "Branches open 9 to 5, Monday to Friday. The head office never takes walk-ins."


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        sign_in(c, f"Agent form {secrets.token_hex(3)}")
        yield c


@pytest.fixture()
def own():
    """A project of its own: nothing else has made agents, conversations or keys in it."""
    with TestClient(app) as c:
        sign_in(c, f"Agent setup {secrets.token_hex(3)}")
        yield c


def project_id(c) -> int:
    return c.get("/api/v1/auth/me").json()["project"]["id"]


def custom_agent(c, **extra) -> dict:
    body = {"name": f"Front desk {secrets.token_hex(3)}", "provider": "custom", "channel": "voice", "description": "Greet the caller.",
            "language": "de-DE", "git_url": GIT_URL, **extra}
    r = c.post("/api/v1/agents", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def add_knowledge(c, agent_id) -> None:
    r = c.post(f"/api/v1/agents/{agent_id}/knowledge", json={"name": "Opening hours", "text": KNOWLEDGE})
    assert r.status_code == 201, r.text


def knowledge(c, agent_id) -> list[tuple[str, int]]:
    r = c.get(f"/api/v1/agents/{agent_id}/knowledge")
    assert r.status_code == 200, r.text
    return [(d["name"], d["bytes"]) for d in r.json()["documents"]]


def add_call(pid: int, agent_id, *, success, unscored=0, status="completed", environment="production", days_ago=1) -> int:
    with session_scope() as db:
        call = CallLog(project_id=pid, agent_id=agent_id, source="seed", external_id=f"fs-{secrets.token_hex(4)}", status=status, success=success,
                       unscored=unscored, environment=environment, transcript=[], duration_s=8, call_started_at=utcnow() - timedelta(days=days_ago))
        db.add(call)
        db.flush()
        return call.id


def agent_row(c, agent_id) -> dict:
    return next(a for a in c.get("/api/v1/agents").json() if a["id"] == agent_id)


# What the form may send: Git link and Language are no inputs any more, so a clean save leaves them out.


def test_a_save_that_leaves_out_git_link_and_language_keeps_both_and_the_knowledge_base(client):
    a = custom_agent(client)
    assert a["language"] == "de-DE" and a["provider_config"]["git_url"] == GIT_URL
    add_knowledge(client, a["id"])
    clean = {"name": a["name"], "provider": "custom", "description": "Greet the caller, then ask for the policy number.", "provider_config": a["provider_config"], "channel": "voice"}
    r = client.patch(f"/api/v1/agents/{a['id']}", json=clean)
    assert r.status_code == 200, r.text
    after = agent_row(client, a["id"])
    assert (after["language"], after["provider_config"].get("git_url")) == ("de-DE", GIT_URL), after
    assert knowledge(client, a["id"]) == [("Opening hours", len(KNOWLEDGE))]
    assert after["description"] == clean["description"]


def test_a_save_that_still_names_the_knowledge_base_is_refused_and_changes_nothing(client):
    a = custom_agent(client)
    add_knowledge(client, a["id"])
    body = {"name": a["name"], "provider": "custom", "provider_config": a["provider_config"], "channel": "chat", "knowledge_base": "Closed on bank holidays."}
    r = client.patch(f"/api/v1/agents/{a['id']}", json=body)
    assert r.status_code == 422 and "/knowledge" in r.json()["detail"], r.text
    after = agent_row(client, a["id"])
    assert (after["language"], after["provider_config"]["git_url"], after["channel"]) == ("de-DE", GIT_URL, "voice")
    assert knowledge(client, a["id"]) == [("Opening hours", len(KNOWLEDGE))]


def test_a_platform_agent_keeps_its_language_when_a_save_sends_none(client):
    vapi = client.post("/api/v1/agents", json={"name": f"Vapi {secrets.token_hex(3)}", "provider": "vapi", "description": "p", "language": "es-MX",
                                               "provider_config": {"assistant_id": "11111111-2222-4333-8444-555555555555"}}).json()
    body = {"name": vapi["name"], "provider": "vapi", "description": "A new prompt.", "provider_config": vapi["provider_config"]}
    assert client.patch(f"/api/v1/agents/{vapi['id']}", json=body).status_code == 200
    after = agent_row(client, vapi["id"])
    assert after["language"] == "es-MX" and after["provider_config"]["assistant_id"] == "11111111-2222-4333-8444-555555555555"


def test_why_the_form_must_leave_them_out_an_empty_value_or_a_default_does_wipe_them(client):
    """The hazard the screen test guards: a body that carries an empty git_url, or the default language, replaces the stored one."""
    a = custom_agent(client)
    body = {"name": a["name"], "provider": "custom", "provider_config": a["provider_config"], "channel": "voice", "git_url": "", "language": "en"}
    assert client.patch(f"/api/v1/agents/{a['id']}", json=body).status_code == 200
    after = agent_row(client, a["id"])
    assert after["language"] == "en" and after["provider_config"].get("git_url") == ""


def test_a_save_that_sends_a_provider_config_without_the_stored_keys_would_drop_them(client):
    """Same hazard from the other side: provider_config is replaced as a whole, so the form must send back what it was given."""
    a = custom_agent(client)
    body = {"name": a["name"], "provider": "custom", "provider_config": {}, "channel": "voice"}
    assert client.patch(f"/api/v1/agents/{a['id']}", json=body).status_code == 200
    assert "git_url" not in agent_row(client, a["id"])["provider_config"]


def test_a_custom_agent_is_voice_or_chat_and_nothing_else(client):
    a = custom_agent(client, channel="chat")
    assert a["channel"] == "chat"
    assert client.patch(f"/api/v1/agents/{a['id']}", json={"channel": "voice"}).status_code == 200
    assert agent_row(client, a["id"])["channel"] == "voice"
    assert client.patch(f"/api/v1/agents/{a['id']}", json={"channel": "phone"}).status_code == 422
    assert agent_row(client, a["id"])["channel"] == "voice"


# What the first-setup card reads. A step is done only from these.


def test_a_judge_error_is_not_a_scored_conversation(own):
    pid = project_id(own)
    a = custom_agent(own)
    add_call(pid, a["id"], success=None, unscored=3)
    row = agent_row(own, a["id"])
    assert (row["conversation_count"], row["scored_count"], row["incomplete_count"], row["conversation_pass_rate"]) == (1, 0, 1, None), row
    page = own.get("/api/v1/calls", params={"paged": "true", "limit": 10}).json()
    assert page["total"] == 1 and page["items"][0]["success"] is None and page["items"][0]["unscored"] == 3


def test_a_conversation_still_being_scored_is_not_a_scored_one(own):
    pid = project_id(own)
    a = custom_agent(own)
    add_call(pid, a["id"], success=None, status="evaluating")
    row = agent_row(own, a["id"])
    assert (row["conversation_count"], row["scored_count"]) == (1, 0), row


def test_a_failed_verdict_is_a_scored_conversation_and_counts_for_good_whatever_its_age(own):
    pid = project_id(own)
    a = custom_agent(own)
    add_call(pid, a["id"], success=False, days_ago=400)
    row = agent_row(own, a["id"])
    assert (row["scored_count"], row["failed_count"], row["recent_scored"]) == (1, 1, 0), row


def result_call(c, *, status: str, eval_type: str, passed=None, success=None, unscored=0, rule=None) -> dict:
    """A conversation of its own agent with one result of one metric of that agent, as the list shows it (`GET /calls`)."""
    pid = project_id(c)
    agent = custom_agent(c)
    with session_scope() as db:
        metric = Metric(project_id=pid, agent_id=agent["id"], name="Topic", slug=f"m_{secrets.token_hex(4)}", type="llm_judge", eval_type=eval_type,
                        prompt="Topic?\n\n{{transcript}}", pass_condition=rule)
        call = CallLog(project_id=pid, agent_id=agent["id"], source="seed", external_id=f"fs-{secrets.token_hex(4)}", status="completed", success=success,
                       unscored=unscored, environment="production", duration_s=8, call_started_at=utcnow() - timedelta(days=1),
                       transcript=[{"role": "agent", "content": "Hello, how can I help?", "start_time": 0.0, "end_time": 1.5},
                                   {"role": "customer", "content": "My balance please.", "start_time": 2.0, "end_time": 3.0}])
        db.add_all([metric, call])
        db.flush()
        db.add(Score(project_id=pid, call_log_id=call.id, metric_id=metric.id, metric_name="Topic", metric_type="llm_judge", eval_type=eval_type,
                     status=status, value=None if status == "error" else "billing", passed=passed))
        call_id = call.id
    return next(r for r in c.get("/api/v1/calls", params={"paged": "true", "limit": 10}).json()["items"] if r["id"] == call_id)


def test_a_result_of_a_metric_with_no_pass_rule_is_a_result_in_the_list(own):
    """No passed or failed, and still a scored conversation: `metrics_scored` is above 0 while `success` stays null."""
    row = result_call(own, status="ok", eval_type="enum")
    assert row["success"] is None and row["metrics_scored"] > 0, row


def test_a_result_of_a_metric_with_a_pass_rule_is_a_result_in_the_list(own):
    row = result_call(own, status="ok", eval_type="binary", passed=True, success=True, rule={"op": "==", "value": True})
    assert row["success"] is True and row["metrics_scored"] > 0, row


def test_a_judge_error_has_no_result_in_the_list(own):
    row = result_call(own, status="error", eval_type="enum", unscored=1)
    assert row["success"] is None and row["metrics_scored"] == 0, row


def test_a_conversation_waiting_to_be_scored_has_no_result_in_the_list(own):
    pid = project_id(own)
    a = custom_agent(own)
    add_call(pid, a["id"], success=None, status="evaluating")
    row = own.get("/api/v1/calls", params={"paged": "true", "limit": 10}).json()["items"][0]
    assert row["success"] is None and row["metrics_scored"] == 0, row


def test_a_test_call_is_not_a_conversation_of_the_project(own):
    """A UAT or simulated call never counts, so it can never tick a step or remove the card."""
    pid = project_id(own)
    a = custom_agent(own)
    add_call(pid, a["id"], success=True, environment="uat")
    add_call(pid, a["id"], success=True, environment="simulation")
    row = agent_row(own, a["id"])
    assert (row["conversation_count"], row["scored_count"]) == (0, 0), row


def test_a_conversation_linked_to_no_agent_is_still_a_conversation_of_the_project(own):
    pid = project_id(own)
    add_call(pid, None, success=True)
    assert own.get("/api/v1/calls", params={"paged": "true", "limit": 1}).json()["total"] == 1
    assert own.get("/api/v1/agents").json() == []


def test_only_a_model_key_lets_a_judge_run_and_a_platform_key_is_not_one(own):
    settings = own.get("/api/v1/settings").json()
    assert settings["stack"]["judge_llm"]["ok"] is False
    assert own.post("/api/v1/credentials", json={"provider": "elevenlabs", "secret": "el-test-key-0001", "name": "scribe"}).status_code == 200
    settings = own.get("/api/v1/settings").json()
    assert "elevenlabs" not in settings["missing_credentials"]
    assert settings["stack"]["judge_llm"]["ok"] is False, "an ElevenLabs key cannot judge a conversation"
    assert {c["provider"] for c in own.get("/api/v1/credentials").json()} == {"elevenlabs"}
    assert own.post("/api/v1/credentials", json={"provider": "openai", "secret": "sk-test-key-0002", "name": "judge"}).status_code == 200
    judge = own.get("/api/v1/settings").json()["stack"]["judge_llm"]
    assert judge["ok"] is True and judge["credential"]["provider"] == "openai"


def test_the_open_project_says_when_it_is_a_demo(own):
    pid = project_id(own)
    assert not own.get("/api/v1/auth/me").json()["project"]["settings"].get("demo")
    with session_scope() as db:
        project = db.get(Project, pid)
        project.settings = {**(project.settings or {}), "demo": {"version": 1, "start_call_id": None, "judge": "gpt-5-mini"}}
    assert own.get("/api/v1/auth/me").json()["project"]["settings"]["demo"]["judge"] == "gpt-5-mini"


def test_a_viewer_can_read_everything_the_card_reads_and_change_none_of_it(own):
    admin_pid = project_id(own)
    a = custom_agent(own)
    add_call(admin_pid, a["id"], success=None, unscored=1)
    org = own.get("/api/v1/auth/me").json()["project"]["name"]
    with TestClient(app) as v:
        sign_in(v, org, role="viewer", name="Viewer")
        me = v.get("/api/v1/auth/me").json()
        assert me["role"] == "viewer" and me["project"]["id"] == admin_pid
        assert [x["id"] for x in v.get("/api/v1/agents").json()] == [a["id"]]
        assert v.get("/api/v1/settings").json()["stack"]["judge_llm"]["ok"] is False
        assert v.get("/api/v1/calls", params={"paged": "true", "limit": 1}).json()["total"] == 1
        assert v.post("/api/v1/credentials", json={"provider": "openai", "secret": "sk-test-key-0003"}).status_code == 403
        assert v.post("/api/v1/agents", json={"name": "Nope", "provider": "custom", "channel": "chat"}).status_code == 403
        assert v.patch(f"/api/v1/agents/{a['id']}", json={"name": "Nope"}).status_code == 403
    with session_scope() as db:
        assert db.get(Agent, a["id"]).name == a["name"]
