# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Black-box contract tests for Test suites V1, "Chat target": how the bot is called,
where its secret may appear (nowhere but in the request to the bot), and which addresses are refused."""
import json
import logging

from app.config import settings
from test_suites_support import FEE_REPLY, bot, client, clinic, everything_stored, model, sql  # noqa: F401

SECRET = "sk-clinic-SECRET-7f3a9c"


def try_target(clinic, agent: int, url: str, **more):
    return clinic.post(f"/agents/{agent}/chat-target/test", {"url": url, **more})


def config(clinic, agent: int) -> dict:
    return clinic.ok(clinic.get(f"/agents/{agent}"))["provider_config"]


def test_the_secret_reaches_the_bot_and_appears_nowhere_else(clinic, bot, caplog):
    caplog.set_level(logging.DEBUG)

    def respond(request):
        if request["body"]["message"].startswith("echo"):  # a bot that repeats the key it was sent in its error
            return 200, {"error": f"rejected key {request['headers'].get('authorization') or request['headers'].get('x-clinic-key')}"}, {}
        return {"content": FEE_REPLY}

    pharmacy = bot(respond)
    credential = clinic.secret(SECRET)
    answers = []
    bearer, bare = clinic.agent("bearer"), clinic.agent("bare")
    for agent, header in ((bearer, {}), (bare, {"header_name": "X-Clinic-Key"})):
        answers.append(clinic.patch(f"/agents/{agent}", {"provider_config": {"chat_target": {"url": pharmacy.url, "credential_id": credential, **header}}}))
        tried = try_target(clinic, agent, pharmacy.url, credential_id=credential, **header)
        body = clinic.ok(tried)
        assert body["ok"] is True and body["reply"] == FEE_REPLY and not body["error"], body
        assert isinstance(body["latency_ms"], (int, float)) and body["latency_ms"] >= 0
        answers.append(tried)
        suite = clinic.suite(agent)
        clinic.script(suite, "please cancel")
        clinic.script(suite, "echo please cancel")
        run = clinic.run(suite)
        assert sorted(r["status"] for r in run["results"]) == ["inconclusive", "no_verdict"], run["results"]
        for path, params in ((f"/test-runs/{run['id']}", {}), ("/test-runs", {}), (f"/agents/{agent}", {}), ("/agents", {}),
                             (f"/test-suites/{suite}", {}), ("/credentials", {})):
            answers.append(clinic.get(path, **params))
        answers.extend(clinic.get(f"/calls/{r['call_log_id']}") for r in run["results"] if r["call_log_id"])

    sent = [r["headers"] for r in pharmacy.seen]
    assert len(sent) == 6, len(sent)
    for headers in sent[:3]:
        assert headers["authorization"] == f"Bearer {SECRET}"
    for headers in sent[3:]:
        assert headers["x-clinic-key"] == SECRET and "authorization" not in headers
    for answer in answers:
        assert answer.status_code == 200 and SECRET not in answer.text, (answer.request.url, answer.text[:400])
    failing = bot(lambda r: (401, {"error": f"bad key {r['headers']['authorization']}"}, {}))
    refused = try_target(clinic, bearer, failing.url, credential_id=credential)
    assert clinic.ok(refused)["ok"] is False and SECRET not in refused.text, refused.text
    assert SECRET not in everything_stored()
    assert SECRET not in caplog.text
    assert [c["provider"] for c in clinic.ok(clinic.get("/credentials")) if c["id"] == credential] == ["chat_target"]


def test_the_session_field_and_no_credential(clinic, bot):
    pharmacy = bot()
    suite = clinic.suite(clinic.live_agent(pharmacy, session_field="conversation_ref"))
    clinic.case(suite, max_turns=2)
    clinic.run(suite)
    assert len(pharmacy.seen) == 2
    for request in pharmacy.seen:
        assert set(request["body"]) == {"conversation_ref", "message", "variables"}, request["body"]
        assert "authorization" not in request["headers"]
    assert len({r["body"]["conversation_ref"] for r in pharmacy.seen}) == 1


def test_the_target_is_validated_kept_and_removed(clinic, bot):
    pharmacy = bot()
    agent = clinic.agent()
    credential = clinic.secret(SECRET)
    other_provider = clinic.made("/credentials", {"provider": "elevenlabs", "secret": "sk_el"})
    good = {"url": pharmacy.url, "credential_id": credential, "header_name": "X-Clinic-Key", "session_field": "sid"}
    clinic.ok(clinic.patch(f"/agents/{agent}", {"provider_config": {"chat_target": good}}))
    stored = config(clinic, agent)["chat_target"]
    assert {k: stored[k] for k in good} == good, stored

    for bad in ({"url": "ftp://clinic.example.test/chat"}, {"url": "not a url"}, {}, {"url": pharmacy.url, "secret": SECRET},
                {"url": pharmacy.url, "extra": 1}, {"url": pharmacy.url, "credential_id": other_provider},
                {"url": pharmacy.url, "credential_id": 99999999}, {"url": pharmacy.url, "header_name": "Bad Header"},
                {"url": pharmacy.url, "header_name": "X-Key: 1\r\nX-Other"}):
        refused = clinic.patch(f"/agents/{agent}", {"provider_config": {"chat_target": bad}})
        assert refused.status_code == 422, (bad, refused.status_code, refused.text)
        assert SECRET not in refused.text
    assert config(clinic, agent)["chat_target"] == stored

    for other_setting in ({"name": "Renamed desk"}, {"language": "hi"}, {"provider_config": {}}, {"git_url": "https://git.example.test/a/b"}):
        clinic.ok(clinic.patch(f"/agents/{agent}", other_setting))
        assert config(clinic, agent).get("chat_target") == stored, other_setting
    clinic.ok(clinic.patch(f"/agents/{agent}", {"provider_config": {"chat_target": None}}))
    assert not config(clinic, agent).get("chat_target")
    suite = clinic.suite(agent)
    clinic.case(suite)
    assert clinic.ok(clinic.launch(suite))["execution_mode"] == "prompt_simulation"


def test_the_test_route_says_what_is_wrong(clinic, bot):
    agent = clinic.agent()
    elsewhere = bot()
    failures = {
        "server error": (500, {"content": "NOT-A-REPLY"}, {}),
        "not json": (200, b"<html>oops</html>", {}),
        "no content": {"reply": "wrong key"},
        "error field": {"content": "x", "error": "booking system down"},
        "redirect": (302, {}, {"Location": elsewhere.url}),
        "hangs up": None,
    }
    for way, reply in failures.items():
        pharmacy = bot(lambda request, reply=reply: reply)
        body = clinic.ok(try_target(clinic, agent, pharmacy.url))
        assert body["ok"] is False and isinstance(body["error"], str) and body["error"].strip(), (way, body)
        assert len(pharmacy.seen) == 1, way
    assert elsewhere.seen == [], "a redirect is not followed"
    assert not config(clinic, agent).get("chat_target"), "trying unsaved values stores nothing"


def test_a_private_address_is_refused_unless_the_server_allows_it(clinic, bot, model, monkeypatch):
    pharmacy = bot()
    agent = clinic.live_agent(pharmacy)  # accepted while private addresses are allowed
    suite = clinic.suite(agent)
    clinic.case(suite, expected_outcome=["STMT-PASS the fee is stated"])
    monkeypatch.setattr(settings, "allow_private_provider_urls", False)
    monkeypatch.setattr(settings, "allowed_private_hosts", f"127.0.0.1:{model.port}")  # the model stays reachable

    by_name = pharmacy.url.replace("127.0.0.1", "localhost")
    for url in (pharmacy.url, by_name, "http://10.1.2.3/chat", "http://169.254.169.254/latest/meta-data"):
        saved = clinic.patch(f"/agents/{agent}", {"provider_config": {"chat_target": {"url": url}}})
        assert saved.status_code == 422, (url, saved.status_code, saved.text)
        tried = try_target(clinic, agent, url)
        assert tried.status_code == 422, (url, tried.status_code, tried.text)

    [result] = clinic.run(suite)["results"]  # every call goes through the guard, whatever was saved before
    assert result["status"] == "inconclusive" and result["error"], result
    assert pharmacy.seen == []
    assert json.dumps(result).count(FEE_REPLY) == 0 and model.of("agent") == []
    assert sql("SELECT count(*) FROM test_suite_runs WHERE project_id = :p AND status = 'completed'", p=clinic.pid)[0][0] == 1
