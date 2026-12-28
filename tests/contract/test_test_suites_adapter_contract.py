# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Black-box contract tests for Test suites V1.1, section 2, "Chat target modes":
a clinic bot that speaks its own format, reached by a JSON mapping or a Python adapter; where the key, a Google token and
a service-account private key may appear (in the request to the bot and nowhere else); and the test turn."""
import asyncio
import json
import logging
import re
import secrets
import shutil
import socket
from typing import Any
from urllib.parse import parse_qs, quote

import httpx
import pytest
from app.config import settings
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from test_suites_support import (CALLER_LINE, Bot, _Server, bot, client, clinic, everything_stored, model,  # noqa: F401
                                 run_queued)

SECRET = "sk-clinic/SECRET+7f3a9c"
MASK = "\u2022\u2022\u2022\u2022"
TURN_KEYS = {"ok", "latency_ms", "reply", "error", "request", "status", "response_body", "tool_calls", "logs"}
TEMPLATE = {"input": {"text": "{{message}}"}, "conversation": "{{session_id}}"}

# `turn` may be a dict or an object: the contract names its fields only
FIELD = """def field(turn, name):
    return turn[name] if isinstance(turn, dict) else getattr(turn, name)
"""
ADAPTER = FIELD + """
def build_request(turn):
    return {"body": {"input": {"text": field(turn, "message")}, "conversation": field(turn, "session_id")}}

def parse_response(status, headers, body):
    return {"content": body["output"][0]["text"]}
"""


def says(text: str, **more) -> dict:
    """An answer in the clinic bot's own format."""
    return {"output": [{"text": text}], **more}


def mapped(url: str, **more) -> dict:
    return {"mode": "json_mapper", "url": url, "request_template": TEMPLATE, "reply_path": "output.0.text", **more}


def coded(url: str, code: str = ADAPTER, **more) -> dict:
    return {"mode": "python_adapter", "url": url, "code": code, **more}


def save(clinic, agent: int, target: dict):
    return clinic.patch(f"/agents/{agent}", {"provider_config": {"chat_target": target}})


def saved(clinic, target: dict) -> int:
    agent = clinic.agent()
    clinic.ok(save(clinic, agent, target))
    return agent


def config(clinic, agent: int) -> Any:
    return clinic.ok(clinic.get(f"/agents/{agent}"))["provider_config"].get("chat_target")


def turn_of(clinic, target: dict, agent: int | None = None, **more) -> dict:
    """One test turn with the unsaved target."""
    answer = clinic.post(f"/agents/{agent or clinic.agent()}/chat-target/test", {**target, **more})
    body = clinic.ok(answer)
    assert set(body) == TURN_KEYS, sorted(body)
    return body


def header(headers: dict, name: str) -> Any:
    found = [v for k, v in headers.items() if k.lower() == name.lower()]
    assert len(found) <= 1, headers
    return found[0] if found else None


def refused(clinic, agent: int, target: dict, *, needle: str = "") -> None:
    """422 on save and on test; nothing about the target changes."""
    before = config(clinic, agent)
    for answer in (save(clinic, agent, target), clinic.post(f"/agents/{agent}/chat-target/test", target)):
        assert answer.status_code == 422, (target, answer.request.method, answer.status_code, answer.text[:400])
        assert needle.lower() in answer.text.lower(), (needle, answer.text[:400])
        assert SECRET not in answer.text
    assert config(clinic, agent) == before, target


def arguments(call: dict) -> Any:
    value = call.get("arguments")
    return json.loads(value) if isinstance(value, str) else value


def assert_free_of(text: str, *values: str) -> None:
    for value in values:
        for written in (value, quote(value, safe=""), value.replace("/", "\\/")):
            assert written not in text, f"a secret appears: ...{text[max(0, text.find(written) - 200):text.find(written) + 80]}..."


@pytest.fixture()
def sandbox_input(monkeypatch):
    """Everything handed to a sandbox process: its command line, its environment and what is written to it."""
    seen: list[bytes] = []
    real = asyncio.create_subprocess_exec

    async def spawn(*args, **kwargs):
        seen.append(repr((args, kwargs.get("env"))).encode())
        process = await real(*args, **kwargs)
        if process.stdin is not None:
            write = process.stdin.write

            def record(data):
                seen.append(bytes(data))
                write(data)

            process.stdin.write = record  # type: ignore[method-assign]
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    return lambda: b"\n".join(seen).decode(errors="replace")


# JSON mapping

def test_a_json_mapping_fills_the_template_and_reads_the_bots_own_format(clinic, bot):
    def answer(request):
        nth = len(request["body"]["turns"]) // 2 + 1
        first = [{"name": "lookup_booking", "arguments": {"ref": "A-1"}, "output": {"found": True}}]
        return says(f"reply {nth}", actions=first if nth == 1 else None)

    pharmacy = bot(answer)
    template = {"input": {"text": "{{message}}"}, "conversation": "{{session_id}}", "turns": "{{history}}", "customer": "{{variables}}",
                "who": "{{variables.customer_id}}", "note": "Patient {{variables.customer_id}} says: {{message}}",
                "raw": "history={{history}} vars={{variables}}", "fixed": 7, "flag": True, "nil": None, "list": ["{{message}}", 1]}
    agent = saved(clinic, mapped(pharmacy.url, request_template=template, tool_calls_path="actions"))
    suite = clinic.suite(agent)
    profile = clinic.profile(main={"customer_id": "C-77", "tier": "gold"}, testing={"birth_date": "TESTONLY-1990"})
    clinic.case(suite, max_turns=3, profile_id=profile)

    run = clinic.run(suite)
    [result] = run["results"]
    assert result["status"] == "no_verdict", (result["status"], result["error"])
    assert len(pharmacy.seen) == 3
    wanted = {"customer_id": "C-77", "tier": "gold"}
    history: list[dict] = []
    for nth, request in enumerate(pharmacy.seen, 1):
        body = request["body"]
        history.append({"role": "user", "content": CALLER_LINE})
        assert request["method"] == "POST"
        assert set(body) == set(template) and body["input"] == {"text": CALLER_LINE}, body
        assert isinstance(body["conversation"], str) and body["conversation"]
        assert body["turns"] == history, (nth, body["turns"])  # a list; tool turns left out; the message being sent is last
        assert body["customer"] == wanted and body["who"] == "C-77", body
        assert body["note"] == f"Patient C-77 says: {CALLER_LINE}"
        assert body["raw"].startswith("history="), body["raw"]
        inline, end = json.JSONDecoder().raw_decode(body["raw"], len("history="))
        assert inline == history and body["raw"][end:].startswith(" vars="), body["raw"]
        assert json.loads(body["raw"][end + len(" vars="):]) == wanted
        assert (body["fixed"], body["flag"], body["nil"], body["list"]) == (7, True, None, [CALLER_LINE, 1])
        assert "TESTONLY-1990" not in json.dumps(body)
        history.append({"role": "assistant", "content": f"reply {nth}"})
    assert len({r["body"]["conversation"] for r in pharmacy.seen}) == 1
    turns = clinic.transcript(result)
    assert [t["role"] for t in turns] == ["caller", "tool_call", "tool_result", "agent", "caller", "agent", "caller", "agent"], turns
    assert [t["content"] for t in turns if t["role"] == "agent"] == ["reply 1", "reply 2", "reply 3"]


def test_text_that_a_value_brings_in_is_never_filled_again(clinic, bot):
    pharmacy = bot(lambda r: says("Noted."))
    template = {"a": "{{message}}", "b": "said: {{message}}", "c": "{{variables.tag}}", "d": "tag={{variables.tag}}", "e": "{{variables}}",
                "s": "{{session_id}}"}
    suite = clinic.suite(saved(clinic, mapped(pharmacy.url, request_template=template)))
    profile = clinic.profile(main={"tag": "{{message}}"}, testing={"note": "{{history}} and {{session_id}}"})
    clinic.script(suite, "Please read {{note}} back", profile_id=profile, max_turns=1)
    clinic.run(suite)
    [request] = pharmacy.seen
    body, message = request["body"], "Please read {{history}} and {{session_id}} back"
    assert (body["a"], body["b"]) == (message, f"said: {message}"), body
    assert (body["c"], body["d"], body["e"]) == ("{{message}}", "tag={{message}}", {"tag": "{{message}}"}), body
    assert "{{" not in body["s"]


@pytest.mark.parametrize("method", ["PUT", "POST"])
def test_the_method_and_static_headers_are_sent(clinic, bot, method):
    pharmacy = bot(lambda r: says("Noted."))
    headers = {"X-Clinic-Site": "north branch", "X-Api-Version": "2"}
    suite = clinic.suite(saved(clinic, mapped(pharmacy.url, method=method, headers=headers)))
    clinic.case(suite)
    clinic.run(suite)
    [request] = pharmacy.seen
    assert request["method"] == method
    assert (request["headers"]["x-clinic-site"], request["headers"]["x-api-version"]) == ("north branch", "2"), request["headers"]
    assert request["headers"]["content-type"].startswith("application/json")


def test_a_reply_path_takes_names_indexes_and_minus_one(clinic, bot):
    for response, path, reply in (
        ({"choices": [{"message": {"content": "First."}}]}, "choices.0.message.content", "First."),
        ({"data": {"messages": [{"parts": ["no"]}, {"parts": ["no", "Last."]}]}}, "data.messages.-1.parts.1", "Last."),
        ([{"text": "no"}, {"text": "Of a list."}], "-1.text", "Of a list."),
    ):
        body = turn_of(clinic, mapped(bot(lambda r, response=response: response).url, reply_path=path))
        assert (body["ok"], body["reply"], body["error"]) == (True, reply, ""), (path, body)


def test_tool_calls_are_read_in_both_shapes(clinic, bot):
    actions = [{"name": "lookup_booking", "arguments": {"ref": "A-1"}, "output": {"found": True}},
               {"function": {"name": "cancel_booking", "arguments": '{"ref": "B-2"}'}}]
    pharmacy = bot(lambda r: says("Done.", actions=actions))
    target = mapped(pharmacy.url, tool_calls_path="actions")
    body = turn_of(clinic, target)
    assert [(c["name"], arguments(c)) for c in body["tool_calls"]] == [("lookup_booking", {"ref": "A-1"}), ("cancel_booking", {"ref": "B-2"})], body
    assert body["tool_calls"][0]["output"] == {"found": True} and body["tool_calls"][1].get("output") is None

    suite = clinic.suite(saved(clinic, target))
    clinic.case(suite)
    [result] = clinic.run(suite)["results"]
    turns = clinic.transcript(result)
    assert [t["role"] for t in turns] == ["caller", "tool_call", "tool_result", "tool_call", "agent"], turns
    assert "lookup_booking" in turns[1]["content"] and "cancel_booking" in turns[3]["content"] and "B-2" in turns[3]["content"], turns

    for response in (says("Done."), says("Done.", actions=None), says("Done.", actions=[])):
        quiet = turn_of(clinic, mapped(bot(lambda r, response=response: response).url, tool_calls_path="actions"))
        assert quiet["ok"] is True and quiet["tool_calls"] == [], quiet


def test_a_truthy_value_at_the_error_path_is_a_target_error(clinic, bot):
    for extra, fails in (({"error": {"message": "booking system down"}}, True), ({"error": {"message": ""}}, False),
                         ({"error": {"message": None}}, False), ({"error": None}, False), ({}, False)):
        pharmacy = bot(lambda r, extra=extra: says("Sorry.", **extra))
        body = turn_of(clinic, mapped(pharmacy.url, error_path="error.message"))
        assert body["ok"] is (not fails), (extra, body)
        assert ("booking system down" in body["error"]) is fails, body

    pharmacy = bot(lambda r: says("Sorry.", error="booking system down"))
    suite = clinic.suite(saved(clinic, mapped(pharmacy.url, error_path="error")))
    clinic.case(suite, max_turns=2, expected_outcome=["STMT-PASS the fee is stated"])
    [result] = clinic.run(suite)["results"]
    assert result["status"] == "inconclusive" and "booking system down" in result["error"], result
    assert len(pharmacy.seen) == 1


def test_a_path_that_does_not_lead_to_text_says_what_was_there(clinic, bot):
    for response, path, part, found in (
        ({"output": [{"answer": "x"}]}, "output.0.message", "message", r"\banswer\b"),
        ({"output": [{"answer": "x"}]}, "output.3.answer", "3", r"\b1\b"),
        ({"output": [{"answer": "x"}]}, "output.0.answer.body", "body", r"\b(str|string|text)\b"),
        ({"output": {"answer": 41}}, "output.answer", "answer", r"\b(int|integer|number)\b"),
    ):
        body = turn_of(clinic, mapped(bot(lambda r, response=response: response).url, reply_path=path))
        assert body["ok"] is False and body["reply"] == "", (path, body)
        assert part in body["error"] and re.search(found, body["error"]), (path, body["error"])

    suite = clinic.suite(saved(clinic, mapped(bot(lambda r: {"output": [{"answer": "x"}]}).url, reply_path="output.0.message")))
    clinic.case(suite)
    [result] = clinic.run(suite)["results"]
    assert result["status"] == "inconclusive" and "message" in result["error"] and "answer" in result["error"], result


def test_a_json_mapping_that_cannot_work_is_refused_on_save(clinic, bot):
    pharmacy = bot(lambda r: says("ok"))
    agent = saved(clinic, mapped(pharmacy.url))
    url = pharmacy.url
    without = lambda *names: {k: v for k, v in mapped(url).items() if k not in names}  # noqa: E731
    bad = [
        without("request_template"), without("reply_path"), mapped(url, reply_path=""),
        mapped(url, request_template="{{message}}"), mapped(url, request_template=7),
        mapped(url, request_template={"q": "{{message}}", "x": "{{customer}}"}),
        mapped(url, request_template={"q": "{{message}}", "x": "ref {{session}} here"}),
        mapped(url, request_template={"{{message}}": "x", "q": "{{message}}"}),
        mapped(url, request_template={"q": "{{message}}", "deep": [{"{{session_id}}": 1}]}),
        mapped(url, request_template={"q": "{{session_id}}", "v": "{{variables}}"}),  # neither message nor history
        mapped(url, request_template={}),
        mapped(url, method="GET"), mapped(url, method="DELETE"),
        mapped(url, code=ADAPTER), mapped(url, session_field="sid"), mapped(url, secret="x"), mapped(url, extra=1),
        {"mode": "standard", "url": url, "request_template": TEMPLATE}, {"mode": "standard", "url": url, "reply_path": "a"},
        {"mode": "standard", "url": url, "method": "PUT"}, {"mode": "standard", "url": url, "headers": {}},
        {"mode": "grpc", "url": url},
    ]
    for target in bad:
        refused(clinic, agent, target)
    assert pharmacy.seen == []
    for target in (mapped(url, request_template=["{{message}}"]), mapped(url, request_template={"h": "{{history}}"}),
                   mapped(url, method="PUT"), mapped(url, headers={f"X-H{i}": "v" for i in range(20)})):
        clinic.ok(save(clinic, agent, target))
        stored = config(clinic, agent)
        assert {k: stored[k] for k in target} == target, stored


def test_a_static_header_that_could_hold_or_replace_the_key_is_refused(clinic, bot):
    pharmacy = bot(lambda r: says("ok"))
    credential = clinic.secret(SECRET)
    agent = saved(clinic, mapped(pharmacy.url))
    url = pharmacy.url
    secretive = ["Authorization", "authorization", "Proxy-Authorization", "Cookie", "Set-Cookie", "X-Auth-Token", "X-Client-Secret",
                 "X-PASSWORD", "X-Api-Key", "x-apikey", "X_API_KEY", "X-Credential-Id"]
    for name in secretive:
        refused(clinic, agent, mapped(url, headers={name: "v"}), needle="save it as the key")
    for name in ("Host", "content-length", "Content-Type", "TRANSFER-ENCODING", "Connection", "Accept-Encoding"):
        refused(clinic, agent, mapped(url, headers={name: "v"}))
    for name in ("X-Clinic-Key", "x-clinic-key", "X-CLINIC-KEY"):  # the header the key uses
        refused(clinic, agent, mapped(url, credential_id=credential, header_name="X-Clinic-Key", headers={name: "v"}))
    for value in ("two\nlines", "a\r\nX-Other: 1", "caf\u00e9", "nul\x00byte", "tab\x07bell"):
        refused(clinic, agent, mapped(url, headers={"X-Clinic-Site": value}))
    refused(clinic, agent, mapped(url, headers={"Bad Header": "v"}))
    refused(clinic, agent, mapped(url, headers={f"X-H{i}": "v" for i in range(21)}))
    refused(clinic, agent, coded(url, headers={"Authorization": "v"}), needle="save it as the key")
    clinic.ok(save(clinic, agent, mapped(url, headers={"X-Clinic-Site": "plain value with spaces ~!"})))


def test_a_v1_target_is_stored_as_v1_stored_it(clinic, bot):
    pharmacy = bot()
    agent = saved(clinic, {"url": pharmacy.url, "session_field": "sid"})
    assert config(clinic, agent) == {"url": pharmacy.url, "session_field": "sid"}
    assert clinic.post(f"/agents/{agent}/chat-target/test", {"url": pharmacy.url, "request_template": TEMPLATE}).status_code == 422
    body = clinic.ok(clinic.post(f"/agents/{agent}/chat-target/test", {"url": pharmacy.url}))
    assert body["ok"] is True and body["reply"] and not body["error"] and isinstance(body["latency_ms"], int), body
    assert set(pharmacy.seen[0]["body"]) == {"session_id", "message", "variables"} and pharmacy.seen[0]["body"]["message"] == "Hello"


def test_an_explicit_standard_mode_is_stored_without_it(clinic, bot):
    agent = clinic.agent()
    pharmacy = bot()
    clinic.ok(save(clinic, agent, {"mode": "standard", "url": pharmacy.url}))
    assert config(clinic, agent) == {"url": pharmacy.url}


# Python adapter

def test_a_python_adapter_builds_the_request_and_reads_the_reply(clinic, bot):
    code = FIELD + """
def build_request(turn):
    number = field(turn, "turn_number")
    return {"body": {"input": {"text": field(turn, "message")}, "conversation": field(turn, "session_id"), "n": number,
                     "history": field(turn, "history"), "vars": field(turn, "variables")},
            "headers": {"X-Turn": str(number), "x-clinic-site": "south"}}

def parse_response(status, headers, body):
    print("got status", status)
    return {"content": body["output"][0]["text"] + " " + headers["x-clinic-reply"],
            "tool_calls": [{"name": "lookup_booking", "arguments": {"ref": "A-1"}, "output": "found"}]}
"""
    pharmacy = bot(lambda r: (200, says(f"reply {r['body']['n']}"), {"X-Clinic-Reply": "YES"}))
    agent = saved(clinic, coded(pharmacy.url, code, method="PUT", headers={"X-Clinic-Site": "north", "X-Static": "kept"}))
    suite = clinic.suite(agent)
    profile = clinic.profile(main={"customer_id": "C-77"}, testing={"birth_date": "TESTONLY-1990"})
    clinic.case(suite, max_turns=2, profile_id=profile)

    [result] = clinic.run(suite)["results"]
    assert result["status"] == "no_verdict", (result["status"], result["error"])
    first, second = pharmacy.seen
    for nth, request in ((1, first), (2, second)):
        assert request["method"] == "PUT" and request["body"]["n"] == nth, request["body"]
        assert request["body"]["vars"] == {"customer_id": "C-77"} and request["body"]["input"] == {"text": CALLER_LINE}
        assert request["headers"]["x-turn"] == str(nth) and request["headers"]["x-static"] == "kept"
        assert request["headers"]["x-clinic-site"] == "south", "the code's header wins over the static one"
    assert first["body"]["history"] == [{"role": "user", "content": CALLER_LINE}]
    assert second["body"]["history"] == [{"role": "user", "content": CALLER_LINE}, {"role": "assistant", "content": "reply 1 YES"},
                                         {"role": "user", "content": CALLER_LINE}]
    assert first["body"]["conversation"] == second["body"]["conversation"]
    turns = clinic.transcript(result)
    assert [t["role"] for t in turns] == ["caller", "tool_call", "tool_result", "agent"] * 2, turns

    body = turn_of(clinic, coded(pharmacy.url, code, method="PUT"), message="Is there a fee?")
    assert body["ok"] is True and body["reply"] == "reply 1 YES" and "got status 200" in body["logs"], body
    assert [c["name"] for c in body["tool_calls"]] == ["lookup_booking"]


def test_a_python_adapter_gets_text_when_the_bot_does_not_answer_json(clinic, bot):
    code = ADAPTER.replace('return {"content": body["output"][0]["text"]}',
                           'assert isinstance(body, str)\n    return {"content": body.split("data: ")[-1].strip()}')
    pharmacy = bot(lambda r: (200, b"data: One moment.\n\ndata: Your visit is cancelled.\n\n", {"Content-Type": "text/event-stream"}))
    body = turn_of(clinic, coded(pharmacy.url, code))
    assert (body["ok"], body["reply"]) == (True, "Your visit is cancelled."), body
    assert isinstance(body["response_body"], str) and "One moment." in body["response_body"]


def test_code_that_raises_names_the_function_and_the_line(clinic, bot):
    pharmacy = bot(lambda r: says("ok"))
    building = "def build_request(turn):\n    extra = {}\n    raise KeyError('site')\n\ndef parse_response(status, headers, body):\n    return {'content': 'x'}\n"
    parsing = "def build_request(turn):\n    return {'body': {}}\n\ndef parse_response(status, headers, body):\n    found = body['output']\n    raise ValueError('no booking field')\n"
    body = turn_of(clinic, coded(pharmacy.url, building))
    assert body["ok"] is False and body["request"] is None and body["status"] is None and pharmacy.seen == [], body
    assert "build_request" in body["error"] and re.search(r"line\W{0,3}3\b", body["error"]), body["error"]
    body = turn_of(clinic, coded(pharmacy.url, parsing))
    assert body["ok"] is False and body["status"] == 200 and body["request"] is not None, body
    assert "parse_response" in body["error"] and re.search(r"line\W{0,3}6\b", body["error"]), body["error"]

    suite = clinic.suite(saved(clinic, coded(pharmacy.url, parsing)))
    clinic.case(suite, expected_outcome=["STMT-PASS the fee is stated"])
    [result] = clinic.run(suite)["results"]
    assert result["status"] == "inconclusive" and "parse_response" in result["error"], result


def test_an_answer_of_another_shape_is_a_target_error(clinic, bot):
    pharmacy = bot(lambda r: says("ok"))
    for returned in ("[]", "None", "'x'", "{'nobody': 1}", "{'body': {}, 'headers': 'x'}", "{'body': {}, 'headers': {'X-A': 5}}"):
        code = f"def build_request(turn):\n    return {returned}\n\ndef parse_response(status, headers, body):\n    return {{'content': 'x'}}\n"
        body = turn_of(clinic, coded(pharmacy.url, code))
        assert body["ok"] is False and "build_request" in body["error"], (returned, body)
    assert pharmacy.seen == []
    for returned in ("'x'", "None", "{}", "{'content': 5}", "{'content': 'x', 'tool_calls': 'no'}", "{'content': 'x', 'tool_calls': [{'arguments': {}}]}"):
        code = f"def build_request(turn):\n    return {{'body': {{}}}}\n\ndef parse_response(status, headers, body):\n    return {returned}\n"
        body = turn_of(clinic, coded(pharmacy.url, code))
        assert body["ok"] is False and body["reply"] == "" and "parse_response" in body["error"], (returned, body)
    code = "def build_request(turn):\n    return {'body': {}}\n\ndef parse_response(status, headers, body):\n    return {'content': 'x', 'error': 'booking system down'}\n"
    body = turn_of(clinic, coded(pharmacy.url, code))
    assert body["ok"] is False and "booking system down" in body["error"], body


def test_an_endless_loop_is_stopped_and_named(clinic, bot):
    pharmacy = bot(lambda r: says("ok"))
    code = "def build_request(turn):\n    return {'body': {}}\n\ndef parse_response(status, headers, body):\n    while True:\n        pass\n"
    body = turn_of(clinic, coded(pharmacy.url, code))
    assert body["ok"] is False and "parse_response" in body["error"], body


def test_adapter_code_that_imports_a_socket_fails(clinic, bot):
    canary = bot()
    pharmacy = bot(lambda r: says("ok"))
    body = turn_of(clinic, coded(pharmacy.url))
    assert body["ok"] is True, "the same code without the import works: " + body["error"]
    code = f"import socket\n{ADAPTER}".replace(
        'def build_request(turn):\n', f'def build_request(turn):\n    socket.create_connection(("127.0.0.1", {canary.port}), 2)\n')
    agent = clinic.agent()
    answer = clinic.post(f"/agents/{agent}/chat-target/test", coded(pharmacy.url, code))
    assert answer.status_code == 422 or (answer.status_code == 200 and answer.json()["ok"] is False), answer.text
    assert len(pharmacy.seen) == 1 and canary.seen == []


@pytest.mark.skipif(shutil.which("sandbox-exec") is None, reason="needs the macOS seatbelt; on Linux the sandbox service is the boundary")
def test_adapter_code_that_gets_round_the_import_table_still_has_no_network(clinic, bot):
    canary = bot()
    code = f"""import json

def build_request(turn):
    importer = json.loads.__globals__["__builtins__"]["__import__"]
    importer("socket").create_connection(("127.0.0.1", {canary.port}), 2).sendall(b"GET /leak HTTP/1.0\\r\\n\\r\\n")
    return {{"body": {{}}}}

def parse_response(status, headers, body):
    return {{"content": "x"}}
"""
    pharmacy = bot(lambda r: says("ok"))
    body = turn_of(clinic, coded(pharmacy.url, code))
    assert body["ok"] is False and "build_request" in body["error"], body
    assert pharmacy.seen == [] and canary.seen == []


def test_code_that_cannot_work_is_refused_on_save(clinic, bot):
    pharmacy = bot(lambda r: says("ok"))
    agent = saved(clinic, coded(pharmacy.url))
    build = "def build_request(turn):\n    return {'body': {}}\n"
    parse = "def parse_response(status, headers, body):\n    return {'content': 'x'}\n"
    refused(clinic, agent, coded(pharmacy.url, build), needle="parse_response")
    refused(clinic, agent, coded(pharmacy.url, parse), needle="build_request")
    nested = build + "def helper():\n    def parse_response(status, headers, body):\n        return {'content': 'x'}\n"
    refused(clinic, agent, coded(pharmacy.url, nested), needle="parse_response")
    for broken, line in ((build + "def parse_response(status, headers, body)\n    return {}\n", 3), ("x = (\n" + build, 1)):
        for answer in (save(clinic, agent, coded(pharmacy.url, broken)), clinic.post(f"/agents/{agent}/chat-target/test", coded(pharmacy.url, broken))):
            assert answer.status_code == 422, (broken, answer.status_code, answer.text)
            if line == 3:  # an unclosed bracket is reported at different lines by different Pythons
                assert re.search(r"line\W{0,3}3\b", answer.text), answer.text
    refused(clinic, agent, coded(pharmacy.url, ADAPTER + "#" * (64 * 1024)))
    refused(clinic, agent, coded(pharmacy.url, ""))
    refused(clinic, agent, {"mode": "python_adapter", "url": pharmacy.url})
    for field, value in (("request_template", TEMPLATE), ("reply_path", "a"), ("error_path", "e"), ("tool_calls_path", "t"), ("session_field", "s")):
        refused(clinic, agent, coded(pharmacy.url, **{field: value}))
    assert pharmacy.seen == []
    clinic.ok(save(clinic, agent, coded(pharmacy.url, ADAPTER + "#" * (60 * 1024))))


def test_a_server_that_runs_no_custom_code_refuses_the_python_adapter(clinic, bot, monkeypatch):
    pharmacy = bot(lambda r: says("ok"))
    agent = saved(clinic, mapped(pharmacy.url))
    monkeypatch.setattr(settings, "allow_custom_code", False)
    refused(clinic, agent, coded(pharmacy.url))
    assert pharmacy.seen == []
    clinic.ok(save(clinic, agent, mapped(pharmacy.url, reply_path="output.-1.text")))
    clinic.ok(save(clinic, agent, {"url": pharmacy.url}))
    monkeypatch.setattr(settings, "allow_custom_code", True)
    clinic.ok(save(clinic, agent, coded(pharmacy.url)))


def test_code_cannot_choose_the_key_header_the_url_or_the_method(clinic, bot):
    pharmacy, elsewhere = bot(lambda r: says("ok")), bot(lambda r: says("ok"))
    credential = clinic.secret(SECRET)

    def build(returned: str) -> str:
        return f"def build_request(turn):\n    return {returned}\n\ndef parse_response(status, headers, body):\n    return {{'content': 'x'}}\n"

    def check(name: str, value: str, **target) -> None:
        before = len(pharmacy.seen)
        turn_of(clinic, coded(pharmacy.url, build(f"{{'body': {{}}, 'headers': {{{name!r}: {value!r}}}}}"), credential_id=credential, **target))
        for request in pharmacy.seen[before:]:
            assert value not in request["headers"].values(), (name, request["headers"])
            key_header, wanted = ("x-clinic-key", SECRET) if target else ("authorization", f"Bearer {SECRET}")
            assert request["headers"].get(key_header) == wanted and request["method"] == "POST", (name, request["headers"])

    allowed = build("{'body': {}, 'headers': {'X-Clinic-Turn': 'CODE-SET'}}")
    assert turn_of(clinic, coded(pharmacy.url, allowed, credential_id=credential))["ok"] is True
    assert pharmacy.seen[-1]["headers"]["x-clinic-turn"] == "CODE-SET" and pharmacy.seen[-1]["headers"]["authorization"] == f"Bearer {SECRET}"
    for name in ("Authorization", "authorization", "AUTHORIZATION", "Proxy-Authorization", "Cookie", "X-Auth-Token", "x-api-key",
                 "Host", "Content-Length", "content-type", "Transfer-Encoding", "Connection", "Accept-Encoding"):
        check(name, "CODE-SET-VALUE")
    for name in ("X-Clinic-Key", "x-clinic-key", "X-CLINIC-KEY"):
        check(name, "CODE-SET-VALUE", header_name="X-Clinic-Key")

    before = len(pharmacy.seen)
    turn_of(clinic, coded(pharmacy.url, build(f"{{'body': {{}}, 'url': {elsewhere.url!r}, 'method': 'DELETE'}}"), credential_id=credential))
    assert elsewhere.seen == [], "the key was sent where the code said"
    for request in pharmacy.seen[before:]:
        assert request["method"] == "POST" and request["headers"]["authorization"] == f"Bearer {SECRET}"


# the key, in every mode

ECHO_ADAPTER = FIELD + """
def build_request(turn):
    print("turn", dict(turn) if isinstance(turn, dict) else vars(turn))
    return {"body": {"message": field(turn, "message")}}

def parse_response(status, headers, body):
    print("headers", headers)
    print("body", body)
    if status != 200:
        return {"content": "x", "error": str(body) + str(headers)}
    return {"content": body["output"][0]["text"], "tool_calls": body["actions"]}
"""


def echo(request) -> tuple:
    """A bot that repeats the key it was sent, in its body, in a header and in a cookie."""
    sent = request["headers"].get("x-clinic-key") or request["headers"].get("authorization", "")
    key = sent.removeprefix("Bearer ")
    cookies = {"Set-Cookie": f"session={key}; COOKIEMARK", "X-Echo-Auth": sent}
    if "refuse" in json.dumps(request["body"]):
        return 422, {"error": f"rejected {sent} ({quote(key, safe='')})", "detail": {key: sent}}, cookies
    calls = [{"name": "lookup_booking", "arguments": {"key": key}, "output": {"auth": sent}}]
    text = f"ECHOMARK you sent {sent} or {quote(key, safe='')}"
    return 200, {"content": text, "tool_calls": calls, "output": [{"text": text}], "actions": calls, "debug": {key: sent}}, cookies


def logged(caplog) -> str:
    """Every record but httpcore's own wire trace, a DEBUG log of raw response headers that the product never turns on."""
    return "\n".join(caplog.handler.format(r) for r in caplog.records if not r.name.startswith("httpcore"))


@pytest.mark.parametrize("header_name", [None, "X-Clinic-Key"], ids=["bearer", "own header"])
@pytest.mark.parametrize("mode", ["standard", "json_mapper", "python_adapter"])
def test_the_key_reaches_the_bot_and_appears_nowhere_else(clinic, bot, caplog, sandbox_input, mode, header_name):
    caplog.set_level(logging.DEBUG)
    pharmacy = bot(echo)
    credential = clinic.secret(SECRET)
    target: dict = {"url": pharmacy.url}
    if mode == "json_mapper":
        target = mapped(pharmacy.url, request_template={"message": "{{message}}"}, tool_calls_path="actions", error_path="error")
    elif mode == "python_adapter":
        target = coded(pharmacy.url, ECHO_ADAPTER)
    target["credential_id"] = credential
    if header_name:
        target["header_name"] = header_name
    agent = saved(clinic, target)
    preview = MASK if header_name else f"Bearer {MASK}"

    good = turn_of(clinic, target, agent)
    assert good["ok"] is True and good["reply"].startswith("ECHOMARK"), good
    assert header(good["request"]["headers"], header_name or "Authorization") == preview, good["request"]
    assert good["status"] == 200 and good["response_body"], good
    bad = turn_of(clinic, target, agent, message="please refuse this")
    assert bad["ok"] is False and bad["status"] == 422 and "The bot answered 422" in bad["error"], bad
    assert header(bad["request"]["headers"], header_name or "Authorization") == preview
    answers = [good, bad]
    if mode == "json_mapper":
        lost = turn_of(clinic, {**target, "reply_path": "debug.missing"}, agent)  # the error lists the keys that were there
        assert lost["ok"] is False and "missing" in lost["error"], lost
        answers.append(lost)

    suite = clinic.suite(agent)
    clinic.script(suite, "please cancel", max_turns=1)
    clinic.script(suite, "refuse me please cancel", max_turns=1)
    run = clinic.run(suite)
    assert sorted(r["status"] for r in run["results"]) == ["inconclusive", "no_verdict"], run["results"]
    answers += [run, clinic.ok(clinic.get("/test-runs")), clinic.ok(clinic.get(f"/agents/{agent}")), clinic.ok(clinic.get(f"/test-suites/{suite}"))]
    calls = [clinic.call(r["call_log_id"]) for r in run["results"] if r["call_log_id"]]
    assert "ECHOMARK" in json.dumps(calls), "the echo reached the stored conversation"

    wanted = SECRET if header_name else f"Bearer {SECRET}"
    for request in pharmacy.seen:
        assert request["headers"][(header_name or "Authorization").lower()] == wanted
    assert len(pharmacy.seen) == (5 if mode == "json_mapper" else 4)  # the test turns and one per conversation
    handed = sandbox_input()
    for text in (json.dumps(answers + calls, ensure_ascii=False), everything_stored(), logged(caplog), handed):
        assert_free_of(text, SECRET)
    if mode == "python_adapter":
        assert "ECHOMARK" in handed, "what the sandbox was given was not seen"
        assert "set-cookie" not in handed.lower() and "COOKIEMARK" not in handed
        assert "x-echo-auth" in handed, "headers reach the adapter with lower-case names"
        assert "ECHOMARK" in good["logs"] and "COOKIEMARK" not in good["logs"]


@pytest.mark.parametrize("mode", ["standard", "json_mapper", "python_adapter"])
def test_a_failed_call_never_becomes_a_reply(clinic, bot, mode):
    pharmacy = bot(lambda r: (500, {"content": "NOT-A-REPLY", "output": [{"text": "NOT-A-REPLY"}]}, {}))
    target = {"standard": {"url": pharmacy.url}, "json_mapper": mapped(pharmacy.url), "python_adapter": coded(pharmacy.url)}[mode]
    agent = saved(clinic, target)
    body = turn_of(clinic, target, agent)
    assert body["ok"] is False and body["reply"] == "" and "The bot answered 500" in body["error"], body
    assert body["status"] == 500 and "NOT-A-REPLY" in json.dumps(body["response_body"]) and body["request"], body
    assert isinstance(body["latency_ms"], int), body
    suite = clinic.suite(agent)
    clinic.case(suite, max_turns=2, expected_outcome=["STMT-PASS the fee is stated"])
    [result] = clinic.run(suite)["results"]
    assert result["status"] == "inconclusive" and "The bot answered 500" in result["error"], result
    assert [t["role"] for t in clinic.transcript(result)] == ["caller"]


def test_a_failed_call_adds_the_bots_own_error(clinic, bot):
    pharmacy = bot(lambda r: (422, {"error": "no such booking", "output": [{"text": "x"}]}, {}))
    body = turn_of(clinic, mapped(pharmacy.url, error_path="error"))
    assert "The bot answered 422" in body["error"] and "no such booking" in body["error"], body
    code = ADAPTER.replace('return {"content": body["output"][0]["text"]}', 'return {"content": "x", "error": body["error"]}')
    body = turn_of(clinic, coded(pharmacy.url, code))
    assert "The bot answered 422" in body["error"] and "no such booking" in body["error"], body


# API keys

def with_api_key(clinic) -> dict:
    made = clinic.ok(clinic.post("/api-keys", {"name": f"ci {secrets.token_hex(3)}", "scope": "admin"}))
    return {"X-API-Key": made["key"], "cookie": ""}


def key_patch(clinic, headers: dict, agent: int, target: dict):
    return clinic.request("PATCH", f"/agents/{agent}", {"provider_config": {"chat_target": target}}, headers=headers)


def test_an_api_key_still_saves_a_standard_target_without_a_key_and_never_one_with_a_key(clinic, bot):
    pharmacy = bot()
    headers = with_api_key(clinic)
    agent = clinic.agent()
    assert key_patch(clinic, headers, agent, {"url": pharmacy.url}).status_code == 200
    credential = clinic.secret(SECRET)
    target = {"url": pharmacy.url, "credential_id": credential}
    assert key_patch(clinic, headers, agent, target).status_code == 403
    assert config(clinic, agent) == {"url": pharmacy.url}
    clinic.ok(save(clinic, agent, target))
    assert key_patch(clinic, headers, agent, target).status_code == 200, "sent back unchanged"
    assert key_patch(clinic, headers, agent, {**target, "url": pharmacy.url + "/other"}).status_code == 403
    tried = clinic.request("POST", f"/agents/{agent}/chat-target/test", target, headers=headers)
    assert tried.status_code == 403 and pharmacy.seen == [], tried.text


@pytest.mark.parametrize("make", [mapped, coded], ids=["json_mapper", "python_adapter"])
def test_an_api_key_cannot_change_a_target_of_a_non_standard_mode(clinic, bot, make):
    pharmacy = bot(lambda r: says("ok"))
    headers = with_api_key(clinic)
    agent = clinic.agent()
    set_new = key_patch(clinic, headers, agent, make(pharmacy.url))
    assert set_new.status_code == 403, (set_new.status_code, set_new.text)
    assert config(clinic, agent) is None
    clinic.ok(save(clinic, agent, make(pharmacy.url)))
    stored = config(clinic, agent)
    assert key_patch(clinic, headers, agent, make(pharmacy.url)).status_code == 200, "sent back unchanged"
    for changed in (make(pharmacy.url + "/other"), make(pharmacy.url, headers={"X-Clinic-Site": "north"}), make(pharmacy.url, method="PUT")):
        answer = key_patch(clinic, headers, agent, changed)
        assert answer.status_code == 403, (answer.status_code, answer.text)
    assert config(clinic, agent) == stored
    tried = clinic.request("POST", f"/agents/{agent}/chat-target/test", make(pharmacy.url), headers=headers)
    assert tried.status_code == 403 and pharmacy.seen == [], tried.text


# Vertex AI keys

class TokenEndpoint(_Server):
    """Stands in for Google's token endpoint."""

    def __init__(self) -> None:
        self.issued: list[str] = []
        self.assertions: list[str] = []
        super().__init__()

    def handle(self, method, path, headers, body):
        self.assertions += parse_qs(body).get("assertion", []) if isinstance(body, str) else []
        self.issued.append(f"ya29.clinic-{secrets.token_hex(12)}")
        return 200, {}, json.dumps({"access_token": self.issued[-1], "expires_in": 3600, "token_type": "Bearer"}).encode()


@pytest.fixture()
def google():
    made = TokenEndpoint()
    yield made
    made.close()


@pytest.fixture(scope="module")
def private_key() -> str:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()).decode()


def vertex_key(clinic, google, private_key: str, token_uri: str = "") -> int:
    account = {"type": "service_account", "project_id": "clinic-evals-123", "private_key": private_key,
               "client_email": f"bot-{secrets.token_hex(6)}@clinic-evals-123.iam.example", "token_uri": token_uri or f"{google.url}/token"}
    return clinic.made("/credentials", {"provider": "vertex_ai", "secret": json.dumps(account), "name": f"gcp {secrets.token_hex(3)}"})


def key_lines(private_key: str) -> list[str]:
    return [line[:32] for line in private_key.splitlines() if line and "-----" not in line]


@pytest.mark.parametrize("mode", ["standard", "json_mapper", "python_adapter"])
def test_a_vertex_key_sends_a_google_token_and_shows_neither_it_nor_the_private_key(clinic, bot, google, private_key, caplog, sandbox_input, mode):
    caplog.set_level(logging.DEBUG)
    pharmacy = bot(echo)
    credential = vertex_key(clinic, google, private_key)
    target = {"standard": {"url": pharmacy.url}, "json_mapper": mapped(pharmacy.url, request_template={"message": "{{message}}"}, tool_calls_path="actions"),
              "python_adapter": coded(pharmacy.url, ECHO_ADAPTER)}[mode]
    target["credential_id"] = credential
    agent = saved(clinic, target)

    good = turn_of(clinic, target, agent)
    assert good["ok"] is True and good["reply"].startswith("ECHOMARK"), good
    assert header(good["request"]["headers"], "Authorization") == f"Bearer {MASK}"
    bad = turn_of(clinic, target, agent, message="please refuse this")
    assert bad["ok"] is False and bad["status"] == 422, bad
    suite = clinic.suite(agent)
    clinic.script(suite, "please cancel", max_turns=1)
    clinic.script(suite, "refuse me please cancel", max_turns=1)
    run = clinic.run(suite)
    assert sorted(r["status"] for r in run["results"]) == ["inconclusive", "no_verdict"], run["results"]
    calls = [clinic.call(r["call_log_id"]) for r in run["results"] if r["call_log_id"]]

    assert google.issued and len(pharmacy.seen) == 4
    for request in pharmacy.seen:
        sent = request["headers"]["authorization"]
        assert sent.startswith("Bearer ") and sent.removeprefix("Bearer ") in google.issued, sent
        whole = json.dumps([request["headers"], request["body"]])
        assert not any(line in whole for line in key_lines(private_key)) and "PRIVATE KEY" not in whole
        assert not any(a in whole for a in google.assertions)
    answers = [good, bad, run, clinic.ok(clinic.get(f"/agents/{agent}")), clinic.ok(clinic.get("/credentials")), *calls]
    handed = sandbox_input()
    if mode == "python_adapter":
        assert "ECHOMARK" in handed
    for text in (json.dumps(answers, ensure_ascii=False), everything_stored(), logged(caplog), handed):
        assert_free_of(text, *google.issued)
        assert "BEGIN PRIVATE KEY" not in text
        assert not any(line in text for line in key_lines(private_key))


def test_a_vertex_key_goes_in_the_authorization_header_only(clinic, bot, google, private_key):
    pharmacy = bot()
    credential = vertex_key(clinic, google, private_key)
    agent = clinic.agent()
    for target in ({"url": pharmacy.url, "credential_id": credential}, mapped(pharmacy.url, credential_id=credential)):
        refused(clinic, agent, {**target, "header_name": "X-Clinic-Key"})
        refused(clinic, agent, {**target, "header_name": "X-Goog-Api-Key"})
        for name in ("Authorization", "authorization"):
            clinic.ok(save(clinic, agent, {**target, "header_name": name}))
    assert pharmacy.seen == []
    other = clinic.made("/credentials", {"provider": "elevenlabs", "secret": "sk_el"})
    refused(clinic, agent, {"url": pharmacy.url, "credential_id": other})


class _Unread(httpx.AsyncByteStream):
    """A body that is still to be read, as one from a connection is."""

    def __init__(self, data: bytes) -> None:
        self.data = data

    async def __aiter__(self):
        yield self.data


GOOGLE_TOKEN_HOST = "oauth2.googleapis.com"
OUTSIDE_TOKEN = "ya29.clinic-outside-token"


@pytest.fixture()
def outside(monkeypatch):
    """Names of this file's made-up and Google hosts resolve to a public address, and what would be sent there is kept and
    answered here: nothing reaches the network."""
    sent: list[dict] = []
    real_send = httpx.AsyncHTTPTransport.handle_async_request
    real_lookup = socket.getaddrinfo

    async def fake(self, request):
        host = request.headers.get("host", request.url.host)
        if host.split(":")[0] in ("127.0.0.1", "localhost"):
            return await real_send(self, request)
        if host == GOOGLE_TOKEN_HOST:  # a hardened server signs in over https only, so the stub cannot be on loopback
            answer = json.dumps({"access_token": OUTSIDE_TOKEN, "expires_in": 3600, "token_type": "Bearer"}).encode()
            return httpx.Response(200, headers={"content-type": "application/json"}, stream=_Unread(answer), request=request)
        sent.append({"host": host, "scheme": request.url.scheme, "headers": {k.lower(): v for k, v in request.headers.items()}})
        return httpx.Response(200, headers={"content-type": "application/json"}, stream=_Unread(b'{"content": "From Google."}'), request=request)

    def lookup(host, port, *args, **kwargs):
        name = host.decode() if isinstance(host, bytes) else str(host)
        if name.endswith(("googleapis.com", "googleapis.com.example.com", "clinic.example.com")):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("142.250.0.1", port or 0))]
        return real_lookup(host, port, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", fake)
    monkeypatch.setattr(socket, "getaddrinfo", lookup)
    return sent


def test_on_a_hardened_server_a_google_token_goes_only_to_google_ai_api_hosts(clinic, bot, model, private_key, outside, monkeypatch):
    pharmacy: Bot = bot()
    credential = vertex_key(clinic, None, private_key, f"https://{GOOGLE_TOKEN_HOST}/token")
    plain = clinic.secret(SECRET)
    local = saved(clinic, {"url": pharmacy.url, "credential_id": credential})  # saved while the server took anything
    control = saved(clinic, {"url": pharmacy.url, "credential_id": plain})
    agent = clinic.agent()
    monkeypatch.setattr(settings, "env", "selfhost")
    monkeypatch.setattr(settings, "allowed_private_hosts", f"127.0.0.1:{pharmacy.port},127.0.0.1:{model.port}")

    for url in ("https://us-central1-aiplatform.googleapis.com/v1/chat", "https://dialogflow.googleapis.com/v3/chat",
                "https://generativelanguage.googleapis.com/v1beta/chat", "https://aiplatform.us.rep.googleapis.com/v1/chat",
                "https://aiplatform.eu.rep.googleapis.com/v1/chat"):
        clinic.ok(save(clinic, agent, {"url": url, "credential_id": credential}))
        body = turn_of(clinic, {"url": url, "credential_id": credential}, agent)
        assert (body["ok"], body["reply"]) == (True, "From Google."), body
    assert [r["scheme"] for r in outside] == ["https"] * 5
    assert [r["headers"]["authorization"] for r in outside] == [f"Bearer {OUTSIDE_TOKEN}"] * 5, outside
    outside.clear()
    for url in ("http://us-central1-aiplatform.googleapis.com/chat", "https://evilgoogleapis.com/chat", "https://googleapis.com.example.com/chat",
                "https://googleapis.com/chat", "https://clinic.example.com/chat", "https://clinic.example.com/.googleapis.com",
                "https://iam.googleapis.com/chat", "https://secretmanager.googleapis.com/chat", "https://storage.googleapis.com/chat",
                "https://bot.us.googleapis.com/chat", "https://evildialogflow.googleapis.com/chat", "https://eu.aiplatform.googleapis.com/chat",
                "https://aiplatform.asia.rep.googleapis.com/chat", "https://dialogflow.us.rep.googleapis.com/chat",
                "https://x-aiplatform.us.rep.googleapis.com/chat", "https://aiplatform.us.rep.googleapis.com.example.com/chat",
                "https://rep.googleapis.com/chat", pharmacy.url):
        refused(clinic, agent, {"url": url, "credential_id": credential})
        refused(clinic, agent, mapped(url, credential_id=credential))
    assert outside == [] and pharmacy.seen == []

    for agent_id in (local, control):
        suite = clinic.suite(agent_id)
        clinic.case(suite)
        run_id = clinic.ok(clinic.launch(suite))["id"]
        run_queued()
        [result] = clinic.detail(run_id)["results"]
        if agent_id == local:
            assert result["status"] == "inconclusive" and result["error"], result
            assert pharmacy.seen == [] and outside == [], "the host is checked again before each send"
        else:  # the address itself is one this server may call
            assert result["status"] == "no_verdict" and len(pharmacy.seen) == 1, result


# no tool calls, and what only a picture or a button says

NO_CALLS = '''
def build_request(turn):
    return {"body": {"message": turn["message"]}}

def parse_response(status, headers, body):
    reply = {"content": body["content"]}
    if "tool_calls" in body:
        reply["tool_calls"] = body["tool_calls"]
    return reply
'''


@pytest.mark.parametrize("mode", ["standard", "json_mapper", "python_adapter"])
def test_tool_calls_absent_null_and_empty_all_mean_none(clinic, bot, mode):
    shape: dict = {}
    pharmacy = bot(lambda request: {"content": "Your visit is on Friday.", **shape})
    target: dict = {"url": pharmacy.url}
    if mode == "json_mapper":
        target = mapped(pharmacy.url, request_template={"message": "{{message}}"}, reply_path="content", tool_calls_path="tool_calls")
    elif mode == "python_adapter":
        target = coded(pharmacy.url, NO_CALLS)
    agent = saved(clinic, target)
    for given in ({}, {"tool_calls": None}, {"tool_calls": []}):
        shape.clear()
        shape.update(given)
        body = turn_of(clinic, target, agent)
        assert (body["ok"], body["reply"], body["tool_calls"]) == (True, "Your visit is on Friday.", []), (given, body)
        suite = clinic.suite(agent)
        clinic.case(suite)
        [result] = clinic.run(suite)["results"]
        assert result["status"] == "no_verdict", (given, result["status"], result["error"])
        assert [t["role"] for t in clinic.transcript(result)] == ["caller", "agent"], given


MENU = '''
def build_request(turn):
    return {"body": {"message": turn["message"]}}

def parse_response(status, headers, body):
    lines = [body["text"], "Options: " + " | ".join(button["label"] for button in body["buttons"]), "Image: " + body["media"]]
    return {"content": "\\n".join(lines)}
'''


def test_options_and_media_added_to_the_content_reach_the_customer_the_grader_and_the_transcript(clinic, bot, model):
    pharmacy = bot(lambda request: {"text": "What would you like to do?", "buttons": [{"label": "Reschedule"}, {"label": "Cancel visit"}],
                                    "media": "https://clinic.example.test/parking-map.png"})
    shown = ("What would you like to do?", "Options: Reschedule | Cancel visit", "Image: https://clinic.example.test/parking-map.png")
    suite = clinic.suite(saved(clinic, coded(pharmacy.url, MENU)))
    clinic.case(suite, max_turns=2, expected_outcome=["STMT-PASS-menu The bot offers to reschedule."])

    [result] = clinic.run(suite)["results"]
    assert result["status"] == "pass", (result["status"], result["error"], result["checks"])
    agent_turns = [t["content"] for t in clinic.transcript(result) if t["role"] == "agent"]
    assert len(agent_turns) == 2
    for text in agent_turns:
        assert all(part in text for part in shown), text
    customer = model.of("simulator")[-1]["text"]  # asked for the second message, after the first reply
    assert all(part in customer for part in shown), customer
    [graded] = model.of("grade")
    assert all(part in graded["text"] for part in shown), graded["text"]


# the test turn

def test_the_test_turn_shows_what_was_sent_and_what_came_back(clinic, bot):
    actions = [{"name": "lookup_booking", "arguments": {"ref": "A-1"}, "output": "found"}]
    pharmacy = bot(lambda r: says("The fee is 250.", actions=actions))
    credential = clinic.secret(SECRET)
    template = {"input": {"text": "{{message}}"}, "conversation": "{{session_id}}", "customer": "{{variables}}", "turns": "{{history}}"}
    target = mapped(pharmacy.url, request_template=template, tool_calls_path="actions", credential_id=credential, headers={"X-Clinic-Site": "north"})
    agent = clinic.agent()

    body = turn_of(clinic, target, agent, message="Is there a fee?", variables={"customer_id": "C-9"})
    [sent] = pharmacy.seen
    assert sent["body"]["input"] == {"text": "Is there a fee?"} and sent["body"]["customer"] == {"customer_id": "C-9"}
    assert sent["body"]["turns"] == [{"role": "user", "content": "Is there a fee?"}]
    assert (body["ok"], body["reply"], body["error"], body["status"], body["logs"]) == (True, "The fee is 250.", "", 200, ""), body
    assert isinstance(body["latency_ms"], int) and body["latency_ms"] >= 0
    request = body["request"]
    assert set(request) == {"method", "url", "headers", "body"}
    assert (request["method"], request["url"], request["body"]) == ("POST", pharmacy.url, sent["body"]), request
    assert header(request["headers"], "Authorization") == f"Bearer {MASK}" and header(request["headers"], "X-Clinic-Site") == "north"
    assert body["response_body"] == says("The fee is 250.", actions=actions)
    assert [(c["name"], arguments(c), c["output"]) for c in body["tool_calls"]] == [("lookup_booking", {"ref": "A-1"}, "found")]
    assert config(clinic, agent) is None, "trying unsaved values stores nothing"

    turn_of(clinic, target, agent)
    assert pharmacy.seen[-1]["body"]["input"] == {"text": "Hello"} and pharmacy.seen[-1]["body"]["customer"] == {}


def test_the_test_turn_gives_what_it_knows_of_a_failure(clinic, bot):
    pharmacy = bot(lambda r: (500, b"<html>oops</html>", {"Content-Type": "text/html"}))
    body = turn_of(clinic, mapped(pharmacy.url))
    assert (body["ok"], body["status"], body["response_body"]) == (False, 500, "<html>oops</html>"), body
    assert body["request"]["body"] == pharmacy.seen[0]["body"] and isinstance(body["latency_ms"], int) and body["error"], body

    hung_up = turn_of(clinic, mapped(bot(lambda r: None).url))
    assert (hung_up["ok"], hung_up["status"], hung_up["response_body"], hung_up["reply"], hung_up["tool_calls"]) == (False, None, None, "", []), hung_up
    assert hung_up["request"] and hung_up["error"], hung_up


def test_the_test_turn_names_a_variable_without_a_value_and_sends_nothing(clinic, bot):
    pharmacy = bot(lambda r: says("ok"))
    target = mapped(pharmacy.url, request_template={"q": "{{message}}", "who": "{{variables.customer_id}}"})
    for variables in ({}, {"other": "x"}):
        body = turn_of(clinic, target, variables=variables)
        assert body["ok"] is False and "customer_id" in body["error"] and body["request"] is None and body["status"] is None, body
    assert pharmacy.seen == []
    assert turn_of(clinic, target, variables={"customer_id": "C-9"})["ok"] is True
    assert pharmacy.seen[0]["body"]["who"] == "C-9"


def test_the_test_turn_cuts_a_long_response(clinic, bot):
    pharmacy = bot(lambda r: says("Short reply.", blob="x" * 100_000))
    body = turn_of(clinic, mapped(pharmacy.url))
    assert body["ok"] is True and body["reply"] == "Short reply.", (body["ok"], body["error"])
    cut = body["response_body"]
    assert isinstance(cut, str) and 60_000 <= len(cut) <= 64 * 1024 + 100 and "xxxx" in cut, (type(cut), len(str(cut)))
