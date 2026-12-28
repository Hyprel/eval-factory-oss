# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The simulated caller's answers to an agent's client tools."""
import json

import pytest
from app import voicesim


class Socket:
    close_code = 1000

    def __init__(self, *messages: dict):
        self.messages, self.sent = messages, []

    async def __aiter__(self):
        for message in self.messages:
            yield json.dumps(message)

    async def send(self, raw: str):
        self.sent.append(json.loads(raw))


CALL = {"type": "client_tool_call", "client_tool_call": {"tool_name": "lookup", "tool_call_id": "t1", "parameters": {"id": 7}}}


async def answered(handler) -> tuple[dict, list]:
    socket = Socket(CALL)
    line = voicesim._Line(socket, lambda _m: None, handler)
    await line.read()
    (reply,) = socket.sent
    return reply, line.tool_attempts


async def test_a_tool_nobody_configured_is_answered_with_an_error_and_recorded():
    reply, attempts = await answered(None)
    assert reply["tool_call_id"] == "t1" and reply["is_error"] is True and "not configured" in reply["result"]
    assert attempts == [{"name": "lookup", "parameters": {"id": 7}, "result": reply["result"], "is_error": True}]


async def later(name: str, parameters: dict) -> tuple[str, bool]:
    return f"{name} {parameters['id']}", False


@pytest.mark.parametrize("handler", [later, lambda name, parameters: (f"{name} {parameters['id']}", False)])
async def test_a_configured_handler_answers(handler):
    reply, _ = await answered(handler)
    assert (reply["result"], reply["is_error"]) == ("lookup 7", False)


async def test_a_handler_that_raises_fails_the_tool_and_not_the_call():
    def broken(_name, _parameters):
        raise KeyError("id")

    reply, _ = await answered(broken)
    assert reply["is_error"] is True and "KeyError" in reply["result"]


async def test_an_exception_message_is_neither_sent_nor_recorded():
    def leaky(_name, _parameters):
        raise RuntimeError("GET https://x.test/?api_key=k123 Bearer SECRET")

    reply, attempts = await answered(leaky)
    assert reply["is_error"] is True and reply["result"].endswith("RuntimeError")
    assert not any(secret in json.dumps([reply, attempts]) for secret in ("SECRET", "k123", "x.test"))


@pytest.mark.parametrize("returned", ["ok", None, ("ok",), ("ok", False, 1), ["ok", False], (object(), False), ("ok", "no")])
async def test_a_handler_returning_the_wrong_shape_fails_the_tool(returned):
    reply, attempts = await answered(lambda _name, _parameters: returned)
    assert reply["is_error"] is True and "invalid result" in reply["result"]
    assert attempts[0]["result"] == reply["result"]
