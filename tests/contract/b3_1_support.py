# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Cases both B3-1 contract files run: the `call` helper of docs/architecture/bucket3-contract.md §3.3, field by field.

The live container (test_b3_1_sandbox_contract.py) and the developer's local path (test_b3_1_app_contract.py, §3.4
"speaks the same protocol") must answer them alike."""
from __future__ import annotations

import re
from typing import Any

from app.eval.context import build_data

TRANSCRIPT: list[dict[str, Any]] = [
    {"role": "system", "content": "You are a bank agent. Never promise a refund."},
    {"role": "agent", "content": "Hello, thanks for calling.", "start_time": 0, "end_time": 2.5},
    {"role": "caller", "content": "I want a REFUND for the double charge.", "start_time": 3, "end_time": 6},
    {"role": "tool_call", "content": "", "start_time": 65.4, "data": {"id": "t1", "name": "lookup_charge", "arguments": {"month": "May"}}},
    {"role": "tool_result", "content": "", "start_time": 66, "data": {"id": "t1", "name": "lookup_charge", "result": {"charges": 2}}},
    {"role": "tool_call", "content": "", "start_time": 67, "data": {"id": "t2", "name": "issue_refund", "arguments": {"amount": 500}}},
    {"role": "tool_result", "content": "", "start_time": 68, "data": {"id": "t2", "name": "issue_refund", "result": "gateway timeout", "is_error": True}},
    {"role": "tool_call", "content": "", "start_time": 69, "data": {"id": "t3", "name": "lookup_charge", "arguments": {"month": "June"}}},
    {"role": "human_agent", "content": "This is Priya, I have raised the refund.", "start_time": 3725, "end_time": 3730},
    {"role": "agent", "content": "Anything else?"},
]
EARLIER = {"value": True, "passed": True, "status": "ok", "explanation": "greeted the caller"}


def call_data(mode: str = "voice") -> dict[str, Any]:
    data = build_data(source="production", mode=mode, transcript=TRANSCRIPT, duration_s=3731.5, ended_reason="caller_hangup",
                      metadata={"plan": "gold"}, dynamic_variables={"name": "Asha"})
    data["agent_prompt"] = "You are the refunds agent."
    data["metrics"] = {"greeting": dict(EARLIER)}
    return data


# The contract names the fields, not whether an entry is a dict or an object: `g` takes either.
PROBE = '''
def g(x, key):
    return x[key] if hasattr(x, "keys") else getattr(x, key)

def plain(x):
    if hasattr(x, "keys"):
        return {k: plain(x[k]) for k in x.keys()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return x

def turn(t):
    return {k: plain(g(t, k)) for k in ("index", "role", "text", "start", "end")}

def tool(c):
    return {k: plain(g(c, k)) for k in ("name", "arguments", "result", "is_error", "start")}

earlier = call.metric("greeting")
_result = {
    "turns": [turn(t) for t in call.turns],
    "agent_turns": [turn(t) for t in call.agent_turns],
    "customer_turns": [turn(t) for t in call.customer_turns],
    "tool_calls": [tool(c) for c in call.tool_calls],
    "lookups": [tool(c) for c in call.tools("lookup_charge")],
    "no_such_tool": [tool(c) for c in call.tools("no_such_tool")],
    "find": [g(t, "index") for t in call.find(r"ref[a-z]+d")],
    "find_upper": [g(t, "index") for t in call.find("REFUND")],
    "find_customer": [g(t, "index") for t in call.find("refund", role="customer")],
    "find_human": [g(t, "index") for t in call.find("refund", role="human_agent")],
    "find_agent": [g(t, "index") for t in call.find("refund", role="agent")],
    "find_nothing": list(call.find("zebra")),
    "duration": call.duration,
    "end_reason": call.end_reason,
    "channel": call.channel,
    "metadata": plain(call.metadata),
    "variables": plain(call.variables),
    "agent_prompt": call.agent_prompt,
    "metric": {k: g(earlier, k) for k in ("value", "passed", "status", "explanation")},
    "no_such_metric": call.metric("no_such_metric"),
    "raw_roles": [e["role"] for e in data["transcript_json"]],
}
_evidence = [call.quote(t) for t in call.turns]
'''


def _turn(index: int, role: str, start: float | None, end: float | None) -> dict[str, Any]:
    return {"index": index, "role": role, "text": TRANSCRIPT[index]["content"], "start": start, "end": end}


def check_call(out: dict[str, Any], channel: str = "voice") -> None:
    """`out` is the RuleResult of PROBE over call_data(mode=channel)."""
    assert "error" not in out, out
    got = out["result"]
    turns = [_turn(1, "agent", 0, 2.5), _turn(2, "customer", 3, 6), _turn(8, "human_agent", 3725, 3730), _turn(9, "agent", None, None)]
    assert got["turns"] == turns  # speech only, in order; index is the place in transcript_json
    assert got["agent_turns"] == [turns[0], turns[3]]
    assert got["customer_turns"] == [turns[1]]
    may = {"name": "lookup_charge", "arguments": {"month": "May"}, "result": {"charges": 2}, "is_error": False, "start": 65.4}
    refund = {"name": "issue_refund", "arguments": {"amount": 500}, "result": "gateway timeout", "is_error": True, "start": 67}
    june = {"name": "lookup_charge", "arguments": {"month": "June"}, "result": None, "is_error": False, "start": 69}
    assert got["tool_calls"] == [may, refund, june]
    assert got["lookups"] == [may, june]
    assert got["no_such_tool"] == []
    assert got["find"] == got["find_upper"] == [2, 8]  # ignoring case, speech only (not the system prompt)
    assert (got["find_customer"], got["find_human"], got["find_agent"], got["find_nothing"]) == ([2], [8], [], [])
    assert (got["duration"], got["end_reason"], got["channel"]) == (3731.5, "caller_hangup", channel)
    assert got["metadata"] == {"plan": "gold"} and got["variables"] == {"name": "Asha"}
    assert got["agent_prompt"] == "You are the refunds agent."
    assert got["metric"] == EARLIER
    assert got["no_such_metric"] is None
    assert got["raw_roles"] == [e["role"] for e in TRANSCRIPT]  # `data` is unchanged
    quotes = out["evidence"]
    assert quotes[:3] == [{"timestamp": "00:00", "quote": TRANSCRIPT[1]["content"]},
                          {"timestamp": "00:03", "quote": TRANSCRIPT[2]["content"]},
                          {"timestamp": "62:05", "quote": TRANSCRIPT[8]["content"]}]
    assert quotes[3]["quote"] == TRANSCRIPT[9]["content"] and re.fullmatch(r"\d\d:\d\d", quotes[3]["timestamp"])
    assert set(quotes[3]) == {"timestamp", "quote"}


READ_ONLY_ATTEMPTS = {
    "duration": "call.duration = 1\n_result = 1",
    "turns": "call.turns = []\n_result = 1",
    "channel": "del call.channel\n_result = 1",
}
