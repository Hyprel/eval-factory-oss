"""The agent's tools during a text replay, answered from the conversation being replayed.

Replay re-runs a failed conversation on a candidate prompt. Without its tools the agent either writes tool calls out
as text or says it cannot help, and neither tests the fix. So the tools the original conversation used are offered
again, with their argument types taken from that conversation, and answered like this:

  - the same tool with the same arguments as before (case and spacing aside): the recorded result, no model call;
  - anything else: the same model stands in for the system, using only facts in the recorded results. When the data
    is not there it answers `not_available`; it never makes up accounts, amounts, dates or people.
"""
from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any, TypedDict

from .eval.context import tool_calls
from .providers.llm import LLMConfig, chat_json

if TYPE_CHECKING:
    from .models import TranscriptTurn

_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")  # what both OpenAI and Anthropic accept as a tool name
_TYPES = {str: "string", bool: "boolean", int: "number", float: "number", list: "array", dict: "object"}
NOT_AVAILABLE = {"error": "not_available"}
STAND_IN_SYSTEM = (
    "You stand in for a business system's tool while a recorded phone call is replayed. Below are the tool calls from "
    "the real call and what the system returned. Return what the system would return for the new call, as JSON "
    '{"result": ...} in the same shape as the recorded results. Use only facts in the recorded results, or what they '
    "directly imply (the same record looked up another way, a subset, a count). If the answer needs data the records "
    f'do not hold, return {{"result": {json.dumps(NOT_AVAILABLE)}}}. Never invent accounts, amounts, dates or people.'
)


class RecordedCall(TypedDict):
    """A tool call of the replayed conversation, with what it returned."""

    name: str
    arguments: dict[str, Any]
    result: Any  # whatever the tool returned: arbitrary JSON


def _args(value: Any) -> dict[str, Any]:
    """Tool arguments as a dict; a bare string becomes {"input": ...}."""
    if isinstance(value, dict):
        return value
    return {"input": value} if value not in (None, "") else {}


def _key(name: str, args: Any) -> str:
    """Name and arguments, compared without case or surrounding spaces."""
    def norm(v: Any) -> Any:
        if isinstance(v, str):
            return v.strip().lower()
        if isinstance(v, dict):
            return {str(k).lower(): norm(x) for k, x in v.items()}
        if isinstance(v, list):
            return [norm(x) for x in v]
        return v
    return name + json.dumps(norm(_args(args)), sort_keys=True, default=str)


def recorded(transcript: list[TranscriptTurn]) -> list[RecordedCall]:
    """The tool calls of a conversation that a replay can offer: {name, arguments, result}."""
    return [{"name": c["name"], "arguments": _args(c["arguments"]), "result": c["result"]} for c in tool_calls(transcript) if _NAME.match(str(c.get("name") or ""))]


def schemas(calls: list[RecordedCall]) -> list[dict[str, Any]]:
    """One tool per name, its parameters typed from the arguments it was called with."""
    tools: dict[str, dict] = {}
    for c in calls:
        props = tools.setdefault(c["name"], {"name": c["name"], "description": f"The agent's {c['name']} tool.", "parameters": {"type": "object", "properties": {}}})["parameters"]["properties"]
        for k, v in c["arguments"].items():
            props.setdefault(k, {"type": _TYPES.get(type(v), "string")})
    return list(tools.values())


async def answer(llm: LLMConfig, calls: list[RecordedCall], name: str, arguments: Any) -> Any:
    """The result for one tool call in a replay: recorded when it matches, otherwise from the stand-in."""
    wanted = _key(name, arguments)
    hit = next((c for c in calls if _key(c["name"], c["arguments"]) == wanted), None)
    if hit is not None:
        return hit["result"]
    record = "\n".join(f"- {c['name']}({json.dumps(c['arguments'], default=str)}) returned {json.dumps(c['result'], default=str)[:2000]}" for c in calls)
    ask = f"Recorded calls:\n{record}\n\nNew call: {name}({json.dumps(_args(arguments), default=str)})"
    try:
        out = await chat_json(llm, [{"role": "system", "content": STAND_IN_SYSTEM}, {"role": "user", "content": ask}], max_tokens=1500, name="replay: tool stand-in", data_class="masked")
    except Exception:  # noqa: BLE001 - a stand-in that fails is a system without the data
        return NOT_AVAILABLE
    return out.get("result", NOT_AVAILABLE)
