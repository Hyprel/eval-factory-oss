# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Vapi API client and normalisation of Vapi call objects into our transcript format."""
from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any, Optional, TypedDict

from ..config import settings
from ..providers.llm import http
from ..transcript import tool_call, tool_result
from . import platform_errors

BASE = "https://api.vapi.ai"


def base() -> str:
    """The API base address: BASE, or VAPI_API_BASE outside production (a test stub)."""
    return settings.provider_base("vapi", BASE)


class VapiError(RuntimeError):
    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


NO_ASSISTANT = "Vapi has no assistant with this ID. Check the Vapi assistant ID on the agent's page."
NO_CALL = "Vapi has no call with this ID."
KEY_HINT = " (use the private key from the Vapi dashboard)"


class VapiClient:
    def __init__(self, api_key: str):
        self._headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    async def _req(self, method: str, path: str, missing: Optional[str] = None, **kw: Any) -> Any:
        """`missing` is what a 404 means here. The raw error body goes to the server log only."""
        resp = await http().request(method, base() + path, headers=self._headers, **kw)
        if resp.status_code >= 400:
            platform_errors.logged("Vapi", method, path, resp.status_code, resp.text)
            raise VapiError(platform_errors.message("Vapi", resp.status_code, missing=missing, key_hint=KEY_HINT), resp.status_code)
        return resp.json() if resp.content else None

    async def list_assistants(self, limit: int = 100) -> list[dict[str, Any]]:
        return await self._req("GET", "/assistant", params={"limit": limit})

    async def get_assistant(self, assistant_id: str) -> dict[str, Any]:
        return await self._req("GET", f"/assistant/{assistant_id}", missing=NO_ASSISTANT)

    async def set_system_prompt(self, assistant_id: str, prompt: str) -> dict[str, Any]:
        """Replace the assistant's system message, keeping the rest of its model config."""
        model = dict((await self.get_assistant(assistant_id)).get("model") or {})
        rest = [m for m in model.get("messages") or [] if m.get("role") != "system"]
        model["messages"] = [{"role": "system", "content": prompt}, *rest]
        model.pop("systemPrompt", None)
        return await self._req("PATCH", f"/assistant/{assistant_id}", missing=NO_ASSISTANT, json={"model": model})

    async def get_call(self, call_id: str) -> dict[str, Any]:
        return await self._req("GET", f"/call/{call_id}", missing=NO_CALL)

    async def list_calls(self, assistant_id: Optional[str] = None, created_after: Optional[datetime] = None, limit: int = 50) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"limit": limit}
        if assistant_id:
            params["assistantId"] = assistant_id
        if created_after:
            params["createdAtGt"] = created_after.isoformat().replace("+00:00", "Z")
        return await self._req("GET", "/call", missing=NO_ASSISTANT if assistant_id else None, params=params)


class AssistantTool(TypedDict):
    name: Optional[str]
    description: str


class AssistantSummary(TypedDict):
    id: Optional[str]
    name: str
    first_message: str
    first_message_mode: str
    system_prompt: str
    model: str
    voice: str
    transcriber: str
    tools: list[AssistantTool]
    updated_at: Optional[str]


def assistant_summary(a: dict[str, Any]) -> AssistantSummary:
    """The parts of a Vapi assistant we use to describe an agent."""
    model = a.get("model") or {}
    system = ""
    for m in model.get("messages") or []:
        if m.get("role") == "system":
            system = m.get("content") or ""
            break
    system = system or model.get("systemPrompt") or ""
    tools = []
    for t in model.get("tools") or []:
        fn = t.get("function") or {}
        tools.append({"name": fn.get("name") or t.get("type"), "description": fn.get("description", "")})
    return {
        "id": a.get("id"),
        "name": a.get("name") or "Untitled assistant",
        "first_message": a.get("firstMessage") or "",
        "first_message_mode": a.get("firstMessageMode") or "assistant-speaks-first",
        "system_prompt": system,
        "model": f"{model.get('provider', '')}/{model.get('model', '')}".strip("/"),
        "voice": (a.get("voice") or {}).get("provider", ""),
        "transcriber": (a.get("transcriber") or {}).get("provider", ""),
        "tools": tools,
        "updated_at": a.get("updatedAt"),
    }


def messages_to_transcript(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Vapi `artifact.messages` -> [{role, content, start_time, end_time, data?}]."""
    out = []
    for m in messages or []:
        role = m.get("role")
        start = float(m.get("secondsFromStart") or 0.0)
        dur = float(m.get("duration") or 0.0) / 1000.0
        if role in ("bot", "assistant") and (m.get("message") or m.get("content")):
            out.append({"role": "agent", "content": m.get("message") or m.get("content"), "start_time": start, "end_time": start + dur})
        elif role == "user" and (m.get("message") or m.get("content")):
            out.append({"role": "caller", "content": m.get("message") or m.get("content"), "start_time": start, "end_time": start + dur})
        elif role in ("tool_calls", "tool-calls"):
            for tc in m.get("toolCalls") or m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                out.append(tool_call(fn.get("name", "tool"), fn.get("arguments"), tc.get("id"), start))
        elif role in ("tool_call_result", "tool-call-result", "tool"):
            result = m.get("result") if m.get("result") is not None else m.get("content")
            out.append(tool_result(result, m.get("toolCallId") or m.get("tool_call_id"), start, m.get("name")))
    return out


class AgentSnapshot(TypedDict, total=False):
    system_prompt: str  # the call's system message, as Vapi reported it
    model: str  # provider/model
    assistant_version: str
    tools: list[dict[str, Any]]  # name, description and parameters


def agent_snapshot(call: Mapping[str, Any]) -> Optional[AgentSnapshot]:
    """What the assistant was during this call, from the parts of the report that say so. Named fields only: the
    report's assistant and overrides also hold server addresses and headers, which can carry keys.

    A saved assistant's report has its prompt and version but not its tools; only an assistant sent with the call
    (`call.assistant`) lists them. A key that is missing was not reported: no tools reported is not "no tools"."""
    out: AgentSnapshot = {}
    messages = (call.get("artifact") or {}).get("messages") or call.get("messages") or []
    prompt = next((m.get("message") or m.get("content") for m in messages if m.get("role") == "system"), None)
    model = (call.get("assistant") or {}).get("model") or {}
    if isinstance(prompt, str) and prompt.strip():
        out["system_prompt"] = prompt
    if model.get("model"):
        out["model"] = f"{model.get('provider') or ''}/{model['model']}".strip("/")
    if call.get("assistantVersion"):
        out["assistant_version"] = str(call["assistantVersion"])
    tools = [t.get("function") or {} for t in model.get("tools") or []]
    if named := [{k: f[k] for k in ("name", "description", "parameters") if f.get(k)} for f in tools if f.get("name")]:
        out["tools"] = named
    return out or None


def call_to_record(call: Mapping[str, Any]) -> dict[str, Any]:
    """Vapi call object -> CallLog fields."""
    art = call.get("artifact") or {}
    messages = art.get("messages") or call.get("messages") or []
    transcript = messages_to_transcript(messages)
    started, ended = _ts(call.get("startedAt")), _ts(call.get("endedAt"))
    duration = (ended - started).total_seconds() if started and ended else (transcript[-1]["end_time"] if transcript else 0.0)
    perf = art.get("performanceMetrics") or {}
    latency = {}
    turns = [t.get("turnLatency") for t in perf.get("turnLatencies") or [] if t.get("turnLatency") is not None]
    if turns:
        latency = {"source": "vapi", "turn_ms": turns, "avg_ms": sum(turns) / len(turns), "max_ms": max(turns)}
        for key in ("modelLatencyAverage", "voiceLatencyAverage", "transcriberLatencyAverage", "endpointingLatencyAverage"):
            if perf.get(key) is not None:
                latency[key] = perf[key]
    return {
        "external_id": call.get("id") or "",
        "transcript": transcript,
        "duration_s": max(0.0, float(duration or 0.0)),
        "ended_reason": call.get("endedReason") or "",
        "recording_url": art.get("stereoRecordingUrl") or art.get("recordingUrl") or call.get("stereoRecordingUrl") or call.get("recordingUrl") or "",
        "customer_number": ((call.get("customer") or {}).get("number")) or "",
        "call_started_at": started,
        "latency": latency,
        "metadata": {
            "type": call.get("type"),
            "status": call.get("status"),
            "cost": call.get("cost"),
            "assistant_id": call.get("assistantId"),
            "summary": (call.get("analysis") or {}).get("summary"),
        },
        "dynamic_variables": ((call.get("assistantOverrides") or {}).get("variableValues")) or {},
        "agent_snapshot": agent_snapshot(call),
    }


def _ts(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
