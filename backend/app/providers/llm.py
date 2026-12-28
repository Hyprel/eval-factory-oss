# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""LLM access on the user's own keys, on the `anthropic` and `openai` SDKs.

Anthropic keys speak the Messages API; every other provider speaks Chat Completions. This module owns what differs
between them: structured output, tools, token limits, the parameters a model refuses, prompt-cache marks, usage,
retries, and which failure means "too long". `mock` is a deterministic stand-in used by tests and keyless demos; it is
refused on a production or self-hosted server.
"""
from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from typing import Any, Literal, NotRequired, Optional, TypedDict, TypeVar

import anthropic
import httpx
import httpx2
import openai
from pydantic import BaseModel, ValidationError

from .. import netguard, outbound, telemetry
from ..config import settings
from . import vertex_auth

OPENAI_COMPAT_BASE = {
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "groq": "https://api.groq.com/openai/v1",
}

# Sensible starting points; every one of these is editable in project settings.
DEFAULT_MODELS = {
    "judge": {
        "openai": "gpt-4.1",
        "anthropic": "claude-sonnet-5-5",
        "openrouter": "openai/gpt-4.1",
        "groq": "llama-3.3-70b-versatile",
        "vertex_ai": "google/gemini-3.8-flash",
        "mock": "mock",
    },
}

LLM_PROVIDERS = ["openai", "anthropic", "openrouter", "groq", "custom_openai", "vertex_ai"]
# How hard a thinking model is asked to think in a conversation turn (chat_turn). Judge calls leave the model's own default.
THINKING_EFFORT = "medium"

MOCK_REPLY = json.dumps({"applicable": True, "quotes": [], "explanation": "Mock judge: no real model configured.", "value": True, "items": []})

REQUEST_TIMEOUT_S = 180.0  # one attempt, from start to end, and the longest silence within it
RETRIES = 2                # of rate limits, overload, 5xx and timeouts
MAX_WAIT_S = 30.0          # before a retry, whatever the provider's retry-after says
JSON_RETRIES = 1           # an unreadable reply is asked for once more before the call fails


class LLMError(RuntimeError):
    status_code: Optional[int] = None  # the provider's, when it answered with one


class ContextTooLong(LLMError):
    """The request does not fit the model's window. Nothing is cut to make it fit."""


class ModelOutputError(LLMError, ValueError):
    """The model answered, but not with the JSON object asked for. An LLMError (the API answers 424) and a ValueError
    (what callers caught before)."""


# What a prompt holds. Every model a project can configure is outside this server, so only masked and made-up data goes.
# An agent's source code goes only for a caller that says so (`allow_source_code`), after the agent's repository has
# `send_code` switched on. It is never passed off as masked.
# A test suite's conversation with a customer's own bot (`test_conversation`) goes as it was said, so that it is graded on
# what was said.
# A call's own recording (`call_audio`) is unmasked speech: it goes only for a caller that says so (`allow_call_audio`).
DataClass = Literal["raw", "masked", "source_code", "synthetic", "test_conversation", "call_audio"]
_SENDABLE: tuple[DataClass, ...] = ("masked", "synthetic", "test_conversation")
# What a trace holds in place of a request and its reply: being sent to the model is not being kept.
_UNTRACED: dict[DataClass, str] = {"source_code": "(not recorded: contains source code)", "test_conversation": "(not recorded: an unmasked test conversation)",
                                   "call_audio": "(not recorded: unmasked call audio)"}


class MaskingBlockedError(LLMError):
    pass


def assert_route_allowed(data_class: DataClass, *, allow_source_code: bool = False, allow_call_audio: bool = False) -> None:
    """MaskingBlockedError unless data of this class may go to a model; anything unknown is refused."""
    opted_in = (data_class == "source_code" and allow_source_code is True) or (data_class == "call_audio" and allow_call_audio is True)
    if data_class not in _SENDABLE and not opted_in:
        raise MaskingBlockedError(f"{data_class!r} data may not be sent to a model")


def refuse_mock(provider: str) -> None:
    """The mock passes everything, so a server that people rely on never uses it."""
    if provider == "mock" and settings.hardened:
        raise LLMError("The mock model is for tests and developer machines. Choose a real model under Settings → Models.")


@dataclass
class LLMConfig:
    provider: str
    model: str
    api_key: str = field(default="", repr=False)  # for vertex_ai, the whole service-account JSON
    base_url: str = ""
    meta: dict[str, Any] = field(default_factory=dict)  # vertex_ai: project_id, location

    def describe(self) -> str:
        return f"{self.provider}/{self.model}"


class ToolCall(TypedDict):
    id: str
    name: str
    arguments: dict[str, Any]  # the tool's arguments as the model wrote them: decoded JSON


class ChatTurn(TypedDict):
    text: str
    tool_calls: list[ToolCall]
    raw: list[dict[str, Any]] | None  # Anthropic's content blocks, to send back with the assistant turn; None elsewhere
    stop: NotRequired[Literal["end", "tool", "length"]]


class Part(TypedDict):
    """A piece of a message. `cache` marks the end of a stretch that many requests share (Anthropic caches up to there;
    the others cache a repeated beginning by themselves)."""

    text: str
    cache: NotRequired[bool]


_http: httpx.AsyncClient | None = None


def http() -> httpx.AsyncClient:
    """One shared HTTP client for the platform integrations."""
    global _http
    if _http is None or _http.is_closed:
        made: httpx.AsyncClient = outbound.client(timeout=httpx.Timeout(90.0, connect=10.0))
        _http = made
    return _http


async def guard(cfg: LLMConfig) -> None:
    """A key's user-set base_url must point at the internet over https, or at a listed host (netguard). Asked before
    a call for a clear message; the client the SDK gets (`_client`) checks every request again and pins it to the checked address."""
    if cfg.base_url and cfg.provider != "mock":
        try:
            await netguard.check_async(cfg.base_url, https_unless_private=True)
        except netguard.UnsafeURL as exc:
            raise LLMError(f"{cfg.describe()}: the key's base_url is refused: {exc}") from None


def _client(cfg: LLMConfig, default_base: str = "") -> anthropic.AsyncAnthropic | openai.AsyncOpenAI:
    """The provider's SDK on our HTTP client: the company proxy and certificates, no redirects, and for a user-set
    address netguard on every request. No retries of the SDK's own, which would wait as long as the provider says.
    The key and the address are always passed in, so a call goes where the key says, never where the environment does."""
    ours = netguard.client(lib=httpx2, https_unless_private=True) if cfg.base_url else outbound.client(lib=httpx2, reuse=False)
    timeout = httpx2.Timeout(REQUEST_TIMEOUT_S, connect=10.0)
    key = cfg.api_key or "none"  # a local server may take no key; an empty one would send the SDK to the environment
    if cfg.provider == "anthropic":
        return anthropic.AsyncAnthropic(api_key=key, base_url=cfg.base_url or "https://api.anthropic.com", http_client=ours, max_retries=0,
                                        timeout=timeout, open_telemetry=False)  # telemetry.generation records the call
    base = cfg.base_url or default_base or OPENAI_COMPAT_BASE.get(cfg.provider, "")
    if not base:
        raise LLMError(f"No base URL for LLM provider '{cfg.provider}'")
    # the server's own OpenAI organisation and project are nobody else's business
    headers: Any = None if cfg.provider == "openai" and not cfg.base_url else {"OpenAI-Organization": openai.Omit(), "OpenAI-Project": openai.Omit()}
    return openai.AsyncOpenAI(api_key=key, base_url=base, http_client=ours, max_retries=0, timeout=timeout, default_headers=headers)


# requests

T = TypeVar("T")
_STATUS_ERRORS = (anthropic.APIStatusError, openai.APIStatusError)
_TIMEOUTS = (anthropic.APITimeoutError, openai.APITimeoutError)
_CONNECTION_ERRORS = (anthropic.APIConnectionError, openai.APIConnectionError)
_TOO_LONG = re.compile(r"context[_ ](length|window|limit)|context_length_exceeded|prompt is too long|request_too_large|"
                       r"request too large|input is too long|too many (input )?tokens|reduce the length", re.I)


def _retry_after(exc: Exception) -> Optional[float]:
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers is None:
        return None
    for name, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        try:
            return max(0.0, float(headers.get(name)) * scale)
        except (TypeError, ValueError):
            continue
    return None


def _refused_by_us(exc: BaseException) -> bool:
    """A connection error that is our own address check, not the network."""
    seen: Optional[BaseException] = exc
    while seen is not None:
        if isinstance(seen, (netguard.UnsafeURL, LLMError)):
            return True
        seen = seen.__cause__ or seen.__context__
    return False


def _wait(exc: Exception, attempt: int) -> Optional[float]:
    """Seconds to wait before asking again; None when asking again cannot help."""
    backoff = 0.5 * 2 ** attempt
    if isinstance(exc, _STATUS_ERRORS):
        if exc.status_code not in (408, 409, 429) and exc.status_code < 500:
            return None
        asked = _retry_after(exc)
        return min(backoff if asked is None else asked, MAX_WAIT_S)
    if isinstance(exc, (TimeoutError, *_TIMEOUTS)) or (isinstance(exc, _CONNECTION_ERRORS) and not _refused_by_us(exc)):
        return backoff
    return None


async def _send(request: Callable[[], Awaitable[T]]) -> T:
    async def once() -> T:
        """The HTTP client's limit is between two bytes, so a server that keeps sending a little is cut off here."""
        try:
            async with asyncio.timeout(REQUEST_TIMEOUT_S):
                return await request()
        except TimeoutError:
            raise TimeoutError(f"no answer within {REQUEST_TIMEOUT_S:g} s") from None

    for attempt in range(RETRIES):
        try:
            return await once()
        except Exception as exc:
            wait = _wait(exc, attempt)
            if wait is None:
                raise
            await asyncio.sleep(wait)
    return await once()


def _takes_temperature(provider: str, model: str) -> bool:
    """Reasoning models and Claude 4.7 on refuse temperature; a model that does so unlisted answers 400 and is asked again."""
    name = model.lower().rsplit("/", 1)[-1]
    return provider != "anthropic" and not re.match(r"(o\d|gpt-[5-9]|claude)", name)


def _adapt(params: dict[str, Any], said: str, limits: set[str]) -> bool:
    """A 400 that names a parameter this model or server does not take: leave it out, or say it the server's way, and
    ask again. True when something changed. `limits` holds the output limit's names already changed for this request:
    each is changed once, so a server that asks for the other name in turn cannot keep us asking."""
    said = said.lower()
    if "temperature" in params and "temperature" in said:
        del params["temperature"]
        return True
    if "thinking" in params and "thinking" in said:
        del params["thinking"]
        return True
    if "reasoning_effort" in params and "reasoning" in said:
        del params["reasoning_effort"]
        return True
    output = params.get("output_config") or {}
    if "effort" in output and "effort" in said:
        del output["effort"]
        if not output:
            del params["output_config"]
        return True
    if "max_completion_tokens" in params and "max_completion_tokens" in said and "max_completion_tokens" not in limits:
        limits.add("max_completion_tokens")
        limit = params.pop("max_completion_tokens")
        if "unsupported" in said or "unknown" in said or "extra" in said:
            params["max_tokens"] = limit
        return True
    if "max_tokens" in params and ("max_tokens" in said or "max_completion_tokens" in said) and "max_tokens" not in limits:
        limits.add("max_tokens")
        if "messages" in params and "system" not in params and "output_config" not in params:  # Chat Completions
            limit = params.pop("max_tokens")
            if "max_completion_tokens" in said:
                params["max_completion_tokens"] = limit
            return True
        # Anthropic needs max_tokens: the largest the error says this request can have
        allowed = re.search(r"(\d+) > (\d+),? which is the maximum", said)
        room = re.search(r"(\d+) \+ (\d+) > (\d+)", said)
        fits = int(allowed.group(2)) if allowed else int(room.group(3)) - int(room.group(1)) if room else 0
        if 1024 <= fits < params["max_tokens"]:
            params["max_tokens"] = fits
            return True
    if any(w in said for w in ("response_format", "json_schema", "json_object", "structured output", "output_config", "schema", "format")):
        fmt = params.get("response_format")
        if fmt and fmt["type"] == "json_schema":
            params["response_format"] = {"type": "json_object"}
            return True
        if fmt:
            del params["response_format"]
            return True
        if "format" in output:
            del output["format"]
            if not output:
                del params["output_config"]
            return True
    return False


async def _adapting(create: Callable[..., Awaitable[T]], params: dict[str, Any]) -> T:
    limits: set[str] = set()
    while True:
        try:
            return await _send(lambda: create(**params))
        except _STATUS_ERRORS as exc:
            if exc.status_code not in (400, 413, 422):
                raise
            said = f"{exc} {getattr(exc, 'body', '')}"
            if _adapt(params, said, limits):
                continue
            if exc.status_code == 413 or _TOO_LONG.search(said):
                raise ContextTooLong(f"the request is longer than the model's context window ({exc})") from exc
            raise


def _parts(content: Any) -> list[Part]:
    if isinstance(content, list):
        return content
    return [{"text": content}] if content else []


def _anthropic_blocks(parts: list[Part]) -> list[dict[str, Any]]:
    return [{"type": "text", "text": p["text"], **({"cache_control": {"type": "ephemeral"}} if p.get("cache") else {})} for p in parts]


def _anthropic_turns(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Our messages as Anthropic content blocks. Tool results ride in a user turn; consecutive same-role turns merge,
    and the conversation starts with a user turn. An assistant turn keeps its raw blocks, thinking included, because
    Anthropic wants them back unchanged next to a tool call."""
    out: list[dict[str, Any]] = []
    for m in turns:
        if m["role"] == "tool":
            block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
            if m.get("cache"):
                block["cache_control"] = {"type": "ephemeral"}
            role, blocks = "user", [block]
        elif m.get("raw"):
            role, blocks = m["role"], list(m["raw"])
        else:
            role = m["role"]
            blocks = _anthropic_blocks(_parts(m.get("content")))
            blocks += [{"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["arguments"]} for c in m.get("tool_calls") or []]
        if not blocks:
            continue
        if out and out[-1]["role"] == role:
            out[-1]["content"] += blocks
        else:
            out.append({"role": role, "content": blocks})
    if not out or out[0]["role"] != "user":
        out.insert(0, {"role": "user", "content": [{"type": "text", "text": "(conversation start)"}]})
    return out


def _text_of(content: Any) -> str:
    return "\n\n".join(p["text"] for p in _parts(content))


def _openai_turns(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Our messages in the OpenAI chat format, tool calls and results included."""
    out = []
    for m in turns:
        if m["role"] == "tool":
            out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
        elif m.get("tool_calls"):
            calls = [{"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}} for c in m["tool_calls"]]
            out.append({"role": "assistant", "content": _text_of(m.get("content")) or None, "tool_calls": calls})
        else:
            out.append({"role": m["role"], "content": _text_of(m["content"])})
    return out


async def _anthropic_turn(client: anthropic.AsyncAnthropic, cfg: LLMConfig, messages: list[dict[str, Any]], tools: Optional[list[dict[str, Any]]],
                          max_tokens: int, schema: Optional[dict[str, Any]], effort: Optional[str], think: bool) -> ChatTurn:
    system = [p for m in messages if m["role"] == "system" for p in _parts(m["content"])]
    # no temperature, top_p or top_k: the API version this SDK sends refuses them
    params: dict[str, Any] = {"model": cfg.model, "max_tokens": max_tokens,
                              "messages": _anthropic_turns([m for m in messages if m["role"] != "system"])}
    if system:
        params["system"] = _anthropic_blocks(system)
    # Sonnet 5 and Opus 5 think unless told not to, and thinking spends max_tokens: a short filled form could be cut off
    if not think and re.fullmatch(r"claude-(sonnet|opus)-5(-\d{8})?", cfg.model):
        params["thinking"] = {"type": "disabled"}
    if tools:
        params["tools"] = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in tools]
    output: dict[str, Any] = {}
    if effort:
        output["effort"] = effort
    if schema:
        output["format"] = {"type": "json_schema", "schema": schema}
    if output:
        params["output_config"] = output
    resp: Any = await _adapting(client.messages.create, params)
    used = getattr(resp, "usage", None)
    if used is not None:
        cached = (getattr(used, "cache_read_input_tokens", 0) or 0) + (getattr(used, "cache_creation_input_tokens", 0) or 0)
        telemetry.usage((getattr(used, "input_tokens", 0) or 0) + cached, getattr(used, "output_tokens", None), getattr(resp, "model", ""),
                        cache_read=getattr(used, "cache_read_input_tokens", None))
    reason = getattr(resp, "stop_reason", None)
    if reason == "refusal":
        raise LLMError("the model declined to answer (refusal)")
    if reason == "model_context_window_exceeded":
        raise ContextTooLong("the request is longer than the model's context window")
    calls: list[ToolCall] = [{"id": b.id, "name": b.name, "arguments": b.input if isinstance(b.input, dict) else {}}
                             for b in resp.content if b.type == "tool_use"]
    return {
        "text": "".join(b.text for b in resp.content if b.type == "text").strip(),
        "tool_calls": calls,
        "raw": [b.model_dump(exclude_none=True) for b in resp.content],
        "stop": "length" if reason == "max_tokens" else "tool" if calls else "end",
    }


def _arguments(text: str) -> dict[str, Any]:
    try:
        value = json.loads(text or "{}")
    except ValueError:
        return {"invalid_arguments": text}
    return value if isinstance(value, dict) else {"invalid_arguments": text}


async def _openai_turn(client: openai.AsyncOpenAI, cfg: LLMConfig, messages: list[dict[str, Any]], tools: Optional[list[dict[str, Any]]],
                       max_tokens: Optional[int], schema: Optional[dict[str, Any]], effort: Optional[str]) -> ChatTurn:
    system = "\n\n".join(_text_of(m["content"]) for m in messages if m["role"] == "system")
    sent = ([{"role": "system", "content": system}] if system else []) + _openai_turns([m for m in messages if m["role"] != "system"])
    params: dict[str, Any] = {"model": cfg.model, "messages": sent}
    # OpenAI's reasoning models refuse max_tokens, and older OpenAI-compatible servers know nothing else
    if max_tokens:
        params["max_completion_tokens" if cfg.provider in ("openai", "groq") else "max_tokens"] = max_tokens
    if tools:
        params["tools"] = [{"type": "function", "function": t} for t in tools]
    if schema:
        params["response_format"] = {"type": "json_schema", "json_schema": {"name": "reply", "strict": True, "schema": schema}}
        if _takes_temperature(cfg.provider, cfg.model):  # a verdict or a filled form: the same answer each time
            params["temperature"] = 0
    # An OpenAI-compatible endpoint is one we know nothing about: ask for medium thinking, which vLLM-style servers
    # take. The named providers refuse the parameter on models without thinking, so it is not sent there.
    if cfg.provider == "custom_openai":
        params["reasoning_effort"] = THINKING_EFFORT
    resp: Any = await _adapting(client.chat.completions.create, params)
    used = getattr(resp, "usage", None)
    details = getattr(used, "prompt_tokens_details", None)
    telemetry.usage(getattr(used, "prompt_tokens", None), getattr(used, "completion_tokens", None), getattr(resp, "model", "") or "",
                    cache_read=getattr(details, "cached_tokens", None))
    choices = getattr(resp, "choices", None)
    if not choices:  # OpenRouter answers 200 with an error object when the model behind it fails
        raise LLMError(f"the server answered without a reply: {vertex_auth.redact(str(getattr(resp, 'error', '') or 'no choices'), client.api_key)[:500]}")
    msg = choices[0].message
    if getattr(msg, "refusal", None):
        raise LLMError(f"the model declined to answer: {vertex_auth.redact(str(msg.refusal), client.api_key)[:500]}")
    calls: list[ToolCall] = [{"id": c.id, "name": c.function.name, "arguments": _arguments(c.function.arguments)} for c in msg.tool_calls or []]
    finish = choices[0].finish_reason
    if finish == "content_filter":
        raise LLMError("the provider's content filter blocked the reply")
    return {"text": (msg.content or "").strip(), "tool_calls": calls, "raw": None,
            "stop": "length" if finish == "length" else "tool" if calls else "end"}


async def _vertex_turn(cfg: LLMConfig, messages: list[dict[str, Any]], tools: Optional[list[dict[str, Any]]],
                       max_tokens: Optional[int], schema: Optional[dict[str, Any]], effort: Optional[str]) -> ChatTurn:
    """Chat Completions on Vertex AI, with an OAuth token for the key. A refused token is replaced once."""
    account = vertex_auth.service_account(cfg.api_key, cfg.meta)
    retried = False
    while True:
        token = await vertex_auth.access_token(account)
        try:
            # only a test stub is a user-set address (netguard); Google's own is ours, built from checked parts
            async with _client(replace(cfg, api_key=token, base_url=account.endpoint_base), account.base_url) as client:
                assert isinstance(client, openai.AsyncOpenAI)
                return await _openai_turn(client, cfg, messages, tools, max_tokens, schema, effort)
        except Exception as exc:
            if isinstance(exc, openai.AuthenticationError):
                vertex_auth.forget(account, token)
                if not retried:
                    retried = True
                    continue
            # `from None`: the SDK's error holds the request, token and all
            kind = ContextTooLong if isinstance(exc, ContextTooLong) else LLMError
            error = kind(vertex_auth.redact(str(exc), token))
            error.status_code = getattr(exc, "status_code", None)
            raise error from None


async def chat_turn(cfg: LLMConfig, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, *, max_tokens: int | None = 2000,
                    name: str = "llm", metric: str | None = None, schema: dict[str, Any] | None = None,
                    effort: str | None = THINKING_EFFORT, think: bool = True, data_class: DataClass, allow_source_code: bool = False) -> ChatTurn:
    """One turn of a conversation.

    `messages` are {role, content}, content a string or a list of Parts; an assistant turn may carry `tool_calls`
    [{id, name, arguments}], and a {role: "tool", tool_call_id, content} turn answers one. `tools` are
    [{name, description, parameters}]. `schema` is a strict JSON schema for the reply's text.
    `max_tokens` None sends no limit, except to Anthropic, which needs one. `think` False turns thinking off where a
    model has it on by default and lets it be turned off.
    Returns {text, tool_calls, raw, stop}; `raw` goes back on the assistant turn. Any provider failure becomes an LLMError.
    `name` (the call's purpose) and `metric` label the call on the platform's own traces (telemetry.generation).
    """
    assert_route_allowed(data_class, allow_source_code=allow_source_code)
    refuse_mock(cfg.provider)
    # consent to send code to the model is not consent to keep it in traces
    traced = [{"role": "user", "content": _UNTRACED[data_class]}] if data_class in _UNTRACED else messages
    with telemetry.generation(name, cfg.model, cfg.provider, traced, max_tokens, metric) as span:
        if cfg.provider == "mock":
            turn: ChatTurn = {"text": MOCK_REPLY, "tool_calls": [], "raw": None, "stop": "end"}
        else:
            await guard(cfg)
            try:
                if cfg.provider == "vertex_ai":
                    turn = await _vertex_turn(cfg, messages, tools, max_tokens, schema, effort)
                else:
                    async with _client(cfg) as client:
                        if isinstance(client, anthropic.AsyncAnthropic):
                            turn = await _anthropic_turn(client, cfg, messages, tools, max_tokens or 2000, schema, effort, think)
                        else:
                            turn = await _openai_turn(client, cfg, messages, tools, max_tokens, schema, effort)
            except Exception as exc:
                kind = ContextTooLong if isinstance(exc, ContextTooLong) else LLMError
                # the span records the error, and a provider's error may quote the request back
                if data_class in _UNTRACED:
                    status = getattr(exc, "status_code", None)
                    # what is wrong with a Vertex key is said in words of ours
                    said = str(exc) if isinstance(exc, vertex_auth.VertexAuthError) else type(exc).__name__ + (f" ({status})" if status else "")
                    raise kind(f"{cfg.describe()} failed: {said}") from None
                raise kind(f"{cfg.describe()} failed: {exc}") from exc
        telemetry.generation_output(span, _UNTRACED.get(data_class, turn["text"]))  # the reply quotes the code
        return turn


async def chat(cfg: LLMConfig, messages: list[dict[str, Any]], *, max_tokens: int = 2000, name: str = "llm", metric: str | None = None, data_class: DataClass) -> str:
    """A turn in a conversation without tools: the reply's text."""
    return (await chat_turn(cfg, messages, max_tokens=max_tokens, name=name, metric=metric, data_class=data_class))["text"]


def parse_object(text: str) -> dict[str, Any]:
    """The reply's JSON object, read leniently: text and code fences around it, a trailing comma, or a list holding one
    object. ValueError when there is none."""
    text = (text or "").strip()
    start, end = text.find("{"), text.rfind("}")
    for candidate in (text, text[start:end + 1] if 0 <= start < end else "", re.sub(r",\s*([}\]])", r"\1", text[start:end + 1])):
        try:
            obj = json.loads(candidate)
        except (ValueError, RecursionError):
            continue
        if isinstance(obj, list) and len(obj) == 1 and isinstance(obj[0], dict):
            obj = obj[0]
        if not isinstance(obj, dict):
            raise ValueError("model output is not a JSON object")
        return obj
    raise ValueError("not valid JSON")


def _wire_schema(cfg: LLMConfig, model: type[BaseModel]) -> dict[str, Any]:
    """The pydantic model as the strict JSON schema this provider takes."""
    if cfg.provider == "anthropic":
        return anthropic.transform_schema(model)
    return dict(openai.pydantic_function_tool(model)["function"].get("parameters") or {})


async def chat_json(cfg: LLMConfig, messages: list[dict[str, Any]], *, max_tokens: int = 3000, name: str = "llm",
                    metric: str | None = None, schema: Optional[type[BaseModel]] = None, data_class: DataClass,
                    allow_source_code: bool = False) -> dict[str, Any]:
    """One request whose reply must be a JSON object.

    With `schema` (a pydantic model), the provider is asked for that schema and the reply is validated, so a quote
    inside a string cannot break it. An unreadable or invalid reply is asked for once more.

    Every attempt is a `telemetry.generation` span with the reply and its token usage. A reply that cannot be read
    raises ModelOutputError; a provider failure LLMError. `name` and `metric` label the call on the platform's traces.
    """
    assert_route_allowed(data_class, allow_source_code=allow_source_code)
    refuse_mock(cfg.provider)
    if cfg.provider == "mock":  # the mock's fixed verdict fits no schema; callers read what they need from it
        with telemetry.generation(name, cfg.model, cfg.provider, [] if data_class in _UNTRACED else messages, max_tokens, metric) as span:
            telemetry.generation_output(span, _UNTRACED.get(data_class, MOCK_REPLY))
        return json.loads(MOCK_REPLY)
    wire = _wire_schema(cfg, schema) if schema else None
    return await _json_reply(cfg, messages, wire, schema.model_validate if schema else None, max_tokens=max_tokens, name=name, metric=metric,
                             data_class=data_class, allow_source_code=allow_source_code)


async def chat_json_with_schema(cfg: LLMConfig, messages: list[dict[str, Any]], schema: dict[str, Any], *, max_tokens: int = 3000,
                                name: str = "llm", metric: str | None = None, data_class: DataClass) -> dict[str, Any]:
    """chat_json for a schema written as JSON rather than as a pydantic model; what the reply holds is the caller's to
    check."""
    assert_route_allowed(data_class)
    refuse_mock(cfg.provider)
    if cfg.provider == "mock":
        return json.loads(MOCK_REPLY)
    return await _json_reply(cfg, messages, schema, None, max_tokens=max_tokens, name=name, metric=metric, data_class=data_class)


async def _json_reply(cfg: LLMConfig, messages: list[dict[str, Any]], wire: Optional[dict[str, Any]], validate: Optional[Callable[[Any], BaseModel]], *,
                      max_tokens: int, name: str, metric: str | None, data_class: DataClass, allow_source_code: bool = False) -> dict[str, Any]:
    last: Exception = ValueError("no reply")
    # no limit of ours on an OpenAI-compatible server: a model that thinks first would be cut off before it answers
    limit = max_tokens if cfg.provider == "anthropic" else None
    for _ in range(1 + JSON_RETRIES):
        turn = await chat_turn(cfg, messages, max_tokens=limit, name=name, metric=metric, schema=wire, effort=None, think=False, data_class=data_class,
                               allow_source_code=allow_source_code)
        try:
            obj = parse_object(turn["text"])
            return validate(obj).model_dump() if validate else obj
        except ValueError as exc:  # ValidationError is one
            last = exc
    reason = "it did not match the expected fields" if isinstance(last, ValidationError) else "not valid JSON"
    raise ModelOutputError(f"The model's reply could not be read as JSON ({reason}), even when asked twice.")
