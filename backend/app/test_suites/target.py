# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The chat target: the customer's bot, reached over HTTP (docs/backend/app/test_suites.md, "Chat target", and
test_suites_v1_1.md, section 2). One send path for every mode: build, add the key, netguard, redact, read."""
from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Optional, Union
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy.orm import Session

from .. import netguard
from ..config import settings
from ..eval import code_policy
from ..models import Credential
from ..providers import vertex_auth
from ..security import decrypt_secret
from ..services.errors import Invalid
from . import adapter
from .adapter import Seen, TargetError, Turn

PROVIDER = "chat_target"
VERTEX = "vertex_ai"
TURN_S = 60.0
MAX_BYTES = 1024 * 1024
_FIELD = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*\Z")
MOST_SAID = 800  # characters of a TargetError
# Google's APIs a bot answers on, global, regional (us-central1-aiplatform) or Vertex AI's us and eu; not IAM, Secret Manager or Storage, whose
# answers a Test turn would show. The whole host in plain characters, so that no URL parser can read another one out of it.
_GOOGLE = re.compile(r"https://(?:(?:[a-z0-9-]+-)?(?:aiplatform|dialogflow|discoveryengine|ces)|generativelanguage|aiplatform\.(?:us|eu)\.rep)\.googleapis\.com(?::[0-9]{1,5})?(?:[/?#]|\Z)",
                     re.IGNORECASE | re.ASCII)
GOOGLE_ONLY = ("A Google key is only sent over https to Vertex AI, Dialogflow, Discovery Engine, Customer Engagement Suite or "
               "Generative Language (their hosts under .googleapis.com)")
_COMMON = {"url", "credential_id", "header_name", "mode"}
_OF_MODE = {
    "standard": {"session_field"},
    "json_mapper": {"request_template", "reply_path", "tool_calls_path", "error_path", "method", "headers"},
    "python_adapter": {"code", "method", "headers"},
}

Secret = Union[str, vertex_auth.ServiceAccount]  # the saved key, or the Google account a token is minted from


class ChatTarget(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a `secret` here would be a mistake: the key is a credential

    url: str = Field(min_length=1, max_length=2000)
    credential_id: Optional[int] = None
    header_name: Optional[str] = Field(default=None, max_length=100)
    session_field: Optional[str] = Field(default=None, max_length=100)
    mode: Optional[Literal["standard", "json_mapper", "python_adapter"]] = None  # none: standard
    request_template: Any = None
    reply_path: Optional[str] = Field(default=None, max_length=500)
    tool_calls_path: Optional[str] = Field(default=None, max_length=500)
    error_path: Optional[str] = Field(default=None, max_length=500)
    method: Optional[Literal["POST", "PUT"]] = None
    headers: Optional[dict[str, str]] = None
    code: Optional[str] = None


@dataclass
class Reply:
    content: str
    tool_calls: list[dict[str, Any]]
    latency_ms: int
    seen: Seen


def parse(value: Any) -> ChatTarget:
    """A chat_target as sent inside provider_config."""
    try:
        return ChatTarget.model_validate(value)
    except ValidationError as exc:
        first = exc.errors()[0]
        field = ".".join(str(part) for part in first["loc"])
        raise Invalid(f"chat_target{'.' + field if field else ''}: {first['msg']}") from None


def check(db: Session, project_id: int, target: ChatTarget, kept: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    """The target as stored; 422 when the address, the key, a name or the adapter is not usable. A target sent back as it
    is on record (`kept`) is not looked up again: its key may be gone since, or custom code switched off, and that must not
    block another edit of the agent; a run says so."""
    saved, mode = stored(target), target.mode or "standard"
    changed = saved != kept
    if other := sorted(set(saved) - _COMMON - _OF_MODE[mode]):
        raise Invalid(f"chat_target.{other[0]} is not a field of the {mode} format")
    if target.credential_id is not None and changed:
        cred = db.get(Credential, target.credential_id)
        if cred is None or cred.project_id != project_id or cred.provider not in (PROVIDER, VERTEX):
            raise Invalid("chat_target.credential_id: choose one of this project's chat target or Vertex AI keys")
        if cred.provider == VERTEX:
            if target.header_name and target.header_name.lower() != "authorization":
                raise Invalid("chat_target.header_name: a Google key is sent as Authorization")
            if not _google_allowed(target.url):
                raise Invalid(f"chat_target.url: {GOOGLE_ONLY}")
    if target.header_name and (not adapter.HEADER_NAME.match(target.header_name) or target.header_name.lower() in adapter.OWN_HEADERS):
        raise Invalid("chat_target.header_name is not a header a key can be sent in")
    if target.session_field and (not _FIELD.match(target.session_field) or target.session_field in ("message", "variables")):
        raise Invalid("chat_target.session_field must be a field name other than message and variables")
    _check_adapter(target, changed)
    try:
        login = "@" in urlsplit(target.url.strip()).netloc
        netguard.check(target.url, https_unless_private=target.credential_id is not None)  # a key is not sent in the clear
    except ValueError as exc:  # UnsafeURL, or an address that cannot be read
        raise Invalid(f"chat_target.url: {exc}") from None
    if login:  # the address is stored and shown as it is
        raise Invalid("chat_target.url: take the username and password out of the address and save the key instead")
    return saved


def _check_adapter(target: ChatTarget, changed: bool) -> None:
    if problem := adapter.header_problem(target.headers or {}, target.header_name or "Authorization"):
        raise Invalid(f"chat_target.headers: {problem}")
    if target.mode == "json_mapper":
        if not target.reply_path:
            raise Invalid("chat_target.reply_path is required")
        try:
            adapter.check_template(target.request_template)
        except (ValueError, RecursionError) as exc:
            raise Invalid(f"chat_target.request_template: {exc}") from None
    elif target.mode == "python_adapter":
        if changed and not code_policy.custom_code_allowed():
            raise Invalid(f"chat_target.mode: {adapter.NO_CODE}")
        try:
            adapter.check_code(target.code or "")
        except ValueError as exc:
            raise Invalid(f"chat_target.code: {exc}") from None


def _google_allowed(url: str) -> bool:
    """A Google token is good for the whole cloud project: a hardened server sends it to
    Google's bot APIs only."""
    return not settings.hardened or _GOOGLE.match(url.strip()) is not None


def stored(target: ChatTarget) -> dict[str, Any]:
    out = target.model_dump(include=set(ChatTarget.model_fields))
    out = {k: v for k, v in {**out, "url": target.url.strip()}.items() if v not in (None, "")}
    if out.get("mode") == "standard":
        del out["mode"]  # stored as before there were other formats
    return out


def secret_of(db: Session, project_id: int, target: Mapping[str, Any]) -> Optional[Secret]:
    """The key the target names; TargetError when it is gone, rather than a call without it."""
    if not target.get("credential_id"):
        return None
    cred = db.get(Credential, target["credential_id"])
    if cred is None or cred.project_id != project_id or cred.provider not in (PROVIDER, VERTEX):
        raise TargetError("The chat target's key is gone. Choose another under the agent's Setup.")
    if cred.provider == PROVIDER:
        return decrypt_secret(cred.secret_enc)
    try:
        return vertex_auth.service_account(decrypt_secret(cred.secret_enc), cred.meta)
    except vertex_auth.VertexAuthError as exc:
        raise TargetError(f"The chat target's Google key cannot be used: {exc}") from None


def _written(secret: str) -> re.Pattern[str]:
    """The key however it is written inside a text: any character may be escaped as JSON does (`\\/`, `\\u002b`) or as a
    URL does (`%2F`). A run of backslashes in the key is one step of the pattern, so that hostile text is not tried in every split."""
    def one(c: str) -> str:
        url = "".join(f"%{b:02x}" for b in c.encode("utf-8", "surrogatepass"))
        return rf"(?:\\{{0,8}}{re.escape(c)}|\\{{1,8}}u(?i:{ord(c):04x})|(?i:{url}))"

    return re.compile("".join(r"(?:\\|%5[cC]){1,64}" if part[0] == "\\" else "".join(map(one, part)) for part in re.findall(r"\\+|[^\\]+", secret)))


def _redacted(value: Any, secret: Optional[re.Pattern[str]]) -> Any:
    """The bot's answer with the key taken out of everything in it, before anything is stored, answered or logged."""
    if not secret:
        return value
    if isinstance(value, str):
        return secret.sub("[key]", value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return "[key]" if secret.search(str(value)) else value
    if isinstance(value, dict):
        return {_redacted(k, secret): _redacted(v, secret) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redacted(v, secret) for v in value]
    return value


async def send(target: Mapping[str, Any], secret: Optional[Secret], session_id: str, message: str, variables: Mapping[str, str], *,
               history: Optional[list[dict[str, str]]] = None, number: int = 1) -> Reply:
    """One customer turn and the bot's answer. A TargetError carries what was seen up to where it failed."""
    turn: Turn = {"session_id": session_id, "message": message, "history": history or [{"role": "user", "content": message}],
                  "variables": dict(variables), "turn_number": number}
    seen = Seen()
    account = secret if isinstance(secret, vertex_auth.ServiceAccount) else None
    token = await _token(target, account) if account else secret if isinstance(secret, str) else ""
    pattern = _written(token) if token else None
    # Redacted once more on the way out: adapter code can join the pieces of a key that a bot sent apart.
    try:
        content, calls = _redacted(await _exchange(target, account, token, pattern, turn, seen), pattern)
        if not content.strip() and not calls:  # else "the agent never says X" passes for a bot that says nothing
            raise TargetError("The bot answered with no text and no tool calls")
    except (TargetError, RecursionError) as exc:
        said = "The bot's answer is nested too deep" if isinstance(exc, RecursionError) else str(exc)
        failed = TargetError(_redacted(said, pattern)[:MOST_SAID])
        failed.seen = seen
        raise failed from None
    finally:
        seen.logs = _redacted(seen.logs, pattern)
    return Reply(content, calls, seen.latency_ms or 0, seen)


async def _token(target: Mapping[str, Any], account: vertex_auth.ServiceAccount) -> str:
    if not _google_allowed(target["url"]):
        raise TargetError(GOOGLE_ONLY)
    try:
        return await vertex_auth.access_token(account)
    except vertex_auth.VertexAuthError as exc:
        raise TargetError(str(exc)) from None


async def _exchange(target: Mapping[str, Any], account: Optional[vertex_auth.ServiceAccount], token: str, pattern: Optional[re.Pattern[str]],
                    turn: Turn, seen: Seen) -> tuple[str, list[dict[str, Any]]]:
    key_header = "Authorization" if account else target.get("header_name") or "Authorization"
    bearer = key_header.lower() == "authorization"

    mode, method = target.get("mode", "standard"), target.get("method") or "POST"
    headers: dict[str, str] = dict(target.get("headers") or {})
    if mode == "json_mapper":
        body = adapter.fill(target["request_template"], turn)
    elif mode == "python_adapter":
        body, own = await adapter.build_request(target["code"], _redacted(turn, pattern), key_header, seen)
        overridden = {name.lower() for name in own}
        headers = {**{k: v for k, v in headers.items() if k.lower() not in overridden}, **own}
    else:
        body = {target.get("session_field") or "session_id": turn["session_id"], "message": turn["message"], "variables": turn["variables"]}
    shown = {key_header: "Bearer ••••" if bearer else "••••"} if token else {}
    seen.request = _redacted({"method": method, "url": target["url"], "headers": {**headers, **shown}, "body": body}, pattern)
    if token:
        headers[key_header] = f"Bearer {token}" if bearer else token

    began = time.monotonic()
    try:
        response = await asyncio.wait_for(netguard.request(method, target["url"], headers=headers, json=body, timeout=TURN_S, max_bytes=MAX_BYTES,
                                                           https_unless_private=bool(token)), TURN_S)
    except (TimeoutError, httpx.TimeoutException):
        raise TargetError(f"The bot did not answer within {TURN_S:g} seconds") from None
    except netguard.TooLarge:
        raise TargetError(f"The bot's answer is longer than {MAX_BYTES // 1024 // 1024} MB") from None
    except httpx.DecodingError:
        raise TargetError("The bot sent a compressed answer. Send it uncompressed: the request asks for that") from None
    except netguard.UnsafeURL as exc:
        raise TargetError(f"The bot's address was refused: {exc}") from None
    except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:  # a header the library refuses names its value: say the type only
        raise TargetError(f"The bot could not be reached ({type(exc).__name__})") from None
    seen.latency_ms, seen.status = round((time.monotonic() - began) * 1000), response.status_code
    if account is not None and response.status_code == 401:
        vertex_auth.forget(account, token)
    try:
        answer, is_json = _redacted(response.json(), pattern), True
        json.dumps(answer)  # nested too deep to be stored
    except (ValueError, RecursionError):
        answer, is_json = _redacted(response.text, pattern), False
    seen.body = answer
    ok = 200 <= response.status_code < 300

    parsed: dict[str, Any] = {}
    bot_error: Any = None
    if mode == "python_adapter":
        sent_back = {k.lower(): v for k, v in response.headers.items() if k.lower() != "set-cookie"}
        try:
            parsed = await adapter.parse_response(target["code"], response.status_code, _redacted(sent_back, pattern), answer, seen)
        except TargetError:
            if ok:
                raise  # a failed call is reported as that, whatever the code makes of its answer
        bot_error = parsed.get("error")
    elif mode == "json_mapper":
        bot_error = adapter.at(answer, target["error_path"])[0] if target.get("error_path") else None
    elif ok and isinstance(answer, dict):
        bot_error = answer.get("error")
    if not ok:  # an adapter cannot turn a failed call into a reply
        raise TargetError(f"The bot answered {response.status_code}" + (f": {bot_error}" if bot_error else ""))
    if not is_json and mode != "python_adapter":
        raise TargetError("The bot's answer is not JSON")
    if mode == "standard" and not isinstance(answer, dict):
        raise TargetError("The bot's answer is not a JSON object")
    if bot_error:
        raise TargetError(f"The bot reported an error: {bot_error}")
    if mode == "json_mapper":
        return adapter.read(target, answer)
    if mode == "python_adapter":
        return parsed["content"], adapter.tool_calls(parsed.get("tool_calls"), "parse_response's \"tool_calls\"")
    if not isinstance(answer.get("content"), str):
        raise TargetError("The bot's answer has no \"content\" text")
    return answer["content"], adapter.tool_calls(answer.get("tool_calls"), "The bot's \"tool_calls\"")
