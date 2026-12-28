# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A bot whose request and answer are not ours: a JSON template with reply paths, or two Python functions run in the
metric sandbox. Nothing here is ever given the key."""
from __future__ import annotations

import ast
import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Optional, TypedDict

from ..eval import code_policy, sandbox

MAX_CODE_BYTES = MAX_TEMPLATE_BYTES = 64 * 1024
MAX_PUT_IN = 1024 * 1024  # characters the placeholders of one request may bring in
MAX_HEADERS = 20
HEADER_NAME = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+\Z")
OWN_HEADERS = {"host", "content-length", "content-type", "transfer-encoding", "connection"}  # the client sets these
_METHOD_HEADERS = {"x-http-method-override", "x-http-method", "x-method-override"}  # the method is the target's
_SECRET_NAMES = ("authorization", "cookie", "token", "secret", "password", "api-key", "apikey", "api_key", "credential")
_PLACEHOLDER = re.compile(r"\{\{\s*(session_id|message|history|variables(?:\.[A-Za-z_][A-Za-z0-9_]*)?)\s*\}\}")
_INDEX = re.compile(r"-?[0-9]{1,9}\Z")
NO_CODE = "This server runs no custom code, so it cannot run a Python adapter."


class Turn(TypedDict):
    """One customer message, as a template and build_request see it."""

    session_id: str
    message: str
    history: list[dict[str, str]]  # {role: user|assistant, content}, this message last
    variables: dict[str, str]
    turn_number: int


@dataclass
class Seen:
    """What is known of one call to the bot, for the Test turn. The key is masked in all of it."""

    request: Optional[dict[str, Any]] = None
    status: Optional[int] = None
    latency_ms: Optional[int] = None
    body: Any = None
    logs: str = ""


class TargetError(RuntimeError):
    """What went wrong with the bot, in a sentence that names neither the key nor the body it sent."""

    seen: Optional[Seen] = None


def header_problem(headers: Mapping[str, Any], key_header: str) -> str:
    """Why these may not be sent beside the key, or "": the saved ones and those adapter code answers."""
    if len(headers) > MAX_HEADERS:
        return f"At most {MAX_HEADERS} headers can be set"
    for name, value in headers.items():
        low = name.lower()
        if not HEADER_NAME.match(name):
            return f"\"{name[:60]}\" is not a header name"
        if low == key_header.lower() or low in OWN_HEADERS | _METHOD_HEADERS | {"accept-encoding"} or any(word in low for word in _SECRET_NAMES):
            return f"\"{name[:60]}\" cannot be set here. If it is a secret, save it as the key instead"
        if not isinstance(value, str) or not (value.isascii() and value.isprintable()):
            return f"The value of \"{name[:60]}\" must be printable ASCII text on one line"
    return ""


def tool_calls(value: Any, what: str) -> list[dict[str, Any]]:
    calls = value or []
    if not isinstance(calls, list) or not all(isinstance(c, dict) and c.get("name") for c in calls):
        raise TargetError(f"{what} must be a list of {{name, arguments, output}}")
    kept = [{"name": str(c["name"]), **{k: c[k] for k in ("arguments", "output") if k in c}} for c in calls]
    try:
        json.dumps(kept, allow_nan=False)
    except (ValueError, RecursionError):  # NaN and Infinity cannot be stored
        raise TargetError(f"{what} holds a value that is not JSON") from None
    return kept


# JSON mapping


def _texts(value: Any) -> Iterator[tuple[bool, str]]:
    """(is a key, text) for every string of a template."""
    if isinstance(value, str):
        yield False, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield True, key
            yield from _texts(item)
    elif isinstance(value, list):
        for item in value:
            yield from _texts(item)


def check_template(template: Any) -> None:
    if not isinstance(template, (dict, list)):
        raise ValueError("must be a JSON object or list")
    try:
        size = len(json.dumps(template, allow_nan=False, ensure_ascii=False).encode())
    except ValueError:
        raise ValueError("holds a value that is not JSON") from None
    if size > MAX_TEMPLATE_BYTES:
        raise ValueError(f"is longer than {MAX_TEMPLATE_BYTES // 1024} KB")
    used: set[str] = set()
    for is_key, text in _texts(template):
        if is_key and "{{" in text:
            raise ValueError(f"a placeholder cannot be in a key: {text[:60]}")
        rest = _PLACEHOLDER.sub("", text)
        if "{{" in rest:
            raise ValueError(f"unknown placeholder {rest[rest.index('{{'):][:60]}. Use {{{{session_id}}}}, {{{{message}}}}, {{{{history}}}}, "
                             "{{variables}} or {{variables.name}}")
        used.update(_PLACEHOLDER.findall(text))
    if not used & {"message", "history"}:
        raise ValueError("needs {{message}} or {{history}}, or the bot never hears the customer")


def template_variables(template: Any) -> list[str]:
    """The names a template takes from main_agent_variables one by one."""
    return list(dict.fromkeys(found.partition(".")[2] for _, text in _texts(template) for found in _PLACEHOLDER.findall(text) if "." in found))


def fill(template: Any, turn: Turn) -> Any:
    """The template with the turn put in. What a value brings in is never filled again."""
    values: Mapping[str, Any] = turn
    left = MAX_PUT_IN

    def value(found: str) -> tuple[Any, str]:
        """What the placeholder stands for, and that as text."""
        nonlocal left
        head, _, name = found.partition(".")
        if name and not turn["variables"].get(name, "").strip():
            raise TargetError(f"No value for {{{{variables.{name}}}}}")
        put_in = turn["variables"][name] if name else values[head]
        written = put_in if isinstance(put_in, str) else json.dumps(put_in, ensure_ascii=False)
        left -= len(written)
        if left < 0:  # a small template that names a long text many times
            raise TargetError(f"The filled request template is longer than {MAX_PUT_IN // 1024 // 1024} MB")
        return put_in, written

    def put(node: Any) -> Any:
        if isinstance(node, str):
            whole = _PLACEHOLDER.fullmatch(node)
            return value(whole[1])[0] if whole else _PLACEHOLDER.sub(lambda found: value(found[1])[1], node)
        if isinstance(node, dict):
            return {key: put(item) for key, item in node.items()}
        if isinstance(node, list):
            return [put(item) for item in node]
        return node

    return put(template)


def _kind(node: Any) -> str:
    if isinstance(node, dict):
        return "an object with the keys " + ", ".join(node)[:200] if node else "an empty object"
    if isinstance(node, list):
        return f"a list of {len(node)}"
    if isinstance(node, str):
        return "text"
    if node is None:
        return "null"
    return "true or false" if isinstance(node, bool) else "a number"


def at(body: Any, path: str) -> tuple[Any, str]:
    """The value at a dot path, or None with the part that was not found and what was there instead."""
    node, walked = body, []
    for part in path.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        elif isinstance(node, list) and _INDEX.match(part) and -len(node) <= int(part) < len(node):
            node = node[int(part)]
        else:
            return None, f"there is no \"{part}\" in {'.'.join(walked) or 'the answer'}, which is {_kind(node)}"
        walked.append(part)
    return node, ""


def _mapped_call(item: Any) -> Any:
    """{name, arguments, output} or the {function: {name, arguments}} shape, with JSON text arguments read."""
    if not isinstance(item, dict):
        return item
    made = item.get("function")
    call = {**item, "name": made.get("name"), "arguments": made.get("arguments")} if isinstance(made, dict) else dict(item)
    arguments = call.get("arguments")
    try:
        if isinstance(arguments, str):
            call["arguments"] = json.loads(arguments) if arguments.strip() else None
        elif arguments is not None and not isinstance(arguments, dict):
            raise ValueError
    except (ValueError, RecursionError):
        raise TargetError("The arguments of a tool call must be an object or JSON text") from None
    if call.get("arguments") is None:
        call.pop("arguments", None)
    return call


def read(target: Mapping[str, Any], body: Any) -> tuple[str, list[dict[str, Any]]]:
    """The reply and the tool calls of a JSON answer, by the target's paths."""
    content, missing = at(body, target["reply_path"])
    if missing:
        raise TargetError(f"Nothing at the reply path {target['reply_path']}: {missing}")
    if not isinstance(content, str):
        raise TargetError(f"The reply path {target['reply_path']} leads to {_kind(content)}, not text")
    calls = at(body, target["tool_calls_path"])[0] if target.get("tool_calls_path") else None
    if calls is not None and not isinstance(calls, list):
        raise TargetError(f"The tool calls path {target['tool_calls_path']} leads to {_kind(calls)}, not a list")
    return content, tool_calls([_mapped_call(item) for item in calls or []], "The bot's tool calls")


# Python adapter


def check_code(code: str) -> None:
    """Without running it."""
    if len(code.encode("utf-8", "surrogatepass")) > MAX_CODE_BYTES:
        raise ValueError(f"is longer than {MAX_CODE_BYTES // 1024} KB")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        where = f" on line {exc.lineno}" if exc.lineno else ""
        raise ValueError(f"syntax error{where}: {exc.msg}") from None
    except (ValueError, RecursionError, MemoryError):
        raise ValueError("cannot be read as Python") from None
    defined = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    for wanted in ("build_request", "parse_response"):
        if wanted not in defined:
            raise ValueError(f"needs a function {wanted} at the top level")


async def _call(code: str, function: str, arguments: str, data: dict[str, Any], seen: Seen) -> Any:
    if not code_policy.custom_code_allowed():
        raise TargetError(NO_CODE)
    # appended after the user's code, so that its line numbers stay right
    out = await sandbox.run_code(f"{code}\n\n_result = {function}({arguments})", data)
    logs = out.get("logs") or ""
    # the sandbox keeps the end: its first line may start inside a key, which no redaction would know
    seen.logs += logs.partition("\n")[2] if out.get("logs_truncated") else logs
    if "error" not in out:
        return out["result"]
    last = code.count("\n") + 1
    words = out["error"].replace("Metric code", "Adapter code").replace("metric code", "adapter code").replace("metric sandbox", "sandbox")
    words = re.sub(r" \(line (\d+)\)", lambda found: found[0] if int(found[1]) <= last else "", words)  # not a line of the footer
    raise TargetError(f"{function} failed: {words}")


async def build_request(code: str, turn: Turn, key_header: str, seen: Seen) -> tuple[Any, dict[str, str]]:
    out = await _call(code, "build_request", "data['turn']", {"turn": turn}, seen)
    headers = (out.get("headers") or {}) if isinstance(out, dict) else None
    if not isinstance(out, dict) or "body" not in out or not isinstance(headers, dict):
        raise TargetError("build_request must return {\"body\": ..., \"headers\": {name: value}}; headers may be left out")
    if problem := header_problem(headers, key_header):
        raise TargetError(f"build_request: {problem}")
    try:
        json.dumps(out["body"], allow_nan=False, ensure_ascii=False).encode()
    except ValueError:
        raise TargetError("build_request returned a body that is not JSON") from None
    return out["body"], headers


async def parse_response(code: str, status: int, headers: dict[str, str], body: Any, seen: Seen) -> dict[str, Any]:
    out = await _call(code, "parse_response", "data['status'], data['headers'], data['body']", {"status": status, "headers": headers, "body": body}, seen)
    if not isinstance(out, dict) or not (out.get("error") or isinstance(out.get("content"), str)):
        raise TargetError("parse_response must return {\"content\": str, \"tool_calls\": list, \"error\": str}; the last two may be left out")
    return out
