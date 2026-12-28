# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""What one run of metric code sees and what it answers. Stdlib only.

The one file that the sandbox service (sandbox/, where it is /sandbox/runner.py) and the developer's local subprocess
(sandbox.py) share, so that the builtins, `call`, `logs`, `traceback`, the limits and their messages cannot differ.

The restricted builtins and import table below are defence in depth, not the boundary: Python cannot be sandboxed
from inside (`().__class__.__base__.__subclasses__()` and any function's `__globals__` lead back to the real
builtins). The boundary is the process around this one: a rule process of the sandbox service under its seccomp
filter (sandbox/jail.py), or the local subprocess on a developer machine.

Imported modules reach metric code as filtered copies: only public names, and no modules other than their own
submodules. That closes the obvious doors (`random._os`, `typing.sys`, `json.__builtins__`).

Run as a script (the local path): reads {code, data} on stdin, writes the reply to stdout; what the code prints goes
to stderr as it is printed, so that a run that is killed still has its logs. `rule_result` turns the two into the
RuleResult the app gets.
"""
import builtins
import io
import json
import os
import re
import signal
import sys
import traceback
import types
from collections.abc import Mapping, Sequence
from typing import Any

ALLOWED = {
    "json", "re", "math", "statistics", "datetime", "collections", "itertools", "functools", "string",
    "difflib", "decimal", "fractions", "random", "typing", "textwrap", "unicodedata", "operator", "time", "copy",
}
_real_import = builtins.__import__

# imported behind the scenes by allowed modules and by Python itself (datetime.strptime needs _strptime, arithmetic on
# very large integers _pylong); handed over unfiltered
_IMPLICIT = {"_strptime", "_pylong"}
_KEEP = {"__name__", "__doc__", "__all__"}
_public_copies: dict[str, types.ModuleType] = {}

# Limits of one run, and of one batch of runs.
CPU_S = 5
MEMORY_MB = 512
TIMEOUT_S = 10
BATCH_S = 60
QUEUE_WAIT_S = 60  # how long a request waits for its first worker
LATE_S = 10  # how far past TIMEOUT_S the service lets a session be with a rule's result before it gives up on it
# The longest the service may take, queueing included: it waits for the first worker, then starts rules for at most
# BATCH_S + QUEUE_WAIT_S, and the last one started has TIMEOUT_S + LATE_S.
RUN_WORST_S = QUEUE_WAIT_S + TIMEOUT_S + LATE_S
BATCH_WORST_S = QUEUE_WAIT_S + (BATCH_S + QUEUE_WAIT_S) + TIMEOUT_S + LATE_S
MAX_RULES = 200
MAX_OUTPUT = 1024 * 1024  # the reply: result, explanation, evidence
LOG_CHARS = 16_000
TRACEBACK_CHARS = 4_000
MAX_DEPTH = 100  # of a reply's JSON: deeper, and it could not be sent on inside another answer
_SOURCE = "<metric>"


def _public(mod: types.ModuleType) -> types.ModuleType:
    """A copy of `mod` holding its public names; submodules are included as copies of their own."""
    name = mod.__name__
    safe = _public_copies.get(name)
    if safe is None:
        safe = _public_copies[name] = types.ModuleType(name)
    for key, value in list(vars(mod).items()):
        if key.startswith("_") and key not in _KEEP:
            continue
        if isinstance(value, types.ModuleType):
            if value.__name__.startswith(name + "."):
                setattr(safe, key, _public(value))
            continue
        setattr(safe, key, value)
    return safe


BLOCKED = ("open", "exec", "eval", "compile", "input", "breakpoint", "exit", "quit", "help")
_BLOCKED_WHY = {
    "open": "metric code cannot read or write files; everything about the call is in `data`",
    "input": "metric code cannot ask for input; everything about the call is in `data`",
}


def describe_error(exc: BaseException, line: int | None) -> str:
    """The message a metric author sees: limits and blocked builtins in plain words, else the exception."""
    where = f" (line {line})" if line else ""
    if isinstance(exc, MemoryError):
        return f"Metric code ran out of memory: it needed more than the memory limit ({MEMORY_MB} MB){where}. Work on less data at once."
    if isinstance(exc, NameError) and getattr(exc, "name", None) in BLOCKED:
        name = exc.name
        why = _BLOCKED_WHY.get(name, "it is switched off in the sandbox")
        return f"{name}() is not available in metric code{where}: {why}."
    return f"{type(exc).__name__}: {exc}{where}"


def stopped_message(signum: int) -> str:
    """Why the system stopped a run, from the signal. The CPU limit's soft value sends SIGXCPU; a SIGKILL
    with no timeout of ours is the kernel reclaiming memory."""
    if signum == signal.SIGXCPU:
        return f"Metric code was stopped: it used up the CPU time limit ({CPU_S} s). Look for a loop that never ends or work that grows too fast."
    if signum == signal.SIGKILL:
        return f"Metric code was stopped by the system, most likely for going over the memory limit ({MEMORY_MB} MB). Work on less data at once."
    return f"Metric code was stopped by signal {signum}"


def _guarded_import(name: str, globals: Mapping[str, object] | None = None, locals: Mapping[str, object] | None = None, fromlist: Sequence[str] = (), level: int = 0):
    if name in _IMPLICIT:
        return _real_import(name, globals, locals, fromlist, level)
    if level or name.split(".")[0] not in ALLOWED:
        raise ImportError(f"import of '{name}' is not allowed in metric code")
    return _public(_real_import(name, globals, locals, fromlist, level))


class _Record(dict):
    """A read-only dict whose keys are attributes too: `turn.text` and `turn["text"]`."""

    __slots__ = ()

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def __reduce__(self) -> tuple[type, tuple[dict[str, Any]]]:  # a copy is an ordinary dict
        return dict, (dict(self),)

    def _read_only(self, *args: object, **kwargs: object):
        raise TypeError("`call` is read-only")

    __setattr__ = __delattr__ = __setitem__ = __delitem__ = __ior__ = _read_only  # pyright: ignore[reportAssignmentType]
    clear = pop = popitem = setdefault = update = _read_only  # pyright: ignore[reportAssignmentType]


_ROLES = {"agent": "agent", "caller": "customer", "human_agent": "human_agent"}


def _dict(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list(value: object) -> list[Any]:
    return value if isinstance(value, list) else []


def _seconds(value: object) -> float | None:
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


class Call(_Record):
    """`call`, beside `data`: the conversation as metric code usually wants it. Built from `data` alone."""

    __slots__ = ()

    def __init__(self, data: object):
        data = _dict(data)
        turns = tuple(
            _Record(index=i, role=_ROLES[t["role"]], text=str(t.get("content") or ""), start=_seconds(t.get("start_time")), end=_seconds(t.get("end_time")))
            for i, t in enumerate(_list(data.get("transcript_json")))
            if isinstance(t, dict) and isinstance(t.get("role"), str) and t["role"] in _ROLES
        )
        tools = tuple(
            _Record(name=c.get("name"), arguments=c.get("arguments"), result=c.get("result"),
                    is_error=bool(c.get("is_error")), start=_seconds(c.get("time")))
            for c in _list(data.get("tool_calls"))
            if isinstance(c, dict)
        )
        super().__init__(
            turns=turns,
            agent_turns=tuple(t for t in turns if t["role"] == "agent"),
            customer_turns=tuple(t for t in turns if t["role"] == "customer"),
            tool_calls=tools,
            duration=data.get("call_duration"),
            end_reason=data.get("call_end_reason") or "",
            channel="text" if data.get("mode") == "text" else "voice",
            metadata=_Record(_dict(data.get("metadata"))),
            variables=_Record(_dict(data.get("dynamic_variables"))),
            agent_prompt=data.get("agent_prompt") or "",
            extracted=_Record(_dict(data.get("extracted"))),  # the fields of an extract_code metric; empty for any other
            _metrics=_dict(data.get("metrics")),
        )

    def tools(self, name: str) -> tuple[_Record, ...]:
        return tuple(c for c in self["tool_calls"] if c["name"] == name)

    def find(self, pattern: str, role: str | None = None) -> tuple[_Record, ...]:
        wanted = re.compile(pattern, re.IGNORECASE)
        return tuple(t for t in self["turns"] if (role is None or t["role"] == role) and wanted.search(t["text"]))

    def quote(self, turn: Mapping[str, object]) -> dict[str, object]:
        s = int(_seconds(turn["start"]) or 0)
        return {"timestamp": f"{s // 60:02d}:{s % 60:02d}", "quote": turn["text"]}

    def metric(self, slug: str):
        found = self["_metrics"].get(slug)
        if not isinstance(found, dict):
            return None
        return _Record({key: found.get(key) for key in ("value", "passed", "status", "explanation")})


def _metric_frames(exc: BaseException) -> list[tuple[int, str]]:
    """(line, function) of the frames that are in the metric's own code."""
    found, tb = [], exc.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code.co_filename == _SOURCE:
            found.append((tb.tb_lineno or 0, tb.tb_frame.f_code.co_name))
        tb = tb.tb_next
    return found


def metric_traceback(exc: BaseException, code: str) -> str:
    """Python's traceback, of the metric's own frames only: no path or frame of ours."""
    lines = code.splitlines()
    frames = ""
    for line, name in _metric_frames(exc):
        frames += f'  File "{_SOURCE}", line {line}, in {name}\n'
        if 0 < line <= len(lines):
            frames += f"    {lines[line - 1].strip()}\n"
    if not frames and not (isinstance(exc, SyntaxError) and exc.filename == _SOURCE):  # its place is in the message
        return ""
    return ("Traceback (most recent call last):\n" + frames + "".join(traceback.format_exception_only(exc)))[-TRACEBACK_CHARS:]


def run_rule(code: str, data: object, call: Call) -> bytes:
    """Runs the code here and now and answers the reply as JSON. What it prints goes to sys.stdout."""
    safe = {k: getattr(builtins, k) for k in dir(builtins) if k not in {*BLOCKED, "__import__"}}
    safe["__import__"] = _guarded_import
    env = {"__builtins__": safe, "data": data, "call": call}
    try:
        try:
            exec(compile(code, _SOURCE, "exec", dont_inherit=True), env)  # noqa: S102 - this process is the sandbox
            if "_result" not in env:
                out = {"error": "The code must assign `_result`."}
            else:
                out = {
                    "result": env["_result"],
                    "explanation": str(env.get("_explanation", "")),
                    "evidence": env.get("_evidence") or [],
                    "applicable": bool(env.get("_applicable", True)),
                }
        except BaseException as exc:  # noqa: BLE001 - report everything back to the parent
            if isinstance(exc, MemoryError):
                traceback.clear_frames(exc.__traceback__)  # let go of what filled the memory before saying so
                env.clear()
            frames = _metric_frames(exc)
            out = {"error": describe_error(exc, frames[-1][0] if frames else None), "traceback": metric_traceback(exc, code)}
        return json.dumps(out, default=str).encode()
    except BaseException as exc:  # noqa: BLE001 - a result that cannot be written down
        return json.dumps({"error": f"Metric code crashed: {type(exc).__name__}"}).encode()


class LogWriter(io.TextIOBase):
    """sys.stdout and sys.stderr of a run: every write goes straight to `fd`, where it outlives the process."""

    encoding = "utf-8"

    def __init__(self, fd: int):
        self.fd = fd

    def writable(self) -> bool:
        return True

    def fileno(self) -> int:
        return self.fd

    def write(self, text: str) -> int:
        raw = memoryview(str.encode(text, "utf-8", "replace"))
        while raw:
            raw = raw[os.write(self.fd, raw):]
        return len(text)


class LogTail:
    """The end of what a run printed, whatever it printed before."""

    KEEP = LOG_CHARS * 4  # bytes: a character is at most four

    def __init__(self):
        self.tail = bytearray()
        self.cut = False

    def feed(self, chunk: bytes) -> None:
        self.tail += chunk
        if len(self.tail) > self.KEEP:
            del self.tail[: -self.KEEP]
            self.cut = True

    def read(self) -> tuple[str, bool]:
        text = self.tail.decode(errors="replace")
        return text[-LOG_CHARS:], self.cut or len(text) > LOG_CHARS


def failed(error: str, logs: str = "", truncated: bool = False, trace: str = "") -> dict[str, Any]:
    return {"error": error, "logs": logs, "logs_truncated": truncated, "traceback": trace}


def _too_deep(value: object) -> bool:
    stack = [(value, 1)]
    while stack:
        item, depth = stack.pop()
        if isinstance(item, (dict, list)):
            if depth > MAX_DEPTH:
                return True
            stack.extend((child, depth + 1) for child in (item.values() if isinstance(item, dict) else item))
    return False


def rule_result(reply: bytes, log: LogTail, *, exit_code: int, cpu_s: float = 0, timed_out: bool = False, too_big: bool = False) -> dict[str, Any]:
    """The RuleResult of a finished run. `reply` is what the run wrote, which is whatever its code wanted: only the
    fields a result has are taken from it, and `logs` never."""
    logs, truncated = log.read()
    if timed_out:
        return failed(f"Metric code timed out after {TIMEOUT_S}s", logs, truncated)
    if too_big:
        return failed(f"Metric code produced more than {MAX_OUTPUT // 1024} KB of output", logs, truncated)
    if exit_code < 0:  # the CPU limit's hard value is a SIGKILL too, should the code have caught SIGXCPU
        signum = signal.SIGXCPU if -exit_code == signal.SIGKILL and cpu_s >= CPU_S else -exit_code
        return failed(stopped_message(signum), logs, truncated)
    if exit_code or not reply.strip():  # a run that did not end well has no result, whatever it wrote before
        return failed(f"Metric code crashed: it ended with status {exit_code} and no result", logs, truncated)
    try:
        value = json.loads(reply)
        if not isinstance(value, dict) or _too_deep(value):
            raise ValueError
    except (ValueError, RecursionError):
        return failed("Metric code produced unreadable output", logs, truncated)
    if "error" in value or "result" not in value:
        trace = value.get("traceback")
        return failed(str(value.get("error") or "Metric code produced unreadable output"), logs, truncated,
                      trace[-TRACEBACK_CHARS:] if isinstance(trace, str) else "")
    evidence = value.get("evidence")
    return {
        "result": value["result"],
        "explanation": str(value.get("explanation") or ""),
        "evidence": evidence if isinstance(evidence, list) else [],
        "applicable": bool(value.get("applicable", True)),
        "logs": logs,
        "logs_truncated": truncated,
    }


def main() -> None:
    payload = json.loads(sys.stdin.read())
    out = os.fdopen(os.dup(1), "wb")
    sys.stdout = sys.stderr = sys.__stdout__ = sys.__stderr__ = LogWriter(2)
    out.write(run_rule(payload["code"], payload["data"], Call(payload["data"])))
    out.close()


if __name__ == "__main__":
    main()
