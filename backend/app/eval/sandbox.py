# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Runs user-written metric code out of process.

A RuleResult is {result, explanation, evidence, applicable} or {error, traceback}, always with logs (what the code
printed) and logs_truncated. Two paths, with one runner between them (sandbox_runner.py: builtins, `call`, limits,
logs, traceback):

- SANDBOX_URL set: POST to the `sandbox` service (sandbox/server.py, the compose file), which runs each rule in a
  process that can do nothing but compute, in a container with no secrets and no route out. This is the only way a
  server with ENV=production or selfhost runs metric code, the library's included (code_policy.sandbox_missing).
- unset (developer machines and tests only): a local child process per rule with no environment and no site
  packages; CPU, memory and file-size limits; the restricted builtins/import table; and on macOS a seatbelt profile
  that denies network, writes, process creation and reads of the user's home. On Linux this local path does not
  isolate code from the API's environment or network.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import tempfile
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import httpx

from . import sandbox_runner as runner
from .sandbox_runner import CPU_S, MEMORY_MB, TIMEOUT_S, stopped_message

__all__ = ["CPU_S", "MAX_PAYLOAD", "MEMORY_MB", "TENANT", "TIMEOUT_S", "run_batch", "run_code", "stopped_message"]

RUNNER = Path(__file__).with_name("sandbox_runner.py")
# The sandbox service's limit on a request body (sandbox/server.py), and how much longer than its worst case to wait, so
# that results it has are never thrown away.
MAX_PAYLOAD = 4 * 1024 * 1024
SPARE_S = 10
# Who the run is for (the project id), so the sandbox can share its workers fairly. Set by eval/engine.py.
TENANT: ContextVar[str] = ContextVar("sandbox_tenant", default="")
_PY = os.path.realpath(sys.executable)
_SANDBOX_EXEC = shutil.which("sandbox-exec") if sys.platform == "darwin" else None


def _profile() -> str:
    home = str(Path.home())
    allow = [sys.base_prefix, os.path.dirname(_PY), str(RUNNER.parent)]
    rules = [
        "(version 1)",
        "(allow default)",
        "(deny network*)",
        "(deny file-write*)",
        '(allow file-write* (literal "/dev/null") (literal "/dev/stdout") (literal "/dev/stderr"))',
        "(deny process-fork)",
        f'(deny file-read* (subpath "{home}"))',
    ]
    rules += [f'(allow file-read* (subpath "{p}"))' for p in allow]
    # path traversal needs metadata on parent directories
    rules.append(f'(allow file-read-metadata (subpath "{home}"))')
    return "\n".join(rules)


def _limits() -> None:
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (CPU_S, CPU_S + 1))  # SIGXCPU at the soft limit names the CPU
    resource.setrlimit(resource.RLIMIT_FSIZE, (1_000_000, 1_000_000))
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    except (ValueError, OSError):
        pass
    if sys.platform != "darwin":
        try:
            resource.setrlimit(resource.RLIMIT_AS, (MEMORY_MB * 1024 * 1024, MEMORY_MB * 1024 * 1024))
        except (ValueError, OSError):
            pass


def _refusal(code: str) -> str:
    """Why this server does not run `code`, or ""."""
    from .code_policy import may_run, refused_message, sandbox_missing

    return refused_message() if sandbox_missing() or not may_run(code) else ""


async def run_code(code: str, data: dict[str, Any]) -> dict[str, Any]:
    """Returns the RuleResult. An error that is the sandbox's, not the code's (unreachable, refused the input,
    unreadable answer), also carries `unavailable: True`."""
    from ..config import settings

    if refusal := _refusal(code):
        return runner.failed(refusal)
    payload = json.dumps({"code": code, "data": data}, default=str).encode()
    if settings.sandbox_url.strip():
        return await _run_remote(settings.sandbox_url.strip(), settings.sandbox_token.strip(), payload)
    return await _run_local(payload)


async def run_batch(rules: Mapping[str, str], data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """run_code for many rules on one conversation, in one request: `rules` is {key: code}, and the answer has the
    same keys, always all of them. No rule sees what another does."""
    from ..config import settings

    out: dict[str, dict[str, Any]] = {}
    allowed: dict[str, str] = {}
    for key, code in rules.items():
        if refusal := _refusal(code):
            out[key] = runner.failed(refusal)
        else:
            allowed[key] = code
    url = settings.sandbox_url.strip()
    keys = list(allowed)
    loop = asyncio.get_running_loop()
    for first in range(0, len(keys), runner.MAX_RULES):
        chunk = keys[first:first + runner.MAX_RULES]
        if url:
            out.update(await _batch_remote(url, settings.sandbox_token.strip(), chunk, allowed, data))
            continue
        deadline = loop.time() + runner.BATCH_S
        for key in chunk:
            if loop.time() >= deadline:
                out[key] = _unavailable("Not run: the batch ran out of time")
            else:
                out[key] = await _run_local(json.dumps({"code": allowed[key], "data": data}, default=str).encode())
    return {key: out[key] for key in rules}


def _unavailable(error: str) -> dict[str, Any]:
    return {**runner.failed(error), "unavailable": True}


def _is_result(body: object) -> bool:
    return isinstance(body, dict) and ("error" in body or "result" in body)


async def _post(url: str, token: str, path: str, payload: bytes, wait_s: float) -> tuple[dict[str, Any] | None, str]:
    """The service's answer, or None and why there is none."""
    from .. import outbound

    if len(payload) > MAX_PAYLOAD:
        return None, f"Metric input is larger than the sandbox accepts ({MAX_PAYLOAD // (1024 * 1024)} MB)"
    headers = {"Content-Type": "application/json", "X-Sandbox-Tenant": TENANT.get() or "-"}
    if token:
        headers["X-Sandbox-Token"] = token
    try:
        async with outbound.internal_client(timeout=httpx.Timeout(wait_s, connect=5)) as client:
            r = await client.post(url.rstrip("/") + path, content=payload, headers=headers)
    except httpx.HTTPError as exc:
        return None, f"The metric sandbox did not answer ({type(exc).__name__})"
    try:
        body = r.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        return None, f"The metric sandbox answered HTTP {r.status_code} without a result"
    if r.status_code != 200:
        return None, str(body.get("error") or f"The metric sandbox answered HTTP {r.status_code}")
    return body, ""


async def _run_remote(url: str, token: str, payload: bytes) -> dict[str, Any]:
    body, why = await _post(url, token, "/run", payload, runner.RUN_WORST_S + SPARE_S)
    if body is None:
        return _unavailable(why)
    return body if _is_result(body) else _unavailable("The metric sandbox returned an unreadable result")


async def _batch_remote(url: str, token: str, keys: list[str], rules: Mapping[str, str], data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    payload = json.dumps({"data": data, "rules": [{"id": key, "code": rules[key]} for key in keys]}, default=str).encode()
    body, why = await _post(url, token, "/batch", payload, runner.BATCH_WORST_S + SPARE_S)
    results = body.get("results") if body is not None else None
    if not isinstance(results, dict):
        why = why or "The metric sandbox returned an unreadable result"
        return {key: _unavailable(why) for key in keys}
    return {key: results[key] if _is_result(results.get(key)) else _unavailable("The metric sandbox returned an unreadable result") for key in keys}


async def _pump(stream: asyncio.StreamReader, feed: Callable[[bytes], None]) -> None:
    while chunk := await stream.read(65536):
        feed(chunk)


async def _run_local(payload: bytes) -> dict[str, Any]:
    cmd = [_PY, "-I", "-S", "-B", str(RUNNER)]
    if _SANDBOX_EXEC:
        cmd = [_SANDBOX_EXEC, "-p", _profile(), *cmd]
    workdir = tempfile.mkdtemp(prefix="metric-")
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=workdir,
            env={"PATH": "/usr/bin:/bin", "LANG": "en_US.UTF-8"},
            preexec_fn=_limits,
        )
        assert proc.stdin and proc.stdout and proc.stderr
        reply, log = bytearray(), runner.LogTail()
        timed_out = too_big = False

        def keep(chunk: bytes) -> None:
            nonlocal too_big
            if len(reply) <= runner.MAX_OUTPUT:
                reply.extend(chunk)
            if len(reply) > runner.MAX_OUTPUT and not too_big:
                too_big = True
                proc.kill()

        pumps = [asyncio.create_task(_pump(proc.stdout, keep)), asyncio.create_task(_pump(proc.stderr, log.feed))]

        async def finished() -> None:
            assert proc.stdin
            try:
                proc.stdin.write(payload)
                await proc.stdin.drain()
                proc.stdin.close()
            except (BrokenPipeError, ConnectionResetError):
                pass
            await proc.wait()

        try:
            await asyncio.wait_for(finished(), timeout=TIMEOUT_S)
        except asyncio.TimeoutError:
            timed_out = True
        finally:  # also when the caller gave up (a deadline): don't leave the run behind
            if proc.returncode is None:
                proc.kill()
        await proc.wait()
        await asyncio.wait(pumps, timeout=2)  # something it left behind may still hold the pipes
        for pump in pumps:
            pump.cancel()
        return runner.rule_result(bytes(reply), log, exit_code=proc.returncode or 0, timed_out=timed_out, too_big=too_big)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
