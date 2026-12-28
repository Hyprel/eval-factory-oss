# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""when metric code hits a limit or a blocked builtin, the message says which and gives its value.

Runs in the local sandbox (no SANDBOX_URL), as the other code-metric tests do."""
import signal

import pytest
from app.config import settings
from app.eval import sandbox
from app.eval.sandbox import run_code


async def _err(code: str, monkeypatch) -> str:
    monkeypatch.setattr(settings, "allow_custom_code", True)
    monkeypatch.setattr(settings, "sandbox_url", "")
    out = await run_code(code, {"transcript_json": []})
    assert "error" in out, out
    return out["error"]


async def test_memory_error_names_the_memory_limit(monkeypatch):
    err = await _err("x = 1\nraise MemoryError()", monkeypatch)
    assert "memory limit (512 MB)" in err and "line 2" in err
    assert not err.startswith("MemoryError")


async def test_open_and_other_blocked_builtins_say_they_are_unavailable(monkeypatch):
    err = await _err("_result = open('/etc/hosts').read()", monkeypatch)
    assert "open()" in err and "not available in metric code" in err and "NameError" not in err
    err = await _err("_result = eval('1')", monkeypatch)
    assert "eval()" in err and "not available" in err
    # a name the code simply got wrong is still reported as such
    err = await _err("_result = totally_undefined", monkeypatch)
    assert "totally_undefined" in err


@pytest.mark.alone  # 5 s of CPU inside a 10 s wall limit: needs at least half a core
async def test_busy_loop_names_the_cpu_limit_only(monkeypatch):
    err = await _err("while True:\n    pass", monkeypatch)
    assert "CPU time limit (5 s)" in err and "memory" not in err


def test_signals_map_to_the_limit_that_was_hit():
    assert "CPU time limit (5 s)" in sandbox.stopped_message(signal.SIGXCPU)
    assert "memory limit (512 MB)" in sandbox.stopped_message(signal.SIGKILL)
    assert "signal" in sandbox.stopped_message(signal.SIGSEGV)
