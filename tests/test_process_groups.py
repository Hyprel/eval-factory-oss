# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""tests/process_groups.py, which the tests with processes of their own clean up with."""
import os
import subprocess
import sys
import time

import pytest
from process_groups import kill_group


def start(code: str) -> subprocess.Popen:
    made = subprocess.Popen([sys.executable, "-c", f"print(flush=True); {code}"], stdout=subprocess.PIPE, start_new_session=True)
    made.stdout.readline()
    return made


def test_a_group_with_only_an_unreaped_process_is_no_error():
    with start("pass") as ended:
        time.sleep(0.5)  # ended, and nobody has waited for it
        kill_group(ended)
        assert ended.wait(5) == 0


def test_a_running_process_is_killed():
    with start("import time; time.sleep(30)") as running:
        kill_group(running)
        assert running.wait(5) == -9


def test_a_refused_kill_of_a_running_process_is_an_error(monkeypatch):
    with start("import time; time.sleep(30)") as running:
        def refuse(group, number):
            raise PermissionError(1, "Operation not permitted")

        monkeypatch.setattr(os, "killpg", refuse)
        monkeypatch.setattr(running, "wait", lambda timeout=None: (_ for _ in ()).throw(subprocess.TimeoutExpired("x", timeout)))
        with pytest.raises(PermissionError):
            kill_group(running)
        monkeypatch.undo()
        running.kill()
