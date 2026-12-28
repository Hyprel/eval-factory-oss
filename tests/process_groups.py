# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Killing a test's process together with what it started."""
import contextlib
import os
import signal
import subprocess


def kill_group(process: subprocess.Popen) -> None:
    """kill -9 to the group of a process started with `start_new_session=True`.

    macOS answers EPERM, not ESRCH, when all that is left of a group has ended and is not reaped yet. That is let pass
    only once the process has ended: one that goes on running raises the error."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError as refused:
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(5)  # it can refuse a moment before the process can be reaped
        if process.returncode is None:
            raise refused
