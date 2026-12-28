# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""b2_2_child, and one thing more: $STUCK="module:function" turns a function that a job runs in a thread into one that
goes on until the file $STUCK_RELEASE exists. A thread cannot be cancelled, so this is what a slow database looks like.
With $PHONE_RELEASE, a test call goes on until that file exists, and then nobody answers. The worker starts no nightly
`retention` of its own: see `no_nightly_run`."""
import asyncio
import importlib
import os
import sys
import time
from pathlib import Path

import b2_2_child


def stick() -> None:
    target = os.environ.get("STUCK")
    if not target:
        return
    module_name, _, name = target.partition(":")
    release = Path(os.environ["STUCK_RELEASE"])

    def note(what: str) -> None:
        with b2_2_child.CALLS.open("a") as f:
            f.write(f"{what} {name}\n")

    def stuck(*args: object, **kwargs: object) -> object:
        note("thread-began")
        while not release.exists():
            time.sleep(0.05)
        note("thread-ended")
        return {"replayed": 0, "stored": 0, "failed": 0, "skipped": 0} if name == "replay_unstored" else 0

    setattr(importlib.import_module(module_name), name, stuck)


def slow_phone() -> None:
    release = os.environ.get("PHONE_RELEASE")
    if not release:
        return
    from app import voicesim

    async def place_call(key: object, target: str, caller: object, **kwargs: object) -> None:
        await b2_2_child.called("phone", target)
        while not Path(release).exists():
            await asyncio.sleep(0.05)
        raise voicesim.VoiceSimError("nobody answered")

    voicesim.place_call = place_call


def no_nightly_run() -> None:
    """The job library queues `retention` itself at 02:00 UTC, also for a worker that boots up to ten minutes later. That run
    would have the shortened limit and the stand-ins meant for the one a test defers, so what a test saw would depend on the
    hour. The other periodic jobs come round every few minutes, at any hour, and stay."""
    from app import tasks

    periodic = tasks.app.periodic_registry.periodic_tasks
    nightly = [key for key in periodic if key[0] == "retention"]
    assert nightly, "`retention` is not registered as a periodic job any more: this harness has to keep it from starting"
    for key in nightly:
        del periodic[key]


if __name__ == "__main__":
    from app.worker import main

    b2_2_child.stay_inside()
    stick()  # first: `app.tasks`, which the stand-ins import, keeps some of these functions from the moment it is imported
    b2_2_child.stand_ins()
    no_nightly_run()
    slow_phone()
    sys.exit(main())
