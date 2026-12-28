# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""An event loop whose clock jumps to the next timer instead of waiting for it, for tests of deadlines and timeouts.

`run(main)` runs `main()` to the end on such a loop and returns (its result, the seconds that passed on the loop's
clock). `asyncio.sleep` and `asyncio.wait_for` see the jump; `time.monotonic()` does not, so code under test that reads
it needs the test to point it at `asyncio.get_running_loop().time()`.

Only for code that waits on timers. Anything that waits on a socket or a thread would find the clock already moved on."""
import asyncio
from collections.abc import Callable, Coroutine
from typing import TypeVar

T = TypeVar("T")


class _Loop(asyncio.SelectorEventLoop):
    _now = 0.0

    def time(self) -> float:
        return self._now

    def _run_once(self) -> None:
        if not self._ready:  # nothing to run until the next timer is due: skip to it
            due = [t._when for t in self._scheduled if not t._cancelled]
            if due:
                self._now = max(self._now, min(due))
        super()._run_once()


def run(main: Callable[[], Coroutine[object, object, T]]) -> tuple[T, float]:
    with asyncio.Runner(loop_factory=_Loop) as runner:
        result = runner.run(main())
        return result, runner.get_loop().time()
