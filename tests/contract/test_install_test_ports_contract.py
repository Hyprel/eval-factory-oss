# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The port selfhost/scripts/install_test.py gives an install. It is chosen when the install is described and bound up to
minutes later, so it comes from 30000-32767, which the system never hands out by itself (the Mac: 49152 on, Colima's VM:
32768 on)."""
import errno
import importlib.util
import signal
import socket
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "selfhost" / "scripts"
FIRST, LAST = 30000, 32767
SIZE = LAST - FIRST + 1


@pytest.fixture
def install_test(monkeypatch):
    """A copy of the script of this test's own: what one has given out, it gives to no other."""
    monkeypatch.syspath_prepend(str(SCRIPTS))
    spec = importlib.util.spec_from_file_location("install_test_ports", SCRIPTS / "install_test.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


class StillLooking(BaseException):
    """Not an Exception, so that nothing takes it for the script's own way of stopping."""


@contextmanager
def at_most(seconds: int):
    def stop(*_):
        raise StillLooking(f"free_port() had not returned after {seconds} s")

    before = signal.signal(signal.SIGALRM, stop)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, before)


def drawn(free_port) -> tuple[list[int], str | None]:
    """Every port it gives until it stops, and what it says then; None if it never stops."""
    given: list[int] = []
    with at_most(60):
        for _ in range(SIZE + 1):
            try:
                given.append(free_port())
            except (Exception, SystemExit) as stopped:
                return given, str(stopped)
    return given, None


def assert_from_the_range_each_once(given: list[int]):
    outside = [p for p in given if not FIRST <= p <= LAST]
    assert not outside, f"{len(outside)} ports outside {FIRST}-{LAST}, the first of them {outside[:5]}"
    assert len(set(given)) == len(given), "a port came twice"


def held_ports(count: int) -> list[socket.socket]:
    """Listeners on `count` ports spread over the range."""
    held: list[socket.socket] = []
    for port in range(FIRST, LAST + 1, SIZE // count):
        listener = socket.socket()
        try:
            listener.bind(("127.0.0.1", port))
            listener.listen()
        except OSError:  # someone else's, so it is taken all the same
            listener.close()
            continue
        held.append(listener)
    return held


def test_every_port_of_the_range_is_given_once_none_that_is_taken_and_then_it_says_so(install_test):
    held = held_ports(50)
    try:
        taken = {listener.getsockname()[1] for listener in held}
        given, said = drawn(install_test.free_port)
    finally:
        for listener in held:
            listener.close()
    assert_from_the_range_each_once(given)
    assert not taken & set(given), f"ports somebody listens on were given: {sorted(taken & set(given))}"
    assert len(given) > SIZE - len(taken) - 200, f"only {len(given)} of the {SIZE - len(taken)} free ports were given"
    assert said is not None, "it never stops"
    assert "port" in said.lower(), f"it stops without saying that no port is left: {said!r}"


def test_with_every_port_of_the_range_taken_it_stops_and_says_so(install_test, monkeypatch):
    class Taken(socket.socket):
        def bind(self, address):
            if FIRST <= address[1] <= LAST:
                raise OSError(errno.EADDRINUSE, "Address already in use")
            super().bind(address)

    monkeypatch.setattr(socket, "socket", Taken)
    given, said = drawn(install_test.free_port)
    assert not given, f"with the whole range taken it gave {given[:5]}"
    assert said is not None and "port" in said.lower(), f"it stops without saying that no port is left: {said!r}"


def test_two_runs_do_not_walk_the_range_in_the_same_order():
    """A leftover on one port must not be met by every run."""
    script = "import install_test; print(*[install_test.free_port() for _ in range(20)])"
    runs = [[int(p) for p in subprocess.run([sys.executable, "-c", script], cwd=SCRIPTS, check=True, capture_output=True, text=True,
                                            timeout=60).stdout.split()] for _ in range(2)]
    for given in runs:
        assert len(given) == 20
        assert_from_the_range_each_once(given)
    assert runs[0] != runs[1], f"both runs got {runs[0]}"
