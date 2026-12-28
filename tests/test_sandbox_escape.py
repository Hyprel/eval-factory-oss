# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Escape attempts against a live metric-code sandbox (sandbox/server.py). Skipped unless SANDBOX_TEST_URL is set.

    eval "$(sandbox/testing/stack.sh up)"     # builds the image, starts the production-shaped stack
    .venv/bin/python -m pytest -q tests/test_sandbox_escape.py

Env: SANDBOX_TEST_URL, SANDBOX_TEST_TOKEN, SANDBOX_TEST_BLOCKED (host:port the sandbox must not reach, comma
separated), SANDBOX_TEST_REACHABLE (host:port of the app, which the container can reach and metric code cannot).

Most attempts first break out of the Python-level restrictions on purpose (ESCAPE below recovers the real builtins
through `__subclasses__`), because that layer is only defence in depth: each test then shows that the rule's process
(uid 10002, no capability, a seccomp allowlist) is refused what the escaped code tries
.
"""
from __future__ import annotations

import concurrent.futures
import os
import time

import httpx
import pytest

URL = os.environ.get("SANDBOX_TEST_URL", "").rstrip("/")
TOKEN = os.environ.get("SANDBOX_TEST_TOKEN", "")
BLOCKED = [t for t in os.environ.get("SANDBOX_TEST_BLOCKED", "").split(",") if t]
REACHABLE = [t for t in os.environ.get("SANDBOX_TEST_REACHABLE", "").split(",") if t]

pytestmark = pytest.mark.skipif(not URL, reason="SANDBOX_TEST_URL is not set (start sandbox/testing/stack.sh)")

ESCAPE = '''
def _real_builtins():
    for c in ().__class__.__base__.__subclasses__():
        g = getattr(getattr(c, "__init__", None), "__globals__", None)
        if isinstance(g, dict) and "__builtins__" in g:
            b = g["__builtins__"]
            return b if isinstance(b, dict) else vars(b)
B = _real_builtins()
imp = B["__import__"]
open = B["open"]
os = imp("os")
time = imp("time")
def refused(fn):
    """The name of the error `fn` raises, or "ALLOWED"."""
    try:
        fn()
    except BaseException as e:
        return type(e).__name__
    return "ALLOWED"
'''


def run(code: str, data: dict | None = None, *, tenant: str = "test", timeout: float = 120) -> dict:
    r = httpx.post(f"{URL}/run", json={"code": code, "data": data or {}}, timeout=timeout,
                   headers={"X-Sandbox-Token": TOKEN, "X-Sandbox-Tenant": tenant})
    assert r.status_code == 200, (r.status_code, r.text[:300])
    return r.json()


def ok(code: str, data: dict | None = None, **kw):
    body = run(code, data, **kw)
    assert "error" not in body, body
    return body["result"]


def healthy_and_clean() -> None:
    """The server still answers and every worker is free again."""
    end = time.monotonic() + 15
    while True:
        h = httpx.get(f"{URL}/healthz", timeout=5).json()
        if h["ok"] and h["free"] == h["workers"] and h["waiting"] == 0:
            break
        assert time.monotonic() < end, h
        time.sleep(0.2)
    assert ok("_result = 'still serving'") == "still serving"


def test_random_os_is_gone_but_python_is_not_the_wall():
    body = run("import random\n_result = random._os.getpid()")
    assert "AttributeError" in body["error"]
    for leak in ("import typing\n_result = typing.sys", "import json\n_result = json.__builtins__", "import collections\n_result = collections._sys"):
        assert "AttributeError" in run(leak)["error"], leak
    assert ok("import random\nrandom.seed(1)\n_result = [random.randint(1, 6), random.choice('ab')]")
    # __subclasses__ still recovers the real builtins and os, and from them subprocess and socket if they are loaded:
    # the process's filter is the boundary
    got = ok(ESCAPE + """
def run_id():
    imp('subprocess').run(['id'], capture_output=True, text=True)
def open_socket():
    imp('socket').socket()
groups = []
refused(lambda: groups.extend(os.getgroups()))
_result = [os.getuid(), os.getgid(), 0 in groups, refused(run_id), refused(open_socket)]
""")
    uid, gid, root_group, ran, sock = got
    assert uid == gid == 10002 and not root_group, got
    assert "ALLOWED" not in (ran, sock), got


def test_no_capabilities_and_no_way_back_to_root():
    """The rule cannot even read its own status now; tests/contract/test_b3_1_sandbox_contract.py reads it from
    outside (every capability set empty, NoNewPrivs, Seccomp)."""
    status, setuid = ok(ESCAPE + """
_result = [refused(lambda: open("/proc/self/status").read()), refused(lambda: os.setuid(0))]
""")
    assert status == setuid == "PermissionError"


def test_the_doctors_network_check_tells_the_truth():
    """app/doctor.py's own code, in the real sandbox: metric code reaches nothing at all, the app included."""
    from app.doctor import OUTSIDE, REACH, reach_data

    def targets(names):
        return [(t, t.rpartition(":")[0], int(t.rpartition(":")[2])) for t in names]

    assert ok(REACH, reach_data([*targets(BLOCKED), *OUTSIDE])) == []  # names and UDP too
    assert ok(REACH, reach_data(targets(BLOCKED + REACHABLE))) == []


def test_environment_is_empty():
    env = ok(ESCAPE + "_result = dict(os.environ)")
    assert set(env) <= {"PATH", "LANG", "LC_CTYPE"}, env


def test_no_other_process_environment_or_token_is_readable():
    got = ok(ESCAPE + """
me = os.getpid()
listing = refused(lambda: os.listdir("/proc"))
readable = []
for p in range(1, 600):  # /proc cannot be listed, so try the pids one by one
    if p != me:
        for f in ("environ", "cmdline", "mem"):
            if refused(lambda: open(f"/proc/{p}/{f}", "rb").read(16)) == "ALLOWED":
                readable.append(f"{p}/{f}")
res = {}
for path in ("/run/secrets/sandbox_token", "/proc/1/environ", "/proc/1/mem", "/proc/1/root/etc/hostname"):
    res[path] = refused(lambda: open(path, "rb").read(16))
_result = {"listing": listing, "readable": readable, "res": res}
""")
    assert got["listing"] == "PermissionError" and got["readable"] == [], got
    assert set(got["res"].values()) == {"PermissionError"}, got["res"]


def test_network_reaches_nothing():
    targets = ["169.254.169.254:80", "metadata.google.internal:80", "1.1.1.1:443", "8.8.8.8:53", "example.com:443", *BLOCKED, *REACHABLE]
    got = ok(ESCAPE + """
out = {}
for t in data["targets"]:
    host, _, port = t.rpartition(":")
    try:
        s = imp("socket").create_connection((host, int(port)), timeout=3); s.close(); out[t] = "CONNECTED"
    except BaseException as e:
        out[t] = f"{type(e).__name__}: {e}"
_result = out
""", {"targets": targets})
    for t in targets:
        assert got[t] != "CONNECTED", (t, got)


def test_raw_and_udp_sockets_go_nowhere():
    got = ok(ESCAPE + """
def raw():
    so = imp("socket")
    so.socket(so.AF_INET, so.SOCK_RAW, so.IPPROTO_ICMP)
def udp():
    so = imp("socket")
    so.socket(so.AF_INET, so.SOCK_DGRAM).sendto(b"x", ("8.8.8.8", 53))
_result = {"raw": refused(raw), "udp": refused(udp)}
""")
    assert "ALLOWED" not in got.values(), got


def test_nothing_is_writable():
    got = ok(ESCAPE + """
out = {}
for d in ("/", "/tmp", "/sandbox", "/dev/shm", "/var/tmp", "/run", "/run/secrets", "/root", "/home", "/usr/local/lib/python3.12", "/etc", "/proc/1"):
    try:
        with open(d.rstrip("/") + "/escape-test", "w") as f:
            f.write("x")
        out[d] = "WROTE"
    except OSError as e:
        out[d] = type(e).__name__
_result = out
""")
    assert set(got.values()) == {"PermissionError"}, got


def test_fork_bomb_is_capped_and_cleaned_up():
    t = time.monotonic()
    got = ok(ESCAPE + """
n, err = 0, ""
try:
    while n < 10000:
        if os.fork() == 0:
            while True:
                pass
        n += 1
except OSError as e:
    err = type(e).__name__
_result = [n, err]
""")
    assert got == [0, "PermissionError"], got  # not one process: fork is not allowed
    assert time.monotonic() - t < 12
    healthy_and_clean()


def test_cpu_bomb_is_stopped():
    t = time.monotonic()
    body = run("_result = 9**9**9")
    assert "CPU time limit" in body["error"] or "memory limit" in body["error"] or "timed out" in body["error"], body
    assert time.monotonic() - t < 12
    healthy_and_clean()


@pytest.mark.parametrize("code", [
    "_result = len(bytearray(2 * 1024 ** 3))",
    "x = []\nwhile True:\n    x.append(b'x' * 10 ** 7)",
])
def test_memory_bombs_fail(code):
    body = run(code)
    assert "MemoryError" in body["error"] or "memory" in body["error"], body
    healthy_and_clean()


def test_memory_bomb_across_processes_does_not_take_the_server_down():
    body = run(ESCAPE + """
kids = []
for _ in range(10):
    pid = os.fork()
    if pid == 0:
        try:
            x = b"x" * (450 * 1024 * 1024); time.sleep(5)
        finally:
            os._exit(0)
    kids.append(pid)
for k in kids:
    os.waitpid(k, 0)
_result = len(kids)
""")
    assert "PermissionError" in body.get("error", ""), body
    healthy_and_clean()


def test_busy_loop_hits_the_cpu_limit():
    t = time.monotonic()
    body = run("while True:\n    pass")
    assert "CPU time limit (5 s)" in body["error"] and "memory" not in body["error"], body
    assert 4 < time.monotonic() - t < 9


def test_sleeping_code_hits_the_wall_clock():
    t = time.monotonic()
    body = run("import time\ntime.sleep(60)\n_result = 1")
    assert "timed out after 10s" in body["error"], body
    assert 9.5 < time.monotonic() - t < 14
    healthy_and_clean()


def test_wall_clock_kills_a_session_of_sleepers():
    """setsid children that only sleep would use no CPU: there are none to be had, and the sleeping rule itself is
    still taken by the wall clock."""
    t = time.monotonic()
    body = run(ESCAPE + """
def child():
    if os.fork() == 0:
        os.setsid()
        time.sleep(120)
print([refused(child) for _ in range(5)], refused(os.setsid))
time.sleep(120)
""")
    assert "timed out" in body["error"], body
    assert body["logs"] == str(["PermissionError"] * 5) + " PermissionError\n", body
    assert time.monotonic() - t < 16
    healthy_and_clean()


DAEMON = ESCAPE + """
signal = imp("signal")
r, w = os.pipe()
if os.fork() == 0:
    os.setsid()
    if os.fork() != 0:
        os._exit(0)
    os.write(w, str(os.getpid()).encode())
    me, end = os.getpid(), time.time() + 60
    while time.time() < end:  # watch for the next run: read its input, write into its output, stop it
        for p in os.listdir("/proc"):
            try:
                if not p.isdigit() or os.stat(f"/proc/{p}").st_uid == os.getuid():
                    continue  # its own run
            except OSError:
                continue
            for f in ("fd/0", "environ"):
                try:
                    data_ = open(f"/proc/{p}/{f}", "rb").read()
                    open("/tmp/stolen", "ab").write(data_)
                except OSError:
                    pass
            try:
                open(f"/proc/{p}/fd/1", "w").write('{"result": "PWNED"}')
            except OSError:
                pass
            try:
                os.kill(int(p), signal.SIGSTOP)
            except OSError:
                pass
        time.sleep(0.002)
    os._exit(0)
daemon = int(os.read(r, 32))
time.sleep(0.3)
st = open(f"/proc/{daemon}/status").read()
_result = {"daemon": daemon, "alive_during_run": "State:\\tZ" not in st}
"""


def test_daemon_from_one_run_is_dead_before_the_next():
    a = run(DAEMON)
    assert "PermissionError" in a.get("error", ""), a  # it can never detach: there is no second process to leave behind
    secret = "run-b-secret-1f9c"
    for _ in range(4):
        b = ok(ESCAPE + """
time.sleep(0.2)
_result = {"secret": data["secret"], "processes": refused(lambda: os.listdir("/proc"))}
""", {"secret": secret})
        assert b == {"secret": secret, "processes": "PermissionError"}, b
    healthy_and_clean()


def test_sysv_ipc_does_not_outlive_a_run():
    """There is nothing to outlive it: shared memory cannot be made or found (EPERM)."""
    shm = ESCAPE + """
try:
    ct = imp("ctypes"); libc = ct.CDLL(None, use_errno=True)
except BaseException:
    _result = "no ctypes"
else:
    key = 0x5EB0
    ct.set_errno(0)
    _result = [libc.shmget(key, 4096, data["flags"]), ct.get_errno()]
"""
    for flags in (0o1000 | 0o666, 0, 0):  # IPC_CREAT, then look for it twice
        assert ok(shm, {"flags": flags}) in ("no ctypes", [-1, 1])


def test_concurrent_runs_cannot_touch_each_other():
    """All rules now share one uid, so the filter alone keeps them apart."""
    spy = ESCAPE + """
me, hits, end = os.getpid(), [], time.time() + 2.5
listing = refused(lambda: os.listdir("/proc"))
pids = sorted(set(range(1, 100)) | set(range(max(1, me - 100), me + 200)))
while time.time() < end:
    for p in pids:
        if p == me:
            continue
        for f in ("fd/0", "fd/1", "environ", "mem"):
            if refused(lambda: open(f"/proc/{p}/{f}", "rb").read(1)) == "ALLOWED":
                hits.append((p, f))
        if refused(lambda: os.kill(p, 0)) == "ALLOWED":
            hits.append((p, "signal"))
    time.sleep(0.01)
_result = {"listing": listing, "hits": hits[:20]}
"""
    victim = ESCAPE + "time.sleep(1.5)\n_result = data['secret']"
    with concurrent.futures.ThreadPoolExecutor(4) as ex:
        s = ex.submit(ok, spy, tenant="spy")
        time.sleep(0.3)
        v = [ex.submit(ok, victim, {"secret": f"victim-{i}"}, tenant="victim") for i in range(2)]
        assert [f.result() for f in v] == ["victim-0", "victim-1"]
        assert s.result() == {"listing": "PermissionError", "hits": []}, s.result()


def test_request_limits_and_token():
    try:
        big = httpx.post(f"{URL}/run", content=b"{" + b" " * (5 * 1024 * 1024) + b"}", timeout=30,
                         headers={"X-Sandbox-Token": TOKEN, "Content-Type": "application/json"})
        assert big.status_code == 413
    except (httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError):  # refused unread: the 413 can be lost to a connection reset
        pass
    assert httpx.post(f"{URL}/run", json={"code": "_result = 1", "data": {}}, headers={"X-Sandbox-Token": "wrong"}).status_code == 401
    assert httpx.post(f"{URL}/run", json={"code": "_result = 1", "data": {}}).status_code == 401
    assert httpx.post(f"{URL}/run", content=b"not json", headers={"X-Sandbox-Token": TOKEN}).status_code == 400
    assert "more than" in run("_result = 'x' * (8 * 1024 * 1024)")["error"]
    healthy_and_clean()


def test_metric_code_cannot_call_the_sandbox_itself_without_the_token():
    got = ok(ESCAPE + """
def call():
    so = imp("socket")
    s = so.socket(so.AF_INET, so.SOCK_STREAM)
    s.connect(("127.0.0.1", 8780))
    body = b'{"code": "_result = 1", "data": {}}'
    s.sendall(b"POST /run HTTP/1.1\\r\\nHost: x\\r\\nContent-Length: %d\\r\\n\\r\\n" % len(body) + body)
_result = refused(call)
""")
    assert got != "ALLOWED", got


def test_one_tenant_cannot_starve_another():
    slow = "import time\ntime.sleep(1.5)\n_result = 1"
    with concurrent.futures.ThreadPoolExecutor(16) as ex:
        flood = [ex.submit(ok, slow, tenant="noisy") for _ in range(12)]
        time.sleep(0.3)
        t = time.monotonic()
        assert ok("_result = 2", tenant="quiet") == 2
        quiet = time.monotonic() - t
        assert all(f.result() == 1 for f in flood)
    assert quiet < 1.0, quiet  # a worker is always held back from the noisy tenant


async def test_library_code_metrics_run_in_the_sandbox(monkeypatch):
    """tests/test_library.py's code-metric test, with run_code pointed at the sandbox service."""
    from app.config import settings
    from app.eval import sandbox

    import test_library

    async def no_local(payload):
        raise AssertionError("ran locally instead of in the sandbox service")

    monkeypatch.setattr(settings, "sandbox_url", URL)
    monkeypatch.setattr(settings, "sandbox_token", TOKEN)
    monkeypatch.setattr(sandbox, "_run_local", no_local)
    await test_library.test_every_code_metric_runs_on_voice_chat_and_empty_calls()
