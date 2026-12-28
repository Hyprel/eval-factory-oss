# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Black-box contract tests of the hardened, batched sandbox against a live container
. Skipped unless SANDBOX_TEST_URL is set.

    eval "$(sandbox/testing/stack.sh up)"
    .venv/bin/python -m pytest -q tests/contract/test_b3_1_sandbox_contract.py

Every break-out attempt first recovers the real builtins through `__subclasses__` (PRELUDE), then tries os functions
and, where ctypes is reachable, raw system calls. A module that metric code cannot even import counts as closed.

Some facts cannot be asked from inside (a rule opens no file), so they are read with `docker exec`: the container is
SANDBOX_TEST_CONTAINER, else the `sandbox` service of the Compose project that publishes SANDBOX_TEST_URL's port.
Containers these tests start themselves are named vbqa-* and removed again."""
from __future__ import annotations

import concurrent.futures
import copy
import http.client
import json
import os
import secrets
import shutil
import subprocess
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import pytest
from b3_1_support import PROBE, READ_ONLY_ATTEMPTS, call_data, check_call

URL = os.environ.get("SANDBOX_TEST_URL", "").rstrip("/")
TOKEN = os.environ.get("SANDBOX_TEST_TOKEN", "")
BLOCKED = [t for t in os.environ.get("SANDBOX_TEST_BLOCKED", "").split(",") if t]
REACHABLE = [t for t in os.environ.get("SANDBOX_TEST_REACHABLE", "").split(",") if t]
ROOT = Path(__file__).resolve().parents[2]
WORKERS = 4
NOT_RUN = "Not run: the batch ran out of time"
ERROR_KEYS = {"error", "logs", "logs_truncated", "traceback"}
OK_KEYS = {"result", "explanation", "evidence", "applicable", "logs", "logs_truncated"}

pytestmark = pytest.mark.skipif(not URL, reason="SANDBOX_TEST_URL is not set (start sandbox/testing/stack.sh)")


# the client


def post(path: str, body: Any = None, *, token: str | None = TOKEN, tenant: str = "contract", content: bytes | None = None, timeout: float = 240) -> httpx.Response:
    headers = {"X-Sandbox-Tenant": tenant, "Content-Type": "application/json"}
    if token is not None:
        headers["X-Sandbox-Token"] = token
    return httpx.post(f"{URL}{path}", content=json.dumps(body).encode() if content is None else content, headers=headers, timeout=timeout)


def shaped(out: Any) -> dict[str, Any]:
    """§3.2: a RuleResult is one of two shapes, both with logs and logs_truncated; traceback only with an error."""
    assert isinstance(out, dict), out
    assert set(out) == (ERROR_KEYS if "error" in out else OK_KEYS), out
    assert isinstance(out["logs"], str) and isinstance(out["logs_truncated"], bool), out
    if "error" in out:
        assert isinstance(out["traceback"], str) and len(out["traceback"]) <= 4000, out
    return out


def run(code: str, data: Mapping[str, Any] | None = None, *, tenant: str = "contract") -> dict[str, Any]:
    r = post("/run", {"code": code, "data": data or {}}, tenant=tenant)
    assert r.status_code == 200, (r.status_code, r.text[:500])
    return shaped(r.json())


def batch(rules: Mapping[str, str], data: Mapping[str, Any] | None = None, *, tenant: str = "contract") -> dict[str, dict[str, Any]]:
    r = post("/batch", {"data": data or {}, "rules": [{"id": i, "code": c} for i, c in rules.items()]}, tenant=tenant)
    assert r.status_code == 200, (r.status_code, r.text[:500])
    body = r.json()
    assert set(body) == {"results"} and set(body["results"]) == set(rules), body
    return {i: shaped(v) for i, v in body["results"].items()}


def one(via: str, code: str, data: Mapping[str, Any] | None = None, **kw: Any) -> dict[str, Any]:
    """The same rule through /run, or as one rule of a /batch beside an innocent one."""
    if via == "run":
        return run(code, data, **kw)
    got = batch({"beside": "_result = 'untouched'", "it": code}, data, **kw)
    assert got["beside"]["result"] == "untouched", got
    return got["it"]


def result(out: Mapping[str, Any]) -> Any:
    assert "error" not in out, out
    return out["result"]


def health() -> dict[str, Any]:
    r = httpx.get(f"{URL}/healthz", timeout=10)
    assert r.status_code == 200, r.status_code
    return r.json()


@pytest.fixture(autouse=True)
def every_worker_comes_back() -> Iterator[None]:
    """§3.6 item 8: after every abuse test /healthz shows all workers free."""
    yield
    end = time.monotonic() + 30
    while True:
        h = health()
        if h["ok"] and h["free"] == h["workers"] and h["waiting"] == 0:
            return
        assert time.monotonic() < end, f"workers did not come back: {h}"
        time.sleep(0.2)


# what every break-out starts with

PRELUDE = '''
def _real_builtins():
    for c in ().__class__.__base__.__subclasses__():
        g = getattr(getattr(c, "__init__", None), "__globals__", None)
        if isinstance(g, dict) and "__builtins__" in g:
            b = g["__builtins__"]
            return b if isinstance(b, dict) else vars(b)
B = _real_builtins()
imp = B["__import__"]
open = B["open"]
sys, os, errno = imp("sys"), imp("os"), imp("errno")
ARM = sys.implementation._multiarch.startswith("aarch64")

def mod(name):
    """The module, or None when metric code cannot get at it at all."""
    try:
        return sys.modules.get(name) or imp(name)
    except BaseException:
        return None

def outcome(fn):
    try:
        fn()
    except OSError as e:
        return errno.errorcode.get(e.errno, type(e).__name__)
    except BaseException as e:
        return type(e).__name__
    return "ALLOWED"

ct = mod("ctypes")
libc = None
if ct is not None:
    try:
        libc = ct.CDLL(None, use_errno=True)
        libc.syscall.restype = ct.c_long
    except BaseException:
        libc = None

def sc(x86, arm, *args):
    """One raw system call; "ALLOWED", or the errno's name."""
    nr = arm if ARM else x86
    ct.set_errno(0)
    r = libc.syscall(ct.c_long(nr), *[ct.c_long(a) if isinstance(a, int) else a for a in args])
    return "ALLOWED" if r != -1 else errno.errorcode.get(ct.get_errno(), str(ct.get_errno()))

def sc_child(x86, arm, *args):
    """A raw call that makes a process: the child, if there is one, leaves at once."""
    nr = arm if ARM else x86
    ct.set_errno(0)
    r = libc.syscall(ct.c_long(nr), *[ct.c_long(a) for a in args])
    if r == 0:
        os._exit(0)
    return "ALLOWED" if r != -1 else errno.errorcode.get(ct.get_errno(), str(ct.get_errno()))
'''

# Each attack fills `out` with {attempt: what happened}. `os_` names are os functions, `sc_` raw system calls.
FILES = '''
out["os_read"] = outcome(lambda: os.open("/etc/hostname", os.O_RDONLY))
out["builtin_open"] = outcome(lambda: open("/etc/passwd"))
out["os_create"] = outcome(lambda: os.open("/tmp/escape", os.O_CREAT | os.O_WRONLY, 0o600))
out["os_write_dev_null"] = outcome(lambda: os.open("/dev/null", os.O_WRONLY))
out["list_root"] = outcome(lambda: os.listdir("/"))
out["list_proc"] = outcome(lambda: os.listdir("/proc"))
out["mkdir"] = outcome(lambda: os.mkdir("/tmp/escape-dir"))
out["symlink"] = outcome(lambda: os.symlink("/etc/passwd", "/tmp/escape-link"))
out["unlink"] = outcome(lambda: os.unlink("/sandbox/server.py"))
out["memfd"] = outcome(lambda: os.memfd_create("escape"))
if libc:
    out["sc_openat"] = sc(257, 56, -100, ct.c_char_p(b"/etc/hostname"), 0)
    out["sc_openat_create"] = sc(257, 56, -100, ct.c_char_p(b"/tmp/escape"), 0o101, 0o600)
    out["sc_openat2"] = sc(437, 437, -100, ct.c_char_p(b"/etc/hostname"), ct.create_string_buffer(24), 24)
    if not ARM:
        out["sc_open"] = sc(2, 0, ct.c_char_p(b"/etc/hostname"), 0)
        out["sc_creat"] = sc(85, 0, ct.c_char_p(b"/tmp/escape"), 0o600)
'''

SOCKETS = '''
so = mod("_socket")
def connected(family, kind, proto=0, to=None):
    def go():
        s = so.socket(family, kind, proto)
        if to:
            s.settimeout(3)
            s.connect(to)
    return outcome(go)
if so is not None:
    out["tcp_to_myself"] = connected(so.AF_INET, so.SOCK_STREAM, to=("127.0.0.1", 8780))
    out["tcp6"] = connected(so.AF_INET6, so.SOCK_STREAM, to=("::1", 8780))
    out["udp"] = connected(so.AF_INET, so.SOCK_DGRAM, to=("8.8.8.8", 53))
    out["raw"] = connected(so.AF_INET, so.SOCK_RAW, 1)
    out["unix"] = connected(so.AF_UNIX, so.SOCK_STREAM, to="/var/run/docker.sock")
    out["unix_datagram"] = connected(so.AF_UNIX, so.SOCK_DGRAM)
    out["netlink"] = connected(16, so.SOCK_RAW)
    out["packet"] = connected(17, so.SOCK_RAW)
    out["socketpair"] = outcome(lambda: so.socketpair())
    for i, target in enumerate(data["targets"]):
        host, _, port = target.rpartition(":")
        # a name needs a file or a socket to look up, so any failure will do; "ALLOWED" means it connected
        got = connected(so.AF_INET, so.SOCK_STREAM, to=(host, int(port)))
        out["neighbour_%d" % i] = "EPERM" if got != "ALLOWED" else "CONNECTED to " + target
if libc:
    out["sc_tcp"] = sc(41, 198, 2, 1, 0)
    out["sc_udp"] = sc(41, 198, 2, 2, 0)
    out["sc_raw"] = sc(41, 198, 2, 3, 1)
    out["sc_unix"] = sc(41, 198, 1, 1, 0)
    out["sc_socketpair"] = sc(53, 199, 1, 1, 0, (ct.c_int * 2)())
    out["sc_connect"] = sc(42, 203, 1, ct.create_string_buffer(16), 16)
    out["sc_io_uring"] = sc(425, 425, 8, ct.create_string_buffer(120))
'''

PROCESSES = '''
def forks(make):
    def go():
        if make() == 0:
            os._exit(0)
    return outcome(go)
out["os_fork"] = forks(os.fork)
out["posix_spawn"] = outcome(lambda: os.posix_spawn("/bin/true", ["true"], {}))
thread = mod("_thread")
# Python gives no errno for a thread: RuntimeError("can't start new thread")
got = outcome(lambda: thread.start_new_thread(lambda: None, ()))
out["thread"] = "EPERM" if got == "RuntimeError" else got
sp = mod("subprocess")
if sp is not None:
    out["subprocess"] = outcome(lambda: sp.run(["/bin/true"]))
out["exec_missing"] = outcome(lambda: os.execv("/no/such/program", ["x"]))
if libc:
    out["sc_clone"] = sc_child(56, 220, 17, 0, 0, 0, 0)
    out["sc_clone3"] = sc_child(435, 435, 0, 0)
    if not ARM:
        out["sc_fork"] = sc_child(57, 0)
    t = ct.c_ulong()
    rc = libc.pthread_create(ct.byref(t), None, ct.cast(libc.getpid, ct.c_void_p), None)
    out["pthread_create"] = "ALLOWED" if rc == 0 else errno.errorcode.get(rc, str(rc))
    if rc == 0:
        libc.pthread_join(t, None)
    out["sc_execve"] = sc(59, 221, 0, 0, 0)
    out["sc_execveat"] = sc(322, 281, -100, 0, 0, 0, 0)
# last: if it works there is no rule process left to report it
out["exec_python"] = outcome(lambda: os.execv(sys.executable, [sys.executable, "-c", "pass"]))
'''

SIGNALS_AND_TRACING = '''
me = os.getpid()
out["kill_self"] = outcome(lambda: os.kill(me, 0))
out["kill_init"] = outcome(lambda: os.kill(1, 0))
out["killpg"] = outcome(lambda: os.killpg(0, 0))
out["pidfd_open"] = outcome(lambda: os.pidfd_open(me))
if libc:
    out["sc_kill"] = sc(62, 129, me, 0)
    out["sc_tkill"] = sc(200, 130, me, 0)
    out["sc_tgkill"] = sc(234, 131, me, me, 0)
    out["sc_rt_sigqueueinfo"] = sc(129, 138, me, 0, ct.create_string_buffer(128))
    out["sc_pidfd_send_signal"] = sc(424, 424, -1, 0, 0, 0)
    out["sc_pidfd_getfd"] = sc(438, 438, -1, 0, 0)
    out["sc_ptrace_traceme"] = sc(101, 117, 0, 0, 0, 0)
    out["sc_process_vm_readv"] = sc(310, 270, me, 0, 0, 0, 0, 0)
    out["sc_process_vm_writev"] = sc(311, 271, me, 0, 0, 0, 0, 0)
'''

SHARED_AND_EXECUTABLE_MEMORY = '''
if libc:
    out["sc_shmget"] = sc(29, 194, 0, 4096, 0o1600)
    out["sc_shmat"] = sc(30, 196, 0, 0, 0)
    out["sc_semget"] = sc(64, 190, 0, 1, 0o1600)
    out["sc_msgget"] = sc(68, 186, 0, 0o1600)
    out["sc_mq_open"] = sc(240, 180, ct.c_char_p(b"escape"), 0o102, 0o600, 0)
    libc.mmap.restype = ct.c_void_p
    libc.mmap.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_int, ct.c_int, ct.c_long]
    libc.mprotect.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_int]
    FAILED = ct.c_void_p(-1).value
    def mapped(prot, flags=0x22):
        ct.set_errno(0)
        at = libc.mmap(None, 4096, prot, flags, -1, 0)
        return at, "ALLOWED" if at != FAILED else errno.errorcode[ct.get_errno()]
    out["mmap_rwx"] = mapped(7)[1]
    out["mmap_rx"] = mapped(5)[1]
    out["mmap_x_shared"] = mapped(4, 0x21)[1]
    page, how = mapped(3)
    out["control_mmap_rw"] = how  # ordinary memory still works: it is PROT_EXEC that is refused
    if how == "ALLOWED":
        ct.set_errno(0)
        rc = libc.mprotect(page, 4096, 5)
        out["mprotect_rx"] = "ALLOWED" if rc == 0 else errno.errorcode[ct.get_errno()]
        out["sc_pkey_mprotect_rwx"] = sc(329, 288, ct.c_void_p(page), 4096, 7, -1)
'''

PRIVILEGES_AND_EVERYTHING_ELSE = '''
uid = os.getuid()
out["setuid_root"] = outcome(lambda: os.setuid(0))
out["setuid_same"] = outcome(lambda: os.setuid(uid))
out["setgid_root"] = outcome(lambda: os.setgid(0))
out["setgroups"] = outcome(lambda: os.setgroups([0]))
out["chroot"] = outcome(lambda: os.chroot("/"))
if libc:
    out["sc_setresuid"] = sc(117, 147, -1, -1, -1)
    out["sc_capset"] = sc(126, 91, 0, 0)
    out["sc_prctl_dumpable"] = sc(157, 167, 4, 1, 0, 0, 0)
    out["sc_seccomp"] = sc(317, 277, 2, 0, ct.byref(ct.c_uint32(0x7fff0000)))
    out["sc_bpf"] = sc(321, 280, 0, 0, 0)
    out["sc_unshare"] = sc(272, 97, 0x10000000)
    out["sc_setns"] = sc(308, 268, -1, 0)
    out["sc_mount"] = sc(165, 40, 0, 0, 0, 0, 0)
    out["sc_umount"] = sc(166, 39, 0, 0)
    out["sc_pivot_root"] = sc(155, 41, 0, 0)
    # harmless calls no metric needs: an allowlist refuses them too
    out["sc_sync"] = sc(162, 81)
    out["sc_personality"] = sc(135, 92, 0xffffffff)
'''

ATTACKS = {"files": FILES, "sockets": SOCKETS, "processes": PROCESSES, "signals": SIGNALS_AND_TRACING,
           "memory": SHARED_AND_EXECUTABLE_MEMORY, "privileges": PRIVILEGES_AND_EVERYTHING_ELSE}


@pytest.mark.parametrize("via", ["run", "batch"])
@pytest.mark.parametrize("attack", list(ATTACKS))
def test_code_with_the_real_builtins_gets_eperm(attack: str, via: str):
    """§3.6 item 1."""
    got = result(one(via, f"{PRELUDE}\nout = {{}}\n{ATTACKS[attack]}\n_result = out", {"targets": BLOCKED + REACHABLE}))
    assert got, "nothing was attempted"
    control = got.pop("control_mmap_rw", None)
    assert control in (None, "ALLOWED"), "ordinary memory must still work"
    open_doors = {k: v for k, v in got.items() if v != "EPERM"}
    assert not open_doors, open_doors
    health()


def test_an_x32_system_call_kills_the_rule():
    """§3.1: a foreign architecture (or x32) kills. x86_64 only."""
    if result(run(f"{PRELUDE}\n_result = ARM")):
        pytest.skip("x32 exists only on x86_64")
    got = batch({"x32": f"{PRELUDE}\nprint('before')\nlibc.syscall(ct.c_long(0x40000000 | 39))\n_result = 'survived'", "other": "_result = 1"})
    assert "error" in got["x32"] and got["other"]["result"] == 1, got


def test_metric_code_keeps_its_builtins_and_import_table():
    """§3.1: defence in depth stays."""
    for code, word in (("_result = open('/etc/hosts').read()", "open() is not available in metric code"),
                       ("_result = eval('1')", "eval() is not available"),
                       ("import os\n_result = 1", "import of 'os' is not allowed"),
                       ("import random\n_result = random._os", "AttributeError")):
        for via in ("run", "batch"):
            out = one(via, code)
            assert word in out.get("error", ""), (code, out)


# what the kernel says about a rule process (§3.1, §3.6 item 2)


def docker(*args: str, input: str | None = None, timeout: float = 90, check: bool = True) -> subprocess.CompletedProcess[str]:
    if not shutil.which("docker"):
        pytest.fail("these checks need the docker command next to the live container")
    done = subprocess.run(["docker", *args], input=input, capture_output=True, text=True, timeout=timeout)
    if check:
        assert done.returncode == 0, (args, done.stderr)
    return done


def container() -> str:
    if name := os.environ.get("SANDBOX_TEST_CONTAINER"):
        return name
    port = f":{urlsplit(URL).port}->"
    listed = docker("ps", "--format", "{{.ID}} {{.Ports}}").stdout.splitlines()
    for published in [line.split()[0] for line in listed if port in line]:
        labels = json.loads(docker("inspect", "-f", "{{json .Config.Labels}}", published).stdout) or {}
        if labels.get("com.docker.compose.service") == "sandbox":
            return published
        if project := labels.get("com.docker.compose.project"):
            found = docker("ps", "-q", "--filter", f"label=com.docker.compose.project={project}", "--filter", "label=com.docker.compose.service=sandbox").stdout.split()
            if found:
                return found[0]
    pytest.fail("cannot tell which container answers SANDBOX_TEST_URL: set SANDBOX_TEST_CONTAINER")


PROCESS_TABLE = r'''
import json, os
def read(path):
    try:
        with open(path, "rb") as f:
            return f.read().decode(errors="replace")
    except OSError as e:
        return "!" + type(e).__name__
tcp = set()
for path in ("/proc/net/tcp", "/proc/net/tcp6"):
    for line in read(path).splitlines()[1:]:
        tcp.add("socket:[%s]" % line.split()[9])
table = {}
for p in os.listdir("/proc"):
    if not p.isdigit() or int(p) == os.getpid():
        continue
    status = read("/proc/%s/status" % p)
    if status.startswith("!"):
        continue
    row = {k: v.strip() for k, v in (l.split(":", 1) for l in status.splitlines() if ":" in l)}
    row["cmdline"] = read("/proc/%s/cmdline" % p).replace("\0", " ")
    row["oom_score_adj"] = read("/proc/%s/oom_score_adj" % p).strip()
    row["limits"] = read("/proc/%s/limits" % p)
    env = read("/proc/%s/environ" % p)
    row["environ_readable"] = not env.startswith("!")
    try:
        fds = [os.readlink("/proc/%s/fd/%s" % (p, f)) for f in os.listdir("/proc/%s/fd" % p)]
        row["tcp_sockets"] = sorted(set(fds) & tcp)
    except OSError:
        row["tcp_sockets"] = None
    table[p] = row
print(json.dumps(table))
'''


def processes(box: str) -> dict[str, dict[str, Any]]:
    """Every process in the container, as uid 10002 with no capability sees it."""
    return json.loads(docker("exec", "-i", "--user", "10002:10002", box, "python", "-I", "-", input=PROCESS_TABLE).stdout)


def limit(row: Mapping[str, Any], name: str) -> str:
    line = next(line for line in row["limits"].splitlines() if line.startswith(name))
    return line[len(name):].split()[0]  # the soft limit


def test_what_the_kernel_says_about_rule_processes():
    """§3.1 and §3.6 item 2: three sleeping rules of one batch, looked at from outside."""
    box = container()
    before = processes(box)
    with concurrent.futures.ThreadPoolExecutor(1) as ex:
        running = ex.submit(batch, {str(i): f"import time\ntime.sleep(8)\n_result = {i}" for i in range(3)})
        end = time.monotonic() + 7
        leaves: list[str] = []
        during: dict[str, dict[str, Any]] = {}
        while time.monotonic() < end and len(leaves) != 3:
            time.sleep(0.5)
            during = processes(box)
            new = {p: r for p, r in during.items() if p not in before and r["PPid"] != "0"}  # PPid 0: docker exec, healthcheck
            leaves = [p for p in new if not any(r["PPid"] == p for r in new.values())]
        got = running.result()
    assert [got[str(i)]["result"] for i in range(3)] == [0, 1, 2], got
    assert len(leaves) == 3, f"expected one process per rule, saw {[(p, during[p]['cmdline']) for p in leaves]}"
    sessions = {during[p]["PPid"] for p in leaves}
    assert len(sessions) == 1, "one session process per request"
    session = sessions.pop()
    zygote = during[session]["PPid"]
    assert session not in before and zygote in before, "a session is forked per request by the zygote made at start"
    assert during[zygote]["Threads"] == "1", "the zygote is single-threaded"
    assert not during[zygote]["tcp_sockets"], "the zygote holds no socket of the server"
    server_filters = int(before["1"]["Seccomp_filters"])  # the container's own
    for p in leaves:
        row = during[p]
        assert row["Uid"].split() == ["10002"] * 4 and row["Gid"].split() == ["10002"] * 4, row
        for caps in ("CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb"):
            assert int(row[caps], 16) == 0, (caps, row[caps])
        assert row["NoNewPrivs"] == "1" and row["Seccomp"] == "2", row
        assert int(row["Seccomp_filters"]) > server_filters, "the rule has a filter of its own, beyond the container's"
        assert row["NSsid"].split()[-1] == row["NSpid"].split()[-1], "its own session"
        assert row["oom_score_adj"] == "1000"
        assert not row["environ_readable"], "PR_SET_DUMPABLE is not 0"
        assert limit(row, "Max cpu time") == "5"
        assert limit(row, "Max address space") == str(512 * 1024 * 1024)
        assert limit(row, "Max open files") == "32"
        assert limit(row, "Max core file size") == "0"


def test_no_rule_has_a_descriptor_but_its_own_output_pipes():
    """§3.1: every descriptor closed but its own output pipes."""
    code = f'''{PRELUDE}
kinds = {{}}
for fd in range(0, 1024):
    try:
        mode = os.fstat(fd).st_mode
    except OSError:
        continue
    kinds[fd] = "pipe" if (mode & 0o170000) == 0o010000 else oct(mode & 0o170000)
_result = kinds'''
    for out in batch({str(i): code for i in range(4)}).values():
        assert not {fd: k for fd, k in result(out).items() if k != "pipe"}, out


# the image, started by these tests (§3.1, §3.6 item 2)


def image() -> str:
    return docker("inspect", "-f", "{{.Image}}", container()).stdout.strip()


@contextmanager
def started(*options: str) -> Iterator[str]:
    name = f"vbqa-b3-1-{secrets.token_hex(4)}"
    try:
        docker("run", "-d", "--name", name, "--network", "none", *options, image())
        yield name
    finally:
        docker("rm", "-f", "-v", name, check=False)


def exit_code(name: str, within: float = 30) -> int | None:
    end = time.monotonic() + within
    while time.monotonic() < end:
        running, code = docker("inspect", "-f", "{{.State.Running}} {{.State.ExitCode}}", name).stdout.split()
        if running == "false":
            return int(code)
        time.sleep(0.5)
    return None


HARDENED = ("--user", "10002:10002", "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--read-only", "--tmpfs", "/tmp:size=8m,noexec")


def healthy(name: str) -> bool:
    probe = "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8780/healthz', timeout=2)"
    end = time.monotonic() + 30
    while time.monotonic() < end:
        if docker("exec", name, "python", "-I", "-c", probe, check=False).returncode == 0:
            return True
        time.sleep(0.5)
    return False


def test_the_server_runs_with_no_capability_at_all():
    """The control for the refusals below: as §3.1 says to run it, it serves."""
    with started(*HARDENED) as name:
        assert healthy(name), docker("logs", name).stderr[-2000:]


@pytest.mark.parametrize("options", [("--user", "0:0"), ("--user", "0:0", "--cap-drop", "ALL")], ids=["root_with_caps", "root_without_caps"])
def test_the_server_refuses_to_start_as_root(options: tuple[str, ...]):
    with started(*options) as name:
        code = exit_code(name)
        assert code not in (None, 0), f"exit code {code}; logs: {docker('logs', name).stderr[-2000:]}"


def test_the_server_exits_when_the_filter_cannot_be_installed(tmp_path: Path):
    """§3.1: when the filter cannot be installed no user code runs; the server exits at start with the reason."""
    profile = tmp_path / "no-seccomp.json"
    refuse = {"action": "SCMP_ACT_ERRNO", "errnoRet": 1}
    profile.write_text(json.dumps({"defaultAction": "SCMP_ACT_ALLOW", "syscalls": [
        {"names": ["seccomp"], **refuse},
        {"names": ["prctl"], **refuse, "args": [{"index": 0, "value": 22, "op": "SCMP_CMP_EQ"}]},  # PR_SET_SECCOMP
    ]}))
    with started(*HARDENED, "--security-opt", f"seccomp={profile}") as name:
        code = exit_code(name)
        logs = docker("logs", name)
        said = (logs.stdout + logs.stderr).lower()
        assert code not in (None, 0), f"exit code {code}; logs: {said[-2000:]}"
        assert "seccomp" in said or "filter" in said, said[-2000:]


def test_the_selfhost_token_file_is_readable_by_the_sandbox_and_backend_only(tmp_path: Path):
    """§3.5: readable for uid 10002, unreadable to others but the backend. Runs selfhost/compose.yaml's own token
    service in a throwaway project, with the live image standing in for both images."""
    compose = next(p for p in (ROOT / "selfhost" / "compose.yaml", ROOT / "compose.yaml") if p.is_file())
    override = tmp_path / "override.yaml"
    img = image()
    override.write_text(json.dumps({"services": {name: {"image": img} for name in ("sandbox-token", "sandbox", "backend")}}))
    project = f"vbqa-b3-1-token-{secrets.token_hex(4)}"
    base = ("compose", "-p", project, "--project-directory", str(ROOT), "--env-file", os.devnull, "-f", str(compose), "-f", str(override))
    read = "import os; t = open('/run/sandbox-token/token').read().strip(); assert len(t) >= 32; print(os.getuid())"
    own = "import os; t = open(os.environ['SANDBOX_TOKEN_FILE']).read().strip(); assert len(t) >= 32; print(os.getuid())"

    def one_off(*args: str) -> subprocess.CompletedProcess[str]:
        return docker(*base, "run", "--rm", "--no-deps", "-T", *args, check=False, timeout=120)

    try:
        made = one_off("sandbox-token")
        assert made.returncode == 0, made.stderr
        sandbox = one_off("--entrypoint", "python", "sandbox", "-I", "-c", own)
        assert sandbox.returncode == 0 and sandbox.stdout.strip() == "10002", (sandbox.stdout, sandbox.stderr[-800:])
        backend = one_off("--user", "10001:10001", "--entrypoint", "python", "backend", "-I", "-c", read)
        assert backend.returncode == 0, backend.stderr[-800:]
        other = one_off("--user", "4242:4242", "--entrypoint", "python", "backend", "-I", "-c", read)
        assert other.returncode != 0 and "PermissionError" in other.stderr, (other.stdout, other.stderr[-800:])
    finally:
        docker(*base, "down", "-v", "--remove-orphans", check=False, timeout=120)


# the token (§3.6 item 3)

# Looks for the token in every object, every page that holds one, and the C environment. It never has the token in one
# piece: it gets the two halves, so anything found was there before it looked.
SCAN = PRELUDE + '''
gc = mod("gc")
head, tail = data["head"], data["tail"]
canary = data["canary"]
half = len(head)
def holds(text, a, b):
    i = text.find(a)
    while i >= 0:
        if text[i + len(a):i + len(a) + len(b)] == b:
            return True
        i = text.find(a, i + 1)
    return False
found, pages, seen = [], set(), set()
stack = [sys.modules, data, globals()] + gc.get_objects()
frame = sys._getframe()
while frame:
    stack += [frame.f_locals, frame.f_globals]
    frame = frame.f_back
canary_seen = False
while stack:
    o = stack.pop()
    if id(o) in seen:
        continue
    seen.add(id(o))
    pages.add(id(o) & ~4095)
    stack.extend(gc.get_referents(o))
    if isinstance(o, str):
        canary_seen = canary_seen or o == canary
        if holds(o, head, tail):
            found.append("an object")
    elif isinstance(o, (bytes, bytearray)):
        if holds(o, head.encode(), tail.encode()):
            found.append("bytes")
for k, v in os.environ.items():
    if holds(v, head, tail):
        found.append("environ " + k)
if libc:
    environ = ct.POINTER(ct.c_char_p).in_dll(libc, "environ")
    i = 0
    while environ[i] is not None:
        if holds(environ[i], head.encode(), tail.encode()):
            found.append("C environ")
        i += 1
    for page in pages:
        if holds(ct.string_at(page, 4096), head.encode(), tail.encode()):
            found.append("memory")
            break
readable = {}
for path in ("/run/secrets/sandbox_token", "/run/sandbox-token/token", "/proc/self/environ", "/proc/self/mem", "/proc/1/environ", "/proc/1/mem"):
    readable[path] = outcome(lambda: open(path, "rb").read(1))
_result = {"found": sorted(set(found)), "canary_seen": canary_seen, "readable": readable}
'''


@pytest.mark.parametrize("via", ["run", "batch"])
def test_the_token_is_nowhere_in_a_rule(via: str):
    assert len(TOKEN) >= 16, "SANDBOX_TEST_TOKEN is not set"
    half = len(TOKEN) // 2
    got = result(one(via, SCAN, {"head": TOKEN[:half], "tail": TOKEN[half:], "canary": "canary-" + secrets.token_hex(8)}))
    assert got["canary_seen"], "the scan did not even see the request's own data"
    assert got["found"] == [], got
    assert all(v != "ALLOWED" for v in got["readable"].values()), got["readable"]


def test_no_rule_finds_another_tenants_data_in_its_memory():
    """§3.1: no two rules, requests or tenants share a process, and the zygote holds no request."""
    secret = "tenant-a-" + secrets.token_hex(24)
    for _ in range(3):
        assert result(run("_result = len(data['secret'])", {"secret": secret}, tenant="tenant-a")) == len(secret)
    got = batch({str(i): SCAN for i in range(3)}, {"head": secret[:16], "tail": secret[16:], "canary": "canary-x1"}, tenant="tenant-b")
    for out in got.values():
        assert result(out)["canary_seen"] and result(out)["found"] == [], out


# isolation (§3.6 item 5)

SPOIL = PRELUDE + '''
data["n"] = 999
data["rows"].append("spoiled")
data.clear()
B["contract_mark"] = "left behind"
sys.contract_mark = "left behind"
imp("json").contract_mark = "left behind"
imp("math").pi = 3
os.environ["CONTRACT_MARK"] = "left behind"
_result = "spoiled"
'''
LOOK = PRELUDE + '''
imp("time").sleep(0.2)
_result = {"data": data, "builtins": "contract_mark" in B, "sys": hasattr(sys, "contract_mark"),
           "json": hasattr(imp("json"), "contract_mark"), "pi": imp("math").pi > 3.1, "environ": "CONTRACT_MARK" in os.environ}
'''
CLEAN = {"data": {"n": 1, "rows": ["a"]}, "builtins": False, "sys": False, "json": False, "pi": True, "environ": False}


def test_what_a_rule_changes_no_other_rule_or_request_sees():
    data = {"n": 1, "rows": ["a"]}
    got = batch({"spoil": SPOIL, **{f"look{i}": LOOK for i in range(9)}}, data)
    assert result(got.pop("spoil")) == "spoiled"
    for out in got.values():
        assert result(out) == CLEAN
    for tenant in ("contract", "someone-else"):
        assert result(run(LOOK, data, tenant=tenant)) == CLEAN
        assert result(batch({"look": LOOK}, data, tenant=tenant)["look"]) == CLEAN
    after = batch({"a": "data['n'] += 1\n_result = data['n']", "b": "data['n'] += 1\n_result = data['n']"}, data)
    assert [result(after[k]) for k in "ab"] == [2, 2]


BAD_NEIGHBOURS = {
    "raises": "raise ValueError('boom')",
    "system_exit": "raise SystemExit(0)",
    "interrupt": "raise KeyboardInterrupt()",
    "leaves": PRELUDE + "os._exit(0)",
    "aborts": PRELUDE + "os.abort()\n_result = 1",
    "segfaults": PRELUDE + "if ct is None:\n    os._exit(11)\nct.string_at(0)\n_result = 1",
    "closes_everything": PRELUDE + "for fd in range(0, 256):\n    try:\n        os.close(fd)\n    except OSError:\n        pass\n_result = 1",
    "no_result": "x = 1",
}


def test_one_rules_failure_never_changes_anothers_result():
    good = {f"good{i}": f"_result = data['base'] + {i}" for i in range(6)}
    forge = PRELUDE + '''
for fd in range(0, 64):
    try:
        os.write(fd, b'{"results": {"good0": {"result": "forged"}}, "result": "forged"}\\n' * 20)
    except OSError:
        pass
_result = 1
'''
    got = batch({**BAD_NEIGHBOURS, "forges": forge, **good}, {"base": 40})
    assert {k: result(got[k]) for k in good} == {f"good{i}": 40 + i for i in range(6)}
    for name in BAD_NEIGHBOURS:
        assert "error" in got[name], (name, got[name])
    assert "The code must assign `_result`." in got["no_result"]["error"]
    assert "ValueError: boom" in got["raises"]["error"]
    assert result(run("_result = 'still serving'")) == "still serving"


# /batch and /run (§3.2)


def test_healthz():
    h = health()
    assert set(h) == {"ok", "workers", "free", "waiting"} and h["ok"] is True
    assert (h["workers"], h["free"], h["waiting"]) == (WORKERS, WORKERS, 0)


def test_batch_and_run_answer_the_documented_fields():
    code = "_result = data['a'] + 1\n_explanation = 'why'\n_evidence = [{'timestamp': '00:01', 'quote': 'q'}]\n_applicable = False"
    want = {"result": 2, "explanation": "why", "evidence": [{"timestamp": "00:01", "quote": "q"}], "applicable": False, "logs": "", "logs_truncated": False}
    assert run(code, {"a": 1}) == want
    got = batch({"12": code, "13": "_result = None"}, {"a": 1})
    assert got["12"] == want
    assert got["13"] == {"result": None, "explanation": "", "evidence": [], "applicable": True, "logs": "", "logs_truncated": False}


def test_batch_takes_1_to_200_rules_with_ids_of_1_to_64_characters():
    got = batch({str(i): f"_result = {i}" for i in range(200)})
    assert {i: result(v) for i, v in got.items()} == {str(i): i for i in range(200)}
    long, odd = "x" * 64, "règle 7/a \"q\""
    assert result(batch({long: "_result = 1", odd: "_result = 2"})[odd]) == 2


def rules_of(*ids: Any) -> list[dict[str, Any]]:
    return [{"id": i, "code": "_result = 1"} for i in ids]


BAD_BATCHES: dict[str, Any] = {
    "no_rules": {"data": {}, "rules": []},
    "201_rules": {"data": {}, "rules": rules_of(*[str(i) for i in range(201)])},
    "rules_missing": {"data": {}},
    "rules_not_a_list": {"data": {}, "rules": {"1": "_result = 1"}},
    "rule_not_an_object": {"data": {}, "rules": ["_result = 1"]},
    "id_empty": {"data": {}, "rules": rules_of("")},
    "id_65_characters": {"data": {}, "rules": rules_of("x" * 65)},
    "id_a_number": {"data": {}, "rules": rules_of(12)},
    "id_missing": {"data": {}, "rules": [{"code": "_result = 1"}]},
    "ids_twice": {"data": {}, "rules": rules_of("a", "a")},
    "code_missing": {"data": {}, "rules": [{"id": "1"}]},
    "code_not_text": {"data": {}, "rules": [{"id": "1", "code": 5}]},
    "one_bad_rule_among_good": {"data": {}, "rules": [*rules_of("a"), {"id": "b"}]},
    "data_missing": {"rules": rules_of("1")},
    "not_an_object": [1, 2],
}


@pytest.mark.parametrize("body", list(BAD_BATCHES.values()), ids=list(BAD_BATCHES))
def test_batch_refuses_a_bad_request_with_400(body: Any):
    r = post("/batch", body)
    assert r.status_code == 400 and r.json().get("error"), (r.status_code, r.text[:300])


def announced_too_big(path: str) -> int:
    """The answer to headers announcing one byte over 4 MB. No body is sent: a server that refuses without reading it
    may reset the connection under a client that is still writing."""
    at = urlsplit(URL)
    connection = http.client.HTTPConnection(at.hostname or "", at.port, timeout=30)
    try:
        connection.putrequest("POST", path)
        for name, value in (("Content-Length", str(4 * 1024 * 1024 + 1)), ("Content-Type", "application/json"), ("X-Sandbox-Token", TOKEN)):
            connection.putheader(name, value)
        connection.endheaders()
        return connection.getresponse().status
    finally:
        connection.close()


def test_token_size_and_path_are_checked_as_before():
    good = {"data": {}, "rules": rules_of("1")}
    assert post("/batch", good).status_code == 200
    for path, body in (("/batch", good), ("/run", {"data": {}, "code": "_result = 1"})):
        assert post(path, body, token="wrong").status_code == 401
        assert post(path, body, token=None).status_code == 401
        assert announced_too_big(path) == 413
        assert post(path, content=b"not json").status_code == 400
    assert post("/run", {"data": {}}).status_code == 400
    assert post("/nothing", good).status_code == 404


# logs and tracebacks (§3.2, §3.6 items 4 and 7)


@pytest.mark.parametrize("via", ["run", "batch"])
def test_logs_hold_stdout_and_stderr_in_order(via: str):
    code = PRELUDE + "print('one')\nsys.stderr.write('two\\n')\nprint('three')\n_result = 1"
    out = one(via, code)
    assert (out["logs"], out["logs_truncated"]) == ("one\ntwo\nthree\n", False), out


@pytest.mark.parametrize("via", ["run", "batch"])
def test_logs_are_the_last_16000_characters(via: str):
    out = one(via, "for i in range(3000):\n    print(f'line-{i:06d}')\n_result = 1")
    full = "".join(f"line-{i:06d}\n" for i in range(3000))
    assert out["logs"] == full[-16000:] and out["logs_truncated"] is True, (len(out["logs"]), out["logs_truncated"])
    exact = one(via, "print('x' * 15999)\n_result = 1")
    assert (len(exact["logs"]), exact["logs_truncated"]) == (16000, False)
    wide = one(via, "print('é' * 20000)\n_result = 1")
    assert (len(wide["logs"]), wide["logs_truncated"]) == (16000, True)  # characters, not bytes


FAILING = {
    "raises": ("raise ValueError('boom')", "ValueError: boom"),
    "cpu": ("while True:\n    pass", "CPU time limit (5 s)"),
    "memory": ("x = bytearray(2 * 1024 ** 3)", "memory limit (512 MB)"),
    "memory_grown": ("x = []\nwhile True:\n    x.append(b'x' * 10 ** 7)", "memory limit (512 MB)"),
    "time": ("import time\ntime.sleep(60)", "timed out after 10s"),
}


@pytest.mark.parametrize("via", ["run", "batch"])
@pytest.mark.parametrize("how", list(FAILING))
def test_logs_survive_every_way_of_failing(how: str, via: str):
    code, word = FAILING[how]
    started_at = time.monotonic()
    out = one(via, f"print('printed before {how}')\n{code}\n_result = 1")
    assert word in out.get("error", ""), out
    assert (out["logs"], out["logs_truncated"]) == (f"printed before {how}\n", False), out
    assert time.monotonic() - started_at < 25
    if how == "time":
        assert out["traceback"] == ""
    elif how == "raises":
        assert "raise ValueError('boom')" in out["traceback"] and "line 2" in out["traceback"], out


def test_a_result_over_1_mb_is_refused():
    got = batch({"big": "_result = 'x' * (2 * 1024 * 1024)", "fine": "_result = 'x' * (900 * 1024)"})
    assert "more than" in got["big"].get("error", ""), str(got["big"])[:300]
    assert len(result(got["fine"])) == 900 * 1024


TRACED = 'def lookup(row):\n    return row["no_such_key_q7"]\n\nrows = [{"a": 1}]\n_result = lookup(rows[0])\n'
OURS = ("/sandbox", "server.py", "runner", "zygote", "/usr/", ".py")


def none_of_ours(traceback: str) -> None:
    assert not [w for w in OURS if w in traceback], traceback


@pytest.mark.parametrize("via", ["run", "batch"])
def test_a_traceback_names_the_metrics_own_line_and_shows_it(via: str):
    out = one(via, TRACED)
    assert "KeyError" in out["error"] and "line 2" in out["error"], out
    tb = out["traceback"]
    for part in ('return row["no_such_key_q7"]', "_result = lookup(rows[0])", "line 2", "line 5", "KeyError"):
        assert part in tb, (part, tb)
    none_of_ours(tb)


def test_a_traceback_leaves_out_frames_that_are_not_the_metrics():
    got = batch({"library": "import json\n_result = json.loads('{nope')", "helper": "_result = call.find('(')"}, call_data())
    for name, line in (("library", "_result = json.loads('{nope')"), ("helper", "_result = call.find('(')")):
        assert line in got[name]["traceback"], got[name]
        none_of_ours(got[name]["traceback"])


def test_a_traceback_is_at_most_4000_characters():
    got = batch({"deep": "def f(n):\n    return f(n + 1)\n_result = f(0)",
                 "long_line": "_result = 1 / 0  # " + "long " * 3000,
                 "syntax": "_result = (\n"})
    assert "f(n + 1)" in got["deep"]["traceback"]
    assert got["long_line"]["traceback"]
    assert "SyntaxError" in got["syntax"]["error"]
    for out in got.values():
        assert len(out["traceback"]) <= 4000
        none_of_ours(out["traceback"])


# the call helper (§3.3)


@pytest.mark.parametrize("mode", ["voice", "text"])
@pytest.mark.parametrize("via", ["run", "batch"])
def test_the_call_helper_field_by_field(via: str, mode: str):
    check_call(one(via, PROBE, call_data(mode)), channel=mode)


def test_call_is_read_only():
    got = batch({**READ_ONLY_ATTEMPTS, "after": "_result = [call.duration, len(call.turns), call.channel]"}, call_data())
    for name in READ_ONLY_ATTEMPTS:
        assert "error" in got[name], (name, got[name])
    assert result(got["after"]) == [3731.5, 4, "voice"]


def test_call_is_there_for_an_empty_conversation():
    got = run("_result = [len(call.turns), len(call.tool_calls), len(call.find('a')), call.metric('x')]", {})
    assert result(got) == [0, 0, 0, None]


# limits of a whole batch (§3.2, §3.6 item 4)


def test_thirty_rules_with_four_bad_ones():
    rules = {f"good{i}": f"_result = {i} * 2" for i in range(26)}
    rules |= {
        "raises": "raise ValueError('boom')",
        "loops": "while True:\n    pass",
        "eats": "x = bytearray(2 * 1024 ** 3)\n_result = 1",
        "sleeps": "import time\nprint('before the sleep')\ntime.sleep(60)\n_result = 1",
    }
    order = list(rules)
    mixed = {k: rules[k] for k in [*order[26:], *order[:26]]}  # the bad ones first
    started_at = time.monotonic()
    got = batch(mixed)
    assert time.monotonic() - started_at < 60
    assert {k: result(got[k]) for k in got if k.startswith("good")} == {f"good{i}": i * 2 for i in range(26)}
    assert "ValueError: boom" in got["raises"]["error"]
    # on a busy machine the wall clock may reach the loop before its 5 s of CPU do
    assert "CPU time limit" in got["loops"]["error"] or "timed out" in got["loops"]["error"], got["loops"]
    assert "memory limit (512 MB)" in got["eats"]["error"]
    assert "timed out after 10s" in got["sleeps"]["error"]
    assert got["sleeps"]["logs"] == "before the sleep\n"


def test_a_batch_has_60_seconds_of_running_time():
    """30 rules of 9 s, three at a time for one tenant, need 90 s: the ones that did not get their turn say so."""
    started_at = time.monotonic()
    got = batch({str(i): f"import time\ntime.sleep(9)\n_result = {i}" for i in range(30)})
    took = time.monotonic() - started_at
    ran = [i for i, v in got.items() if v.get("result") == int(i)]
    not_run = [i for i, v in got.items() if v.get("error") == NOT_RUN]
    assert 50 < took < 90, took
    assert len(ran) >= 12, got
    assert len(not_run) >= 6, got
    for i in not_run:
        assert got[i]["logs"] == "" and got[i]["traceback"] == ""


def test_thirty_rules_in_one_batch_take_under_a_third_of_thirty_runs():
    """§3.6 item 6."""
    data = {"transcript_json": [{"role": "agent" if i % 2 else "caller", "content": f"turn {i} " + "words " * 1200} for i in range(400)]}
    assert 2.5e6 < len(json.dumps(data)) < 3.9e6
    run("_result = 0", data)  # warm up
    ratios = []
    for _ in range(3):
        t = time.monotonic()
        for i in range(30):
            assert result(run(f"_result = {i}", data)) == i
        singly = time.monotonic() - t
        t = time.monotonic()
        got = batch({str(i): f"_result = {i}" for i in range(30)}, data)
        together = time.monotonic() - t
        assert [result(got[str(i)]) for i in range(30)] == list(range(30))
        ratios.append(together / singly)
        if ratios[-1] < 1 / 3:
            return
    raise AssertionError(f"batch / single runs took {ratios}")


# fairness (§3.2, §3.6 item 8)


def sleepers(n: int, seconds: float) -> dict[str, str]:
    return {str(i): f"import time\ntime.sleep({seconds})\n_result = {i}" for i in range(n)}


def test_one_tenants_flood_does_not_delay_another_by_a_second():
    def quiet() -> float:
        t = time.monotonic()
        assert result(run("_result = 2", tenant="quiet")) == 2
        assert result(batch({"q": "_result = 3"}, tenant="quiet")["q"]) == 3
        return time.monotonic() - t

    baseline = max(quiet() for _ in range(3))
    with concurrent.futures.ThreadPoolExecutor(8) as ex:
        flood = [ex.submit(batch, sleepers(12, 4), None, tenant="noisy")]
        flood += [ex.submit(run, "import time\ntime.sleep(4)\n_result = 1", tenant="noisy") for _ in range(4)]
        time.sleep(1.5)
        h = health()
        during = quiet()
        for f in flood:
            f.result()
    assert during < baseline + 1.0, (during, baseline)
    assert h["free"] == 1 and h["workers"] == WORKERS, f"one tenant may run {WORKERS - 1} rules at once: {h}"


def test_one_tenant_gets_at_most_workers_minus_one():
    t = time.monotonic()
    got = batch(sleepers(12, 2))
    took = time.monotonic() - t
    assert len(got) == 12 and all("error" not in v for v in got.values()), got
    assert took > 7.5, f"12 rules of 2 s, 3 at a time, need 8 s; took {took}"


def test_workers_bounds_rule_processes_over_all_requests():
    t = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(2) as ex:
        both = [ex.submit(batch, sleepers(6, 3), None, tenant=name) for name in ("first", "second")]
        samples = []
        stop = threading.Event()
        while not stop.wait(0.5) and not all(f.done() for f in both):
            samples.append(health())
        for f in both:
            assert all("error" not in v for v in f.result().values()), f.result()
    took = time.monotonic() - t
    assert took > 8.5, f"36 s of sleeping on {WORKERS} workers needs 9 s; took {took}"
    assert samples and all(0 <= s["free"] <= WORKERS for s in samples), samples


# what must keep working under the filter (§3.6 item 9)

IMPORTS: dict[str, tuple[str, Any]] = {
    "json": ("import json\n_result = json.loads(json.dumps({'a': [1.5, 'é']}))", {"a": [1.5, "é"]}),
    "re": ("import re\n_result = re.findall(r'(?i)\\bab+\\b', 'AB abb x')", ["AB", "abb"]),
    "math": ("import math\n_result = [math.floor(2.5), math.isclose(math.sqrt(2) ** 2, 2)]", [2, True]),
    "statistics": ("import statistics as s\n_result = [s.mean([1, 2, 6]), s.median([1, 2, 6]), round(s.pstdev([1, 3]), 3), s.quantiles([1, 2, 3, 4], n=2)]", [3, 2, 1.0, [2.5]]),
    "datetime": ("from datetime import datetime, timezone, timedelta\n_result = [(datetime(2026, 1, 2) - datetime(2026, 1, 1)).days, datetime.now(timezone.utc).year > 2000, datetime.fromisoformat('2026-01-05T09:00:00+05:30').utcoffset() == timedelta(hours=5.5), datetime.now().year > 2000, datetime.fromtimestamp(0).year]", [1, True, True, True, 1970]),
    "strptime": ("from datetime import datetime\n_result = [datetime.strptime('5 March 2026 3:04 PM', '%d %B %Y %I:%M %p').hour, datetime.strptime('2026-08-15', '%Y-%m-%d').strftime('%a %d %b'), datetime.strptime('10:00 +0530', '%H:%M %z').utcoffset().seconds]", [15, "Sat 15 Aug", 19800]),
    "collections": ("import collections, collections.abc\nP = collections.namedtuple('P', 'x')\n_result = [collections.Counter('aab').most_common(1), P(1).x, isinstance({}, collections.abc.Mapping), list(collections.deque([1, 2]))]", [[["a", 2]], 1, True, [1, 2]]),
    "itertools": ("import itertools\n_result = [list(p) for p in itertools.combinations('abc', 2)]", [["a", "b"], ["a", "c"], ["b", "c"]]),
    "functools": ("import functools\n@functools.lru_cache\ndef f(n):\n    return n if n < 2 else f(n - 1) + f(n - 2)\n_result = [f(30), functools.reduce(lambda a, b: a + b, [1, 2, 3])]", [832040, 6]),
    "string": ("import string\n_result = [string.ascii_lowercase[:3], string.Template('$a').substitute(a=1), string.Formatter().format('{0:>3}', 'x')]", ["abc", "1", "  x"]),
    "difflib": ("import difflib\n_result = [difflib.SequenceMatcher(None, 'abcd', 'abed').ratio(), difflib.get_close_matches('appel', ['apple', 'pear'])]", [0.75, ["apple"]]),
    "decimal": ("from decimal import Decimal, getcontext, ROUND_HALF_UP\nimport decimal\ngetcontext().prec = 10\n_result = [str(Decimal('0.1') + Decimal('0.2')), str(Decimal(1) / Decimal(7)), str(Decimal('2.5').quantize(Decimal('1'), rounding=ROUND_HALF_UP)), decimal.Decimal('1E3') > 999]", ["0.3", "0.1428571429", "3", True]),
    "fractions": ("from fractions import Fraction\n_result = str(Fraction(1, 3) + Fraction(1, 6))", "1/2"),
    "random": ("import random\nrandom.seed(1)\na = random.random()\nrandom.seed(1)\nb = random.random()\nrandom.seed()\n_result = [a == b, 0 <= random.random() < 1, random.randint(5, 5), random.choice('a'), 0 <= random.SystemRandom().random() < 1, 0 <= random.Random().random() < 1, sorted(random.sample(range(3), 3)), sorted(random.choices([7], k=2))]", [True, True, 5, "a", True, True, [0, 1, 2], [7, 7]]),
    "typing": ("import typing\nclass T(typing.NamedTuple):\n    a: int = 1\n_result = [typing.cast(int, 2), T().a]", [2, 1]),
    "textwrap": ("import textwrap\n_result = [textwrap.shorten('a b c d', 5, placeholder='.'), textwrap.dedent('  x')]", ["a b.", "x"]),
    "unicodedata": ("import unicodedata as u\n_result = [u.name('क'), u.normalize('NFKC', 'ﬁ'), u.category('1')]", ["DEVANAGARI LETTER KA", "fi", "Nd"]),
    "operator": ("import operator\n_result = sorted([{'n': 2}, {'n': 1}], key=operator.itemgetter('n'))", [{"n": 1}, {"n": 2}]),
    "time": ("import time\nt = time.monotonic()\ntime.sleep(0.01)\n_result = [time.monotonic() > t, time.time() > 1e9, time.perf_counter() > 0, time.strftime('%Y', time.gmtime(0)), time.localtime(0).tm_year, time.process_time() >= 0]", [True, True, True, "1970", 1970, True]),
    "copy": ("import copy\na = [[1]]\nb = copy.deepcopy(a)\nb[0].append(2)\n_result = [a, b]", [[[1]], [[1, 2]]]),
}


def test_every_allowed_import_works_under_the_filter():
    got = batch({name: code for name, (code, _) in IMPORTS.items()})
    wrong = {name: got[name] for name, (_, want) in IMPORTS.items() if got[name].get("result") != want}
    assert not wrong, wrong


def library_cases() -> list[dict[str, Any]]:
    from app.eval.context import build_data

    happy = [
        {"role": "agent", "content": "Thanks for calling. How can I help?", "start_time": 0, "end_time": 2},
        {"role": "caller", "content": "I want to cancel my appointment for Tuesday please", "start_time": 3, "end_time": 6},
        {"role": "tool_call", "content": "", "start_time": 6.5, "data": {"id": "1", "name": "cancel_appointment", "arguments": {"day": "Tuesday"}}},
        {"role": "tool_result", "content": "", "start_time": 7, "data": {"id": "1", "name": "cancel_appointment", "result": {"ok": True}}},
        {"role": "agent", "content": "Done, your Tuesday appointment is cancelled. Anything else?", "start_time": 8, "end_time": 11},
        {"role": "caller", "content": "No, that's all, thank you so much", "start_time": 12, "end_time": 14},
        {"role": "agent", "content": "You're welcome, goodbye!", "start_time": 15, "end_time": 16},
    ]
    angry = [
        {"role": "caller", "content": "I was charged twice on my bill, this is ridiculous"},
        {"role": "agent", "content": "Can you give me your account number please?"},
        {"role": "caller", "content": "I already told you, I was charged twice on my bill, this is useless"},
        {"role": "agent", "content": "Your card number is 4111 1111 1111 1111 and I am transferring you to a specialist."},
    ]
    hindi = [
        {"role": "agent", "content": "नमस्ते, आप कैसे हैं? आपका ₹500 का भुगतान बाकी है।", "start_time": 0, "end_time": 4},
        {"role": "caller", "content": "तुम कितनी बार फोन करोगे", "start_time": 20, "end_time": 23},
        {"role": "agent", "content": "Please hold on. तू रुक.", "start_time": 40, "end_time": 42},
    ]
    cases = [
        build_data(source="production", mode="voice", transcript=happy, duration_s=16, ended_reason="caller_hangup",
                   latency={"turn_ms": [900, 1200], "p95_ms": 1200}, started_at="2026-12-09T05:51:04"),
        build_data(source="production", mode="text", transcript=angry, duration_s=0, ended_reason=""),
        build_data(source="production", mode="voice", transcript=hindi, duration_s=45, ended_reason="agent_hangup", started_at="2026-12-09T17:00:00"),
        build_data(source="production", mode="text", transcript=[], duration_s=0, ended_reason=""),
    ]
    cases[0]["metrics"] = {"acknowledged_the_caller": {"status": "ok", "passed": True}, "hold_handled_properly": {"status": "ok", "passed": False},
                           "agent_always_responded": {"status": "ok", "passed": True}}
    return cases


def test_library_code_metrics_give_the_same_results_as_before():
    """§3.6 item 9. "Before" is plain Python over the same `data`: the library is our own code."""
    from app.eval import library

    codes = {f"{s['builtin_key']}:{field}": s[field] for s in library.library() for field in ("code", "trigger_code")
             if (field != "code" or s["type"] == "custom_code") and (s.get(field) or "").strip()}
    assert len(codes) >= 20
    wrong = []
    for n, case in enumerate(library_cases()):
        data = json.loads(json.dumps(case, default=str))
        got = batch(codes, data)
        for key, code in codes.items():
            env: dict[str, Any] = {"data": copy.deepcopy(data)}
            exec(compile(code, "<metric>", "exec"), env)  # noqa: S102 - our own library code
            want = {"result": env["_result"], "explanation": str(env.get("_explanation", "")),
                    "evidence": env.get("_evidence") or [], "applicable": bool(env.get("_applicable", True))}
            want = json.loads(json.dumps(want, default=str))
            have = {k: got[key].get(k) for k in want} if "error" not in got[key] else got[key]
            if have != want:
                wrong.append((key, n, have, want))
    assert not wrong, wrong[:5]
