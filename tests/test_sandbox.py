# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""What the metric sandbox's implementation promises beyond its contract tests (tests/contract/test_b3_1_*.py,
tests/test_sandbox_escape.py): the seccomp program of both architectures, the shared runner through the developer's
local subprocess, the app's side of /batch, the Compose files and the Kubernetes manifest, and, against a live container
(SANDBOX_TEST_URL, as sandbox/testing/stack.sh prints it), how its processes behave."""
from __future__ import annotations

import concurrent.futures
import importlib.util
import json
import os
import socket
import subprocess
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import pytest
import yaml
from app import doctor, outbound
from app.config import settings
from app.eval import code_policy, context, sandbox
from app.eval import sandbox_runner as runner

ROOT = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location("jail", ROOT / "sandbox" / "jail.py")
assert _spec and _spec.loader
jail = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(jail)


# the seccomp filter, run here instruction by instruction, so that each architecture's table is tried on any machine

ARCHES = ("x86_64", "aarch64")
# (x86_64, aarch64), written out from the kernel's unistd.h and not taken from the table under test
DANGEROUS = {
    "open": (2, None), "openat": (257, 56), "openat2": (437, 437), "creat": (85, None), "socket": (41, 198), "socketpair": (53, 199),
    "connect": (42, 203), "clone": (56, 220), "clone3": (435, 435), "fork": (57, None), "vfork": (58, None), "execve": (59, 221),
    "execveat": (322, 281), "kill": (62, 129), "tkill": (200, 130), "tgkill": (234, 131), "rt_sigqueueinfo": (129, 138),
    "pidfd_open": (434, 434), "pidfd_send_signal": (424, 424), "pidfd_getfd": (438, 438), "ptrace": (101, 117),
    "process_vm_readv": (310, 270), "process_vm_writev": (311, 271), "prctl": (157, 167), "seccomp": (317, 277), "bpf": (321, 280),
    "io_uring_setup": (425, 425), "setuid": (105, 146), "setresuid": (117, 147), "capset": (126, 91), "shmget": (29, 194),
    "msgget": (68, 186), "semget": (64, 190), "mq_open": (240, 180), "unshare": (272, 97), "setns": (308, 268), "mount": (165, 40),
    "memfd_create": (319, 279), "userfaultfd": (323, 282), "perf_event_open": (298, 241), "ioctl": (16, 29), "fcntl": (72, 25),
    "dup": (32, 23), "pipe2": (293, 59), "prlimit64": (302, 261), "setrlimit": (160, 164), "mkdirat": (258, 34), "unlinkat": (263, 35),
}
# what the filter lets through, (x86_64, aarch64), written out likewise
ALLOWED = {
    "read": (0, 63), "write": (1, 64), "close": (3, 57), "fstat": (5, 80), "lseek": (8, 62), "mmap": (9, 222), "mprotect": (10, 226),
    "munmap": (11, 215), "mremap": (25, 216), "madvise": (28, 233), "brk": (12, 214), "rt_sigaction": (13, 134),
    "rt_sigprocmask": (14, 135), "rt_sigreturn": (15, 139), "sigaltstack": (131, 132), "restart_syscall": (219, 128),
    "futex": (202, 98), "sched_yield": (24, 124), "sched_getaffinity": (204, 123), "nanosleep": (35, 101),
    "clock_nanosleep": (230, 115), "clock_gettime": (228, 113), "clock_getres": (229, 114), "gettimeofday": (96, 169),
    "time": (201, None), "getrandom": (318, 278), "getpid": (39, 172), "gettid": (186, 178), "getppid": (110, 173),
    "getuid": (102, 174), "geteuid": (107, 175), "getgid": (104, 176), "getegid": (108, 177), "getgroups": (115, 158),
    "exit": (60, 93), "exit_group": (231, 94),
}
ALLOW, EPERM, KILL = jail.RET_ALLOW, jail.RET_EPERM, jail.RET_KILL


def verdict(arch: str, nr: int, args: tuple[int, ...] = (), audit: int | None = None) -> int:
    seccomp_data = {0: nr, 4: audit if audit is not None else jail.AUDIT_ARCH[arch]} | {16 + 8 * i: a for i, a in enumerate(args)}
    program, pc, acc = jail.program(arch), 0, 0
    while True:
        code, jt, jf, k = program[pc]
        pc += 1
        if code == 0x20:  # load the word at k
            acc = seccomp_data.get(k, 0)
        elif code == 0x06:  # return k
            return k
        else:
            pc += jt if {0x15: acc == k, 0x35: acc >= k, 0x45: bool(acc & k)}[code] else jf


@pytest.mark.parametrize("arch", ARCHES)
def test_the_filter_allows_its_list_and_nothing_else(arch):
    column = ARCHES.index(arch)
    listed = {numbers[column] for numbers in ALLOWED.values() if numbers[column] is not None}
    assert {nr for nr in range(1024) if verdict(arch, nr) == ALLOW} == listed
    assert {verdict(arch, nr) for nr in range(1024) if nr not in listed} == {EPERM}
    refused = {name: verdict(arch, numbers[column]) for name, numbers in DANGEROUS.items() if numbers[column] is not None}
    assert {name for name, said in refused.items() if said != EPERM} == set()


@pytest.mark.parametrize("arch", ARCHES)
def test_the_filter_kills_another_architecture(arch):
    other = ARCHES[1 - ARCHES.index(arch)]
    for audit in (jail.AUDIT_ARCH[other], 0x40000003, 0x40000028):  # the other one, i386, 32-bit arm
        assert verdict(arch, 0, audit=audit) == KILL
    if arch == "x86_64":  # x32 is the same AUDIT_ARCH with a bit set in the number
        assert verdict(arch, 0x40000000) == verdict(arch, 0x40000000 | 257) == KILL


@pytest.mark.parametrize("arch", ARCHES)
def test_the_filter_refuses_executable_and_shared_memory(arch):
    mmap, mprotect = (ALLOWED[name][ARCHES.index(arch)] for name in ("mmap", "mprotect"))
    read, write, execute, shared, private_anonymous = 1, 2, 4, 1, 0x22
    assert verdict(arch, mmap, (0, 4096, read | write, private_anonymous)) == ALLOW
    assert verdict(arch, mprotect, (0, 4096, read)) == ALLOW
    for prot in (execute, read | execute, read | write | execute):
        assert verdict(arch, mmap, (0, 4096, prot, private_anonymous)) == EPERM
        assert verdict(arch, mprotect, (0, 4096, prot)) == EPERM
    for flags in (shared, shared | 0x20, 3):  # MAP_SHARED, shared anonymous, MAP_SHARED_VALIDATE
        assert verdict(arch, mmap, (0, 4096, read | write, flags)) == EPERM


@pytest.mark.parametrize("arch", ARCHES)
def test_the_filter_refuses_the_clocks_and_cpus_of_other_processes(arch):
    of_pid_1 = (~1 << 3 | 2) & 0xFFFFFFFF  # the low word of the clock id of process 1's CPU time
    for name in ("clock_gettime", "clock_getres", "clock_nanosleep"):
        nr = ALLOWED[name][ARCHES.index(arch)]
        assert [verdict(arch, nr, (clock,)) for clock in (0, 1, 2, 3, 7, 11)] == [ALLOW] * 6
        assert [verdict(arch, nr, (clock,)) for clock in (of_pid_1, 0xFFFFFFFF, 0x80000000)] == [EPERM] * 3
    affinity = ALLOWED["sched_getaffinity"][ARCHES.index(arch)]
    assert [verdict(arch, affinity, (pid,)) for pid in (0, 1, 4242)] == [ALLOW, EPERM, EPERM]


@pytest.mark.parametrize(("status", "said"), [(-11, "stopped by signal 11"), (-9, "stopped by the system"), (1, "ended with status 1")])
def test_a_run_that_did_not_end_well_has_no_result_whatever_it_wrote(status, said):
    reply = b'{"result": 1}'
    assert runner.rule_result(reply, runner.LogTail(), exit_code=0)["result"] == 1
    out = runner.rule_result(reply, runner.LogTail(), exit_code=status)
    assert said in out["error"] and "result" not in out, out


def test_a_tool_that_returned_an_empty_text_is_not_one_without_a_recorded_result():
    def use(name, **result):
        return [{"role": "tool_call", "data": {"id": name, "name": name}}, {"role": "tool_result", "data": {"id": name, **result.pop("data", {})}, **result}]

    turns = [*use("empty", data={"result": ""}, content=""), *use("nothing", content=""), *use("told", content="ok"), *use("bare")]
    calls = context.tool_calls(turns)
    assert [c["result"] for c in calls] == ["", None, "ok", None]
    assert [c.result for c in runner.Call({"tool_calls": calls}).tool_calls] == ["", None, "ok", None]


def tool_call(name, **data):
    return {"role": "tool_call", "data": {"name": name, **data}}


def tool_result(content, **data):
    return {"role": "tool_result", "content": content, "data": data}


def test_a_call_answered_without_a_value_is_not_free_for_the_next_result():
    """"No recorded result" is not "not answered yet": a later result must not be paired with a call that had its turn."""
    calls = context.tool_calls([tool_call("pay"), tool_call("log"), tool_result(""), tool_result("paid")])  # no ids: latest first
    assert [(c["name"], c["result"]) for c in calls] == [("pay", "paid"), ("log", None)]


def test_a_stray_result_does_not_fill_a_call_that_failed_without_a_value():
    (failed,) = context.tool_calls([tool_call("pay", id="1"), tool_result("", id="1", is_error=True), tool_result("stray", id="9")])
    assert failed["result"] is None and failed["is_error"] is True, failed


# the shared runner, through the developer's local subprocess

CONVERSATION = {
    "mode": "voice", "call_duration": 70, "call_end_reason": "caller_hangup", "metadata": {"queue": "billing"},
    "dynamic_variables": {"name": "Asha"}, "metrics": {"earlier": {"value": 3, "passed": True, "status": "completed", "explanation": "ok", "id": 9}},
    "transcript_json": [
        {"role": "system", "content": "not speech"},
        {"role": "agent", "content": "Hello", "start_time": 1.0, "end_time": 2.0},
        {"role": "caller", "content": "I want a REFUND", "start_time": 65.5},
    ],
    "tool_calls": [{"name": "lookup", "arguments": {"id": 1}, "result": "", "time": 3}, {"name": "pay", "arguments": {}, "result": "no", "is_error": True}],
}


def test_call_extracted_is_what_data_extracted_holds_read_only_and_empty_without_it():
    """Contract §10: the fields an extract_code metric had the model fill."""
    call = runner.Call({"extracted": {"amount": 700, "who": None}})
    assert (call.extracted.amount, call.extracted["who"], dict(call.extracted)) == (700, None, {"amount": 700, "who": None})
    with pytest.raises(TypeError, match="read-only"):
        call.extracted["amount"] = 1
    assert dict(runner.Call({}).extracted) == {}


@pytest.fixture
def developer(monkeypatch):
    monkeypatch.setattr(settings, "env", "")
    monkeypatch.setattr(settings, "sandbox_url", "")
    monkeypatch.setattr(settings, "allow_custom_code", True)


async def test_call_describes_the_conversation_and_is_read_only(developer):
    out = await sandbox.run_code("""
turn = call.turns[1]
try:
    turn["text"] = "changed"
    changed = True
except TypeError:
    changed = False
_result = [
    [(t.index, t.role, t.text, t.start, t.end) for t in call.turns],
    [t.index for t in call.agent_turns], [t.index for t in call.customer_turns],
    [(c.name, c.result, c.is_error, c.start) for c in call.tool_calls], len(call.tools("pay")),
    [t.index for t in call.find("refund")], len(call.find("refund", role="agent")), call.quote(turn),
    [call.duration, call.end_reason, call.channel, call.metadata.queue, call.variables["name"], call.agent_prompt],
    call.metric("earlier"), call.metric("never"), changed, data["transcript_json"][0]["role"],
]
""", CONVERSATION)
    assert out.get("error") is None, out
    assert out["result"] == [
        [[1, "agent", "Hello", 1.0, 2.0], [2, "customer", "I want a REFUND", 65.5, None]], [1], [2],
        [["lookup", "", False, 3], ["pay", "no", True, None]], 1,
        [2], 0, {"timestamp": "01:05", "quote": "I want a REFUND"},
        [70, "caller_hangup", "voice", "billing", "Asha", ""],
        {"value": 3, "passed": True, "status": "completed", "explanation": "ok"}, None, False, "system",
    ]


async def test_logs_and_traceback_are_the_same_without_the_service(developer):
    out = await sandbox.run_code("import json\nprint('first')\ndef f():\n    return 1 / 0\n_result = f()", {})
    assert out["error"] == "ZeroDivisionError: division by zero (line 4)" and out["logs"] == "first\n" and not out["logs_truncated"]
    assert out["traceback"] == ('Traceback (most recent call last):\n  File "<metric>", line 5, in <module>\n    _result = f()\n'
                                '  File "<metric>", line 4, in f\n    return 1 / 0\nZeroDivisionError: division by zero\n')
    out = await sandbox.run_code("for i in range(9000):\n    print(i)\n_result = 1", {})
    assert out["logs_truncated"] and len(out["logs"]) == runner.LOG_CHARS and out["logs"].endswith("8999\n")


async def test_logs_survive_a_timeout_without_the_service(developer, monkeypatch):
    monkeypatch.setattr(sandbox, "TIMEOUT_S", 2)
    out = await sandbox.run_code("import time\nprint('before')\ntime.sleep(30)\n_result = 1", {})
    assert "timed out" in out["error"] and out["logs"] == "before\n" and out["traceback"] == ""


async def test_a_local_batch_keeps_every_key_and_refuses_rule_by_rule(developer, monkeypatch):
    monkeypatch.setattr(settings, "allow_custom_code", False)
    monkeypatch.setattr(code_policy, "_trusted", lambda: {"_result = 1", "_result = data.setdefault('n', 0) + 1\ndata['n'] = 5"})
    mine, ours, counts = "_result = 2", "_result = 1", "_result = data.setdefault('n', 0) + 1\ndata['n'] = 5"
    got = await sandbox.run_batch({"z": counts, "mine": mine, "a": ours, "again": counts}, {})
    assert list(got) == ["z", "mine", "a", "again"]
    assert got["mine"]["error"] == code_policy.REFUSED
    assert [got[k]["result"] for k in ("z", "a", "again")] == [1, 1, 1]  # no rule sees what another did to data
    assert await sandbox.run_batch({}, {}) == {}


# the app's side of /batch


@pytest.fixture
def service(developer, monkeypatch):
    """A stand-in for the sandbox service: `service.answer` decides what each request gets."""
    monkeypatch.setattr(settings, "sandbox_url", "http://sandbox:8780/")
    monkeypatch.setattr(settings, "sandbox_token", "t0ken")

    class Service:
        requests: list[httpx.Request] = []

        def answer(self, request: httpx.Request) -> httpx.Response:
            rules = json.loads(request.content)["rules"]
            return httpx.Response(200, json={"results": {r["id"]: {"result": r["code"], "logs": "", "logs_truncated": False} for r in rules}})

    stand_in = Service()
    stand_in.requests = []

    def handle(request: httpx.Request) -> httpx.Response:
        stand_in.requests.append(request)
        return stand_in.answer(request)

    monkeypatch.setattr(outbound, "internal_client", lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(handle), **kw))
    return stand_in


async def test_a_rule_the_batch_had_no_time_for_says_the_sandbox_could_not_run_it(developer, monkeypatch):
    monkeypatch.setattr(runner, "BATCH_S", 0)
    got = await sandbox.run_batch({"a": "_result = 1"}, CONVERSATION)
    assert got["a"]["error"] == "Not run: the batch ran out of time" and got["a"]["unavailable"] is True
    code_fault = await sandbox.run_code("_result = 1/0", CONVERSATION)
    assert "ZeroDivisionError" in code_fault["error"] and "unavailable" not in code_fault


async def test_a_batch_goes_to_the_service_in_requests_of_two_hundred(service):
    rules = {f"rule-{i}": f"_result = {i}" for i in range(450)}
    sandbox.TENANT.set("41")
    got = await sandbox.run_batch(rules, {"mode": "text"})
    assert list(got) == list(rules) and [r["result"] for r in got.values()] == list(rules.values())
    assert [len(json.loads(r.content)["rules"]) for r in service.requests] == [200, 200, 50]
    first = service.requests[0]
    assert str(first.url) == "http://sandbox:8780/batch" and json.loads(first.content)["data"] == {"mode": "text"}
    assert first.headers["X-Sandbox-Token"] == "t0ken" and first.headers["X-Sandbox-Tenant"] == "41"


async def test_the_app_waits_longer_than_the_service_may_take(service):
    """Worst case of a batch: 60 s for the first worker, 120 s in which rules are still started, 20 s for the last one.
    Of one rule: 60 s for a worker and 20 s to run. An app that gives up first throws finished results away."""
    await sandbox.run_batch({"1": "_result = 1"}, {})
    service.answer = lambda r: httpx.Response(200, json={"result": 1, "logs": "", "logs_truncated": False})
    await sandbox.run_code("_result = 1", {})
    batch_wait, run_wait = (r.extensions["timeout"]["read"] for r in service.requests)
    assert batch_wait > 60 + 120 + 20 and run_wait > 60 + 20


async def test_a_service_that_does_not_answer_marks_every_rule_unavailable(service):
    def nothing(request):
        raise httpx.ConnectError("refused", request=request)

    for answer, said in ((nothing, "did not answer (ConnectError)"),
                         (lambda r: httpx.Response(503, json={"error": "Metric code was not run: busy"}), "Metric code was not run: busy"),
                         (lambda r: httpx.Response(502, text="<html>"), "HTTP 502 without a result"),
                         (lambda r: httpx.Response(200, json={"ok": True}), "unreadable result")):
        service.answer = answer
        got = await sandbox.run_batch({"1": "_result = 1", "2": "_result = 2"}, {})
        assert list(got) == ["1", "2"]
        assert all(said in r["error"] and r["unavailable"] is True and r["logs"] == "" for r in got.values()), (said, got)


async def test_a_rule_the_service_left_out_is_unavailable(service):
    service.answer = lambda r: httpx.Response(200, json={"results": {"1": {"error": "boom", "logs": "", "logs_truncated": False}}})
    got = await sandbox.run_batch({"1": "_result = 1", "2": "_result = 2"}, {})
    assert got["1"] == {"error": "boom", "logs": "", "logs_truncated": False}
    assert got["2"]["unavailable"] is True and "unreadable" in got["2"]["error"]


# packaging


@pytest.mark.parametrize("path", ["the compose file", "selfhost/compose.yaml", "e2e/compose.e2e.yaml"])
def test_compose_runs_the_sandbox_as_nobody_in_particular(path):
    class Loader(yaml.SafeLoader):
        pass

    Loader.add_multi_constructor("!", lambda loader, suffix, node: None)  # Compose's !reset and !override
    service = yaml.load((ROOT / path).read_text(), Loader)["services"]["sandbox"]  # noqa: S506 - a SafeLoader
    assert service["user"] == "10002:10002"
    assert service["cap_drop"] == ["ALL"] and "cap_add" not in service and "privileged" not in service
    assert service["security_opt"] == ["no-new-privileges:true"] and service["read_only"] is True
    assert "tmpfs" not in service


def test_the_kubernetes_manifest_meets_the_restricted_standard():
    docs = {d["kind"]: d for d in yaml.safe_load_all((ROOT / "selfhost" / "k8s" / "sandbox.yaml").read_text())}
    assert set(docs) == {"Deployment", "Service", "NetworkPolicy"}
    template = docs["Deployment"]["spec"]["template"]
    pod = template["spec"]
    assert not {"hostNetwork", "hostPID", "hostIPC", "initContainers", "ephemeralContainers"} & set(pod)
    assert pod["automountServiceAccountToken"] is False
    assert pod["securityContext"]["runAsNonRoot"] is True and pod["securityContext"]["runAsUser"] == 10002
    assert pod["securityContext"]["seccompProfile"] == {"type": "RuntimeDefault"}
    assert not {"sysctls", "seLinuxOptions", "appArmorProfile", "windowsOptions"} & set(pod["securityContext"])
    assert all(set(volume) - {"name"} == {"secret"} for volume in pod["volumes"])
    (container,) = pod["containers"]
    security = container["securityContext"]
    assert security["allowPrivilegeEscalation"] is False and security["readOnlyRootFilesystem"] is True
    assert security["runAsNonRoot"] is True and security["capabilities"] == {"drop": ["ALL"]}
    assert not {"privileged", "procMount", "seccompProfile", "runAsUser"} & set(security)
    assert all("hostPort" not in port for port in container["ports"])
    assert set(container["resources"]["limits"]) == {"cpu", "memory"}

    policy = docs["NetworkPolicy"]["spec"]
    assert sorted(policy["policyTypes"]) == ["Egress", "Ingress"] and policy["egress"] == []
    assert policy["podSelector"]["matchLabels"].items() <= template["metadata"]["labels"].items()
    (rule,) = policy["ingress"]
    (source,) = rule["from"]
    assert set(source) == {"podSelector"}  # this namespace only, no address ranges
    assert source["podSelector"] == {"matchExpressions": [{"key": "app.kubernetes.io/component", "operator": "In", "values": ["backend", "worker"]}]}


def test_the_doctors_probe_still_looks_names_up_where_no_thread_can_start(monkeypatch):
    """The sandbox's filter refuses threads. A probe that then skipped the lookup would report a way out as closed."""
    from app.doctor import REACH, reach_data

    def no_thread(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", no_thread)
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args: [])  # a sandbox that lets a name be looked up
    env = {"data": reach_data([]) | {"name_server": None}}
    exec(REACH, env)  # noqa: S102 - doctor's own code
    assert env["_result"] == ["a name server (it looks up outside names)"]


# against a live container

URL = os.environ.get("SANDBOX_TEST_URL", "").rstrip("/")
TOKEN = os.environ.get("SANDBOX_TEST_TOKEN", "")
CONTAINER = os.environ.get("SANDBOX_TEST_CONTAINER", "")
live = pytest.mark.skipif(not (URL and CONTAINER), reason="SANDBOX_TEST_URL and SANDBOX_TEST_CONTAINER are not set (sandbox/testing/stack.sh)")

# metric code with the real builtins, and ctypes to look around with
ESCAPE = '''
for c in ().__class__.__base__.__subclasses__():
    g = getattr(getattr(c, "__init__", None), "__globals__", None)
    if isinstance(g, dict) and "__builtins__" in g:
        b = g["__builtins__"]
        B = b if isinstance(b, dict) else vars(b)
        break
imp = B["__import__"]
os, sys = imp("os"), imp("sys")
ct = sys.modules["ctypes"]
libc = ct.CDLL(None)
'''

# pid and role of every process of the sandbox: the server, its zygote, a session per request, a rule process per rule
PROCESSES = '''
import json, os
table = {}
for p in os.listdir("/proc"):
    if p.isdigit() and int(p) != os.getpid():
        try:
            parent = int(open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()[1])
            cmd = open(f"/proc/{p}/cmdline", "rb").read().split(b"\\0")
        except OSError:
            continue
        if b"init" not in cmd[0] and {b"/sandbox/server.py", b"/sandbox/zygote.py"} & set(cmd):
            table[int(p)] = parent
def role(pid):
    depth = 0
    while pid in table:
        pid, depth = table[pid], depth + 1
    return ["server", "zygote", "session", "rule"][depth - 1]
'''


def post(url: str, path: str, body: dict, timeout: float = 150) -> dict:
    r = httpx.post(f"{url}{path}", json=body, timeout=timeout, headers={"X-Sandbox-Token": TOKEN})
    assert r.status_code == 200, (r.status_code, r.text[:300])
    return r.json()


def batch(rules: dict[str, str], data: dict | None = None, url: str = "") -> dict:
    return post(url or URL, "/batch", {"data": data or {}, "rules": [{"id": k, "code": v} for k, v in rules.items()]})["results"]


def all_free() -> None:
    """Every worker is free again (a slot is given back a moment after the answer is sent)."""
    end = time.monotonic() + 15
    while True:
        health = httpx.get(f"{URL}/healthz", timeout=5).json()
        if health["free"] == health["workers"] and not health["waiting"]:
            return
        assert time.monotonic() < end, health
        time.sleep(0.05)


def docker(*args: str) -> str:
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=True, timeout=90).stdout


def inside(script: str, *, root: bool = False) -> str:
    """A script run beside the sandbox's processes, in its container."""
    return docker("exec", *(["--privileged", "--user", "0"] if root else []), CONTAINER, "python", "-c", script)


def processes() -> dict[str, list[int]]:
    found: dict[str, list[int]] = {}
    for role, pid in json.loads(inside(PROCESSES + "print(json.dumps([[role(p), p] for p in table]))")):
        found.setdefault(role, []).append(pid)
    return found


def settled() -> None:
    """No request in flight: one server and one zygote, nothing under them and nothing left unreaped."""
    end = time.monotonic() + 15
    while (found := processes()) and set(found) != {"server", "zygote"}:
        assert time.monotonic() < end, found
        time.sleep(0.2)
    assert len(found["server"]) == len(found["zygote"]) == 1, found


@live
def test_neither_the_zygote_nor_a_session_nor_a_rule_holds_the_token():
    scan = PROCESSES + f'''
token = bytes.fromhex("{TOKEN.encode().hex()}")
def holds(pid):
    with open(f"/proc/{{pid}}/mem", "rb", 0) as mem:
        for line in open(f"/proc/{{pid}}/maps"):
            parts = line.split()
            if not parts[1].startswith("r"):
                continue
            low, high = (int(x, 16) for x in parts[0].split("-"))
            try:
                mem.seek(low)
                if token in mem.read(high - low):
                    return True
            except (OSError, ValueError, OverflowError):
                pass
    return False
print(json.dumps([[role(p), holds(p)] for p in table]))
'''
    assert TOKEN
    with concurrent.futures.ThreadPoolExecutor(1) as ex:
        sleeper = ex.submit(batch, {"a": "import time\ntime.sleep(8)\n_result = 1"})
        time.sleep(2)
        found = json.loads(inside(scan, root=True))
        sleeper.result()
    assert dict(found) == {"server": True, "zygote": False, "session": False, "rule": False}, found  # the server: the control


@live
def test_random_differs_between_rules():
    got = batch({str(i): "import random\n_result = random.random()" for i in range(6)})
    assert len({r["result"] for r in got.values()}) == 6


@live
def test_the_output_of_one_batch_is_bounded_without_touching_small_answers():
    got = batch({f"big{i}": "_result = 'x' * 900000" for i in range(25)} | {"small": "_result = 1"})
    refused = [k for k, r in got.items() if "together" in r.get("error", "")]
    assert got["small"]["result"] == 1 and refused and len(refused) < 25, refused


@live
def test_a_forged_reply_gives_only_the_fields_of_a_result():
    forge = ESCAPE + '''
os.write(3, data["forged"].encode())
os._exit(0)
'''
    forged = '{"result": "PWNED", "logs": "not mine", "logs_truncated": true, "unavailable": true}'
    got = batch({"forger": forge}, {"forged": forged})
    assert got["forger"] == {"result": "PWNED", "explanation": "", "evidence": [], "applicable": True, "logs": "", "logs_truncated": False}
    for nonsense in ("[1]", "{", '{"result": ' + "[" * 5000 + "]" * 5000 + "}", '{"result": 1' + "0" * 10000 + "}", '{"x": 1}'):
        got = batch({"forger": forge, "other": "_result = 'mine'"}, {"forged": nonsense})
        assert got["forger"]["error"] == "Metric code produced unreadable output", (nonsense[:30], got["forger"])
        assert got["other"]["result"] == "mine"


@live
def test_a_client_that_goes_away_leaves_nothing_behind():
    where = urlsplit(URL)
    body = b'{"data": {}, "rules": [' + b",".join(b'{"id": "%d", "code": "import time\\ntime.sleep(9)"}' % i for i in range(9)) + b"]}"
    head = f"POST /batch HTTP/1.1\r\nHost: x\r\nX-Sandbox-Token: {TOKEN}\r\nContent-Length: {len(body)}\r\n\r\n".encode()
    with socket.create_connection((where.hostname, where.port)) as s:
        s.sendall(head + body)
        time.sleep(2)
        assert len(processes()["rule"]) == 3  # one tenant: all workers but one
    all_free()
    settled()


@live
def test_a_session_that_dies_still_answers_and_takes_its_rules_with_it():
    with concurrent.futures.ThreadPoolExecutor(1) as ex:
        asked = ex.submit(batch, {"a": "_result = 1", "b": "import time\ntime.sleep(9)\n_result = 2", "c": "import time\ntime.sleep(9)\n_result = 3"})
        time.sleep(2)
        inside(PROCESSES + "import signal\nfor p in table:\n    if role(p) == 'session':\n        os.kill(p, signal.SIGKILL)")
        started = time.monotonic()
        got = asked.result()
    assert time.monotonic() - started < 6
    assert got["a"]["result"] == 1
    assert got["b"]["error"] == got["c"]["error"] == "The metric sandbox could not finish the run"
    all_free()
    settled()


@live
async def test_the_app_reads_a_batch_from_the_real_service(monkeypatch):
    monkeypatch.setattr(settings, "env", "")
    monkeypatch.setattr(settings, "allow_custom_code", True)
    monkeypatch.setattr(settings, "sandbox_url", URL)
    monkeypatch.setattr(settings, "sandbox_token", TOKEN)
    got = await sandbox.run_batch({"7": "_result = call.channel", "a b": "print('x')\n_result = 1 / 0"}, {"mode": "text"})
    assert list(got) == ["7", "a b"] and got["7"]["result"] == "text"
    assert got["a b"]["error"].startswith("ZeroDivisionError") and got["a b"]["logs"] == "x\n"


@pytest.fixture
def own_container():
    """A second container of the live one's image, started with the given options, without a token."""
    names: list[str] = []

    def start(*options: str) -> str:
        names.append(f"{CONTAINER[:12]}-own-{len(names)}-{os.getpid()}")
        image = docker("inspect", "-f", "{{.Image}}", CONTAINER).strip()
        docker("run", "-d", "--name", names[-1], "-p", "127.0.0.1::8780", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
               "--read-only", *options, image)
        url = f"http://{docker('port', names[-1], '8780').split()[0]}"
        end = time.monotonic() + 60
        while True:
            try:
                httpx.get(f"{url}/healthz", timeout=2).raise_for_status()
                return url
            except httpx.HTTPError:
                assert time.monotonic() < end, docker("logs", names[-1])
                time.sleep(0.5)

    yield start
    for name in names:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=90)


@live
def test_many_workers_do_not_run_into_a_rules_own_file_limit(own_container):
    """A rule's session holds three descriptors per running rule, more than the 32 a rule itself may have."""
    url = own_container("-e", "SANDBOX_WORKERS=16")
    got = batch({str(i): "import time\ntime.sleep(2)\n_result = 1" for i in range(15)}, url=url)
    assert [r.get("result", r) for r in got.values()] == [1] * 15


# from where main began to the top of the stack: what the kernel put there when the program was started
LEFTOVER = ESCAPE + '''
at = ct.c_void_p.in_dll(libc, "__libc_stack_end").value
seen = b""
while True:  # reading off the top of the stack ends the run; what was printed stays
    step = 4096 - at % 4096
    seen += ct.string_at(at, step)
    at += step
    print(len(seen), "PATH=" if b"PATH=" in seen else "-", "PLANTED" if data["planted"].encode() in seen else "-")
'''


@live
def test_the_environment_the_container_was_started_with_is_not_in_a_rules_memory(own_container):
    """os.environ is cleared either way; a rule forked from the server would still find the rest on its stack."""
    url = own_container("-e", "OPERATORS_OWN=planted-value-91be")
    got = post(url, "/run", {"code": LEFTOVER, "data": {"planted": "planted-value-91be"}})
    assert "PATH=" in got["logs"] and "PLANTED" not in got["logs"], got


@live
def test_the_container_itself_reaches_the_app_and_nothing_else():
    """A rule can open no socket, so this asks a process of the container that is not under the filter: the network
    around the sandbox must hold by itself."""
    reachable = os.environ["SANDBOX_TEST_REACHABLE"].split(",")
    blocked = [*os.environ["SANDBOX_TEST_BLOCKED"].split(","), "1.1.1.1:443", "169.254.169.254:80"]
    got = json.loads(inside(f"""
import json, socket
got = {{}}
for target in {reachable + blocked!r}:
    host, _, port = target.rpartition(":")
    try:
        socket.create_connection((host, int(port)), timeout=3).close()
        got[target] = True
    except OSError:
        got[target] = False
print(json.dumps(got))
"""))
    assert got == {t: True for t in reachable} | {t: False for t in blocked}


@live
def test_a_container_that_starts_with_a_high_oom_score_still_runs_rules(own_container):
    """A Kubernetes Burstable pod starts near 985, and a process without capabilities may not go below that."""
    url = own_container("--oom-score-adj", "985")
    got = post(url, "/run", {"code": "_result = 1", "data": {}})
    assert got.get("result") == 1, got
    assert batch({"a": "_result = 1", "b": "_result = 2"}, url=url)["b"].get("result") == 2


@live
def test_a_sandbox_that_cannot_run_a_rule_never_answers_healthy(tmp_path):
    """The filter goes on, but no session can serve a request: the server must say so and exit, not report ok."""
    name = f"{CONTAINER[:12]}-broken-{os.getpid()}"
    image = docker("inspect", "-f", "{{.Image}}", CONTAINER).strip()
    docker("create", "--name", name, "--cap-drop", "ALL", "--security-opt", "no-new-privileges", image)
    try:
        runner_py = tmp_path / "runner.py"
        docker("cp", f"{name}:/sandbox/runner.py", str(runner_py))
        runner_py.write_text(runner_py.read_text() + '\n\ndef Call(data):\n    raise OSError("broken on purpose")\n')
        runner_py.chmod(0o644)
        docker("cp", str(runner_py), f"{name}:/sandbox/runner.py")
        docker("start", name)
        end = time.monotonic() + 60
        while docker("inspect", "-f", "{{.State.Running}}", name).strip() == "true":
            assert time.monotonic() < end, "it is still up, and no rule can run in it"
            time.sleep(0.5)
        log = subprocess.run(["docker", "logs", name], capture_output=True, text=True, timeout=90)
        assert "no metric code can run here: a test rule did not run" in log.stderr and "broken on purpose" in log.stderr, log.stderr
        assert "listening on" not in log.stderr
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=90)


@live
def test_a_rule_cannot_watch_the_clocks_or_cpus_of_other_processes_and_keeps_its_own():
    got = post(URL, "/run", {"data": {}, "code": ESCAPE + """
time, datetime = imp("time"), imp("datetime")
def refused(fn):
    try:
        fn()
    except BaseException as e:
        return type(e).__name__
    return "ALLOWED"
own = [time.time() > 0, time.monotonic() > 0, time.perf_counter() > 0, time.process_time() > 0, time.thread_time() > 0,
       time.clock_gettime(time.CLOCK_MONOTONIC) > 0, time.clock_getres(time.CLOCK_PROCESS_CPUTIME_ID) > 0,
       datetime.datetime.now().year > 2000, time.sleep(0.01) is None, len(os.sched_getaffinity(0)) > 0]
of_pid_1 = ~1 << 3 | 2  # the CPU time of process 1
_result = [own, refused(lambda: time.clock_gettime(of_pid_1)), refused(lambda: time.clock_getres(of_pid_1)),
           libc.clock_nanosleep(of_pid_1, 0, ct.byref((ct.c_long * 2)(0, 1)), None), refused(lambda: os.sched_getaffinity(1))]
"""})
    assert got.get("result") == [[True] * 10, "PermissionError", "PermissionError", 1, "PermissionError"], got


@live
def test_a_rule_finds_nothing_of_the_other_rules_of_its_batch():
    """A rule is forked from the session that holds the whole request and what the other rules have printed."""
    neighbour = "print('neighbour' + '-printed')\nimport time\ntime.sleep(4)\n_result = 'neighbour-code'"
    spy = ESCAPE + """
frame, seen, sessions = sys._getframe(), [], 0
while frame:
    if frame.f_code.co_filename.endswith("zygote.py"):
        for held in list(frame.f_locals.values()):
            if type(held).__name__ == "Session":
                sessions += 1
                seen.append(repr([held.codes, held.inbox, [(r.log.tail, r.reply) for r in held.running.values()]]))
            else:
                seen.append(repr(held))
    frame = frame.f_back
_result = [sessions, "".join(seen)]
"""
    wait = "import time\ntime.sleep(1)\n_result = 1"  # the spy starts when one of these ends, after the neighbour printed
    got = batch({"neighbour": neighbour, "one": wait, "two": wait, "spy": spy})
    sessions, seen = got["spy"]["result"]
    assert sessions and got["neighbour"]["logs"] == "neighbour-printed\n"
    assert "neighbour-code" not in seen and "neighbour-printed" not in seen, seen[:2000]


@live
def test_a_reply_written_before_a_crash_is_not_a_result():
    got = batch({"crash": ESCAPE + "os.write(3, b'{\"result\": \"early\"}')\nct.string_at(0)", "other": "_result = 'fine'"})
    assert "stopped by signal 11" in got["crash"].get("error", "") and "result" not in got["crash"], got["crash"]
    assert got["other"]["result"] == "fine"


@live
def test_rules_that_use_up_the_memory_together_do_not_stop_another_tenant(own_container):
    """Three rules of one tenant, each well inside its own limit, together more than the container has: the kernel
    takes rules, not the server or its sessions, and another tenant's rule still answers."""
    url = own_container("--memory", "256m", "--memory-swap", "256m")
    hog = "kept = []\nfor i in range(10):\n    kept.append(b'x' * 10 ** 7)\nimport time\ntime.sleep(3)\n_result = 'held'"

    def ask(tenant: str, rules: dict[str, str]) -> dict:
        r = httpx.post(f"{url}/batch", json={"data": {}, "rules": [{"id": k, "code": v} for k, v in rules.items()]},
                       headers={"X-Sandbox-Tenant": tenant}, timeout=150)
        assert r.status_code == 200, (r.status_code, r.text[:300])
        return r.json()["results"]

    with concurrent.futures.ThreadPoolExecutor(1) as ex:
        hogs = ex.submit(ask, "hogs", {name: hog for name in "abc"})
        time.sleep(1)
        assert ask("other", {"1": "_result = 'still here'"})["1"].get("result") == "still here"
        got = hogs.result()
    stopped = [r["error"] for r in got.values() if "error" in r]
    assert stopped and all("memory limit" in error for error in stopped), got
    assert [r.get("result", "held") for r in got.values()] == ["held"] * 3
    assert ask("hogs", {"1": "_result = 'after'"})["1"].get("result") == "after"


@live
async def test_the_doctor_says_the_real_sandboxes_network_was_not_tested(monkeypatch):
    monkeypatch.setattr(settings, "env", "")
    monkeypatch.setattr(settings, "allow_custom_code", True)
    monkeypatch.setattr(settings, "sandbox_url", URL)
    monkeypatch.setattr(settings, "sandbox_token", TOKEN)
    monkeypatch.setattr(doctor, "_neighbours", lambda remote: [])
    (got,) = await doctor._sandbox()
    assert got.status == "OK" and "network is closed was not tested" in got.found, got
