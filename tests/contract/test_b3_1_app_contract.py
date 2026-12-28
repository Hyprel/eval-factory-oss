# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B3-1's contract without a container:
run_batch and run_code against a stand-in service, no host fallback on a server, the developer's local path, the
Compose files, the Kubernetes manifest and CI."""
from __future__ import annotations

import asyncio
import base64
import fnmatch
import inspect
import json
import os
import re
import shutil
import socket
import subprocess
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import yaml
from app.config import Settings, settings
from app.eval import code_policy, library, sandbox
from b3_1_support import PROBE, READ_ONLY_ATTEMPTS, call_data, check_call
from ci_workflow_support import github_context, run_jobs, workflow
from cryptography.fernet import Fernet

ROOT = Path(__file__).resolve().parents[2]
USER_CODE = "_result = data['a'] * 7  # written by a user"
OK = {"result": 1, "explanation": "e", "evidence": [], "applicable": True, "logs": "printed\n", "logs_truncated": True}
FAILED = {"error": "ValueError: boom (line 1)", "logs": "l", "logs_truncated": False, "traceback": "Traceback\n  boom"}


def library_code() -> str:
    return next(s["code"] for s in library.library() if s["builtin_key"] == "conversation_length")


def run_batch(rules: dict[str, str], data: dict[str, Any]) -> Any:
    """§3.4: `async def run_batch(rules, data)`. Looked up at call time, so that the other tests run without it."""
    return getattr(sandbox, "run_batch")(rules, data)


# a stand-in for the service


@contextmanager
def service(answer: Callable[[str, Any], tuple[int, bytes]] | None = None) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    seen: list[dict[str, Any]] = []

    def default(path: str, body: Any) -> tuple[int, bytes]:
        if path == "/batch":
            return 200, json.dumps({"results": {r["id"]: {**OK, "result": "ran " + r["code"]} for r in body["rules"]}}).encode()
        return 200, json.dumps({**OK, "result": "ran " + body["code"]}).encode()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            seen.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body})
            status, out = (answer or default)(self.path, body)
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, format: str, *args: object):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", seen
    finally:
        server.shutdown()
        server.server_close()


def use(monkeypatch: pytest.MonkeyPatch, url: str, *, env: str = "", allow: bool | None = True) -> None:
    monkeypatch.setattr(settings, "env", env)
    monkeypatch.setattr(settings, "allow_custom_code", allow)
    monkeypatch.setattr(settings, "sandbox_url", url)
    monkeypatch.setattr(settings, "sandbox_token", "the-token")


def test_the_two_signatures():
    assert list(inspect.signature(sandbox.run_code).parameters) == ["code", "data"]
    assert list(inspect.signature(getattr(sandbox, "run_batch")).parameters) == ["rules", "data"]
    assert inspect.iscoroutinefunction(getattr(sandbox, "run_batch"))


async def test_run_code_speaks_run(monkeypatch: pytest.MonkeyPatch):
    with service() as (url, seen):
        use(monkeypatch, url)
        out = await sandbox.run_code("_result = 1", {"a": 1})
    assert out == {**OK, "result": "ran _result = 1"}
    assert [(r["path"], r["body"]) for r in seen] == [("/run", {"code": "_result = 1", "data": {"a": 1}})]
    assert seen[0]["headers"]["x-sandbox-token"] == "the-token"


async def test_run_batch_sends_one_request_and_gives_every_key_back(monkeypatch: pytest.MonkeyPatch):
    rules = {"12": "first", "13": "second", "b": "third"}

    def answer(path: str, body: Any) -> tuple[int, bytes]:
        got = {r["id"]: {**OK, "result": "ran " + r["code"]} for r in body["rules"]}
        got["13"] = FAILED
        return 200, json.dumps({"results": got}).encode()

    token = sandbox.TENANT.set("41")
    try:
        with service(answer) as (url, seen):
            use(monkeypatch, url)
            out = await run_batch(rules, {"a": 1})
    finally:
        sandbox.TENANT.reset(token)
    assert out == {"12": {**OK, "result": "ran first"}, "13": FAILED, "b": {**OK, "result": "ran third"}}
    assert [r["path"] for r in seen] == ["/batch"]
    assert seen[0]["body"] == {"data": {"a": 1}, "rules": [{"id": i, "code": c} for i, c in rules.items()]}
    assert seen[0]["headers"]["x-sandbox-token"] == "the-token"
    assert seen[0]["headers"]["x-sandbox-tenant"] == "41"


async def test_run_batch_asks_may_run_for_each_rule(monkeypatch: pytest.MonkeyPatch):
    with service() as (url, seen):
        use(monkeypatch, url, allow=False)
        out = await run_batch({"mine": USER_CODE, "ours": library_code()}, {"a": 1})
        refused = code_policy.refused_message()
    assert set(out) == {"mine", "ours"}
    assert out["mine"]["error"] == refused and "result" not in out["mine"] and not out["mine"].get("unavailable")
    assert out["ours"]["result"] == "ran " + library_code()
    assert [r["id"] for request in seen for r in request["body"]["rules"]] == ["ours"], "refused code must not leave the app"


async def test_run_batch_with_every_rule_refused_or_none_at_all_asks_nobody(monkeypatch: pytest.MonkeyPatch):
    with service() as (url, seen):
        use(monkeypatch, url, allow=False)
        out = await run_batch({"a": USER_CODE, "b": USER_CODE + " "}, {})
        assert await run_batch({}, {}) == {}
    assert set(out) == {"a", "b"} and all(v["error"] == code_policy.REFUSED for v in out.values())
    assert seen == []


def closed_port() -> str:
    """An address nothing listens on: bound, never listening, and let go after the test's requests are refused."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    CLOSED.append(s)
    return f"http://127.0.0.1:{s.getsockname()[1]}"


CLOSED: list[socket.socket] = []
NO_ANSWERS: dict[str, tuple[int, bytes] | None] = {
    "nothing_listens": None,
    "busy": (503, b'{"error": "Metric code was not run: the metric sandbox is busy; try again shortly"}'),
    "bad_token": (401, b'{"error": "the metric sandbox refused the request (bad token)"}'),
    "html_500": (500, b"<html>oops</html>"),
    "not_json": (200, b"not json"),
    "not_a_batch_answer": (200, b'{"something": "else"}'),
}


@pytest.mark.parametrize("how", list(NO_ANSWERS))
async def test_every_rule_says_when_the_service_does_not_answer(monkeypatch: pytest.MonkeyPatch, how: str):
    reply = NO_ANSWERS[how]
    with service(None if reply is None else lambda *_: reply) as (url, seen):
        use(monkeypatch, closed_port() if reply is None else url)
        out = await run_batch({"a": "one", "b": "two"}, {})
    assert set(out) == {"a", "b"}
    for got in out.values():
        assert got["error"] and got["unavailable"] is True and "result" not in got, got
    if how in ("busy", "bad_token"):
        assert out["a"]["error"] == json.loads(NO_ANSWERS[how][1])["error"]  # type: ignore[index]


async def test_a_rule_the_service_left_out_still_comes_back(monkeypatch: pytest.MonkeyPatch):
    with service(lambda path, body: (200, json.dumps({"results": {"a": OK, "stranger": OK}}).encode())) as (url, _):
        use(monkeypatch, url)
        out = await run_batch({"a": "one", "b": "two"}, {})
    assert set(out) == {"a", "b"}
    assert out["a"] == OK and out["b"]["error"] and out["b"]["unavailable"] is True


async def test_run_batch_gives_back_every_key_of_a_long_list(monkeypatch: pytest.MonkeyPatch):
    def answer(path: str, body: Any) -> tuple[int, bytes]:
        if not 1 <= len(body["rules"]) <= 200:
            return 400, b'{"error": "1 to 200 rules"}'
        return 200, json.dumps({"results": {r["id"]: OK for r in body["rules"]}}).encode()

    rules = {str(i): f"_result = {i}" for i in range(250)}
    with service(answer) as (url, _):
        use(monkeypatch, url)
        out = await run_batch(rules, {})
    assert set(out) == set(rules)
    assert all("result" in v or v.get("error") for v in out.values())


async def test_run_batch_over_4_mb_is_not_sent(monkeypatch: pytest.MonkeyPatch):
    with service() as (url, seen):
        use(monkeypatch, url)
        out = await run_batch({"a": "one", "b": "two"}, {"big": "x" * (5 * 1024 * 1024)})
    assert set(out) == {"a", "b"} and seen == []
    for got in out.values():
        assert "larger than the sandbox accepts" in got["error"] and got["unavailable"] is True


# no host fallback (§3.4, §3.6 item 10)


@pytest.fixture
def no_process(monkeypatch: pytest.MonkeyPatch) -> Callable[[], list[str]]:
    """From the moment it is called, anything that would start a process is noted and refused."""
    started: list[str] = []

    def arm() -> list[str]:
        def refuse(name: str):
            def spawn(*args: Any, **kwargs: Any):
                started.append(name)
                raise AssertionError(f"{name}: metric code must not start a process on this server")
            return spawn

        for module, name in ((asyncio, "create_subprocess_exec"), (asyncio, "create_subprocess_shell"), (subprocess, "Popen"),
                             (os, "fork"), (os, "posix_spawn"), (os, "posix_spawnp")):
            monkeypatch.setattr(module, name, refuse(name))
        return started

    return arm


def names_the_sandbox(out: dict[str, Any], code: str) -> None:
    assert "result" not in out and out.get("error"), out
    if code == USER_CODE and settings.allow_custom_code is not True and out["error"] == code_policy.refused_message():
        return  # "a refused rule answers its reason": may_run turns a user's rule down before the sandbox is missed
    assert "sandbox" in out["error"].lower(), out


@pytest.mark.parametrize("url", ["", "  "], ids=["unset", "blank"])
@pytest.mark.parametrize("allow", [None, True, False], ids=["default", "allowed", "off"])
@pytest.mark.parametrize("env", ["production", "selfhost"])
async def test_without_the_service_a_server_runs_no_metric_code(monkeypatch: pytest.MonkeyPatch, no_process: Callable[[], list[str]], env: str, allow: bool | None, url: str):
    codes = {"ours": library_code(), "mine": USER_CODE}
    use(monkeypatch, url, env=env, allow=allow)
    started = no_process()
    for code in codes.values():
        names_the_sandbox(await sandbox.run_code(code, {"a": 1, "transcript_json": []}), code)
    out = await run_batch(codes, {"a": 1, "transcript_json": []})
    assert set(out) == set(codes)
    for rule, got in out.items():
        names_the_sandbox(got, codes[rule])
    assert started == []


def test_the_missing_sandbox_does_not_stop_the_server_starting():
    good = {"vault_key": Fernet.generate_key().decode(), "app_url": "https://bench.example.test", "cors_origins": "https://bench.example.test"}
    production = Settings(_env_file=None, env="production", sandbox_url="", sandbox_token="", cf_access_team_domain="t", cf_access_aud="a", **good)  # pyright: ignore[reportCallIssue]
    assert not [p for p in production.production_problems() if "SANDBOX" in p]
    selfhost = Settings(_env_file=None, env="selfhost", sandbox_url="", sandbox_token="", allow_custom_code=False, **good)  # pyright: ignore[reportCallIssue]
    assert not [p for p in selfhost.production_problems() if "SANDBOX" in p]


# the developer's local path speaks the same protocol (§3.4)


@pytest.fixture
def local(monkeypatch: pytest.MonkeyPatch) -> None:
    use(monkeypatch, "", env="", allow=True)


RULE_OK_KEYS = {"result", "explanation", "evidence", "applicable", "logs", "logs_truncated"}
RULE_ERROR_KEYS = {"error", "logs", "logs_truncated", "traceback"}


async def test_local_results_have_the_documented_fields(local: None):
    out = await sandbox.run_code("print('one')\nprint('two')\n_result = 1", {})
    assert set(out) == RULE_OK_KEYS, out
    assert (out["result"], out["logs"], out["logs_truncated"]) == (1, "one\ntwo\n", False)


async def test_local_logs_are_the_last_16000_characters(local: None):
    out = await sandbox.run_code("for i in range(3000):\n    print(f'line-{i:06d}')\n_result = 1", {})
    assert out["logs"] == "".join(f"line-{i:06d}\n" for i in range(3000))[-16000:] and out["logs_truncated"] is True


async def test_local_traceback_shows_the_metrics_own_line(local: None):
    out = await sandbox.run_code('print("before")\ndef f(row):\n    return row["nope_q7"]\n_result = f({})', {})
    assert set(out) == RULE_ERROR_KEYS, out
    assert "KeyError" in out["error"] and out["logs"] == "before\n"
    tb = out["traceback"]
    assert 'return row["nope_q7"]' in tb and "_result = f({})" in tb and "line 3" in tb, tb
    assert "sandbox_runner" not in tb and ".py" not in tb and len(tb) <= 4000, tb


async def test_local_logs_survive_a_timeout(local: None):
    out = await sandbox.run_code("import time\nprint('before the sleep')\ntime.sleep(60)\n_result = 1", {})
    assert "timed out after 10s" in out["error"], out
    assert (out["logs"], out["logs_truncated"], out["traceback"]) == ("before the sleep\n", False, "")


@pytest.mark.alone  # it needs 5 CPU-seconds inside the 10 s wall timeout, which a full machine does not give it
async def test_local_logs_survive_the_cpu_limit(local: None):
    out = await sandbox.run_code("print('before the loop')\nwhile True:\n    pass", {})
    assert "CPU time limit (5 s)" in out["error"] and out["logs"] == "before the loop\n", out


@pytest.mark.parametrize("mode", ["voice", "text"])
async def test_local_call_helper_field_by_field(local: None, mode: str):
    check_call(await sandbox.run_code(PROBE, call_data(mode)), channel=mode)


async def test_local_batch_runs_each_rule_alone(local: None):
    rules = {"spoil": "data['n'] = 9\nimport math\nmath.pi = 3\n_result = 1", "look": "import math\n_result = [data['n'], math.pi > 3.1]",
             "raises": "raise ValueError('boom')", "probe": PROBE, **READ_ONLY_ATTEMPTS}
    data = {**call_data(), "n": 1}
    out = await run_batch(rules, data)
    assert set(out) == set(rules)
    assert out["spoil"]["result"] == 1 and out["look"]["result"] == [1, True]
    assert "ValueError: boom" in out["raises"]["error"] and set(out["raises"]) == RULE_ERROR_KEYS
    for name in READ_ONLY_ATTEMPTS:
        assert "error" in out[name], (name, out[name])
    check_call(out["probe"])


async def test_local_batch_refuses_rule_by_rule(monkeypatch: pytest.MonkeyPatch):
    use(monkeypatch, "", allow=False)
    out = await run_batch({"mine": USER_CODE, "ours": library_code()}, {"a": 1, "transcript_json": []})
    assert out["mine"]["error"] == code_policy.REFUSED
    assert "error" not in out["ours"] and "result" in out["ours"], out


# Compose (§3.5)


def first(*paths: str) -> Path:
    return next((ROOT / p for p in paths if (ROOT / p).is_file()), ROOT / paths[0])


def compose(path: str) -> dict[str, Any]:
    return yaml.safe_load((ROOT / path if path != "selfhost/compose.yaml" else first(path, "compose.yaml")).read_text())


COMPOSE_FILES = ["selfhost/compose.yaml", "the compose file", "e2e/compose.e2e.yaml"]


@pytest.mark.parametrize("path", COMPOSE_FILES)
def test_compose_runs_the_sandbox_as_10002_with_no_capability(path: str):
    file = compose(path)
    service = file["services"]["sandbox"]
    assert str(service.get("user")) == "10002:10002"
    assert service.get("cap_drop") == ["ALL"] and not service.get("cap_add")
    options = service.get("security_opt") or []
    assert any(re.fullmatch(r"no-new-privileges([:=]true)?", o) for o in options), options
    assert not [o for o in options if "unconfined" in o], options
    assert service.get("read_only") is True
    assert not service.get("privileged")
    for key in ("pid", "ipc", "network_mode", "userns_mode"):
        assert service.get(key) != "host", key
    assert not service.get("ports") and not service.get("devices")
    networks = list(service["networks"])
    assert len(networks) == 1 and file["networks"][networks[0]]["internal"] is True


def test_deploy_token_file_is_readable_by_uid_10002_and_not_by_others(tmp_path: Path):
    """§3.5. the compose file hands the sandbox a file that deploy/fetch-secrets.sh writes on the VM; a container sees
    its owner and mode. Run the script against a stand-in Secret Manager, noting every change of owner."""
    service = compose("the compose file")["services"]["sandbox"]
    if "sandbox_token" not in [s if isinstance(s, str) else s.get("source") for s in service.get("secrets", [])]:
        pytest.skip("the token no longer comes as a Compose secret: check by hand how uid 10002 reads it")
    if not all(shutil.which(t) for t in ("bash", "curl", "sha256sum")):
        pytest.skip("needs bash, curl and sha256sum")
    secrets = {"voice-bench-dev-db-password": "pw", "dev-vault-key": "vault", "voice-bench-better-auth-secret": "auth",
               "voice-bench-cf-tunnel-token": "tunnel", "voice-bench-piimask-tag-key": "tag"}

    class Fake(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object):
            pass

        def do_GET(self):
            if self.path.endswith("/token"):
                return self._send(200, b'{"access_token":"fake","expires_in":3599}')
            name = self.path.split("/secrets/")[1].split("/")[0]
            if name not in secrets:
                return self._send(404, b'{"error":{"message":"Secret not found"}}')
            self._send(200, ('{"payload":{"data":"%s"}}' % base64.b64encode(secrets[name].encode()).decode()).encode())

        def _send(self, status: int, body: bytes):
            self.send_response(status)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    log = tmp_path / "chown.log"
    shims = tmp_path / "bin"
    shims.mkdir()
    for tool in ("chown", "chgrp"):  # this test is not root: note what the script asks for
        (shims / tool).write_text(f'#!/bin/sh\necho "{tool} $*" >>"{log}"\n')
        (shims / tool).chmod(0o755)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    out = tmp_path / "secrets"
    env = {"PATH": f"{shims}{os.pathsep}{os.environ['PATH']}", "PROJECT": "p", "SECRETS_DIR": str(out), "METADATA_URL": base, "SECRET_MANAGER_URL": base}
    try:
        done = subprocess.run(["bash", str(ROOT / "deploy" / "fetch-secrets.sh")], env=env, capture_output=True, text=True, timeout=60)
    finally:
        server.shutdown()
        server.server_close()
    assert done.returncode == 0, done.stderr
    token = out / "sandbox.token"
    mode = token.stat().st_mode & 0o777
    owner = group = ""
    for line in (log.read_text().splitlines() if log.exists() else []):
        tool, *args = line.split()
        who, *targets = [a for a in args if not a.startswith("-")]
        if any(t.endswith("sandbox.token") for t in targets):
            if tool == "chgrp":
                group = who
            else:
                owner, _, g = who.partition(":")
                group = g or group
    readable = bool(mode & 0o004) or (owner == "10002" and bool(mode & 0o400)) or (group == "10002" and bool(mode & 0o040))
    assert readable, f"uid 10002 cannot read sandbox.token: mode {mode:o}, owner {owner or 'root'}, group {group or 'root'}"
    assert not mode & 0o004 or not out.stat().st_mode & 0o007, "others on the VM can read the token"
    assert not mode & 0o022, "the token must not be writable by others"


# the Kubernetes manifest (§3.5, §3.6 item 11): Pod Security Restricted


def manifest() -> dict[str, dict[str, Any]]:
    path = first("selfhost/k8s/sandbox.yaml", "k8s/sandbox.yaml")
    assert path.is_file(), "selfhost/k8s/sandbox.yaml is missing"
    docs = [d for d in yaml.safe_load_all(path.read_text()) if d]
    kinds = [d["kind"] for d in docs]
    for kind in ("Deployment", "Service", "NetworkPolicy"):
        assert kinds.count(kind) == 1, f"one {kind} expected, the file has {kinds}"
    assert set(kinds) <= {"Deployment", "Service", "NetworkPolicy", "ServiceAccount", "ConfigMap", "Secret", "Namespace", "PodDisruptionBudget"}, kinds
    return {d["kind"]: d for d in docs}


def pod() -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    template = manifest()["Deployment"]["spec"]["template"]
    spec = template["spec"]
    everyone = [*spec.get("initContainers", []), *spec["containers"], *spec.get("ephemeralContainers", [])]
    return template, spec, everyone


def effective(spec: dict[str, Any], container: dict[str, Any], key: str) -> Any:
    own = (container.get("securityContext") or {}).get(key)
    return own if own is not None else (spec.get("securityContext") or {}).get(key)


def test_k8s_pod_meets_baseline_controls():
    template, spec, containers = pod()
    for key in ("hostNetwork", "hostPID", "hostIPC"):
        assert not spec.get(key), key
    for context in [spec.get("securityContext") or {}, *[c.get("securityContext") or {} for c in containers]]:
        assert not context.get("privileged")
        assert context.get("procMount") in (None, "Default")
        assert (context.get("appArmorProfile") or {}).get("type") != "Unconfined"
        selinux = context.get("seLinuxOptions") or {}
        assert selinux.get("type") in (None, "", "container_t", "container_init_t", "container_kvm_t", "container_engine_t")
        assert not selinux.get("user") and not selinux.get("role")
        assert not (context.get("windowsOptions") or {}).get("hostProcess")
    safe_sysctls = {"kernel.shm_rmid_forced", "net.ipv4.ip_local_port_range", "net.ipv4.ip_unprivileged_port_start", "net.ipv4.tcp_syncookies", "net.ipv4.ping_group_range"}
    assert {s["name"] for s in (spec.get("securityContext") or {}).get("sysctls", [])} <= safe_sysctls
    for c in containers:
        assert not [p for p in c.get("ports", []) if p.get("hostPort")]
        for probe in ("livenessProbe", "readinessProbe", "startupProbe"):
            for action in ("httpGet", "tcpSocket"):
                assert not ((c.get(probe) or {}).get(action) or {}).get("host"), (probe, action)
    annotations = (template.get("metadata") or {}).get("annotations") or {}
    assert "unconfined" not in [v for k, v in annotations.items() if "apparmor" in k]


def test_k8s_pod_meets_restricted_controls():
    _, spec, containers = pod()
    allowed_volumes = {"configMap", "csi", "downwardAPI", "emptyDir", "ephemeral", "persistentVolumeClaim", "projected", "secret"}
    for volume in spec.get("volumes", []):
        assert set(volume) - {"name"} <= allowed_volumes, volume
    for c in containers:
        context = c.get("securityContext") or {}
        assert context.get("allowPrivilegeEscalation") is False, c["name"]
        assert effective(spec, c, "runAsNonRoot") is True, c["name"]
        assert effective(spec, c, "runAsUser") != 0
        assert (effective(spec, c, "seccompProfile") or {}).get("type") == "RuntimeDefault", c["name"]
        capabilities = context.get("capabilities") or {}
        assert capabilities.get("drop") == ["ALL"] and not capabilities.get("add"), c["name"]


def test_k8s_pod_has_what_the_contract_adds():
    _, spec, containers = pod()
    assert spec.get("automountServiceAccountToken") is False
    for volume in spec.get("volumes", []):
        for source in (volume.get("projected") or {}).get("sources", []):
            assert "serviceAccountToken" not in source
    for c in containers:
        assert (c.get("securityContext") or {}).get("readOnlyRootFilesystem") is True, c["name"]
        limits = (c.get("resources") or {}).get("limits") or {}
        assert "cpu" in limits and "memory" in limits, (c["name"], limits)
        assert effective(spec, c, "runAsUser") == 10002 and effective(spec, c, "runAsGroup") == 10002, c["name"]


def test_k8s_sandbox_takes_its_token_from_a_secret():
    _, spec, containers = pod()
    server = containers[-1] if len(containers) == 1 else next(c for c in containers if c["name"] == "sandbox")
    env = {e["name"]: e.get("value") for e in server.get("env", [])}
    path = env.get("SANDBOX_TOKEN_FILE")
    assert path, "the sandbox takes requests from anyone without SANDBOX_TOKEN_FILE"
    volumes = {v["name"]: v for v in spec.get("volumes", [])}
    mounts = [m for m in server.get("volumeMounts", []) if path.startswith(m["mountPath"].rstrip("/") + "/") or path == m["mountPath"]]
    assert mounts and ({"secret", "projected"} & set(volumes[mounts[0]["name"]])), (path, mounts)


def labels_match(selector: dict[str, Any], labels: dict[str, str]) -> bool:
    return all(labels.get(k) == v for k, v in selector.items())


def test_k8s_service_and_policy_point_at_the_pod():
    docs = manifest()
    labels = docs["Deployment"]["spec"]["template"]["metadata"]["labels"]
    service = docs["Service"]["spec"]
    assert service.get("type", "ClusterIP") == "ClusterIP", "the sandbox must not be reachable from outside the cluster"
    assert service["selector"] and labels_match(service["selector"], labels)
    assert [p["port"] for p in service["ports"]] == [8780]
    policy = docs["NetworkPolicy"]["spec"]
    selector = policy["podSelector"]
    assert selector.get("matchLabels") and labels_match(selector["matchLabels"], labels), selector


def test_k8s_policy_lets_in_the_backend_and_workers_only_and_lets_nothing_out():
    policy = manifest()["NetworkPolicy"]["spec"]
    assert set(policy["policyTypes"]) == {"Ingress", "Egress"}
    assert not policy.get("egress"), "no egress at all"
    assert policy.get("ingress"), "the backend and the workers must get in"
    named = []
    for rule in policy["ingress"]:
        assert rule.get("from"), "a rule without `from` lets everyone in"
        assert rule.get("ports") and all(p.get("port") in (8780, "http", "sandbox") for p in rule["ports"]), rule.get("ports")
        for peer in rule["from"]:
            assert "ipBlock" not in peer, peer
            pods = peer.get("podSelector") or {}
            assert pods.get("matchLabels") or pods.get("matchExpressions"), f"this lets in a whole namespace: {peer}"
            named += list((pods.get("matchLabels") or {}).values())
            named += [v for e in pods.get("matchExpressions", []) for v in e.get("values", [])]
    text = " ".join(map(str, named))
    assert "backend" in text and "worker" in text, f"`from` selects {named}"


# CI (§3.5, §3.6)

CONTAINER_TESTS = ["tests/test_sandbox_escape.py", "tests/contract/test_b3_1_sandbox_contract.py"]


def pytest_targets(script: str) -> list[list[str]]:
    """The paths each pytest command of a shell script is given (none: the whole of `tests`)."""
    found = []
    for line in script.replace("\\\n", " ").splitlines():
        words = line.split("#")[0].split()
        at = next((i for i, w in enumerate(words) if w == "pytest" or w.endswith("/pytest")), None)
        if at is None:
            continue
        rest = words[at + 1:]
        if "-m" in rest or "-k" in rest:  # a selection could leave these files out
            continue
        paths = [w.strip("\"'").rstrip("/") for w in rest if not w.startswith("-") and ("/" in w or w.endswith(".py") or w.strip("\"'") == "tests")]
        found.append(paths or ["tests"])
    return found


def covers(target: str, path: str) -> bool:
    return fnmatch.fnmatch(path, target) or path.startswith(target + "/")


def container_tests_run(ci: dict, run) -> set[str]:
    """The container tests that the jobs and steps of `run` give a live sandbox."""
    ran: set[str] = set()
    for name, steps in run.steps.items():
        job = ci["jobs"][name]
        script = "\n".join(s.get("run", "") for s in steps)
        called = [ROOT / path for path in re.findall(r"[\w./-]+\.sh", script)]  # a step may run all of it from a script
        script += "".join("\n" + path.read_text() for path in called if path.is_file() and path.name != "stack.sh")
        if "sandbox/testing/stack.sh" not in script and "SANDBOX_TEST_URL" not in script + json.dumps([job.get("env"), [s.get("env") for s in steps]]):
            continue
        if job.get("continue-on-error"):
            continue
        for targets in pytest_targets(script):
            ran |= {p for p in CONTAINER_TESTS if any(covers(t, p) for t in targets)}
    return ran


def test_ci_runs_the_container_tests_when_a_sandbox_path_changed_and_always_on_main_and_deploy():
    ci = workflow()
    assert {"pull_request", "push", "workflow_call"} <= set(ci.get("on", ci.get(True)))  # YAML reads the key `on` as true
    for event, gate in (("push", ("success", {"skip": "false"})), ("workflow_dispatch", None)):
        assert container_tests_run(ci, run_jobs(ci, github_context(event), gate=gate)) == set(CONTAINER_TESTS), event

    def pull_request(path: str) -> set[str]:
        done = subprocess.run(["bash", str(ROOT / "scripts" / "ci-changed.sh")], input=f"{path}\n", capture_output=True, text=True, timeout=30)
        assert done.returncode == 0, done.stdout + done.stderr
        outputs = dict(line.split("=", 1) for line in done.stdout.splitlines())
        return container_tests_run(ci, run_jobs(ci, github_context("pull_request"), gate=("success", {"skip": "false", **outputs})))

    for path in ("sandbox/server.py", "backend/app/eval/sandbox.py", "the compose file", "selfhost/compose.yaml", *CONTAINER_TESTS):
        assert pull_request(path) == set(CONTAINER_TESTS), f"a pull request that changes {path} runs no container test"
    assert pull_request("docs/a-note.md") == set(), "a pull request that changes only docs still builds the sandbox"
