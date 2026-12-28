#!/usr/bin/env python3
# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Install Eval Factory from images that are already on this machine, the ways a client does, and check that it works.

    python3 selfhost/scripts/install_test.py [--offline [--block-registries]] [--only NAME,...] [--canary TEXT] [--old-compose FILE] [--keep] [--at-once N]

It starts throwaway installs side by side, each with its own project name, port, volumes and settings:

    default    as README.md says, on localhost: first account, project, keys, example calls, `doctor`, a conversation scored by a
               worker (also after it was stopped and restarted), down and up again
    http       plain HTTP on a name that is not localhost: the setup code, a viewer, a trusted proxy in front
               (--old-compose: made with that older compose.yaml first, then upgraded with its data to this one)
    database   the client's own Postgres, with TLS and a private certificate authority, through compose.external-db.yaml;
               backed up, and restored beside it, into an empty database and into a bundled one
    backup     backup.py while conversations arrive, restore.py into a second install beside the first, which must stay as it
               is; jobs that wait in the backup do not run in it; a restore that is killed halfway; damaged, cut, newer and
               malicious archives
    offline    (--offline) pack with save-images.sh, REMOVE the images from Docker, load them again, install from that

and checks the containers' users, rights, networks and published ports, and that no secret or local file is in the images.

VOICE_BENCH_IMAGE_REPO, VOICE_BENCH_VERSION, VOICE_BENCH_POSTGRES_IMAGE and VOICE_BENCH_CLICKHOUSE_IMAGE pick the images
(default: compose.yaml's).
Nothing is built. No LLM or other provider is called. Your .env is not read. --offline removes the images it tests, so run
it on a machine where that does no harm; --block-registries (needs sudo; for CI) cuts Docker off from the registries
meanwhile, through /etc/hosts. --at-once: never more than N installs with running containers, for a machine with little memory:
scenarios wait for each other, and a finished install is stopped. --canary: a text that was planted in files that must not reach an image.
Python 3.9+, standard library only; needs Docker with Compose, and openssl.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import io
import json
import os
import random
import re
import secrets
import shutil
import socket
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import traceback
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT if (ROOT / "compose.yaml").is_file() else ROOT / "selfhost"  # the source repository keeps it in selfhost/
IMAGE_SETTINGS = ("VOICE_BENCH_IMAGE_REPO", "VOICE_BENCH_VERSION", "VOICE_BENCH_POSTGRES_IMAGE", "VOICE_BENCH_CLICKHOUSE_IMAGE")
# A clean environment: a setting exported in the shell would win over the test's own .env.
ENV = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "TMPDIR", "LANG") or k.startswith("DOCKER_")}
START_S = 300
NEEDS = {"default": 1, "http": 1, "database": 2, "backup": 3}  # the most installs each scenario has running at one time
WORKERS = {"worker-fast", "worker-slow", "worker-long"}  # the backend's image
PRIVATE_RANGES = "10.0.0.0/8,172.16.0.0/12,192.168.0.0/16"
HIDDEN: set[str] = set()  # values made here that no output may show
_print = threading.Lock()


class Failed(Exception):
    """A check that did not hold; the text says what and what was seen."""


def mask(text: str) -> str:
    for value in sorted(HIDDEN, key=len, reverse=True):
        text = text.replace(value, "[hidden]")
    text = re.sub(r"(setup code: )(?!the SETUP_CODE)\S+", r"\1[hidden]", text)
    text = re.sub(r"\bcb_[A-Za-z0-9_-]{8,}", "[hidden key]", text)
    return re.sub(r"(\w+://[^\s:/@]*:)[^\s@]+@", r"\1[hidden]@", text)


def say(who: str, text: str) -> None:
    with _print:
        print(f"[{who}] {mask(text)}", flush=True)


def hidden(length: int = 18) -> str:
    value = secrets.token_urlsafe(length)
    HIDDEN.add(value)
    return value


def run(cmd: list[str], *, check: bool = True, timeout: float = 600, cwd: Path = ROOT, env: Optional[dict[str, str]] = None) -> subprocess.CompletedProcess[str]:
    try:
        done = subprocess.run(cmd, cwd=cwd, env={**ENV, **(env or {})}, capture_output=True, text=True, errors="replace", timeout=timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as exc:
        raise Failed(f"`{' '.join(cmd)}` did not end in {timeout:.0f} s") from exc
    if check and done.returncode != 0:
        raise Failed(f"`{' '.join(cmd)}` ended with {done.returncode}:\n{(done.stdout + done.stderr)[-3000:]}")
    return done


def need(condition: Any, text: str) -> None:
    if not condition:
        raise Failed(text)


# A port is bound minutes after it is chosen, so none from the ranges the system hands out by itself (the Mac: 49152 on,
# Colima's VM: 32768 on). Shuffled, so a leftover is not met by every run; pop() gives no two scenarios the same one.
PORTS = random.sample(range(30000, 32768), 2768)


def free_port() -> int:
    while PORTS:
        port = PORTS.pop()
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
        return port
    raise Failed("no free port is left in 30000-32767")


# a browser


class Answer:
    def __init__(self, status: int, body: bytes, what: str) -> None:
        self.status, self.text, self.what = status, body.decode("utf-8", "replace"), what

    def json(self) -> Any:
        try:
            return json.loads(self.text)
        except ValueError:
            raise Failed(f"{self.what} answered {self.status} with something that is not JSON: {self.text[:300]}") from None

    def expect(self, *status: int) -> Answer:
        need(self.status in status, f"{self.what} answered {self.status}, not {' or '.join(map(str, status))}: {self.text[:500]}")
        return self


class Browser:
    """One person's browser: keeps cookies and sends the Host and Origin of `url`, whatever name that is, to this machine."""

    def __init__(self, url: str, port: int) -> None:
        self.url, self.port, self.cookies = url, port, {}

    def send(self, method: str, path: str, body: Any = None, headers: Optional[dict[str, str]] = None, patient: bool = True) -> Answer:
        """`patient`: wait and try again when a sign-in limit answers 429."""
        sent = {"Host": self.url.split("://", 1)[1], "Origin": self.url, "Accept": "application/json", **(headers or {})}
        if self.cookies:
            sent["Cookie"] = "; ".join(f"{k}={v}" for k, v in self.cookies.items())
        data = None
        if body is not None:
            data, sent["Content-Type"] = json.dumps(body).encode(), "application/json"
        for _ in range(5):
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
            try:
                conn.request(method, path, data, sent)
                got = conn.getresponse()
                answer = Answer(got.status, got.read(), f"{method} {path}")
            except (OSError, http.client.HTTPException) as exc:
                raise Failed(f"{method} {self.url}{path}: no answer ({type(exc).__name__}: {exc})") from exc
            finally:
                conn.close()
            if answer.status != 429 or not patient:
                break
            time.sleep(11)  # the sign-in limits are per 10 seconds
        for line in got.headers.get_all("Set-Cookie") or []:
            name, _, value = line.split(";", 1)[0].partition("=")
            self.cookies[name.strip()] = value.strip()
        return answer

    def get(self, path: str) -> Answer:
        return self.send("GET", path)

    def post(self, path: str, body: Any = None, headers: Optional[dict[str, str]] = None) -> Answer:
        return self.send("POST", path, {} if body is None else body, headers)

    def sign_up(self, email: str, password: str, headers: Optional[dict[str, str]] = None) -> Answer:
        return self.post("/api/auth/sign-up/email", {"email": email, "password": password, "name": "Install test"}, headers)


def made_up_address() -> str:
    return f"198.18.{secrets.randbelow(256)}.{secrets.randbelow(256)}"


# an install


class Install:
    def __init__(self, name: str, work: Path, *, url: str = "", settings: Optional[dict[str, str]] = None, files: tuple[Path, ...] = (), bundle: Optional[Path] = None) -> None:
        self.name, self.port = name, free_port()
        self.project = f"vb-test-{name}-{secrets.token_hex(3)}"
        self.url = f"{url or 'http://localhost'}:{self.port}"
        self.work = work / name
        self.secrets = self.work / "secrets"
        self.secrets.mkdir(parents=True)
        self.owner = {"email": f"owner-{name}@example.test", "password": hidden()}
        self.settings = {
            **{k: os.environ[k] for k in IMAGE_SETTINGS if os.environ.get(k)},
            "COMPOSE_PROJECT_NAME": self.project, "VOICE_BENCH_PORT": str(self.port), "COOKIE_PREFIX": self.project,
            "SECRETS_DIR": str(self.secrets), "POSTGRES_PASSWORD": hidden(), **(settings or {}),
        }
        self.bundle = bundle
        # an unpacked archive is used as README.md says, with a plain `docker compose` in its folder
        self.env_file = bundle / ".env" if bundle else self.work / ".env"
        self.env_file.write_text("".join(f"{k}='{v}'\n" for k, v in self.settings.items()))
        self.files = files
        self.main = BUNDLE / "compose.yaml"
        self.others: list[Install] = []  # made by this one's test, and removed with it

    def env_with(self, name: str, **changes: str) -> Path:
        """Another .env of this install, with some settings changed."""
        path = self.work / f"{name}.env"
        path.write_text("".join(f"{k}='{v}'\n" for k, v in {**self.settings, **changes}.items()))
        return path

    def compose(self, *args: str, env_file: Optional[Path] = None, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if self.bundle:
            return run(["docker", "compose", *(["--env-file", str(env_file)] if env_file else []), *args], cwd=self.bundle, **kwargs)
        files = [x for f in (self.main, *self.files) for x in ("-f", str(f))]
        return run(["docker", "compose", "--project-directory", str(ROOT), "--env-file", str(env_file or self.env_file), *files, *args], **kwargs)

    def say(self, text: str) -> None:
        say(self.name, text)

    def step(self, text: str, work: Callable[[], Any]) -> Any:
        start = time.monotonic()
        try:
            result = work()
        except Failed as exc:
            raise Failed(f"{text}: {exc}") from exc
        self.say(f"ok  {text} ({time.monotonic() - start:.0f} s)")
        return result

    def browser(self) -> Browser:
        return Browser(self.url, self.port)

    def up(self) -> None:
        """`docker compose up -d`, then every service healthy. Images are neither built nor fetched."""
        self.compose("up", "-d", *([] if self.bundle else ["--no-build", "--pull", "never"]), timeout=START_S)
        deadline = time.monotonic() + START_S
        while waiting := {n: s for n, s in self.states().items() if s not in ("healthy", "exited 0")}:
            need(time.monotonic() < deadline, f"not healthy after {START_S} s: {waiting}")
            time.sleep(2)
        need(self.browser().get("/api/health").status == 200, "every service is healthy, but /api/health does not answer 200 through the web port")

    def stop(self) -> None:
        """Its running containers, whoever started them. They and their volumes stay."""
        if ids := run(["docker", "ps", "-q", "--filter", f"label=com.docker.compose.project={self.project}"]).stdout.split():
            run(["docker", "stop", "-t", "10", *ids])

    def containers(self) -> dict[str, dict[str, Any]]:
        ids = run(["docker", "ps", "-aq", "--filter", f"label=com.docker.compose.project={self.project}", "--filter", "label=com.docker.compose.oneoff=False"]).stdout.split()
        found = json.loads(run(["docker", "inspect", *ids]).stdout) if ids else []
        return {c["Config"]["Labels"]["com.docker.compose.service"]: c for c in found}

    def states(self) -> dict[str, str]:
        out = {}
        for name, c in self.containers().items():
            state = c["State"]
            out[name] = state["Health"]["Status"] if state["Running"] and state.get("Health") else f"{state['Status']} {state['ExitCode']}"
        expected = {"auth", "backend", "web", "sandbox", "sandbox-token"} | (WORKERS if self.main == BUNDLE / "compose.yaml" else set())
        need(expected <= set(out), f"services are missing: only {sorted(out)} exist")
        return out

    def doctor(self, *args: str, how: tuple[str, ...] = ("exec", "-T"), env_file: Optional[Path] = None) -> tuple[int, str]:
        done = self.compose(*how, "backend", "doctor", *args, env_file=env_file, check=False, timeout=180)
        text = done.stdout + ("" if done.returncode == 0 else done.stderr)
        need("Traceback" not in done.stdout + done.stderr, f"doctor ended in a stack trace:\n{text[-3000:]}")
        return done.returncode, text

    def first_account(self) -> Browser:
        """Sign up the first account and make a project."""
        b = self.browser()
        b.sign_up(**self.owner).expect(200)
        return self.first_project(b)

    def first_project(self, b: Browser) -> Browser:
        made = b.post("/api/auth/organization/create", {"name": f"Project {self.name}", "slug": self.project}).expect(200).json()
        b.post("/api/auth/organization/set-active", {"organizationId": made["id"]}).expect(200)
        session = b.get("/api/auth/get-session").expect(200).json()
        need(session and session.get("role") == "admin", f"the first account is not the admin of its project: {session and session.get('role')}")
        return b

    def sign_in(self, person: Optional[dict[str, str]] = None) -> tuple[Browser, Answer]:
        b = self.browser()
        return b, b.post("/api/auth/sign-in/email", person or self.owner)

    def wrong_sign_in(self, forwarded: str) -> int:
        """The status of a sign-in with a wrong password by a caller that sends these addresses along."""
        body = {"email": "nobody@example.test", "password": "wrong-" + secrets.token_hex(8)}
        return self.browser().send("POST", "/api/auth/sign-in/email", body, {"X-Forwarded-For": forwarded, "X-Real-IP": made_up_address()}, patient=False).status

    def guess(self, forwarded: Callable[[], str]) -> list[int]:
        """Ten wrong sign-ins at once, `forwarded` asked anew for each."""
        got = [self.wrong_sign_in(forwarded()) for _ in range(10)]
        need(set(got) <= {401, 429}, f"wrong sign-ins were answered {got}")
        return got

    def sql(self, text: str) -> str:
        """The answer of the install's database."""
        service, name = ("customer-db", "bench") if self.name == "database" else ("postgres", "voicebench")
        return self.compose("exec", "-T", service, "psql", "-U", name, "-d", name, "-v", "ON_ERROR_STOP=1", "-Atc", text).stdout.strip()

    def logs(self) -> str:
        ps = self.compose("ps", "-a", check=False).stdout
        return mask(f"{ps}\n{self.compose('logs', '--no-color', '--tail', '120', check=False).stdout}")

    def down(self, volumes: bool = True) -> None:
        for other in self.others if volumes else []:
            if other.env_file.exists():
                other.down()
        self.compose("down", "--remove-orphans", "-t", "10", *(["-v"] if volumes else []))


# the installs


def start_default(i: Install) -> None:
    i.step("starts from the images, all services healthy", i.up)
    b = i.step("the first account needs no code on localhost, and makes a project", i.first_account)

    def example_calls() -> None:
        key = b.post("/api/v1/api-keys", {"name": "install test"}).expect(200).json()
        need(key["scope"] == "ingest", f"a key made without a type is {key['scope']}, not ingest")
        HIDDEN.add(key["key"])
        run([sys.executable, str(ROOT / "selfhost" / "load_examples.py"), "--url", i.url, "--no-agents", "--no-evaluate"], env={"VOICE_BENCH_API_KEY": key["key"]})
        need(count_calls(b) == 20, f"20 example calls were sent and {count_calls(b)} are in the project")
        reads = Browser(i.url, i.port).send("GET", "/api/v1/calls", headers={"X-API-Key": key["key"]})
        need(reads.status == 403, f"an ingest key can read conversations: {reads.status}")

    i.step("an ingest key sends the example calls, and reads nothing", example_calls)
    i.step("the page and its files are served", lambda: page(i))
    i.step("doctor finds no problem", lambda: healthy_before_start(i))
    i.step("a worker takes a conversation from the queue and scores it, also after a restart", lambda: scored_by_worker(i, b))
    i.step("doctor explains a wrong setting while the app cannot start", lambda: broken_setting(i))
    i.step("made-up addresses do not get around the sign-in limit", lambda: forged_address(i))
    i.step("services run as their own users with no extra rights, and only the web port is published", lambda: users_and_ports(i, {"backend", "auth", "web", "sandbox", "postgres", "clickhouse", *WORKERS}))
    sent = count_calls(b)

    def again() -> None:
        i.down(volumes=False)
        need(not i.containers(), "containers are left after `docker compose down`")
        i.up()
        b, answer = i.sign_in()
        answer.expect(200)
        need(count_calls(b) == sent, f"{count_calls(b)} conversations are left of {sent}")
        healthy(i)

    i.step("`down` and `up` keep accounts, conversations and keys", again)


def count_calls(b: Browser) -> int:
    return len(b.get("/api/v1/calls?limit=100").expect(200).json())


def only_code(b: Browser) -> int:
    """Leaves the project one metric, of code: scoring needs the queue, a worker and the sandbox, and no model. Answers its id."""
    for metric in b.get("/api/v1/metrics").expect(200).json():
        b.send("PATCH", f"/api/v1/metrics/{metric['id']}", {"enabled": False}).expect(200)
    code = "_result = any(t['role'] == 'agent' for t in data['transcript_json'])\n"
    return b.post("/api/v1/metrics", {"name": "The agent spoke", "type": "custom_code", "eval_type": "binary", "code": code}).expect(200, 201).json()["id"]


def scored(i: Install, b: Browser, call: int, metric: int) -> None:
    """The conversation gets an end status and a verdict, by a job: only the workers run those."""
    deadline = time.monotonic() + 120
    while (seen := b.get(f"/api/v1/calls/{call}").expect(200).json())["status"] in ("received", "evaluating"):
        need(time.monotonic() < deadline, f"conversation {call} is still {seen['status']} after 2 minutes")
        time.sleep(1)
    verdicts = [(s["metric_id"], s["status"], s["passed"]) for s in seen["scores"]]
    need(seen["status"] == "completed" and verdicts == [(metric, "ok", True)], f"conversation {call} is {seen['status']} ({seen.get('error')}) with the verdicts {verdicts}")
    job = f"SELECT string_agg(status::text, ',') FROM procrastinate_jobs WHERE task_name = 'score_conversation' AND (args->>'call_id')::int = {call}"
    while (jobs := i.sql(job)) != "succeeded":  # its last step comes after the verdict
        need(time.monotonic() < deadline, f"the job that scores conversation {call} is '{jobs}'")
        time.sleep(1)


def scored_by_worker(i: Install, b: Browser) -> None:
    metric = only_code(b)
    key = b.post("/api/v1/api-keys", {"name": "worker test"}).expect(200).json()["key"]
    HIDDEN.add(key)
    scored(i, b, send_call(i, key, 1, evaluate=True), metric)
    i.compose("stop", "worker-fast")
    waiting = send_call(i, key, 2, evaluate=True)
    time.sleep(5)
    need((status := b.get(f"/api/v1/calls/{waiting}").expect(200).json()["status"]) == "received", f"without a worker, a new conversation is {status}")
    i.compose("start", "worker-fast")
    scored(i, b, waiting, metric)
    i.compose("restart", "worker-fast")
    scored(i, b, send_call(i, key, 3, evaluate=True), metric)
    i.up()


def page(i: Install) -> None:
    html = i.browser().get("/").expect(200).text
    files = re.findall(r'(?:src|href)="(/assets/[^"]+)"', html)
    need(files, f"the start page names no files under /assets: {html[:300]}")
    for path in files:
        i.browser().get(path).expect(200)


def healthy(i: Install, how: tuple[str, ...] = ("exec", "-T")) -> None:
    """`doctor` finds no problem, and what a warning would excuse elsewhere must be fully right here."""
    code, text = i.doctor("--json", how=how)
    need(code == 0, f"`docker compose {' '.join(how)} backend doctor --json` ended with {code}:\n{text}")
    try:
        answer = json.loads(text)
    except ValueError:
        raise Failed(f"doctor --json printed something that is not JSON:\n{text[:1000]}") from None
    need(answer["ok"] is True, f"doctor --json is not ok:\n{text[:3000]}")
    for name in ("database", "storage", "sandbox"):
        seen = [c for c in answer["checks"] if c["check"] == name]
        need(seen and all(c["status"] == "OK" for c in seen), f"doctor does not say OK for {name}: {seen or 'it was not checked'}")


def healthy_before_start(i: Install) -> None:
    code, text = i.doctor()
    need(code == 0, f"`docker compose exec backend doctor` ended with {code}:\n{text}")
    healthy(i, ("run", "--rm", "--no-deps", "-T"))


def broken_setting(i: Install) -> None:
    bad = hidden()
    code, text = i.doctor(how=("run", "--rm", "--no-deps", "-T"), env_file=i.env_with("wrong", VAULT_KEY=bad))
    need(code == 1, f"doctor ended with {code}, not 1, although VAULT_KEY is no valid key:\n{text}")
    need("VAULT_KEY" in text, f"doctor does not name VAULT_KEY:\n{text}")
    need(bad not in text, "doctor printed the value of VAULT_KEY")


def forged_address(i: Install) -> None:
    """The limit counts per caller. A caller whose own X-Forwarded-For or X-Real-IP were believed would never meet it."""
    got = i.guess(made_up_address)
    need(429 in got, f"ten wrong sign-ins in a row, each with another made-up address, were never limited: {got}")


USERS = {"backend": 10001, "auth": 1000, "web": 101, "postgres": 999, "clickhouse": 101, "sandbox": 10002, **{w: 10001 for w in WORKERS}}
# What the containers may do. Postgres and ClickHouse are the official images, with Docker's own defaults.
CAPABILITIES = {"backend": 0, "auth": 0, "web": 0, "sandbox": 0, **{w: 0 for w in WORKERS}}
READ_ONLY = {"web", "sandbox"}
MAIN = {"postgres": "postgres", "clickhouse": "clickhouse-server", "sandbox": "/sandbox/server.py"}  # their healthcheck runs as root: look at the service itself


def users_and_ports(i: Install, services: set[str]) -> None:
    containers = i.containers()
    need({n for n, c in containers.items() if c["State"]["Running"]} == services, f"running: {sorted(containers)}, expected {sorted(services)}")
    for name, c in containers.items():
        ports = {p: b for p, b in (c["HostConfig"]["PortBindings"] or {}).items() if b}
        if name == "web":
            need(list(ports) == ["8080/tcp"] and [b["HostIp"] for b in ports["8080/tcp"]] == ["127.0.0.1"], f"web publishes {ports}, not only 8080 on 127.0.0.1")
        else:
            need(not ports, f"{name} publishes a port on the host: {ports}")
        if name not in services:
            continue
        rows = [line.split(None, 2) for line in run(["docker", "top", c["Id"], "-eo", "pid,uid,args"]).stdout.splitlines()[1:]]
        rows = [r for r in rows if len(r) == 3 and "docker-init" not in r[2] and MAIN.get(name, "") in r[2]]
        need(rows, f"no process of {name} is running")
        wrong = [f"uid {uid}: {args[:80]}" for _, uid, args in rows if uid != str(USERS[name])]
        need(not wrong, f"{name} must run as uid {USERS[name]}, but has {wrong}")
        if name in CAPABILITIES:
            rights(i, name, c)
    networks = list(containers["sandbox"]["NetworkSettings"]["Networks"])
    need(networks == [f"{i.project}_sandbox"], f"the sandbox is on the networks {networks}")
    network = json.loads(run(["docker", "network", "inspect", networks[0]]).stdout)[0]
    need(network["Internal"] is True, "the sandbox's network is not internal: it has a way out")
    others = sorted(n for n, c in containers.items() if networks[0] in c["NetworkSettings"]["Networks"])
    need(others == ["backend", "sandbox", *sorted(WORKERS)], f"on the sandbox's network are {others}")


def rights(i: Install, name: str, c: dict[str, Any]) -> None:
    """As Docker was told, and as the kernel sees it from inside the container."""
    host = c["HostConfig"]
    need(host["CapDrop"] == ["ALL"] and not host["Privileged"], f"{name} keeps capabilities: cap_drop is {host['CapDrop']}")
    need(any(o.startswith("no-new-privileges") and not o.endswith("false") for o in host["SecurityOpt"] or []), f"{name} may gain privileges: {host['SecurityOpt']}")
    need(host["ReadonlyRootfs"] is (name in READ_ONLY), f"{name}: read-only root filesystem is {host['ReadonlyRootfs']}")
    status = dict(line.split(":", 1) for line in i.compose("exec", "-T", name, "cat", "/proc/self/status").stdout.splitlines() if ":" in line)
    need(int(status["CapBnd"], 16) == CAPABILITIES[name], f"{name} can have the capabilities {status['CapBnd'].strip()}, not {CAPABILITIES[name]:x}")
    need(status["NoNewPrivs"].strip() == "1", f"{name}: NoNewPrivs is {status['NoNewPrivs'].strip()}")
    if name in READ_ONLY:
        tried = i.compose("exec", "-T", name, "sh", "-c", "echo x >/written", check=False)
        need(tried.returncode != 0 and "read-only" in (tried.stdout + tried.stderr).lower(), f"{name} can write to its root filesystem: {tried.stdout}{tried.stderr}")


def start_http(i: Install) -> None:
    old = i.main != BUNDLE / "compose.yaml"
    i.step("starts over plain HTTP on a name that is not localhost", i.up)

    def setup_code() -> Browser:
        b = i.browser()
        for what, headers in (("no setup code", None), ("a wrong setup code", {"x-setup-code": "wrong-" + "x" * 18})):
            answer = b.sign_up(**i.owner, headers=headers)
            need(answer.status == 403 and "SETUP_CODE_REQUIRED" in answer.text, f"sign-up with {what} answered {answer.status}: {answer.text[:300]}")
        found = re.search(r"needs the setup code: (\S+)", i.compose("logs", "--no-log-prefix", "auth").stdout)
        need(found, "`docker compose logs auth` shows no setup code")
        code = found[1]  # type: ignore[index]
        HIDDEN.add(code)
        b.sign_up(**i.owner, headers={"x-setup-code": code}).expect(200)
        return i.first_project(b)

    owner = i.step("the first account needs the setup code from the log", setup_code)

    def viewer() -> None:
        agent = owner.post("/api/v1/agents", {"name": "Agent"}).expect(200, 201).json()["id"]
        person = {"email": "viewer@example.test", "password": hidden()}
        invitation = owner.post("/api/auth/organization/invite-member", {"email": person["email"], "role": "viewer"}).expect(200).json()
        v = i.browser()
        v.sign_up(**person, headers={"x-invitation-id": invitation["id"]}).expect(200)
        joined = v.post("/api/auth/organization/accept-invitation", {"invitationId": invitation["id"]}).expect(200).json()
        v.post("/api/auth/organization/set-active", {"organizationId": joined["member"]["organizationId"]}).expect(200)
        need(len(v.get("/api/v1/agents").expect(200).json()) == 1, "the viewer does not see the project's agent")
        v.post("/api/v1/agents", {"name": "Not mine"}).expect(403)
        v.send("PATCH", f"/api/v1/agents/{agent}", {"name": "Changed"}).expect(403)
        v.post("/api/v1/api-keys", {"name": "Not mine"}).expect(403)
        need([a["name"] for a in owner.get("/api/v1/agents").expect(200).json()] == ["Agent"], "a viewer changed the agents")

    i.step("a viewer reads and cannot write", viewer)

    if old:
        i.step("an install made with the older compose.yaml is upgraded with its data", lambda: upgrade(i, owner))

    def trusted() -> None:
        # what a proxy sends that adds the address it saw to a list its caller made up
        one, other = made_up_address(), "192.0.2.44"
        got = i.guess(lambda: f"{made_up_address()}, {one}")
        need(429 in got, f"behind a trusted proxy, one caller's ten wrong sign-ins with made-up addresses in front were never limited: {got}")
        need((status := i.wrong_sign_in(f"{one}, {other}")) == 401, f"behind a trusted proxy, one caller's limit also stops another: {status}")

    i.step("behind a trusted proxy each real caller has a sign-in limit of its own", trusted)
    i.step("doctor finds no problem", lambda: healthy(i))


def upgrade(i: Install, owner: Browser) -> None:
    """The new compose.yaml finds the volumes the old one made, by project and volume name."""
    def data() -> dict[str, set[str]]:
        return {n: {m["Name"] for m in c["Mounts"] if m["Type"] == "volume" and not m["Name"].endswith("_web-tmp")} for n, c in i.containers().items()}

    before = data()
    # an older install from before ClickHouse has no chdata, and gets it with the upgrade
    need({n.removeprefix(f"{i.project}_") for v in before.values() for n in v} - {"chdata"} == {"pgdata", "authdata", "appdata", "sandbox-token"}, f"the older install has the volumes {before}")
    i.main = BUNDLE / "compose.yaml"
    i.up()
    after = data()
    need(all(after.get(n) == volumes for n, volumes in before.items()), f"volumes changed from {before} to {after}")
    need([a["name"] for a in owner.get("/api/v1/agents").expect(200).json()] == ["Agent"], "the project's agent is gone, or its owner is signed out")
    b, answer = i.sign_in()
    answer.expect(200)
    need(len(b.get("/api/v1/agents").expect(200).json()) == 1, "after signing in again the agent is not there")


def older_compose(path: Path, work: Path) -> Path:
    """An older compose.yaml, with the images under test in place of the ones it was built with."""
    text = path.read_text()
    for name, image in images().items():
        text = re.sub(rf"(?m)^(\s+image: )\S*/{name}:\S+", lambda m, image=image: m[1] + image, text)
    text = re.sub(r"(?m)^    build:\n(?:      .*\n)+", "", text)  # nothing is built here
    out = work / "older-compose.yaml"
    out.write_text(text)
    return out


def openssl(work: Path) -> None:
    """ca.pem, server.pem with server.key for the name customer-db, and other-ca.pem, which signed nothing."""
    def ssl(*args: str) -> None:
        run(["openssl", *args], cwd=work)

    ssl("req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2", "-subj", "/CN=Install test CA", "-keyout", "ca.key", "-out", "ca.pem",
        "-addext", "basicConstraints=critical,CA:TRUE", "-addext", "keyUsage=critical,keyCertSign,cRLSign")
    ssl("req", "-newkey", "rsa:2048", "-nodes", "-subj", "/CN=customer-db", "-keyout", "server.key", "-out", "server.csr")
    (work / "server.ext").write_text("subjectAltName=DNS:customer-db\nbasicConstraints=CA:FALSE\n")
    ssl("req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2", "-subj", "/CN=Install test CA", "-keyout", "other-ca.key", "-out", "other-ca.pem",
        "-addext", "basicConstraints=critical,CA:TRUE")
    ssl("x509", "-req", "-in", "server.csr", "-CA", "ca.pem", "-CAkey", "ca.key", "-set_serial", "1", "-days", "2", "-extfile", "server.ext", "-out", "server.pem")


CUSTOMER_DB = """\
# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
# A Postgres of the client's own, beside the install: TLS only, certificate from a private authority.
services:
  customer-db:
    image: ${VOICE_BENCH_POSTGRES_IMAGE:-postgres:18}
    environment:
      POSTGRES_USER: bench
      POSTGRES_PASSWORD: ${CUSTOMER_DB_PASSWORD:?}
      POSTGRES_DB: bench
    volumes:
      - ${CUSTOMER_DB_FILES:?}:/tls:ro
    entrypoint:
      - bash
      - -c
      - |
        install -o postgres -g postgres -m 600 /tls/server.key /tls/server.pem /var/lib/postgresql/
        echo 'sed -i "s/^host all all all/hostssl all all all/" "$$PGDATA/pg_hba.conf"' >/docker-entrypoint-initdb.d/tls-only.sh
        exec docker-entrypoint.sh postgres -c ssl=on -c ssl_cert_file=/var/lib/postgresql/server.pem -c ssl_key_file=/var/lib/postgresql/server.key
    healthcheck:
      test: ["CMD", "pg_isready", "-h", "127.0.0.1", "-U", "bench", "-d", "bench"]
      interval: 2s
      retries: 60
  auth:
    depends_on:
      customer-db: {condition: service_healthy}
  backend:
    depends_on:
      customer-db: {condition: service_healthy}
"""


def make_database_install(work: Path) -> Install:
    tls = work / "customer-db"
    tls.mkdir()
    openssl(tls)
    (work / "customer-db.yaml").write_text(CUSTOMER_DB)
    password = hidden()
    i = Install("database", work, bundle=unpacked(work / "database-files"), settings={
        "COMPOSE_FILE": f"compose.yaml:selfhost/compose.external-db.yaml:{work / 'customer-db.yaml'}",
        "VOICE_BENCH_DATABASE_URL_FILE": "/run/voice-bench/database-url", "DATABASE_CA_FILE": "/run/voice-bench/db-ca.pem",
        "CUSTOMER_DB_PASSWORD": password, "CUSTOMER_DB_FILES": str(tls)})
    (i.secrets / "database-url").write_text(f"postgresql://bench:{password}@customer-db:5432/bench?sslmode=verify-full\n")
    shutil.copy(tls / "ca.pem", i.secrets / "db-ca.pem")
    shutil.copy(tls / "other-ca.pem", i.secrets / "other-ca.pem")
    # readable by group 10001 and nobody else, as README.md says ("Secrets in files")
    as_root(i.secrets, "chown -R root:10001 /it && chmod 750 /it && chmod 640 /it/*")
    copy = Install("database-copy", work, bundle=unpacked(work / "database-copy-files"))
    copy.env_file.unlink()
    # The other new install uses the client's Postgres again. Its network is made beforehand, because that Postgres must be in it.
    (work / "customer-network.yaml").write_text(json.dumps({"networks": {"default": {"name": f"{i.project}-second", "external": True}}}))
    second = Install("database-second", work, bundle=unpacked(work / "database-second-files"), settings={
        "COMPOSE_FILE": f"compose.yaml:selfhost/compose.external-db.yaml:{work / 'customer-network.yaml'}",
        "VOICE_BENCH_DATABASE_URL": f"postgresql://bench:{password}@customer-db:5432/bench?sslmode=verify-full", "DATABASE_CA_FILE": "/run/voice-bench/db-ca.pem"})
    shutil.copy(tls / "ca.pem", second.secrets / "db-ca.pem")
    (second.secrets / "db-ca.pem").chmod(0o644)
    copy.owner = second.owner = i.owner
    i.others += [copy, second]
    return i


def as_root(folder: Path, script: str) -> None:
    run(["docker", "run", "--rm", "--network", "none", "-v", f"{folder}:/it", "--entrypoint", "sh", images()["postgres"], "-c", script])


def start_database(i: Install) -> None:
    i.step("starts on the client's own Postgres, URL and certificate authority from files", i.up)
    b = i.step("the first account and a project are made in it", i.first_account)
    b.post("/api/v1/credentials", {"provider": "openai", "secret": "made-up-" + hidden()}).expect(200)

    def in_use() -> None:
        def ask(sql: str) -> str:
            return i.compose("exec", "-T", "customer-db", "psql", "-U", "bench", "-d", "bench", "-Atc", sql).stdout.strip()

        need(ask('SELECT count(*) FROM "user"') == "1", "the account is not in the client's database")
        clients = ask("SELECT count(*), count(*) FILTER (WHERE ssl) FROM pg_stat_ssl JOIN pg_stat_activity USING (pid) WHERE client_addr IS NOT NULL")
        total, encrypted = clients.split("|")
        need(total == encrypted and int(total) >= 2, f"{encrypted} of {total} connections to the client's database are encrypted")
        users_and_ports_of = {n for n, c in i.containers().items() if c["State"]["Running"]}
        need("postgres" not in users_and_ports_of, "the bundled Postgres runs too")
        lanes = ask("SELECT string_agg(DISTINCT application_name, ',' ORDER BY application_name) FROM pg_stat_ssl JOIN pg_stat_activity USING (pid) WHERE ssl AND application_name LIKE 'voice-bench worker %'")
        need(lanes == "voice-bench worker fast,voice-bench worker long,voice-bench worker slow", f"the workers that use the client's database over TLS: {lanes}")

    i.step("it is used, over TLS only, and the bundled one does not run", in_use)

    def wrong_authority() -> None:
        wrong = i.env_with("wrong-ca", DATABASE_CA_FILE="/run/voice-bench/other-ca.pem")
        for service in ("auth", "backend", "worker-fast"):
            done = i.compose("run", "--rm", "--no-deps", "-T", service, env_file=wrong, check=False, timeout=120)
            said = done.stdout + done.stderr
            need(done.returncode != 0, f"{service} ran with the wrong certificate authority:\n{said[-2000:]}")
            need("not signed by a trusted authority" in said, f"{service} stopped, but not because of the certificate:\n{said[-2000:]}")

    i.step("no service starts when another authority signed the certificate", wrong_authority)
    i.step("doctor finds no problem", lambda: healthy(i))
    i.step("a worker scores a conversation, also after a restart", lambda: scored_by_worker(i, b))
    backup, (copy, second) = i.work / "own-database.tar", i.others

    def signed_in(k: Install) -> None:
        _, answer = k.sign_in()
        answer.expect(200)
        healthy(k)

    def psql(sql: str, database: str = "bench") -> str:
        return i.compose("exec", "-T", "customer-db", "psql", "-U", "bench", "-d", database, "-Atc", sql).stdout.strip()

    def into_bundled() -> None:
        script(i, "backup.py", str(backup))
        said = script(copy, "restore.py", "--as", copy.project, "--port", str(copy.port), str(backup))
        signed_in(copy)
        need("DATABASE_CA_FILE" in said and "VOICE_BENCH_DATABASE_URL_FILE" in said, f"restore.py does not say which settings it left out:\n{said}")
        need(copy.containers()["postgres"]["State"]["Running"] and "VOICE_BENCH_DATABASE_URL" not in copy.env_file.read_text(), "the copy may use the client's database")
        copy.down()

    i.step("its backup makes an install with a bundled Postgres", into_bundled)

    def use(user: str, name: str, **more: str) -> None:
        settings = {**second.settings, "VOICE_BENCH_DATABASE_URL": second.settings["VOICE_BENCH_DATABASE_URL"].replace("//bench:", f"//{user}:").replace("/bench?", f"/{name}?"), **more}
        second.env_file.write_text("".join(f"{k}='{v}'\n" for k, v in settings.items()))

    def into_empty() -> None:
        run(["docker", "network", "create", f"{i.project}-second"])
        run(["docker", "network", "connect", "--alias", "customer-db", f"{i.project}-second", i.containers()["customer-db"]["Id"]])
        psql("CREATE DATABASE empty")
        psql(f"CREATE ROLE plain LOGIN PASSWORD '{i.settings['CUSTOMER_DB_PASSWORD']}'")
        for name in ("one_table", "first", "crafted", "again"):
            psql(f"CREATE DATABASE {name} OWNER plain")
        psql("CREATE TABLE theirs (a int); ALTER TABLE theirs OWNER TO plain", "one_table")
        for user, name, why in (("bench", "bench", "your database is not empty"), ("plain", "one_table", "your database is not empty"), ("bench", "empty", "is a superuser")):
            use(user, name)
            said = script(second, "restore.py", str(backup), code=1)
            need(why in said, f"a restore as {user} into {name} was refused with another reason: {said}")
        need(not leftovers(second), f"a refused restore left {leftovers(second)}")
        use("plain", "first", APP_URL="http://not-allowed.example.test")
        said = script(second, "restore.py", str(backup), code=1)
        need("THE RESTORE IS NOT COMPLETE" in said and "make a new, empty one" in said, f"a restore whose app did not start ended with:\n{said}")
        does_not_start(second)
        remove(second, said)
        with tarfile.open(backup) as tar:
            dump = tar.extractfile("database/000000").read()  # type: ignore[union-attr]
        crafted = "CREATE FUNCTION public.f() RETURNS int LANGUAGE sql AS 'SELECT 1'; CREATE VIEW public.v AS SELECT 1 AS a; ALTER ROLE plain SET search_path = evil, public;"
        bad = changed(backup, i.work / "crafted.tar", files={"database/000000": with_sql(dump, f"\n{crafted}\n")})
        use("plain", "crafted")
        said = script(second, "restore.py", str(bad), code=1)
        need("a setting" in said and "which Eval Factory never makes" in said, f"a dump with more than tables was not refused in the client's database:\n{said}")
        does_not_start(second)
        remove(second, said)
        psql("ALTER ROLE plain RESET ALL")
        use("plain", "again")
        script(second, "restore.py", str(backup))
        signed_in(second)
        need(psql('SELECT count(*) FROM "user"', "again") == "1", "the restored account is not in the new database")
        need(psql("SELECT count(*) FROM pg_tables WHERE schemaname = 'public'", "one_table") == "1", "the database with one table was changed")

    same(i, "a restore refuses a client's database that has data, and fills an empty one", into_empty)


# backup and restore


def unpacked(folder: Path) -> Path:
    """The files of an unpacked release, without its images."""
    scripts = folder / "selfhost" / "scripts"
    scripts.mkdir(parents=True)
    (folder / "selfhost" / "secrets").mkdir()
    shutil.copy(BUNDLE / "compose.yaml", folder)
    for name in ("VERSION", "compose.external-db.yaml"):
        shutil.copy(ROOT / "selfhost" / name, folder / "selfhost")
    for name in ("backup.py", "restore.py"):
        shutil.copy(ROOT / "selfhost" / "scripts" / name, scripts)
    return folder


def image_settings() -> dict[str, str]:
    """restore.py takes them from the shell, never from a backup."""
    return {k: os.environ[k] for k in IMAGE_SETTINGS if os.environ.get(k)}


def script(i: Install, name: str, *args: str, code: int = 0, shell: Optional[dict[str, str]] = None) -> str:
    """backup.py or restore.py in the install's folder. Answers what it printed, which holds no secret."""
    done = run([sys.executable, str(i.bundle / "selfhost" / "scripts" / name), *args], cwd=i.bundle, check=False, timeout=900, env={**image_settings(), **(shell or {})})  # type: ignore[operator]
    said = done.stdout + done.stderr
    need(not [v for v in HIDDEN if v in said], f"{name} printed a secret")
    need(done.returncode == code and "Traceback" not in said, f"`{name} {' '.join(args)}` ended with {done.returncode}, not {code}:\n{said[-3000:]}")
    return said


def leftovers(i: Install) -> list[str]:
    """The containers and volumes of its project."""
    label = f"label=com.docker.compose.project={i.project}"
    return [*run(["docker", "ps", "-aq", "--filter", label]).stdout.split(), *run(["docker", "volume", "ls", "-q", "--filter", label]).stdout.split()]


def everything(i: Install) -> dict[str, Any]:
    """What a restore beside this install may not change: its containers, files and database. Its app goes on writing its log, and its
    workers their queue."""
    volumes = {m["Name"] for c in i.containers().values() for m in c["Mounts"] if m["Type"] == "volume" and m["Name"].endswith(("_appdata", "_authdata"))}
    sums = "cd /vol && find . -mindepth 1 -path '*/logs' -prune -o -exec stat -c '%n %u %g %a %Y' {} + | sort; find . -path '*/logs' -prune -o -type f -exec sha256sum {} + | sort"
    dump = ["exec", "-T", "customer-db", "pg_dump", "--exclude-table-data=procrastinate_*", "-U", "bench", "bench"] if i.name == "database" else ["exec", "-T", "postgres", "pg_dump", "--exclude-table-data=procrastinate_*", "-U", "voicebench", "voicebench"]
    return {"containers": {n: (c["Id"], c["State"]["StartedAt"], c["RestartCount"]) for n, c in i.containers().items()},
            "files": run(["docker", "run", "--rm", "--network", "none", *(x for v in volumes for x in ("-v", f"{v}:/vol/{v}:ro")), "--entrypoint", "sh", images()["postgres"], "-c", sums]).stdout,
            "database": re.sub(r"(?m)^\\(un)?restrict .*$", "", i.compose(*dump).stdout),
            "folder": {str(p): p.read_bytes() for p in i.bundle.rglob("*") if p.is_file()} if i.bundle else {}}


def same(i: Install, text: str, work: Callable[[], Any]) -> None:
    """A step that must leave this install as it is."""
    def watched() -> None:
        before = everything(i)
        work()
        after = everything(i)
        need(before["files"].count("\n") > 2 and len(before["database"]) > 10_000, "there was nothing to compare")
        lines = {n: sorted(set(str(before[n]).splitlines()) ^ set(str(after[n]).splitlines()))[:4] for n in before if before[n] != after[n]}
        need(not lines, f"the install beside it was changed: {lines}")

    i.step(text, watched)


def does_not_start(i: Install) -> None:
    done = i.compose("up", "-d", *([] if i.bundle else ["--no-build"]), check=False, timeout=START_S)
    need(done.returncode != 0 and i.states()["backend"] != "healthy" and i.states()["web"] != "healthy", "the app starts on a part of the data")
    need("did not finish" in i.compose("logs", "auth").stdout, "the sign-in service does not say why it does not start")
    for service in ("backend", "worker-fast"):
        said = i.compose("run", "--rm", "--no-deps", "-T", service, check=False, timeout=120)
        need(said.returncode != 0 and "did not finish" in said.stdout + said.stderr, f"{service} runs on a part of the data:\n{(said.stdout + said.stderr)[-1500:]}")


def remove(i: Install, said: str) -> None:
    """With the command that restore.py printed."""
    command = next(line.strip() for line in said.splitlines() if line.strip().startswith("docker ") and line.endswith(f" -p {i.project} down -v"))
    run(["sh", "-c", command], cwd=Path("/"))
    need(not leftovers(i), f"`{command}` left {leftovers(i)}")


def tone(seed: int) -> bytes:
    """A second of sound, another one for each seed."""
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"".join(struct.pack("<h", (n * (seed + 3) * 37) % 16000 - 8000) for n in range(8000)))
    return out.getvalue()


def send_call(i: Install, key: str, number: int, evaluate: bool = False) -> int:
    """One conversation with a recording, sent as a client's system does. Answers its id."""
    line, parts = f"----{secrets.token_hex(8)}", b""
    turns = [{"role": "agent", "content": "Hello", "start_time": 0, "end_time": 0.4}, {"role": "caller", "content": f"Number {number}", "start_time": 0.5, "end_time": 1}]
    for name, value in (("external_id", f"sent-{number}"), ("transcript", json.dumps(turns)), ("evaluate", str(evaluate).lower())):
        parts += f'--{line}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
    parts += f'--{line}\r\nContent-Disposition: form-data; name="file"; filename="call.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode() + tone(number) + f"\r\n--{line}--\r\n".encode()
    conn = http.client.HTTPConnection("127.0.0.1", i.port, timeout=60)
    try:
        conn.request("POST", "/api/v1/calls/add", parts, {"Host": i.url.split("://", 1)[1], "X-API-Key": key, "Content-Type": f"multipart/form-data; boundary={line}"})
        got = conn.getresponse()
        return Answer(got.status, got.read(), "sending a conversation").expect(200).json()["id"]
    finally:
        conn.close()


LEFT = {"score_conversation", "deliver_alert", "publish_version", "run_simulation", "loop_job"}


def leave_jobs(i: Install, call: int) -> None:
    """Jobs that wait in the queue until tomorrow, so in the backup too: one scores this conversation, the others reach people or a platform."""
    i.sql(f"UPDATE call_logs SET status = 'received', created_at = now() - interval '1 hour', last_ingested_at = now() - interval '1 hour' WHERE id = {call}")
    for task in sorted(LEFT):
        args, lock = (json.dumps({"call_id": call}), f"'conv:{call}'") if task == "score_conversation" else ("{}", "NULL")
        i.sql(f"INSERT INTO procrastinate_jobs (queue_name, task_name, args, lock, scheduled_at) VALUES ('fast', '{task}', '{args}', {lock}, now() + interval '1 day')")


PHONE = "9876501234"  # made up


def tagged(i: Install, key: str, call: str, text: str) -> str:
    """Sends a conversation as a platform does, whose original is kept. Answers what is stored in place of the phone number in it."""
    sent = {"call_id": call, "transcript": [{"role": "caller", "content": text, "start_time": 0, "end_time": 1}]}
    number = Browser(i.url, i.port).post("/observability/v1/observe", sent, {"X-API-Key": key}).expect(201).json()["id"]
    b, answer = i.sign_in()
    answer.expect(200)
    stored = b.get(f"/api/v1/calls/{number}").expect(200).text
    tags = set(re.findall(r"\[PHONE_\w+\]", stored))
    need(PHONE not in stored and len(tags) == 1, f"a phone number in a conversation was not masked: {stored[:600]}")
    return tags.pop()


def sound(b: Browser, call: int) -> bytes:
    conn = http.client.HTTPConnection("127.0.0.1", b.port, timeout=60)
    try:
        conn.request("GET", f"/api/v1/calls/{call}/recording", headers={"Host": b.url.split("://", 1)[1], "Cookie": "; ".join(f"{k}={v}" for k, v in b.cookies.items())})
        got = conn.getresponse()
        data = got.read()
        need(got.status == 200, f"the recording of conversation {call} answers {got.status}: {data[:200]!r}")
        return data
    finally:
        conn.close()


def _should_expect_recording(row: dict[str, Any]) -> bool:
    """Whether a restored conversation must have its audio. One sent during the backup (number 1000 and up) may have been replayed without."""
    if row["external_id"].startswith("observed-"):
        return False
    number = int(row["external_id"].split("-")[1])
    return number < 1000 or bool(row.get("has_recording"))


def make_backup_installs(work: Path) -> Install:
    own_key = base64.urlsafe_b64encode(secrets.token_bytes(32)).decode()
    HIDDEN.add(own_key)
    first = Install("backup", work, bundle=unpacked(work / "backup-files"), settings={"VAULT_KEY": own_key})
    for name in ("restored", "restored-again"):
        other = Install(name, work, bundle=unpacked(work / f"{name}-files"))
        other.env_file.unlink()  # restore.py --as writes it
        other.owner = first.owner
        first.others.append(other)
    return first


def changed(source: Path, target: Path, *, name: str = "", drop: str = "", manifest: Optional[dict[str, Any]] = None, files: Optional[dict[str, bytes]] = None) -> Path:
    """The backup with one more file, another manifest, or other contents that the manifest agrees with."""
    named = {n: {"size": len(c), "sha256": hashlib.sha256(c).hexdigest()} for n, c in (files or {}).items()}
    with tarfile.open(source) as old, tarfile.open(target, "w", format=tarfile.GNU_FORMAT) as new:
        extra = {n: c for n, c in (files or {}).items() if n not in old.getnames()} | ({name: b"evil"} if name else {})
        for member in old:
            if member.name == drop:
                continue
            data = (files or {}).get(member.name) or old.extractfile(member).read()  # type: ignore[union-attr]
            member.size = len(data)
            if member.name == "manifest.json":
                for more, content in extra.items():
                    one = tarfile.TarInfo(more)
                    one.size = len(content)
                    new.addfile(one, io.BytesIO(content))
                was = json.loads(data)
                data = json.dumps({**was, **(manifest or {}), "files": {n: f for n, f in {**was["files"], **named}.items() if n != drop}}).encode()
                member.size = len(data)
            new.addfile(member, io.BytesIO(data))
    return target


def with_sql(dump: bytes, sql: str) -> bytes:
    """A dump of pg_dump -Fc whose statement for one table is followed by more SQL, as somebody could make it by hand."""
    start = dump.index(b"CREATE TABLE public.alembic_version")
    length = struct.unpack("<I", dump[start - 4:start])[0]
    more = dump[start:start + length] + sql.encode()
    return dump[:start - 4] + struct.pack("<I", len(more)) + more + dump[start + length:]


HOSTILE = {
    # ANALYZE, which autovacuum runs by itself, evaluates it as the owner of the table: a superuser once the app has taken it over
    "extended statistics": "CREATE STATISTICS public.st ON (lo_export(424242, '/tmp/pwned')), version_num FROM public.alembic_version;",
    "a setting of the database": "ALTER DATABASE voicebench_restore SET search_path = evil, public;",
    "a changed database": "ALTER DATABASE voicebench_restore IS_TEMPLATE true;",
}


def start_backup(i: Install) -> None:
    (j, k), work = i.others, i.work
    ai_key = "made-up-" + hidden()
    person = {"email": "viewer@example.test", "password": hidden()}
    calls: dict[int, int] = {}  # number -> id
    metric = 0
    observed: list[str] = []  # the tags that masking put in place of PHONE
    backup, sealed = work / "plain.tar", work / "sealed.tar.enc"
    phrase = work / "passphrase"
    phrase.write_text(hidden(32) + "\n")
    phrase.chmod(0o600)

    def fill() -> str:
        nonlocal metric
        i.up()
        b = i.first_account()
        metric = only_code(b)  # nothing asks a model with the made-up AI key
        key = b.post("/api/v1/api-keys", {"name": "backup test"}).expect(200).json()["key"]
        HIDDEN.add(key)
        for n in range(3):  # as a platform sends them: the original is kept. Before there is an AI key, so nothing scores them
            observed.append(tagged(i, key, f"observed-{n}", f"Hello {n}, call me on {PHONE}"))
        need(len(set(observed)) == 1, f"one phone number has got the tags {set(observed)}")
        b.post("/api/v1/credentials", {"provider": "openai", "secret": ai_key}).expect(200)
        invitation = b.post("/api/auth/organization/invite-member", {"email": person["email"], "role": "viewer"}).expect(200).json()
        v = i.browser()
        v.sign_up(**person, headers={"x-invitation-id": invitation["id"]}).expect(200)
        v.post("/api/auth/organization/accept-invitation", {"invitationId": invitation["id"]}).expect(200)
        for n in range(10):
            calls[n] = send_call(i, key, n)
        leave_jobs(i, calls[0])
        return key

    key = i.step("an install with an owner, a viewer, an AI key, ten recordings and three original messages", fill)

    def while_running() -> None:
        stop, problems = threading.Event(), []

        def send() -> None:
            n = 1000
            while not stop.is_set():
                try:
                    send_call(i, key, n)
                except Exception as exc:
                    problems.append(str(exc))
                    return
                n += 1
            problems.extend([] if n > 1003 else ["hardly any conversation arrived during the backup"])

        sender = threading.Thread(target=send)
        sender.start()
        try:
            script(i, "backup.py", str(backup))
        finally:
            stop.set()
            sender.join()
        need(not problems, f"while the backup ran: {problems}")
        need(backup.stat().st_mode & 0o777 == 0o600, "others can read the backup")
        need("is there already" in script(i, "backup.py", str(backup), code=1), "a second backup under the same name was not refused")
        need(sorted(p.name for p in work.glob("*plain*")) == ["plain.tar"], f"the backup left files behind: {list(work.iterdir())}")

    i.step("backs up while conversations with recordings arrive", while_running)

    def refused() -> None:
        whole = backup.read_bytes()
        flipped = bytearray(whole)
        flipped[len(whole) // 2] ^= 1
        for name, content in (("damaged", bytes(flipped)), ("cut", whole[:len(whole) * 2 // 3])):
            (work / f"{name}.tar").write_bytes(content)
        changed(backup, work / "newer.tar", manifest={"version": "99.0.0"})
        changed(backup, work / "climbing.tar", name="appdata/recordings/../../evil")
        changed(backup, work / "extra.tar", name="appdata/evil")
        changed(backup, work / "no-tag-key.tar", drop="appdata/piimask.key")
        for name, why in (("damaged", "damaged"), ("cut", "not complete"), ("newer", "upgrade this one first"), ("climbing", "not part of a backup"), ("extra", "not part of a backup"),
                          ("no-tag-key", "does not hold the PIIMASK_TAG_KEY")):
            said = script(j, "restore.py", "--as", j.project, "--port", str(j.port), str(work / f"{name}.tar"), code=1)
            need(why in said, f"the archive `{name}` was refused with another reason: {said}")
            (work / f"{name}.tar").unlink()
        need(not leftovers(j) and not j.env_file.exists(), f"a refused archive left something: {leftovers(j)}")

    i.step("damaged, cut, newer and malicious archives are refused, and nothing is made", refused)

    def complete(k: Install) -> None:
        b, answer = k.sign_in()
        answer.expect(200)
        v, answer = k.sign_in(person)
        answer.expect(200)
        need(v.get("/api/auth/get-session").json()["role"] == "viewer", "the viewer is no viewer any more")
        rows = b.get("/api/v1/calls?limit=1000").expect(200).json()
        need(len({r["id"] for r in rows} & set(calls.values())) == len(calls), f"of {len(calls)} conversations from before the backup, some are gone")
        need(sum(r["external_id"].startswith("observed-") for r in rows) >= 3, "conversations that came with an original message are gone")
        said = k.compose("exec", "-T", "-w", "/app/backend", "backend", "python", "-m", "app.reparse").stdout
        need((m := re.search(r"read (\d+),", said)) and int(m.group(1)) >= 3 and "failed 0, unavailable 0" in said, f"the original messages cannot be read again: {said}")
        for r in rows:  # also of those that arrived while the backup ran
            if _should_expect_recording(r):
                number = int(r["external_id"].split("-")[1])
                need(sound(b, r["id"]) == tone(number), f"conversation {r['external_id']} has another recording")
        need([c["provider"] for c in b.get("/api/v1/credentials").expect(200).json()] == ["openai"], "the AI key is gone")
        found = {c["check"]: c for c in json.loads(k.doctor("--json")[1])["checks"]}["vault key"]
        need(found["status"] == "OK" and "1" in found["found"], f"doctor about the saved AI key: {found}")
        healthy(k)

    def scored_again(k: Install) -> None:
        """The conversation that waited in the backup is scored, by a job that `sweep` made."""
        b, answer = k.sign_in()
        answer.expect(200)
        deadline = time.monotonic() + 120
        while (status := b.get(f"/api/v1/calls/{calls[0]}").expect(200).json()["status"]) != "completed":
            need(time.monotonic() < deadline, f"the conversation that waited to be scored is {status}")
            time.sleep(1)

    def into_fresh() -> None:
        script(j, "restore.py", "--as", j.project, "--port", str(j.port), str(backup))
        jobs = "SELECT task_name || ' ' || status FROM procrastinate_jobs WHERE scheduled_at > now() + interval '1 hour' ORDER BY 1"
        need((left := j.sql(jobs).split("\n")) == [f"{task} cancelled" for task in sorted(LEFT)], f"jobs of the backup in the restored install: {left}")
        need((left := i.sql(jobs).split("\n")) == [f"{task} todo" for task in sorted(LEFT)], f"the first install's waiting jobs are now {left}")
        complete(j)
        j.sql("INSERT INTO procrastinate_jobs (queue_name, task_name) VALUES ('slow', 'sweep')")  # not to wait 5 minutes for the next one
        scored_again(j)
        # before anything new is sent: a new recording could be listed ahead of the restored ones
        recording = j.compose("exec", "-T", "backend", "ls", "/app/data/recordings").stdout.split()[0]
        owners = {n: j.compose("exec", "-T", n, "stat", "-c", "%u:%g %a", path).stdout.strip() for n, path in (("backend", f"/app/data/recordings/{recording}"), ("auth", "/app/data/auth.secret"))}
        need(owners == {"backend": "10001:10001 640", "auth": "1000:1000 600"}, f"the files belong to {owners}")
        send_call(j, key, 5000)
        need((tag := tagged(j, key, "observed-again", f"My number is {PHONE}")) == observed[0], f"the same phone number is {observed[0]} in the first install and {tag} in the restored one")
        roles = j.compose("exec", "-T", "postgres", "psql", "-U", "voicebench", "-d", "voicebench", "-Atc",
                          "SELECT string_agg(DISTINCT tableowner, ',') || ' ' || (SELECT count(*) FROM pg_roles WHERE rolname LIKE 'voicebench%') FROM pg_tables WHERE schemaname = 'public'").stdout.strip()
        need(roles == "voicebench 1", f"the tables belong to, and roles that are left: {roles}")

    same(i, "an install beside it gets everything back: sign-in, viewer, AI key, conversations, recordings, original messages", into_fresh)

    def there_already() -> None:
        other = unpacked(work / "another-folder")
        shutil.copy(i.env_file, other / ".env")
        for folder in (i.bundle, other):
            assert folder
            done = run([sys.executable, str(folder / "selfhost" / "scripts" / "restore.py"), str(backup)], cwd=folder, check=False)
            need(done.returncode == 1 and "only fills a new install" in done.stderr, f"a restore into an install that is there was not refused:\n{done.stdout}{done.stderr}")
        said = script(j, "restore.py", "--as", j.project, "--port", str(j.port), str(backup), code=1)
        need("only fills a new install" in said, f"a second restore into the same install was refused with another reason: {said}")

    same(i, "a restore into an install that is there is refused, from its own folder and from another", there_already)
    beside = ("--as", k.project, "--port", str(k.port))

    def strange_shell() -> None:
        """As when the old install has the default name: in the new folder a plain `docker compose` means the first install, and the shell makes Compose pass over the new .env."""
        assert k.bundle
        compose, code = k.bundle / "compose.yaml", k.bundle / "selfhost" / "scripts" / "restore.py"
        good = compose.read_text(), code.read_text()
        compose.write_text(re.sub(r"(?m)^name: .*$", f"name: {i.project}", good[0]))
        shells = {"COMPOSE_DISABLE_ENV_FILE": "1"}, {"COMPOSE_ENV_FILES": f"{i.env_file},b.env"}, {"COMPOSE_PROJECT_NAME": i.project}
        for shell in shells:
            said = script(k, "restore.py", *beside, str(backup), code=1, shell=shell)
            need(f"your shell exports {next(iter(shell))}" in said and not leftovers(k) and not k.env_file.exists(), f"with {shell} the restore was not refused at its start:\n{said}")
        code.write_text(good[1].replace("            install.shell_agrees()\n", ""))  # and without that check no call leaves the project either
        need(code.read_text() != good[1], "the check that this takes out has another name now")
        said = script(k, "restore.py", *beside, str(backup), shell={n: v for shell in shells for n, v in shell.items()})
        complete(k)
        remove(k, said)
        compose.write_text(good[0])
        code.write_text(good[1])
        k.env_file.unlink()

    same(i, "a shell that exports another project or .env does not lead to the first install", strange_shell)

    def copied_override() -> None:
        assert k.bundle
        override = k.bundle / "compose.override.yaml"
        for volume in ({"name": f"{i.project}_appdata"}, {"name": f"{i.project}_appdata", "external": True}):
            override.write_text(json.dumps({"services": {"extra": {"image": images()["postgres"], "volumes": ["theirs:/x"]}}, "volumes": {"theirs": volume}}))
            said = script(k, "restore.py", *beside, str(backup), code=1)
            need(f"{i.project}_appdata" in said and not leftovers(k), f"a volume of the first install in compose.override.yaml was not refused:\n{said}")
        override.unlink()

    same(i, "a compose.override.yaml with a volume of the first install is refused", copied_override)

    def two_at_once() -> None:
        folders = [unpacked(work / f"at-once-{n}") for n in (1, 2)]
        running = [subprocess.Popen([sys.executable, str(f / "selfhost" / "scripts" / "restore.py"), *beside, str(backup)], cwd=f, env={**ENV, **image_settings()}, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True) for f in folders]
        said = [p.communicate(timeout=900)[0] for p in running]
        codes = [p.returncode for p in running]
        need(sorted(codes) == [0, 1], f"two restores into one project at once ended with {codes}:\n{said[0]}\n{said[1]}")
        won = codes.index(0)
        need(("somebody else" in said[1 - won] or "on this machine already" in said[1 - won]) and " down -v" not in said[1 - won] and not (folders[1 - won] / ".env").exists(), f"the second one ended with:\n{said[1 - won]}")
        shutil.copy(folders[won] / ".env", k.env_file)
        complete(k)
        k.env_file.unlink()
        remove(k, said[won])

    same(i, "of two restores into one project at once, from two folders, one does it all and the other touches nothing", two_at_once)

    def after_down() -> None:
        j.down(volumes=False)
        script(j, "restore.py", str(backup), code=1)
        j.up()
        complete(j)
        j.down()

    i.step("also when only its volumes are left, and it runs again with all its data", after_down)

    def bad_content() -> None:
        with tarfile.open(backup) as tar:
            dump = tar.extractfile("database/000000").read()  # type: ignore[union-attr]
        wrong = base64.urlsafe_b64encode(secrets.token_bytes(32))
        tries = [(what, changed(backup, work / f"bad-{n}.tar", files={"database/000000": with_sql(dump, f"\n{sql}\n")}), "which Eval Factory never makes") for n, (what, sql) in enumerate(HOSTILE.items())]
        tries.append(("another key", changed(backup, work / "other-key.tar", files={"appdata/vault.key": wrong, "settings/env": b"A=1\n"}, manifest={"vault_key": hashlib.sha256(b"voice-bench:" + wrong).hexdigest()}),
                      "vault key: "))
        for what, bad, why in tries:
            said = script(k, "restore.py", *beside, str(bad), code=1)
            need(why in said and "THE RESTORE IS NOT COMPLETE" in said, f"a backup with {what} was refused with another reason:\n{said}")
            does_not_start(k)
            remove(k, said)
            k.env_file.unlink()
            bad.unlink()

    same(i, "a dump that holds more than tables is refused, and doctor finds a key that does not fit; the app does not start then", bad_content)

    def killed() -> None:
        script(i, "backup.py", "--passphrase-file", str(phrase), str(sealed))
        need("encrypted" in script(k, "restore.py", *beside, str(sealed), code=1), "an encrypted backup does not ask for its passphrase")
        need("not encrypted" in script(k, "restore.py", *beside, "--passphrase-file", str(phrase), str(backup), code=1), "a file that is not encrypted passed for an encrypted one")
        command = [sys.executable, str(k.bundle / "selfhost" / "scripts" / "restore.py"), *beside, "--passphrase-file", str(phrase), str(sealed)]  # type: ignore[operator]
        said = ""
        with subprocess.Popen(command, cwd=k.bundle, env={**ENV, **image_settings()}, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, text=True) as restore:
            assert restore.stdout
            while "filling the database" not in said:
                line = restore.stdout.readline()
                need(line, f"the restore ended before it could be killed:\n{said}")
                said += line
            database = f"{k.project}-postgres-1"  # until the new database is there
            while run(["docker", "exec", database, "psql", "-U", "voicebench", "-d", "postgres", "-Atc", "SELECT count(*) FROM pg_database WHERE datname = 'voicebench_restore'"], check=False).stdout.strip() != "1":
                need(restore.poll() is None, "the restore ended before it could be killed")
            restore.kill()
        time.sleep(3)  # what Docker was still doing for it
        does_not_start(k)
        need("did not finish" in script(k, "restore.py", *beside, "--passphrase-file", str(phrase), str(sealed), code=1), "a second try went on with what the first one left")
        remove(k, said)
        script(k, "restore.py", *beside, "--passphrase-file", str(phrase), str(sealed))
        complete(k)

    same(i, "a restore that is killed halfway: the app does not start, the printed command removes it, the next try works", killed)
    i.step("the first install still has everything", lambda: complete(i))


def apart(a: Install, b: Install) -> None:
    """Two installs on one machine share nothing."""
    _, answer = b.sign_in(a.owner)
    need(answer.status == 401, f"{a.name}'s account signs in to {b.name}: {answer.status}")
    volumes = [{m["Name"] for c in i.containers().values() for m in c["Mounts"] if m["Type"] == "volume"} for i in (a, b)]
    networks = [{n for c in i.containers().values() for n in c["NetworkSettings"]["Networks"] if n != "none"} for i in (a, b)]
    need(volumes[0] and not volumes[0] & volumes[1], f"shared volumes: {volumes[0] & volumes[1]}")
    need(networks[0] and not networks[0] & networks[1], f"shared networks: {networks[0] & networks[1]}")


# how many at once


class Places:
    """One for each install that may run. A scenario takes all it will ever need before it starts and asks for no more, so it
    never waits while it holds one."""

    def __init__(self, count: int) -> None:
        self.free, self.changed = count, threading.Condition()

    @contextmanager
    def take(self, count: int) -> Iterator[None]:
        with self.changed:
            self.changed.wait_for(lambda: self.free >= count)
            self.free -= count
        try:
            yield
        finally:
            with self.changed:
                self.free += count
                self.changed.notify_all()


# the images


_images: dict[str, str] = {}


def images() -> dict[str, str]:
    """{service: image} as compose.yaml and the IMAGE_SETTINGS give them."""
    if not _images:
        env = {k: os.environ[k] for k in IMAGE_SETTINGS if os.environ.get(k)}
        text = run(["docker", "compose", "--project-directory", str(ROOT), "--env-file", os.devnull, "-f", str(BUNDLE / "compose.yaml"), "config", "--format", "json"], env=env).stdout
        _images.update({name: s["image"] for name, s in json.loads(text)["services"].items() if name not in {"sandbox-token", *WORKERS}})
    return _images


NPM_OWN = "usr/local/lib/node_modules/npm/.npmrc"  # part of npm, in a layer of the official Node image; holds no login
NEVER = re.compile(r"(^|/)(\.env(\.(?!example$)[^/]*)?|\.git|\.npmrc|\.netrc|vault\.key|auth\.secret|setup\.code|id_rsa|id_ed25519)$")
SECRET = re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----|\bsk-ant-[A-Za-z0-9_-]{20,}|\bAKIA[0-9A-Z]{16}\b|\bgh[pousr]_[A-Za-z0-9]{36}\b")
SECRET_NAME = re.compile(r"(KEY|SECRET|PASSWORD|TOKEN)$")


def inside_images(canary: str) -> None:
    """Every layer of our images, also files a later layer removed, and the history and settings in their configuration."""
    ours = {n: image for n, image in images().items() if n not in ("postgres", "clickhouse")}  # the others are upstream's
    for name, image in ours.items():
        config = json.loads(run(["docker", "image", "inspect", image]).stdout)[0]["Config"]
        labels = config.get("Labels") or {}
        missing = [k for k in ("title", "version", "licenses") if not labels.get(f"org.opencontainers.image.{k}")]
        need(not missing, f"{image} has no label {missing}")
        given = [e.split("=", 1)[0] for e in config.get("Env") or [] if e.split("=", 1)[1]]
        given = [k for k in given if SECRET_NAME.search(k) and k != "GPG_KEY"]  # python's: a public key's fingerprint
        need(not given, f"{image} has a value for {given} built in")
        history = run(["docker", "history", "--no-trunc", "--format", "{{.CreatedBy}}", image]).stdout
        need(not SECRET.search(history.encode()) and not (canary and canary in history), f"`docker history {image}` shows a secret")
    layers, marker = 0, canary.encode()
    with subprocess.Popen(["docker", "save", *ours.values()], stdout=subprocess.PIPE, env=ENV) as proc:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as archive:
            for blob in archive:
                f = archive.extractfile(blob) if blob.isfile() else None
                if f is None:
                    continue
                if blob.size < 5_000_000:  # small ones may be a configuration as well as a layer
                    data = f.read()
                    need(not (marker and marker in data), f"the planted text is in {blob.name} of the images")
                    f = io.BytesIO(data)
                try:
                    layer = tarfile.open(fileobj=f, mode="r|*")
                except tarfile.ReadError:
                    continue  # not a layer
                layers += 1
                for item in layer:
                    need(item.name == NPM_OWN or not NEVER.search(item.name), f"an image holds the file {item.name}")
                    # our own files, not the libraries' (some carry example keys)
                    if item.isfile() and item.size < 5_000_000 and "/.venv/" not in f"/{item.name}" and "node_modules/" not in item.name and re.match(r"\.?/?(app|sandbox|src|etc/nginx|usr/share/nginx|root|home|tmp|run|opt)/", item.name):
                        data = layer.extractfile(item).read()  # type: ignore[union-attr]
                        need(not (marker and marker in data), f"the planted text is in {item.name} of an image")
                        need(not SECRET.search(data), f"{item.name} in an image holds something shaped like a secret")
        for _ in iter(lambda: proc.stdout.read(1 << 20), b""):  # type: ignore[union-attr]
            pass
    need(proc.returncode == 0, "docker save failed")
    need(layers >= 4, f"only {layers} layers were read: the format of `docker save` is not the expected one")
    say("images", f"ok  labels, history and {layers} layers hold no secret and no local file")


# without a network


BLOCK = "# voice-bench install test"
REGISTRIES = "registry-1.docker.io auth.docker.io index.docker.io production.cloudflare.docker.com ghcr.io pkg-containers.githubusercontent.com"


def block_registries(on: bool) -> None:
    script = f"echo '0.0.0.0 {REGISTRIES} {BLOCK}' >>/etc/hosts" if on else f"grep -v '{BLOCK}' /etc/hosts >/tmp/vb-hosts && cat /tmp/vb-hosts >/etc/hosts && rm /tmp/vb-hosts"
    run(["sudo", "-n", "sh", "-c", script])


def pack(work: Path) -> Path:
    out = work / "packed"
    env = {k: os.environ[k] for k in IMAGE_SETTINGS if os.environ.get(k)}
    start = time.monotonic()
    run(["bash", str(ROOT / "selfhost" / "scripts" / "save-images.sh"), str(out)], env={**env, "COMPOSE_DISABLE_ENV_FILE": "1"}, timeout=1200)
    archive = next(out.glob("voice-bench-*.tar"))
    say("offline", f"ok  packed {archive.name}, {archive.stat().st_size / 1e6:.0f} MB ({time.monotonic() - start:.0f} s)")
    return archive


def offline(archive: Path, work: Path, block: bool) -> Install:
    """Remove every image, then install from the archive alone. Returns the running install."""
    tar_sum = Path(f"{archive}.sha256").read_text().split()[0]
    check = ["sha256sum"] if shutil.which("sha256sum") else ["shasum", "-a", "256"]
    need(run([*check, str(archive)]).stdout.split()[0] == tar_sum, "the archive does not match its .sha256")
    with tarfile.open(archive) as tar:
        tar.extractall(work)  # our own archive, made a minute ago
    folder = work / archive.stem
    for image in images().values():
        # Untag this name only. Removing by id would also drop another job's tag of the same layers,
        # and fails when a concurrent container still uses that image.
        removed = run(["docker", "image", "rm", image], check=False)
        gone = run(["docker", "image", "inspect", image], check=False).returncode != 0
        need(gone, f"{image} is still here after removing it: {(removed.stderr or removed.stdout).strip()}")
    if block:
        reached = run(["docker", "pull", "busybox:latest"], check=False, timeout=120)
        need(reached.returncode != 0, "Docker still reaches a registry, so this would prove nothing")
        say("offline", "ok  the images are gone and Docker reaches no registry")
    i = Install("offline", work, bundle=folder)
    # the containers find each other but no name outside
    (folder / "compose.override.yaml").write_text("services:\n" + "".join(f"  {s}: {{dns: [127.0.0.1]}}\n" for s in ("postgres", "auth", "backend", "web", *sorted(WORKERS))))
    return i


def start_offline(i: Install) -> None:
    folder = i.bundle
    assert folder
    load = ["bash", str(folder / "selfhost" / "scripts" / "load-images.sh")]

    def damaged() -> None:
        listed = folder / "images" / "images.txt"
        good = listed.read_text()
        listed.write_text(good + "x")
        answer = run(load, check=False)
        listed.write_text(good)
        need(answer.returncode != 0 and "damaged" in answer.stderr, f"a changed file was accepted: {answer.stdout}{answer.stderr}")

    i.step("a damaged archive is refused", damaged)
    i.step("the archive's images load", lambda: run(load, timeout=900))
    i.step("starts with a plain `docker compose up -d` in the unpacked folder", i.up)
    b = i.step("the first account and a project", i.first_account)
    i.step("the page and its files are served", lambda: page(i))
    i.step("a worker scores a conversation, also after a restart", lambda: scored_by_worker(i, b))
    i.step("doctor finds no problem", lambda: healthy(i))


# main


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="default,http,database,backup", help="which installs to test (default: %(default)s)")
    ap.add_argument("--offline", action="store_true", help="also remove the images and install from an archive")
    ap.add_argument("--block-registries", action="store_true", help="with --offline: cut Docker off from the registries (sudo, /etc/hosts)")
    ap.add_argument("--canary", default="", help="a text that must be nowhere in the images")
    ap.add_argument("--old-compose", type=Path, help="an older compose.yaml: the http install starts with it and is upgraded")
    ap.add_argument("--keep", action="store_true", help="leave the installs running")
    ap.add_argument("--at-once", type=int, metavar="N", help="never more than N installs running; finished ones are stopped")
    args = ap.parse_args()
    names = [n for n in args.only.split(",") if n]
    if unknown := set(names) - {"default", "http", "database", "backup"}:
        ap.error(f"unknown install: {', '.join(sorted(unknown))}")
    if args.at_once is not None:
        most = max((NEEDS[n] for n in names), default=1)
        if args.at_once < most:
            ap.error(f"--at-once {args.at_once} is too few: {', '.join(n for n in names if NEEDS[n] == most) or 'an install'} needs {most} running at once")

    problems: list[str] = []
    installs: list[Install] = []
    work = Path(tempfile.mkdtemp(prefix="vb-install-test-")).resolve()
    began = time.monotonic()

    def attempt(who: str, job: Callable[[], Any], install: Optional[Install] = None) -> Any:
        try:
            return job()
        except Exception as exc:  # every install is tried; a bug in the test is a failure too
            text = mask(str(exc) if isinstance(exc, Failed) else traceback.format_exc())
            problems.append(f"{who}: {text}")
            say(who, f"FAIL {text}")
            if os.environ.get("GITHUB_ACTIONS"):
                first = text.strip().splitlines()[0] if text.strip() else "failed"
                with _print:
                    print(f"::error title=Install test, {who}::{first[:400]}", flush=True)
            if install:
                logs = attempt_logs(install)
                with _print:
                    print(f"---------------- containers and logs of {who}\n{logs}\n---------------- end of {who}", flush=True)
        return None

    def attempt_logs(install: Install) -> str:
        try:
            return install.logs()
        except Exception as exc:
            return mask(f"(no logs: {exc})")

    places = Places(args.at_once or 0)

    def scenario(name: str, i: Install, job: Callable[[], Any]) -> None:
        if args.at_once is None:
            attempt(name, job, i)
            return
        with places.take(NEEDS[name]):
            attempt(name, job, i)
            for k in (i, *i.others):
                attempt(f"{k.name}, stopping", k.stop)

    blocked = False
    try:
        daemon = run(["docker", "info"], check=False)
        if daemon.returncode != 0:
            print(f"Docker is not reachable: {(daemon.stderr or daemon.stdout).strip()}", file=sys.stderr)
            return 2
        for name, image in images().items():
            inspected = run(["docker", "image", "inspect", image], check=False)
            here = inspected.returncode == 0
            if not here and name == "postgres":
                run(["docker", "pull", "--quiet", image])
            elif not here:
                detail = (inspected.stderr or inspected.stdout).strip()
                print(f"{image} is not on this machine: build or pull it first" + (f" ({detail})" if detail else ""), file=sys.stderr)
                return 2
        make: dict[str, Callable[[], Install]] = {
            "default": lambda: Install("default", work),
            "http": lambda: Install("http", work, url="http://voice-bench.corp.test", settings={"ALLOW_INSECURE_HTTP": "true", "TRUSTED_PROXIES": PRIVATE_RANGES}),
            "database": lambda: make_database_install(work),
            "backup": lambda: make_backup_installs(work),
        }
        start = {"default": start_default, "http": start_http, "database": start_database, "backup": start_backup}
        by_name: dict[str, Install] = {}
        for name in names:
            i = attempt(name, make[name])
            if i:
                by_name[name] = i
                installs.append(i)
                if "APP_URL" not in i.settings and not i.url.startswith("http://localhost"):
                    i.settings["APP_URL"] = i.url
                    i.env_file.write_text(i.env_file.read_text() + f"APP_URL='{i.url}'\n")
                if name == "http" and args.old_compose:
                    i.main = older_compose(args.old_compose, work)
        with ThreadPoolExecutor(8) as pool:
            jobs = [pool.submit(scenario, n, i, lambda n=n, i=i: start[n](i)) for n, i in by_name.items()]
            jobs.append(pool.submit(attempt, "images", lambda: inside_images(args.canary)))
            packed = pool.submit(attempt, "offline", lambda: pack(work)) if args.offline else None
            for job in jobs:
                job.result()
            archive = packed.result() if packed else None
        if {"default", "http"} <= set(by_name) and not problems:
            if args.at_once is not None:  # only the one that is signed in to has to run
                attempt("side by side", by_name["http"].up, by_name["http"])
            attempt("side by side", lambda: apart(by_name["default"], by_name["http"]))
            if not problems:
                say("side by side", "ok  two installs share no account, volume or network")
        if archive and not args.keep:
            while installs:
                installs[-1].down()
                clean_secrets(installs.pop())
            if args.block_registries:
                blocked = True
                block_registries(True)
            i = attempt("offline", lambda: offline(archive, work, args.block_registries))
            if i:
                installs.append(i)
                attempt("offline", lambda: start_offline(i), i)
        elif args.offline and args.keep:
            problems.append("offline: not run, because --keep leaves the other installs using the images")
    finally:
        if blocked:
            block_registries(False)
        if not args.keep:
            for i in installs:
                attempt(f"{i.name}, cleaning up", i.down)
                attempt(f"{i.name}, cleaning up", lambda i=i: clean_secrets(i))
            shutil.rmtree(work, ignore_errors=True)
        else:
            print("left running: " + ", ".join(f"{i.url} ({i.project})" for i in installs) + f"; settings in {work}")
    minutes = (time.monotonic() - began) / 60
    if problems:
        print(f"\nThe install test FAILED after {minutes:.1f} min:", *(f"  - {p.splitlines()[0] if p else p}" for p in problems), sep="\n")
        return 1
    print(f"\nThe install test passed in {minutes:.1f} min.")
    return 0


def clean_secrets(i: Install) -> None:
    """Files given to root (make_database_install) come back, so that the folder can be removed."""
    if i.name == "database":
        run(["docker", "network", "rm", f"{i.project}-second"], check=False)
        as_root(i.secrets, f"chown -R {os.getuid()}:{os.getgid()} /it")


if __name__ == "__main__":
    sys.exit(main())
