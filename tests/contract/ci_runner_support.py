# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Runs a ci.yml job's own shell on this machine, for the contract tests: the steps and the scripts they call are real;
`docker`, `uv`, `pnpm`, `git`, `curl` and `lockf` are stand-ins. The `docker` stand-in opens a real socket for every port
it publishes, so a taken port fails as it does on the CI machine. No database, no Docker, no network."""
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

from ci_workflow_support import ROOT, clean_env, github_context, holds, outputs_file, substitute

# What the stand-ins share: one line per call in calls.log, and what "runs" in state.json.
COMMON = r"""
import json, os, re, signal, subprocess, sys
from pathlib import Path

STATE = Path(os.environ["FAKE_STATE"])
KEPT = ("COMPOSE_PROJECT_NAME", "SANDBOX_IMAGE", "SANDBOX_TEST_URL", "SANDBOX_URL", "SANDBOX_TEST_CONTAINER", "TEST_DATABASE_URL",
        "TEST_CLICKHOUSE_URL", "CLICKHOUSE_URL", "E2E_BASE_URL", "E2E_BACKEND_URL", "E2E_STUB_URL", "E2E_SELFHOST_URL")


def load():
    path = STATE / "state.json"
    return json.loads(path.read_text()) if path.exists() else {"containers": {}, "projects": {}}


def save(state):
    (STATE / "state.json").write_text(json.dumps(state))


def record(tool, **more):
    entry = {"tool": tool, "argv": sys.argv[1:], "run": os.environ.get("GITHUB_RUN_ID"), "job": os.environ.get("GITHUB_JOB"),
             "env": {k: os.environ[k] for k in KEPT if k in os.environ}, **more}
    with (STATE / "calls.log").open("a") as log:
        log.write(json.dumps(entry) + "\n")


LISTEN = "import socket,sys,time\ns=socket.socket()\ns.bind(('127.0.0.1',int(sys.argv[1])))\ns.listen(16)\n" \
         "print(s.getsockname()[1],flush=True)\ntime.sleep(300)"


def listen(port):
    "A process that holds the port (0: one the system picks): (port, pid), or None when it is taken."
    child = subprocess.Popen([sys.executable, "-c", LISTEN, str(port)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             start_new_session=True, text=True)
    line = child.stdout.readline().strip()
    if not line:
        child.wait()
        return None
    with (STATE / "pids").open("a") as pids:
        pids.write(f"{child.pid}\n")
    return int(line), child.pid


def stop(pid):
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def refused(port):
    sys.exit(f"docker: Error response from daemon: driver failed programming external connectivity on endpoint: "
             f"Bind for 127.0.0.1:{port} failed: port is already allocated")
"""

DOCKER = COMMON + r"""
import yaml

args = sys.argv[1:]
state = load()


def publish(wanted):
    "The host port Docker gives for `wanted` ('' or '0': its own choice)."
    number = int(wanted or 0)
    opened = listen(number)
    if opened is None:
        record("docker-refused", port=number)
        refused(number)
    return opened


def values(flag):
    return [args[i + 1] for i, a in enumerate(args[:-1]) if a == flag]


def host_part(mapping):
    parts = mapping.split(":")
    return (parts[-2] if len(parts) > 1 else ""), parts[-1].split("/")[0]


def interpolate(text):
    def one(found):
        name, sep, default = found[1], found[2], found[3]
        value = os.environ.get(name)
        if value is None or (sep == ":-" and value == ""):
            return default or ""
        return value

    return re.sub(r"(?<!\$)\$\{(\w+)(?:(:?[-?])([^}]*))?\}", one, str(text))


class Loader(yaml.SafeLoader):
    pass


Loader.add_multi_constructor("!", lambda loader, suffix, node: None)


def compose():
    rest, files, project = args[1:], [], ""
    while rest and rest[0].startswith("-"):
        flag, _, value = rest.pop(0).partition("=")
        if flag in ("-f", "--file", "-p", "--project-name", "--project-directory", "--env-file", "--profile", "--progress", "--ansi"):
            value = value or rest.pop(0)
        if flag in ("-f", "--file"):
            files.append(value)
        if flag in ("-p", "--project-name"):
            project = value
    sub, rest = (rest[0], rest[1:]) if rest else ("", [])
    services, named = {}, ""
    for file in files:
        parsed = yaml.load(Path(file).read_text(), Loader=Loader) or {}
        named = parsed.get("name") or named
        for name, service in (parsed.get("services") or {}).items():
            services.setdefault(name, {}).update(service or {})
    project = project or os.environ.get("COMPOSE_PROJECT_NAME") or named
    running = state["projects"].get(project, {})
    record("compose", sub=sub, project=project, files=files)
    if sub in ("up", "create", "start", "run"):
        asked = [a for a in rest if a in services] or list(services)
        running = state["projects"].setdefault(project, {})
        for name in asked:
            service = services[name]
            environment = service.get("environment") or {}
            if isinstance(environment, list):
                environment = dict(e.partition("=")[::2] for e in environment)
            ports, requested = {}, {}
            before = running.get(name, {})
            for mapping in service.get("ports") or []:
                if isinstance(mapping, dict):
                    wanted, inside = interpolate(mapping.get("published", "")), str(mapping["target"])
                else:
                    wanted, inside = host_part(interpolate(mapping))
                requested[inside] = wanted
                if before.get("requested", {}).get(inside) == wanted:
                    ports[inside] = before["ports"][inside]
                    continue
                steal = os.environ.get("FAKE_STEAL")
                if steal == name and wanted not in ("", "0") and not (STATE / "stolen").exists():
                    (STATE / "stolen").write_text(wanted)
                    listen(int(wanted))  # another process takes it between the choosing and the starting
                ports[inside] = publish(wanted)
                record("publish", project=project, service=name, requested=wanted, port=ports[inside][0])
            running[name] = {"ports": ports, "requested": requested, "image": interpolate(service.get("image", "")),
                             "environment": {k: interpolate(v) for k, v in environment.items()}}
            save(state)
    elif sub == "port":
        words = [a for a in rest if not a.startswith("-") and a not in ("tcp", "udp")]
        found = running.get(words[0], {}).get("ports", {}).get(words[1])
        if not found:
            sys.exit(f"no port {words[1]} of {words[0]}")
        print(f"127.0.0.1:{found[0]}")
    elif sub == "ps":
        for name in [a for a in rest if a in services] or list(running):
            if name in running:
                print(f"id-{project}-{name}")
    elif sub == "down":
        for service in state["projects"].pop(project, {}).values():
            for _, pid in service["ports"].values():
                stop(pid)
        save(state)


if args[:1] == ["compose"]:
    compose()
    sys.exit(0)
record("docker")
command = args[0] if args else ""
if command == "run":
    names = values("--name") + [a.split("=", 1)[1] for a in args if a.startswith("--name=")]
    if not names:
        sys.exit(0)  # a one-shot container, gone when it ends
    if names[0] in state["containers"]:
        sys.exit(f"docker: Error response from daemon: Conflict. The container name {names[0]} is already in use")
    ports = state["containers"][names[0]] = {}
    save(state)  # as Docker does, a container whose port was refused is left behind, holding its name
    for mapping in values("-p") + values("--publish"):
        wanted, inside = host_part(mapping)
        if os.environ.get("FAKE_STEAL") in args and wanted not in ("", "0") and not (STATE / "stolen").exists():
            (STATE / "stolen").write_text(wanted)
            listen(int(wanted))  # FAKE_STEAL names the image: another process takes the port that was chosen for it
        ports[inside] = publish(wanted)
        save(state)
        record("publish", container=names[0], postgres="postgres:18" in args, requested=wanted, port=ports[inside][0])
    print("id-" + names[0])
elif command == "port":
    found = state["containers"].get(args[1], {}).get(args[2].split("/")[0]) if len(args) > 2 else None
    if not found:
        sys.exit("no such port")
    print(f"127.0.0.1:{found[0]}")
elif command == "rm":
    for name in [a for a in args[1:] if not a.startswith("-")]:
        for _, pid in state["containers"].pop(name, {}).values():
            stop(pid)
    save(state)
elif command == "inspect":
    if any("NetworkSettings" in a for a in args):
        print("10.0.0.2")
    else:
        print("running")
elif command == "build":
    if not sys.stdin.isatty():
        sys.stdin.buffer.read()
"""

UV = COMMON + r"""
record("uv")
fail = os.environ.get("FAKE_FAIL")
if fail and fail in " ".join(sys.argv[1:]):
    sys.exit(1)
"""

PNPM = COMMON + r"""
if "playwright" in sys.argv and "test" in sys.argv:
    record("playwright", projects=load()["projects"])
else:
    record("pnpm")
"""

LOCKF = COMMON + r"""
rest = sys.argv[1:]
while rest and rest[0].startswith("-"):
    rest = rest[2:] if rest[0] == "-t" else rest[1:]
record("lockf", lock=rest[0])
sys.exit(subprocess.run(rest[1:]).returncode)
"""

QUIET = COMMON + r"""
record(Path(sys.argv[0]).name)
"""


class Machine:
    """The CI machine: one workspace holding this checkout's scripts and Compose files, and what runs on its Docker."""

    def __init__(self, tmp: Path, **env: str):
        self.tmp, self.workspace, self.state, binaries = tmp, tmp / "workspace", tmp / "state", tmp / "bin"
        for folder in (self.workspace, self.state, binaries):
            folder.mkdir(parents=True)
        for folder in ("scripts", ".github", "sandbox", "selfhost/clickhouse", "deploy", "e2e", "backend/app"):
            if (ROOT / folder).is_dir():
                shutil.copytree(ROOT / folder, self.workspace / folder,
                                ignore=shutil.ignore_patterns("__pycache__", "node_modules", "test-results", "playwright-report"))
        # what only the CI machine has (its caches, its builder, Homebrew), and checks of the page that make no container
        for name in ("ci-mac-env.sh", "ci-pg-bin.sh", "ci-buildx.sh", "ci-bake-cache.sh", "ci-bake-promote.sh",
                     "gen-api-types.sh", "check-ui-primitives.sh"):
            (self.workspace / "scripts" / name).write_text("#!/usr/bin/env bash\n")
            (self.workspace / "scripts" / name).chmod(0o755)
        stand_ins = {"docker": DOCKER, "uv": UV, "pnpm": PNPM, "lockf": LOCKF, "git": QUIET, "curl": QUIET, "sleep": QUIET}
        for name, source in stand_ins.items():
            (binaries / name).write_text(f"#!{sys.executable}\n{source}")
            (binaries / name).chmod(0o755)
        self.env = clean_env() | {"PATH": f"{binaries}:{os.environ['PATH']}", "HOME": str(tmp), "FAKE_STATE": str(self.state),
                                  "TMPDIR": str(tmp), "CI": "true", **env}

    def calls(self, tool: str = "", run: str = "", job: str = "") -> list[dict]:
        path = self.state / "calls.log"
        lines = path.read_text().splitlines() if path.exists() else []
        return [c for c in map(json.loads, lines)
                if (not tool or c["tool"] == tool) and (not run or c["run"] == run) and (not job or c["job"] == job)]

    def running(self) -> dict:
        path = self.state / "state.json"
        return json.loads(path.read_text()) if path.exists() else {"containers": {}, "projects": {}}

    def close(self):
        pids = self.state / "pids"
        for pid in pids.read_text().split() if pids.exists() else []:
            try:
                os.kill(int(pid), signal.SIGKILL)  # a listener the stand-in started
            except (ProcessLookupError, PermissionError):
                pass

    def run_job(self, ci: dict, job_id: str, run_id: str = "101") -> list[str]:
        """The job's steps as the runner starts them on a ready pull request; the steps that failed, with their output."""
        job = ci["jobs"][job_id]
        temp = self.tmp / f"temp-{run_id}-{job_id}"
        temp.mkdir(exist_ok=True)
        files = {name: temp / name for name in ("env", "output", "summary", "path")}
        for file in files.values():
            file.write_text("")
        github = github_context("pull_request") | {"run_id": run_id, "job": job_id, "workspace": str(self.workspace)}
        needs = {n: {"result": "success", "outputs": {}} for n in ("gate", "frontend", "backend")}
        context = {"github": github, "needs": needs, "steps": {}, "runner": {"temp": str(temp)}, "env": {}}
        base = self.env | {f"GITHUB_{k.upper()}": v for k, v in github.items() if isinstance(v, str)} | {
            "GITHUB_ENV": str(files["env"]), "GITHUB_OUTPUT": str(files["output"]), "GITHUB_STEP_SUMMARY": str(files["summary"]),
            "GITHUB_PATH": str(files["path"]), "RUNNER_TEMP": str(temp)}
        declared = {**(ci.get("env") or {}), **(job.get("env") or {})}
        base |= {k: substitute(v, context) for k, v in declared.items()}
        steps: list[tuple[dict, dict]] = []
        for step in job["steps"]:
            uses = step.get("uses", "")
            if uses.startswith("./"):
                action = self.yaml(self.workspace / uses / "action.yml")
                inputs = {k: v.get("default", "") for k, v in (action.get("inputs") or {}).items()}
                inputs |= {k: substitute(v, context) for k, v in (step.get("with") or {}).items()}
                steps += [(inner, {"inputs": inputs}) for inner in action["runs"]["steps"] if "run" in inner]
            elif "run" in step:
                steps.append((step, {}))
        failed: list[str] = []
        for number, (step, extra) in enumerate(steps):
            exported = outputs_file(files["env"])
            seen = context | extra | {"env": {k: base[k] for k in declared} | exported}
            if not holds(step.get("if"), seen, success=not failed):
                continue
            script = temp / f"step-{number}.sh"
            script.write_text(substitute(step["run"], seen).replace("/usr/bin/lockf", "lockf"))
            env = base | exported | {k: substitute(v, seen) for k, v in (step.get("env") or {}).items()}
            flags = ["-eo", "pipefail"] if step.get("shell") == "bash" else ["-e"]
            done = subprocess.run(["bash", "--noprofile", "--norc", *flags, str(script)], cwd=self.workspace, env=env,
                                  capture_output=True, text=True, timeout=120)
            if done.returncode and not step.get("continue-on-error"):
                failed.append(f"{step.get('name') or step['run'][:60]}: {done.stdout[-1500:]}{done.stderr[-1500:]}")
        return failed

    @staticmethod
    def yaml(path: Path) -> dict:
        import yaml

        return yaml.safe_load(path.read_text())
