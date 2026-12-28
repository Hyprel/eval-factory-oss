# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The CI machine's Docker VM no longer runs out of memory: the install test keeps at most N installs running and waits for
the machine's other install test, a killed ClickHouse says who ran out and every ClickHouse says how close it came, every
install's ClickHouse has small thread pools, and one backend test run happens at a time. No database and no Docker: `docker`
is a stand-in on PATH."""
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
INSTALL_TEST = ROOT / "selfhost" / "scripts" / "install_test.py"
ALL = ["default", "http", "database", "backup"]


def workflow(name: str) -> dict:
    path = ROOT / ".github" / "workflows" / name
    if not path.is_file():
        pytest.skip("the open-source copy has no .github/")
    return yaml.safe_load(path.read_text())


def step(job: dict, name: str) -> dict:
    found = [s for s in job["steps"] if s.get("name") == name]
    assert len(found) == 1, f"there is not one step {name!r}"
    return found[0]


def install_command() -> list[str]:
    """As a push to main and workflow_dispatch run it; a pull request may leave scenarios out (test_images_on_prs_contract.py)."""
    workflow("images.yml")  # skips in the open-source copy, which has neither the workflow nor that file
    from test_images_on_prs_contract import push_and_dispatch_command

    return push_and_dispatch_command()


# images.yml


def test_ci_keeps_at_most_three_installs_running():
    command = install_command()
    assert "--at-once=3" in command or ("--at-once", "3") in zip(command, command[1:]), command


def test_ci_runs_one_install_test_at_a_time_on_the_machine():
    command = install_command()
    assert command[:3] == ["/usr/bin/lockf", "-k", "/tmp/voice-bench-install-test.lock"], command


def test_ci_runs_the_same_install_test():
    command = install_command()
    assert "selfhost/scripts/install_test.py" in command and "--offline" in command, command
    assert ("--canary", "$CANARY") in zip(command, command[1:]), command
    assert not {"--only", "--keep"} & set(command), "a scenario is left out, or installs are left running"


def test_the_install_job_has_time_for_one_full_wait():
    assert workflow("images.yml")["jobs"]["install"]["timeout-minutes"] >= 60


# ci.yml, "Stop ClickHouse"

FAKE_CI_DOCKER = r"""
import json, os, shutil, subprocess, sys, tarfile
args = sys.argv[1:]
with open(os.environ["DOCKER_FAKE_LOG"], "a") as log:
    log.write(json.dumps(args) + "\n")
if os.environ.get("DOCKER_FAKE_DOWN"):
    sys.exit("Cannot connect to the Docker daemon")
if args[0] == "inspect":
    print("status=exited exit_code=137 oom_killed=true finished_at=2026-12-26T06:13:39Z")
elif args[0] == "logs":
    print("the server's own last line")
elif args[0] == "run" and "dmesg" in args:
    if os.environ.get("DOCKER_FAKE_DMESG_FAILS"):
        sys.exit("dmesg: read kernel buffer failed: Operation not permitted")
    sys.stdout.write(open(os.environ["DOCKER_FAKE_DMESG"]).read())

# `exec` and `cp` work on a folder that stands for the container's files
if args[0] == "container":
    args = args[1:]
root = os.environ["DOCKER_FAKE_ROOT"]


def inside(text):
    for path in ("/proc", "/var/log/clickhouse-server"):
        text = text.replace(path, root + path)
    return text


if args[0] in ("exec", "cp") and os.environ.get("DOCKER_FAKE_GONE"):
    sys.exit("Error response from daemon: No such container")
if args[0] == "exec":
    rest, stdin = args[1:], False
    while rest and rest[0].startswith("-"):
        takes_value = rest[0] in ("-u", "--user", "-e", "--env", "-w", "--workdir")
        stdin = stdin or rest[0] in ("-i", "-it", "--interactive")
        rest = rest[2:] if takes_value else rest[1:]
    if os.environ.get("DOCKER_FAKE_STOPPED"):
        sys.exit("Error response from daemon: container is not running")
    env = dict(os.environ, PATH=root + "/bin:" + os.environ["PATH"])
    done = subprocess.run([inside(a) for a in rest[1:]], env=env, input=inside(sys.stdin.read()) if stdin else "", text=True)
    sys.exit(done.returncode)
if args[0] == "cp":
    source, target = [a for a in args[1:] if a == "-" or not a.startswith("-")]
    path = root + source.split(":", 1)[1]
    if not os.path.exists(path):
        sys.exit("Error response from daemon: Could not find the file " + source)
    if target == "-":
        with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as tar:
            tar.add(path, arcname=os.path.basename(path))
    else:
        shutil.copy(path, target)
"""
# The container's `pidof`, `pgrep` and `ps`, over the same folder.
FAKE_PROCESS_TOOL = r"""
import os, re, sys
from pathlib import Path

tool, args = Path(sys.argv[0]).name, sys.argv[1:]
processes = []
for folder in sorted((Path(sys.argv[0]).parents[1] / "proc").iterdir(), key=lambda p: int(p.name)):
    command = (folder / "cmdline").read_text().rstrip("\0").split("\0")
    processes.append((folder.name, (folder / "comm").read_text().strip(), " ".join(command), os.path.basename(command[0])))
if tool == "ps":
    columns = args[args.index("-o") + 1].split(",") if "-o" in args else ["pid", "args"]
    if not all(c.endswith("=") for c in columns):
        print(" ".join(c.rstrip("=").upper() for c in columns))
    for pid, comm, full, _ in processes:
        print(" ".join({"pid": pid, "comm": comm}.get(c.rstrip("="), full) for c in columns))
    sys.exit(0)
words = [a for a in args if not a.startswith("-")]
if tool == "pidof":
    found = [pid for pid, comm, _, program in processes if program in words or comm in [w[:15] for w in words]]
    print(" ".join(found))
else:
    matches = re.fullmatch if "-x" in args else re.search
    found = [pid for pid, comm, full, _ in processes if words and matches(words[-1], full if "-f" in args else comm)]
    found = found[:1] if "-o" in args else found[-1:] if "-n" in args else found
    print("\n".join(found))
sys.exit(0 if found else 1)
"""
SERVER_PEAK_KB, WATCHDOG_PEAK_KB = 1871234, 91011


def kernel_lines(number: int, constraint: str) -> list[str]:
    return [f"[{number}.000001] oom-kill:constraint={constraint},nodemask=(null),task=clickhouse-serv,pid={number},uid=101",
            f"[{number}.000002] Memory cgroup out of memory: Killed process {number} (clickhouse-serv) total-vm:9000000kB"]


def clickhouse_container(root: Path, *, watchdog: bool = False, server: bool = True, exceeded: int | None = 37) -> None:
    """The files of a ClickHouse container: the server is process 1, or with `watchdog` the watchdog's child. `exceeded` is
    how many lines of the error log say MEMORY_LIMIT_EXCEEDED (None: there is no error log)."""
    config = "--config-file=/etc/clickhouse-server/config.xml"
    processes = {"99": ("sh", ["sh"], 1040)}
    if watchdog:
        processes["1"] = ("clickhouse-watc", ["clickhouse-watchdog", config], WATCHDOG_PEAK_KB)
    if server:
        processes["7" if watchdog else "1"] = ("clickhouse-serv", ["/usr/bin/clickhouse-server", config], SERVER_PEAK_KB)
    for pid, (comm, command, peak) in processes.items():
        folder = root / "proc" / pid
        folder.mkdir(parents=True)
        (folder / "comm").write_text(comm + "\n")
        (folder / "cmdline").write_text("\0".join(command) + "\0")
        (folder / "status").write_text(f"Name:\t{comm}\nPid:\t{pid}\nVmPeak:\t 9999999 kB\nVmHWM:\t {peak} kB\nVmRSS:\t 5555 kB\n")
    logs = root / "var" / "log" / "clickhouse-server"
    logs.mkdir(parents=True)
    other = "<Error> executeQuery: Code: 60. DB::Exception: UNKNOWN_TABLE"
    over = "<Error> executeQuery: Code: 241. DB::Exception: (total) memory limit exceeded. (MEMORY_LIMIT_EXCEEDED)"
    if exceeded is not None:
        twice = [f"{over} MEMORY_LIMIT_EXCEEDED"] + [over] * (exceeded - 1) if exceeded else []  # lines count, not words
        (logs / "clickhouse-server.err.log").write_text("\n".join([other, *twice, other]) + "\n")
    (logs / "clickhouse-server.log").write_text(f"{over}\n" * 53)
    (root / "bin").mkdir()
    for tool in ("pidof", "pgrep", "ps"):
        (root / "bin" / tool).write_text(f"#!{sys.executable}\n{FAKE_PROCESS_TOOL}")
        (root / "bin" / tool).chmod(0o755)


def stop_clickhouse(tmp_path: Path, dmesg: str, container: dict | None = None, **env: str) -> tuple[subprocess.CompletedProcess[str], list[list[str]]]:
    """The step's own shell, as the runner starts it, with `docker` answered by the stand-in."""
    script = step(workflow("ci.yml")["jobs"]["backend"], "Stop ClickHouse")["run"]
    assert "${{" not in script, "an expression the runner fills in: this test cannot run the step"
    (tmp_path / "bin").mkdir()
    docker = tmp_path / "bin" / "docker"
    docker.write_text(f"#!{sys.executable}\n{FAKE_CI_DOCKER}")
    docker.chmod(0o755)
    clickhouse_container(tmp_path / "container", **(container or {}))
    (tmp_path / "dmesg").write_text(dmesg)
    (tmp_path / "step.sh").write_text(script)
    done = subprocess.run(["bash", "--noprofile", "--norc", "-e", str(tmp_path / "step.sh")], cwd=tmp_path, capture_output=True, text=True, timeout=30,
                          env={"PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "HOME": str(tmp_path), "TMPDIR": str(tmp_path), "GITHUB_RUN_ID": "7", "GITHUB_JOB": "backend",
                               "DOCKER_FAKE_LOG": str(tmp_path / "docker.log"), "DOCKER_FAKE_DMESG": str(tmp_path / "dmesg"),
                               "DOCKER_FAKE_ROOT": str(tmp_path / "container"), **env})
    calls = [json.loads(line) for line in (tmp_path / "docker.log").read_text().splitlines()]
    return done, calls


@pytest.mark.parametrize("constraint", ["CONSTRAINT_MEMCG", "CONSTRAINT_NONE"])
def test_a_killed_container_says_who_ran_out(tmp_path, constraint):
    lines = kernel_lines(4321, constraint)
    noise = "[1.000000] docker0: port 1(veth1) entered blocking state"
    done, _ = stop_clickhouse(tmp_path, "\n".join([noise, *lines, noise]) + "\n")
    said = done.stdout + done.stderr
    assert done.returncode == 0, said
    assert all(line in said for line in lines), said
    assert noise not in said, "the whole kernel log is printed, not its out-of-memory lines"


def test_only_the_last_kernel_lines_are_printed(tmp_path):
    lines = [line for n in range(1000, 1200) for line in kernel_lines(n, "CONSTRAINT_NONE")]
    done, _ = stop_clickhouse(tmp_path, "\n".join(lines) + "\n")
    said = done.stdout + done.stderr
    assert done.returncode == 0, said
    assert lines[-2] in said and lines[-1] in said, said[-2000:]
    assert lines[0] not in said and lines[1] not in said, "every old kill is printed, not the last few"


def test_the_kernel_is_read_by_a_throwaway_container_before_clickhouse_is_removed(tmp_path):
    _, calls = stop_clickhouse(tmp_path, "\n".join(kernel_lines(1, "CONSTRAINT_NONE")) + "\n")
    reads = [n for n, c in enumerate(calls) if c[0] == "run" and "dmesg" in c]
    assert len(reads) == 1, calls
    read = calls[reads[0]]
    assert "--rm" in read and "--privileged" not in read, read
    assert "--cap-add=SYSLOG" in read or ("--cap-add", "SYSLOG") in zip(read, read[1:]), read
    assert "--entrypoint=dmesg" in read or ("--entrypoint", "dmesg") in zip(read, read[1:]), read
    assert "clickhouse/clickhouse-server:26.3-alpine" in read, read
    removed = [n for n, c in enumerate(calls) if c[0] == "rm" and "vb-ch-7-backend" in c]
    assert removed and reads[0] < removed[0], calls


@pytest.mark.parametrize("case", ["dmesg fails", "no kill on record", "docker is gone"])
def test_stopping_clickhouse_never_fails_the_job(tmp_path, case):
    env = {"dmesg fails": {"DOCKER_FAKE_DMESG_FAILS": "1"}, "no kill on record": {}, "docker is gone": {"DOCKER_FAKE_DOWN": "1"}}[case]
    done, calls = stop_clickhouse(tmp_path, "[1.000000] nothing happened\n", **env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert any(c[0] == "rm" and "vb-ch-7-backend" in c for c in calls), calls


def test_stopping_clickhouse_still_shows_its_state_and_logs_on_every_run(tmp_path):
    assert step(workflow("ci.yml")["jobs"]["backend"], "Stop ClickHouse")["if"] == "always()"
    done, calls = stop_clickhouse(tmp_path, "")
    assert "status=exited exit_code=137 oom_killed=true finished_at=" in done.stdout
    assert "the server's own last line" in done.stdout
    assert [c for c in calls if c[0] == "logs"] == [["logs", "--tail", "40", "vb-ch-7-backend"]]


def says(text: str, number: int) -> bool:
    return re.search(rf"(?<![\d.]){number}(?!\d|\.\d)", text) is not None


@pytest.mark.parametrize("watchdog", [False, True], ids=["server is process 1", "behind a watchdog"])
def test_stopping_clickhouse_prints_the_server_s_peak_resident_memory(tmp_path, watchdog):
    done, _ = stop_clickhouse(tmp_path, "", {"watchdog": watchdog})
    assert done.returncode == 0, done.stdout + done.stderr
    assert says(done.stdout, SERVER_PEAK_KB), done.stdout
    assert not says(done.stdout, 9999999), "that is the virtual size, not the peak resident memory"


@pytest.mark.parametrize("lines", [37, 0])
def test_stopping_clickhouse_counts_the_queries_that_hit_the_memory_limit(tmp_path, lines):
    done, _ = stop_clickhouse(tmp_path, "", {"exceeded": lines})
    assert done.returncode == 0, done.stdout + done.stderr
    assert says(done.stdout, lines), f"no line says {lines}: {done.stdout}"


def test_the_server_is_read_before_it_is_removed(tmp_path):
    done, calls = stop_clickhouse(tmp_path, "")
    removed = [n for n, c in enumerate(calls) if c[0] == "rm" and "vb-ch-7-backend" in c]
    reads = [n for n, c in enumerate(calls) if c[0] in ("exec", "cp", "container") and any("vb-ch-7-backend" in a for a in c)]
    assert len(removed) == 1 and reads and max(reads) < removed[0], calls
    assert says(done.stdout, SERVER_PEAK_KB) and says(done.stdout, 37), done.stdout


@pytest.mark.parametrize(("container", "env"), [
    ({}, {"DOCKER_FAKE_GONE": "1"}), ({}, {"DOCKER_FAKE_STOPPED": "1"}), ({"exceeded": None}, {}), ({"server": False}, {}),
    ({"server": False, "watchdog": True}, {})], ids=["no container", "stopped container", "no error log", "no server process", "only the watchdog"])
def test_a_server_that_cannot_be_read_never_fails_the_job(tmp_path, container, env):
    done, calls = stop_clickhouse(tmp_path, "", container, **env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert any(c[0] == "rm" and "vb-ch-7-backend" in c for c in calls), calls


# what does not change


def test_the_checks_keep_their_names():
    for file, name, jobs in (("ci.yml", "ci", {"gate", "lint", "backend", "frontend", "sandbox", "e2e-smoke", "full-ci-required"}), ("images.yml", "images", {"install"})):
        found = workflow(file)
        assert found["name"] == name
        assert set(found["jobs"]) == jobs
        assert not [j for j in found["jobs"].values() if "name" in j or "strategy" in j], "a job's check would be named otherwise"


def test_ci_clickhouse_keeps_the_installs_memory_limit():
    start = step(workflow("ci.yml")["jobs"]["backend"], "Start ClickHouse")["run"]
    assert re.findall(r"--memory[ =](\S+)", start) == ["2560m"]
    assert "mem_limit: ${CLICKHOUSE_MEMORY:-2560m}" in (ROOT / "selfhost" / "compose.yaml").read_text()


# ClickHouse's settings, in both places an install reads them from

POOLS = {"background_schedule_pool_size": 16, "background_pool_size": 4, "background_common_pool_size": 4, "background_move_pool_size": 2,
         "background_fetches_pool_size": 2}
# their defaults are larger than the small pool, and the server then refuses to start
FREE_ENTRIES = [f"merge_tree/number_of_free_entries_in_pool_to_{what}" for what in ("execute_mutation", "lower_max_size_of_merge", "execute_optimize_entire_partition")]


def bundled(path: str) -> str:
    file = ROOT / path
    if not file.is_file():
        pytest.skip(f"this copy has no {path}")
    return file.read_text()


def clickhouse_config(where: str) -> ElementTree.Element:
    if where == "selfhost":
        return ElementTree.fromstring(bundled("selfhost/clickhouse/config.xml"))
    return ElementTree.fromstring(yaml.safe_load(bundled("the compose file"))["configs"]["clickhouse_config"]["content"])


def setting(config: ElementTree.Element, path: str) -> list[str]:
    return [(e.text or "").strip() for e in config.findall(path)]


@pytest.mark.parametrize("where", ["selfhost", "deploy"])
def test_clickhouse_has_the_thread_pools_of_a_small_server(where):
    config = clickhouse_config(where)
    assert config.tag == "clickhouse"
    assert {name: setting(config, name) for name in POOLS} == {name: [str(size)] for name, size in POOLS.items()}
    assert {path: setting(config, path) for path in FREE_ENTRIES} == {path: ["1"] for path in FREE_ENTRIES}


@pytest.mark.parametrize("where", ["selfhost", "deploy"])
def test_clickhouse_keeps_its_memory_cap_and_its_containers_limit(where):
    assert setting(clickhouse_config(where), "max_server_memory_usage") == ["2147483648"]
    compose = yaml.safe_load(bundled(f"{where}/compose.yaml"))
    assert compose["services"]["clickhouse"]["mem_limit"] == "${CLICKHOUSE_MEMORY:-2560m}"


# ci.yml, the backend tests


def test_one_backend_test_run_at_a_time_on_the_machine():
    """Exactly this command: the same pytest options, under a lock that is not the install test's."""
    steps = workflow("ci.yml")["jobs"]["backend"]["steps"]
    lines = [line for s in steps for line in s.get("run", "").replace("\\\n", " ").splitlines() if re.search(r"\bpytest\b.* -n \d", line)]
    assert len(lines) == 1, lines
    assert shlex.split(lines[0], comments=True) == ["/usr/bin/lockf", "-k", "/tmp/voice-bench-backend-test.lock",
                                                    "uv", "run", "pytest", "-q", "-n", "8", "--dist", "loadgroup", "--durations=50", "-m", "not alone"]


def test_the_backend_job_has_time_for_two_waits_and_a_run():
    assert workflow("ci.yml")["jobs"]["backend"]["timeout-minutes"] == 90


# install_test.py --at-once, run whole. The stand-in records which Compose projects have running containers; `up` fails once
# the containers are there, so every scenario ends at its first install, which stays running unless somebody stops it.

FAKE_INSTALL_DOCKER = r"""
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
log = Path(os.environ["DOCKER_FAKE_LOG"])


def record(*entry):
    with log.open("a") as f:
        f.write(json.dumps(entry) + "\n")


def running():
    up = []
    for line in log.read_text().splitlines() if log.exists() else []:
        kind, value = json.loads(line)[:2]
        if kind == "up" and value not in up:
            up.append(value)
        elif kind == "down" and value in up:
            up.remove(value)
    return up


record("call", args)
if args[0] == "compose":
    rest, env_file, project = args[1:], None, None
    while rest and rest[0].startswith("-"):
        option, value, rest = rest[0], rest[1], rest[2:]
        if option == "--env-file":
            env_file = Path(value)
        elif option in ("-p", "--project-name"):
            project = value
    command, rest = rest[0], rest[1:]
    env_file = env_file or Path(".env")
    if not project and env_file.is_file():
        for line in env_file.read_text().splitlines():
            key, _, value = line.partition("=")
            if key == "COMPOSE_PROJECT_NAME":
                project = value.strip("'\"")
    services = [a for n, a in enumerate(rest) if not a.startswith("-") and (n == 0 or rest[n - 1] not in ("-t", "--timeout"))]
    if command == "config":
        print(json.dumps({"services": {s: {"image": "registry.invalid/" + s} for s in ("backend", "auth", "web", "sandbox", "postgres", "clickhouse")}}))
    elif command in ("up", "start"):
        record("up", project)
        sys.exit("the containers started, and the stand-in ends it here")
    elif command in ("down", "stop", "kill", "rm") and project and not services:
        record("down", project)
    elif command == "ls":
        print(json.dumps([{"Name": p, "Status": "running(1)"} for p in running()]))
    elif command == "ps" and "-q" in rest and project in running():
        print("id-of-" + project)
elif args[0] == "ps":
    wanted = [a.split("com.docker.compose.project=", 1)[1] for a in args if "com.docker.compose.project=" in a]
    for p in running():
        if not wanted or p in wanted:
            print("id-of-" + p)
elif args[0] in ("stop", "kill", "rm") or (args[0] == "container" and args[1] in ("stop", "kill", "rm")):
    for a in args:
        if a.startswith("id-of-"):
            record("down", a[len("id-of-"):])
elif args[0] == "inspect":
    print(json.dumps([{"Id": a, "State": {"Running": True, "Status": "running", "ExitCode": 0},
                       "Config": {"Labels": {"com.docker.compose.service": "web"}}} for a in args[1:] if a.startswith("id-of-")]))
elif args[:2] == ["image", "inspect"]:
    print(json.dumps([{"Config": {"Labels": {f"org.opencontainers.image.{k}": "x" for k in ("title", "version", "licenses")}, "Env": []}}]))
elif args[0] == "save":
    sys.exit("the stand-in saves no images")
"""


def install_test(tmp_path: Path, *args: str) -> tuple[subprocess.CompletedProcess[str], list[list]]:
    (tmp_path / "bin").mkdir()
    docker = tmp_path / "bin" / "docker"
    docker.write_text(f"#!{sys.executable}\n{FAKE_INSTALL_DOCKER}")
    docker.chmod(0o755)
    log = tmp_path / "docker.log"
    env = {"PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "HOME": str(tmp_path), "TMPDIR": str(tmp_path), "DOCKER_FAKE_LOG": str(log)}
    done = subprocess.run([sys.executable, str(INSTALL_TEST), *args], capture_output=True, text=True, env=env, timeout=90)  # a deadlock ends here
    return done, [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def started_and_most_at_once(log: list[list]) -> tuple[set[str], int]:
    """The scenarios whose install started, and the highest number of projects running at one moment."""
    up: set[str] = set()
    started: set[str] = set()
    most = 0
    for kind, value in (entry[:2] for entry in log):
        if kind == "up":
            up.add(value)
            started.add(re.fullmatch(r"vb-test-(.+)-[0-9a-f]{6}", value)[1])  # type: ignore[index]
            most = max(most, len(up))
        elif kind == "down":
            up.discard(value)
    return started, most


def test_help_lists_at_once():
    done = subprocess.run([sys.executable, str(INSTALL_TEST), "--help"], capture_output=True, text=True, timeout=30)
    assert done.returncode == 0 and "--at-once" in done.stdout, done.stdout + done.stderr


@pytest.mark.parametrize(("at_once", "only"), [(1, ["default", "http"]), (3, ALL)])
def test_no_more_than_at_once_installs_run_and_every_scenario_still_does(tmp_path, at_once, only):
    done, log = install_test(tmp_path, "--only", ",".join(only), "--at-once", str(at_once))
    assert done.returncode == 1 and "The install test FAILED" in done.stdout, done.stdout[-3000:] + done.stderr[-3000:]
    started, most = started_and_most_at_once(log)
    assert started == set(only), done.stdout[-3000:]
    assert 1 <= most <= at_once, f"{most} installs ran at once\n{done.stdout[-3000:]}"
    assert any(entry[0] == "call" and entry[1][0] == "save" for entry in log), "the check of the images was dropped"


def test_without_at_once_every_install_stays_running_as_before(tmp_path):
    done, log = install_test(tmp_path, "--only", ",".join(ALL))
    assert done.returncode == 1, done.stdout[-3000:] + done.stderr[-3000:]
    assert started_and_most_at_once(log) == (set(ALL), len(ALL)), done.stdout[-3000:]


@pytest.mark.parametrize(("at_once", "only"), [(0, "default"), (1, "database"), (1, "backup"), (1, ",".join(ALL))])
def test_too_few_for_one_scenario_is_refused_before_any_container_starts(tmp_path, at_once, only):
    done, log = install_test(tmp_path, "--only", only, "--at-once", str(at_once))
    said = done.stdout + done.stderr
    assert done.returncode != 0 and "--at-once" in said, said[-3000:]
    assert "unrecognized arguments" not in said and "Traceback" not in said, said[-3000:]
    starts = [c for kind, c in (e[:2] for e in log) if kind == "call" and (c[0] in ("run", "create", "start") or (c[0] == "compose" and {"up", "run", "create", "start"} & set(c)))]
    assert not starts, starts
