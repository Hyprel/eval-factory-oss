# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The jobs run side by side, a draft skips the full tests, and a release still runs everything: ci.yml and images.yml
evaluated as GitHub would, and the jobs' own shell run against stand-ins (ci_runner_support.py). No database, no Docker."""
import ast
import itertools
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from ci_runner_support import Machine
from ci_workflow_support import FULL, ROOT, as_list, conclusion, github_context, run_jobs, workflow

if not (ROOT / ".github").is_dir():
    pytest.skip("the open-source copy has no .github/", allow_module_level=True)

WORK = ("backend", "frontend", "sandbox", "e2e-smoke")
NOTHING_SKIPPED = {"skip": "false", "skip_backend": "false", "skip_frontend": "false", "skip_sandbox": "false"}
ACTIONS = ("opened", "synchronize", "reopened", "ready_for_review", "labeled")
SKIPPED_DRAFT = "Draft PR: full tests skipped — mark Ready for review (or add run-ci) before merging"
SANDBOX_TESTS = ["tests/test_sandbox_escape.py", "tests/contract/test_b3_1_sandbox_contract.py", "tests/test_sandbox.py"]
# Every test and check the workflow ran before this change, as a line of some step.
RAN_BEFORE = [
    "pytest -q --noconftest tests/test_page_source.py", "ruff check .", "scripts/no-banner-comments.sh",
    "basedpyright --baselinemode=lock", 'uv run pytest -q -n 8 --dist loadgroup --durations=50 -m "not alone"',
    "uv run pytest -q -m alone", "pytest -q packages/piimask/tests", "pytest -q e2e/provider-stub/test_app.py", " ".join(SANDBOX_TESTS), "scripts/gen-api-types.sh",
    "scripts/check-ui-primitives.sh", "pnpm -C frontend typecheck", "pnpm -C frontend build", "pnpm -C auth test",
    "pnpm -C e2e typecheck", "playwright test --grep @p0",
]


@pytest.fixture(scope="module")
def ci() -> dict:
    return workflow()


@pytest.fixture()
def machine(tmp_path):
    made: list[Machine] = []

    def make(**env: str) -> Machine:
        made.append(Machine(tmp_path / str(len(made)), **env))
        return made[-1]

    yield make
    for one in made:
        one.close()


def lines(steps: list[dict]) -> list[str]:
    return [line.strip() for s in steps for line in s.get("run", "").replace("\\\n", " ").splitlines() if not line.strip().startswith("#")]


def missing(run) -> list[str]:
    text = [line for job in run.steps for line in lines(run.steps[job])]
    return [wanted for wanted in RAN_BEFORE if not any(wanted in line for line in text)]


def everything_runs(ci: dict, run) -> None:
    assert run.results == {job: "success" for job in FULL} | {"gate": run.results["gate"], "full-ci-required": "skipped"}, run.results
    for job in FULL:
        if job == "gate":
            continue
        event = run.context[job]["github"]["event_name"]
        left = [s for s in ci["jobs"][job]["steps"]
                if s not in run.steps[job] and not (event != "pull_request" and "github.event_name" in str(s.get("if", "")))]
        assert not left, f"{job} leaves steps out: {left}"
    assert not missing(run), f"tests that ran before and do not now: {missing(run)}"


# 1. The release gate


def test_a_deploy_runs_every_job_step_and_test(ci):
    everything_runs(ci, run_jobs(ci, github_context("workflow_dispatch")))


@pytest.mark.parametrize("event", ["push", "pull_request"])
@pytest.mark.parametrize("gate", [("failure", {}), ("success", {}), ("success", {k: "" for k in NOTHING_SKIPPED}),
                                  ("success", NOTHING_SKIPPED)], ids=["gate failed", "no outputs", "empty outputs", "all false"])
def test_a_push_or_a_ready_pull_request_with_nothing_to_leave_out_runs_everything(ci, event, gate):
    everything_runs(ci, run_jobs(ci, github_context(event), gate=gate))


def test_a_cancelled_run_starts_nothing(ci):
    run = run_jobs(ci, github_context("pull_request"), gate=("success", NOTHING_SKIPPED), cancelled=True)
    assert not run.ran() - {"gate"}, run.results


# 2. Drafts


def pull_request(draft: bool, labels: tuple[str, ...], action: str) -> dict:
    return github_context("pull_request", draft=draft, labels=labels, action=action)


def test_both_workflows_start_for_the_same_five_actions(ci):
    for name in ("ci.yml", "images.yml"):
        trigger = workflow(name)[True]["pull_request"]  # YAML reads the key `on` as true
        assert set((trigger or {}).get("types", [])) == set(ACTIONS), name
    assert workflow("ci.yml")[True]["push"] == {"branches": ["main"]} and "workflow_call" in workflow("ci.yml")[True]


@pytest.mark.parametrize("action", ACTIONS)
@pytest.mark.parametrize("labels", [(), ("bug",), ("run-ci-later",)], ids=["no label", "another label", "a longer name"])
@pytest.mark.parametrize("gate", [("success", NOTHING_SKIPPED), ("failure", {}),
                                  ("success", {**NOTHING_SKIPPED, "skip_backend": "true", "skip_frontend": "true", "skip_sandbox": "true"})],
                         ids=["everything changed", "gate failed", "docs only"])
def test_a_draft_without_run_ci_runs_gate_lint_and_the_reminder_and_is_not_green(ci, action, labels, gate):
    run = run_jobs(ci, pull_request(True, labels, action), gate=gate)
    assert run.ran() == {"gate", "lint", "full-ci-required"}, run.results


@pytest.mark.parametrize("action", ACTIONS)
@pytest.mark.parametrize(("draft", "labels"), [(True, ("run-ci",)), (True, ("bug", "run-ci")), (True, ("run-ci", "bug")),
                                               (False, ()), (False, ("run-ci",)), (False, ("bug",))],
                         ids=["draft run-ci", "draft run-ci last", "draft run-ci first", "ready", "ready run-ci", "ready other"])
def test_with_run_ci_or_ready_everything_runs_that_its_files_ask_for(ci, action, draft, labels):
    github = pull_request(draft, labels, action)
    everything_runs(ci, run_jobs(ci, github, gate=("success", NOTHING_SKIPPED)))
    docs = {"skip": "false", "skip_backend": "true", "skip_frontend": "true", "skip_sandbox": "true"}
    run = run_jobs(ci, github, gate=("success", docs))
    assert run.ran() == {"gate", "lint"}, run.results


def run_reminder(ci: dict, tmp_path: Path) -> subprocess.CompletedProcess[str]:
    """full-ci-required's own shell, on a draft: the last step's process, or the first that failed."""
    run = run_jobs(ci, pull_request(True, (), "opened"), gate=("success", NOTHING_SKIPPED))
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "GITHUB_STEP_SUMMARY": str(tmp_path / "summary")}
    said, code = "", 0
    for step in run.steps["full-ci-required"]:
        if "run" in step:
            done = subprocess.run(["bash", "-e", "-c", step["run"]], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=20)
            said, code = said + done.stdout + done.stderr, done.returncode
            if code:
                break
    return subprocess.CompletedProcess([], code, said, "")


def test_the_reminder_fails_and_says_what_to_do(ci, tmp_path):
    job = ci["jobs"]["full-ci-required"]
    assert job["runs-on"] == ["self-hosted", "macOS", "ARM64", "voice-bench-light"]
    assert "continue-on-error" not in job and not [s for s in job["steps"] if "continue-on-error" in s]
    done = run_reminder(ci, tmp_path)
    assert done.returncode != 0 and SKIPPED_DRAFT in done.stdout, done.stdout


@pytest.mark.parametrize("event", ["push", "workflow_dispatch", "pull_request"])
def test_the_reminder_never_runs_off_a_draft(ci, event):
    for gate in (("success", NOTHING_SKIPPED), ("failure", {}), ("success", {"skip": "true"})):
        run = run_jobs(ci, github_context(event, action="labeled", labels=("bug",)), gate=gate)
        assert run.results["full-ci-required"] == "skipped", (gate, run.results)


def on_main(tmp_path: Path, conclusions: list[str]) -> str:
    """scripts/ci-tested-at-pr-head.sh on a merge of a head whose only pull request runs ended like this."""
    fake = f"""#!{sys.executable}
import json, subprocess, sys
from urllib.parse import parse_qs, urlsplit
args = sys.argv[1:]
url = urlsplit(args[1])
if url.path.endswith("/runs"):
    status = parse_qs(url.query).get("status", [""])[0]
    runs = [{{"html_url": "u"}} for c in {conclusions!r} if not status or c == status]
    answer = {{"workflow_runs": runs}}
elif "/compare/" in url.path:
    answer = {{"status": "ahead"}}
else:
    answer = {{"parents": [{{"sha": "P"}}, {{"sha": "H"}}], "commit": {{"tree": {{"sha": "same"}}}}}}
sys.stdout.write(subprocess.run(["jq", "-r", args[args.index("--jq") + 1]], input=json.dumps(answer), capture_output=True, text=True, check=True).stdout)
"""
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "gh").write_text(fake)
    (tmp_path / "gh").chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "REPO": "x/y", "SHA": "M"}
    done = subprocess.run(["bash", str(ROOT / "scripts" / "ci-tested-at-pr-head.sh")], env=env, capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr
    return done.stdout.splitlines()[0]


@pytest.mark.skipif(not shutil.which("jq"), reason="needs jq")
def test_a_draft_s_run_never_lets_main_skip(ci, tmp_path):
    for number, (labels, gate) in enumerate(itertools.product(((), ("bug",)), (("success", NOTHING_SKIPPED), ("failure", {})))):
        reminder = "failure" if run_reminder(ci, tmp_path).returncode else "success"
        run = run_jobs(ci, pull_request(True, labels, "synchronize"), gate=gate, results={"full-ci-required": reminder})
        assert conclusion(run) != "success", run.results
        assert on_main(tmp_path / str(number), [conclusion(run)]) == "skip=false"


@pytest.mark.parametrize("action", ACTIONS)
def test_images_skips_the_same_drafts(action):
    images = workflow("images.yml")

    def ran(github: dict) -> bool:
        results = run_jobs(images, github).results
        assert len(set(results[j] == "skipped" for j in results)) == 1, results
        return results["install"] != "skipped"

    for labels in ((), ("bug",), ("run-ci-later",)):
        assert not ran(pull_request(True, labels, action)), labels
    for draft, labels in ((True, ("run-ci",)), (True, ("bug", "run-ci")), (False, ()), (False, ("bug",))):
        assert ran(pull_request(draft, labels, action)), (draft, labels)
    assert ran(github_context("push")) and ran(github_context("workflow_dispatch"))


# 3. Jobs side by side, and a failure in any of them


def test_the_smoke_waits_for_the_frontend_and_not_for_the_backend_or_the_sandbox(ci):
    assert set(as_list(ci["jobs"]["e2e-smoke"]["needs"])) == {"gate", "frontend"}
    run = run_jobs(ci, github_context("pull_request"), gate=("success", NOTHING_SKIPPED),
                   results={"backend": "failure", "sandbox": "failure"})
    assert run.results["e2e-smoke"] == "success", run.results


@pytest.mark.skipif(not shutil.which("jq"), reason="needs jq")
@pytest.mark.parametrize("job", WORK)
@pytest.mark.parametrize("result", ["failure", "cancelled"])
def test_a_job_that_did_not_pass_leaves_the_run_not_green_and_main_untested(ci, tmp_path, job, result):
    run = run_jobs(ci, github_context("pull_request"), gate=("success", NOTHING_SKIPPED), results={job: result})
    assert run.results[job] == result, run.results
    assert conclusion(run) != "success"
    assert on_main(tmp_path, [conclusion(run)]) == "skip=false"
    assert on_main(tmp_path / "control", ["success"]) == "skip=true", "the stand-in never says tested"


def test_no_job_and_no_test_step_forgives_a_failure(ci):
    for name, job in ci["jobs"].items():
        assert "continue-on-error" not in job, name
        forgiven = [s for s in job["steps"] if "continue-on-error" in s and any(w in s.get("run", "") for w in ("pytest", "playwright test", "pnpm"))]
        assert not forgiven, f"{name}: {forgiven}"


# 5. Runners


@pytest.mark.parametrize(("job", "label"), [
    ("gate", "voice-bench-light"), ("lint", "voice-bench-light"), ("full-ci-required", "voice-bench-light"),
    ("frontend", "voice-bench-light"), ("backend", "voice-bench-backend"), ("sandbox", "voice-bench"), ("e2e-smoke", "voice-bench")])
def test_each_job_asks_for_its_runner(ci, job, label):
    assert ci["jobs"][job]["runs-on"] == ["self-hosted", "macOS", "ARM64", label]


def test_the_install_job_has_a_runner_of_its_own():
    """One install test runs on the machine at a time, and a waiting one holds its runner: only one runner takes them, so
    the others wait at GitHub and hold nothing."""
    assert workflow("images.yml")["jobs"]["install"]["runs-on"] == ["self-hosted", "macOS", "ARM64", "voice-bench-install"]
    others = {(file.name, name): job.get("runs-on") for file in (ROOT / ".github" / "workflows").glob("*.y*ml")
              for name, job in workflow(file.name)["jobs"].items() if (file.name, name) != ("images.yml", "install")}
    assert not [where for where, runs_on in others.items() if "voice-bench-install" in str(runs_on)], others


# 4. Nothing shared between the jobs of one run, or of two


def resources(machine: Machine, run: str, job: str) -> dict[str, set[str]]:
    """What the job made on the machine, and what it took away."""
    found: dict[str, set[str]] = {k: set() for k in ("containers", "projects", "images", "ports", "locks", "removed")}
    for call in machine.calls(run=run, job=job):
        argv = call["argv"]
        if call["tool"] == "lockf":
            found["locks"].add(call["lock"])
        elif call["tool"] == "publish":
            found["ports"].add(str(call["port"]))
        elif call["tool"] == "compose":
            if call["sub"] == "up":
                found["projects"].add(call["project"])
                found["images"] |= {v for k, v in call["env"].items() if k == "SANDBOX_IMAGE"}
            if call["sub"] == "down":
                found["removed"].add(call["project"])
        elif call["tool"] == "docker":
            assert "prune" not in argv and not any(a.startswith("--filter") for a in argv), f"{job} cleans up by filter: {argv}"
            if argv[0] == "run" and "--name" in argv:
                found["containers"].add(argv[argv.index("--name") + 1])
            if argv[0] == "build":
                found["images"] |= {argv[i + 1] for i, a in enumerate(argv) if a in ("-t", "--tag")}
            if argv[0] in ("rm", "rmi", "stop", "kill") or argv[1:2] in (["rm"], ["remove"]):
                found["removed"] |= {a for a in argv[1:] if not a.startswith("-") and a not in ("rm", "remove")}
    return found


def compose_images(machine: Machine, run: str, job: str) -> set[str]:
    """The images of ours that the job's Compose project names."""
    projects = {c["project"] for c in machine.calls("compose", run, job) if c["sub"] == "up"}
    seen = {}
    for call in machine.calls("playwright", run, job):
        seen |= call["projects"]
    return {s["image"] for p in projects for s in seen.get(p, {}).values() if "voice-bench" in s.get("image", "")}


def test_two_runs_and_the_jobs_of_one_share_nothing(ci, machine):
    box = machine()
    used = {}
    for run in ("101", "102"):
        for job in WORK:
            assert job in ci["jobs"], f"ci.yml has no job {job}"
            assert not box.run_job(ci, job, run), f"{job} of run {run} failed"
            used[run, job] = resources(box, run, job)
            used[run, job]["images"] |= compose_images(box, run, job)
    assert used["101", "sandbox"]["containers"] and used["101", "e2e-smoke"]["projects"], "the stand-in saw nothing"
    for (a, b), kind in itertools.product(itertools.combinations(used, 2), ("containers", "projects", "images", "ports", "locks")):
        shared = used[a][kind] & used[b][kind]
        if kind == "locks" and a[1] == b[1] == "backend":
            continue  # one backend test run on the machine at a time, on purpose (test_ci_memory_contract.py)
        assert not shared, f"{a} and {b} share {kind}: {shared}"
    for (run, job), mine in used.items():
        others = {x for key, theirs in used.items() if key != (run, job) for kind in ("containers", "projects") for x in theirs[kind]}
        assert not mine["removed"] & others, f"{job} of run {run} removes {mine['removed'] & others}"


# 6. The sandbox job


def port_of(url: str) -> int:
    return urlsplit(url).port or 0


def test_the_sandbox_job_has_stores_and_a_stack_of_its_own_and_runs_the_same_tests(ci, machine):
    """The port scripts/ci-postgres.sh chooses for Postgres is refused once: the job takes another. Docker itself chooses the
    ports of ClickHouse and the Compose stack (its own choice is free in Colima's VM, not necessarily on the Mac)."""
    box = machine(FAKE_STEAL="postgres:18")
    assert "sandbox" in ci["jobs"], "ci.yml has no sandbox job"
    assert not box.run_job(ci, "sandbox")
    published = box.calls("publish", job="sandbox")
    assert {c.get("container") is not None for c in published} == {True, False}, "a database, ClickHouse and a Compose stack"
    assert not [c for c in published if not c.get("postgres") and c["requested"] not in ("", "0")], f"Docker picks these: {published}"
    [postgres] = [c for c in published if c.get("postgres")]
    [refused] = box.calls("docker-refused", job="sandbox")
    assert postgres["port"] != refused["port"]
    containers = [c["container"] for c in published if c.get("container")]
    projects = {c["project"] for c in box.calls("compose", job="sandbox") if c["sub"] == "up"}
    images = [c["argv"][c["argv"].index("run") + 1:] for c in box.calls("docker", job="sandbox") if c["argv"][0] == "run"]
    assert any("postgres:18" in a for a in images) and any("clickhouse/clickhouse-server:26.3-alpine" in a for a in images), images
    for name in [*containers, *projects]:
        assert "101" in name and "sandbox" in name, f"not named after run and job: {name}"
    tests = [c for c in box.calls("uv", job="sandbox") if "pytest" in c["argv"]]
    assert len(tests) == 1 and [a for a in tests[0]["argv"] if a.endswith(".py")] == SANDBOX_TESTS, [c["argv"] for c in tests]
    env = tests[0]["env"]
    assert not {"-k", "--deselect", "--ignore"} & set(tests[0]["argv"]) and "alone" not in tests[0]["argv"], tests[0]["argv"]
    own = {c["port"] for c in published}
    for key in ("SANDBOX_TEST_URL", "TEST_DATABASE_URL", "TEST_CLICKHOUSE_URL"):
        assert port_of(env.get(key, "")) in own, f"{key}={env.get(key)!r} is not the job's own server"
    assert port_of(env["TEST_DATABASE_URL"]) == postgres["port"], "the tests are not told where Postgres really listens"
    assert box.running() == {"containers": {}, "projects": {}}, "the job leaves things running"


def test_the_sandbox_job_removes_everything_when_its_tests_fail(ci, machine):
    box = machine(FAKE_FAIL="test_sandbox_escape")
    assert "sandbox" in ci["jobs"], "ci.yml has no sandbox job"
    assert box.run_job(ci, "sandbox"), "a failing test run does not fail the job"
    assert box.calls("publish", job="sandbox") and box.running() == {"containers": {}, "projects": {}}


def test_the_tests_marked_alone_run_once_and_not_against_the_sandbox_stack(ci, machine):
    box = machine()
    for job in WORK:
        assert job in ci["jobs"], f"ci.yml has no job {job}"
        assert not box.run_job(ci, job)
    pytests = [c for c in box.calls("uv") if "pytest" in c["argv"]]
    alone = [c for c in pytests if c["argv"][c["argv"].index("pytest"):][-2:] == ["-m", "alone"]]
    assert len(alone) == 1 and alone[0]["job"] != "sandbox", [(c["job"], c["argv"]) for c in alone]
    assert not {"SANDBOX_TEST_URL", "SANDBOX_URL"} & set(alone[0]["env"]), alone[0]["env"]
    assert not {"-n", "-k", "--deselect"} & set(alone[0]["argv"]), alone[0]["argv"]
    assert not [c for c in box.calls("uv", job="sandbox") if "-n" in c["argv"] and "alone" in c["argv"]]


def test_no_test_of_the_sandbox_job_needs_the_machine_to_itself(ci):
    """The sandbox job runs beside the 8 workers: a test marked `alone` in its files would have to be left to the alone run."""
    marked = [f"{name}:{node.lineno}" for name in SANDBOX_TESTS for node in ast.walk(ast.parse((ROOT / name).read_text()))
              if isinstance(node, ast.Attribute) and node.attr == "alone"]
    command = [line for line in lines(ci["jobs"].get("sandbox", {}).get("steps", [])) if "test_sandbox_escape.py" in line]
    assert command, "ci.yml has no sandbox job that runs the sandbox tests"
    assert not marked or all('-m "not alone"' in line for line in command), marked


# 8. The smoke's ports


def ephemeral_start() -> int:
    linux = Path("/proc/sys/net/ipv4/ip_local_port_range")
    if linux.exists():
        return int(linux.read_text().split()[0])
    return int(subprocess.run(["sysctl", "-n", "net.inet.ip.portrange.first"], capture_output=True, text=True, check=True).stdout)


PUBLISHED = ("frontend", "backend", "auth", "provider-stub", "postgres", "backend-selfhost")


@pytest.mark.parametrize("taken", [None, *PUBLISHED])
def test_a_port_taken_before_the_stack_starts_does_not_fail_the_smoke(ci, machine, tmp_path, taken):
    box = machine(**({"FAKE_STEAL": taken} if taken else {}))
    assert not box.run_job(ci, "e2e-smoke"), "the smoke fails on a taken port" if taken else "the smoke fails"
    published = [c for c in box.calls("publish", job="e2e-smoke") if c.get("service")]
    assert {c["service"] for c in published} == set(PUBLISHED), published
    low = ephemeral_start()
    given = [c for c in published if c["requested"] not in ("", "0")]
    assert not [c for c in given if int(c["requested"]) >= low], f"a port the system also hands out ({low} up): {given}"
    [smoke] = box.calls("playwright", job="e2e-smoke")
    [project] = smoke["projects"].values()
    port = {service: found["ports"] for service, found in project.items() if found["ports"]}
    env = smoke["env"]
    for key, service, inside in (("E2E_BASE_URL", "frontend", "8080"), ("E2E_BACKEND_URL", "backend", "8765"),
                                 ("E2E_STUB_URL", "provider-stub", "9100"), ("E2E_SELFHOST_URL", "backend-selfhost", "8765")):
        assert port_of(env.get(key, "")) == port[service][inside][0], f"{key}={env.get(key)!r}, {service} listens on {port[service]}"
    assert project["backend"]["environment"]["APP_URL"] == env["E2E_BASE_URL"], "the app was told another address"
    assert project["backend-selfhost"]["environment"]["APP_URL"] == env["E2E_SELFHOST_URL"]
    assert json.dumps(box.running()["projects"]) == "{}", "the smoke leaves its stack running"
