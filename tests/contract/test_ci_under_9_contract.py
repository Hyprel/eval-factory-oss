# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A pull request runs only what its changed files can break, and a release still runs everything: scripts/ci-changed.sh as a
black box, ci.yml's `if:`s evaluated, the gate job run in a throwaway repository, the guards that keep the tests of the
backend and frontend jobs from reading a file that lets their job be skipped, and the throwaway Postgres's durability
settings. No database and no Docker: `docker` and `gh` are stand-ins on PATH."""
import ast
import itertools
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

from ci_workflow_support import (FULL, ROOT, as_list, github_context, holds, pull_request_repo, run_gate, run_jobs,
                                 workflow)

SCRIPT = ROOT / "scripts" / "ci-changed.sh"
CI_POSTGRES = ROOT / "scripts" / "ci-postgres.sh"
KEYS = ("skip_backend", "skip_frontend", "skip_sandbox")
SANDBOX_FILE = "tests/test_sandbox_escape.py"
VALUES = ("", "false", "true")
RESULTS = ("success", "failure", "cancelled", "skipped")

if not (ROOT / ".github").is_dir():
    pytest.skip("the open-source copy has no .github/ and runs every test", allow_module_level=True)


def changed(*paths: str, raw: str | None = None) -> tuple[bool, bool, bool]:
    """(skip_backend, skip_frontend, skip_sandbox) for these changed paths."""
    assert SCRIPT.is_file(), "scripts/ci-changed.sh does not exist"
    text = raw if raw is not None else "".join(f"{p}\n" for p in paths)
    done = subprocess.run(["bash", str(SCRIPT)], input=text, capture_output=True, text=True, timeout=30, cwd=ROOT)
    assert done.returncode == 0, done.stdout + done.stderr
    lines = done.stdout.splitlines()
    assert len(lines) == 4, f"not four lines: {done.stdout!r}"
    found = dict(line.split("=", 1) for line in lines)
    assert list(found) == [*KEYS, "reason"], done.stdout
    assert found["reason"].strip(), "the reason is empty"
    assert all(found[k] in ("true", "false") for k in KEYS), done.stdout
    return found["skip_backend"] == "true", found["skip_frontend"] == "true", found["skip_sandbox"] == "true"


NOTHING_SKIPPED = (False, False, False)
DOCS_ONLY = (True, True, True)
UI_ONLY = (True, False, True)
NO_SANDBOX_PATH = (False, False, True)


# 1. scripts/ci-changed.sh


def test_no_path_at_all_skips_nothing():
    assert changed(raw="") == NOTHING_SKIPPED


@pytest.mark.parametrize("path", ["docs/architecture.md", "docs/backend/app/db.md", "docs/auth/another.md", "docs/img/flow.png",
                                  "docs/networks.md", "docs/a file with spaces.md", "README.md", "AGENTS.md", "CLAUDE.md"])
def test_docs(path):
    assert changed(path) == DOCS_ONLY


@pytest.mark.parametrize("path", ["frontend/src/App.tsx", "frontend/package.json", "frontend/pnpm-lock.yaml", "e2e/tests/smoke.spec.ts",
                                  "e2e/README.md", "e2e/TESTIDS.md"])
def test_ui(path):
    assert changed(path) == UI_ONLY


@pytest.mark.parametrize("path", ["docs/network.md", "docs/backend/app/deletion.md"])
@pytest.mark.parametrize("beside", [(), ("docs/a.md",), ("frontend/src/App.tsx",)], ids=["alone", "with docs", "with ui"])
def test_the_two_docs_that_backend_tests_read_run_everything(path, beside):
    assert changed(*beside, path) == NO_SANDBOX_PATH


@pytest.mark.parametrize("beside", [(), ("docs/a.md",), ("frontend/src/App.tsx",)], ids=["alone", "with docs", "with ui"])
def test_the_doc_whose_sql_an_auth_test_runs_runs_frontend(beside):
    assert changed(*beside, "docs/auth/server.md") == UI_ONLY


@pytest.mark.parametrize("path", [
    "backend/app/routers/calls.py", "auth/server.js", "e2e/compose.e2e.yaml", "e2e/provider-stub/app.py", "e2e/OTHER.md", "e2e/tests.md",
    "backend/docs/x.py", "backend/frontend/x.ts", "xdocs/a", "docsx/a.md", "frontendx/a.ts", "sub/README.md", "backend/README.md",
    "Docs/a.md", "Frontend/src/App.tsx", "README.MD", "seeds/a.json", "scripts/smoke.py", "tests/test_api.py", ".gitignore",
    "packages/piimask/pyproject.toml", "sub/pyproject.toml", "backend/app/evalcore/schema.py", "backend/app/config_x.py",
    "xsandbox/a", "backend/deploy/a", "deployment/a", "Sandbox/server.py", "tests/contract/test_b3_2_lanes_contract.py",
    "tests/contract/b3_2_child.py", "tests/b3_1_support.py"])
def test_an_unknown_path_runs_backend_and_frontend(path):
    assert changed(path) == NO_SANDBOX_PATH


@pytest.mark.parametrize("path", [
    "sandbox/server.py", "sandbox/testing/stack.sh", "the compose file", "selfhost/clickhouse/config.xml", ".github/workflows/ci.yml",
    ".github/actions/e2e-stack/action.yml", "backend/app/eval/code.py", "scripts/ci-postgres.sh", "scripts/ci-changed.sh",
    "backend/app/config.py", "pyproject.toml", "uv.lock", ".python-version", "tests/conftest.py", "tests/slow_limit.py", "tests/test_sandbox.py",
    "tests/test_sandbox_escape.py", "tests/test_sandbox_messages.py", "tests/contract/test_b3_1_sandbox_contract.py",
    "tests/contract/test_b3_1_app_contract.py", "tests/contract/b3_1_support.py"])
def test_every_sandbox_trigger(path):
    """None of these is docs or UI, so backend and frontend run too."""
    assert changed(path) == NOTHING_SKIPPED
    assert changed("docs/a.md", path, "frontend/src/App.tsx") == NOTHING_SKIPPED, "a trigger among docs and UI paths"


@pytest.mark.parametrize(("paths", "expected"), [
    (("docs/a.md", "backend/app/main.py"), NO_SANDBOX_PATH),
    (("backend/app/main.py", "docs/a.md"), NO_SANDBOX_PATH),
    (("frontend/src/App.tsx", "docs/a.md"), UI_ONLY),
    (("docs/a.md", "README.md", "e2e/TESTIDS.md"), UI_ONLY),
    (("frontend/src/App.tsx", "auth/server.js", "e2e/tests/a.spec.ts"), NO_SANDBOX_PATH),
    (("frontend/src/App.tsx", "frontend/src/main.tsx", "e2e/README.md"), UI_ONLY),
    (("docs/a.md", "docs/b.md", "AGENTS.md"), DOCS_ONLY),
])
def test_mixed_changes(paths, expected):
    assert changed(*paths) == expected


@pytest.mark.parametrize("quoted", ['"docs/caf\\303\\251.md"', '"frontend/src/a\\ttab.tsx"', '"backend/app/\\303\\251.py"',
                                    '"xsandbox/caf\\303\\251.py"', '"docs/sandbox/a\\tb.md"'])
def test_a_path_git_quoted_runs_backend_and_frontend(quoted):
    assert changed("docs/a.md", quoted) == NO_SANDBOX_PATH


@pytest.mark.parametrize("quoted", [
    '"sandbox/caf\\303\\251.py"', '"deploy/a\\tb.yaml"', '"backend/app/eval/caf\\303\\251.py"', '"tests/test_sandbox_\\303\\251.py"',
    '"tests/contract/b3_1_caf\\303\\251.py"'])
def test_a_quoted_path_counts_for_the_sandbox_by_what_follows_the_quote(quoted):
    assert changed("docs/a.md", quoted) == NOTHING_SKIPPED


def test_the_last_line_counts_without_a_newline():
    assert changed(raw="docs/a.md\nbackend/app/main.py")[:2] == (False, False)
    assert changed(raw="docs/a.md\nsandbox/server.py")[2] is False


def test_a_long_list_is_read_whole():
    assert changed(*[f"docs/{n}.md" for n in range(3000)], "sandbox/server.py") == NOTHING_SKIPPED


# 2. ci.yml: the conditions, over every value an output or a result can have


@pytest.fixture(scope="module")
def ci() -> dict:
    return workflow()


def runs(ci: dict, job: str, needs: dict[str, tuple[str, dict]]) -> bool:
    """Whether `job` runs on a pull request whose needs ended like this."""
    context = {"github": github_context("pull_request"), "needs": {n: {"result": r, "outputs": o} for n, (r, o) in needs.items()}}
    return holds(ci["jobs"][job].get("if"), context, success=all(r == "success" for r, _ in needs.values()))


@pytest.mark.parametrize(("job", "own"), [("backend", "skip_backend"), ("frontend", "skip_frontend")])
def test_a_job_is_left_out_only_when_an_output_is_exactly_true(ci, job, own):
    assert set(as_list(ci["jobs"][job]["needs"])) == {"gate"}
    for result, skip, value in itertools.product(("success", "failure", "skipped"), VALUES, VALUES):
        outputs = {"skip": skip, own: value}
        assert runs(ci, job, {"gate": (result, outputs)}) == (skip != "true" and value != "true"), (result, outputs)


def test_lint_is_left_out_only_when_the_whole_tree_was_tested(ci):
    for result, skip, value in itertools.product(("success", "failure", "skipped"), VALUES, VALUES):
        outputs = {"skip": skip, "skip_backend": value, "skip_frontend": value, "skip_sandbox": value}
        assert runs(ci, "lint", {"gate": (result, outputs)}) == (skip != "true"), (result, outputs)


def test_the_smoke_needs_a_frontend_that_passed_and_does_not_wait_for_the_backend(ci):
    assert set(as_list(ci["jobs"]["e2e-smoke"]["needs"])) == {"gate", "frontend"}
    for gate, frontend, skip, skip_backend in itertools.product(("success", "failure", "skipped"), RESULTS, VALUES, VALUES):
        outputs = {"skip": skip, "skip_backend": skip_backend}
        needs = {"gate": (gate, outputs), "frontend": (frontend, {})}
        assert runs(ci, "e2e-smoke", needs) == (skip != "true" and frontend == "success"), (gate, outputs, "frontend", frontend)


def test_no_job_runs_once_the_run_was_cancelled(ci):
    run = run_jobs(ci, github_context("pull_request"), gate=("success", {}), cancelled=True)
    assert not run.ran() - {"gate"}, run.results


def test_the_sandbox_job_is_left_out_only_when_an_output_is_exactly_true(ci):
    assert set(as_list(ci["jobs"]["sandbox"]["needs"])) == {"gate"}
    for result, skip, backend, own in itertools.product(("success", "failure", "skipped"), VALUES, VALUES, VALUES):
        outputs = {"skip": skip, "skip_backend": backend, "skip_sandbox": own}
        assert runs(ci, "sandbox", {"gate": (result, outputs)}) == ("true" not in (skip, backend, own)), (result, outputs)
    for value in VALUES:
        run = run_jobs(ci, github_context("pull_request"), gate=("success", {"skip": "false", "skip_sandbox": value}))
        assert run.steps["backend"] == ci["jobs"]["backend"]["steps"], "the backend job leaves a step out"
    assert not [s for s in ci["jobs"]["backend"]["steps"] if "sandbox/testing/stack.sh" in s.get("run", "")]
    downs = [s for s in ci["jobs"]["sandbox"]["steps"] if "stack.sh down" in s.get("run", "")]
    assert len(downs) == 1 and downs[0]["if"] == "always()"


def all_steps_run(ci: dict, run, job: str) -> None:
    wanted = [s for s in ci["jobs"][job]["steps"] if "github.event_name" not in str(s.get("if", ""))]
    assert [s for s in wanted if s not in run.steps[job]] == [], f"{job} leaves steps out"


def test_a_deploy_runs_every_job_and_step(ci):
    """workflow_call: the gate is skipped, so every output is empty."""
    run = run_jobs(ci, github_context("workflow_dispatch"))
    assert run.results == {"gate": "skipped", "lint": "success", "backend": "success", "frontend": "success", "sandbox": "success",
                           "e2e-smoke": "success", "full-ci-required": "skipped"}
    for job in ("lint", "backend", "frontend", "sandbox", "e2e-smoke"):
        all_steps_run(ci, run, job)


@pytest.mark.parametrize("event", ["pull_request", "push"])
def test_a_failed_gate_leaves_nothing_out(ci, event):
    run = run_jobs(ci, github_context(event), gate=("failure", {}))
    assert run.ran() == set(FULL), run.results
    for job in ("lint", "backend", "frontend", "sandbox", "e2e-smoke"):
        all_steps_run(ci, run, job)


@pytest.mark.parametrize("result", ["failure", "cancelled"])
def test_the_smoke_runs_beside_a_backend_that_did_not_pass(ci, result):
    run = run_jobs(ci, github_context("pull_request"), gate=("success", {"skip": "false"}), results={"backend": result})
    assert run.results["e2e-smoke"] == "success", run.results


def test_no_job_asks_for_more_than_deploy_grants(ci):
    levels = {"none": 0, "read": 1, "write": 2}
    granted = workflow("deploy.yml")["jobs"]["tests"]["permissions"]
    assert granted == {"contents": "read", "actions": "read"}
    for name, job in ci["jobs"].items():
        asked = job.get("permissions", ci.get("permissions"))
        assert isinstance(asked, dict), f"{name}: permissions are {asked!r}"
        more = {k: v for k, v in asked.items() if levels[v] > levels[granted.get(k, "none")]}
        assert not more, f"{name} asks for {more}, and deploy.yml's call of ci.yml would fail"


def test_lint_checks_the_page_and_docs_source_without_a_database(ci):
    """Every pull request, also one that only changes docs, where backend does not run."""
    run = run_jobs(ci, github_context("pull_request"), gate=("success", {"skip": "false", **{k: "true" for k in KEYS}}))
    commands = [shlex.split(line, comments=True) for s in run.steps["lint"] for line in s.get("run", "").replace("\\\n", " ").splitlines()
                if "tests/test_page_source.py" in line]
    assert len(commands) == 1, f"lint runs tests/test_page_source.py {len(commands)} times"
    assert "pytest" in commands[0] and "--noconftest" in commands[0], commands[0]
    assert not {"-k", "-m", "--deselect", "--collect-only"} & set(commands[0]), commands[0]


def test_the_page_and_docs_source_tests_need_no_database():
    path = ROOT / "tests" / "test_page_source.py"
    assert path.is_file(), "tests/test_page_source.py does not exist"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "TEST_", "DATABASE_", "CLICKHOUSE_"))}
    env.update(DATABASE_URL="postgresql+psycopg://nobody:none@127.0.0.1:1/none_test", CLICKHOUSE_URL="http://127.0.0.1:1/none_test")
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "--noconftest", "-p", "no:cacheprovider", "-n", "0", str(path)],
                          cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    assert re.search(r"\b\d+ passed", done.stdout), done.stdout[-2000:]


# 2. the gate job, run on real pull requests


def pull_request(ci: dict, tmp_path: Path, base_ref: str = "main", **change) -> tuple[dict, object]:
    repo = pull_request_repo(tmp_path / "repo", **change)
    result, outputs = run_gate(ci, repo, tmp_path / "gate", "pull_request", base_ref)
    assert result == "success", "the gate job failed"
    assert outputs.get("skip") != "true", outputs
    return outputs, run_jobs(ci, github_context("pull_request", base_ref), gate=(result, outputs))


def sandbox_ran(run) -> bool:
    return any(SANDBOX_FILE in s.get("run", "") for s in run.steps.get("sandbox", []))


def test_the_gate_names_its_four_outputs(ci):
    assert set(ci["jobs"]["gate"]["outputs"]) >= {"skip", *KEYS}
    for event, wanted in (("pull_request", True), ("push", True), ("workflow_dispatch", False)):
        assert holds(ci["jobs"]["gate"].get("if"), {"github": github_context(event), "needs": {}}) is wanted, event


def test_a_backend_pull_request(ci, tmp_path):
    outputs, run = pull_request(ci, tmp_path, changed=("backend/app/routers/calls.py",))
    assert [outputs.get(k) == "true" for k in KEYS] == [False, False, True], outputs
    assert run.ran() == set(FULL) - {"sandbox"} and not sandbox_ran(run), run.results


def test_a_sandbox_pull_request(ci, tmp_path):
    outputs, run = pull_request(ci, tmp_path, changed=("sandbox/server.py",))
    assert [outputs.get(k) == "true" for k in KEYS] == [False, False, False], outputs
    assert run.ran() == set(FULL) and sandbox_ran(run), run.results


def test_a_ui_only_pull_request(ci, tmp_path):
    """main has moved on in backend/ and sandbox/ since the branch: only the pull request's own files count."""
    outputs, run = pull_request(ci, tmp_path, changed=("frontend/src/App.tsx", "e2e/TESTIDS.md"))
    assert [outputs.get(k) == "true" for k in KEYS] == [True, False, True], outputs
    assert run.ran() == {"gate", "lint", "frontend", "e2e-smoke"}, run.results


def test_a_docs_only_pull_request(ci, tmp_path):
    outputs, run = pull_request(ci, tmp_path, changed=("docs/architecture.md", "README.md"))
    assert [outputs.get(k) == "true" for k in KEYS] == [True, True, True], outputs
    assert run.ran() == {"gate", "lint"}, run.results


def test_a_pull_request_that_deletes_a_file(ci, tmp_path):
    _, run = pull_request(ci, tmp_path, changed=("docs/a.md",), deleted=("sandbox/server.py",))
    assert run.ran() == set(FULL) and sandbox_ran(run), run.results


def test_a_sandbox_file_with_a_name_git_quotes_still_runs_the_sandbox_tests(ci, tmp_path):
    _, run = pull_request(ci, tmp_path, changed=("sandbox/caf\u00e9.py",))
    assert run.ran() == set(FULL) and sandbox_ran(run), run.results


def test_a_file_moved_out_of_the_backend_counts_as_a_backend_change(ci, tmp_path):
    """The path it left changed too, although git would report a rename as the new path alone."""
    _, run = pull_request(ci, tmp_path, renamed=(("backend/app/eval/notes.py", "docs/notes.md"),))
    assert run.ran() == set(FULL) and sandbox_ran(run), run.results


@pytest.mark.parametrize("base", ["feature-a", "release/1", "mainline", "not-main"])
def test_a_pull_request_onto_another_branch_leaves_nothing_out(ci, tmp_path, base):
    outputs, run = pull_request(ci, tmp_path, base, changed=("docs/a.md",))
    assert not [k for k in KEYS if outputs.get(k) == "true"], outputs
    assert run.ran() == set(FULL) and sandbox_ran(run), run.results


def test_a_push_to_main_that_was_not_tested_runs_everything(ci, tmp_path):
    repo = pull_request_repo(tmp_path / "repo", changed=("docs/a.md",))
    result, outputs = run_gate(ci, repo, tmp_path / "gate", "push")
    assert result == "success" and outputs.get("skip") == "false", (result, outputs)
    assert not [k for k in KEYS if outputs.get(k) == "true"], outputs
    run = run_jobs(ci, github_context("push"), gate=(result, outputs))
    assert run.ran() == set(FULL) and sandbox_ran(run), run.results


def test_a_push_to_main_that_was_tested_runs_nothing_again(ci, tmp_path):
    repo = pull_request_repo(tmp_path / "repo", changed=("backend/app/main.py",))
    result, outputs = run_gate(ci, repo, tmp_path / "gate", "push", tested=True)
    assert result == "success" and outputs.get("skip") == "true", (result, outputs)
    run = run_jobs(ci, github_context("push"), gate=(result, outputs))
    assert run.ran() == {"gate"}, run.results


# 2 and 4. No backend test reads what lets backend be skipped

PAGE_SOURCE = "tests/test_page_source.py"
# (file, path) a test spells without the read mattering; a path of None stands for every path in the file.
NAMES_ONLY: dict[tuple[str, str | None], str] = {
    ("tests/contract/test_ci_under_9_contract.py", None): "the changed-path cases of scripts/ci-changed.sh and of this guard",
    ("tests/test_images.py", None): "CI's own test: paths that must not trigger images.yml",
    ("tests/contract/test_images_on_prs_contract.py", None): "CI's own test: paths handed to images.yml and its scripts",
    ("tests/test_database_settings.py", "README.md"): "selfhost/README.md; the root is where the public repository has it",
    ("tests/test_declared_responses.py", "docs/backend/app/declared.md"): "named in a failure message, never read",
    ("tests/contract/test_ui_gates_contract.py", "frontend/src/x"): "a file of the throwaway repository the test builds, not a page file",
    ("tests/contract/test_ui_gates_contract.py", "frontend/x"): "the frontend folder of that throwaway repository; it needs node_modules, which lint has not",
}


def joined_paths(source: str) -> list[tuple[int, str]]:
    """(line, path) for every repository path a Python file spells: a string with a "/", the parts of
    `x / "docs" / "a.md"`, joinpath() and os.path.join(), and a bare Markdown name that is joined onto a path, opened, or
    listed for a loop that joins it."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(source)

    def text(node) -> str | None:
        return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None

    def is_join(node) -> bool:
        if isinstance(node, ast.BinOp):
            return isinstance(node.op, ast.Div)
        return isinstance(node, ast.Call) and getattr(node.func, "attr", "") in ("joinpath", "join") and len(node.args) > 0

    def parts(node) -> list[str]:
        if isinstance(node, ast.BinOp) and is_join(node):
            return parts(node.left) + parts(node.right)
        if (value := text(node)) is not None:
            return [value]
        return [t for a in node.args if (t := text(a)) is not None] if is_join(node) else []

    found: list[tuple[int, str]] = []
    inside: set[int] = set()
    for node in ast.walk(tree):  # an outer join comes before its parts
        if is_join(node) and id(node) not in inside and (joined := parts(node)):
            inside.update(id(child) for child in ast.walk(node))
            found.append((node.lineno, "/".join(joined)))
        elif isinstance(node, ast.Call) and getattr(node.func, "id", "") in ("open", "Path") and node.args:
            if (value := text(node.args[0])) is not None:
                inside.add(id(node.args[0]))
                found.append((node.lineno, value))
        elif (value := text(node)) is not None and id(node) not in inside and "/" in value and not value.startswith("/"):
            found.append((node.lineno, value))  # a leading "/" is a URL, not a file of the repository

    named = {t.id: node.value for node in ast.walk(tree) if isinstance(node, ast.Assign) for t in node.targets if isinstance(t, ast.Name)}
    joined_names = {n.right.id for n in ast.walk(tree) if isinstance(n, ast.BinOp) and is_join(n) and isinstance(n.right, ast.Name)}
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.comprehension)) and isinstance(node.target, ast.Name) and node.target.id in joined_names:
            values = named.get(node.iter.id) if isinstance(node.iter, ast.Name) else node.iter
            if isinstance(values, (ast.Tuple, ast.List, ast.Set)):
                found += [(e.lineno, v) for e in values.elts if (v := text(e)) is not None and v.endswith(".md") and "/" not in v]
    return found


def tracked() -> tuple[set[str], set[str]]:
    """The repository's files and folders."""
    done = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True, timeout=60, check=True)
    files = {f for f in done.stdout.split("\0") if f}
    return files, {str(parent) for f in files for parent in Path(f).parents if str(parent) != "."}


def repo_path(spelled: str, files: set[str], folders: set[str]) -> str | None:
    """The file of the repository a spelled path means, or a file under the folder it means."""
    path = "/".join(w for w in spelled.split("/") if w not in ("", ".", ".."))
    if path in files:
        return path
    return f"{path}/x" if path in folders else None


def reads_of_skippable_files(sources: dict[str, str]) -> list[str]:
    files, folders = tracked()
    named: dict[str, list[str]] = {}
    for name, source in sources.items():
        if (name, None) in NAMES_ONLY:
            continue
        for line, spelled in joined_paths(source):
            path = repo_path(spelled, files, folders)
            if path and (name, path) not in NAMES_ONLY:
                named.setdefault(path, []).append(f"{name}:{line}: {spelled}")
    skippable = [path for path in named if re.match(r"(docs|frontend|e2e)/|[^/]*\.md$", path) and changed(path)[0]]
    return sorted(where for path in skippable for where in named[path])


def test_no_test_reads_a_file_that_lets_backend_be_skipped():
    """A pull request that changes only such a file does not run backend: the test would first fail on main."""
    sources = {p.relative_to(ROOT).as_posix(): p.read_text() for p in sorted((ROOT / "tests").rglob("*.py"))}
    sources.pop(PAGE_SOURCE, None)
    found = reads_of_skippable_files(sources)
    assert not found, f"move these assertions to {PAGE_SOURCE}:\n" + "\n".join(found)


@pytest.mark.parametrize("line", [
    'text = (ROOT / "docs" / "architecture.md").read_text()',
    'text = (ROOT / "docs/architecture.md").read_text()',
    'text = ROOT.joinpath("frontend", "src", "App.tsx").read_text()',
    'text = open(os.path.join(ROOT, "e2e", "TESTIDS.md")).read()',
    'for page in (ROOT / "frontend" / "src").rglob("*.tsx"): pass',
    'text = (Path(__file__).parents[1] / "README.md").read_text()',
    'for doc in ("AGENTS.md",): (ROOT / doc).read_text()',
    'DOCS = ["README.md"]\ntexts = [(ROOT / d).read_text() for d in DOCS]',
    'text = open("README.md").read()',
    'text = open("../frontend/src/App.tsx").read()',
])
def test_the_guard_sees_each_way_of_naming_a_path(line):
    assert reads_of_skippable_files({"tests/test_x.py": line}), line


@pytest.mark.parametrize("line", [
    'text = (ROOT / "docs" / "network.md").read_text()',
    'text = (ROOT / "docs/backend/app/deletion.md").read_text()',
    'text = (ROOT / "backend" / "app" / "main.py").read_text()',
    'service = {"frontend": 1}',
    'answer = client.get("/docs")',
    'commit("base", "README.md")',
    'IMAGES = [f"e2e/{name}" for name in ("backend", "frontend")]\nfolder = tmp / name',
])
def test_the_guard_passes_what_runs_backend_or_reads_nothing(line):
    assert not reads_of_skippable_files({"tests/test_x.py": line}), line


# The frontend job's tests, in JavaScript, read nothing that lets frontend be skipped

LITERAL = re.compile(r""""((?:\\.|[^"\\])*)"|'((?:\\.|[^'\\])*)'|`((?:\\.|[^`\\])*)`""")
JOIN_CALL = re.compile(r"\b(?:join|joinPath|resolve)\(([^()]*)\)")


def literals(code: str) -> list[str]:
    """The strings of some JavaScript, an interpolation read as ".": `${root}/docs/a.md` is a path under root."""
    return [re.sub(r"\$\{[^}]*\}", ".", "".join(m.groups(default=""))) for m in LITERAL.finditer(code)]


def js_paths(source: str) -> list[tuple[int, str]]:
    """(line, path) for every repository path a JavaScript file may spell: a string, or the strings of one join() or
    resolve(). Comment lines are left out, and a glob counts as the folder it starts in."""
    lines = ["" if line.lstrip().startswith(("//", "/*", "*")) else line for line in source.splitlines()]
    code = "\n".join(lines)
    found = [(n, s) for n, line in enumerate(lines, 1) for s in literals(line) if "/" in s or s.endswith(".md")]
    found += [(code.count("\n", 0, m.start()) + 1, "/".join(parts)) for m in JOIN_CALL.finditer(code) if (parts := literals(m[1]))]
    return [(n, s.split("?")[0].split("*")[0]) for n, s in found]


def js_reads(sources: dict[str, str]) -> dict[str, list[str]]:
    """Tracked file -> where these JavaScript files spell it."""
    files, folders = tracked()
    named: dict[str, list[str]] = {}
    for name, source in sources.items():
        for line, spelled in js_paths(source):
            path = repo_path(spelled, files, folders)
            if path and not (spelled.startswith("/") and path not in files):  # "/docs" is an address, not a folder
                named.setdefault(path, []).append(f"{name}:{line}: {spelled}")
    return named


def skippable_for_frontend(named: dict[str, list[str]]) -> list[str]:
    return sorted({where for path, places in named.items() if changed(path)[1] for where in places})


def frontend_job_sources() -> dict[str, str]:
    """Every script under auth/ and frontend/: the tests and what they load."""
    scripts = (".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx")
    return {f: (ROOT / f).read_text() for f in sorted(tracked()[0]) if f.startswith(("auth/", "frontend/")) and f.endswith(scripts)}


def test_no_frontend_job_test_reads_a_file_that_lets_frontend_be_skipped():
    """A pull request that changes only such a file does not run frontend: the test would first fail on main."""
    found = skippable_for_frontend(js_reads(frontend_job_sources()))
    assert not found, "scripts/ci-changed.sh must say skip_frontend=false for what these read:\n" + "\n".join(found)


def test_the_javascript_guard_sees_the_sql_the_auth_test_reads():
    """The guard above would have caught docs/auth/server.md while ci-changed.sh called it documentation."""
    where = js_reads(frontend_job_sources()).get("docs/auth/server.md", [])
    assert any(w.startswith("auth/server.test.js:") for w in where), where


@pytest.mark.parametrize("line", [
    'const text = readFileSync(joinPath(import.meta.dirname, "../docs/architecture.md"), "utf8");',
    'const text = readFileSync(join(import.meta.dirname, "..", "docs", "architecture.md"), "utf8");',
    'const text = readFileSync(join(\n  ROOT,\n  "docs",\n  "architecture.md",\n), "utf8");',
    'const text = readFileSync(new URL("../docs/architecture.md", import.meta.url), "utf8");',
    'const text = readFileSync(`${ROOT}/docs/architecture.md`, "utf8");',
    'const text = readFileSync(ROOT + "/docs/architecture.md", "utf8");',
    'import text from "../../docs/architecture.md?raw";',
    'const pages = import.meta.glob("../../docs/*.md");',
    'for (const name of readdirSync(resolve(ROOT, "docs"))) check(name);',
    'const text = readFileSync(join(ROOT, "AGENTS.md"), "utf8");',
])
def test_the_javascript_guard_sees_each_way_of_naming_a_path(line):
    assert skippable_for_frontend(js_reads({"auth/x.test.js": line})), line


@pytest.mark.parametrize("line", [
    '// see "docs/architecture.md"',
    ' * ENV=production: `docs/architecture.md`',
    'fail("docs/architecture.md, The two roles). Nothing was changed");',
    'await fetch("/docs");',
    'const text = readFileSync(join(ROOT, "docs", "network.md"), "utf8");',
    'const cases = readFileSync(join(import.meta.dirname, "..", "tests", "fixtures", "database_settings.json"), "utf8");',
    'import { plural } from "../../lib/format";',
])
def test_the_javascript_guard_passes_what_runs_frontend_or_reads_nothing(line):
    assert not skippable_for_frontend(js_reads({"auth/x.test.js": line})), line


# 3. The throwaway Postgres

FLAGS = ("fsync=off", "synchronous_commit=off", "full_page_writes=off")
# `docker run` opens the published port, as a Postgres that came up would.
FAKE_DOCKER = r"""
import json, os, subprocess, sys

args = sys.argv[1:]
with open(os.environ["DOCKER_FAKE_LOG"], "a") as log:
    log.write(json.dumps(args) + "\n")
if args[0] == "run" and "-p" in args:
    port = args[args.index("-p") + 1].split(":")[1]
    listen = "import socket, sys, time\ns = socket.socket()\ns.bind(('127.0.0.1', int(sys.argv[1])))\ns.listen(8)\ntime.sleep(30)"
    started = subprocess.Popen([sys.executable, "-c", listen, port], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    with open(os.environ["DOCKER_FAKE_PIDS"], "a") as pids:
        pids.write(f"{started.pid}\n")
"""


def test_ci_postgres_does_not_wait_for_the_disk(tmp_path):
    (tmp_path / "bin").mkdir()
    docker = tmp_path / "bin" / "docker"
    docker.write_text(f"#!{sys.executable}\n{FAKE_DOCKER}")
    docker.chmod(0o755)
    env = {"PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "HOME": str(tmp_path), "TMPDIR": str(tmp_path), "GITHUB_RUN_ID": "7",
           "GITHUB_JOB": "backend", "DOCKER_FAKE_LOG": str(tmp_path / "docker.log"), "DOCKER_FAKE_PIDS": str(tmp_path / "pids")}
    try:
        done = subprocess.run(["bash", str(CI_POSTGRES), "start"], env=env, capture_output=True, text=True, timeout=90)
    finally:
        for pid in (tmp_path / "pids").read_text().split() if (tmp_path / "pids").exists() else []:
            try:
                os.kill(int(pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
    assert done.returncode == 0, done.stdout + done.stderr
    started = [c for c in map(json.loads, (tmp_path / "docker.log").read_text().splitlines()) if c[0] == "run"]
    assert len(started) == 1 and "postgres:18" in started[0], started
    server = " ".join(started[0][started[0].index("postgres:18") + 1:])  # what follows the image goes to the server
    for flag in FLAGS:
        assert re.search(rf"(^| )-c ?{flag}( |$)", server), f"the server is not started with -c {flag}: {server!r}"


def test_no_other_postgres_gives_up_durability():
    compose = sorted(f for f in tracked()[0] if re.search(r"compose[^/]*\.ya?ml$", f))
    assert {"the compose file", "selfhost/compose.yaml", "e2e/compose.e2e.yaml"} <= set(compose)
    off = re.compile(r"(fsync|synchronous_commit|full_page_writes)\W{0,4}(off|false)\b")
    found = [f"{name}: {line.strip()}" for name in compose for line in (ROOT / name).read_text().splitlines() if off.search(line)]
    assert not found, found
