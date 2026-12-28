# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Black-box contract for the fast local pre-push checks and the always-on pull request CI. The push tests use real git with
a local bare remote and a stub for scripts/pre-push-checks.sh; the rest reads the scripts and the workflow as they ship."""
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from ci_workflow_support import github_context, holds

ROOT = Path(__file__).resolve().parents[2]
CHECKS = ROOT / "scripts/pre-push-checks.sh"
HOOK = ROOT / "scripts/git-hooks/pre-push"
WORKFLOW = ROOT / ".github/workflows/ci.yml"
ENV = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")} | {
    "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.test", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.test"}

STATIC_CHECKS = {
    "frontend skills": r"(bash )?(\./)?scripts/check-frontend-skills\.sh",
    "UI primitives": r"(bash )?(\./)?scripts/check-ui-primitives\.sh",
    "banner comments": r"(bash )?(\./)?scripts/no-banner-comments\.sh",
    "ruff": r"(uv run (--frozen )?)?ruff check( \.)?",
    "basedpyright": r"(uv run (--frozen )?)?basedpyright --baselinemode=lock",
}
SETUP = (
    r"set -[a-zA-Z]+( pipefail)?",
    r'cd "\$\(dirname "\$0"\)/\.\."',
    r"unset VIRTUAL_ENV",
    r"uv sync( --[\w-]+)*",
    r"\[ -d frontend/node_modules \] \|\| pnpm -C frontend install( --[\w-]+)*",
)


def code_lines(path: Path) -> list[str]:
    stripped = (re.sub(r"(^|\s)#.*$", "", line).strip() for line in path.read_text().splitlines())
    return [line for line in stripped if line]


@pytest.mark.parametrize("script", [CHECKS, HOOK], ids=lambda p: p.name)
def test_script_is_valid_bash(script):
    p = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr


@pytest.mark.parametrize("check", STATIC_CHECKS)
def test_pre_push_checks_run_each_static_check(check):
    assert any(re.fullmatch(STATIC_CHECKS[check], line) for line in code_lines(CHECKS)), f"{check} is not run"


def test_pre_push_checks_run_nothing_but_static_checks_and_their_setup():
    allowed = (*STATIC_CHECKS.values(), *SETUP)
    extra = [line for line in code_lines(CHECKS) if not any(re.fullmatch(pattern, line) for pattern in allowed)]
    assert extra == []


def test_pre_push_checks_run_no_tests():
    found = [line for line in code_lines(CHECKS) if re.search(r"pytest|verify\.sh|\$\{?verify\b|\bverify\b\S*\s+test\b", line)]
    assert found == []


def test_hook_keeps_no_verified_record():
    assert [line for line in code_lines(HOOK) if "refs/verified" in line] == []


def test_ci_tested_before_push_script_is_gone():
    assert not (ROOT / "scripts/ci-tested-before-push.sh").exists()


class Clone:
    def __init__(self, tmp: Path):
        self.dir, self.remote, self.log, self.scratch = tmp / "clone", tmp / "remote.git", tmp / "log", tmp / "scratch"
        self.scratch.mkdir()
        self.env = ENV | {"TMPDIR": str(self.scratch)}
        subprocess.run(["git", "init", "-q", "--bare", str(self.remote)], env=self.env, check=True)
        subprocess.run(["git", "init", "-q", "-b", "work", str(self.dir)], env=self.env, check=True)
        (self.dir / "scripts/git-hooks").mkdir(parents=True)
        shutil.copy2(HOOK, self.dir / "scripts/git-hooks/pre-push")
        (self.dir / "scripts/pre-push-checks.sh").write_text(f'echo ran >> "{self.log}"; [ "$(cat code)" = good ]\n')
        self.git("config", "core.hooksPath", "scripts/git-hooks")
        self.git("remote", "add", "origin", str(self.remote))

    def git(self, *args: str, ok: bool = True) -> subprocess.CompletedProcess[str]:
        p = subprocess.run(["git", *args], cwd=self.dir, env=self.env, capture_output=True, text=True, timeout=30)
        assert not ok or p.returncode == 0, p.stderr
        return p

    def commit(self, code: str) -> str:
        (self.dir / "code").write_text(code)
        self.git("add", "-A")
        self.git("commit", "-q", "-m", code)
        return self.git("rev-parse", "HEAD").stdout.strip()

    def remote_refs(self) -> dict[str, str]:
        out = subprocess.run(["git", "for-each-ref", "--format=%(refname) %(objectname)"], cwd=self.remote, env=self.env,
                             capture_output=True, text=True, check=True, timeout=30)
        return dict(line.split() for line in out.stdout.splitlines())

    def runs(self) -> int:
        return len(self.log.read_text().split()) if self.log.exists() else 0

    def assert_cleaned_up(self) -> None:
        assert len(self.git("worktree", "list").stdout.splitlines()) == 1
        assert list(self.scratch.iterdir()) == []


@pytest.fixture()
def clone(tmp_path):
    return Clone(tmp_path)


def test_a_good_commit_is_checked_and_pushed_without_a_record(clone):
    sha = clone.commit("good")
    clone.git("push", "origin", "work")
    assert clone.runs() == 1
    assert clone.remote_refs() == {"refs/heads/work": sha}
    clone.assert_cleaned_up()


def test_a_bad_commit_is_not_pushed_even_when_fixed_on_disk(clone):
    clone.commit("bad")
    (clone.dir / "code").write_text("good")
    assert clone.git("push", "origin", "work", ok=False).returncode != 0
    assert clone.runs() == 1
    assert clone.remote_refs() == {}
    clone.assert_cleaned_up()


def test_deleting_a_branch_runs_no_checks(clone):
    clone.commit("good")
    clone.git("push", "origin", "work")
    before = clone.runs()
    clone.git("push", "origin", ":work")
    assert clone.runs() == before
    assert "refs/heads/work" not in clone.remote_refs()
    clone.assert_cleaned_up()


@pytest.fixture(scope="module")
def jobs():
    return yaml.safe_load(WORKFLOW.read_text())["jobs"]


def needs(job: dict) -> set[str]:
    value = job.get("needs", [])
    return {value} if isinstance(value, str) else set(value)


def commands(job: dict) -> list[str]:
    return [line.strip() for step in job["steps"] for line in step.get("run", "").splitlines()]


def test_lint_does_not_ask_whether_the_tree_was_tested(jobs):
    assert "tested" not in jobs["lint"].get("outputs", {})
    assert "ci-tested-before-push" not in yaml.safe_dump(jobs["lint"]["steps"], width=10_000)


def test_backend_waits_for_the_gate_only_and_never_skips_on_a_record(jobs):
    assert needs(jobs["backend"]) == {"gate"}
    assert "tested" not in str(jobs["backend"].get("if", ""))


@pytest.mark.parametrize("target", [r'-m "not alone"', r"-m alone\b", r"packages/piimask/tests\b", r"e2e/provider-stub/test_app\.py\b"])
def test_backend_still_runs_each_test_set(jobs, target):
    assert any(re.search(rf"\bpytest\b.*{target}", line) for line in commands(jobs["backend"]))


def test_backend_provider_stub_check_has_a_clickhouse(jobs):
    backend = jobs["backend"]
    steps = [step for step in backend["steps"] if "e2e/provider-stub/test_app.py" in step.get("run", "")]
    assert steps
    for step in steps:
        assert (backend.get("env", {}) | step.get("env", {})).get("CLICKHOUSE_URL")


def test_e2e_smoke_runs_after_gate_and_frontend(jobs):
    smoke = jobs["e2e-smoke"]
    assert needs(smoke) == {"gate", "frontend"}
    assert "tested" not in str(smoke.get("if", ""))
    assert any(re.search(r"\bplaywright test\b.*--grep @p0\b", line) for line in commands(smoke))


@pytest.mark.parametrize(("event", "runs"), [("push", True), ("pull_request", True), ("workflow_dispatch", False)])
def test_gate_runs_on_pushes_and_pull_requests_and_not_for_a_deploy(jobs, event, runs):
    """A pull request's gate says what its changes can break; deploy.yml (workflow_dispatch) runs everything."""
    assert holds(jobs["gate"].get("if"), {"github": github_context(event), "needs": {}}) is runs
