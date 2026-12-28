# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Runs .github/workflows/ci.yml on paper, for the contract tests. It evaluates the `if:` expressions as GitHub does,
decides which jobs and steps run, and runs the `gate` job's own shell in a throwaway repository with a merge commit.
No database, no Docker, no network."""
import json
import math
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
JOBS = ("gate", "lint", "backend", "frontend", "sandbox", "e2e-smoke", "full-ci-required")
FULL = tuple(j for j in JOBS if j != "full-ci-required")  # what a run that leaves nothing out runs
TOKEN = re.compile(r"\s*(?:(?P<op>&&|\|\||==|!=|!|\(|\)|,)|(?P<str>'(?:[^']|'')*')|(?P<num>-?\d+(?:\.\d+)?)"
                   r"|(?P<name>[A-Za-z_][\w-]*(?:\.(?:[\w-]+|\*))*))")
STATUS_FUNCTIONS = ("success", "failure", "cancelled", "always")


def workflow(name: str = "ci.yml") -> dict:
    path = ROOT / ".github" / "workflows" / name
    if not path.is_file():
        pytest.skip("the open-source copy has no .github/")
    return yaml.safe_load(path.read_text())


def as_list(value) -> list:
    return [] if value is None else [value] if isinstance(value, str) else list(value)


def tokens(expression: str) -> list[tuple[str, str]]:
    found, at, expression = [], 0, expression.strip()
    while at < len(expression):
        match = TOKEN.match(expression, at)
        assert match, f"this test cannot read the expression: {expression!r}"
        found.append((match.lastgroup, match[match.lastgroup]))  # type: ignore[arg-type, index]
        at = match.end()
    return found


def truthy(value) -> bool:
    return value not in ("", None, False, 0)


def number(value) -> float:
    if value is None or value == "":
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def equal(a, b) -> bool:
    """GitHub's `==`: strings ignore case; values of different types are compared as numbers ('true' is not true)."""
    if isinstance(a, str) and isinstance(b, str):
        return a.casefold() == b.casefold()
    return number(a) == number(b)


def evaluate(expression: str, context: dict, *, success: bool = True, cancelled: bool = False):
    stream = tokens(expression)

    def peek() -> str:
        return stream[0][1] if stream and stream[0][0] == "op" else ""

    def take(value: str) -> None:
        assert peek() == value, f"expected {value!r} in {expression!r}"
        stream.pop(0)

    def either():
        value = both()
        while peek() == "||":
            take("||")
            other = both()
            value = value if truthy(value) else other
        return value

    def both():
        value = comparison()
        while peek() == "&&":
            take("&&")
            other = comparison()
            value = other if truthy(value) else value
        return value

    def comparison():
        value = unary()
        while peek() in ("==", "!="):
            negated = stream.pop(0)[1] == "!="
            value = equal(value, unary()) != negated
        return value

    def unary():
        if peek() == "!":
            take("!")
            return not truthy(unary())
        return primary()

    def primary():
        if peek() == "(":
            take("(")
            value = either()
            take(")")
            return value
        assert stream, f"the expression ends early: {expression!r}"
        kind, text = stream.pop(0)
        if kind == "str":
            return text[1:-1].replace("''", "'")
        if kind == "num":
            return float(text)
        assert kind == "name", f"unexpected {text!r} in {expression!r}"
        if peek() == "(" and text == "contains":
            take("(")
            whole = either()
            take(",")
            part = either()
            take(")")
            if isinstance(whole, list):
                return any(equal(item, part) for item in whole)
            return str(part).casefold() in str(whole).casefold()
        if peek() == "(":
            take("(")
            take(")")
            functions = {"success": success and not cancelled, "failure": not success, "cancelled": cancelled, "always": True}
            assert text in functions, f"this test does not know the function {text}() in {expression!r}"
            return functions[text]
        if text in ("true", "false", "null"):
            return {"true": True, "false": False, "null": None}[text]
        value = context
        for part in text.split("."):
            if part == "*":
                value = list(value.values()) if isinstance(value, dict) else list(value) if isinstance(value, list) else []
            elif isinstance(value, list):  # what follows an object filter: the property of each item that has it
                value = [item[part] for item in value if isinstance(item, dict) and part in item]
            else:
                value = value.get(part, "") if isinstance(value, dict) else ""
        return value

    result = either()
    assert not stream, f"this test cannot read the expression: {expression!r}"
    return result


def holds(condition, context: dict, *, success: bool = True, cancelled: bool = False) -> bool:
    """Whether a job or step with this `if:` runs. One that names no status function needs everything before it to have
    succeeded."""
    if condition is None:
        return success and not cancelled
    text = str(condition).lower() if isinstance(condition, bool) else str(condition).strip()
    if text.startswith("${{") and text.endswith("}}"):
        text = text[3:-2]
    assert "${{" not in text, f"an `if:` that mixes text and ${{{{ }}}} is always true on GitHub: {condition!r}"
    if not any(kind == "name" and word in STATUS_FUNCTIONS for kind, word in tokens(text)):
        if not success or cancelled:
            return False
    return truthy(evaluate(text, context, success=success, cancelled=cancelled))


def substitute(value, context: dict) -> str:
    """A value of the workflow with each `${{ }}` filled in, as the runner would."""
    def text(match: re.Match) -> str:
        found = evaluate(match[1], context)
        return str(found).lower() if isinstance(found, bool) else str("" if found is None else found)

    if isinstance(value, bool):
        return str(value).lower()
    return re.sub(r"\$\{\{(.*?)\}\}", text, str(value))


def github_context(event: str, base_ref: str = "main", *, sha: str = "c" * 40, base_sha: str = "a" * 40, head_sha: str = "b" * 40,
                   draft: bool = False, labels: tuple[str, ...] = (), action: str = "synchronize") -> dict:
    """`github` for a pull request, a push to main, or deploy.yml (a workflow_call keeps the caller's event)."""
    context = {"event_name": event, "sha": sha, "repository": "Hyprel/voice-bench", "token": "not-a-token", "run_id": "7",
               "run_attempt": "1", "workflow": "ci", "ref": "refs/heads/main", "ref_name": "main", "base_ref": "", "head_ref": "",
               "job": "gate", "event": {}}
    if event == "pull_request":
        context.update(ref="refs/pull/1/merge", ref_name="1/merge", base_ref=base_ref, head_ref="feature",
                       event={"action": action, "number": 1, "pull_request": {"number": 1, "merge_commit_sha": sha,
                                                            "draft": draft, "labels": [{"name": n} for n in labels],
                                                            "base": {"ref": base_ref, "sha": base_sha},
                                                            "head": {"ref": "feature", "sha": head_sha}}})
        if action == "labeled" and labels:
            context["event"]["label"] = {"name": labels[-1]}
    elif event == "push":
        context["event"] = {"ref": "refs/heads/main", "before": base_sha, "after": sha}
    return context


@dataclass
class Run:
    results: dict[str, str]  # job -> success, failure, cancelled or skipped
    steps: dict[str, list[dict]]  # job -> the steps that run
    context: dict[str, dict]  # job -> what its expressions saw

    def ran(self) -> set[str]:
        return {job for job, result in self.results.items() if result != "skipped"}


def run_jobs(ci: dict, github: dict, *, gate: tuple[str, dict] | None = None, results: dict[str, str] | None = None,
             cancelled: bool = False) -> Run:
    """Which jobs and steps run. `gate` is the gate job's (result, outputs) if it runs; `results` is what a job that runs
    ends with (success if not named). Every step before one that runs is taken to have succeeded."""
    run = Run({}, {}, {})
    outputs: dict[str, dict] = {}
    ancestors: dict[str, set[str]] = {}
    waiting = list(ci["jobs"])
    while waiting:
        name = next((j for j in waiting if set(as_list(ci["jobs"][j].get("needs"))) <= set(run.results)), None)
        assert name, f"jobs need each other: {waiting}"
        waiting.remove(name)
        job = ci["jobs"][name]
        needs = as_list(job.get("needs"))
        ancestors[name] = set(needs).union(*(ancestors[n] for n in needs)) if needs else set()
        context = {"github": github, "needs": {n: {"result": run.results[n], "outputs": outputs[n]} for n in needs}}
        succeeded = all(run.results[n] == "success" for n in ancestors[name])
        outputs[name], run.steps[name], run.context[name] = {}, [], context
        if not holds(job.get("if"), context, success=succeeded, cancelled=cancelled):
            run.results[name] = "skipped"
            continue
        if name == "gate" and gate is not None:
            run.results[name], outputs[name] = gate
        else:
            run.results[name] = (results or {}).get(name, "success")
        run.steps[name] = [step for step in job["steps"] if holds(step.get("if"), context)]
    return run


def conclusion(run: "Run") -> str:
    """The run's own conclusion: what `status=success` in scripts/ci-tested-at-pr-head.sh asks for."""
    ended = set(run.results.values())
    return "failure" if "failure" in ended else "cancelled" if "cancelled" in ended else "success"


def step_of(ci: dict, job: str, name: str) -> dict:
    found = [s for s in ci["jobs"][job]["steps"] if s.get("name") == name]
    assert len(found) == 1, f"there is not one step {name!r} in {job}"
    return found[0]


# The gate job, run for real in a throwaway repository

GIT_ENV = {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.test",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.test"}
# `gh`, for scripts/ci-tested-at-pr-head.sh: with GH_FAKE_TESTED the pushed tree already passed as a pull request.
FAKE_GH = """#!/usr/bin/env bash
[ -n "${GH_FAKE_TESTED:-}" ] || exit 0
case "$*" in
  *parents*) echo "1111111111111111 2222222222222222" ;;
  *tree.sha*) echo same-tree ;;
  *compare/*) echo ahead ;;
  *actions/workflows*) echo https://example.test/run/1 ;;
esac
"""


def clean_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "GITHUB_", "GH_", "RUNNER_"))} | GIT_ENV


def git(cwd: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, env=clean_env(), capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, f"git {' '.join(args)}: {done.stderr}"
    return done.stdout.strip()


@dataclass
class Repo:
    origin: Path
    base_sha: str  # where the pull request branched off: what the event still names as its base
    head_sha: str
    merge_sha: str  # main's newer tip merged with the head, the commit a pull_request run checks out


def write(folder: Path, files: dict[str, str]) -> None:
    for name, content in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(content)


def pull_request_repo(tmp: Path, changed: tuple[str, ...] = (), deleted: tuple[str, ...] = (),
                      renamed: tuple[tuple[str, str], ...] = ()) -> Repo:
    """A repository holding this checkout's workflow and scripts, a pull request that changes, deletes and renames the
    named files, and a main that moved on (in backend/ and sandbox/) after the branch was made."""
    origin = tmp / "origin"
    origin.mkdir(parents=True)
    git(origin, "init", "-q", "-b", "main")
    for folder in ("scripts", ".github"):
        shutil.copytree(ROOT / folder, origin / folder, ignore=shutil.ignore_patterns("__pycache__", "node_modules"))
    old = (*changed, *deleted, *(source for source, _ in renamed))
    write(origin, {path: f"before {path}\n" + "a line that stays the same\n" * 20 for path in old})
    git(origin, "add", "-A", "-f")
    git(origin, "commit", "-q", "-m", "base")
    base = git(origin, "rev-parse", "HEAD")
    git(origin, "checkout", "-q", "-b", "feature")
    write(origin, {path: f"after {path}\n" + "a line that stays the same\n" * 20 for path in changed})
    for path in deleted:
        (origin / path).unlink()
    for source, target in renamed:
        (origin / target).parent.mkdir(parents=True, exist_ok=True)
        (origin / source).rename(origin / target)
    git(origin, "add", "-A", "-f")
    git(origin, "commit", "-q", "--allow-empty", "-m", "the pull request")
    head = git(origin, "rev-parse", "HEAD")
    git(origin, "checkout", "-q", "main")
    write(origin, {"backend/app/moved_on_main.py": "1\n", "sandbox/moved_on_main.py": "1\n"})
    git(origin, "add", "-A", "-f")
    git(origin, "commit", "-q", "-m", "main moved on")
    git(origin, "merge", "-q", "--no-ff", "-m", "merge", "feature")
    merge = git(origin, "rev-parse", "HEAD")
    git(origin, "config", "uploadpack.allowAnySHA1InWant", "true")
    return Repo(origin, base, head, merge)


def checkout(repo: Repo, workspace: Path, depth: int, sha: str) -> None:
    """What actions/checkout leaves behind: by default one commit and no parents."""
    git(workspace, "init", "-q")
    git(workspace, "remote", "add", "origin", repo.origin.resolve().as_uri())
    if depth:
        git(workspace, "fetch", "-q", f"--depth={depth}", "--no-tags", "origin", f"+{sha}:refs/remotes/pull/1/merge")
    else:
        git(workspace, "fetch", "-q", "origin", "+refs/heads/*:refs/remotes/origin/*", f"+{sha}:refs/remotes/pull/1/merge")
    git(workspace, "checkout", "-q", "--detach", "refs/remotes/pull/1/merge")


def outputs_file(path: Path) -> dict[str, str]:
    found, lines = {}, iter(path.read_text().splitlines())
    for line in lines:
        if "<<" in line.split("=", 1)[0]:
            name, end = line.split("<<", 1)
            found[name] = "\n".join(iter(lambda: next(lines), end))
        elif "=" in line:
            name, _, value = line.partition("=")
            found[name] = value
    return found


def run_gate(ci: dict, repo: Repo, tmp: Path, event: str, base_ref: str = "main", *, tested: bool = False) -> tuple[str, dict[str, str]]:
    """The gate job's own steps: its (result, outputs)."""
    job = ci["jobs"]["gate"]
    github = github_context(event, base_ref, sha=repo.merge_sha, base_sha=repo.base_sha, head_sha=repo.head_sha)
    assert holds(job.get("if"), {"github": github, "needs": {}}), f"gate does not run on {event}"
    workspace, temp, binaries = tmp / "workspace", tmp / "runner-temp", tmp / "bin"
    for folder in (workspace, temp, binaries):
        folder.mkdir(parents=True)
    (binaries / "gh").write_text(FAKE_GH)
    (binaries / "gh").chmod(0o755)
    (tmp / "event.json").write_text(json.dumps(github["event"]))
    env = clean_env() | {
        "PATH": f"{binaries}:{os.environ['PATH']}", "HOME": str(tmp), "CI": "true", "GITHUB_ACTIONS": "true",
        "GITHUB_EVENT_NAME": event, "GITHUB_SHA": repo.merge_sha, "GITHUB_REF": github["ref"], "GITHUB_REF_NAME": github["ref_name"],
        "GITHUB_BASE_REF": github["base_ref"], "GITHUB_HEAD_REF": github["head_ref"], "GITHUB_REPOSITORY": github["repository"],
        "GITHUB_WORKSPACE": str(workspace), "GITHUB_EVENT_PATH": str(tmp / "event.json"), "GITHUB_RUN_ID": "7", "GITHUB_JOB": "gate",
        "GITHUB_STEP_SUMMARY": str(tmp / "summary.md"), "GITHUB_ENV": str(tmp / "github.env"), "RUNNER_TEMP": str(temp),
        **({"GH_FAKE_TESTED": "1"} if tested else {}),
    }
    context = {"github": github, "needs": {}, "steps": {}, "runner": {"temp": str(temp)}, "env": {}}
    context["env"] = {k: substitute(v, context) for k, v in (ci.get("env") or {}).items()}
    env |= context["env"] | {k: substitute(v, context) for k, v in (job.get("env") or {}).items()}
    result = "success"
    for number_, step in enumerate(job["steps"]):
        if not holds(step.get("if"), context, success=result == "success"):
            continue
        if uses := step.get("uses"):
            assert uses.startswith("actions/checkout@"), f"this test cannot stand in for {uses}"
            with_ = step.get("with") or {}
            checkout(repo, workspace, int(substitute(with_.get("fetch-depth", 1), context)), substitute(with_.get("ref") or repo.merge_sha, context))
            continue
        output = tmp / f"output-{number_}"
        output.touch()
        script = tmp / f"step-{number_}.sh"
        script.write_text(substitute(step["run"], context))
        flags = ["--noprofile", "--norc", "-eo", "pipefail"] if step.get("shell") == "bash" else ["--noprofile", "--norc", "-e"]
        step_env = env | {k: substitute(v, context) for k, v in (step.get("env") or {}).items()} | {"GITHUB_OUTPUT": str(output)}
        done = subprocess.run(["bash", *flags, str(script)], cwd=workspace, env=step_env, capture_output=True, text=True, timeout=120)
        if done.returncode and not step.get("continue-on-error"):
            result = "failure"
            print(done.stdout + done.stderr)
        if "id" in step:
            context["steps"][step["id"]] = {"outputs": outputs_file(output), "outcome": "success" if not done.returncode else "failure"}
    return result, {name: substitute(value, context) for name, value in (job.get("outputs") or {}).items()}
