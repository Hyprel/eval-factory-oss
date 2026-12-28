# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Black-box contract for the UI gates. `node scripts/check-ui.mjs` runs in a throwaway git repo with a tiny frontend/src,
and tests/test_no_dead_inputs.py runs against a throwaway copy of backend/app. Needs node and `pnpm -C frontend install`."""
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/check-ui.mjs"
DEAD_INPUTS = ROOT / "tests/test_no_dead_inputs.py"
BASELINE = "scripts/ui-baseline.json"
UPDATE = "check-ui.mjs --update"
ENV = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "GITHUB_", "UI_")) and k not in ("CI", "APP_DIR")} | {
    "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.test", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.test"}

PADDING = "// padding\n" * 9  # keeps every offending line at two digits, so it cannot be confused with a count


def component(body: str, before: str = "") -> tuple[str, int]:
    """A component returning `body`, and the line number of the first line of `body`."""
    head = f"{PADDING}export function Page({{ apiKey, name, set, save, rows }}: any) {{\n{before}  return (\n    <div>\n"
    return f"{head}{body}\n    </div>\n  );\n}}\n", head.count("\n") + 1


RAW_BUTTON, RAW_LINE = component('      <button type="button">Go</button>')
CLEAN, _ = component('      <Button type="button">Go</Button>')
OLD, _ = component('      <button type="button">One</button>\n      <button type="button">Two</button>\n      <select />')
CONFIRM = f"{PADDING}export function drop() {{\n  return window.confirm(\"Delete?\");\n}}\n"
CONFIRM_LINE = CONFIRM.splitlines().index('  return window.confirm("Delete?");') + 1


def secret(extra: str) -> tuple[str, int]:
    return component(f'      <Input aria-label="API key"{extra} value={{apiKey}} onChange={{set}} />')


SIDE_FORM, SIDE_OPEN = component("""      <div className="grid grid-cols-12 gap-4">
        <div className="col-span-12 lg:col-span-8">
          <Table rows={rows} />
        </div>
        <div className="col-span-12 lg:col-span-4">
          <form onSubmit={save}>
            <Field label="Name">
              <Input value={apiKey} onChange={set} />
            </Field>
            <Button type="submit">Create</Button>
          </form>
        </div>
      </div>""")
SIDE_LINES = range(SIDE_OPEN, SIDE_OPEN + 13)
DIALOG_FORM, _ = component("""      <Table rows={rows} />
      <Dialog>
        <DialogContent>
          <form onSubmit={save}>
            <Field label="Name">
              <Input value={name} onChange={set} />
            </Field>
            <Button type="submit">Create</Button>
          </form>
        </DialogContent>
      </Dialog>""")


class Repo:
    def __init__(self, path: Path):
        assert SCRIPT.is_file(), "scripts/check-ui.mjs does not exist"
        modules = ROOT / "frontend/node_modules"
        assert modules.is_dir(), "frontend/node_modules is missing: run `pnpm -C frontend install --frozen-lockfile`"
        self.dir = path
        shutil.copytree(ROOT / "scripts", path / "scripts", ignore=shutil.ignore_patterns("ui-baseline.json", "__pycache__"))
        (path / "frontend/src").mkdir(parents=True)
        for f in (ROOT / "frontend").glob("*.json"):
            shutil.copy2(f, path / "frontend" / f.name)
        (path / "frontend/node_modules").symlink_to(modules)
        (path / ".gitignore").write_text("node_modules\n")
        # the component library itself may use raw elements
        self.write("components/ui/button.tsx", "export const Button = (p: any) => <button {...p} />;\n")
        self.git("init", "-q", "-b", "main")

    def git(self, *args: str) -> None:
        subprocess.run(["git", *args], cwd=self.dir, env=ENV, check=True, capture_output=True, timeout=30)

    def write(self, name: str, code: str) -> None:
        f = self.dir / "frontend/src" / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(code)

    def commit(self) -> None:
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", "c")

    def publish(self) -> None:
        """Commit, make this commit origin/main, and carry on on a branch."""
        self.commit()
        self.git("update-ref", "refs/remotes/origin/main", "HEAD")
        self.git("checkout", "-q", "-B", "work")

    def check(self, *args: str, ci: bool = False) -> tuple[int, str]:
        p = subprocess.run(["node", "scripts/check-ui.mjs", *args], cwd=self.dir, env=ENV | ({"CI": "1"} if ci else {}),
                           capture_output=True, text=True, timeout=60)
        return p.returncode, p.stdout + p.stderr

    def new_baseline(self) -> None:
        """The baseline that matches the tree as it is now."""
        (self.dir / BASELINE).unlink(missing_ok=True)
        out = self.check("--update")[1]
        if not (self.dir / BASELINE).exists():
            out += self.check("--init")[1]
        assert (self.dir / BASELINE).exists(), f"no way to write the first baseline:\n{out}"

    def passes(self, ci: bool = False) -> None:
        code, out = self.check(ci=ci)
        assert code == 0, out


@pytest.fixture
def repo(tmp_path: Path) -> Repo:
    """One old violation-carrying file, its baseline, all on origin/main; the test works on a branch."""
    r = Repo(tmp_path / "repo")
    r.write("pages/Old.tsx", OLD)
    r.new_baseline()
    r.publish()
    return r


def assert_named(out: str, file: str, lines: range | int, rule: str, fix: str) -> None:
    wanted = [lines] if isinstance(lines, int) else list(lines)
    hits = [row for row in out.splitlines() if file in row and rule in row]
    assert hits, f"no line names both {file} and {rule}:\n{out}"
    assert any(re.search(rf"\b{n}\b", row.split(file, 1)[1]) for row in hits for n in wanted), f"line not named:\n{out}"
    assert re.search(fix, out, re.I), f"no fix given ({fix}):\n{out}"




def at(code: str, needle: str) -> int:
    """The line number (from 1) of the first line of `code` that holds `needle`."""
    return next(i for i, row in enumerate(code.splitlines(), 1) if needle in row)


def para(attrs: str, before: str = "") -> tuple[str, int]:
    """A component with one paragraph carrying `attrs`, and the line of that paragraph."""
    return component(f"      <p {attrs}>x</p>", before)


def on(c: tuple[str, int], needle: str) -> tuple[str, int]:
    """The same code, with the line of `needle` as the line that must be named."""
    return c[0], at(c[0], needle)


def across(c: tuple[str, int], first: str, last: str) -> tuple[str, range]:
    """The same code, where any line from that of `first` to that of `last` may be the one named."""
    return c[0], range(at(c[0], first), at(c[0], last) + 1)


def font_class(classes: str) -> tuple[str, int]:
    return para(f'className="{classes}"')


STYLES_TS = f'{PADDING}export const heading = "font-serif text-lg";\n'
# every way a developer might write a font that is not one of the three: (file, code, line or lines)
FONT_BAD = {
    "serif": (None, *font_class("font-serif")),
    "serif-among-others": (None, *font_class("p-2 text-sm font-serif text-ink")),
    "serif-after-a-prefix": (None, *font_class("text-sm lg:font-serif")),
    "serif-after-two-prefixes": (None, *font_class("md:hover:font-serif")),
    "serif-dark-variant": (None, *font_class("dark:font-serif")),
    "serif-important": (None, *font_class("!font-serif")),
    "serif-important-after-a-prefix": (None, *font_class("lg:!font-serif")),
    "serif-in-an-arbitrary-variant": (None, *font_class("[&>span]:font-serif")),
    "serif-in-a-cn-call": (None, *para('className={cn("p-2", loud && "font-serif")}')),
    "serif-in-a-template": (None, *para("className={`p-2 ${name} font-serif`}")),
    "serif-in-a-concatenation": (None, *para('className={"p-2 " + "font-serif"}')),
    "serif-in-a-constant": (None, *on(para("className={heading}", '  const heading = "font-serif text-lg";\n'), "const heading")),
    "serif-in-a-variant-table": (None, *on(para("className={styles[name]}", '  const styles: any = { plain: "font-sans", quote: "font-serif" };\n'), "const styles")),
    "serif-on-the-second-line-of-a-class": (None, *across(component('      <p\n        className="p-2\n          font-serif"\n      >x</p>'), "className=", "font-serif")),
    "serif-in-a-ts-file": ("lib/styles.ts", *on((STYLES_TS, 0), "font-serif")),
    "arbitrary-family": (None, *font_class("font-['Georgia']")),
    "arbitrary-family-without-quotes": (None, *font_class("font-[Georgia]")),
    "arbitrary-family-with-underscores": (None, *font_class("font-['Times_New_Roman']")),
    "arbitrary-family-in-double-quotes": (None, *para("""className={'font-["Times_New_Roman"]'}""")),
    "arbitrary-family-after-a-prefix": (None, *font_class("lg:font-['Georgia']")),
    "arbitrary-family-as-a-type": (None, *font_class("font-[family-name:Georgia]")),
    "arbitrary-family-as-a-property": (None, *font_class("[font-family:Georgia]")),
    "arbitrary-family-from-a-variable": (None, *font_class("font-(--font-serif)")),
    "arbitrary-family-from-a-typed-variable": (None, *font_class("font-(family-name:--font-news)")),
    "inline-family": (None, *para('style={{ fontFamily: "Georgia" }}')),
    "inline-family-single-quotes": (None, *para("style={{ fontFamily: 'Comic Sans MS' }}")),
    "inline-family-stack": (None, *para('style={{ fontFamily: "Georgia, serif" }}')),
    "inline-family-serif-variable": (None, *para('style={{ fontFamily: "var(--font-serif)" }}')),
    "inline-family-allowed-one-then-a-fallback": (None, *para('style={{ fontFamily: "var(--font-sans), serif" }}')),
    "inline-family-inherit": (None, *para('style={{ fontFamily: "inherit" }}')),
    "inline-family-template": (None, *para("style={{ fontFamily: `Georgia` }}")),
    "inline-family-beside-other-styles": (None, *para('style={{ color: "red", fontFamily: "Georgia", fontSize: 12 }}')),
    "inline-family-after-a-spread": (None, *para('style={{ ...rows, fontFamily: "Georgia" }}')),
    "inline-family-on-its-own-line": (None, *across(component('      <p\n        style={{\n          fontFamily:\n            "Georgia",\n        }}\n      >x</p>'), "fontFamily", '"Georgia"')),
    "inline-family-in-a-style-constant": (None, *on(para("style={look}", '  const look = { fontFamily: "Georgia, serif" };\n'), "const look")),
    "inline-family-as-const": (None, *para('style={{ fontFamily: "Georgia" } as const}')),
    "svg-text-family": (None, *component('      <svg><text fontFamily="Georgia">x</text></svg>')),
}
FONT_FIX = r"font-(sans|display|mono)|--font-(sans|display|mono)"

BAD = {
    "raw-button": (RAW_BUTTON, RAW_LINE, "raw-element", r"components/ui|shadcn"),
    "window-confirm": (CONFIRM, CONFIRM_LINE, "native-confirm", r"Dialog"),
    "clear-text-secret": (*secret(""), "bare-secret", r"password"),
    "side-form": (SIDE_FORM, SIDE_LINES, "side-form", r"Dialog|Sheet"),
}
GOOD = {
    "kit-button": CLEAN,
    "password-secret": secret(' type="password"')[0],
    "dialog-form": DIALOG_FORM,
    # text sizes are not checked; of the fonts only font-display, font-sans and font-mono (and their variables) are allowed
    "sizes": component('      <p className="text-[11px] text-[2rem] text-7xl" style={{ fontSize: 9 }}>x</p>\n      <p style={{ fontSize: "1.2rem" }}>y</p>')[0],
    "allowed-fonts": component("""      <h1 className="font-display text-7xl font-bold" style={{ fontFamily: "var(--font-display)", fontSize: 9 }}>x</h1>
      <code className="font-mono" style={{ fontFamily: 'var(--font-mono)' }}>y</code>
      <p className="font-sans" style={{ fontFamily: "var(--font-sans)" }}>z</p>
      <p className="lg:font-display hover:font-mono dark:font-sans !font-sans">w</p>""")[0],
    "weights-and-words": component('      <p className="font-thin font-light font-normal font-medium font-semibold font-bold font-extrabold font-black">serif and sans-serif, font family</p>')[0],
}


def test_the_baseline_tree_passes_locally_and_in_ci(repo: Repo):
    repo.passes()
    repo.passes(ci=True)


@pytest.mark.parametrize("name", BAD)
def test_a_new_violation_fails_and_is_named(repo: Repo, name: str):
    code_, line, rule, fix = BAD[name]
    repo.write("pages/New.tsx", code_)
    repo.commit()
    code, out = repo.check()
    assert code == 1, out
    assert_named(out, "pages/New.tsx", line, rule, fix)


@pytest.mark.parametrize("name", FONT_BAD)
def test_a_new_font_outside_the_three_fails_and_is_named(repo: Repo, name: str):
    file, code_, line = FONT_BAD[name]
    file = file or "pages/New.tsx"
    repo.write(file, code_)
    repo.commit()
    code, out = repo.check()
    assert code == 1, f"{name} got through:\n{out}"
    assert_named(out, file, line, "other-font", FONT_FIX)


@pytest.mark.parametrize("name", GOOD)
def test_the_good_version_passes(repo: Repo, name: str):
    repo.write("pages/New.tsx", GOOD[name])
    repo.commit()
    repo.passes()


def test_one_more_violation_in_a_file_that_has_old_ones_fails(repo: Repo):
    repo.write("pages/Old.tsx", OLD.replace("      <select />", '      <select />\n      <button type="button">Three</button>'))
    code, out = repo.check()
    assert code == 1, out
    assert "pages/Old.tsx" in out and "raw-element" in out, out


def test_update_cannot_make_a_new_violation_acceptable(repo: Repo):
    repo.write("pages/New.tsx", RAW_BUTTON)
    repo.check("--update")
    repo.commit()
    code, out = repo.check(ci=True)
    assert code == 1, out


@pytest.mark.parametrize("fixed", [CLEAN, None], ids=["fixed", "deleted"])
def test_fixing_without_lowering_the_baseline_fails_until_updated(repo: Repo, fixed: str | None):
    if fixed is None:
        (repo.dir / "frontend/src/pages/Old.tsx").unlink()
    else:
        repo.write("pages/Old.tsx", fixed)
    repo.commit()
    code, out = repo.check()
    assert code == 1, out
    assert UPDATE in out, out
    code, out = repo.check("--update")
    assert code == 0, out
    repo.commit()
    repo.passes()
    repo.passes(ci=True)


def test_a_raised_baseline_fails_against_main(repo: Repo):
    repo.write("pages/New.tsx", RAW_BUTTON)
    repo.new_baseline()  # matches the tree, but is higher than main's
    repo.commit()
    code, out = repo.check(ci=True)
    assert code == 1, out
    assert "baseline" in out.lower() and "pages/New.tsx" in out, out


@pytest.mark.parametrize("rule,code_,line", [
    ("native-confirm", CONFIRM, '  return window.confirm("Delete?");'),
    ("raw-element", RAW_BUTTON, '      <button type="button">Go</button>'),
    ("other-font", component('      <p className="font-serif">x</p>')[0], '      <p className="font-serif">x</p>'),
], ids=["js-comment", "jsx-comment", "font-class"])
def test_an_excuse_needs_a_reason_and_the_right_rule(repo: Repo, rule: str, code_: str, line: str):
    def excused(note: str) -> tuple[int, str]:
        comment = f"// {note}" if line.lstrip().startswith("return") else f"{{/* {note} */}}"
        repo.write("pages/New.tsx", code_.replace(line, f"{comment}\n{line}"))
        return repo.check()

    code, out = excused(f"ui-ok({rule}): the browser dialog is wanted here")
    assert code == 0, out
    for note in (f"ui-ok({rule}):", f"ui-ok({rule}):   ", f"ui-ok({rule})", "ui-ok(side-form): wrong rule"):
        code, out = excused(note)
        assert code == 1 and "pages/New.tsx" in out, f"{note!r} excused it:\n{out}"


def test_an_excuse_on_the_same_line_covers_that_line_only(repo: Repo):
    one = '  return window.confirm("Delete?");'
    repo.write("pages/New.tsx", CONFIRM.replace(one, f"{one} // ui-ok(native-confirm): wanted"))
    repo.passes()
    repo.write("pages/New.tsx", CONFIRM.replace(one, f'  // ui-ok(native-confirm): wanted\n  window.confirm("A?");\n  window.alert("B");\n{one}'))
    code, out = repo.check()
    assert code == 1, out


@pytest.mark.parametrize("target", ["pages/Renamed.tsx", "features/deep/Old.tsx"], ids=["renamed", "moved"])
def test_a_moved_file_does_not_count_as_new_violations(repo: Repo, target: str):
    (repo.dir / "frontend/src" / target).parent.mkdir(parents=True, exist_ok=True)
    repo.git("mv", "frontend/src/pages/Old.tsx", f"frontend/src/{target}")
    repo.commit()
    code, out = repo.check()
    assert code == 0 or UPDATE in out, f"the move was reported as new violations:\n{out}"
    code, out = repo.check("--update")
    assert code == 0, out
    repo.commit()
    repo.passes()
    repo.passes(ci=True)


def test_a_moved_file_with_one_more_violation_still_fails(repo: Repo):
    repo.git("mv", "frontend/src/pages/Old.tsx", "frontend/src/pages/Renamed.tsx")
    repo.write("pages/Renamed.tsx", OLD.replace("      <select />", "      <select />\n      <textarea />"))
    repo.commit()
    repo.check("--update")
    repo.commit()
    code, out = repo.check(ci=True)
    assert code == 1 and "pages/Renamed.tsx" in out, out


def test_ci_without_origin_main_fails_and_says_so(tmp_path: Path):
    r = Repo(tmp_path / "repo")
    r.write("pages/Old.tsx", OLD)
    r.new_baseline()
    r.commit()
    r.passes()
    code, out = r.check(ci=True)
    assert code != 0, f"passed with nothing to compare against:\n{out}"
    assert "origin/main" in out, out
    assert "node:internal" not in out and not re.search(r"^\s+at ", out, re.M), f"a stack trace, not a message:\n{out}"


def test_ci_passes_when_main_has_no_baseline_yet(tmp_path: Path):
    r = Repo(tmp_path / "repo")
    r.write("pages/Old.tsx", OLD)
    r.publish()
    r.new_baseline()
    r.commit()
    r.passes(ci=True)


@pytest.mark.alone
def test_it_finishes_on_the_real_repo_in_under_two_seconds():
    assert SCRIPT.is_file(), "scripts/check-ui.mjs does not exist"
    start = time.monotonic()
    p = subprocess.run(["node", str(SCRIPT)], cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=60)
    took = time.monotonic() - start
    assert p.returncode == 0, p.stdout + p.stderr
    assert took < 2, f"took {took:.2f}s"


PROBE = """from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()


class ZzProbeIn(BaseModel):
    zz_probe_flag: str = ""


@router.post("/zz-probe")
def zz_probe(body: ZzProbeIn) -> None:
    {use}
"""


@pytest.mark.parametrize("use,dead", [(None, False), ("print(body.zz_probe_flag)", False), ("return None", True)],
                         ids=["today", "field-read", "field-unread"])
def test_dead_input_gate(tmp_path: Path, use: str | None, dead: bool):
    assert DEAD_INPUTS.is_file(), "tests/test_no_dead_inputs.py does not exist"
    shutil.copytree(ROOT / "backend/app", tmp_path / "backend/app", ignore=shutil.ignore_patterns("__pycache__"))
    (tmp_path / "tests").mkdir()
    shutil.copy2(DEAD_INPUTS, tmp_path / "tests" / DEAD_INPUTS.name)
    if use:
        (tmp_path / "backend/app/routers/zz_probe.py").write_text(PROBE.format(use=use))
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-c", os.devnull, "--rootdir", str(tmp_path), "-p", "no:cacheprovider",
                        f"tests/{DEAD_INPUTS.name}"],
                       cwd=tmp_path, env=ENV | {"PYTHONPATH": str(tmp_path / "backend")}, capture_output=True, text=True, timeout=120)
    out = p.stdout + p.stderr
    if dead:
        assert p.returncode == 1 and "ZzProbeIn.zz_probe_flag" in out, out
    else:
        assert p.returncode == 0, out
