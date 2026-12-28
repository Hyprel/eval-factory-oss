// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import assert from "node:assert/strict";
import { test } from "node:test";
import { execFileSync, spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { compare, guard, scan, violations } from "./check-ui.mjs";

const rules = (body, file = "frontend/src/a.tsx") => violations(file, `export function A() {\n  return (\n    <div>\n${body}\n    </div>\n  );\n}`).map((v) => v.rule);
const imp = (names, from) => violations("frontend/src/a.tsx", `import { ${names} } from "${from}";\nexport const a = 1;`).map((v) => v.rule);

// each rule: [name, bad, good]
const CASES = [
  ["raw-element", "<button />", "<Button />"],
  ["off-theme-colour", '<div className="bg-blue-500" />', '<div className="bg-accent-500" />'],
  ["native-confirm", "{window.confirm('sure?')}", "{window.location.href}"],
  ["bare-secret", '<Field label="API key"><Input value={k} /></Field>', '<Field label="API key"><Input type="password" value={k} /></Field>'],
  ["json-field", "<Textarea onChange={(e) => JSON.parse(e.target.value)} />", "<Textarea onChange={(e) => set(e.target.value)} />"],
  ["stacked-code", "<pre>a</pre><pre>b</pre>", "<pre>a</pre>"],
  [
    "side-form",
    '<div className="grid grid-cols-12"><div className="col-span-8"><table /></div><div className="lg:col-span-4"><AddThingForm /></div></div>',
    '<div className="grid grid-cols-12"><div className="col-span-8"><table /></div><div className="lg:col-span-4"><Summary /></div></div>',
  ],
];
for (const [rule, bad, good] of CASES) {
  test(`${rule}: fails a bad example, passes a good one`, () => {
    assert.ok(rules(bad).includes(rule), `${bad} should break ${rule}`);
    assert.ok(!rules(good).includes(rule), `${good} should not break ${rule}`);
  });
}

test("legacy-kit: old kit imports fail, the shadcn file and other kit parts pass", () => {
  assert.deepEqual(imp("Button", "@/components/ui"), ["legacy-kit"]);
  assert.deepEqual(imp("Button", "@/components/ui/button"), []);
  assert.deepEqual(imp("Page", "@/components/ui"), []);
});

test("the same thing written another way still counts", () => {
  const file = (code) => violations("frontend/src/a.ts", code).map((v) => v.rule);
  assert.deepEqual(imp("Button", "@/components/ui/legacy.tsx"), ["legacy-kit"]);
  assert.deepEqual(file('export { Button } from "../components/ui";'), ["legacy-kit"]);
  assert.deepEqual(file('export * from "@/components/ui/legacy";'), ["legacy-kit"]);
  assert.deepEqual(file('export { Page } from "@/components/ui";'), []);
  assert.deepEqual(rules("{globalThis.confirm('sure?')}"), ["native-confirm"]);
  assert.deepEqual(rules('{createElement("button")}{React.createElement("input")}{createElement("div")}'), ["raw-element", "raw-element"]);
});

test("the library folder is exempt", () => {
  assert.deepEqual(rules("<button />", "frontend/src/components/ui/button.tsx"), []);
});

test("ui-ok excuses one line of that rule, and only with a reason", () => {
  assert.deepEqual(rules("{/* ui-ok(raw-element): native file picker */}\n<input />"), []);
  assert.deepEqual(rules("{/* ui-ok(raw-element): */}\n<input />"), ["raw-element"]);
  assert.deepEqual(rules("{/* ui-ok(side-form): wrong rule */}\n<input />"), ["raw-element"]);
  assert.deepEqual(rules("{/* ui-ok(raw-element): too far */}\n<b />\n<input />"), ["raw-element"]);
});

test("other-font: only the three families of the tokens; text sizes are not enforced", () => {
  assert.deepEqual(rules('<div className="text-[11px] font-mono font-display font-semibold font-[550]" />'), []);
  assert.deepEqual(rules('<div style={{ fontFamily: "var(--font-sans)" }} />'), []);
  assert.deepEqual(rules("<div className=\"font-['Georgia']\" />"), ["other-font"]);
  assert.deepEqual(rules('<div className="lg:font-serif" />'), ["other-font"]);
  assert.deepEqual(rules('<div style={{ fontFamily: "Georgia, serif" }} />'), ["other-font"]);
  assert.deepEqual(rules('<p className="font-(--font-mono) font-(family-name:--font-sans) font-(weight:--w)" />'), []);
  assert.deepEqual(rules('<text fontFamily="var(--font-mono)" />'), []);
  for (const c of ["[font-family:Georgia]", "font-(--font-serif)", "font-(family-name:--font-news)"]) assert.deepEqual(rules(`<p className="${c}" />`), ["other-font"]);
  assert.deepEqual(rules('<text fontFamily="Georgia" />'), ["other-font"]);
});

const found = (lines) => ({ "a.tsx": { "raw-element": lines } });

test("ratchet: existing violations pass, a new one fails with file, line, rule and fix", () => {
  assert.deepEqual(compare(found([3]), { "a.tsx": { "raw-element": 1 } }), { up: [], down: [] });
  const { up } = compare(found([3, 9]), { "a.tsx": { "raw-element": 1 } });
  assert.equal(up.length, 2);
  assert.match(up[1], /^a\.tsx:9: raw-element: raw form element: use the shadcn component/);
});

test("ratchet: a fix without lowering the baseline fails", () => {
  const { up, down } = compare(found([]), { "a.tsx": { "raw-element": 2 } });
  assert.deepEqual(up, []);
  assert.deepEqual(down, ["a.tsx: raw-element 2 → 0"]);
});

test("ratchet: a moved file keeps its old violations, a copy that leaves the original does not", () => {
  const moved = { "b.tsx": { "raw-element": [1, 2] } };
  const base = { "a.tsx": { "raw-element": 2 } };
  assert.deepEqual(compare(moved, base, (f) => f !== "a.tsx").up, []);
  assert.equal(compare(moved, base, () => true).up.length, 2);
  assert.equal(compare({ "b.tsx": { "raw-element": [1, 2, 3] } }, base, (f) => f !== "a.tsx").up.length, 3);
});

const own = { "a.tsx": { "raw-element": 2 } };

test("guard: a missing origin/main fails in CI and only warns locally", () => {
  assert.match(guard({ ref: false }, own, true).fail, /origin\/main is missing/);
  const local = guard({ ref: false }, own, false);
  assert.equal(local.fail, undefined);
  assert.match(local.note, /^warning: origin\/main is missing/);
});

test("guard: a main without a baseline file passes with one line, in CI too", () => {
  for (const ci of [true, false]) {
    const r = guard({ ref: true, baseline: null }, own, ci);
    assert.equal(r.fail, undefined);
    assert.match(r.note, /has no scripts\/ui-baseline\.json yet/);
  }
});

const base = (baseline) => ({ ref: true, baseline });

test("guard: growth fails per file and names the file; equal or lower passes", () => {
  const r = guard(base({ "a.tsx": { "raw-element": 1 } }), own, true);
  assert.match(r.fail, /a\.tsx: raw-element 1 → 2/);
  assert.deepEqual(guard(base({ "a.tsx": { "raw-element": 2 } }), own, true), {});
});

test("guard: fixing an old violation elsewhere does not pay for a new one", () => {
  const before = base({ "old.tsx": { "raw-element": 1 } });
  const now = { "new.tsx": { "raw-element": 1 } };
  assert.match(guard(before, now, true, () => true).fail, /new\.tsx: raw-element 0 → 1/);
});

test("guard: a moved file passes, a moved file with one more fails", () => {
  const before = base({ "old.tsx": { "raw-element": 2 } });
  const gone = (f) => f !== "old.tsx";
  assert.deepEqual(guard(before, { "new.tsx": { "raw-element": 2 } }, true, gone), {});
  assert.match(guard(before, { "new.tsx": { "raw-element": 3 } }, true, gone).fail, /new\.tsx/);
});

test("guard: only an explicit skip passes with no base in CI", () => {
  assert.match(guard({ ref: false }, own, true).fail, /UI_BASE/);
  assert.equal(guard({ skip: true }, own, true).fail, undefined);
});

// the guard against a real git history: a branch cut before main lowered the baseline must still pass
const REPO = fileURLToPath(new URL("..", import.meta.url));
function history() {
  const dir = mkdtempSync(join(tmpdir(), "ui-guard-"));
  const git = (...a) => execFileSync("git", a, { cwd: dir, encoding: "utf8", env: { ...process.env, GIT_CONFIG_GLOBAL: "/dev/null", GIT_AUTHOR_NAME: "t", GIT_AUTHOR_EMAIL: "t@t", GIT_COMMITTER_NAME: "t", GIT_COMMITTER_EMAIL: "t@t" } }).trim();
  const put = (n, buttons) => {
    mkdirSync(join(dir, "frontend/src"), { recursive: true });
    mkdirSync(join(dir, "scripts"), { recursive: true });
    writeFileSync(join(dir, "frontend/src/a.tsx"), `export const A = () => <div>${"<button />".repeat(buttons)}</div>;\n`);
    writeFileSync(join(dir, "scripts/ui-baseline.json"), `{\n "frontend/src/a.tsx": {"raw-element": ${buttons}}\n}\n`);
  };
  git("init", "-q", "-b", "main");
  put("a", 2);
  git("add", "-A"); git("commit", "-q", "-m", "c1");
  const cut = git("rev-parse", "HEAD");
  put("a", 1);
  git("commit", "-q", "-am", "main lowers the baseline");
  git("update-ref", "refs/remotes/origin/main", "HEAD");
  git("checkout", "-q", "-b", "work", cut);
  const run = (env) => spawnSync("node", [join(REPO, "scripts/check-ui.mjs")], {
    env: { ...process.env, CI: "", UI_BASE: "", UI_BASE_SKIP: "", UI_ROOT: dir, UI_PARSER_ROOT: REPO, ...env }, encoding: "utf8" });
  return { run, cut, git, dir };
}

test("guard: compares with the merge base, not the newest origin/main", () => {
  const { run } = history();
  const r = run({ CI: "1" });
  assert.equal(r.status, 0, r.stderr);
});

test("guard: UI_BASE names the commit; with none and no origin/main, CI fails unless skipped on purpose", () => {
  const { run, cut, git } = history();
  assert.equal(run({ CI: "1", UI_BASE: cut }).status, 0);
  git("update-ref", "-d", "refs/remotes/origin/main");
  const bare = run({ CI: "1" });
  assert.equal(bare.status, 1);
  assert.match(bare.stderr, /origin\/main is missing/);
  assert.equal(run({ CI: "1", UI_BASE_SKIP: "1" }).status, 0);
  assert.equal(run({}).status, 0);
});

test("legacy-kit: every way into the old kit", () => {
  for (const from of ["@/components/ui", "@/components/ui/legacy", "@/components/ui/index", "./ui", "./ui/legacy", "../components/ui", "../components/ui/legacy"])
    assert.deepEqual(imp("Button", from), ["legacy-kit"], from);
  assert.deepEqual(violations("frontend/src/a.tsx", 'import * as UI from "@/components/ui";\nexport const a = UI.Button;').map((v) => v.rule), ["legacy-kit"]);
  assert.deepEqual(imp("Button", "@/components/ui/button"), []);
});

test("scan reads .ts files as well as .tsx", () => {
  const dir = mkdtempSync(join(tmpdir(), "ui-scan-"));
  mkdirSync(join(dir, "frontend/src/lib"), { recursive: true });
  writeFileSync(join(dir, "frontend/src/lib/tone.ts"), 'export const tone = "bg-blue-500";\n');
  assert.deepEqual(Object.keys(scan(dir)), ["frontend/src/lib/tone.ts"]);
});

const field = (attrs) => rules(`<Input ${attrs} />`);

test("bare-secret: looks at id, name and placeholder; accepts every password form; ignores a count", () => {
  for (const a of ['id="api-key"', 'name="client_secret"', 'placeholder="Paste your token"', 'name="accessToken"']) assert.deepEqual(field(a), ["bare-secret"], a);
  for (const a of ['name="secret" type="password"', "name=\"secret\" type='password'", 'name="secret" type={"password"}', 'name="secret" type={show ? "text" : "password"}'])
    assert.deepEqual(field(a), [], a);
  assert.deepEqual(field('placeholder="Max tokens" type="number"'), []);
  assert.deepEqual(field('placeholder="Max tokens"'), []);
});

test("ui-ok after code excuses only that line; alone on a line it excuses the next", () => {
  assert.deepEqual(rules("<input /> {/* ui-ok(raw-element): this one */}\n<input />").length, 1);
  assert.deepEqual(rules("{/* ui-ok(raw-element): next line */}\n<input />"), []);
  assert.deepEqual(rules("<input />\n<b>x</b> {/* ui-ok(raw-element): wrong line */}\n<input />").length, 2);
});
