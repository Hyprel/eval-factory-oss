// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// UI ratchet: how many times each file breaks each rule is committed in scripts/ui-baseline.json, and it can only go down.
//   node scripts/check-ui.mjs            fail on a new violation, or on a baseline that is higher than the code
//   node scripts/check-ui.mjs --update   rewrite the baseline from the code (after fixing some, or after a rebase)
// A rule broken on purpose: `// ui-ok(raw-element): native file picker` on the line or the line above. A reason is required.
// Parsed with Vite's own parser, since TypeScript 7 ships no stable compiler API.
import { execFileSync } from "node:child_process";
import { existsSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const REPO = process.env.UI_ROOT ?? fileURLToPath(new URL("..", import.meta.url));
const BASELINE = "scripts/ui-baseline.json";
const vite = createRequire(join(process.env.UI_PARSER_ROOT ?? REPO, "frontend/package.json")).resolve("vite");
const { parseSync } = await import(pathToFileURL(vite));

export const RULES = {
  "raw-element": "raw form element: use the shadcn component in components/ui",
  "legacy-kit": "import from the old kit: use @/components/ui/<name> (button, input, textarea, select, card, tabs)",
  "off-theme-colour": "colour family with no theme token, so it ignores night and paper: use a token from DESIGN.md",
  "other-font": "another font: use font-display (Space Grotesk), the body font (Inter) or font-mono (JetBrains Mono)",
  "side-form": "permanent form beside a table: open it in a Dialog or Sheet from a button",
  "stacked-code": "code blocks stacked: one block at a time, the others behind Tabs",
  "bare-secret": "secret typed in clear text: type=password, one labelled field per secret",
  "json-field": "hand-typed JSON: give each key its own labelled field",
  "native-confirm": "window.confirm, alert or prompt: use the Dialog component",
};
const RAW = new Set(["button", "input", "select", "textarea", "dialog"]);
const OLD_KIT = new Set(["Button", "Input", "Textarea", "Select", "Card", "Tabs"]);
const OFF = "blue|green|yellow|slate|gray|neutral|stone|orange|purple|violet|indigo|teal|cyan|rose|pink|lime|fuchsia";
const OFF_CLASS = new RegExp(`(?<![\\w-])(?:bg|text|border|ring|fill|stroke|decoration)-(?:${OFF})-\\d{2,3}`, "g");

const OTHER_FONT = /(?<![\w-])font-(?:serif\b|\[(?!\d+\])|\((?!(?:family-name:)?--font-(?:sans|display|mono)\)|weight:))|\[font-family:/g;
const OWN_FONT = /^\{?["'`]var\(--font-(sans|display|mono)\)["'`]\}?$/;

const SECRET = /secret|password|api.?key|authorization|bearer|dsn/i;
const TOKEN = /(?<![a-z])token(?![a-z])/i; // "Max tokens" is a count, "Access token" is a secret
const CAMEL_TOKEN = /[a-z]Token(?![a-z])/;

const tagName = (n) => (n?.type === "JSXIdentifier" ? n.name : n?.type === "JSXMemberExpression" ? `${tagName(n.object)}.${tagName(n.property)}` : "");
function walk(n, fn, anc = []) {
  if (Array.isArray(n)) return n.forEach((c) => walk(c, fn, anc));
  if (!n || typeof n !== "object") return;
  if (n.type) { fn(n, anc); anc = [...anc, n]; }
  for (const v of Object.values(n)) if (v && typeof v === "object") walk(v, fn, anc);
}

/** `[{ rule, line }]` for one file's source. Files inside components/ui are the library and break nothing. */
export function violations(file, code) {
  if (file.startsWith("frontend/src/components/ui/")) return [];
  const { program, comments, errors } = parseSync(file, code);
  if (errors.length) throw new Error(`${file}: ${errors[0].message}`);
  const lineOf = (o) => code.slice(0, o).split("\n").length;
  const src = (n) => code.slice(n.start, n.end);
  const excused = new Set();
  for (const c of comments) {
    const m = c.value.match(/ui-ok\(([a-z-]+)\):\s*\S/);
    if (!m) continue;
    // a comment alone on its line (or a JSX `{/* */}`) excuses the next line too; one after code excuses only its own line
    const alone = code.slice(code.lastIndexOf("\n", c.start - 1) + 1, c.start).replace(/[{\s]/g, "") === "";
    (alone ? [lineOf(c.start), lineOf(c.end) + 1] : [lineOf(c.start)]).forEach((l) => excused.add(`${m[1]}:${l}`));
  }
  const out = [], pres = new Map();
  const add = (rule, node) => { const line = lineOf(node.start); if (!excused.has(`${rule}:${line}`)) out.push({ rule, line }); };
  walk(program, (n, anc) => {
    // handing the old kit on (`export { Button } from`, `export *`) is the same as using it
    if (n.source && /^(@\/components\/ui|\.{1,2}\/(.*\/)?ui)(\/(legacy|index)(\.tsx?)?)?$/.test(n.source.value)) {
      if (n.type === "ExportAllDeclaration") add("legacy-kit", n);
      if (n.type === "ImportDeclaration" || n.type === "ExportNamedDeclaration")
        for (const s of n.specifiers) if (s.type === "ImportNamespaceSpecifier" || OLD_KIT.has(s.imported?.name ?? s.local?.name)) add("legacy-kit", s);
    }
    if (n.type === "CallExpression" && /^((window|globalThis)\.)?(confirm|alert|prompt)$/.test(src(n.callee))) add("native-confirm", n);
    if (n.type === "CallExpression" && /^(React\.)?createElement$/.test(src(n.callee)) && RAW.has(n.arguments[0]?.value)) add("raw-element", n);
    const text = n.type === "Literal" && typeof n.value === "string" ? n.value : n.type === "TemplateElement" ? n.value.raw : "";
    for (const _ of text.matchAll(OFF_CLASS)) add("off-theme-colour", n);
    for (const _ of text.matchAll(OTHER_FONT)) add("other-font", n);
    const family = n.type === "Property" ? /^["']?fontFamily["']?$/.test(src(n.key)) : n.type === "JSXAttribute" && n.name.name === "fontFamily";
    if (family && !OWN_FONT.test(n.value ? src(n.value) : "")) add("other-font", n);
    if (n.type !== "JSXOpeningElement") return;
    const tag = tagName(n.name), el = anc.at(-1);
    const attr = Object.fromEntries(n.attributes.filter((a) => a.type === "JSXAttribute").map((a) => [a.name.name, a.value ? src(a.value) : "true"]));
    const parents = anc.slice(0, -1).filter((a) => a.type === "JSXElement");
    if (RAW.has(tag)) add("raw-element", n);
    if (tag === "pre" || tag === "CodeBlock") {
      const tabbed = parents.some((a) => /^(Tabs\.?Content|TabsContent|details|CollapsibleContent)$/.test(tagName(a.openingElement.name)));
      const mapped = anc.some((a) => a.type === "CallExpression" && a.callee.property?.name === "map");
      const fn = anc.find((a) => a.type === "FunctionDeclaration");
      if (!tabbed) pres.set(fn, [...(pres.get(fn) ?? []), { n, weight: mapped ? 2 : 1 }]);
    }
    const parent = parents.at(-1);
    if (/(?:lg|xl|2xl):col-span-[345]\b/.test(attr.className ?? "") && parent && /grid-cols-12/.test(src(parent.openingElement))
      && /col-span-[789]\b/.test(src(parent)) && /<(Field|form)\b|<(Add|Create|Edit|New)[A-Z]\w*|<\w+Form\b/.test(src(el))) add("side-form", n);
    if (/^(Input|Textarea|input|textarea)$/.test(tag)) {
      const row = parents.findLast((a) => /^(Row|Field)$/.test(tagName(a.openingElement.name)));
      const head = row ? src(row.openingElement) : "";
      const label = head.match(/label=("[^"]*"|\{[^}]*\})/)?.[0] ?? "";
      const named = [attr.value, attr["aria-label"], attr.id, attr.name, attr.placeholder, label].join(" ");
      const secretive = SECRET.test(named) || TOKEN.test(named) || CAMEL_TOKEN.test(named);
      if (secretive && !/["']password["']/.test(attr.type ?? "") && !/["']number["']/.test(attr.type ?? "")) add("bare-secret", n);
      if (/JSON\.parse/.test(attr.onChange ?? "") || /\bJSON\b/.test(Object.values(attr).join(" ") + head)) add("json-field", n);
    }
  });
  for (const list of pres.values()) if (list.reduce((s, p) => s + p.weight, 0) >= 2) add("stacked-code", list[0].n);
  return out;
}

/** `{ file: { rule: [lines] } }` for every .ts and .tsx under frontend/src. */
export function scan(root) {
  const found = {};
  for (const entry of readdirSync(join(root, "frontend/src"), { recursive: true }).filter((f) => /\.tsx?$/.test(f)).sort()) {
    const file = `frontend/src/${entry}`;
    for (const v of violations(file, readFileSync(join(root, file), "utf8"))) ((found[file] ??= {})[v.rule] ??= []).push(v.line);
  }
  return found;
}
export const counts = (found) => Object.fromEntries(Object.entries(found).map(([f, r]) => [f, Object.fromEntries(Object.entries(r).map(([k, v]) => [k, v.length]))]));
const totals = (base) => Object.values(base).reduce((t, r) => { for (const [k, n] of Object.entries(r)) t[k] = (t[k] ?? 0) + n; return t; }, {});

/**
 * Where `found` (lines per file and rule, or counts) is above `base`: `[{ file, rule, now, allowed }]`.
 * A file that no longer exists (moved or deleted) hands its old count to the new files, so a rename is not a new violation.
 */
export function rose(found, base, exists = () => true) {
  const out = [], credit = {};
  const size = (v) => v?.length ?? v ?? 0;
  for (const [file, rules] of Object.entries(base)) {
    if (!exists(file)) for (const [rule, n] of Object.entries(rules)) credit[rule] = (credit[rule] ?? 0) + n;
  }
  for (const file of Object.keys(found)) {
    for (const rule of Object.keys(found[file])) {
      const now = size(found[file][rule]), was = base[file]?.[rule] ?? 0;
      if (now <= was) continue;
      const moved = Math.min(now - was, credit[rule] ?? 0);
      credit[rule] = (credit[rule] ?? 0) - moved;
      if (now - was > moved) out.push({ file, rule, now, allowed: was + moved });
    }
  }
  return out;
}

/** Per file and rule, what rose above the baseline (`up`) and what fell below it (`down`). */
export function compare(found, base, exists = () => true) {
  const up = rose(found, base, exists).flatMap(({ file, rule, allowed }) =>
    found[file][rule].map((line) => `${file}:${line}: ${rule}: ${RULES[rule]} (allowed in this file: ${allowed})`));
  const down = [];
  for (const file of new Set([...Object.keys(found), ...Object.keys(base)])) {
    for (const rule of new Set([...Object.keys(found[file] ?? {}), ...Object.keys(base[file] ?? {})])) {
      const now = found[file]?.[rule]?.length ?? 0, was = base[file]?.[rule] ?? 0;
      if (now !== was) down.push(`${file}: ${rule} ${was} → ${now}`);
    }
  }
  return { up: up.sort(), down: down.sort() };
}

const format = (b) => "{\n" + Object.entries(b).sort().map(([f, r]) => ` ${JSON.stringify(f)}: ${JSON.stringify(r)}`).join(",\n") + "\n}\n";

const git = (...args) => execFileSync("git", args, { cwd: REPO, stdio: ["ignore", "pipe", "ignore"] }).toString().trim();

/**
 * The baseline the shrink guard compares with, from the environment: UI_BASE_SKIP=1 skips on purpose (a push, a deploy);
 * UI_BASE is the commit to compare with (a pull request's base sha); otherwise the merge base of HEAD and origin/main.
 * `{ skip }`, `{ ref: false }`, `{ ref: true, baseline: null }` (that commit has no baseline file yet) or `{ ref: true, baseline }`.
 */
function onBase() {
  if (process.env.UI_BASE_SKIP) return { skip: true };
  let rev;
  try {
    rev = process.env.UI_BASE || git("merge-base", "HEAD", "origin/main");
    git("rev-parse", "--verify", "-q", `${rev}^{commit}`);
  } catch { return { ref: false }; }
  try { return { ref: true, baseline: JSON.parse(git("show", `${rev}:${BASELINE}`)) }; } catch (e) {
    if (e instanceof SyntaxError) throw e;
    return { ref: true, baseline: null };
  }
}

/** The shrink guard against the base: `{ fail }` stops the run, `{ note }` is one line to print. */
export function guard(base, own, ci, exists = () => true) {
  if (base.skip) return { note: "shrink guard skipped on purpose (UI_BASE_SKIP)" };
  if (!base.ref) {
    return ci ? { fail: "origin/main is missing and UI_BASE is not set, so the shrink guard cannot run. On a pull request set UI_BASE to its base sha and fetch it; on a push set UI_BASE_SKIP=1." }
      : { note: "warning: origin/main is missing, the shrink guard was skipped (git fetch origin main)" };
  }
  if (!base.baseline) return { note: `the base has no ${BASELINE} yet: shrink guard skipped (first run)` };
  const up = rose(own, base.baseline, exists).map((r) => `${r.file}: ${r.rule} ${r.allowed} → ${r.now}`);
  return up.length ? { fail: `${BASELINE} may only grow where the base's baseline allows; these files are above it:\n` + up.join("\n") } : {};
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const found = scan(REPO), path = join(REPO, BASELINE), update = process.argv[2] === "--update";
  const base = existsSync(path) && !update ? JSON.parse(readFileSync(path, "utf8")) : {};
  if (update) {
    writeFileSync(path, format(counts(found)));
  } else {
    const { up, down } = compare(found, base, (f) => existsSync(join(REPO, f)));
    if (up.length) { console.error(up.join("\n") + `\n${up.length} line(s) over the baseline. Fix them, or excuse one line: // ui-ok(<rule>): <reason>`); process.exit(1); }
    if (down.length) { console.error("The baseline is higher than the code. Run: node scripts/check-ui.mjs --update, and commit it.\n" + down.join("\n")); process.exit(1); }
  }
  const { fail, note } = guard(onBase(), counts(found), Boolean(process.env.CI), (f) => existsSync(join(REPO, f)));
  if (fail) { console.error(fail); process.exit(1); }
  if (note) console.error(note);
  console.log("UI ratchet ok", JSON.stringify(totals(counts(found))));
}
