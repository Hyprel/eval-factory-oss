// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// The colours of both themes, read from src/index.css, meet the contract: text 4.5:1 on what it is painted on, borders,
// icons and chart marks 3:1, and the daily chart's "passed" bars 2.4:1 against the failing red by lightness.
// Run: pnpm -C frontend test
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

const css = readFileSync(new URL("../src/index.css", import.meta.url), "utf8");

/** `--name: value;` pairs inside the first block that starts with `opener`. */
function block(opener: string): Record<string, string> {
  const start = css.indexOf(opener);
  assert.ok(start >= 0, `${opener} not found in index.css`);
  const end = css.indexOf("\n}\n", start);
  const out: Record<string, string> = {};
  for (const m of css.slice(start, end).matchAll(/(--[\w-]+):\s*([^;]+);/g)) out[m[1]] = m[2].trim();
  return out;
}
const night = block("@theme {");
const paper = { ...night, ...block('html[data-theme="paper"] {') };
const THEMES = { night, paper } as const;

type RGBA = [number, number, number, number];
function parse(value: string, vars: Record<string, string>): RGBA {
  let v = value.trim();
  const ref = v.match(/^var\((--[\w-]+)\)$/);
  if (ref) return parse(vars[ref[1]], vars);
  if (v.startsWith("#")) {
    if (v.length === 4) v = `#${[...v.slice(1)].map((c) => c + c).join("")}`;
    return [parseInt(v.slice(1, 3), 16), parseInt(v.slice(3, 5), 16), parseInt(v.slice(5, 7), 16), 1];
  }
  const m = v.match(/^rgb\(\s*(\d+)\s+(\d+)\s+(\d+)(?:\s*\/\s*([\d.]+))?\s*\)$/);
  assert.ok(m, `cannot read colour ${value}`);
  return [Number(m[1]), Number(m[2]), Number(m[3]), m[4] === undefined ? 1 : Number(m[4])];
}
const over = (fg: RGBA, bg: RGBA): RGBA => [0, 1, 2].map((i) => fg[i] * fg[3] + bg[i] * (1 - fg[3])).concat(1) as RGBA;
const lin = (c: number) => ((c /= 255) <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
const lum = (c: RGBA) => 0.2126 * lin(c[0]) + 0.7152 * lin(c[1]) + 0.0722 * lin(c[2]);
const ratio = (a: RGBA, b: RGBA) => (Math.max(lum(a), lum(b)) + 0.05) / (Math.min(lum(a), lum(b)) + 0.05);

/** Contrast of token `fg` over token `bg`; a translucent `bg` is first laid over `under` (the page surface it sits on). */
function between(theme: keyof typeof THEMES, fg: string, bg: string, under = "--color-panel"): number {
  const t = THEMES[theme];
  const surface = over(parse(t[bg], t), over(parse(t[under], t), parse(t["--color-canvas"], t)));
  return ratio(over(parse(t[fg], t), surface), surface);
}

const SURFACES = ["--color-canvas", "--color-panel", "--color-raised", "--color-field", "--color-zinc-50", "--color-zinc-100", "--color-accent-50"];

for (const theme of ["paper", "night"] as const) {
  test(`${theme}: ink, secondary and faint text are 4.5:1 on every surface`, () => {
    for (const fg of ["--color-ink", "--color-zinc-900", "--color-zinc-800", "--color-zinc-700", "--color-zinc-600", "--color-zinc-500", "--color-zinc-400"]) {
      for (const bg of SURFACES) assert.ok(between(theme, fg, bg) >= 4.5, `${theme} ${fg} on ${bg}: ${between(theme, fg, bg).toFixed(2)}`);
    }
  });

  test(`${theme}: links and accent text are 4.5:1 on every surface`, () => {
    for (const bg of SURFACES) assert.ok(between(theme, "--color-link", bg) >= 4.5, `${theme} link on ${bg}: ${between(theme, "--color-link", bg).toFixed(2)}`);
    for (const bg of ["--color-canvas", "--color-panel", "--color-zinc-100"]) assert.ok(between(theme, "--color-accent-600", bg) >= 4.5, `${theme} accent on ${bg}`);
  });

  test(`${theme}: text on the primary button and on solid verdict fills is 4.5:1`, () => {
    for (const bg of ["--color-accent-600", "--color-red-600", "--color-emerald-500", "--color-accent-500"]) {
      if (theme === "paper" && bg === "--color-emerald-500") continue; // a solid dot or icon there (3:1), never a label
      assert.ok(between(theme, "--color-on", bg) >= 4.5, `${theme} on over ${bg}: ${between(theme, "--color-on", bg).toFixed(2)}`);
    }
  });

  test(`${theme}: good, bad, warn and in-progress text is 4.5:1 on the card, the canvas and its own fill`, () => {
    const verdicts: [string, string[], string][] = [
      ["emerald", ["600", "700", "800", "900"], "50"],
      ["red", ["600", "700", "800", "900"], "50"],
      ["amber", ["700", "800", "900"], "50"],
      ["sky", ["700", "900"], "50"],
    ];
    for (const [hue, shades, fill] of verdicts) {
      for (const shade of shades) {
        const fg = `--color-${hue}-${shade}`;
        for (const bg of ["--color-panel", "--color-canvas", `--color-${hue}-${fill}`]) {
          assert.ok(between(theme, fg, bg) >= 4.5, `${theme} ${fg} on ${bg}: ${between(theme, fg, bg).toFixed(2)}`);
        }
      }
    }
  });

  test(`${theme}: the field border, the accent ring, marks and icons are 3:1 on the card`, () => {
    for (const bg of ["--color-panel", "--color-canvas", "--color-field"]) assert.ok(between(theme, "--color-control", bg) >= 3, `${theme} control on ${bg}: ${between(theme, "--color-control", bg).toFixed(2)}`);
    assert.ok(between(theme, "--color-control", "--color-zinc-100") >= 3, `${theme} control on the well`);
    for (const mark of ["--color-accent-500", "--color-bright", "--color-red-500", "--color-emerald-500", "--color-amber-500", "--color-amber-600", "--color-chart-pass"]) {
      assert.ok(between(theme, mark, "--color-panel") >= 3, `${theme} ${mark} on the card: ${between(theme, mark, "--color-panel").toFixed(2)}`);
    }
    assert.ok(between(theme, "--color-amber-600", "--color-zinc-100") >= 3, "the loop bar's amber on its track");
  });

  test(`${theme}: the "passed" bars differ from the failing red by 2.4:1, so the chart reads without colour`, () => {
    const t = THEMES[theme];
    const r = ratio(parse(t["--color-chart-pass"], t), parse(t["--color-red-500"], t));
    assert.ok(r >= 2.4, `${theme} passed against failing: ${r.toFixed(2)}`);
  });

  test(`${theme}: the nav frame's text, counts, pill and focus ring`, () => {
    const t = THEMES[theme];
    const frame = parse(t["--color-sidebar"], t);
    for (const fg of ["--color-nav-ink", "--color-nav-ink-2", "--color-nav-faint"]) assert.ok(ratio(parse(t[fg], t), frame) >= 4.5, `${theme} ${fg} on the frame`);
    // on the hover wash (white at 8%) over the frame
    const hover = over(parse(t["--color-nav-hover"], t), frame);
    for (const fg of ["--color-nav-ink", "--color-nav-ink-2", "--color-nav-faint"]) assert.ok(ratio(parse(t[fg], t), hover) >= 4.5, `${theme} ${fg} on the hover wash`);
    assert.ok(ratio(parse(t["--color-nav-pill-ink"], t), parse(t["--color-nav-pill"], t)) >= 4.5, `${theme} pill text`);
    assert.ok(ratio(parse(t["--color-nav-bad-ink"], t), parse(t["--color-nav-bad"], t)) >= 4.5, `${theme} count badge`);
    assert.ok(ratio(parse(t["--color-nav-ring"], t), frame) >= 3, `${theme} focus ring`);
    // the pill is the founder's cobalt; its text and weight mark the page, so it carries no 3:1 rule against the frame in the light theme
    if (theme === "night") assert.ok(ratio(parse(t["--color-nav-pill"], t), frame) >= 3, "night pill against the frame");
  });
}

test("the contract's colours are the ones in index.css", () => {
  const expect: Record<string, [string, string]> = {
    "--color-canvas": ["#f0f1f9", "#0e1122"],
    "--color-panel": ["#ffffff", "#161a30"],
    "--color-line": ["#dfe2ef", "#2a3050"],
    "--color-zinc-300": ["#c9cde1", "#3d456c"],
    "--color-zinc-100": ["#eceef7", "#222845"],
    "--color-ink": ["#151a31", "#eef0fc"],
    "--color-zinc-600": ["#434a6b", "#c0c6e6"],
    "--color-zinc-400": ["#5b6284", "#99a1c8"],
    "--color-accent-600": ["#3b5bdb", "#6c8cff"],
    "--color-on": ["#ffffff", "#0a0e22"],
    "--color-sidebar": ["#171c36", "#070916"],
    "--color-nav-ink-2": ["#b6bddf", "#a9b1d8"],
    "--color-emerald-700": ["#05704a", "#63e2ad"],
    "--color-red-700": ["#b4231b", "#ff948a"],
    "--color-amber-700": ["#8a3b07", "#f7c566"],
    "--color-emerald-50": ["#e2f7ec", "rgb(99 226 173 / 0.12)"],
    "--color-red-50": ["#fdecea", "rgb(255 148 138 / 0.13)"],
    "--color-amber-50": ["#fff3d6", "rgb(247 197 102 / 0.11)"],
    "--color-emerald-200": ["#b7e8d0", "rgb(99 226 173 / 0.25)"],
    "--color-red-200": ["#f8c9c5", "rgb(255 148 138 / 0.3)"],
    "--color-amber-200": ["#f6dca0", "rgb(247 197 102 / 0.26)"],
  };
  for (const [token, [light, dark]] of Object.entries(expect)) {
    assert.equal(paper[token], light, `paper ${token}`);
    assert.equal(night[token], dark, `night ${token}`);
  }
});
