// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// The pass-rate line draws nothing nobody measured: it passes through every measured day, stays between the two days it
// joins, and breaks where a day has no rate. Run: pnpm -C frontend test
import assert from "node:assert/strict";
import { test } from "node:test";
import { areaPath, linePath, monotoneSegments, splitRuns, type Point, type Segment } from "../src/lib/smooth.ts";

const bezier = (s: Segment, t: number): Point => {
  const u = 1 - t;
  const f = (a: number, b: number, c: number, d: number) => u * u * u * a + 3 * u * u * t * b + 3 * u * t * t * c + t * t * t * d;
  return { x: f(s.from.x, s.c1.x, s.c2.x, s.to.x), y: f(s.from.y, s.c1.y, s.c2.y, s.to.y) };
};

// a 30-day series with jumps: 100% next to 0%, flat stretches, and turns
const RATES = [0.95, 1, 0, 1, 1, 0.9, 0.9, 0.4, 0.45, 0.2, 0.6, 1, 0, 0, 0.5, 0.52, 0.51, 1, 0.1, 0.1];
const pts = (v: number[]): Point[] => v.map((r, i) => ({ x: 40 + i * 30, y: 100 * (1 - r) }));

test("the curve passes through every measured day", () => {
  const segs = monotoneSegments(pts(RATES));
  assert.equal(segs.length, RATES.length - 1);
  segs.forEach((s, i) => {
    assert.deepEqual(s.from, pts(RATES)[i]);
    assert.deepEqual(s.to, pts(RATES)[i + 1]);
    assert.deepEqual(bezier(s, 0), s.from);
    assert.deepEqual(bezier(s, 1), s.to);
  });
});

test("between two days the curve stays between their two values, so a 100% day beside a 0% day never overshoots", () => {
  for (const s of monotoneSegments(pts(RATES))) {
    const lo = Math.min(s.from.y, s.to.y);
    const hi = Math.max(s.from.y, s.to.y);
    for (let k = 0; k <= 200; k++) {
      const { y } = bezier(s, k / 200);
      assert.ok(y >= lo - 1e-9 && y <= hi + 1e-9, `y ${y} outside [${lo}, ${hi}]`);
    }
  }
});

test("the curve never leaves 0% to 100% when the days do not", () => {
  const yTop = 0; // 100%
  const yBottom = 100; // 0%
  for (const s of monotoneSegments(pts(RATES))) {
    for (let k = 0; k <= 200; k++) {
      const { y } = bezier(s, k / 200);
      assert.ok(y >= yTop - 1e-9 && y <= yBottom + 1e-9);
    }
  }
});

test("a turn, a flat stretch and an extreme day are not rounded past their value", () => {
  const segs = monotoneSegments(pts([0.2, 0.9, 0.2])); // a peak at the middle day: nothing above 0.9
  for (const s of segs) for (let k = 0; k <= 100; k++) assert.ok(bezier(s, k / 100).y >= 100 * (1 - 0.9) - 1e-9);
  const flat = monotoneSegments(pts([0.5, 0.5, 0.5, 0.8]))[0];
  for (let k = 0; k <= 100; k++) assert.ok(Math.abs(bezier(flat, k / 100).y - 50) < 1e-9);
});

test("two days make one segment, fewer make none", () => {
  assert.equal(monotoneSegments(pts([0.3, 0.7])).length, 1);
  assert.equal(monotoneSegments(pts([0.3])).length, 0);
  assert.equal(monotoneSegments([]).length, 0);
});

test("the line breaks at a day with no rate, and a day alone between gaps is a dot", () => {
  const values = [0.8, 0.9, null, 0.7, null, undefined, 0.6, 0.5, 0.4, null, 1];
  const { lines, dots } = splitRuns(values, (i) => 40 + i * 30, (v) => 100 * (1 - v));
  assert.equal(lines.length, 2, "two runs of two or more days");
  assert.deepEqual(lines[0].map((s) => [s.from.x, s.to.x]), [[40, 70]]);
  assert.deepEqual(lines[1].map((s) => [s.from.x, s.to.x]), [[220, 250], [250, 280]]);
  assert.deepEqual(dots, [3, 10]);
  for (const run of lines) for (const s of run) for (let k = 0; k <= 50; k++) {
    const x = bezier(s, k / 50).x;
    assert.ok(![100, 130, 160, 190].some((gap) => Math.abs(x - gap) < 1e-9), "nothing is drawn on a gap day");
  }
  const none = splitRuns([null, null], (i) => i, (v) => v);
  assert.deepEqual([none.lines.length, none.dots.length], [0, 0]);
});

test("a path is one M followed by a C per segment; the area closes down to the baseline", () => {
  const segs = monotoneSegments(pts([0.2, 0.9, 0.5]));
  const d = linePath(segs);
  assert.match(d, /^M[\d.]+ [\d.]+( C[\d. ]+){2}$/);
  const area = areaPath(segs, 120);
  assert.ok(area.startsWith(d));
  assert.match(area, / L100.00 120.00 L40.00 120.00 Z$/);
  assert.equal(linePath([]), "");
});
