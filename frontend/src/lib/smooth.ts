// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// A smooth line through measured points that never draws a number nobody measured.
//
// The curve is a monotone cubic (Fritsch and Carlson): it passes through every point, and between two neighbours it
// stays between their two values, so it never overshoots 0% or 100% when the points do not. A point with no value
// ends a run: nothing is drawn across the gap, and a run of one point is a dot, not a line.

export interface Point {
  x: number;
  y: number;
}

/** One cubic Bezier from `from` to `to`. */
export interface Segment {
  from: Point;
  c1: Point;
  c2: Point;
  to: Point;
}

/** Cubic segments through consecutive points (x strictly increasing). Fewer than two points: none. */
export function monotoneSegments(points: Point[]): Segment[] {
  const n = points.length;
  if (n < 2) return [];
  const dx: number[] = [];
  const slope: number[] = [];
  for (let i = 0; i < n - 1; i++) {
    dx.push(points[i + 1].x - points[i].x);
    slope.push((points[i + 1].y - points[i].y) / dx[i]);
  }
  // tangent at each point: the mean of the two slopes beside it, or 0 where the line turns or one side is flat
  const m: number[] = new Array(n);
  m[0] = slope[0];
  m[n - 1] = slope[n - 2];
  for (let i = 1; i < n - 1; i++) m[i] = slope[i - 1] * slope[i] <= 0 ? 0 : (slope[i - 1] + slope[i]) / 2;
  // keep each tangent short enough that the curve cannot leave the band between the two points it joins
  for (let i = 0; i < n - 1; i++) {
    if (slope[i] === 0) {
      m[i] = 0;
      m[i + 1] = 0;
      continue;
    }
    const a = m[i] / slope[i];
    const b = m[i + 1] / slope[i];
    const h = Math.hypot(a, b);
    if (h > 3) {
      m[i] = (3 * a * slope[i]) / h;
      m[i + 1] = (3 * b * slope[i]) / h;
    }
  }
  const out: Segment[] = [];
  for (let i = 0; i < n - 1; i++) {
    const [p, q] = [points[i], points[i + 1]];
    const lo = Math.min(p.y, q.y);
    const hi = Math.max(p.y, q.y);
    const clamp = (y: number) => Math.min(hi, Math.max(lo, y));
    out.push({
      from: p,
      c1: { x: p.x + dx[i] / 3, y: clamp(p.y + (m[i] * dx[i]) / 3) },
      c2: { x: q.x - dx[i] / 3, y: clamp(q.y - (m[i + 1] * dx[i]) / 3) },
      to: q,
    });
  }
  return out;
}

const f = (v: number) => v.toFixed(2);

/** The SVG path of a run: `M x y C ...`. */
export function linePath(segments: Segment[]): string {
  if (!segments.length) return "";
  let d = `M${f(segments[0].from.x)} ${f(segments[0].from.y)}`;
  for (const s of segments) d += ` C${f(s.c1.x)} ${f(s.c1.y)} ${f(s.c2.x)} ${f(s.c2.y)} ${f(s.to.x)} ${f(s.to.y)}`;
  return d;
}

/** The same run closed down to `baseline` (a y), for the soft fill under the line. */
export function areaPath(segments: Segment[], baseline: number): string {
  if (!segments.length) return "";
  const first = segments[0].from;
  const last = segments[segments.length - 1].to;
  return `${linePath(segments)} L${f(last.x)} ${f(baseline)} L${f(first.x)} ${f(baseline)} Z`;
}

export interface Runs {
  /** Each run of two or more consecutive measured days, as cubic segments. */
  lines: Segment[][];
  /** A measured day with a gap (or the edge) on both sides: indexes into `values`. */
  dots: number[];
}

/** Split `values` (one per day, null or undefined where nothing was measured) into lines and lone dots. */
export function splitRuns(values: (number | null | undefined)[], x: (i: number) => number, y: (v: number) => number): Runs {
  const lines: Segment[][] = [];
  const dots: number[] = [];
  let run: { i: number; p: Point }[] = [];
  const end = () => {
    if (run.length === 1) dots.push(run[0].i);
    else if (run.length > 1) lines.push(monotoneSegments(run.map((r) => r.p)));
    run = [];
  };
  values.forEach((v, i) => {
    if (v === null || v === undefined || !Number.isFinite(v)) return end();
    run.push({ i, p: { x: x(i), y: y(v) } });
  });
  end();
  return { lines, dots };
}
