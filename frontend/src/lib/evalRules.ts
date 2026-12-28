// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// The rules Overview and Online evals share: a metric's state (the server's health), the rule for the
// pass rate of a project, agent or day, one way to write a pass rate and its caption, and links taken verbatim from the API so a list opens exactly what a number counts.
import type { ApiLink, Monitor, MonitorMetric, MonitorTotals } from "./types";

/** Fewer passed + failed than this and a rate is "too few to judge": grey, no colour, not ranked. The server sends it
 * as `rules.min_scored`; this is only the fallback for an older server. */
export const MIN_SCORED = 10;
/** The overall pass rate's target, and a metric's when no alert sets one (`rules.default_target`). */
export const DEFAULT_TARGET = 0.9;

export const rulesOf = (m: Monitor | undefined) => ({
  minScored: m?.rules?.min_scored ?? MIN_SCORED,
  target: m?.rules?.default_target ?? DEFAULT_TARGET,
});

/** good: sure to meet the target; bad: sure to miss it; unknown: judge errors could decide it; too_few: not enough results, or none that a rate is given for. */
export type RateState = "good" | "bad" | "unknown" | "too_few";

/**
 * The colour rule for the pass rate of a whole project, agent or day, which has no `health` in the API. Results the judge could not score are neither pass nor fail,
 * so they count toward "enough results" but not toward the rate: green only when even all of them failing leaves the
 * rate at the target (`low`), red only when even all of them passing leaves it below (`high`). Without errors, low and
 * high are the pass rate itself. A missing bound (older server, or an agent row) is worked out from the counts.
 */
export function rateState(r: { passed: number; failed: number; unknown: number; rate: number | null | undefined; low?: number | null; high?: number | null; target: number; minScored: number }): RateState {
  // no rate although there are results: the server withholds it while no metric decides, so there is nothing to colour
  if (r.rate === null && r.passed + r.failed > 0) return "too_few";
  if (r.passed + r.failed + r.unknown < r.minScored) return "too_few";
  // worked out as the server does: 4 places, never 1 while something failed or errored, never 0 while something passed
  const to4 = (num: number, other: number) => {
    const x = Math.round((num / (num + other)) * 10000) / 10000;
    return other && x >= 1 ? 0.9999 : num && x <= 0 ? 0.0001 : x;
  };
  const low = r.low ?? (r.unknown ? to4(r.passed, r.failed + r.unknown) : r.rate);
  const high = r.high ?? (r.unknown ? to4(r.passed + r.unknown, r.failed) : r.rate);
  if (low === null || low === undefined || high === null || high === undefined) return "unknown";
  if (low >= r.target) return "good";
  if (high < r.target) return "bad";
  return "unknown";
}

/** "990 of 1,000 could not be judged": what happened, in counts, never a range. */
export const couldNotBeJudged = (unknown: number, total: number) => `${unknown.toLocaleString()} of ${total.toLocaleString()} could not be judged`;

/**
 * The overall pass rate's verdict, the same on both pages' Pass rate tile. `unknown`: judge errors could change the
 * answer, so the tile stays plain ink with a warning and says how many could not be judged (`unjudged` of `total`).
 */
export function overallVerdict(t: MonitorTotals, rules: { minScored: number; target: number }) {
  const goal = t.target ?? rules.target;
  const unjudged = t.incomplete ?? 0;
  const state = rateState({ passed: t.passed ?? t.scored - t.failed, failed: t.failed, unknown: unjudged, rate: t.pass_rate, low: t.rate_low, high: t.rate_high, target: goal, minScored: rules.minScored });
  return {
    state,
    judged: state === "good" || state === "bad",
    goal,
    below: state === "bad",
    unknown: state === "unknown",
    unjudged,
    total: t.scored + unjudged,
    tone: state === "good" ? ("good" as const) : state === "bad" ? ("bad" as const) : undefined,
  };
}

const HEALTH_STATE = { passing: "good", failing: "bad", cannot_measure: "unknown", insufficient_data: "too_few" } as const;

/** A metric's state, from the server's health. "none": nothing to colour (no pass rule, informational, or switched off). */
export function metricState(m: MonitorMetric): RateState | "none" {
  if (m.has_rule === false || !m.health || m.health.state === "off") return "none";
  return HEALTH_STATE[m.health.state];
}

/**
 * Say how old the newest conversation is once it is older than this many days, and offer the LONGER_DAYS view past
 * OFFER_LONGER (older data may sit outside a shorter period), but only while that conversation is inside it.
 */
export const STALE_AFTER_DAYS = 2;
export const OFFER_LONGER_AFTER_DAYS = 7;
export const LONGER_DAYS = 90;
const DAY_MS = 86_400_000;

/**
 * Data freshness (both pages): "Latest conversation 8 Dec, 13 days ago" in the project's time zone, or null while the
 * newest production conversation is recent (or there is none). `offerLonger`: old enough to offer the 90-day view, and
 * still inside it: a conversation older than 90 days would leave that view empty too (CR-3). The 90 days are today plus
 * the 89 dates before it in the project's time zone, as the API counts them (backend/app/windows.py).
 */
export function freshness(latest: string | null | undefined, tz: string | null | undefined, now: Date = new Date()): { text: string; offerLonger: boolean } | null {
  if (!latest) return null;
  const at = new Date(latest);
  const age = now.getTime() - at.getTime();
  if (Number.isNaN(age) || age <= STALE_AFTER_DAYS * DAY_MS) return null;
  // whole days between the two dates where the project is, so "13 days ago" matches the date shown
  const days = Math.round((Date.parse(dateIn(tz, now)) - Date.parse(dateIn(tz, at))) / DAY_MS);
  let day: string;
  try {
    const sameYear = dateIn(tz, now).slice(0, 4) === dateIn(tz, at).slice(0, 4);
    day = new Intl.DateTimeFormat("en-GB", { timeZone: tz || "UTC", day: "numeric", month: "short", ...(sameYear ? {} : { year: "numeric" }) }).format(at);
  } catch {
    day = at.toISOString().slice(0, 10);
  }
  return { text: `Latest conversation ${day}, ${days === 1 ? "1 day" : `${days} days`} ago`, offerLonger: age > OFFER_LONGER_AFTER_DAYS * DAY_MS && days < LONGER_DAYS };
}

/** passed + failed: what a metric's rate rests on. */
export const scoredOfMetric = (m: MonitorMetric) => m.scored ?? m.passed + m.failed;

/** The metric's target: the API's (strictest enabled alert in scope, else the default). */
export const targetFor = (m: MonitorMetric, fallback = DEFAULT_TARGET) => m.target ?? m.threshold ?? fallback;

export const tooFew = (m: MonitorMetric) => metricState(m) === "too_few";

/**
 * A pass rate as a percentage that never reads as perfect while anything failed, or as zero while anything passed:
 * whole percent in the middle, one decimal near the ends (2 failures in 571 is "99.6%", not "100%").
 */
export function fmtRate(rate: number | null | undefined): string {
  if (rate === null || rate === undefined || Number.isNaN(rate)) return "–";
  if (rate >= 1) return "100%";
  if (rate <= 0) return "0%";
  const p = rate * 100;
  if (p >= 99) return `${Math.min(99.9, Math.floor(p * 10) / 10).toFixed(1)}%`;
  if (p < 1) return `${Math.max(0.1, Math.ceil(p * 10) / 10).toFixed(1)}%`;
  return `${Math.min(99, Math.max(1, Math.round(p)))}%`;
}

/** The caption under every pass rate, on both pages: "5 of 571 failed". */
export function failedCaption(failed: number, scored: number): string {
  if (!scored) return "nothing scored";
  if (!failed) return `none of ${scored.toLocaleString()} failed`;
  return `${failed.toLocaleString()} of ${scored.toLocaleString()} failed`;
}

/** An API link as a router URL, query passed through unchanged. */
export function linkTo(link: ApiLink | null | undefined): string | undefined {
  if (!link) return undefined;
  const qs = new URLSearchParams(link.query).toString();
  return qs ? `${link.path}?${qs}` : link.path;
}

/** "+3 pts" / "−2 pts" / "±0 pts" between two rates, or null when either is missing. */
export function pointsDelta(now: number | null | undefined, before: number | null | undefined): number | null {
  if (now === null || now === undefined || before === null || before === undefined) return null;
  return Math.round((now - before) * 100);
}
export const fmtPoints = (d: number) => `${d > 0 ? "+" : d < 0 ? "−" : "±"}${Math.abs(d)} pts`;

/** "1 day", "30 days": a period's length for labels. */
export const daysLabel = (days: number | string) => (Number(days) === 1 ? "1 day" : `${days} days`);

/** What a period's change is measured against: "previous day" for one day, else "previous 30 days" (CR-4). */
export const previousPeriod = (days: number | string) => (Number(days) === 1 ? "previous day" : `previous ${days} days`);

/** A short name for the project's time zone: "IST" for India, else the IANA name. */
export function tzLabel(tz: string | null | undefined): string {
  if (!tz) return "UTC";
  if (tz === "Asia/Kolkata" || tz === "Asia/Calcutta") return "IST";
  try {
    const part = new Intl.DateTimeFormat("en-US", { timeZone: tz, timeZoneName: "short" }).formatToParts(new Date()).find((x) => x.type === "timeZoneName");
    if (part && !/^GMT[+-]/.test(part.value)) return part.value;
  } catch {
    /* an unknown name: show it as it is */
  }
  return tz;
}

/**
 * Names that two metrics share, so a row can add the slug to tell them apart. Display only: nothing stops
 * two metrics having the same name.
 */
export function duplicateNames(metrics: { name: string; metric_id: number | null }[]): Set<string> {
  const ids = new Map<string, Set<number | null>>();
  for (const m of metrics) ids.set(m.name, (ids.get(m.name) ?? new Set()).add(m.metric_id));
  return new Set([...ids].filter(([, s]) => s.size > 1).map(([n]) => n));
}

/** Rows as CSV text (RFC 4180 quoting), for a download made in the browser. A text cell that a spreadsheet would read
 * as a formula (starting with = + - @, a tab or a carriage return: metric names, labels and slugs are user data) gets a
 * leading ' and is quoted, so it opens as text. Numbers are written as they are. */
export function toCsv(rows: (string | number | null | undefined)[][]): string {
  const cell = (v: string | number | null | undefined) => {
    if (v === null || v === undefined) return "";
    if (typeof v === "number") return String(v);
    const formula = /^[=+\-@\t\r]/.test(v);
    const s = formula ? `'${v}` : v;
    return formula || /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  return rows.map((r) => r.map(cell).join(",")).join("\r\n");
}

/** Today's date (YYYY-MM-DD) in time zone `tz` (the project's), not UTC; falls back to UTC for an unknown zone. */
export function dateIn(tz: string | null | undefined, now: Date = new Date()): string {
  try {
    return new Intl.DateTimeFormat("en-CA", { timeZone: tz || "UTC", year: "numeric", month: "2-digit", day: "2-digit" }).format(now);
  } catch {
    return now.toISOString().slice(0, 10);
  }
}

export function downloadText(filename: string, text: string, type = "text/csv;charset=utf-8"): void {
  const url = URL.createObjectURL(new Blob(["﻿", text], { type }));
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
