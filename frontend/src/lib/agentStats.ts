// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import type { Agent } from "./types";

export const RECENT_DAYS = 30;

/** Pass rate over the last 30 days, falling back to all time when the server is older. */
export function recentPassRate(a: Agent): number | null {
  if (a.recent_count !== undefined) return a.recent_pass_rate ?? null;
  return a.conversation_pass_rate ?? null;
}

export function recentCount(a: Agent): number {
  return a.recent_count ?? a.conversation_count ?? 0;
}

/**
 * One wording for a conversation count and its pass rate, whatever the window: production conversations only
 * (UAT never counts), and a pass rate over the ones with a verdict (not scored yet or incomplete stay out of it).
 */
export function countsCaption(window: string, total: number, scored: number | undefined, rate: number | null): string {
  const conv = `${total.toLocaleString()} production conversation${total === 1 ? "" : "s"}, ${window}`;
  // a verdict and no rate: no metric decides, so the only verdicts are experts' fails
  if (rate === null || rate === undefined) return `${conv}; ${scored ? "no metric decides yet" : "none has a verdict yet"}, so there is no pass rate`;
  const of = scored !== undefined && scored !== total ? ` of the ${scored.toLocaleString()} with a verdict` : "";
  return `${conv}; ${Math.round(rate * 100)}% passed${of}`;
}

/** Colour for a pass share: green from 80%, amber from 50%, red below. */
export function passTone(rate: number | null): string {
  if (rate === null) return "text-zinc-500";
  return rate >= 0.8 ? "text-emerald-700" : rate >= 0.5 ? "text-amber-700" : "text-red-700";
}
