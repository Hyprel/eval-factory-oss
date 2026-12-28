// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// What an alert's state is called on screen. The server's health decides it; nothing is worked out here.
import { couldNotBeJudged } from "../../lib/evalRules";
import { fmtPct } from "../../lib/format";
import type { Alert } from "../../lib/types";

export type Health = NonNullable<Alert["health"]>;
/** `data-status` on `alert-status`. */
export type AlertStateName = "breached" | "ok" | "too_few" | "judge_errors" | "no_data" | "disabled" | "metric_off";

export const STATE: Record<AlertStateName, { word: string; badge: "destructive" | "success" | "warning" | "secondary" }> = {
  breached: { word: "Alerting", badge: "destructive" },
  ok: { word: "OK", badge: "success" },
  too_few: { word: "Too few", badge: "secondary" },
  judge_errors: { word: "Judge errors", badge: "warning" },
  no_data: { word: "No data", badge: "secondary" },
  disabled: { word: "Off", badge: "secondary" },
  metric_off: { word: "Off", badge: "secondary" },
};

/** "No data": no result at all in the window. "Too few": some, under the minimum. */
export function healthState(health: Health | null | undefined): AlertStateName {
  switch (health?.state) {
    case "passing":
      return "ok";
    case "failing":
      return "breached";
    case "cannot_measure":
      return "judge_errors";
    case "off":
      return "disabled";
    default:
      return health?.applicable ? "too_few" : "no_data";
  }
}

/** The one rule for an alert's state, on Alerts, Overview and the sidebar. A breached alert stays breached while its results are too few or unreadable: the server's status comes first. */
export function stateOf(a: Alert): AlertStateName {
  if (!a.enabled) return "disabled";
  if (a.status === "metric_off") return "metric_off";
  if (a.status === "breached") return "breached";
  return healthState(a.health);
}

/** The line that explains a state, when the word and the rate do not: null for OK and for a plain breach. */
export function reasonFor(health: Health | null | undefined): string | null {
  if (!health) return null;
  if (health.state === "cannot_measure") return couldNotBeJudged(health.unknown, health.applicable);
  if (health.state === "insufficient_data") return health.applicable ? `Too few results: ${health.applicable.toLocaleString()} of ${health.min_results.toLocaleString()} needed` : "No results in the window";
  return null;
}

export const targetLabel = (threshold: number) => `alert below ${fmtPct(threshold, Math.round(threshold * 1000) % 10 ? 1 : 0)}`;

export const WINDOWS: { hours: number; label: string }[] = [
  { hours: 1, label: "Last hour" },
  { hours: 6, label: "Last 6 hours" },
  { hours: 24, label: "Last 24 hours" },
  { hours: 72, label: "Last 3 days" },
  { hours: 168, label: "Last 7 days" },
  { hours: 720, label: "Last 30 days" },
];

export function windowLabel(hours: number): string {
  const known = WINDOWS.find((w) => w.hours === hours);
  if (known) return known.label.toLowerCase();
  return hours % 24 === 0 ? `last ${hours / 24} days` : `last ${hours} hours`;
}
