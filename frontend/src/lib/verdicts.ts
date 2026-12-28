// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import type { QueryClient } from "@tanstack/react-query";

/** Every view whose numbers follow conversation verdicts: agent stats (header, list, agent tabs), monitor, overview,
 * conversation lists, the loop, alerts, the insights map and metric stats. */
const VERDICT_KEYS = [["agents"], ["monitor"], ["overview"], ["calls"], ["loop"], ["alerts"], ["insights"], ["metrics"]] as const;

/** Refetch everything that shows verdicts. Call it after a change the server answers by recomputing verdicts:
 * switching a metric on or off (for the project or one agent), "Use shared metrics", "Applies to", the pass rule,
 * restoring a version, deleting a metric. */
export function refreshVerdicts(qc: QueryClient) {
  for (const queryKey of VERDICT_KEYS) qc.invalidateQueries({ queryKey: [...queryKey] });
}
