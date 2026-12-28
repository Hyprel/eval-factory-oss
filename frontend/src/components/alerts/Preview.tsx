// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// "Right now this would alert: 18 of 40 failed": what the rule in the form would see, asked as the form changes. Sends nothing.
import { useQuery } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { post } from "../../lib/api";
import { couldNotBeJudged } from "../../lib/evalRules";
import { errorText } from "../../lib/api";
import { ErrorNote } from "../ui";
import { type Health, healthState, STATE } from "./model";
import { RateBar } from "./RateBar";

export interface Draft {
  metric_id: number;
  agent_id: number | null;
  window_hours: number;
  threshold: number;
  min_evaluations: number;
}
type Answer = { health: Health | null; would_fire: boolean };

function sentence(h: Health, fires: boolean, oneAgent: boolean): string {
  const start = fires ? "Right now this would alert" : "Right now this would not alert";
  if (h.state === "off") return `${start}: the metric is switched off${oneAgent ? " or does not run on this agent" : ""}`;
  if (h.state === "insufficient_data")
    return h.applicable ? `${start}: too few results, ${h.applicable.toLocaleString()} of ${h.min_results.toLocaleString()} needed` : `${start}: no results in the window`;
  if (h.state === "cannot_measure") return `${start}: ${couldNotBeJudged(h.unknown, h.applicable)}`;
  return `${start}: ${h.failed.toLocaleString()} of ${(h.passed + h.failed).toLocaleString()} failed`;
}

const DELAY_MS = 400;

export function Preview({ draft }: { draft: Draft | null }) {
  const asked = draft && JSON.stringify(draft);
  const [settled, setSettled] = useState(asked);
  useEffect(() => {
    const t = setTimeout(() => setSettled(asked), DELAY_MS);
    return () => clearTimeout(t);
  }, [asked]);
  const preview = useQuery({
    queryKey: ["alert-preview", settled],
    queryFn: () => post<Answer>("/alerts/preview", JSON.parse(settled as string)),
    enabled: !!settled,
    retry: false,
    gcTime: 0,
  });
  if (!draft) return null;
  // never the sentence for other inputs than the ones on screen
  const answer = settled === asked ? preview.data : undefined;
  const health = answer?.health;
  const state = health ? healthState(health) : null;
  return (
    <div data-testid="alert-preview" data-would-fire={answer ? answer.would_fire : undefined} className="rounded-lg border border-border bg-zinc-50 p-3" aria-live="polite">
      {preview.isError && settled === asked ? (
        <ErrorNote error={`Could not check what would happen now: ${errorText(preview.error)}`} />
      ) : !answer ? (
        <span className="text-[12.5px] text-muted-foreground">Checking what would happen now…</span>
      ) : health && state ? (
        <div className="space-y-2">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[13px] font-medium">{sentence(health, answer.would_fire, draft.agent_id !== null)}</span>
            {state !== "disabled" && <Badge variant={STATE[state].badge}>{STATE[state].word}</Badge>}
          </div>
          <RateBar state={state} rate={health.rate} threshold={health.target} />
        </div>
      ) : (
        // no health in the answer: an informational metric
        <span className="text-[13px] font-medium">This metric has no pass or fail, so it cannot alert.</span>
      )}
    </div>
  );
}
