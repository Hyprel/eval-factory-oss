// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { fmtRate } from "../../lib/evalRules";
import { cn } from "@/lib/utils";
import { type AlertStateName, targetLabel } from "./model";

const BAR: Partial<Record<AlertStateName, string>> = { breached: "bg-red-500", ok: "bg-emerald-500", judge_errors: "bg-amber-500" };

/** The pass rate now, on a line with the threshold marked. "–" and an empty line when there is no rate to judge by. */
export function RateBar({ state, rate, threshold }: { state: AlertStateName; rate: number | null | undefined; threshold: number }) {
  const shown = BAR[state] ? (rate ?? null) : null;
  return (
    <div data-testid="alert-rate" data-pass-rate={shown ?? undefined} data-threshold={threshold}>
      <div className="flex items-baseline justify-between gap-2 whitespace-nowrap">
        <span className={cn("tabular-nums", shown === null ? "text-muted-foreground" : cn("font-display font-semibold", state === "breached" ? "text-red-700" : "text-ink"))}>{fmtRate(shown)}</span>
        <span className="text-[12px] text-muted-foreground">{targetLabel(threshold)}</span>
      </div>
      <div className="relative mt-1.5 h-1.5 rounded-full bg-zinc-200" aria-hidden="true">
        {shown !== null && <span className={cn("absolute inset-y-0 left-0 rounded-full", BAR[state])} style={{ width: `${Math.max(2, shown * 100)}%` }} />}
        <span className="absolute -top-0.5 h-2.5 w-px bg-zinc-900" style={{ left: `${threshold * 100}%` }} />
      </div>
    </div>
  );
}
