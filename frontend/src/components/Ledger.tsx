// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { Check, Minus, X } from "lucide-react";
import type { LedgerStep } from "../lib/types";
import { Pill, cx } from "./ui";

const DONE = new Set(["complete", "passed"]);

export const STATUS_WORD: Record<string, string> = {
  complete: "Done",
  passed: "Passed",
  failed: "Failed",
  in_progress: "In progress",
  pending: "Next",
  blocked: "Waiting",
  skipped: "Not applicable",
};

/** `calm`: the work is still going on, so a failed attempt is amber; red is kept for what needs a person. */
function dotClass(status: string, calm?: boolean): string {
  if (DONE.has(status)) return "bg-emerald-500 text-on";
  if (status === "failed") return calm ? "bg-amber-400 text-on" : "bg-red-500 text-on";
  if (status === "in_progress") return "bg-amber-400 text-on";
  if (status === "pending") return "bg-panel ring-2 ring-inset ring-accent-500";
  return "bg-zinc-200 text-zinc-400";
}

function Dot({ status, size = 16, calm }: { status: string; size?: number; calm?: boolean }) {
  const icon = Math.round(size * 0.62);
  return (
    <span className={cx("grid shrink-0 place-items-center rounded-full", dotClass(status, calm), status === "in_progress" && "dot-pulse")} style={{ width: size, height: size }}>
      {DONE.has(status) ? <Check style={{ width: icon, height: icon }} strokeWidth={3} /> : status === "failed" ? <X style={{ width: icon, height: icon }} strokeWidth={3} /> : status === "blocked" ? <Minus style={{ width: icon, height: icon }} strokeWidth={3} /> : null}
    </span>
  );
}

/** Column width shared by the dots and their header, so every label sits exactly above its dot. */
const COL = "w-11 xl:w-[72px]";

/** One observation's five milestones as a row of dots: green done, amber under way or not passed yet, red only when it
 * needs a person (pass `calm` for everything else), ringed next, grey waiting. */
export function MilestoneDots({ steps, calm, cells }: { steps: LedgerStep[]; calm?: boolean; /** each dot is a table cell, under the column header MilestoneHead gives it */ cells?: boolean }) {
  const word = (s: LedgerStep) => (calm && s.status === "failed" ? "Not passed yet" : (STATUS_WORD[s.status] ?? s.status));
  const joined = (a: LedgerStep, b: LedgerStep) => (DONE.has(a.status) && DONE.has(b.status) ? "bg-emerald-500" : "bg-zinc-200");
  return (
    <ol className="flex shrink-0" role={cells ? "presentation" : undefined} aria-label={cells ? undefined : steps.map((s) => `${s.label}: ${word(s)}`).join(", ")}>
      {steps.map((s, i) => (
        <li key={s.key} role={cells ? "cell" : undefined} aria-label={cells ? `${s.label}: ${word(s)}` : undefined} className={cx("relative grid h-5 place-items-center", COL)} title={`${s.label} · ${word(s)}${s.detail ? ` · ${s.detail}` : ""}`}>
          {i > 0 && <span className={cx("absolute left-0 right-1/2 top-1/2 h-0.5 -translate-y-1/2", joined(steps[i - 1], s))} />}
          {i < steps.length - 1 && <span className={cx("absolute left-1/2 right-0 top-1/2 h-0.5 -translate-y-1/2", joined(s, steps[i + 1]))} />}
          <span className="relative">
            <Dot status={s.status} calm={calm} />
          </span>
        </li>
      ))}
    </ol>
  );
}

/** The header for a list of MilestoneDots: one label per column, centred on the dot below it. */
export function MilestoneHead({ steps, headers }: { steps: Pick<LedgerStep, "key" | "label" | "short">[]; /** the labels are column headers of a table, not decoration */ headers?: boolean }) {
  return (
    <div className="flex shrink-0" role={headers ? "presentation" : undefined} aria-hidden={headers ? undefined : true}>
      {steps.map((s) => (
        <span key={s.key} role={headers ? "columnheader" : undefined} aria-label={headers ? s.label : undefined} className={cx("text-center text-[10.5px] font-medium leading-tight text-zinc-500 xl:text-[11px]", COL)}>
          <span className="xl:hidden">{s.short}</span>
          <span className="hidden xl:inline">{s.label}</span>
        </span>
      ))}
    </div>
  );
}

/** The same five milestones spelled out, for the detail view. */
export function MilestoneRail({ steps, calm }: { steps: LedgerStep[]; calm?: boolean }) {
  return (
    <ol className="grid grid-cols-5 gap-x-2">
      {steps.map((s, i) => (
        <li key={s.key} className="min-w-0">
          <div className="flex items-center gap-1.5">
            <Dot status={s.status} size={18} calm={calm} />
            <span className={cx("h-0.5 flex-1", i < steps.length - 1 && DONE.has(s.status) ? "bg-emerald-500" : "bg-zinc-200", i === steps.length - 1 && "invisible")} />
          </div>
          <div className="mt-1.5 text-[12.5px] font-semibold text-ink">{s.label}</div>
          <div
            className={cx(
              "text-[11.5px] font-medium",
              DONE.has(s.status) ? "text-emerald-700" : s.status === "failed" ? (calm ? "text-amber-700" : "text-red-700") : s.status === "in_progress" ? "text-amber-700" : s.status === "pending" ? "text-link" : "text-zinc-400",
            )}
          >
            {calm && s.status === "failed" ? "Not passed yet" : (STATUS_WORD[s.status] ?? s.status)}
          </div>
          <p className="mt-0.5 line-clamp-3 text-[11.5px] leading-snug text-zinc-500" title={s.detail}>
            {s.detail}
          </p>
        </li>
      ))}
    </ol>
  );
}

const STAGE_LABEL: Record<string, string> = { diagnose: "Root cause", fix: "Fix and replay", uat: "In UAT", release: "Ready to release", verify: "Verifying live", closed: "Confirmed", escalated: "Needs a person" };

export function StageChip({ stage }: { stage?: string }) {
  if (!stage) return null;
  const tone = stage === "escalated" ? "red" : stage === "closed" || stage === "verify" ? "green" : stage === "fix" || stage === "uat" || stage === "release" ? "amber" : "accent";
  return (
    <Pill tone={tone} dot={stage === "verify"} pulse={stage === "verify"}>
      {STAGE_LABEL[stage] ?? stage}
    </Pill>
  );
}
