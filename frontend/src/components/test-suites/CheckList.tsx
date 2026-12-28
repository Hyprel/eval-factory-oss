// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// Why a test result reads as it does, and each of its checks with the failures first. The run page and the
// conversation page show the same.
import type { Check, Result } from "../../lib/testSuites";
import { Pill, ScorePill } from "../ui";

const ORDER = { fail: 0, error: 1, pass: 2, not_applicable: 3 };
const SPEAKER = { customer: "Customer", agent: "Agent", tool: "Tool" };

/** Audio and observational checks never change pass/fail, so they are never worded as a verdict. */
const observes = (c: Check) => c.verdict_role === "observational" || c.kind === "audio";

/** Why an outcome is neither pass nor fail. */
export function whyResult(r: Result): string {
  if (r.status === "no_verdict") return "No check ran: the case had no statement or metric that applies.";
  if (r.status !== "inconclusive") return r.error;
  if (r.error) return r.error;
  return "A check could not be graded, so this is neither a pass nor a fail.";
}

/** `titled={false}`: the caller's own heading already says these are audio observations. */
export function CheckList({ checks, titled = true }: { checks: Check[]; titled?: boolean }) {
  if (!checks.length) return null;
  const deciding = checks.filter((c) => !observes(c)).sort((a, b) => ORDER[a.status] - ORDER[b.status]);
  const observed = checks.filter(observes);
  return (
    <ul data-testid="result-checks" className="mt-2 space-y-2">
      {deciding.map((c, i) => (
        <CheckRow key={i} check={c} />
      ))}
      {titled && observed.length > 0 && (
        <li role="presentation" data-testid="observational-checks-header" className="border-t border-line pt-2 text-[12px] font-medium text-muted-foreground first:border-t-0 first:pt-0">
          Audio delivery · Observational (does not affect pass/fail)
        </li>
      )}
      {observed.map((c, i) => (
        <CheckRow key={`observed-${i}`} check={c} />
      ))}
    </ul>
  );
}

/** A whole 1 to 5 audio score reads as "n/5"; anything else only as "Info". Both are grey. */
function ObservedPill({ measured }: { measured: unknown }) {
  const score = typeof measured === "number" && Number.isInteger(measured) && measured >= 1 && measured <= 5 ? measured : null;
  return (
    <Pill
      tone="grey"
      testId="score-pill"
      attrs={{ "data-result": "observational" }}
      className="tnum"
      title={score === null ? "Observational: never changes pass/fail" : "Observational audio score (1–5): never changes pass/fail"}
    >
      {score === null ? "Info" : `${score}/5`}
    </Pill>
  );
}

function CheckRow({ check }: { check: Check }) {
  const by = check.speaker ? SPEAKER[check.speaker] : "";
  return (
    <li data-testid="check-row" data-status={check.status} className="flex items-start gap-2.5">
      <span className="w-14 shrink-0">
        {observes(check) ? (
          <ObservedPill measured={check.measured} />
        ) : (
          <ScorePill status={check.status} passed={check.status === "pass" ? true : check.status === "fail" ? false : null} />
        )}
      </span>
      <div className="min-w-0 flex-1 text-[13px]">
        <div className="break-words">{check.kind === "metric" ? `Metric: ${check.name ?? ""}` : (check.text ?? check.name)}</div>
        {check.explanation && <div className="break-words text-[12.5px] text-muted-foreground">{check.explanation}</div>}
        {check.quote && (
          <blockquote className="mt-1 break-words border-l-2 border-line pl-2 text-[12.5px]">
            {by && <span className="font-medium">{by}: </span>}"{check.quote}"
          </blockquote>
        )}
      </div>
    </li>
  );
}
