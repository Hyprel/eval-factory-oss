// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { rootCauseTitle } from "./format";
import type { Agent, AgentVersion, CauseInfo, LoopData } from "./types";
import type { LoopIssue } from "./loopTypes";

/** What one press on a root cause's row does. Each is a route the agent page already calls. */
export type StepAction = "release" | "test" | "edit_prompt" | "draft_fix";

/** The agent's own loop answer, which every step except the last two stages needs before anything can be pressed. */
export type LoadState = "loading" | "failed" | "ready";

export interface NextStep {
  /** null: nothing a person can press yet; `waiting` says what the row is waiting for */
  action: StepAction | null;
  label: string;
  /** the draft the action is about, for release and test */
  version: number | null;
  /** test: replay the draft's conversations, or the live test (calls to the agent's test copy) */
  testKind?: "replay" | "uat";
  /** nothing can phone this agent: the "test" only records that the replay stands, runs nothing and costs nothing */
  record?: boolean;
  /** release: a draft nothing could test on the agent's platform, released on a person's word */
  untested?: boolean;
  /** release: nothing can phone this agent; the platform's name, for the plain sentence that no live test can be run */
  noLive?: string;
  waiting?: string;
  /** the analysis says a prompt cannot fix it, so no fix is offered: the ticket is the step, a prompt workaround the fallback */
  notPromptFixable?: boolean;
  /** a step is already running for this row */
  running?: string;
  /** the server's one-sentence error of the last job on this row's root cause or draft, shown beside the button */
  error?: string;
  /** the agent's own loop answer is not in yet (loading) or could not be read (failed): nothing is offered */
  load?: LoadState;
  /** the other root causes the draft also carries: releasing or testing it takes them along */
  also?: { id: number; title: string }[];
}

const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? "" : "s"}`;

/** The first sentence of a server error. */
export const sentence = (text: string | undefined | null): string => (text ?? "").trim().split(/(?<=[.!?])\s+/)[0] ?? "";

const waitingFor = (info: CauseInfo) => `Waiting for ${info.owner.charAt(0).toLowerCase()}${info.owner.slice(1)}: ${info.label.toLowerCase()}`;

/** The draft this root cause is on, as the agent's own loop answer places it. Never guessed from the ledger's free text. */
export function draftNumber(issue: LoopIssue, loop: LoopData | undefined): number | null {
  return loop?.issues.find((i) => i.id === issue.id)?.version ?? null;
}

/** What is running on the server for this root cause now, in words. Only a job that names this row marks it. */
export function runningStep(issue: LoopIssue, loop: LoopData | undefined): string | undefined {
  if (!loop) return undefined;
  const fix = loop.jobs?.fix;
  if (fix?.status === "running" && fix.issue_ids?.includes(issue.id)) return "Drafting the fix";
  const v = loop.versions.find((x) => x.number === draftNumber(issue, loop));
  if (v?.test.replay?.status === "running") return "Testing the fix";
  if (v?.test.uat?.status === "running") return "Testing the fix on calls";
  if (v?.test.publish?.status === "running") return "Releasing";
  return undefined;
}

/** The error the last job left on this row, in one sentence: a draft that failed, a replay, a live test or a publish. */
function jobError(issue: LoopIssue, loop: LoopData, v: AgentVersion | undefined): string | undefined {
  const fix = loop.jobs?.fix;
  if (fix?.status === "failed" && fix.issue_ids?.includes(issue.id) && fix.error) return sentence(fix.error);
  const failed = [v?.test.replay, v?.test.uat, v?.test.publish].find((j) => j?.status === "failed" && j.error);
  return failed ? sentence(failed.error) : undefined;
}

function alsoCarries(issue: LoopIssue, loop: LoopData, v: AgentVersion | undefined): { id: number; title: string }[] {
  return (v?.issue_ids ?? []).filter((id) => id !== issue.id).map((id) => ({ id, title: rootCauseTitle(id, loop.issues.find((i) => i.id === id)?.title) }));
}

/** The one next step for a root cause, from where the server places it (`issue.stage`) and what its draft's own record says.
 * The ledger's state is not used: a root cause that came back is in whatever stage its draft stands at. */
export function nextStep(issue: LoopIssue, loop: LoopData | undefined, load: LoadState = loop ? "ready" : "loading", agent?: Agent): NextStep {
  const none = (waiting: string, extra: Partial<NextStep> = {}): NextStep => ({ action: null, label: "", version: null, waiting, ...extra });
  switch (issue.stage) {
    case "closed":
      return none(issue.state === "resolved" ? "Closed by a person" : "Confirmed in production");
    case "verify": {
      const left = issue.live ? Math.max(0, issue.live.needed - issue.live.passed) : 0;
      return none(left ? `Waiting for ${plural(left, "more live conversation")} to pass` : "Waiting for live conversations to confirm it");
    }
    default:
  }
  // a queue of human reps has no prompt: nothing to draft, test or release
  if (agent?.provider === "contact_center") return none("Coach the reps: a contact center queue has no prompt to fix");
  if (!loop) return none(load === "failed" ? "This agent's fix status could not be loaded." : "Loading this agent's fix status…", { load: load === "failed" ? "failed" : "loading" });

  const n = draftNumber(issue, loop);
  const v = loop.versions.find((x) => x.number === n);
  const running = runningStep(issue, loop);
  const error = jobError(issue, loop, v);
  const also = alsoCarries(issue, loop, v);
  const act = (a: StepAction, label: string, extra: Partial<NextStep> = {}): NextStep => ({ action: a, label, version: n, running, error, also, ...extra });
  const wait = (waiting: string): NextStep => none(waiting, { running, error });

  const cause = loop.issues.find((i) => i.id === issue.id)?.root_cause?.cause;
  const info = cause ? loop.causes.find((c) => c.cause === cause) : undefined;
  // a new draft is not offered for what the analysis says a prompt cannot fix; an unknown cause says nothing either way
  const draft = (): NextStep =>
    info && !info.prompt_fixable && cause !== "unknown"
      ? { ...wait(waitingFor(info)), notPromptFixable: true }
      : act("draft_fix", "Draft a fix", { version: null, also: [] });

  if (issue.stage === "escalated") {
    // the analysis says a prompt cannot fix it: editing the prompt would not help, so nothing is offered
    if (info && !info.prompt_fixable) return wait(waitingFor(info));
    // a fix was tried and failed testing: the prompt needs a person. With no failed draft there is nothing to edit toward
    if (n === null) return wait(issue.reason ?? "Waiting for a person");
    return act("edit_prompt", "Edit the prompt", { also: [] });
  }
  if (issue.stage === "diagnose") return draft();
  // fix, uat or release: the draft is a version this answer must hold
  if (n === null || !v) return wait("Loading this agent's drafts…");

  if (v.stale) return draft();
  // the list can lag the draft: a draft that passed its live test is released whatever stage the list still shows
  if (v.uat_status === "passed" && v.releasable) return act("release", "Release");
  if (issue.stage === "release") return v.releasable ? act("release", "Release") : wait("This draft cannot be released as it stands");

  if (issue.stage === "uat") {
    const uat = v.uat_status;
    if (uat === "running") return wait("Testing the fix on calls");
    // the live test ended badly: the prompt needs a person
    if (uat === "failed") return act("edit_prompt", "Edit the prompt", { also: [] });
    if (uat === "untested") return v.releasable ? act("release", "Release without a test", { untested: true, noLive: loop.no_uat || undefined }) : wait("This draft cannot be released as it stands");
    if (loop.voice) return act("test", "Test", { testKind: "uat" });
    if (agent?.provider === "custom") return wait("No live test can be run on this platform: the agent runs in your own code. Copy the new prompt into it and test it there.");
    // a platform the loop cannot phone: the server records the draft as untested and lets a person release it
    if (loop.no_uat) return act("release", "Release without a test", { untested: true, record: true, noLive: loop.no_uat || undefined });
    // no platform at all: the replay stands as the test, recorded in one press
    return act("test", "Test", { testKind: "uat", record: true });
  }

  // stage fix: the draft was not replayed (or has conversations since), or its replay failed
  const replayed = (v.test.rows?.length ?? 0) > 0;
  const missing = (v.unreplayed ?? 0) > 0 || (loop.issues.find((i) => i.id === issue.id)?.unreplayed?.length ?? 0) > 0;
  if (replayed && !missing && !v.green) return act("edit_prompt", "Edit the prompt", { also: [] }); // failed: the same draft is never run again
  return act("test", "Test", { testKind: "replay" });
}
