// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Check, CheckCheck, ChevronRight, CircleSlash, Copy, Eye, FlaskConical, PencilLine, PhoneCall, Play, Lock, RotateCcw, Send, ShieldCheck, UserRound, Wrench } from "lucide-react";
import { type ReactNode, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { ApiError, get, patch, post } from "../lib/api";
import { useCanEdit } from "../lib/auth";
import { copyText } from "../lib/clipboard";
import { fmtRelative, providerLabel, resultName, rootCauseTitle } from "../lib/format";
import type { Agent, AgentVersion, CallBrief, ConfirmRun, Deployed, DiagnoseEstimate, EscalatedIssue, FixHunk, Issue, IssueEvidence, LoopData, LoopFixed, LoopJob, LoopSettings, RunStep, UatRun, VersionAnswer } from "../lib/types";
import { AdminButton, AdminConfirmButton, AdminOnly, AdminToggle } from "./Access";
import { FileTicket } from "./FileTicket";
import { RootCause } from "./RootCause";
import { Button, Card, CopyButton, ErrorNote, Input, Modal, Notice, Pill, Select, Spinner, cx } from "./ui";

const MAX_FIX_ISSUES = 20;
const SOURCES_SHOWN = 2;
const STEPS = ["Find issues", "Draft fix", "Replay", "Test in UAT", "Publish", "Confirm in production"];

/** The loop payload places released issues on the version that carried their fix. */
type PlacedIssue = Issue & { version?: number | null };

const isOpen = (issue: Issue) => issue.status === "open";
const tested = (v: AgentVersion) => (v.test.rows ?? []).length > 0;
const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? "" : "s"}`;

/** Failing conversations released issues are waiting on: not diagnosed yet, so neither reopening nor closing them. */
function watchedPending(issues: Issue[]): number[] {
  return issues.filter((i) => i.status === "fixed").flatMap((i) => i.live?.pending ?? []);
}

/** One short label per version state, shared by Issues and Setup. */
export function versionState(v: AgentVersion): string {
  if (v.status === "live") return "Current";
  // a loop draft set aside before release (its issues left it): never live, never releasable
  if (v.status === "set_aside") return "Set aside, never released";
  if (v.status === "retired") return "Previous";
  // a draft overtaken by a Setup edit, sync or rollback cannot be released, whatever its tests said
  if (v.stale) return "Drafted on an older prompt — revise it";
  if (!tested(v)) return "Untested";
  if (v.unreplayed) return `Not replayed on ${plural(v.unreplayed, "new conversation")}`;
  if (!v.green) return "Failed replay";
  if (v.uat_status === "passed") return "Passed UAT";
  if (v.uat_status === "failed") return v.test.uat && !foundWrong(v.test.uat) ? "UAT did not complete" : "Failed UAT";
  if (v.uat_status === "untested") return "Passed replay, no UAT test";
  return v.uat_status === "running" ? "In UAT" : "Passed replay";
}

/** Did UAT find something wrong with the fix? A run that was cut off, or whose calls never came back, ends as "failed" too. */
const foundWrong = (uat: UatRun) => !!uat.rows?.some((r) => r.total > 0 && r.passed < r.total) || !!uat.regressions?.length;
/** Queued: its worker notes the first step as soon as it begins. */
const waiting = (uat: UatRun) => uat.status === "running" && !uat.steps?.length;

/** Why "Make current" is off for this version, or undefined when it can be made current. */
function blockedBy(v: AgentVersion): string | undefined {
  if (v.status === "set_aside" || (v.source === "fix" && v.status === "draft" && !v.issue_ids.length)) return `Fix v${v.number} carries no open issue any more: draft a new fix instead.`;
  if (v.stale) return `Fix v${v.number} was drafted on an older prompt: releasing it would undo the change made since. Revise it under Issues & fixes.`;
  if (v.source === "fix" && v.status === "draft" && !v.releasable) return `Fix v${v.number} can be released once it passes replay and UAT.`;
  return undefined;
}

/** Publish to the platform: offered for Vapi and ElevenLabs agents, and usable only with a well-formed id and a key for
 * the platform; `reason` says what is missing. An older server sends no publish_block: the id alone decides. */
function publishState(agent: Agent, data: LoopData): { offer: boolean; can: boolean; reason: string } {
  const cfg = agent.provider_config ?? {};
  const offer = agent.provider === "vapi" || agent.provider === "elevenlabs";
  if (!offer) return { offer, can: false, reason: "" };
  if (data.publish_block !== undefined) return { offer, can: data.publish_block === "", reason: data.publish_block };
  const can = (agent.provider === "vapi" && !!cfg.assistant_id) || (agent.provider === "elevenlabs" && !!cfg.agent_id);
  return { offer, can, reason: can ? "" : "This agent has no platform id. Add it under Setup." };
}

/** The newest loop draft that carries this issue, not only the newest draft overall. */
function draftFor(issue: Issue, versions: AgentVersion[]): AgentVersion | null {
  return versions.filter((v) => v.source === "fix" && v.status === "draft" && v.issue_ids.includes(issue.id)).sort((a, b) => b.number - a.number)[0] ?? null;
}

function callLabel(calls: CallBrief[], id: number): string {
  return calls.find((c) => c.id === id)?.external_id || `Conversation ${id}`;
}

function CallLink({ calls, id, span }: { calls: CallBrief[]; id: number; span?: string }) {
  return (
    <Link to={`/calls/${id}`} data-testid="loop-call-link" data-call-id={id} className="inline-flex min-h-6 items-center font-medium text-link hover:underline">
      {callLabel(calls, id)}
      {span ? ` · ${span}` : ""}
    </Link>
  );
}

/** On a phone each step is ~43 px wide: labels shrink and break (hyphenated) inside their own column, never into the next. */
/** `uatSkipped`: the fix went past UAT without a test on its platform, so that step gets no tick. */
function Steps({ current, uatSkipped }: { current: number; uatSkipped?: boolean }) {
  return (
    <ol className="flex w-full items-start" aria-label="Where this agent is in the loop" data-testid="loop-stepper" data-current={current} data-current-step={STEPS[current]}>
      {STEPS.map((label, i) => {
        const skipped = i === 3 && i < current && !!uatSkipped;
        const done = i < current && !skipped;
        const now = i === current;
        return (
          <li
            key={label}
            className="relative flex min-w-0 flex-1 flex-col items-center text-center"
            aria-current={now ? "step" : undefined}
            data-testid="loop-step"
            data-step={i}
            data-label={label}
            data-state={skipped ? "skipped" : done ? "done" : now ? "current" : "todo"}
          >
            {i > 0 && <span aria-hidden className={cx("absolute right-1/2 top-[11px] h-0.5 w-full -translate-y-1/2", i <= current ? "bg-emerald-500" : "bg-zinc-200")} />}
            <span
              className={cx(
                "relative z-[1] flex h-[22px] w-[22px] shrink-0 items-center justify-center rounded-full text-[11px] font-semibold tabular-nums",
                skipped ? "border border-amber-400 bg-amber-50 text-amber-700" : done ? "bg-emerald-500 text-on" : now ? "bg-accent-600 text-on ring-4 ring-accent-100" : "border border-zinc-300 bg-panel text-zinc-400",
              )}
            >
              {skipped ? "–" : done ? <Check className="h-3 w-3" strokeWidth={3} /> : i + 1}
            </span>
            <span className={cx("mt-1.5 hyphens-auto px-0.5 text-[10.5px] leading-tight [overflow-wrap:anywhere] sm:px-1 sm:text-[11.5px]", now ? "font-semibold text-ink" : skipped ? "text-amber-700" : done ? "text-emerald-700" : "text-zinc-400")}>{skipped ? "UAT not tested" : label}</span>
          </li>
        );
      })}
    </ol>
  );
}

/** What a running or finished job did, one line per step. A step left "running" by a finished job did not complete. */
function RunSteps({ steps, finished = false }: { steps: RunStep[]; finished?: boolean }) {
  return (
    <ul className="space-y-1.5" data-testid="loop-run-steps" data-finished={finished ? "true" : "false"}>
      {steps.map((st, i) => (
        <li key={i} className="flex items-center gap-2 text-[13px] text-ink" data-testid="loop-run-step" data-state={st.state !== "running" ? "done" : finished ? "incomplete" : "running"}>
          {st.state !== "running" ? (
            <Check className="h-3.5 w-3.5 text-emerald-700" />
          ) : finished ? (
            <CircleSlash className="h-3.5 w-3.5 text-amber-600" aria-label="Did not complete" />
          ) : (
            <Spinner className="h-3.5 w-3.5 text-accent-600" />
          )}
          {st.text}
        </li>
      ))}
    </ul>
  );
}

function CallChips({ ids, label }: { ids: number[]; label: string }) {
  if (!ids.length) return null;
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[12px] text-zinc-500">
      <span>{label}</span>
      {ids.map((id, i) => (
        <Link key={id} to={`/calls/${id}`} data-testid="loop-call-chip" data-call-id={id} className="inline-flex min-h-6 items-center gap-1 font-medium text-link hover:underline">
          <PhoneCall className="h-3 w-3" /> Call {i + 1}
        </Link>
      ))}
    </div>
  );
}

function UatCard({ uat, version, provider, handOver, outdated }: { uat: UatRun; version: number; provider: string; handOver?: { ids: number[]; busy: boolean; onClick: (issueId: number) => void }; outdated?: string }) {
  const voice = uat.mode === "voice";
  const running = uat.status === "running";
  const [tone, label] =
    outdated && !running ? (["grey", "No longer applies"] as const)
    : uat.status === "passed" ? (["green", "Passed UAT"] as const)
    : uat.status === "failed" ? (foundWrong(uat) ? (["red", "Failed UAT"] as const) : (["amber", "Did not complete"] as const))
    : uat.status === "untested" ? (["amber", "Not tested"] as const)
    : running ? (waiting(uat) ? (["grey", "Waiting"] as const) : (["blue", "Running"] as const))
    : (["amber", "Stopped"] as const);
  return (
    <Card
      testId="loop-uat-card"
      title={`UAT · draft v${version}`}
      subtitle={voice ? `Real voice calls to a UAT copy of the agent on ${provider}. The production agent is not touched.` : uat.status === "untested" ? `No UAT call was placed: they are not available for ${provider} agents yet. The results below are from the text replay.` : "Replay stood in for UAT: no voice platform is connected, so no UAT call was placed."}
      actions={
        <Pill tone={tone} testId="loop-uat-status" attrs={{ "data-status": outdated && !running ? "outdated" : uat.status, "data-mode": uat.mode }}>
          {label}
        </Pill>
      }
    >
      <div className="space-y-3">
        {outdated && !running && <Notice tone="amber">{outdated}</Notice>}
        {!!uat.steps?.length && <RunSteps steps={uat.steps} finished={!running} />}
        {uat.error && !running && <Notice tone="amber">{uat.error}</Notice>}
        {!!uat.rows?.length && (
          <div className="overflow-hidden rounded-md border border-line">
            {uat.rows.map((r) => {
              const ok = r.total > 0 && r.passed === r.total;
              return (
                <div key={r.issue_id} className="flex items-center gap-2 border-b border-line px-3 py-2 text-[13px] last:border-0" data-testid="loop-uat-row" data-issue-id={r.issue_id} data-passed={r.passed} data-total={r.total}>
                  <span className="min-w-0 flex-1 text-ink">{rootCauseTitle(r.issue_id, r.title)}</span>
                  <Pill tone={r.total === 0 ? (running ? "grey" : "amber") : ok ? "green" : "red"}>
                    {r.total === 0 ? (running ? "Waiting for the call" : "Call did not complete") : voice ? `${r.passed}/${r.total} UAT calls pass` : `${r.passed}/${r.total} pass on replay`}
                  </Pill>
                  {handOver?.ids.includes(r.issue_id) && (
                    <Button size="xs" icon={UserRound} data-testid="loop-hand-over" disabled={handOver.busy} onClick={() => handOver.onClick(r.issue_id)} aria-label="Hand to a person" title="Take it out of this fix and release the rest">
                      Hand to a person
                    </Button>
                  )}
                </div>
              );
            })}
          </div>
        )}
        {!!uat.regressions?.length && (
          <p className="text-[12px] text-red-700">
            Passed before, fails on the draft: {uat.regressions.map((r) => resultName(r.metric_name)).filter((n, i, a) => a.indexOf(n) === i).join(", ")}
          </p>
        )}
        <CallChips ids={uat.call_ids ?? []} label="Listen to the UAT calls:" />
      </div>
    </Card>
  );
}

/** Quotes from the conversations behind an issue; repeated quotes are shown once. */
function Sources({ evidence, calls }: { evidence: IssueEvidence[]; calls: CallBrief[] }) {
  const [all, setAll] = useState(false);
  const groups = new Map<string, IssueEvidence[]>();
  for (const e of evidence) groups.set(e.quote, [...(groups.get(e.quote) ?? []), e]);
  const list = [...groups.values()];
  const shown = all ? list : list.slice(0, SOURCES_SHOWN);
  return (
    <div className="space-y-3">
      {shown.map((group) => (
        <div key={group[0].quote} className="border-l-2 border-zinc-200 pl-3" data-testid="issue-evidence">
          <blockquote className="whitespace-pre-wrap text-[13px] leading-relaxed text-ink">“{group[0].quote}”</blockquote>
          {group[0].note && <p className="mt-1 text-[12px] text-zinc-500">{group[0].note}</p>}
          <div className="mt-1 flex flex-wrap gap-x-3 text-[12px]">
            {group.map((e) => <CallLink key={e.call_id} calls={calls} id={e.call_id} span={e.span} />)}
          </div>
        </div>
      ))}
      {list.length > SOURCES_SHOWN && (
        <button type="button" data-testid="issue-evidence-more" className="text-[12px] font-medium text-link hover:underline" onClick={() => setAll(!all)}>
          {all ? "Show fewer" : `Show all ${list.length} quotes`}
        </button>
      )}
    </div>
  );
}

/** Caps offered for one Analyze run, below the server's batch. */
const ANALYZE_CAPS = [5, 10];

/** Analyze failures, asked first: how many failing conversations one run reads, roughly how many model calls
 * that takes, a cap, and what the automatic chain may spend after it. Nothing runs until Analyze is pressed here. */
function AnalyzeDialog({ open, agentId, onClose, onRun }: { open: boolean; agentId: number; onClose: () => void; onRun: (limit?: number) => void }) {
  const [cap, setCap] = useState<number | undefined>(undefined);
  const est = useQuery({
    queryKey: ["agents", agentId, "loop", "estimate", cap ?? null],
    queryFn: () => get<DiagnoseEstimate>(`/agents/${agentId}/loop/diagnose/estimate`, cap ? { limit: cap } : {}),
    enabled: open,
    staleTime: 0,
  });
  const e = est.data;
  const caps = e ? ANALYZE_CAPS.filter((c) => c < Math.min(e.failing, e.batch)) : [];
  return (
    <Modal
      open={open}
      onClose={onClose}
      testId="loop-analyze-dialog"
      title="Analyze failing conversations"
      subtitle="Reads each failing conversation with a model to find its root cause, and opens an issue for it."
      footer={
        <>
          <Button data-testid="loop-analyze-cancel" onClick={onClose}>
            Cancel
          </Button>
          <Button variant="primary" icon={Play} data-testid="loop-analyze-confirm" data-conversations={e?.conversations} disabled={!e || e.conversations === 0} onClick={() => onRun(cap)}>
            {e ? `Analyze ${plural(e.conversations, "conversation")}` : "Analyze"}
          </Button>
        </>
      }
    >
      {!e ? (
        est.isError ? <ErrorNote error={est.error} /> : <p className="text-[13px] text-zinc-500">Counting what this run would read…</p>
      ) : (
        <div className="space-y-3 text-[13px] leading-relaxed text-zinc-700">
          <p>
            Reads <span className="font-medium text-ink">{plural(e.conversations, "conversation")}</span> of the {plural(e.failing, "failing conversation")}
            {e.failing > e.conversations ? ": those not analyzed yet first, then the newest. Press again later for the rest." : "."}
          </p>
          <p>
            Model calls: <span className="font-medium text-ink">up to {e.model_calls.max}</span> (one per conversation whose failures are not already explained by a released fix, and one to group what is found with the open issues).
          </p>
          {caps.length > 0 && (
            <label className="flex items-center gap-2">
              <span>Read at most</span>
              <Select className="!w-[200px]" data-testid="loop-analyze-cap" value={cap ?? ""} onChange={(ev) => setCap(ev.target.value ? Number(ev.target.value) : undefined)} aria-label="Conversations to read">
                <option value="">{Math.min(e.failing, e.batch)} (one full run)</option>
                {caps.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </Select>
            </label>
          )}
          {e.auto ? (
            <Notice tone="amber">
              Fix automatically is on for this project. If a new root cause is found, the loop goes on by itself: it drafts a fix (a few model calls), replays the failing conversations on it (about a dozen model calls each) and sends a passing draft to UAT, where a voice agent gets real calls. Release stays yours. Switch it off on the loop card to stop after analysis.
            </Notice>
          ) : (
            <p className="text-zinc-500">Fix automatically is off for this project: analysis stops at the issues it finds, and drafting a fix waits for you.</p>
          )}
          {e.root_cause && <p>Analyse causes automatically is on: each issue found or updated adds up to 3 model calls to those above.</p>}
        </div>
      )}
    </Modal>
  );
}

/** The project's switches, where the loop is. The automatic chain: when on, a new root cause goes on to a fix,
 * a replay and UAT without a click. Unset, a project follows the server default, so this shows what happens today.
 * Analyse causes: when on, Find issues also asks why each issue it touched happens. Off until a project turns it on. */
function AutoSwitch({ on, explain, reviews }: { on: boolean | undefined; explain: boolean | undefined; reviews: LoopData["root_cause_reviews"] | undefined }) {
  const qc = useQueryClient();
  const set = useMutation({
    mutationFn: (body: { auto: boolean } | { root_cause: boolean }) => patch<LoopSettings>("/loop/settings", body),
    // every agent's loop in the project follows the one setting
    onSuccess: () => qc.invalidateQueries({ predicate: (q) => q.queryKey.includes("loop") }),
  });
  if (on === undefined) return null; // an older server: the switch is not there
  const sent = set.isPending ? set.variables : undefined;
  const value = sent && "auto" in sent ? sent.auto : on;
  const explaining = sent && "root_cause" in sent ? sent.root_cause : explain;
  return (
    <div className="mt-3 border-t border-line pt-3">
      <AdminToggle
        testId="loop-auto-switch"
        checked={value}
        busy={set.isPending}
        onChange={(auto) => set.mutate({ auto })}
        label="Fix automatically"
        hint={
          value
            ? "On for every agent in this project: when analysis finds a new root cause, a fix is drafted, replayed and sent to UAT without a click. Each step uses model calls, and voice UAT places real calls. Release stays yours."
            : "Off for this project: after analysis, Draft a fix, Replay and Test in UAT wait for you to press them. Nothing runs or spends by itself."
        }
      />
      {explaining !== undefined && (
        <div className="mt-3">
          <AdminToggle
            testId="loop-root-cause-switch"
            checked={explaining}
            busy={set.isPending}
            onChange={(root_cause) => set.mutate({ root_cause })}
            label="Analyse causes automatically"
            hint={`${explaining ? "On" : "Off"} for every agent in this project. When on, each analysis of failures also asks why each issue it found or updated happens. This costs extra: up to 3 model calls per issue. It is advice only and changes nothing in the loop.${reviews?.reviewed ? ` People checked ${plural(reviews.reviewed, "cause")} for this agent: ${reviews.right} right.` : ""}`}
          />
        </div>
      )}
      <ErrorNote error={set.error} className="mt-2" />
    </div>
  );
}

/** The finished Find issues run's summary ("Analyzed 3 conversations: found 1 new issue, updated 2 issues (1 returning)"), while it is the
 * newest news: no other job has started since, and the failing conversations number what they did when it ended. */
function lastDone(job: LoopJob | null | undefined, others: (LoopJob | null | undefined)[], failing: number): string {
  if (job?.status !== "done" || !job.text) return "";
  const ended = job.finished_at ? Date.parse(job.finished_at) : 0;
  if (others.some((j) => j?.started_at && Date.parse(j.started_at) > ended)) return "";
  if (job.failing !== undefined && job.failing !== failing) return "";
  return job.text;
}

/** "<step> failed: <error>" for the newest failed job, unless another job started after it finished. */
function lastFailed(jobs: [string, LoopJob | null | undefined][]): string {
  const time = (s?: string) => (s ? Date.parse(s) : 0);
  const failed = jobs.filter(([, j]) => j?.status === "failed").sort(([, a], [, b]) => time(b?.finished_at) - time(a?.finished_at))[0];
  if (!failed) return "";
  const [label, job] = failed;
  if (jobs.some(([, j]) => j && j !== job && time(j.started_at) > time(job?.finished_at))) return "";
  return `${label} failed: ${job?.error || "unknown error"}`;
}

function Hunk({ hunk }: { hunk: FixHunk }) {
  const opening = hunk.target === "first_message";
  return (
    <div className="space-y-1.5" data-testid="fix-hunk" data-issue-id={hunk.issue_id} data-target={hunk.target}>
      {opening && <div className="text-[11px] font-semibold uppercase tracking-wide text-zinc-500">Opening line</div>}
      {hunk.moved_from != null && <p className="text-[11.5px] text-zinc-500">The drafter filed this under #{hunk.moved_from}; the evidence it cites belongs to #{hunk.issue_id}.</p>}
      {hunk.before && (
        <div className="rounded-md border border-red-200 bg-red-50 px-3 py-2">
          <div className="mb-0.5 text-[11px] font-semibold uppercase tracking-wide text-red-700">{opening ? "Current opening line" : "Remove"}</div>
          <p className="whitespace-pre-wrap text-[12.5px] leading-relaxed text-red-900" data-testid="fix-hunk-before">
            {hunk.before}
          </p>
        </div>
      )}
      <div className="rounded-md border border-emerald-200 bg-emerald-50 px-3 py-2">
        <div className="mb-0.5 text-[11px] font-semibold uppercase tracking-wide text-emerald-700">{opening ? "New opening line" : hunk.before ? "Replace with" : "Add"}</div>
        <p className="whitespace-pre-wrap text-[12.5px] leading-relaxed text-emerald-950" data-testid="fix-hunk-after">
          {hunk.after}
        </p>
      </div>
    </div>
  );
}

/** "View fix": hover or focus shows the draft explanation and prompt change; a click pins it open. */
function ViewFix({ hunks, version }: { hunks: FixHunk[]; version: number }) {
  const [pinned, setPinned] = useState(false);
  return (
    <div className="group relative" onMouseLeave={() => setPinned(false)}>
      <button type="button" data-testid="issue-view-fix" data-version={version} aria-expanded={pinned} onClick={() => setPinned(!pinned)} className="inline-flex h-[22px] items-center gap-1 rounded-full bg-accent-50 px-2 text-[11.5px] font-medium text-link ring-1 ring-inset ring-accent-200 hover:bg-accent-100">
        <Eye className="h-3 w-3" /> View fix
      </button>
      <div role="tooltip" data-testid="issue-fix-popover" className={cx("absolute right-0 top-full z-20 w-[min(28rem,calc(100vw-2rem))] pt-2 group-hover:block group-focus-within:block", pinned ? "block" : "hidden")}>
        <div className="pop space-y-3 p-3 text-left">
          <div className="kicker">Draft fix · v{version}</div>
          {hunks.map((h, i) => (
            <div key={i} className="space-y-2">
              {h.why && <p className="text-[13px] leading-relaxed text-ink">{h.why}</p>}
              <Hunk hunk={h} />
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

function IssueCard({ issue, calls, draft, current, onHandOver, onDraft, drafting, busy, children }: { issue: Issue; calls: CallBrief[]; draft: AgentVersion | null; current?: number; onHandOver?: () => void; onDraft?: () => void; drafting?: boolean; busy?: boolean; children?: ReactNode }) {
  // an older draft that passed UAT for it, while its newest draft is not ready: the release card above offers it
  const placed = (issue as PlacedIssue).version;
  const ready = issue.stage === "release" && placed != null && placed !== draft?.number ? placed : null;
  const hunks = draft?.hunks.filter((h) => h.issue_id === issue.id) ?? [];
  const row = draft?.test.rows?.find((r) => r.issue_id === issue.id);
  const conversations = new Set(issue.evidence.map((e) => e.call_id)).size;
  const ok = !!row && row.total > 0 && row.passed === row.total;
  const status = (
    <span className="flex flex-wrap items-center gap-1.5">
      {row && (row.total === 0 ? <Pill tone="grey" testId="issue-replay-status" attrs={{ "data-status": "not_replayed" }}>Not replayed</Pill> : <Pill tone={ok ? "green" : "red"} testId="issue-replay-status" attrs={{ "data-status": ok ? "fixed" : "failing", "data-passed": row.passed, "data-total": row.total }}>{ok ? "Fixed in replay" : "Still failing"} · {row.passed}/{row.total}{row.sampled_from ? ` newest of ${row.sampled_from}` : ""}</Pill>)}
      {!!issue.unreplayed?.length && <Pill tone="amber" testId="issue-unreplayed" title="It gained conversations since the draft was replayed (a merge, or new evidence). Replay the draft to test the fix on them.">{plural(issue.unreplayed.length, "new conversation")} not replayed</Pill>}
      {draft && hunks.length ? <ViewFix hunks={hunks} version={draft.number} /> : <Pill tone="grey" testId="issue-no-fix">No fix yet</Pill>}
      {/* no draft carries it: draft a fix for this issue alone, on the current prompt, leaving every other draft as it is */}
      {onDraft && !draft && (
        <Button size="xs" icon={Wrench} data-testid="issue-draft-fix" busy={drafting} disabled={busy} onClick={onDraft} aria-label={`Draft a fix for ${rootCauseTitle(issue.id, issue.title)}`} title="Drafts a prompt change for this issue only, on the current prompt. Other issues and their drafts are left as they are.">
          Draft fix
        </Button>
      )}
      {onHandOver && (!draft || (row !== undefined && row.total > 0 && !ok)) && (
        <button
          type="button"
          data-testid="issue-hand-over"
          disabled={busy}
          onClick={onHandOver}
          aria-label="Hand to a person"
          title="A prompt change cannot fix this. Set it aside for a person."
          className="ml-1 whitespace-nowrap text-[12px] font-medium text-zinc-500 underline-offset-2 hover:text-ink hover:underline disabled:cursor-not-allowed disabled:no-underline"
        >
          Hand to a person
        </button>
      )}
    </span>
  );
  return (
    <Card
      testId="issue-card"
      attrs={{ "data-issue-id": issue.id, "data-status": issue.status, "data-stage": issue.stage, "data-metric-id": issue.metric_id ?? undefined }}
      title={rootCauseTitle(issue.id, issue.title)}
      subtitle={[
        `${resultName(issue.metric_name) || "Failed metric"} · ${plural(conversations, "conversation")}`,
        issue.reopened_manually_at ? `Reopened by ${issue.reopened_manually_by || "a person"} · ${fmtRelative(issue.reopened_manually_at)}` : "",
      ].filter(Boolean).join(" · ")}
      actions={status}
    >
      {/* its newest draft is not the one the step above follows: say where that draft stands ("Draft v5 not replayed yet") */}
      {draft && draft.number !== current && issue.note && ready === null && <p className="mb-3 text-[12.5px] text-zinc-600">{issue.note}</p>}
      {/* in the body, not beside the pills above: a third pill there ran off a phone screen */}
      {ready !== null && <p className="mb-3 text-[12.5px] font-medium text-emerald-700" data-testid="issue-ready" data-version={ready}>Draft v{ready} passed replay and UAT for this issue: it is ready to release from the card above.</p>}
      <h3 className="kicker mb-2">Sources</h3>
      <Sources evidence={issue.evidence} calls={calls} />
      {row && row.failing.length > 0 && (
        <div className="mt-3 flex flex-wrap gap-x-3 text-[12px] text-zinc-500" data-testid="issue-still-failing">
          <span>Still failing after the fix:</span>
          {row.failing.map((id) => <CallLink key={id} calls={calls} id={id} />)}
        </div>
      )}
      {children}
    </Card>
  );
}

/** Issues set aside for a person, most after a prompt change did not fix them. Red: they count against the fix rate until someone acts.
 * The person can put one back in the loop, edit the prompt by hand (Setup saves it as a new version), or mark it
 * resolved with a note. */
function NeedsAPerson({ items, busy, onTryAgain, onResolve, agentId }: { items: EscalatedIssue[]; busy: boolean; onTryAgain: (issueId: number) => void; onResolve: (issueId: number, note: string) => void; agentId: number }) {
  const canEdit = useCanEdit();
  const [resolving, setResolving] = useState<number | null>(null);
  const [note, setNote] = useState("");
  // a fix was tried for it: a draft failed it, or it was taken out of a draft; one handed over first was never tried (QA-LOOP-1)
  const tried = (it: EscalatedIssue) => it.attempts > 0 || it.version != null;
  const triedCount = items.filter(tried).length;
  const why = triedCount === items.length ? (items.length === 1 ? "A prompt change has not fixed this." : "A prompt change has not fixed these.") : triedCount === 0 ? "Handed to a person." : "Handed to a person, some after a prompt change did not fix them.";
  return (
    <section className="card min-w-0 !border-red-200" data-testid="loop-needs-person" data-count={items.length}>
      <header className="flex min-h-12 flex-wrap items-center justify-between gap-3 rounded-t-[inherit] border-b border-red-200 bg-red-50 px-4 py-2.5">
        <div className="min-w-0">
          <h2 className="truncate text-[14px] font-semibold tracking-[-0.01em] text-red-700">Needs a person ({items.length})</h2>
          <p className="mt-px text-[12.5px] text-red-700">{why} {items.length === 1 ? "It stays" : "They stay"} open, and {items.length === 1 ? "counts" : "count"} against the fix rate, until a person acts.</p>
        </div>
      </header>
      {items.map((it) => (
        <div key={it.id} className="flex flex-wrap items-start gap-x-3 gap-y-1.5 border-b border-line px-4 py-2.5 text-[13px] last:border-0" data-testid="escalated-issue" data-issue-id={it.id}>
          <div className="min-w-0 flex-1">
            <div className="flex flex-wrap items-baseline gap-x-2">
              <span className="font-medium text-ink">{rootCauseTitle(it.id, it.title)}</span>
              <span className="text-[12px] text-zinc-500">{resultName(it.metric_name)}</span>
              {it.attempts > 0 ? <span className="text-[12px] text-red-700">after {plural(it.attempts, "attempt")}</span> : !tried(it) && <span className="text-[12px] text-zinc-500">before a fix was tried</span>}
            </div>
            <p className="mt-0.5 text-[12.5px] leading-relaxed text-zinc-600">{it.reason}</p>
            {(it.by || it.at) && (
              <p className="mt-0.5 text-[12px] text-zinc-500">
                Handed over{it.by ? ` by ${it.by}` : ""}
                {it.at ? ` · ${fmtRelative(it.at)}` : ""}
              </p>
            )}
          </div>
          {canEdit && (
            <div className="flex flex-wrap items-center gap-2">
              <Button size="sm" icon={RotateCcw} data-testid="escalated-try-again" disabled={busy} onClick={() => onTryAgain(it.id)} aria-label="Try again" title="Put it back in the loop as an open issue; the next fix is drafted on the current prompt">
                Try again
              </Button>
              <Link
                to={`/agents/${agentId}?tab=setup`}
                data-testid="escalated-edit-prompt"
                className="inline-flex h-8 items-center gap-1.5 rounded-md px-2 text-[12.5px] font-medium text-link hover:bg-zinc-50 hover:underline"
                aria-label="Edit the prompt"
                title="Edit the prompt by hand under Setup; saving it records a new version"
              >
                <PencilLine className="h-3.5 w-3.5" /> Edit the prompt
              </Link>
              <Button size="sm" icon={CheckCheck} data-testid="escalated-resolve" disabled={busy} onClick={() => { setResolving(resolving === it.id ? null : it.id); setNote(""); }} aria-expanded={resolving === it.id}>
                Mark resolved
              </Button>
            </div>
          )}
          {canEdit && resolving === it.id && (
            <form
              className="flex w-full flex-wrap items-center gap-2 pt-1"
              onSubmit={(e) => {
                e.preventDefault();
                onResolve(it.id, note);
                setResolving(null);
              }}
            >
              <Input className="min-w-0 flex-1 basis-[240px]" data-testid="escalated-resolve-note" value={note} maxLength={2000} onChange={(e) => setNote(e.target.value)} placeholder="What was done (optional), e.g. added the refund tool on the platform" aria-label={`Note for resolving ${rootCauseTitle(it.id, it.title)}`} autoFocus />
              <Button size="sm" variant="primary" type="submit" data-testid="escalated-resolve-submit" disabled={busy}>Resolve</Button>
              <Button size="sm" variant="ghost" type="button" data-testid="escalated-resolve-cancel" onClick={() => setResolving(null)}>Cancel</Button>
            </form>
          )}
        </div>
      ))}
    </section>
  );
}

export function LoopTab({ agent, data }: { agent: Agent; data: LoopData }) {
  const qc = useQueryClient();
  const canEdit = useCanEdit();
  const loopKey = ["agents", agent.id, "loop"];
  const provider = providerLabel(agent.provider);
  const publish = publishState(agent, data);
  const queue = agent.provider === "contact_center"; // human reps: nothing to draft
  const push = publish.can;
  const [elapsed, setElapsed] = useState(0);
  // copied false: the browser refused the clipboard; the version is current anyway and the prompt is shown to copy
  const [published, setPublished] = useState<{ number: number; pushed: boolean; check?: string; copied: boolean; prompt: string } | null>(null);
  // Analyze failures asks first, with what it reads and roughly what it costs
  const [asking, setAsking] = useState(false);

  const latest = data.versions.filter((v) => v.source === "fix").sort((a, b) => b.number - a.number)[0];
  // a draft whose issues were all handed to a person is left behind, like a draft a revision replaced
  const draft = latest?.status === "draft" && latest.issue_ids.some((id) => data.issues.some((i) => i.id === id && isOpen(i))) ? latest : null;
  const live = data.versions.find((v) => v.status === "live");
  const inDraft = (i: Issue) => (draft?.issue_ids.includes(i.id) ? 0 : 1);
  const openIssues = data.issues.filter(isOpen).sort((a, b) => inDraft(a) - inDraft(b));
  const watched = data.issues.filter((i) => i.status === "fixed");
  const closedIssues = data.issues.filter((i) => i.status === "verified");
  // marked resolved by a person: closed, though no release confirmed it
  const resolvedIssues = data.issues.filter((i) => i.status === "resolved");
  const escalated = data.escalated ?? [];
  const need = data.verify_min ?? 3;
  // failing conversations that no issue cites yet
  const fresh = data.stages?.find((st) => st.key === "detect")?.count ?? 0;
  const uat = draft?.test.uat;
  // what UAT still fails; a revision is drafted for these and keeps the rest of the draft as it is
  const uatFailed = (uat?.rows ?? []).filter((r) => r.total > 0 && r.passed < r.total).map((r) => r.issue_id);
  // issues whose UAT call never came back: not judged, never a pass
  const uatIncomplete = (uat?.rows ?? []).filter((r) => r.total === 0).length;
  // the live version, when it carries issues still being confirmed: a released fix, or a manual edit made after it
  const released = data.versions.find((v) => v.status === "live" && v.issue_ids.length > 0);
  const confirmRun: ConfirmRun | undefined = released?.test.confirm;
  // Find issues, Draft fix and Replay run on the server in the background: the page follows their state
  const diagnoseJob = data.jobs?.diagnose ?? undefined;
  const fixJob = data.jobs?.fix ?? undefined;
  const replayJob = draft?.test.replay ?? latest?.test.replay;
  const jobRunning = [diagnoseJob, fixJob, replayJob].some((j) => j?.status === "running");
  // only "running" keeps polling; any other status, known or not, is finished
  const publishing = data.versions.find((v) => v.test.publish?.status === "running");
  const working = uat?.status === "running" || confirmRun?.status === "running" || jobRunning || !!publishing;
  // a release that did not end well, of a version that is still not live: the platform may hold it all the same
  const unpublished = data.versions.find((v) => v.status === "draft" && v.test.publish?.status === "failed" && v.number > (live?.number ?? 0));
  // advice beside the loop: it is polled like the steps, but blocks none of them
  const polling = working || data.jobs?.root_cause?.status === "running";
  const confirmDone = !!confirmRun && confirmRun.status !== "running";
  const uncovered = openIssues.filter((i) => !draft?.issue_ids.includes(i.id));
  const rows = draft?.test.rows ?? [];
  const failingRows = rows.filter((r) => r.failing.length);
  const fixedRows = rows.filter((r) => r.total > 0 && r.passed === r.total && !r.failing.length);
  const controls = draft?.test.controls;
  const otherHunks = draft?.hunks.filter((h) => !openIssues.some((i) => i.id === h.issue_id)) ?? [];
  const patchVersion = (v: AgentVersion) => qc.setQueryData<LoopData>(loopKey, (d) => (d ? { ...d, versions: d.versions.map((x) => (x.number === v.number ? v : x)) } : d));

  const diagnose = useMutation({
    mutationFn: (limit?: number) => post<LoopData>(`/agents/${agent.id}/loop/diagnose`, limit ? { limit } : {}),
    onSuccess: (d) => qc.setQueryData(loopKey, d),
  });
  const fix = useMutation({
    mutationFn: (body: { issue_ids: number[]; base_version?: number; fresh?: boolean }) => post<LoopFixed>(`/agents/${agent.id}/loop/fix`, body),
    // the draft is written in the background: the answer is the loop with the job running, and polling takes over
    onSuccess: (d) => {
      setPublished(null);
      qc.setQueryData<LoopData>(loopKey, d);
    },
  });
  const test = useMutation({
    mutationFn: (number: number) => post<VersionAnswer>(`/agents/${agent.id}/versions/${number}/test`, {}),
    onSuccess: (r) => patchVersion(r.version),
  });
  const runUat = useMutation({
    mutationFn: (number: number) => post<VersionAnswer>(`/agents/${agent.id}/versions/${number}/uat`, {}),
    onSuccess: (r) => patchVersion(r.version),
  });
  const confirm = useMutation({
    mutationFn: (number: number) => post<VersionAnswer>(`/agents/${agent.id}/versions/${number}/confirm`, {}),
    onSuccess: (r) => patchVersion(r.version),
  });
  const escalate = useMutation({
    mutationFn: (issueId: number) => post<LoopData>(`/agents/${agent.id}/issues/${issueId}/escalate`, {}),
    onSuccess: (d) => {
      setPublished(null);
      qc.setQueryData(loopKey, d);
    },
  });
  // failing live conversations (check calls included) that released issues wait on until diagnosis has read them
  const pending = [...new Set(watchedPending(data.issues))];
  const recheck = useMutation({
    mutationFn: () => post<{ diagnosed: number; remaining: number }>(`/agents/${agent.id}/loop/recheck`, {}),
    onSuccess: () => qc.invalidateQueries({ queryKey: loopKey }),
  });
  const reopen = useMutation({
    mutationFn: (issueId: number) => post<LoopData>(`/agents/${agent.id}/issues/${issueId}/reopen`, {}),
    onSuccess: (d) => qc.setQueryData(loopKey, d),
  });
  const resolve = useMutation({
    mutationFn: ({ issueId, note }: { issueId: number; note: string }) => post<LoopData>(`/agents/${agent.id}/issues/${issueId}/resolve`, { note: note.trim() || null }),
    onSuccess: async (d) => {
      qc.setQueryData(loopKey, d);
      await qc.invalidateQueries({ queryKey: ["agents"], exact: true });
    },
  });
  // the agent's prompt, sent as it is: the server saves it as a version when the live version does not hold it
  const recordPrompt = useMutation({
    mutationFn: () => patch<Agent>(`/agents/${agent.id}`, { description: agent.description ?? "", prompt_note: "recorded" }),
    onSuccess: () => qc.invalidateQueries({ queryKey: loopKey }),
  });
  const deploy = useMutation({
    onMutate: () => setPublished(null),
    onError: () => qc.invalidateQueries({ queryKey: loopKey }),
    mutationFn: async ({ version, pushIt }: { version: AgentVersion; pushIt: boolean }) => {
      // the copy starts while the click still counts as the user's, but the release never waits on it: a browser that
      // refuses the clipboard still gets the version made current, and the prompt shown to copy by hand
      const copying = pushIt ? Promise.resolve(true) : copyText(version.prompt);
      const url = `/agents/${agent.id}/versions/${version.number}/deploy`;
      const untested = version.uat_status === "untested"; // release() asked first
      type Deployed = { versions: AgentVersion[]; pushed: boolean; platform_check?: string };
      let r: Deployed;
      try {
        r = await post<Deployed>(url, { push: pushIt, accept_untested: untested });
      } catch (e) {
        // 412: the prompt was edited on the platform since it was last synced or published here
        if (!(e instanceof ApiError) || e.status !== 412 || !window.confirm(`${e.message}\n\nPublish v${version.number} anyway?`)) throw e;
        r = await post<Deployed>(url, { push: pushIt, overwrite: true, accept_untested: untested });
      }
      return { ...r, copied: await copying };
    },
    onSuccess: async (r, { version }) => {
      setPublished({ number: version.number, pushed: r.pushed, check: r.platform_check, copied: r.copied, prompt: version.prompt });
      await qc.invalidateQueries({ queryKey: loopKey });
      await qc.invalidateQueries({ queryKey: ["agents"] });
    },
  });

  const analyzing = diagnose.isPending || diagnoseJob?.status === "running";
  const drafting = fix.isPending || fixJob?.status === "running";
  const replaying = test.isPending || replayJob?.status === "running";
  const runningJob = [diagnoseJob, fixJob, replayJob].find((j) => j?.status === "running");
  useEffect(() => {
    if (!runningJob?.started_at && !diagnose.isPending) return;
    const since = runningJob?.started_at ? Date.parse(runningJob.started_at) : Date.now();
    const tick = () => setElapsed(Math.max(0, Math.round((Date.now() - since) / 1000)));
    tick();
    const t = window.setInterval(tick, 1000);
    return () => window.clearInterval(t);
  }, [runningJob?.started_at, diagnose.isPending]);
  // what the last Find issues run found, until another step starts or new failures come in
  const analysisDone = lastDone(diagnoseJob, [fixJob, replayJob], data.counts.failing);
  // the newest job that failed, unless another step has started since: its error stays on the page
  const failedJob = lastFailed([["Finding issues", diagnoseJob], ["Drafting the fix", fixJob], ["The replay", replayJob]]);

  // a job, a UAT run or production check calls are in flight on the server: keep reading their progress, less often
  // while the server does not answer, and say so
  const [pollFailures, setPollFailures] = useState(0);
  useEffect(() => {
    if (!polling) {
      setPollFailures(0);
      return;
    }
    let failures = 0;
    let stopped = false;
    let t = 0;
    const tick = async () => {
      try {
        await qc.fetchQuery({ queryKey: ["agents", agent.id, "loop"], queryFn: () => get<LoopData>(`/agents/${agent.id}/loop`), staleTime: 0 });
        failures = 0;
      } catch {
        failures += 1;
      }
      if (stopped) return;
      setPollFailures(failures);
      t = window.setTimeout(tick, Math.min(2500 * 2 ** failures, 60_000));
    };
    t = window.setTimeout(tick, 2500);
    return () => {
      stopped = true;
      window.clearTimeout(t);
    };
  }, [polling, qc, agent.id]);

  const error = recheck.error ?? diagnose.error ?? fix.error ?? test.error ?? runUat.error ?? confirm.error ?? (published ? null : deploy.error) ?? escalate.error ?? reopen.error ?? resolve.error ?? recordPrompt.error;
  const busy = diagnose.isPending || fix.isPending || test.isPending || runUat.isPending || confirm.isPending || deploy.isPending || escalate.isPending || reopen.isPending || resolve.isPending || working;
  // a failing issue that UAT has failed on two drafts: a prompt change is not getting there
  const stuck = uat?.status === "failed" ? openIssues.find((i) => uatFailed.includes(i.id) && (i.attempts ?? 0) >= 2) : undefined;
  const draftAll = () => fix.mutate({ issue_ids: openIssues.slice(0, MAX_FIX_ISSUES).map((i) => i.id), base_version: live?.number });

  // with no platform to publish to, release is a copy and paste: say so, and that the button also marks it live here
  const releaseDetail = (v: AgentVersion) => {
    if (!canEdit) return "An admin can release it.";
    let text = push
      ? `Publish writes the new prompt to the production agent on ${provider}.`
      : `Releasing means pasting the prompt into ${provider} yourself. The button copies it and marks v${v.number} as the live version here; paste it into ${provider} straight after.`;
    if (publish.offer && !push && publish.reason) text += ` Publish to ${provider} is off: ${publish.reason}`;
    return text;
  };
  // a fix nothing tested on the platform goes live only once a person has said so
  const release = (version: AgentVersion, pushIt: boolean) => {
    if (version.uat_status === "untested" && !window.confirm(`Fix v${version.number} passed a text replay but was not tested on ${provider}. Release it anyway? Your name is recorded with the release.`)) return;
    deploy.mutate({ version, pushIt });
  };
  const releaseActions = (v: AgentVersion) => (
    <>
      {publish.offer && (
        <Button variant={push ? "primary" : "secondary"} icon={Send} data-testid="loop-publish" data-version={v.number} busy={deploy.isPending && deploy.variables?.version.number === v.number && deploy.variables?.pushIt} disabled={busy || !push} aria-label={v.number === draft?.number ? `Publish to ${provider}` : `Publish v${v.number} to ${provider}`} title={push ? undefined : publish.reason} onClick={() => release(v, true)}>
          Publish to {provider}
        </Button>
      )}
      <Button variant={push ? "secondary" : "primary"} icon={Copy} data-testid="loop-release" data-version={v.number} busy={deploy.isPending && deploy.variables?.version.number === v.number && !deploy.variables?.pushIt} disabled={busy} onClick={() => release(v, false)} aria-label={`Copy prompt and mark v${v.number} live${push ? " instead" : ""}`} title={`Copies the prompt and marks v${v.number} as the live version here`}>
        Copy prompt and mark v{v.number} live{push ? " instead" : ""}
      </Button>
    </>
  );
  // an older draft that passed replay and UAT stays on offer while a newer draft for its issues is not ready:
  // the server places such an issue on the ready draft (stage "release")
  const readyNumbers = [...new Set(openIssues.filter((i) => (i.stage === "release" || i.stage === "uat") && (i as PlacedIssue).version != null && (i as PlacedIssue).version !== draft?.number).map((i) => (i as PlacedIssue).version as number))];
  const readyOlder = data.versions.filter((v) => readyNumbers.includes(v.number) && v.source === "fix" && v.status === "draft" && v.releasable).sort((a, b) => b.number - a.number);

  // One state sentence and one next action, in the order the work happens.
  let step = 0;
  let headline = "";
  let detail = "";
  let actions: ReactNode = null;
  let aside: ReactNode = null;
  if (analyzing) {
    headline = `Analyzing ${plural(fresh || data.counts.failing, "failing conversation")}…`;
    detail = `Reading each transcript and grouping recurring problems. ${elapsed}s elapsed. This runs on the server; you can leave the page.`;
  } else if (drafting) {
    step = 1;
    headline = "Drafting a fix…";
    detail = `Writing prompt changes for the chosen issues, a few at a time. ${elapsed}s elapsed. This runs on the server; you can leave the page.`;
  } else if (replaying) {
    step = 2;
    headline = `Replaying fix v${draft?.number ?? latest?.number ?? ""}…`;
    detail = `Each failing conversation is replayed on the draft and judged again. This can take several minutes; ${elapsed}s so far. You can leave the page.`;
  } else if (data.issues.length === 0) {
    headline = !data.counts.failing
      ? "No failing conversations"
      : analysisDone
        ? `${plural(data.counts.failing, "failing conversation")}, analyzed: no root cause found`
        : `${plural(data.counts.failing, "failing conversation")}, not analyzed yet`;
    detail = data.counts.failing ? "Analysis groups failures into issues, each with quotes from the conversations behind it." : "Nothing to fix. Issues appear here once conversations fail a metric.";
    actions = data.counts.failing > 0 && <Button variant="primary" icon={Play} data-testid="loop-analyze" busy={busy} onClick={() => setAsking(true)}>Analyze failures</Button>;
  } else if (!draft && !uncovered.length && fresh > 0 && !watched.length) {
    // with released fixes being confirmed, the confirm step below wins and these show as a second line
    headline = `${plural(fresh, "new failing conversation")}, not analyzed yet`;
    detail = "Failed by an eval or by an expert since the last analysis. Analysis finds the root cause and opens an issue for it.";
    actions = <Button variant="primary" icon={Play} data-testid="loop-analyze" busy={busy} onClick={() => setAsking(true)}>Analyze failures</Button>;
  } else if (draft?.stale) {
    step = 2;
    headline = `Fix v${draft.number} was drafted on an older prompt`;
    detail = "The agent's prompt has changed since (a Setup edit, a sync or a rollback), so releasing this draft would undo that change. Revise it to rebuild the fix on the current prompt.";
    const ids = draft.issue_ids.filter((id) => openIssues.some((i) => i.id === id));
    actions = <Button variant="primary" icon={Wrench} data-testid="loop-revise-fix" busy={fix.isPending} disabled={busy || !ids.length} onClick={() => fix.mutate({ issue_ids: ids, base_version: draft.number })}>Revise fix</Button>;
  } else if (draft && !tested(draft)) {
    step = 2;
    headline = `Fix v${draft.number} drafted for ${plural(draft.issue_ids.length, "issue")}`;
    detail = "Hover View fix on an issue to see its change. Replay the failing conversations to check the fix before publishing.";
    actions = <Button variant="primary" icon={FlaskConical} data-testid="loop-replay" busy={busy} onClick={() => test.mutate(draft.number)}>Replay {plural(draft.test.call_ids?.length ?? 0, "conversation")}</Button>;
  } else if (draft && (draft.unreplayed ?? 0) > 0) {
    // its issues gained conversations since the replay (a merge, new evidence): the fix was never tested on them
    step = 2;
    headline = `Fix v${draft.number} not replayed on ${plural(draft.unreplayed ?? 0, "new conversation")}`;
    detail = "Its issues gained conversations since the replay, from a merge or a new analysis. Replay the draft so the fix is tested on every conversation it would close before UAT and release.";
    actions = <Button variant="primary" icon={FlaskConical} data-testid="loop-replay" busy={test.isPending} disabled={busy} onClick={() => test.mutate(draft.number)}>Replay again</Button>;
  } else if (draft && !draft.green) {
    step = 2;
    headline = failingRows.length ? `Fix v${draft.number} still fails ${plural(failingRows.length, "issue")}` : `Fix v${draft.number} broke unrelated conversations`;
    detail = "Revise the fix, or open the failing conversations below to see why.";
    actions = (
      <>
        <Button variant="primary" icon={Wrench} data-testid="loop-revise-fix" busy={fix.isPending} disabled={busy} onClick={() => fix.mutate({ issue_ids: (failingRows.length ? failingRows : rows).map((r) => r.issue_id), base_version: draft.number })}>Revise fix</Button>
        <Button icon={FlaskConical} data-testid="loop-replay" busy={test.isPending} disabled={busy} onClick={() => test.mutate(draft.number)}>Replay again</Button>
      </>
    );
  } else if (draft && uat?.status === "running") {
    step = 3;
    headline = waiting(uat) ? `Fix v${draft.number} waits for UAT` : `Testing fix v${draft.number} in UAT…`;
    detail = waiting(uat) ? "It begins as soon as other long work, such as another test, makes room. You can leave the page." : uat.mode === "voice" ? `Calling the UAT copy of the agent on ${provider} with the conversations that failed. This takes a few minutes.` : "Running.";
  } else if (draft && uat?.status === "failed" && !foundWrong(uat)) {
    // nothing failed: some UAT calls never came back, so the run is incomplete
    step = 3;
    headline = `UAT of fix v${draft.number} did not complete`;
    detail = `${uatIncomplete ? `${plural(uatIncomplete, "issue")} could not be judged because the UAT call did not complete` : "It ended before the issues were judged; the reason is below"}. The fix is not released. Run UAT again.`;
    actions = (
      <>
        <Button variant="primary" icon={ShieldCheck} data-testid="loop-uat" busy={runUat.isPending} disabled={busy} onClick={() => runUat.mutate(draft.number)}>Run UAT again</Button>
        <Button icon={Wrench} data-testid="loop-revise-fix" busy={fix.isPending} disabled={busy} onClick={() => fix.mutate({ issue_ids: rows.map((r) => r.issue_id), base_version: draft.number })}>Revise fix</Button>
      </>
    );
  } else if (draft && stuck) {
    step = 3;
    headline = `${rootCauseTitle(stuck.id, stuck.title)} failed UAT twice`;
    detail = "A prompt change has not fixed it. Hand it to a person and release the rest, or revise once more.";
    actions = (
      <>
        <Button variant="primary" icon={UserRound} data-testid="loop-stuck-hand-over" busy={escalate.isPending} disabled={busy} onClick={() => escalate.mutate(stuck.id)}>Hand to a person</Button>
        <Button icon={Wrench} data-testid="loop-revise-fix" busy={fix.isPending} disabled={busy} onClick={() => fix.mutate({ issue_ids: uatFailed, base_version: draft.number })}>Revise fix</Button>
      </>
    );
  } else if (draft && uat?.status === "failed") {
    step = 3;
    headline = `Fix v${draft.number} failed UAT`;
    detail = "It is not released. Revise the fix: the next draft is written from what the UAT calls showed. Or listen to the calls below and run UAT again.";
    if (uatIncomplete) detail += ` ${plural(uatIncomplete, "issue")} could not be judged because the call did not complete.`;
    actions = (
      <>
        <Button variant="primary" icon={Wrench} data-testid="loop-revise-fix" busy={fix.isPending} disabled={busy} onClick={() => fix.mutate({ issue_ids: uatFailed.length ? uatFailed : rows.map((r) => r.issue_id), base_version: draft.number })}>Revise fix</Button>
        <Button icon={ShieldCheck} data-testid="loop-uat" busy={runUat.isPending} disabled={busy} onClick={() => runUat.mutate(draft.number)}>Run UAT again</Button>
      </>
    );
  } else if (draft && !draft.releasable && agent.provider === "custom") {
    step = 3;
    headline = `Fix v${draft.number} passed every replay`;
    detail = "This agent runs in your own code, so there is no UAT call to place and nothing to publish. Copy the new prompt into your code and test it there.";
    actions = <CopyButton text={draft.prompt} label="Copy new prompt" size="md" testId="loop-copy-draft-prompt" />;
  } else if (draft && !draft.releasable) {
    step = 3;
    headline = `Fix v${draft.number} passed every replay`;
    detail = data.voice
      ? `Next: UAT. The failed conversations are phoned in again, by voice, to a UAT copy of the agent on ${provider} that runs this draft. Production is not touched.`
      : data.no_uat
        ? `UAT calls are not available for ${data.no_uat} agents yet, so the fix has only been checked by text replay. Try it on ${data.no_uat} yourself before you release it.`
        : "Next: UAT. Nothing reaches production before it passes.";
    actions = <Button variant="primary" icon={ShieldCheck} data-testid="loop-uat" busy={runUat.isPending} disabled={busy} onClick={() => runUat.mutate(draft.number)}>{data.no_uat ? "Continue without a UAT test" : "Test in UAT"}</Button>;
  } else if (draft && draft.uat_status === "untested") {
    step = 4;
    headline = `Fix v${draft.number} passed replay, not tested on ${provider}`;
    detail = `UAT calls are not available for ${provider} agents yet. Try the draft on ${provider} yourself first. ${releaseDetail(draft)}`;
    actions = releaseActions(draft);
  } else if (draft) {
    step = 4;
    headline = `Fix v${draft.number} passed UAT`;
    detail = releaseDetail(draft);
    actions = releaseActions(draft);
  } else if (uncovered.length && queue) {
    headline = `${plural(openIssues.length, "issue")} to coach on`;
    detail = "Reps are people, so there is no prompt to fix. Each issue quotes the calls behind it: use them for coaching.";
  } else if (uncovered.length) {
    step = 1;
    headline = `${plural(openIssues.length, "issue")} without a fix`;
    detail = "Drafts a prompt change and an explanation for every open issue.";
    actions = <Button variant="primary" icon={Wrench} data-testid="loop-draft-fix" busy={busy} onClick={draftAll}>Draft a fix</Button>;
  } else if (watched.length) {
    step = 5;
    const seen = Math.min(...watched.map((i) => i.live?.passed ?? 0));
    headline = `v${live?.number ?? ""} is live · confirming ${plural(watched.length, "fix")} in production`;
    detail = `An issue closes once ${need} live conversations pass the eval that caught it. A failure reopens it unless diagnosis finds a different cause, which becomes an issue of its own. ${seen} of ${need} so far.`;
    if (pending.length) detail = `${detail} ${plural(pending.length, "failing conversation")} waiting for diagnosis.`;
    const analyze = (fresh > 0 || pending.length > 0) && (
      <>
        {fresh > 0 && <Button icon={Play} data-testid="loop-analyze" busy={diagnose.isPending} disabled={busy} onClick={() => setAsking(true)}>Analyze failures</Button>}
        {pending.length > 0 && (
          <Button icon={Play} data-testid="loop-recheck" busy={recheck.isPending} disabled={busy || recheck.isPending} onClick={() => recheck.mutate()} aria-label={`Diagnose ${plural(pending.length, "waiting failure")}`} title="Diagnose the failing conversations the released fixes are waiting on, up to 10 at a time; press again for the rest">
            Diagnose {plural(pending.length, "waiting failure")}
          </Button>
        )}
      </>
    );
    if (confirmRun?.status === "running") {
      detail = `${confirmRun.mode === "replay" ? "Replaying check conversations on the released prompt (simulated)." : "Phoning the production agent."} ${detail}`;
      actions = analyze;
    } else if (!data.voice && released) {
      detail = `${detail} Simulated: replayed on the released prompt, no live platform connected.`;
      actions = (
        <>
          <Button variant="primary" icon={FlaskConical} data-testid="loop-confirm" busy={confirm.isPending} disabled={busy} onClick={() => confirm.mutate(released.number)} aria-label={confirmDone && confirmRun?.error ? "Run check conversations again" : "Run check conversations"} title="A model plays the caller of each failed conversation; the released prompt plays the agent">
            {confirmDone && confirmRun?.error ? "Run check conversations again" : "Run check conversations"}
          </Button>
          {analyze}
        </>
      );
    } else if (data.voice && released) {
      actions = (
        <>
          <Button variant="primary" icon={PhoneCall} data-testid="loop-confirm" busy={confirm.isPending} disabled={busy} onClick={() => confirm.mutate(released.number)}>
            {confirmDone && confirmRun?.error ? `Send ${need} check calls again` : `Send ${need} check calls`}
          </Button>
          {analyze}
        </>
      );
    } else actions = analyze;
    if (fresh > 0) aside = `Also: ${plural(fresh, "new failing conversation")}, not analyzed yet. Analysis finds the root cause and opens an issue for it.`;
  } else {
    step = 6;
    if (escalated.length) {
      headline = `${closedIssues.length} confirmed in production · ${escalated.length} ${escalated.length === 1 ? "needs" : "need"} a person`;
      detail = "Everything a prompt change could fix is closed. The rest is listed under Needs a person.";
    } else {
      headline = closedIssues.length ? `Loop closed · ${plural(closedIssues.length, "issue")} confirmed in production` : live ? `All issues fixed · v${live.number} is current` : "All issues fixed";
      detail = closedIssues.length ? "Their conversations stay as permanent tests: every later fix has to pass them too. Analyze again after new conversations come in." : "Analyze again after new conversations come in.";
    }
    actions = live && <CopyButton text={live.prompt} label="Copy current prompt" size="md" testId="loop-copy-current-prompt" />;
  }

  const success = step === 6 && !escalated.length && closedIssues.length > 0;
  const releasedIn = (issue: Issue) => (issue as PlacedIssue).version ?? releaseOf(issue, data.versions)?.number ?? null;

  return (
    <div className="space-y-4">
      <ErrorNote error={error} />
      <AnalyzeDialog
        open={canEdit && asking}
        agentId={agent.id}
        onClose={() => setAsking(false)}
        onRun={(limit) => {
          setAsking(false);
          diagnose.mutate(limit);
        }}
      />

      <Card
        className={success ? "!border-emerald-300" : undefined}
        testId="loop-card"
        attrs={{
          "data-step": step,
          "data-working": working ? "true" : "false",
          "data-diagnose-status": diagnoseJob?.status,
          "data-fix-status": fixJob?.status,
          "data-replay-status": replayJob?.status,
          "data-uat-status": uat?.status,
          "data-draft-version": draft?.number,
          "data-live-version": live?.number,
        }}
      >
        <div className="-mx-4 -mt-4 mb-4 rounded-t-[inherit] border-b border-line px-4 pb-3.5 pt-4">
          <Steps current={step} uatSkipped={(draft ?? released)?.uat_status === "untested"} />
        </div>
        {/* stacked on a phone: beside the buttons the text column shrank to a sliver (375 px) */}
        <div className="flex flex-col gap-3 sm:flex-row sm:flex-wrap sm:items-start sm:justify-between">
          <div className="flex min-w-0 flex-1 items-start gap-3">
            {success && (
              <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-emerald-50 text-emerald-700 ring-1 ring-inset ring-emerald-200">
                <ShieldCheck className="h-[18px] w-[18px]" />
              </span>
            )}
            <div className="min-w-0">
              <h2 className={cx("text-[16px] font-semibold", success ? "text-emerald-800" : "text-ink")} data-testid="loop-headline">
                {headline}
              </h2>
              <p className="mt-1 text-[13px] text-zinc-500" data-testid="loop-detail">
                {detail}
              </p>
              {aside && (
                <p className="mt-1.5 text-[12.5px] text-amber-700" data-testid="loop-aside">
                  {aside}
                </p>
              )}
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2" data-testid="loop-actions">
            {/* every step's action changes something, except copying the prompt at the end (step 6) */}
            {(canEdit || step === 6) && actions}
          </div>
        </div>
        {(analyzing || drafting || replaying) && <div className="mt-3 h-1 overflow-hidden rounded-full bg-zinc-100" data-testid="loop-progress"><div className="bar-slide h-full w-1/3 rounded-full bg-accent-500" /></div>}
        {failedJob && !jobRunning && <Notice tone="amber" className="mt-3" testId="loop-job-error">{failedJob}</Notice>}
        {analysisDone && !jobRunning && <Notice tone="grey" className="mt-3" testId="loop-job-done">{analysisDone}</Notice>}
        {pollFailures > 0 && (
          <Notice tone="amber" className="mt-3" testId="loop-poll-warning">
            The server did not answer the last {pollFailures === 1 ? "check" : `${pollFailures} checks`} on this work. It keeps running there; this page asks again in {Math.min(2.5 * 2 ** pollFailures, 60)} s.
          </Notice>
        )}
        {data.prompt_drift && (
          <Notice tone="amber" className="mt-3" testId="loop-prompt-drift">
            The agent's prompt is not the one saved as v{live?.number}, the current version: it was changed before every change was saved as a version. New drafts build on the agent's prompt.{" "}
            <AdminOnly>
              <button type="button" data-testid="loop-record-prompt" className="font-medium text-link hover:underline disabled:text-zinc-400" disabled={recordPrompt.isPending} onClick={() => recordPrompt.mutate()}>
                {recordPrompt.isPending ? "Recording…" : "Record the current prompt as a version"}
              </button>
            </AdminOnly>
          </Notice>
        )}
        {canEdit && !queue && draft && uncovered.length > 0 && (
          <button type="button" data-testid="loop-redraft-all" className="mt-3 text-[12px] font-medium text-link hover:underline" disabled={busy} onClick={draftAll}>
            {plural(uncovered.length, "issue")} not in this fix · redraft for all
          </button>
        )}
        {draft && tested(draft) && (
          <p
            className="mt-3 text-[12px] text-zinc-500"
            data-testid="loop-replay-summary"
            data-green={draft.green ? "true" : "false"}
            data-fixed={fixedRows.length}
            data-issues={rows.length}
            data-controls-passed={controls?.passed}
            data-controls-total={controls?.total}
          >
            Replay: {fixedRows.length}/{rows.length} issues fixed
            {controls?.total ? ` · ${controls.passed}/${controls.total} unrelated conversations still pass` : ""} · words only, not voice or timing.
            {controls?.regressions.length ? <span data-testid="loop-replay-broken"> Broken: {controls.regressions.map((id) => <CallLink key={id} calls={data.failing} id={id} />)}</span> : null}
            {controls?.unjudged?.length ? <span data-testid="loop-replay-unjudged"> Could not be judged: {controls.unjudged.map((id) => <CallLink key={id} calls={data.failing} id={id} />)}</span> : null}
          </p>
        )}
        {draft && (
          <details className="mt-3 text-[12px]" data-testid="loop-draft-prompt" data-version={draft.number}>
            <summary className="cursor-pointer font-medium text-link">Full prompt v{draft.number}</summary>
            <pre className="scroll-thin mt-2 max-h-72 overflow-auto whitespace-pre-wrap rounded-md bg-zinc-50 p-3 font-mono text-[12px] leading-relaxed text-zinc-700">{draft.prompt}</pre>
          </details>
        )}
        {publishing && !deploy.isPending && <Notice tone="grey" className="mt-3" testId="loop-publishing">v{publishing.number} is being published to {provider}. This page shows how it ends.</Notice>}
        {unpublished && !publishing && !deploy.isPending && !deploy.error && <Notice tone="amber" className="mt-3" testId="loop-publish-failed">{unpublished.test.publish?.error}</Notice>}
        {published && (published.pushed || published.copied) && (
          <Notice tone={published.pushed ? "green" : "amber"} className="mt-3" testId="loop-published">
            {published.pushed ? `v${published.number} is live on ${provider}.` : `v${published.number} prompt copied. Paste it into ${provider} to make it live.`}
          </Notice>
        )}
        {published && !published.pushed && !published.copied && (
          <div className="mt-3 space-y-2" data-testid="loop-published">
            <Notice tone="amber">v{published.number} is the current version. The browser did not allow copying, so copy the prompt below and paste it into {provider} to make it live.</Notice>
            <textarea
              readOnly
              data-testid="loop-published-prompt"
              value={published.prompt}
              rows={8}
              onFocus={(e) => e.currentTarget.select()}
              aria-label={`Prompt v${published.number}`}
              className="scroll-thin block w-full resize-y rounded-md border border-line bg-zinc-50 p-3 font-mono text-[12px] leading-relaxed text-zinc-700"
            />
          </div>
        )}
        {published?.check && <Notice tone="amber" className="mt-3" testId="loop-platform-check">{published.check}</Notice>}
        <AutoSwitch on={data.auto_on} explain={data.root_cause_on} reviews={data.root_cause_reviews} />
        {confirmRun && step >= 5 && (
          <div className="mt-3 space-y-2 border-t border-line pt-3" data-testid="loop-confirm-run" data-status={confirmRun.status} data-mode={confirmRun.mode}>
            {!!confirmRun.steps?.length && <RunSteps steps={confirmRun.steps} finished={confirmDone} />}
            {confirmDone && confirmRun.error && <Notice tone="amber">{confirmRun.error}</Notice>}
            <CallChips ids={confirmRun.call_ids ?? []} label={confirmRun.mode === "replay" ? "Simulated check conversations:" : "Production check calls:"} />
          </div>
        )}
      </Card>

      {readyOlder.map((v) => {
        const fixes = openIssues.filter((i) => (i as PlacedIssue).version === v.number && (i.stage === "release" || i.stage === "uat"));
        return (
          <Card key={v.number} className="!border-emerald-300" testId="loop-ready-older" attrs={{ "data-version": v.number }}>
            {/* the buttons under the text: beside them the text column shrank to a sliver */}
            <div className="flex flex-col gap-3">
              <div className="min-w-0">
                <h2 className="text-[16px] font-semibold text-ink">Fix v{v.number} {v.uat_status === "untested" ? `passed replay, not tested on ${provider}` : "passed UAT · ready to release"}</h2>
                <p className="mt-1 text-[13px] text-zinc-500">
                  It fixes {fixes.map((i) => `#${i.id} ${rootCauseTitle(i.id, i.title)}`).join("; ")}.
                  {draft ? ` Newer draft v${draft.number} carries ${fixes.length === 1 ? "it" : "them"} too but is not ready.` : ""}{" "}
                  {releaseDetail(v)}
                </p>
              </div>
              {canEdit && <div className="flex flex-wrap items-center gap-2">{releaseActions(v)}</div>}
            </div>
          </Card>
        );
      })}
      {draft && uat && (
        <UatCard
          uat={uat}
          version={draft.number}
          provider={provider}
          // its issues gained conversations since the replay: this UAT verdict was on the old set and no longer stands
          outdated={(draft.unreplayed ?? 0) > 0 ? `UAT result no longer applies: replay first. The draft was not replayed on ${plural(draft.unreplayed ?? 0, "new conversation")} its issues gained since.` : undefined}
          handOver={canEdit && uat.status === "failed" && !(draft.unreplayed ?? 0) ? { ids: uatFailed.filter((id) => openIssues.some((i) => i.id === id)), busy, onClick: (id) => escalate.mutate(id) } : undefined}
        />
      )}
      {escalated.length > 0 && (
        <NeedsAPerson items={escalated} busy={busy} agentId={agent.id} onTryAgain={(id) => reopen.mutate(id)} onResolve={(issueId, note) => resolve.mutate({ issueId, note })} />
      )}

      {watched.length > 0 && (
        <Card testId="loop-watched" title={`Released, being confirmed (${watched.length})`} subtitle={`Each needs ${need} passing live conversations on its eval.`} pad={false}>
          {watched.map((issue) => {
            const got = issue.live?.passed ?? 0;
            // its check was removed: nothing live can confirm it, so say why instead of counting to zero
            const unconfirmable = issue.check_removed || issue.live?.needed === 0;
            return (
              <IssueRow key={issue.id} issue={issue} version={releasedIn(issue)} icon={<span className="flex h-4 w-4 items-center justify-center"><span className="h-2 w-2 rounded-full bg-sky-500" /></span>}>
                {unconfirmable ? (
                  <span className="text-[12px] text-amber-700">{issue.note}</span>
                ) : (
                  <Pill tone="blue" title={`${got} of ${need} live conversations passed ${resultName(issue.metric_name)}`} testId="issue-live-count" attrs={{ "data-got": got, "data-need": need }}>
                    <LiveTicks got={got} need={need} tone="bg-sky-500" />
                    {got} of {need} live
                  </Pill>
                )}
              </IssueRow>
            );
          })}
        </Card>
      )}

      {data.issues.length > 0 && (
        <div className="flex items-center justify-between">
          <h2 className="text-[14px] font-semibold text-ink" data-testid="loop-open-issues" data-count={openIssues.length}>{openIssues.length ? `Open issues (${openIssues.length})` : "No open issues"}</h2>
          {data.counts.failing > 0 && <AdminButton size="sm" variant="ghost" icon={Play} data-testid="loop-analyze-again" busy={diagnose.isPending} disabled={busy} onClick={() => setAsking(true)}>Analyze again</AdminButton>}
        </div>
      )}
      {openIssues.map((issue) => (
        <IssueCard
          key={issue.id}
          issue={issue}
          calls={data.failing}
          draft={draftFor(issue, data.versions)}
          current={draft?.number}
          busy={busy}
          onHandOver={canEdit ? () => escalate.mutate(issue.id) : undefined}
          onDraft={canEdit && !queue ? () => fix.mutate({ issue_ids: [issue.id], fresh: true }) : undefined}
          drafting={fix.isPending && !!fix.variables?.fresh && fix.variables.issue_ids[0] === issue.id}
        >
          {/* an older server sends no causes: the analysis is not there */}
          {data.causes && <RootCause issue={issue} agentId={agent.id} causes={data.causes} job={data.jobs.root_cause} />}
          <FileTicket agentId={agent.id} issue={issue} />
        </IssueCard>
      ))}

      {otherHunks.length > 0 && (
        <Card testId="loop-other-hunks" title="Other prompt changes" subtitle={`Also in v${draft?.number}`}>
          <div className="space-y-3">{otherHunks.map((h, i) => <Hunk key={i} hunk={h} />)}</div>
        </Card>
      )}

      {fixJob?.status === "failed" && !!fixJob.set_aside?.length && !jobRunning && (
        <Card testId="loop-set-aside" title="Set aside, not applied" subtitle="The last Draft fix proposed only these edits, so no draft was made">
          <div className="space-y-4">
            {fixJob.set_aside.map((h, i) => (
              <div key={i} className="space-y-2">
                <p className="text-[12.5px] text-zinc-600">{h.issue_id ? `#${h.issue_id}: ` : ""}{h.set_aside}</p>
                <Hunk hunk={{ ...h, issue_id: h.issue_id ?? 0 }} />
              </div>
            ))}
          </div>
        </Card>
      )}

      {!!draft?.set_aside?.length && (
        <Card testId="loop-set-aside" title="Set aside, not applied" subtitle={`Proposed for v${draft.number} but left out of its prompt`}>
          <div className="space-y-4">
            {draft.set_aside.map((h, i) => (
              <div key={i} className="space-y-2">
                <p className="text-[12.5px] text-zinc-600">
                  {h.issue_id ? `#${h.issue_id}: ` : ""}
                  {h.set_aside}
                </p>
                {h.why && <p className="text-[13px] leading-relaxed text-ink">{h.why}</p>}
                <Hunk hunk={{ ...h, issue_id: h.issue_id ?? 0 }} />
              </div>
            ))}
          </div>
        </Card>
      )}

      {closedIssues.length + resolvedIssues.length > 0 && (
        <details className="card group/closed" open data-testid="loop-closed">
          <summary className="flex min-h-11 cursor-pointer list-none items-center gap-2 px-4 text-[13px] font-semibold text-ink [&::-webkit-details-marker]:hidden">
            <ChevronRight className="h-4 w-4 text-zinc-400 transition-transform group-open/closed:rotate-90" />
            {resolvedIssues.length ? `Closed (${closedIssues.length + resolvedIssues.length})` : `Closed: confirmed in production (${closedIssues.length})`}
          </summary>
          {resolvedIssues.map((issue) => (
            <IssueRow key={issue.id} issue={issue} version={null} icon={<CheckCheck className="h-4 w-4 text-emerald-600" strokeWidth={2.5} />} border>
              <Pill tone="green" title={issue.resolved_note || undefined} testId="issue-resolved">
                Resolved{issue.resolved_by ? ` by ${issue.resolved_by}` : ""}
                {issue.resolved_at ? ` · ${fmtRelative(issue.resolved_at)}` : ""}
              </Pill>
              {issue.resolved_note && <span className="max-w-[320px] truncate text-[12px] text-zinc-500" title={issue.resolved_note}>{issue.resolved_note}</span>}
              <AdminButton size="xs" icon={RotateCcw} data-testid="issue-reopen" disabled={busy} onClick={() => reopen.mutate(issue.id)} aria-label="Reopen" title="It is not resolved after all: put it back in the loop as an open issue">
                Reopen
              </AdminButton>
            </IssueRow>
          ))}
          {closedIssues.map((issue) => (
            <IssueRow key={issue.id} issue={issue} version={releasedIn(issue)} icon={<Check className="h-4 w-4 text-emerald-600" strokeWidth={2.5} />} border>
              <Pill tone="green" title={`${issue.live?.passed ?? need} live conversations passed ${resultName(issue.metric_name)}`}>
                <LiveTicks got={need} need={need} tone="bg-emerald-500" />
                {Math.min(issue.live?.passed ?? need, need)} of {need} live
              </Pill>
              <span className="inline-flex h-[22px] w-[22px] items-center justify-center rounded-full text-zinc-400 hover:bg-zinc-100 hover:text-ink" title="Kept as a permanent test: every later fix replays its conversations" aria-label="Kept as a permanent test">
                <Lock className="h-3.5 w-3.5" />
              </span>
            </IssueRow>
          ))}
        </details>
      )}
    </div>
  );
}

function LiveTicks({ got, need, tone }: { got: number; need: number; tone: string }) {
  return (
    <span className="flex items-center gap-0.5" aria-hidden>
      {Array.from({ length: need }, (_, i) => <span key={i} className={cx("h-1.5 w-1.5 rounded-full", i < got ? tone : "bg-zinc-300")} />)}
    </span>
  );
}

/** The newest released version whose fix covered this issue (the server sends it for released issues only). */
function releaseOf(issue: Issue, versions: AgentVersion[]): AgentVersion | undefined {
  return [...versions].sort((a, b) => b.number - a.number).find((v) => v.source === "fix" && (v.status === "live" || v.status === "retired") && v.issue_ids.includes(issue.id));
}

function IssueRow({ issue, version, icon, border, children }: { issue: Issue; version: number | null; icon: ReactNode; border?: boolean; children: ReactNode }) {
  return (
    <div className={cx("flex items-start gap-3 px-4 py-2.5", border ? "border-t border-line" : "border-b border-line last:border-0")} data-testid="issue-row" data-issue-id={issue.id} data-status={issue.status} data-version={version ?? undefined}>
      <span className="mt-[3px] shrink-0">{icon}</span>
      <div className="flex min-w-0 flex-1 flex-wrap items-center gap-x-3 gap-y-1.5">
        <span className="min-w-0 flex-1 basis-[240px] text-[13px] leading-snug text-ink">{rootCauseTitle(issue.id, issue.title)}</span>
        <span className="flex shrink-0 flex-wrap items-center gap-2">
          {issue.metric_name && (
            <Pill tone="grey" className="max-w-[200px]" title={resultName(issue.metric_name)}>
              <span className="truncate">{resultName(issue.metric_name)}</span>
            </Pill>
          )}
          {version !== null && <span className="text-[12px] tabular-nums text-zinc-500">fixed in v{version}</span>}
          {children}
        </span>
      </div>
    </div>
  );
}

/** Every saved prompt version, for review and rollback. */
export function VersionsStrip({ data, agentId }: { data: LoopData; agentId: number }) {
  const qc = useQueryClient();
  const [open, setOpen] = useState<number | null>(null);
  const makeCurrent = useMutation({
    // the button asked first: "Release v3 without a platform test?"
    mutationFn: (number: number) => post<Deployed>(`/agents/${agentId}/versions/${number}/deploy`, { accept_untested: data.versions.some((v) => v.number === number && v.uat_status === "untested") }),
    onSuccess: async () => {
      await qc.invalidateQueries({ queryKey: ["agents"] });
    },
  });
  const reopened = (makeCurrent.data as { reopened?: number[] } | undefined)?.reopened ?? [];
  return (
    <Card testId="agent-versions" title="Versions" subtitle="Every prompt change is saved here. Making an older version current saves its prompt as a new version and does not change your agent platform." pad={false}>
      <ErrorNote error={makeCurrent.error} className="mx-3.5 mt-3" />
      {reopened.length > 0 && (
        <Notice tone="amber" className="mx-3.5 mt-3" testId="agent-versions-reopened">
          {reopened.map((id) => `#${id}`).join(", ")} {reopened.length === 1 ? "is" : "are"} open again: only later versions fixed {reopened.length === 1 ? "it" : "them"}.
        </Notice>
      )}
      {data.versions.length === 0 && <p className="px-3.5 py-3 text-[12px] text-zinc-500">No saved versions yet. The prompt on the left is the baseline.</p>}
      {[...data.versions].reverse().map((v) => (
        <div
          key={v.number}
          className="border-b border-line last:border-0"
          data-testid="version-row"
          data-version={v.number}
          data-status={v.status}
          data-source={v.source}
          data-stale={v.stale ? "true" : undefined}
        >
          <div className="flex w-full items-center gap-2 px-3.5 py-2.5">
            <button type="button" data-testid="version-row-toggle" className="flex min-w-0 flex-1 items-center gap-2 text-left" onClick={() => setOpen(open === v.number ? null : v.number)} aria-expanded={open === v.number}>
              <span className="w-9 shrink-0 text-[12px] text-zinc-500">v{v.number}</span>
              <span className="min-w-0 flex-1">
                <span className="block text-[12.5px] text-ink" data-testid="version-row-state">{versionState(v)}{v.note ? ` · ${v.note}` : ""}</span>
                <span className="block text-[11.5px] text-zinc-500" data-testid="version-row-meta">
                  {v.released_at && v.source === "fix"
                    ? [`released${v.released_by ? ` by ${v.released_by}` : ""}`, fmtRelative(v.released_at)].join(" · ")
                    : [v.created_by, fmtRelative(v.created_at)].filter(Boolean).join(" · ")}
                </span>
              </span>
            </button>
            {v.status !== "live" && (
              <AdminConfirmButton
                variant="secondary"
                size="sm"
                testId="version-make-current"
                disabled={!!blockedBy(v)}
                title={blockedBy(v)}
                busy={makeCurrent.isPending && makeCurrent.variables === v.number}
                confirmLabel={v.status === "retired" ? `Replace the prompt with v${v.number}'s?` : v.uat_status === "untested" ? `Release v${v.number} without a platform test?` : `Release v${v.number}?`}
                onConfirm={() => makeCurrent.mutate(v.number)}
              >
                Make current
              </AdminConfirmButton>
            )}
          </div>
          {open === v.number && (
            <div className="border-t border-line px-3.5 py-2.5">
              {v.first_message != null && (
                // the greeting this version had (synced, edited or released with it): QA-AGT-2/4
                <p className="mb-2 text-[12px] text-zinc-600" data-testid="version-row-greeting">
                  <span className="text-zinc-500">Greeting: </span>
                  {v.first_message || <span className="text-zinc-500">(none)</span>}
                </p>
              )}
              <pre data-testid="version-row-prompt" className="scroll-thin max-h-64 overflow-auto whitespace-pre-wrap rounded-md bg-zinc-50 p-3 font-mono text-[12px] leading-relaxed text-zinc-700">{v.prompt || "(empty prompt)"}</pre>
              <div className="mt-2"><CopyButton text={v.prompt} label="Copy prompt" /></div>
            </div>
          )}
        </div>
      ))}
    </Card>
  );
}
