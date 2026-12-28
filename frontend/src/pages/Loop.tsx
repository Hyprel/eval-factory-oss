// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { FileTicket } from "../components/FileTicket";
import { IssueDossier } from "../components/IssueDossier";
import { AnalyzeDialog, type Ask, noLiveTest, useAgentLoops, useLoopActions } from "../components/LoopActions";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowUpRight, ChevronDown, ChevronRight, Repeat, X } from "lucide-react";
import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { MilestoneDots, MilestoneHead, MilestoneRail, StageChip } from "../components/Ledger";
import { LoopDiagram, type StationKey } from "../components/LoopDiagram";
import { RootCause } from "../components/RootCause";
import { Card, EmptyState, ErrorNote, Input, Loading, Page, PageHeader, Pill, QueryState, Segmented, Select, Spinner, Tabs, cx, type Tone } from "../components/ui";
import { get } from "../lib/api";
import { useCanEdit } from "../lib/auth";
import { fmtDateTime, fmtRelative, resultName, rootCauseTitle } from "../lib/format";
import { useAgents, useLoopIssues, useLoopSummary } from "../lib/hooks";
import { nextStep, type NextStep } from "../lib/loopNextStep";
import type { IssueState, LoopIssue } from "../lib/loopTypes";
import type { LedgerDetail, LedgerEvent, LedgerItem, LedgerItemList, LoopData } from "../lib/types";

/** Where a conversation sits in the loop, in the order the status filter lists them. */
const POSITIONS = ["escalated", "flagged", "rca", "replay", "released", "confirmed", "closed"];
const POSITION_LABEL: Record<string, string> = {
  escalated: "Needs a person",
  flagged: "Flagged",
  rca: "Waiting for a root cause",
  replay: "Fix in progress",
  released: "Waiting for release",
  confirmed: "Being confirmed",
  closed: "Confirmed in production",
};
const REFRESH_MS = 15_000;
/** A whole list row as one button: the shadcn Button without its own height, padding or single line. */
const ROW_TOGGLE = "h-auto w-full justify-start gap-3 whitespace-normal rounded-none px-3.5 py-2.5 text-left font-normal text-foreground hover:bg-zinc-50";

const EVENT_TONE: Record<string, string> = {
  flagged: "bg-red-500",
  replay_fail: "bg-red-500",
  live_fail: "bg-red-500",
  replay_pass: "bg-emerald-500",
  uat_pass: "bg-emerald-500",
  uat_fail: "bg-red-500",
  live_pass: "bg-emerald-500",
  released: "bg-emerald-500",
  confirmed: "bg-emerald-500",
  escalated: "bg-red-500",
};

function Timeline({ events }: { events: LedgerEvent[] }) {
  return (
    <ol className="space-y-2">
      {events.map((e, i) => (
        <li key={i} className="flex items-start gap-2.5 text-[12.5px]">
          <span className={cx("mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full", EVENT_TONE[e.type] ?? "bg-zinc-300")} />
          <span className="min-w-0 flex-1 text-ink">
            {e.call_id ? (
              <Link to={`/calls/${e.call_id}`} className="hover:underline">
                {e.text}
              </Link>
            ) : (
              e.text
            )}
          </span>
          <span className="shrink-0 text-[11.5px] tabular-nums text-zinc-400">{e.at ? fmtDateTime(e.at) : ""}</span>
        </li>
      ))}
    </ol>
  );
}

type DetailTab = "cause" | "fix" | "production";

function Detail({ id }: { id: number }) {
  const [tab, setTab] = useState<DetailTab>("cause");
  const q = useQuery({
    queryKey: ["loop", "item", id],
    queryFn: () => get<LedgerDetail>(`/loop/items/${id}`),
    refetchInterval: REFRESH_MS,
  });
  if (q.isLoading) return <Loading label="Loading the conversation's ledger" />;
  if (q.error || !q.data) return <ErrorNote error={q.error} />;
  const d = q.data;
  const agentLoop = d.agent_id ? `/agents/${d.agent_id}` : "/agents";
  return (
    <div className="space-y-4 border-t border-line bg-zinc-50/50 px-4 py-4" data-testid="loop-conversation-detail" data-call-id={d.id}>
      <MilestoneRail steps={d.progress} calm={d.position !== "escalated"} />

      <div>
        <Tabs<DetailTab>
          testId="loop-conversation-tab"
          tabs={[
            { id: "cause", label: "Root causes", count: d.issue_rows.length },
            ...(d.fixes.length ? [{ id: "fix" as const, label: "Fix and replay", count: d.fixes.length }] : []),
            { id: "production", label: "Production and timeline" },
          ]}
          value={tab}
          onChange={setTab}
        />

        {tab === "cause" && (
          <div className="space-y-3 pt-3">
            <section>
              <div className="kicker mb-1.5">What the evals failed</div>
              <ul className="divide-y divide-line rounded-lg border border-line bg-panel">
                {d.failed_scores.length === 0 && <li className="px-3 py-2 text-[12.5px] text-zinc-500">No metric verdict is stored for this conversation.</li>}
                {d.failed_scores.map((s, i) => (
                  <li key={i} className="px-3 py-2">
                    <div className="text-[12.5px] font-medium text-ink">{resultName(s.metric_name)}</div>
                    {s.explanation && <p className="mt-0.5 text-[12px] leading-relaxed text-zinc-600">{s.explanation}</p>}
                  </li>
                ))}
              </ul>
            </section>
            <section>
              <div className="kicker mb-1.5">Why it happened</div>
              {d.issue_rows.length === 0 ? (
                <p className="text-[12.5px] text-zinc-500">
                  Not diagnosed yet. Run Diagnose on{" "}
                  <Link to={agentLoop} className="text-link hover:underline">
                    {d.agent_name || "the agent"}
                  </Link>{" "}
                  to read this conversation against the evals that failed it.
                </p>
              ) : (
                <ul className="space-y-2">
                  {d.issue_rows.map((i) => (
                    <li key={i.id} className="rounded-lg border border-line bg-panel px-3 py-2">
                      <div className="flex flex-wrap items-baseline gap-x-2 gap-y-1">
                        <span className="text-[12.5px] font-medium text-ink">{rootCauseTitle(i.id, i.title)}</span>
                        <span className="chip">{i.kind}</span>
                        {i.status === "resolved" && <Pill tone="green">Resolved by a person</Pill>}
                        <span className="ml-auto text-[11.5px] text-zinc-500">
                          {resultName(i.metric_name)} · seen in {i.calls} conversation
                          {i.calls === 1 ? "" : "s"}
                        </span>
                      </div>
                      {i.quote && (
                        <p className="mt-1 text-[12px] leading-relaxed text-zinc-600">
                          <span className="font-mono text-zinc-500">[{i.span}]</span> “{i.quote}”
                        </p>
                      )}
                      {i.note && <p className="mt-0.5 text-[12px] text-zinc-500">{i.note}</p>}
                    </li>
                  ))}
                </ul>
              )}
            </section>
          </div>
        )}

        {tab === "fix" && (
          <div className="space-y-2 pt-3">
            {d.fixes.length === 0 ? (
              <p className="text-[12.5px] text-zinc-500">
                {d.issue_rows.length === 0 ? "A fix needs a root cause first." : "No fix drafted yet."} Fixes are drafted and replayed on{" "}
                <Link to={agentLoop} className="text-link hover:underline">
                  {d.agent_name || "the agent"}
                </Link>
                .
              </p>
            ) : (
              d.fixes.map((f) => (
                <div key={f.issue_id} className="rounded-lg border border-line bg-panel px-3 py-2">
                  <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
                    <span className="text-[12px] text-zinc-500">v{f.version}</span>
                    <span className="text-[12.5px] font-medium text-ink">{rootCauseTitle(f.issue_id, d.issue_rows.find((i) => i.id === f.issue_id)?.title)}</span>
                    <span className="ml-auto flex items-center gap-1.5">
                      <Pill tone={f.status === "draft" ? "grey" : "green"}>{f.status === "draft" ? "draft" : "released"}</Pill>
                      <Pill tone={f.replay === "passed" ? "green" : f.replay === "failed" ? "red" : "grey"}>
                        {f.replay === "passed" ? "replay passed" : f.replay === "failed" ? "replay failed" : "not replayed"}
                      </Pill>
                      {f.uat?.status && (
                        <Pill tone={f.uat.status === "passed" ? "green" : f.uat.status === "failed" ? "red" : "blue"}>{f.uat.status === "running" ? "in UAT" : `UAT ${f.uat.status}`}</Pill>
                      )}
                    </span>
                  </div>
                  {f.hunks.map((h, i) => (
                    <div key={i} className="mt-1.5">
                      {h.before && <div className="whitespace-pre-wrap font-mono text-[11.5px] leading-relaxed text-red-700">− {h.before}</div>}
                      <div className="whitespace-pre-wrap font-mono text-[11.5px] leading-relaxed text-emerald-700">+ {h.after}</div>
                    </div>
                  ))}
                  {f.row && (
                    <p className="mt-1.5 text-[11.5px] text-zinc-500">
                      {f.row.passed} of {f.row.total} conversations with this issue pass on v{f.version}.
                    </p>
                  )}
                </div>
              ))
            )}
          </div>
        )}

        {tab === "production" && (
          <div className="space-y-3 pt-3">
            <section>
              <div className="kicker mb-1.5">Live conversations since the release</div>
              {d.live.length === 0 ? (
                <p className="text-[12.5px] text-zinc-500">Nothing is released yet. Once it is, the eval that failed here scores every new conversation and decides whether this closes.</p>
              ) : (
                <ul className="space-y-2">
                  {d.live.map((l) => (
                    <li key={l.issue_id} className="rounded-lg border border-line bg-panel px-3 py-2 text-[12.5px]">
                      <div className="flex flex-wrap items-baseline justify-between gap-2">
                        <span className="font-medium text-ink">{resultName(l.metric_name)}</span>
                        <span className={cx("tabular-nums", l.failed ? "text-red-700" : l.passed >= l.needed ? "text-emerald-700" : "text-zinc-600")}>
                          {l.passed} of {l.needed} passed
                          {l.failed ? ` · ${l.failed} failed` : ""}
                        </span>
                      </div>
                      {l.since && (
                        <div className="text-[11.5px] text-zinc-500">
                          v{l.version} live since {fmtDateTime(l.since)}
                        </div>
                      )}
                    </li>
                  ))}
                </ul>
              )}
            </section>
            <section>
              <div className="kicker mb-1.5">Timeline</div>
              <Timeline events={d.events} />
            </section>
          </div>
        )}
      </div>

      <div className="flex flex-wrap gap-x-4 gap-y-1 text-[12px]">
        <Link to={`/calls/${d.id}`} className="text-link hover:underline">
          Open the conversation
        </Link>
        {d.agent_id && (
          <Link to={agentLoop} className="text-link hover:underline">
            Work on it in {d.agent_name}
          </Link>
        )}
      </div>
    </div>
  );
}

function Row({ item, open, onToggle }: { item: LedgerItem; open: boolean; onToggle: () => void }) {
  // an issue with a person shows on the milestone it stopped at: Fix tested
  const next = item.progress.find((s) => s.key === (item.position === "escalated" ? "replay" : item.position));
  return (
    <li className="border-b border-line last:border-0" data-testid="loop-conversation-row" data-call-id={item.id} data-position={item.position} data-agent-id={item.agent_id ?? undefined}>
      <Button variant="ghost" data-testid="loop-conversation-toggle" onClick={onToggle} aria-expanded={open} className={ROW_TOGGLE}>
        {open ? <ChevronDown className="!size-4 shrink-0 text-zinc-400" /> : <ChevronRight className="!size-4 shrink-0 text-zinc-400" />}
        <span className="min-w-0 flex-1">
          <span className="flex items-baseline gap-2">
            <span className="truncate font-mono text-[12.5px] text-ink">{item.external_id || `call ${item.id}`}</span>
            <span className="truncate text-[12px] text-zinc-500">{item.agent_name}</span>
            <span className="shrink-0 text-[11.5px] text-zinc-400">{fmtRelative(item.at)}</span>
            {item.position === "escalated" && <StageChip stage="escalated" />}
          </span>
          <span className="mt-0.5 block truncate text-[12px] text-zinc-500">
            <span className="text-zinc-700">{item.position === "closed" ? (item.resolved ? "Resolved by a person" : "Confirmed in production") : (next?.detail ?? "")}</span>
            {item.failed_metrics.length > 0 && ` · failed ${item.failed_metrics.slice(0, 2).map(resultName).join(", ")}${item.failed_metrics.length > 2 ? ` +${item.failed_metrics.length - 2}` : ""}`}
          </span>
          {/* on a phone the milestones go under the text: beside it they left the text a column of 27 px */}
          <span className="mt-1.5 block sm:hidden">
            <MilestoneDots steps={item.progress} calm={item.position !== "escalated"} />
          </span>
        </span>
        <span className="hidden sm:block">
          <MilestoneDots steps={item.progress} calm={item.position !== "escalated"} />
        </span>
      </Button>
      {open && <Detail id={item.id} />}
    </li>
  );
}

const STATE_LABEL: Record<IssueState, string> = {
  escalated: "Needs a person",
  back: "Came back",
  open: "No fix yet",
  // where it is now: drafted, not through replay yet (the diagram's "Fix drafted" counts every root cause that got a fix so far)
  fix: "Fix in replay",
  uat: "In UAT",
  ready: "Ready to release",
  confirming: "Being confirmed",
  resolved: "Resolved by a person",
  closed: "Confirmed",
};
const STATE_TONE: Record<IssueState, Tone> = {
  escalated: "red",
  back: "amber",
  open: "grey",
  fix: "blue",
  uat: "blue",
  ready: "blue",
  confirming: "green",
  resolved: "green",
  closed: "green",
};
const ISSUE_STATES: IssueState[] = ["escalated", "back", "open", "fix", "uat", "ready", "confirming", "resolved", "closed"];
/** Every state between found and closed that is still moving; the Overview links here as one group. */
const IN_PROGRESS: IssueState[] = ["back", "open", "fix", "uat", "ready", "confirming"];
const inState = (issue: LoopIssue, state: string) => !state || (state === "in_progress" ? IN_PROGRESS.includes(issue.state) : issue.state === state);
const issueHas = (i: LoopIssue, needle: string) => !needle || [rootCauseTitle(i.id, i.title), i.agent_name, resultName(i.metric_name), ...i.calls.map((c) => c.external_id)].join(" ").toLowerCase().includes(needle);
const convHas = (it: LedgerItem, needle: string) => !needle || [it.external_id ?? "", it.agent_name, ...it.failed_metrics.map(resultName), ...it.issues.map((i) => rootCauseTitle(i.id, i.title))].join(" ").toLowerCase().includes(needle);

/** Options for a filter, counted against the other filters in force, so none of them opens an empty list. */
function counted<T>(rows: T[], key: (row: T) => string | null, label: (k: string, row: T) => string, order?: string[]): { value: string; label: string; count: number }[] {
  const seen = new Map<string, { value: string; label: string; count: number }>();
  for (const row of rows) {
    const k = key(row);
    if (!k) continue;
    const hit = seen.get(k);
    if (hit) hit.count += 1;
    else seen.set(k, { value: k, label: label(k, row), count: 1 });
  }
  const out = [...seen.values()];
  return order ? out.sort((a, b) => order.indexOf(a.value) - order.indexOf(b.value)) : out.sort((a, b) => b.count - a.count);
}

function IssueChip({ issue }: { issue: LoopIssue }) {
  // a draft whose UAT run failed is not "in UAT": the chip says what the tracker's dot says
  const failedUat = issue.state === "uat" && issue.progress.some((s) => s.key === "replay" && s.status === "failed");
  const label = failedUat ? "Failed UAT" : issue.state === "confirming" && issue.live?.needed ? `Being confirmed ${issue.live.passed} of ${issue.live.needed}` : STATE_LABEL[issue.state];
  return (
    <Pill tone={failedUat ? "amber" : STATE_TONE[issue.state]} testId="loop-issue-state" attrs={{ "data-state": failedUat ? "failed_uat" : issue.state }} dot={issue.state === "confirming" || (issue.state === "uat" && !failedUat)} pulse={issue.state === "confirming"}>
      {label}
    </Pill>
  );
}

function IssueStatus({ issue }: { issue: LoopIssue }) {
  return (
    <span className="flex items-center gap-2">
      <IssueChip issue={issue} />
      {issue.fixed_in !== null && <span className="whitespace-nowrap text-[11.5px] text-zinc-500">released in v{issue.fixed_in}</span>}
    </span>
  );
}

function IssueDetail({ issue, loop, step, canEdit, busy, onAsk }: { issue: LoopIssue; loop: LoopData | undefined; step: NextStep; canEdit: boolean; busy?: string; onAsk: (a: Ask) => void }) {
  // the agent's loop holds the root cause; it is not there while loading, or for an agent with nothing open
  const full = loop?.issues.find((i) => i.id === issue.id);
  const found = full?.root_cause;
  const reason = issue.state === "escalated" ? issue.reason : null;
  const actions = canEdit && (issue.state === "escalated" || step.action === "edit_prompt");
  const footerEnd = (
    <>
      {full && <FileTicket agentId={issue.agent_id} issue={full} compact primary={step.notPromptFixable} />}
      {canEdit && step.notPromptFixable && (
        <Button variant="outline" size="sm" data-testid="loop-draft-workaround" disabled={!!(busy ?? step.running)} onClick={() => onAsk({ kind: "draft_fix", issue, step })}>
          Draft prompt workaround
        </Button>
      )}
      <Link to={`/agents/${issue.agent_id}`} data-testid="loop-issue-agent-link" className="inline-flex min-h-6 items-center gap-1 text-[12.5px] font-medium text-link hover:underline">
        Open on agent page <ArrowUpRight className="h-3.5 w-3.5" />
      </Link>
    </>
  );
  return (
    <div className="border-t border-line bg-card" data-testid="loop-issue-detail" data-issue-id={issue.id}>
      <IssueDossier
        issue={issue}
        found={found}
        escalation={
          (reason || actions) && (
            <div className="space-y-3">
              {reason && (
                <div className="max-w-[72ch] rounded-lg border border-red-200 bg-red-50 px-4 py-3">
                  <h3 className="text-[13px] font-semibold text-ink">Why it needs a person</h3>
                  <p data-testid="loop-issue-reason" className="mt-1 max-w-[68ch] text-[13px] leading-relaxed text-ink">
                    {reason}
                  </p>
                </div>
              )}
              {actions && (
                <div className="flex flex-wrap gap-2" data-testid="loop-issue-actions">
                  {step.action === "edit_prompt" && (
                    <Button asChild>
                      <Link to={`/agents/${issue.agent_id}?tab=setup`} data-testid="loop-edit-prompt">
                        Edit the prompt
                      </Link>
                    </Button>
                  )}
                  {issue.state === "escalated" && (
                    <>
                      <Button variant="outline" data-testid="loop-retry" onClick={() => onAsk({ kind: "retry", issue })}>
                        Let it try again
                      </Button>
                      <Button variant="outline" data-testid="loop-close-without-fix" onClick={() => onAsk({ kind: "close", issue })}>
                        Close without a fix
                      </Button>
                    </>
                  )}
                </div>
              )}
            </div>
          )
        }
      >
        {(show, quoted, conversations) =>
          full && loop?.causes ? (
            <RootCause
              mode="summary"
              issue={full}
              agentId={issue.agent_id}
              causes={loop.causes}
              job={loop.jobs.root_cause}
              quoted={quoted}
              onShowTranscripts={show.transcripts && { open: show.transcripts, count: conversations }}
              onShowSources={show.sources}
              footerEnd={footerEnd}
            />
          ) : (
            <div className="flex flex-wrap items-center justify-end gap-3 px-6 py-4">{footerEnd}</div>
          )
        }
      </IssueDossier>
    </div>
  );
}

/** What a row offers: a spinner while a step runs, the one next step as a button, or what it is waiting for. */
function NextStepCell({ issue, step, canEdit, busy, onAsk, onRetry }: { issue: LoopIssue; step: NextStep; canEdit: boolean; busy?: string; onAsk: (a: Ask) => void; onRetry: () => void }) {
  const running = busy ?? step.running;
  const spinner = running && (
    <span data-testid="loop-row-running" className="inline-flex items-center gap-1.5 text-[12.5px] text-zinc-600">
      <Spinner />
      {running}…
    </span>
  );
  // Edit the prompt only opens a page, so a test running on the draft does not take it away
  if (running && !(canEdit && step.action === "edit_prompt" && !step.running))
    return spinner;
  if (!step.action)
    return (
      <div className="flex flex-col items-end gap-1">
        <span data-testid="loop-waiting" className="text-right text-[12px] leading-snug text-zinc-500">
          {step.waiting}
        </span>
        {step.load === "failed" && (
          <Button variant="outline" size="sm" data-testid="loop-load-retry" onClick={onRetry}>
            Retry
          </Button>
        )}
      </div>
    );
  if (!canEdit) return null;
  if (step.action === "edit_prompt")
    return (
      <div className="flex flex-col items-end gap-1">
        <Button asChild>
          <Link to={`/agents/${issue.agent_id}?tab=setup`} data-testid="loop-next-step" data-action="edit_prompt">
            {step.label}
          </Link>
        </Button>
        {spinner}
      </div>
    );
  const kind = step.action;
  const button = (
    <Button variant={kind === "release" ? "outline" : "default"} data-testid="loop-next-step" data-action={kind} onClick={() => onAsk({ kind, issue, step })}>
      {step.label}
    </Button>
  );
  if (!step.noLive) return button;
  return (
    <div className="flex flex-col items-end gap-1">
      {button}
      <span data-testid="loop-no-live-test" className="text-right text-[12px] leading-snug text-zinc-500">
        {noLiveTest(step.noLive)}
      </span>
    </div>
  );
}

function IssueRow({ issue, loop, open, onToggle, at, step, canEdit, busy, error, onAsk, onRetry }: { issue: LoopIssue; loop: LoopData | undefined; open: boolean; onToggle: () => void; at?: { text: string; tone: string } | null; step: NextStep; canEdit: boolean; busy?: string; error?: string; onAsk: (a: Ask) => void; onRetry: () => void }) {
  return (
    <div role="rowgroup" className={cx("border-b border-line last:border-0", issue.state === "escalated" && "bg-red-50/40")} data-testid="loop-issue-row" data-issue-id={issue.id} data-state={issue.state} data-agent-id={issue.agent_id} data-next-step={step.action ?? "none"}>
      {/* the whole row opens it for a mouse; the first cell's button is the same thing for a keyboard and a screen reader */}
      <div role="row" onClick={(e) => !(e.target as HTMLElement).closest("a, button") && onToggle()} className="flex cursor-pointer flex-wrap items-center hover:bg-zinc-50 lg:flex-nowrap">
        <div role="cell" className="flex min-w-0 flex-1 basis-full sm:basis-0">
        <Button variant="ghost" data-testid="loop-issue-toggle" onClick={onToggle} aria-expanded={open} className={cx(ROW_TOGGLE, "min-w-0 flex-1 py-3 hover:bg-transparent")}>
          {open ? <ChevronDown className="!size-4 shrink-0 text-zinc-400" /> : <ChevronRight className="!size-4 shrink-0 text-zinc-400" />}
          <span className="min-w-0 flex-1">
            <span className="block truncate text-[13.5px] font-semibold text-ink lg:line-clamp-2 lg:whitespace-normal">{rootCauseTitle(issue.id, issue.title)}</span>
            {/* the names give way first: the number of conversations is never cut off */}
            <span className="mt-1 flex min-w-0 text-[12px] font-normal text-zinc-500 lg:block lg:whitespace-normal lg:leading-snug">
              <span className="truncate lg:whitespace-normal">
                {issue.agent_name} · {resultName(issue.metric_name)}
              </span>{" "}
              <span className="ml-1 shrink-0 whitespace-nowrap lg:ml-0">
                · {issue.conversations} conversation{issue.conversations === 1 ? "" : "s"}
              </span>
            </span>
            {at && <span className={cx("mt-1 block truncate text-[12px] font-medium", at.tone)}>{at.text}</span>}
            <span className="mt-1.5 block lg:hidden">
              <IssueStatus issue={issue} />
            </span>
            {/* on a phone the milestones go under the title: beside it they left the title a column of 27 px */}
            <span className="mt-1.5 block sm:hidden">
              <MilestoneDots steps={issue.progress} calm={issue.state !== "escalated"} />
            </span>
          </span>
        </Button>
        </div>
        <div className="hidden shrink-0 sm:ml-3 sm:block">
          <MilestoneDots steps={issue.progress} calm={issue.state !== "escalated"} cells />
        </div>
        <div role="cell" className="hidden w-[180px] shrink-0 flex-col items-start gap-1 lg:ml-3 lg:mr-3.5 lg:flex">
          <IssueStatus issue={issue} />
          <span className="line-clamp-2 text-[11.5px] font-normal leading-snug text-zinc-500">{issue.state === "escalated" ? issue.note.replace(/^Needs a person: /, "") : issue.note}</span>
        </div>
        <div role="cell" className="flex w-full shrink-0 items-center justify-end px-3.5 pb-3 lg:w-[160px] lg:py-3 lg:pl-0" data-testid="loop-next-cell">
          <NextStepCell issue={issue} step={step} canEdit={canEdit} busy={busy} onAsk={onAsk} onRetry={onRetry} />
        </div>
      </div>
      {error && (
        <div role="row">
          <div role="cell" aria-colspan={8}>
            <p role="alert" data-testid="loop-row-error" className="px-3.5 pb-2.5 pl-11 text-[12.5px] text-red-700">
              {error}
            </p>
          </div>
        </div>
      )}
      {open && (
        <div role="row">
          <div role="cell" aria-colspan={8}>
            <IssueDetail issue={issue} loop={loop} step={step} canEdit={canEdit} busy={busy} onAsk={onAsk} />
          </div>
        </div>
      )}
    </div>
  );
}

function atStation(issue: LoopIssue, stage: StationKey | ""): boolean {
  if (!stage || stage === "scored" || stage === "flagged") return true;
  if (stage === "escalated") return issue.state === "escalated";
  return issue.reached.includes(stage);
}

/** The milestone of a root cause that says what happened to it at a station. */
const STATION_STEP: Partial<Record<StationKey, string>> = { rca: "flagged", uat: "replay", released: "released", closed: "confirmed" };
/** How the list splits when a station is picked: the root causes that got there, and the ones that have not. */
const STATION_GROUPS: Partial<Record<StationKey, [string, string]>> = {
  rca: ["Root cause found", "No root cause yet"],
  fix: ["Fix drafted", "No fix drafted yet"],
  uat: ["Passed testing", "Not through testing yet"],
  released: ["Released", "Not released yet"],
  closed: ["Confirmed in production", "Not confirmed yet"],
};

/** What happened to this root cause at the picked station, so each station shows something of its own on every row. */
function stationNote(issue: LoopIssue, stage: StationKey | ""): { text: string; tone: string } | null {
  if (!stage || stage === "scored" || stage === "flagged") return null;
  // the row's status column already says why it needs a person
  if (stage === "escalated") return null;
  if (stage === "fix") return issue.fixed_in !== null ? { text: `Fix released in v${issue.fixed_in}`, tone: "text-emerald-700" } : issue.note ? { text: issue.note, tone: "text-zinc-600" } : null;
  const step = issue.progress.find((x) => x.key === STATION_STEP[stage]);
  if (!step?.detail) return null;
  return { text: step.detail, tone: ["complete", "passed"].includes(step.status) ? "text-emerald-700" : step.status === "failed" && issue.state === "escalated" ? "text-red-700" : "text-zinc-600" };
}

/** The same station on the conversation ledger: conversations that reached that milestone. */
function convAtStation(item: LedgerItem, stage: StationKey | ""): boolean {
  const step = (k: string) => item.progress.find((s) => s.key === k)?.status ?? "";
  const done = (k: string) => ["complete", "passed"].includes(step(k));
  switch (stage) {
    case "rca":
      return done("rca");
    case "fix":
      return done("rca") && !["pending", "blocked"].includes(step("replay"));
    case "uat":
      return done("replay");
    case "released":
      return done("released");
    case "closed":
      return item.position === "closed";
    case "escalated":
      return item.position === "escalated";
    default:
      return true;
  }
}

const STATION_NAME: Record<StationKey, string> = {
  scored: "Production conversations",
  flagged: "Flagged",
  rca: "Root causes",
  fix: "Fix drafted",
  uat: "Passed testing",
  released: "Released",
  closed: "Confirmed in production",
  escalated: "Needs a person",
};

type View = "issues" | "conversations";

export default function Loop() {
  const canEdit = useCanEdit();
  const [params, setParams] = useSearchParams();
  const navigate = useNavigate();
  const agents = useAgents();
  const [open, setOpen] = useState<number | null>(null);
  const [openIssue, setOpenIssue] = useState<number | null>(null);
  // the station whose "not yet" group is opened; it starts closed again at every other station
  const [restOpenAt, setRestOpenAt] = useState("");
  const agentId = params.get("agent_id") ?? "";
  const stage = (params.get("stage") ?? "") as StationKey | "";
  const view: View = params.get("view") === "conversations" || (stage === "flagged" && params.get("view") !== "issues") ? "conversations" : "issues";
  const state = params.get("state") ?? "";
  const status = params.get("status") ?? "";
  const search = params.get("q") ?? "";
  const update = (changes: Record<string, string>) => {
    const next = new URLSearchParams(params);
    for (const [key, value] of Object.entries(changes)) {
      if (value) next.set(key, value);
      else next.delete(key);
    }
    setParams(next, { replace: true });
  };
  const set = (key: string, value: string) => update({ [key]: value });

  const onStation = (key: StationKey) => {
    if (key === "scored") {
      navigate("/calls");
      return;
    }
    if (stage === key) {
      update({ stage: "" });
      return;
    }
    // a status picked for another station would leave this one empty
    update({
      stage: key,
      view: key === "flagged" ? "conversations" : "",
      state: "",
      status: "",
    });
  };
  const clearAll = () => update({ stage: "", state: "", status: "", q: "", agent_id: "" });

  const scope = agentId ? { agent_id: Number(agentId) } : {};
  const qc = useQueryClient();
  const summary = useLoopSummary(scope, REFRESH_MS);
  const issues = useLoopIssues({}, REFRESH_MS);
  // only an agent with a root cause still open needs its own loop read (and the ones an Analyze just started on, while that runs)
  const [watching, setWatching] = useState<number[]>([]);
  const agentIds = [...new Set([...(issues.data?.items ?? []).filter((i) => i.stage !== "closed" && i.stage !== "verify").map((i) => i.agent_id), ...watching])].sort((a, b) => a - b);
  const { loops, state: loopState, retry: retryLoop, running } = useAgentLoops(agentIds);
  // an agent whose step just ended: the list and the numbers are read again at once instead of every 3 seconds meanwhile
  const wasRunning = useRef<Set<number>>(new Set());
  useEffect(() => {
    if ([...wasRunning.current].some((id) => !running.has(id))) void qc.invalidateQueries({ queryKey: ["loop"] });
    wasRunning.current = running;
  }, [running, qc]);
  const stepOf = (it: LoopIssue) => nextStep(it, loops.get(it.agent_id), loopState(it.agent_id), agents.data?.find((a) => a.id === it.agent_id));
  const actions = useLoopActions(loops, agents.data, (id) => {
    const it = issues.data?.items.find((i) => i.id === id);
    return it ? { issue: it, step: stepOf(it) } : undefined;
  });
  const [analyzing, setAnalyzing] = useState(false);
  const diagnosing = [...loops.values()].some((l) => l.jobs?.diagnose?.status === "running");
  const items = useQuery({
    queryKey: ["loop", "items", "all"],
    queryFn: () => get<LedgerItemList>("/loop/items", { limit: 300 }),
    refetchInterval: REFRESH_MS,
    placeholderData: (prev) => prev,
    enabled: view === "conversations",
  });

  const needle = search.trim().toLowerCase();
  const agentNum = agentId ? Number(agentId) : null;
  const position = POSITIONS.includes(status) ? status : "";
  const issueRows = useMemo(() => {
    // only "Needs a person" narrows the list; every other station keeps all root causes and splits them into reached / not yet
    const pre = (issues.data?.items ?? []).filter((i) => issueHas(i, needle) && (stage !== "escalated" || i.state === "escalated"));
    const ofAgent = pre.filter((i) => !agentNum || i.agent_id === agentNum);
    return { shown: ofAgent.filter((i) => inState(i, state)), forStates: ofAgent, forAgents: pre.filter((i) => inState(i, state)) };
  }, [issues.data, needle, stage, agentNum, state]);
  const convRows = useMemo(() => {
    const pre = (items.data?.items ?? []).filter((it) => convHas(it, needle) && convAtStation(it, stage));
    const ofAgent = pre.filter((it) => !agentNum || it.agent_id === agentNum);
    return { shown: ofAgent.filter((it) => !position || it.position === position), forStates: ofAgent, forAgents: pre.filter((it) => !position || it.position === position) };
  }, [items.data, needle, stage, agentNum, position]);
  const shownIssues = issueRows.shown;
  const split = stage ? STATION_GROUPS[stage] : undefined;
  const issueGroups = split
    ? [
        { label: split[0], rows: shownIssues.filter((i) => atStation(i, stage)) },
        // a root cause a person resolved is closed, but production did not confirm it: its own group, as the tile says
        ...(stage === "closed" ? [{ label: "Resolved by a person", rows: shownIssues.filter((i) => i.state === "resolved") }] : []),
        { label: split[1], rows: shownIssues.filter((i) => !atStation(i, stage) && !(stage === "closed" && i.state === "resolved")) },
      ].filter((g) => g.rows.length > 0)
    : [{ label: "", rows: shownIssues }];

  const agentOptions = view === "issues" ? counted(issueRows.forAgents, (i) => String(i.agent_id), (_k, i) => i.agent_name) : counted(convRows.forAgents, (it) => (it.agent_id ? String(it.agent_id) : null), (_k, it) => it.agent_name);
  if (agentId && !agentOptions.some((o) => o.value === agentId)) agentOptions.push({ value: agentId, label: (agents.data ?? []).find((a) => String(a.id) === agentId)?.name ?? "This agent", count: 0 });
  const stateOptions = counted(issueRows.forStates, (i) => i.state, (k) => STATE_LABEL[k as IssueState] ?? k, ISSUE_STATES);
  const moving = issueRows.forStates.filter((i) => IN_PROGRESS.includes(i.state)).length;
  if (moving > 0 && (stateOptions.filter((o) => IN_PROGRESS.includes(o.value as IssueState)).length > 1 || state === "in_progress")) stateOptions.unshift({ value: "in_progress", label: "In progress", count: moving });
  if (state && !stateOptions.some((o) => o.value === state)) stateOptions.push({ value: state, label: state === "in_progress" ? "In progress" : (STATE_LABEL[state as IssueState] ?? state), count: 0 });
  const positionOptions = counted(convRows.forStates, (it) => it.position, (k) => POSITION_LABEL[k] ?? k, POSITIONS);
  if (position && !positionOptions.some((o) => o.value === position)) positionOptions.push({ value: position, label: POSITION_LABEL[position] ?? position, count: 0 });
  const filtered = !!(stage || state || position || needle || agentId);
  const waiting = shownIssues.filter((i) => i.state === "escalated").length;
  const noun = (n: number) => `${n} root cause${n === 1 ? "" : "s"}`;
  const heading =
    stage === "escalated"
      ? `${noun(shownIssues.length)} that ${shownIssues.length === 1 ? "needs" : "need"} a person`
      : stage && stage !== "flagged" && stage !== "scored"
        ? `${noun(shownIssues.length)} at ${STATION_NAME[stage]}`
        : `${noun(shownIssues.length)}${waiting > 0 ? `, the ${waiting} that ${waiting === 1 ? "needs" : "need"} a person first` : ""}`;

  return (
    <Page>
      <PageHeader title="Production loop" subtitle="Every failure goes round this loop until its fix is confirmed on live conversations." />
      <div className="space-y-4">
        <Card pad={false} testId="loop-diagram">
          <div className="px-4 pb-4 pt-5 md:px-6">
            {summary.data?.issues ? (
              <LoopDiagram
                summary={{ ...summary.data.issues, flagged: summary.data.total }}
                active={stage || null}
                onSelect={onStation}
                unanalyzedTo="/loop?view=conversations&status=rca"
                onAnalyze={canEdit ? () => setAnalyzing(true) : undefined}
                analyzing={diagnosing}
              />
            ) : summary.isError ? (
              <ErrorNote error={summary.error} />
            ) : (
              <Loading label="Loading the loop" />
            )}
          </div>
        </Card>

        <div className="flex flex-wrap items-center gap-2">
          <Segmented<View>
            testId="loop-view"
            value={view}
            onChange={(v) =>
              update({
                view: v === "issues" ? "" : v,
                stage: v === "issues" && stage === "flagged" ? "" : stage,
              })
            }
            options={[
              {
                value: "issues",
                label: `Root causes${summary.data?.issues ? ` ${summary.data.issues.total}` : ""}`,
              },
              {
                value: "conversations",
                label: `Conversations${summary.data ? ` ${summary.data.total}` : ""}`,
              },
            ]}
          />
          <Select className="!w-56" data-testid="loop-agent-filter" value={agentId} onChange={(e) => set("agent_id", e.target.value)} aria-label="Filter by agent">
            <option value="">All agents</option>
            {agentOptions.map((o) => (
              <option key={o.value} value={o.value}>
                {o.label} ({o.count})
              </option>
            ))}
          </Select>
          {stage && stage !== "scored" && (
            <Badge variant={stage === "escalated" ? "destructive" : "info"} data-testid="loop-stage-chip" data-stage={stage} className="h-8 gap-1.5 rounded-lg bg-panel px-3 text-[13px]">
              {STATION_NAME[stage]}
              <Button variant="ghost" size="icon" data-testid="loop-stage-clear" aria-label={`Clear the ${STATION_NAME[stage]} filter`} onClick={() => update({ stage: "" })} className="size-4 rounded p-0 text-current hover:bg-black/5">
                <X />
              </Button>
            </Badge>
          )}
          {view === "issues" ? (
            (!stage || state) && <Select className="!w-48" data-testid="loop-status-filter" value={state} onChange={(e) => set("state", e.target.value)} aria-label="Filter by status">
              <option value="">Any status</option>
              {stateOptions.map((o) => (
                <option key={o.value} value={o.value}>
                  {o.label} ({o.count})
                </option>
              ))}
            </Select>
          ) : (
            <Select className="!w-56" data-testid="loop-status-filter" value={position} onChange={(e) => set("status", e.target.value)} aria-label="Filter by status">
              <option value="">Any status</option>
              {positionOptions.map((o) => (
                <option key={o.value} value={o.value}>
                  {o.label} ({o.count})
                </option>
              ))}
            </Select>
          )}
          <Input
            className="min-w-44 flex-1"
            data-testid="loop-search"
            placeholder={view === "issues" ? "Search root cause, agent or metric" : "Search conversation, metric or root cause"}
            value={search}
            onChange={(e) => set("q", e.target.value)}
            aria-label="Search"
          />
        </div>

        {view === "issues" ? (
          <QueryState query={issues}>
            {() => (
              <Card testId="loop-issues" pad={false}>
                {shownIssues.length === 0 ? (
                  <EmptyState icon={Repeat} testId="loop-issues-empty" title={filtered ? "No root cause matches" : "No root cause yet"}>
                    {filtered ? (
                      <>
                        {needle ? `Nothing matches “${search.trim()}” with the filters above.` : "No root cause matches the filters above."}{" "}
                        <Button variant="link" size="sm" onClick={clearAll} className="h-auto p-0 text-[13px]">
                          Show all {issues.data?.items.length ?? ""} root causes
                        </Button>
                      </>
                    ) : (
                      canEdit
                        ? summary.data?.issues.unanalyzed
                          ? "No root cause has been found yet. Use Analyze them above to open one."
                          : "No root cause has been found yet. One opens here when a conversation fails an eval and is analyzed."
                        : "No root cause has been found yet. One shows up here once an admin analyzes the failed conversations."
                    )}
                  </EmptyState>
                ) : (
                  <div role="table" aria-label="Root causes" data-testid="loop-issues-table">
                    <div role="rowgroup">
                      <div role="row" className="flex items-center gap-3 border-b border-line bg-zinc-50 px-3.5 py-1.5">
                        <span className="w-4 shrink-0" aria-hidden />
                        <span role="columnheader" aria-label="Root cause, agent, metric and conversations" data-testid="loop-issues-heading" className="min-w-0 flex-1 text-left text-[12.5px] font-normal text-zinc-600">
                          {heading}
                        </span>
                        <div className="hidden sm:block">
                          <MilestoneHead steps={shownIssues[0].progress} headers />
                        </div>
                        <span role="columnheader" className="hidden w-[180px] shrink-0 text-left text-[11px] font-medium text-zinc-500 lg:block">
                          Status
                        </span>
                        <span role="columnheader" className="hidden w-[160px] shrink-0 text-right text-[11px] font-medium text-zinc-500 lg:block">
                          Next step
                        </span>
                      </div>
                    </div>
                    {issueGroups.map((g) => {
                      // the root causes that have not reached the station stay folded away until asked for, unless they are all there is to show
                      const rest = !!split && g.label === split[1] && issueGroups.length > 1;
                      const shown = !rest || restOpenAt === stage || !!needle;
                      const head = "flex w-full items-center gap-2 border-b border-line bg-zinc-50 px-3.5 py-1.5 text-left text-[11.5px] font-semibold uppercase tracking-[0.06em] text-zinc-600";
                      const count = <span className="rounded-full bg-zinc-200 px-1.5 font-medium tabular-nums text-zinc-700">{g.rows.length}</span>;
                      return (
                        <Fragment key={g.label || "all"}>
                          {g.label &&
                            (rest ? (
                              <div role="row">
                                <div role="rowheader">
                                  <Button variant="ghost" onClick={() => setRestOpenAt(shown ? "" : stage)} aria-expanded={shown} className={cx(head, "h-auto w-full justify-start rounded-none hover:bg-zinc-100", !shown && "border-b-0")}>
                                    {shown ? <ChevronDown className="h-3.5 w-3.5 shrink-0 text-zinc-400" /> : <ChevronRight className="h-3.5 w-3.5 shrink-0 text-zinc-400" />}
                                    {g.label}
                                    {count}
                                    {!shown && <span className="font-medium normal-case tracking-normal text-link">Show</span>}
                                  </Button>
                                </div>
                              </div>
                            ) : (
                              <div role="row" className={head}>
                                <span role="rowheader" className="flex items-center gap-2">
                                  {g.label}
                                  {count}
                                </span>
                              </div>
                            ))}
                          {shown &&
                            g.rows.map((it) => (
                              <IssueRow
                                key={it.id}
                                issue={it}
                                loop={loops.get(it.agent_id)}
                                open={openIssue === it.id}
                                onToggle={() => setOpenIssue(openIssue === it.id ? null : it.id)}
                                at={stationNote(it, stage)}
                                step={stepOf(it)}
                                canEdit={canEdit}
                                busy={actions.busyOf(it)}
                                error={actions.errors[it.id] ?? stepOf(it).error}
                                onAsk={actions.ask}
                                onRetry={() => retryLoop(it.agent_id)}
                              />
                            ))}
                        </Fragment>
                      );
                    })}
                  </div>
                )}
              </Card>
            )}
          </QueryState>
        ) : (
          <QueryState query={items}>
            {() => {
              const rows = convRows.shown;
              return (
                <Card testId="loop-conversations" title="Conversations in the loop" subtitle={`${rows.length} shown · refreshed every ${REFRESH_MS / 1000}s`} pad={false}>
                  {rows.length === 0 ? (
                    <EmptyState icon={Repeat} testId="loop-conversations-empty" title={filtered ? "No conversation matches" : "No failed conversation yet"}>
                      {filtered ? (
                        <>
                          {needle ? `Nothing matches “${search.trim()}” with the filters above.` : "No conversation matches the filters above."}{" "}
                          <Button variant="link" size="sm" onClick={clearAll} className="h-auto p-0 text-[13px]">
                            Show all {items.data?.items.length ?? ""} conversations
                          </Button>
                        </>
                      ) : (
                        "No eval has failed a conversation yet. When one does, it appears here and stays until live conversations prove the fix."
                      )}
                    </EmptyState>
                  ) : (
                    <ul>
                      <li className="flex items-center gap-3 border-b border-line bg-zinc-50 px-3.5 py-1.5" aria-hidden>
                        <span className="w-4 shrink-0" />
                        <span className="min-w-0 flex-1 text-[11px] font-medium text-zinc-500">Conversation</span>
                        <span className="hidden sm:block">
                          <MilestoneHead steps={rows[0].progress} />
                        </span>
                      </li>
                      {rows.map((it) => (
                        <Row key={it.id} item={it} open={open === it.id} onToggle={() => setOpen(open === it.id ? null : it.id)} />
                      ))}
                    </ul>
                  )}
                </Card>
              );
            }}
          </QueryState>
        )}
      </div>
      {actions.dialog}
      <AnalyzeDialog
        open={analyzing && canEdit}
        agents={(summary.data?.agents ?? []).filter((a) => !agentNum || a.id === agentNum).map((a) => ({ id: a.id, name: a.name }))}
        onClose={() => setAnalyzing(false)}
        onStarted={(ids) => {
          setWatching((w) => [...new Set([...w, ...ids])]);
          setTimeout(() => setWatching((w) => w.filter((id) => !ids.includes(id))), 120_000);
        }}
      />
    </Page>
  );
}
