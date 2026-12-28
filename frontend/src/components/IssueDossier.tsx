// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useQuery } from "@tanstack/react-query";
import { ChevronDown, ChevronRight } from "lucide-react";
import { type ReactNode, useState } from "react";
import { Link } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import type { components } from "../lib/api.gen";
import { get } from "../lib/api";
import { fmtDateTime, resultName } from "../lib/format";
import type { LoopIssue } from "../lib/loopTypes";
import type { Issue } from "../lib/types";
import { Citations, TranscriptMoments } from "./RootCause";
import { Pill, type Tone, cx } from "./ui";

type Dossier = components["schemas"]["LedgerDossier"];
type Attempt = Dossier["attempts"][number];
/** A replay's tally (which may say it was a sample) or a UAT row's (which never does). */
type Tally = { passed: number; total: number; failing: number[]; sampled_from?: number | null };

type TabId = "summary" | "transcripts" | "sources" | "history" | "live";
/** Opens another tab from the summary; absent when there is nothing behind that tab. */
type ShowTab = { transcripts?: () => void; sources?: () => void };

const OUTCOME_TONE: Record<string, Tone> = { passed: "green", failed: "red", blocked: "amber", running: "blue", pending: "grey" };
const OUTCOME_LABEL: Record<string, string> = { passed: "Passed", failed: "Stopped", blocked: "Held back", running: "Running", pending: "Not run" };
const VERSION_LABEL: Record<string, string> = { draft: "Draft", live: "Live", retired: "Released earlier", set_aside: "Set aside, never released" };
const LINKS_ON_SUMMARY = 4;

const TAB = "-mb-px flex-none gap-2 rounded-none border-b-2 border-transparent px-0 pb-2.5 pt-3 text-[13px] hover:text-foreground data-[state=active]:border-primary data-[state=active]:bg-transparent data-[state=active]:text-foreground data-[state=active]:shadow-none";

function shortName(name: string | undefined, id: number): string {
  if (!name) return `conversation ${id}`;
  return name.length > 22 ? `${name.slice(0, 20)}…` : name;
}

function CallChip({ id, names, tone }: { id: number; names: Record<string, Pick<Dossier["call_names"][string], "external_id" | "at">>; tone?: "red" | "green" }) {
  return (
    <Link
      to={`/calls/${id}`}
      className={cx(
        "inline-flex h-6 items-center rounded-md border px-2 font-mono text-[11.5px] hover:border-accent-200 hover:text-link",
        tone === "red" ? "border-red-200 bg-red-50 text-red-700" : tone === "green" ? "border-emerald-200 bg-emerald-50 text-emerald-700" : "border-line bg-panel text-zinc-700",
      )}
    >
      {shortName(names[String(id)]?.external_id, id)}
    </Link>
  );
}

function FailedCheck({ name }: { name: string }) {
  return (
    <span className="inline-flex items-center gap-2">
      <span className="size-1.5 shrink-0 rounded-full bg-red-500" aria-hidden />
      {name}
    </span>
  );
}

function Line({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex flex-col gap-1 py-1.5 sm:flex-row sm:gap-4">
      <div className="w-32 shrink-0 text-[12px] font-medium text-muted-foreground">{label}</div>
      <div className="min-w-0 flex-1 text-[12.5px] leading-relaxed text-ink">{children}</div>
    </div>
  );
}

function Fact({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="min-w-0">
      <dt className="text-[12px] text-muted-foreground">{label}</dt>
      <dd className="mt-1 text-[13px] leading-relaxed text-ink">{children}</dd>
    </div>
  );
}

function tally(t: Tally, noun: string): string {
  const base = `${t.passed} of ${t.total} ${noun}${t.total === 1 ? "" : "s"} passed`;
  return t.sampled_from && t.sampled_from > t.total ? `${base} (a sample of the ${t.sampled_from} behind this root cause)` : base;
}

function AttemptRow({ a, d, open, onToggle }: { a: Attempt; d: Dossier; open: boolean; onToggle: () => void }) {
  const names = d.call_names;
  return (
    <li>
      <Collapsible open={open} onOpenChange={onToggle}>
        <CollapsibleTrigger asChild>
          <Button variant="ghost" className="h-auto w-full justify-start gap-3 whitespace-normal rounded-none px-6 py-3 text-left font-normal text-foreground">
            {open ? <ChevronDown className="shrink-0 text-zinc-400" /> : <ChevronRight className="shrink-0 text-zinc-400" />}
            <span className="w-9 shrink-0 text-[13px] font-semibold tabular-nums">v{a.version}</span>
            <span className="min-w-0 flex-1 text-[12.5px] leading-relaxed text-zinc-700">{a.outcome.text}</span>
            <span className="hidden shrink-0 text-[11.5px] text-muted-foreground md:inline">{a.created_at ? fmtDateTime(a.created_at) : ""}</span>
            <Pill tone={OUTCOME_TONE[a.outcome.state] ?? "grey"} size="sm">
              {OUTCOME_LABEL[a.outcome.state] ?? a.outcome.state}
            </Pill>
          </Button>
        </CollapsibleTrigger>
        <CollapsibleContent className="px-6 pb-4 md:pl-[52px]">
          <Line label="Version">
            {VERSION_LABEL[a.status] ?? a.status}
            {a.together_with.length > 0 && <span className="text-muted-foreground"> · drafted together with {a.together_with.length} other root cause{a.together_with.length === 1 ? "" : "s"}</span>}
          </Line>
          {a.rationale && <Line label="What it changes">{a.rationale}</Line>}
          <Line label="Replay">
            {a.replay ? (
              <>
                {tally(a.replay, "failed conversation")} when replayed on the draft.
                {a.replay.failing.length > 0 && (
                  <span className="mt-1.5 flex flex-wrap items-center gap-1.5">
                    <span className="text-[12px] text-muted-foreground">Still failing:</span>
                    {a.replay.failing.map((id) => (
                      <CallChip key={id} id={id} names={names} tone="red" />
                    ))}
                  </span>
                )}
                {a.other_failed.length > 0 && (
                  <span className="mt-1 block text-[12px] text-muted-foreground">Other root causes in the same draft that still failed replay: {a.other_failed.join("; ")}.</span>
                )}
              </>
            ) : (
              <span className="text-muted-foreground">Not replayed.</span>
            )}
          </Line>
          <Line label="UAT">
            {a.uat ? (
              <>
                <span className={a.uat.status === "failed" ? "font-medium text-red-700" : a.uat.status === "passed" ? "font-medium text-emerald-700" : ""}>
                  {a.uat.status === "passed" ? "Passed" : a.uat.status === "failed" ? "Failed" : a.uat.status === "running" ? "Running" : a.uat.status === "untested" ? "Not tested on the platform" : (a.uat.status ?? "Not run")}
                </span>
                {a.uat.mode ? ` · ${a.uat.mode === "voice" ? "phone calls to the UAT copy of the agent" : "replay on the draft"}` : ""}
                {a.uat.row && a.uat.row.total > 0 && <span> · its own check: {tally(a.uat.row, "UAT conversation")}</span>}
                {a.uat.error && <span className="mt-1 block text-red-700">{a.uat.error}.</span>}
                {a.uat.regressions.length > 0 && (
                  <span className="mt-1.5 block space-y-1">
                    {a.uat.regressions.map((r, i) => (
                      <span key={i} className="flex flex-wrap items-center gap-1.5 text-[12px]">
                        <span className="text-red-700">{resultName(r.metric_name)}</span>
                        <span className="text-muted-foreground">failed on</span>
                        <CallChip id={r.call_id} names={names} tone="red" />
                      </span>
                    ))}
                  </span>
                )}
                {a.uat.call_ids.length > 0 && (
                  <span className="mt-1.5 flex flex-wrap items-center gap-1.5">
                    <span className="text-[12px] text-muted-foreground">UAT conversations:</span>
                    {a.uat.call_ids.map((id) => (
                      <CallChip key={id} id={id} names={names} />
                    ))}
                  </span>
                )}
              </>
            ) : (
              <span className="text-muted-foreground">Not run. A draft goes to UAT only after every root cause in it passes replay.</span>
            )}
          </Line>
          <Line label="Release">
            {a.released_at ? `Released ${fmtDateTime(a.released_at)}.` : <span className="text-muted-foreground">Not released.</span>}
            {a.confirm && a.confirm.call_ids.length > 0 && (
              <span className="mt-1.5 flex flex-wrap items-center gap-1.5">
                <span className="text-[12px] text-muted-foreground">Check conversations after the release:</span>
                {a.confirm.call_ids.map((id) => (
                  <CallChip key={id} id={id} names={names} />
                ))}
              </span>
            )}
          </Line>
          {(a.edits.length > 0 || a.opening_line) && (
            <Line label={`Edit${a.edits.length === 1 ? "" : "s"} for this`}>
              <div className="space-y-3">
                {a.edits.map((e, i) => (
                  <div key={i} className="space-y-1">
                    <div className="text-[12px] text-muted-foreground">
                      <span className="font-medium text-ink">{e.target === "first_message" ? "Opening line" : "Prompt"}</span>
                      {e.why && <span> · {e.why}</span>}
                    </div>
                    <div className="overflow-hidden rounded-lg border border-border">
                      {e.before && <pre className="scroll-thin max-h-28 overflow-auto whitespace-pre-wrap bg-red-50 px-3 py-2 font-mono text-[11.5px] leading-relaxed text-red-800 line-through decoration-red-300">{e.before}</pre>}
                      <pre className="scroll-thin max-h-40 overflow-auto whitespace-pre-wrap bg-emerald-50 px-3 py-2 font-mono text-[11.5px] leading-relaxed text-emerald-900">{e.after}</pre>
                    </div>
                  </div>
                ))}
                {a.edits.length === 0 && a.opening_line && <div className="text-[12.5px]">Opening line set to “{a.opening_line}”</div>}
              </div>
            </Line>
          )}
        </CollapsibleContent>
      </Collapsible>
    </li>
  );
}

/** The dossier of one root cause, read once for everything on its open row. */
function useDossier(issue: LoopIssue) {
  return useQuery({ queryKey: ["loop", "issue", issue.id, issue.updated_at], queryFn: () => get<Dossier>(`/loop/issues/${issue.id}`) });
}

/** The few facts about a root cause: what failed, where its fix stands and which conversations it covers. */
function Facts({ d, onShowTranscripts }: { d: Dossier; onShowTranscripts?: () => void }) {
  const failed = [...new Set([d.metric_name, ...d.members.flatMap((m) => m.metrics)].filter(Boolean).map(resultName))];
  const last = d.attempts.reduce<Attempt | undefined>((top, a) => (!top || a.version > top.version ? a : top), undefined);
  const total = d.evidence_total ?? d.members.length;
  const more = total - Math.min(d.members.length, LINKS_ON_SUMMARY);
  return (
    <dl className="grid gap-x-10 gap-y-4 md:grid-cols-3">
      <Fact label={failed.length > 1 ? "Failed checks" : "Failed check"}>
        <ul>
          {failed.map((name) => (
            <li key={name}>
              <FailedCheck name={name} />
            </li>
          ))}
          {failed.length === 0 && <li>An expert's note</li>}
        </ul>
      </Fact>
      <Fact label="Where it stands">
        {last ? `v${last.version}: ${last.outcome.text}` : "No fix drafted yet"}
        {d.reopened_manually_at && <span className="block text-[12px] text-muted-foreground">{`Reopened by ${d.reopened_manually_by || "a person"} · ${fmtDateTime(d.reopened_manually_at)}`}</span>}
      </Fact>
      <Fact label="Found">
        <span className="tabular-nums">
          {d.found_at ? fmtDateTime(d.found_at) : "–"} · {total} conversation{total === 1 ? "" : "s"}
        </span>{" "}
        <span className="mt-1.5 flex flex-wrap items-center gap-1.5">
          {d.members.slice(0, LINKS_ON_SUMMARY).map((m) => (
            <CallChip key={m.call_id} id={m.call_id} names={d.call_names} />
          ))}
          {more > 0 && onShowTranscripts && (
            <Button variant="link" size="sm" className="h-6 px-1" onClick={onShowTranscripts}>
              {more} more
            </Button>
          )}
        </span>
      </Fact>
    </dl>
  );
}

/** For a root cause handed to a person: how each drafted fix did on replay, newest first. */
function PreviousAttempts({ attempts, onShowHistory }: { attempts: Attempt[]; onShowHistory: () => void }) {
  return (
    <section className="max-w-[72ch]" data-testid="loop-tried">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-[13px] font-semibold text-ink">Previous fix attempts</h3>
        <Button variant="link" size="sm" className="h-6 px-0" onClick={onShowHistory}>
          Open fix history
        </Button>
      </div>
      <ul className="mt-1 divide-y divide-line" data-testid="loop-tried-fixes">
        {attempts.map((a) => (
          <li key={a.version} data-testid="loop-tried-fix" data-version={a.version} className="flex items-baseline gap-4 py-1.5 text-[12.5px]">
            <span className="font-medium tabular-nums text-ink">Version {a.version}</span>
            <span className="text-[11.5px] text-muted-foreground">{a.created_at ? fmtDateTime(a.created_at) : ""}</span>
            <span className={cx("ml-auto text-right tabular-nums", a.outcome.state === "failed" ? "text-red-700" : a.outcome.state === "passed" ? "text-emerald-700" : "text-zinc-600")}>
              {a.replay ? `Passed ${a.replay.passed} of ${a.replay.total}` : a.outcome.text}
            </span>
          </li>
        ))}
      </ul>
    </section>
  );
}

/** The conversations grouped under a root cause: what was said, and why the judge failed each. */
function Transcripts({ d }: { d: Dossier }) {
  return (
    <>
      {d.evidence_total > d.members.length && d.members.length > 0 && (
        <p className="border-b border-line px-6 py-3 text-[12px] text-muted-foreground">
          The newest {d.members.length} of {d.evidence_total} conversations are shown.
        </p>
      )}
      <ul className="divide-y divide-line">
        {d.members.map((m) => (
          <li key={m.call_id} className="space-y-2.5 px-6 py-5">
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5">
              <CallChip id={m.call_id} names={d.call_names} />
              <span className="text-[11.5px] tabular-nums text-muted-foreground">{m.at ? fmtDateTime(m.at) : ""}</span>
              {[...new Set(m.metrics.map(resultName))].map((name) => (
                <span key={name} className="text-[12px] text-ink">
                  <FailedCheck name={name} />
                </span>
              ))}
            </div>
            {[...new Map(m.quotes.map((q) => [q.text, q])).values()].map((quote) => (
              <blockquote key={quote.text} className="max-w-[72ch] rounded-lg bg-muted/40 px-4 py-2.5 text-[13px] leading-relaxed text-ink">
                “{quote.text}”{quote.at && <span className="ml-2 font-mono text-[11.5px] text-muted-foreground">{quote.at}</span>}
              </blockquote>
            ))}
            {m.why && <p className="max-w-[68ch] text-[12.5px] leading-relaxed text-muted-foreground">{m.why}</p>}
          </li>
        ))}
      </ul>
    </>
  );
}

function FixHistory({ d }: { d: Dossier }) {
  const attempts = [...d.attempts].sort((a, b) => b.version - a.version);
  const [open, setOpen] = useState<number | null | undefined>(undefined);
  const shown = open === undefined ? (attempts[0]?.version ?? null) : open;
  return (
    <ul className="divide-y divide-line">
      {attempts.map((a) => (
        <AttemptRow key={a.version} a={a} d={d} open={shown === a.version} onToggle={() => setOpen(shown === a.version ? null : a.version)} />
      ))}
    </ul>
  );
}

function LiveChecks({ d, live }: { d: Dossier; live: NonNullable<Dossier["live_checks"]> }) {
  return (
    <div className="px-6 py-5">
      <p className="max-w-[68ch] text-[13px] leading-relaxed text-ink">
        v{live.version} was released{live.since ? ` ${fmtDateTime(live.since)}` : ""}. Since then {live.passed} conversation
        {live.passed === 1 ? "" : "s"} passed {resultName(d.metric_name) || "its check"} and {live.failed} failed. It is confirmed after {live.needed} pass, and one failure reopens it.
      </p>
      <ul className="mt-3 divide-y divide-line">
        {live.calls.map((c) => (
          <li key={c.id} className="flex flex-wrap items-center gap-3 py-2 text-[12px]">
            <CallChip id={c.id} names={{ ...d.call_names, [String(c.id)]: { external_id: c.external_id, at: c.at } }} tone={c.passed ? "green" : "red"} />
            <span className={c.passed ? "text-emerald-700" : "text-red-700"}>{c.passed ? "passed" : "failed"}</span>
            {d.call_names[String(c.id)]?.check && <span className="text-muted-foreground">check conversation</span>}
            <span className="ml-auto tabular-nums text-muted-foreground">{c.at ? fmtDateTime(c.at) : ""}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

function Count({ n }: { n: number }) {
  return <span className="rounded-md bg-muted px-1.5 text-[11.5px] font-medium tabular-nums text-muted-foreground">{n}</span>;
}

/** Everything behind one root cause, a tab per kind of evidence. A tab is offered only when there is something behind it. */
export function IssueDossier({ issue, found, escalation, children }: {
  issue: LoopIssue;
  /** the root cause, once the agent's loop is read */
  found: Issue["root_cause"] | undefined;
  /** why it needs a person and what a person can do about it */
  escalation: ReactNode;
  /** the rest of the summary: the root cause and its footer, given the words and the count the Transcripts tab holds */
  children: (show: ShowTab, quoted: string[], conversations: number) => ReactNode;
}) {
  const q = useDossier(issue);
  const [picked, setPicked] = useState<TabId>("summary");
  const d = q.data;
  const citations = found?.citations ?? [];
  const moments = citations.filter((c) => c.source === "transcript");
  const sources = citations.filter((c) => c.source !== "transcript");
  const hasTranscripts = !!d && (d.members.length > 0 || moments.length > 0);
  const tabs: { id: TabId; label: string; count?: number }[] = [
    { id: "summary", label: "Summary" },
    ...(hasTranscripts ? [{ id: "transcripts" as const, label: "Transcripts", count: d.members.length }] : []),
    ...(sources.length > 0 ? [{ id: "sources" as const, label: "Code & sources", count: sources.length }] : []),
    ...(d?.attempts.length ? [{ id: "history" as const, label: "Fix history", count: d.attempts.length }] : []),
    ...(d?.live_checks ? [{ id: "live" as const, label: "Live checks", count: d.live_checks.calls.length }] : []),
  ];
  const tab = tabs.some((t) => t.id === picked) ? picked : "summary";

  return (
    <Tabs value={tab} onValueChange={(v) => setPicked(v as TabId)} className="gap-0">
      <TabsList aria-label="Root cause details" className="flex-wrap justify-start gap-x-7 rounded-none border-0 border-b border-border bg-transparent px-6 py-0">
        {tabs.map((t) => (
          <TabsTrigger key={t.id} value={t.id} className={TAB}>
            {t.label}{" "}
            {!!t.count && <Count n={t.count} />}
          </TabsTrigger>
        ))}
      </TabsList>

      <TabsContent value="summary">
        <div className="space-y-4 border-b border-line px-6 py-5">
          {d ? (
            <Facts d={d} onShowTranscripts={hasTranscripts ? () => setPicked("transcripts") : undefined} />
          ) : (
            <p className="text-[12.5px] text-muted-foreground">{q.isLoading ? "Loading the details…" : "The details could not be loaded."}</p>
          )}
          {escalation}
          {issue.state === "escalated" && d && d.attempts.length > 0 && (
            <PreviousAttempts attempts={[...d.attempts].sort((a, b) => b.version - a.version)} onShowHistory={() => setPicked("history")} />
          )}
        </div>
        {children(
          {
            transcripts: hasTranscripts ? () => setPicked("transcripts") : undefined,
            sources: sources.length > 0 ? () => setPicked("sources") : undefined,
          },
          d?.members.flatMap((m) => m.quotes.map((quote) => quote.text)) ?? [],
          d?.members.length ?? 0,
        )}
      </TabsContent>

      {d && (
        <TabsContent value="transcripts">
          <Transcripts d={d} />
          {moments.length > 0 && <TranscriptMoments moments={moments} />}
        </TabsContent>
      )}
      {sources.length > 0 && (
        <TabsContent value="sources" className="px-6 py-5">
          <Citations key={found?.analysed_at} citations={sources} repository={found?.repository} detailed />
        </TabsContent>
      )}
      {d && (
        <TabsContent value="history">
          <FixHistory d={d} />
        </TabsContent>
      )}
      {d?.live_checks && (
        <TabsContent value="live">
          <LiveChecks d={d} live={d.live_checks} />
        </TabsContent>
      )}
    </Tabs>
  );
}
