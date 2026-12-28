// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Check, TriangleAlert } from "lucide-react";
import { type ReactNode, useState } from "react";
import { Link } from "react-router-dom";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { post } from "../lib/api";
import { useCanEdit } from "../lib/auth";
import { copyText } from "../lib/clipboard";
import { rootCauseTitle } from "../lib/format";
import type { CauseInfo, Issue, LoopData, LoopJob } from "../lib/types";
import { AdminButton } from "./Access";
import { ErrorNote, Notice, Spinner } from "./ui";

const UNSURE = "unsure";

type Citation = NonNullable<NonNullable<Issue["root_cause"]>["citations"]>[number];

const CATEGORIES: Record<string, string> = { tool_call: "Tool call", codebase: "Codebase", prompt: "Prompt", knowledge_base: "Knowledge base" };
const SOURCES: Record<string, string> = { code: "Code", knowledge: "Knowledge document", prompt: "Agent prompt", transcript: "Conversation" };
/** A repository reference with its commit cut to 12 characters. */
const shortCommit = (repository: string) => repository.replace(/@([0-9a-f]{12})[0-9a-f]+$/, "@$1");

/** `path:start-end`; a quote not found in one exact place has no lines. */
function place(c: Citation): string {
  const name = c.source === "transcript" ? "transcript" : c.ref || c.source;
  return c.start_line === null ? name : `${name}:${c.start_line}${c.end_line === c.start_line ? "" : `-${c.end_line}`}`;
}

/** The analysis writes identifiers between single backticks: those read as code. All else stays plain text. */
function withCode(text: string): ReactNode {
  // split on a capturing group: the backticked spans are the odd parts
  return text.split(/(`[^`\n]+`)/).map((part, i) =>
    i % 2 ? (
      <code key={i} className="rounded bg-muted px-1 py-0.5 font-mono text-[0.92em] text-ink">
        {part.slice(1, -1)}
      </code>
    ) : (
      part
    ),
  );
}

function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <Button variant="outline" size="sm" onClick={async () => setCopied(await copyText(text))}>
      {copied ? "Copied" : "Copy"}
    </Button>
  );
}

function VerifiedBadge({ verified }: { verified: boolean }) {
  return (
    <Badge variant={verified ? "outline" : "warning"} className={verified ? "[&_svg]:text-emerald-700" : undefined}>
      {verified ? <Check aria-hidden /> : <TriangleAlert aria-hidden />}
      {verified ? "Verified" : "Unverified"}
    </Badge>
  );
}

function TranscriptLink({ id }: { id: string }) {
  return (
    <Link to={`/calls/${id}`} data-testid="issue-cause-citation-call" className="inline-flex min-h-6 items-center font-medium text-link hover:underline">
      Open conversation {id}
    </Link>
  );
}

/** What the analysis quotes: one block on screen at a time, a tab per place. The server looked each quote up and worked out
 * its lines, so an unverified one has no snippet, only the model's words. `detailed` is the Production loop's own tab for
 * them, which has the room to name the repository they were read from. */
export function Citations({ citations, repository, detailed }: { citations: Citation[]; repository?: string; detailed?: boolean }) {
  return (
    <Tabs defaultValue="0" className={detailed ? "gap-3" : "gap-2"} data-testid="issue-cause-citations">
      <TabsList className="flex flex-wrap justify-start" aria-label="Cited lines">
        {citations.map((c, i) => (
          <TabsTrigger key={i} value={String(i)} className="max-w-full flex-none truncate font-mono" data-testid="issue-cause-citation" title={place(c)}>
            {place(c)}
          </TabsTrigger>
        ))}
      </TabsList>
      {citations.map((c, i) => {
        const text = c.snippet ?? c.quote;
        return (
          <TabsContent key={i} value={String(i)} className={detailed ? "space-y-2.5" : "space-y-1.5"} data-testid="issue-cause-snippet" data-source={c.source} data-verified={c.verified ? "true" : "false"}>
            <div className="flex flex-wrap items-center gap-2 text-[12px] text-muted-foreground">
              <span className={detailed ? "font-medium text-ink" : undefined}>{SOURCES[c.source] ?? c.source}</span>
              <VerifiedBadge verified={c.verified} />
              {detailed && c.source === "code" && repository && <span className="font-mono text-[11.5px]">{shortCommit(repository)}</span>}
              {c.source === "transcript" && <TranscriptLink id={c.ref} />}
              <span className="ml-auto">
                <CopyButton text={text} />
              </span>
            </div>
            {!c.verified && <p className="text-[12px] text-muted-foreground">These words were not found in one exact place in {c.ref || "what the analysis read"}.</p>}
            <pre className={`scroll-thin overflow-auto border font-mono text-[12px] leading-relaxed text-ink ${detailed ? "max-h-96 rounded-lg border-border bg-muted/60 p-4" : "max-h-72 rounded-md border-line bg-muted p-3"} ${c.source === "code" ? "whitespace-pre" : "whitespace-pre-wrap"}`}>
              {text}
            </pre>
          </TabsContent>
        );
      })}
    </Tabs>
  );
}

/** The quotes of the analysis that come from conversations. They are speech, not code, so they read as one list. */
export function TranscriptMoments({ moments }: { moments: Citation[] }) {
  return (
    <section className="border-t border-line px-6 py-5">
      <h3 className="text-[13px] font-semibold text-ink">Cited transcript moments</h3>
      <ul className="mt-2 max-w-[72ch] divide-y divide-line">
        {moments.map((c, i) => (
          <li key={i} className="space-y-2 py-3" data-testid="issue-cause-snippet" data-source={c.source} data-verified={c.verified ? "true" : "false"}>
            <div className="flex flex-wrap items-center gap-2 text-[12px] text-muted-foreground">
              <VerifiedBadge verified={c.verified} />
              <TranscriptLink id={c.ref} />
              <span className="ml-auto">
                <CopyButton text={c.snippet ?? c.quote} />
              </span>
            </div>
            {!c.verified && <p className="text-[12px] text-muted-foreground">These words were not found in one exact place in conversation {c.ref}.</p>}
            <blockquote className="whitespace-pre-wrap rounded-lg bg-muted/40 px-4 py-2.5 text-[13px] leading-relaxed text-ink">{c.snippet ?? c.quote}</blockquote>
          </li>
        ))}
      </ul>
    </section>
  );
}

/** Why the issue happens and who should fix it, on request. Advice: it never changes what is drafted or released, so it
 * keeps its own state and errors, and works while another step runs. */
export function RootCause({ issue, agentId, causes, job, mode = "inline", quoted = [], onShowTranscripts, onShowSources, footerEnd }: {
  issue: Issue;
  agentId: number;
  causes: CauseInfo[];
  job: LoopJob | null;
  /** `inline` shows the evidence here; `summary` leaves it to the Production loop's tabs and ends in a footer bar */
  mode?: "inline" | "summary";
  /** `summary`: words another tab already quotes, not to be said twice */
  quoted?: string[];
  onShowTranscripts?: { open: () => void; count: number };
  onShowSources?: () => void;
  footerEnd?: ReactNode;
}) {
  const qc = useQueryClient();
  const canEdit = useCanEdit();
  const [wrong, setWrong] = useState(false);
  const [actual, setActual] = useState("");
  const url = `/agents/${agentId}/issues/${issue.id}/root-cause`;
  const onSuccess = (d: LoopData) => {
    setWrong(false);
    setActual("");
    qc.setQueryData(["agents", agentId, "loop"], d);
  };
  const analyse = useMutation({ mutationFn: () => post<LoopData>(url, {}), onSuccess });
  const review = useMutation({ mutationFn: (body: { correct: boolean; actual_cause?: string }) => post<LoopData>(`${url}/review`, body), onSuccess });

  const mine = !!job?.issue_ids?.includes(issue.id);
  const running = analyse.isPending || (job?.status === "running" && (mine || !!job.queued?.includes(issue.id)));
  const found = issue.root_cause;
  const info = causes.find((c) => c.cause === found?.cause);
  const label = (cause: string) => causes.find((c) => c.cause === cause)?.label ?? cause;
  const verdict = found?.review;
  const answered = !!found?.results.some((r) => r.cause);
  const citations = found?.citations ?? [];
  const unproven = found?.cause === "unknown" && found.reason.startsWith("Not enough evidence");
  const earlier = found?.past_reviews.at(-1);
  const summary = mode === "summary";
  const footer = (start: ReactNode) => (
    <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-3 px-6 py-4">
      <div className="flex min-w-0 flex-wrap items-center gap-x-4 gap-y-2">{start}</div>
      <div className="ml-auto flex flex-wrap items-center justify-end gap-3">{footerEnd}</div>
    </div>
  );
  if (!canEdit && !found && !running) return summary ? footer(null) : null; // a viewer cannot ask for one

  const analyseButton = (
    <AdminButton size="xs" variant={summary ? "ghost" : undefined} data-testid="issue-analyse-cause" busy={running} disabled={running} onClick={() => analyse.mutate()} aria-label={`Analyse the cause of ${rootCauseTitle(issue.id, issue.title)}`} title="Reads up to 3 of this issue's newest conversations, one model call each. It changes nothing in the loop.">
      {running ? "Analysing" : found ? "Analyse again" : "Analyse cause"}
    </AdminButton>
  );
  const category = found?.category && <Badge variant="secondary" data-testid="issue-cause-category" data-category={found.category}>{CATEGORIES[found.category] ?? found.category}</Badge>;
  const causeLabel = found && <span className="font-display text-[15px] font-semibold text-ink" data-testid="issue-cause-label">{unproven ? "Not enough evidence" : label(found.cause)}</span>;
  const notPrompt = info && !info.prompt_fixable && found?.cause !== "unknown";
  const evidence = found?.evidence && !citations.some((c) => c.quote === found.evidence) && !quoted.some((q) => q.includes(found.evidence)) ? found.evidence : "";
  const nextStep = found?.next_step && <p><span className="font-medium text-ink">Next step:</span> {withCode(found.next_step)}</p>;
  const readFrom = found && found.results.length > 0 && (
    <p className="flex flex-wrap items-center gap-x-2 text-[12px] text-muted-foreground" data-testid="issue-cause-conversations">
      <span>Read from</span>
      {found.results.map((r) => (
        <Link key={r.call_id} to={`/calls/${r.call_id}`} className="inline-flex min-h-6 items-center font-medium text-link hover:underline">
          conversation {r.call_id}
        </Link>
      ))}
      {!summary && found.repository && <span className="font-mono">and code {shortCommit(found.repository)}</span>}
    </p>
  );
  // nothing to judge when the model answered for none of the conversations
  const reviewRow = answered && (canEdit || verdict) && (
    <div className="flex flex-wrap items-center gap-2 text-[12px] text-zinc-500" data-testid="issue-cause-review" data-verdict={verdict ? (verdict.correct ? "right" : "wrong") : undefined}>
      <span>
        {verdict
          ? `Marked ${verdict.correct ? "right" : "wrong"} by ${verdict.by}${verdict.actual_cause ? `. Actual cause: ${label(verdict.actual_cause)}` : ""}`
          : `Is this the right cause?${earlier ? ` An earlier analysis (${label(earlier.cause)}) was marked ${earlier.correct ? "right" : "wrong"}.` : ""}`}
      </span>
      <AdminButton size="xs" data-testid="issue-cause-right" disabled={running || review.isPending} onClick={() => review.mutate({ correct: true })}>Right</AdminButton>
      <AdminButton size="xs" data-testid="issue-cause-wrong" disabled={running || review.isPending} aria-expanded={wrong} onClick={() => setWrong(!wrong)}>Wrong</AdminButton>
    </div>
  );
  const wrongForm = canEdit && answered && wrong && found && (
    <div className="flex flex-wrap items-center gap-2">
      {/* an item of the shadcn select cannot have an empty value, so "not sure" has a word for one */}
      <Select value={actual || UNSURE} onValueChange={(v) => setActual(v === UNSURE ? "" : v)}>
        <SelectTrigger className="w-[260px]" data-testid="issue-cause-actual" aria-label="The actual cause">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value={UNSURE}>Not sure what it was</SelectItem>
          {causes.filter((c) => c.cause !== found.cause && c.cause !== "unknown").map((c) => <SelectItem key={c.cause} value={c.cause}>{c.label}</SelectItem>)}
        </SelectContent>
      </Select>
      <Button variant="outline" size="sm" data-testid="issue-cause-wrong-submit" aria-busy={review.isPending || undefined} disabled={running || review.isPending} onClick={() => review.mutate({ correct: false, ...(actual ? { actual_cause: actual } : {}) })}>
        {review.isPending && <Spinner />}
        Mark wrong
      </Button>
    </div>
  );
  const problems = (
    <>
      {mine && !running && job?.status === "failed" && <Notice tone="amber" className="mt-2" testId="issue-cause-error">The analysis failed: {job.error || "unknown error"}</Notice>}
      <ErrorNote error={analyse.error ?? review.error} className="mt-2" />
    </>
  );
  const attributes = { "data-testid": "issue-root-cause", "data-cause": found?.cause, "data-running": running ? "true" : "false" };

  if (summary) {
    const sources = citations.filter((c) => c.source !== "transcript");
    const files = [...new Set(sources.map((c) => c.ref || c.source))];
    const unconnected = found?.category === "codebase" && !found.repository && !citations.some((c) => c.source === "code");
    return (
      <section {...attributes}>
        <div className="border-b border-line px-6 py-5">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
            {category}
            {found ? <h3 className="min-w-0">{causeLabel}</h3> : <h3 className="font-display text-[15px] font-semibold text-ink">Cause not analysed yet</h3>}
            {info && <span className="text-[12px] text-muted-foreground">Who fixes it: {info.owner}</span>}
            <span className="ml-auto">{analyseButton}</span>
          </div>
          {found && (
            <div className="mt-3 max-w-[68ch] space-y-3 text-[13px] leading-relaxed text-zinc-700">
              {found.reason && <p>{withCode(found.reason)}</p>}
              {evidence && (
                <div data-testid="issue-cause-evidence" data-verified={found.evidence_verified ? "true" : "false"}>
                  <blockquote className="whitespace-pre-wrap rounded-lg bg-muted/40 px-4 py-2.5 text-ink">“{evidence}”</blockquote>
                  {!found.evidence_verified && <p className="mt-1 text-[12px] text-amber-700">Unverified: this quote is not in what the analysis read, word for word.</p>}
                </div>
              )}
              {notPrompt && (
                <p className="flex items-center gap-2 text-amber-700" data-testid="issue-cause-not-prompt">
                  <TriangleAlert className="size-3.5 shrink-0" aria-hidden />
                  A prompt change probably won't fix this.
                </p>
              )}
              {nextStep}
              {unconnected && (
                <p className="text-[12px] text-muted-foreground">
                  <Link to="/settings/integrations" className="text-link hover:underline">Connect a repository in Settings</Link> to pinpoint exact code lines.
                </p>
              )}
            </div>
          )}
          {(onShowTranscripts || onShowSources) && (
            <div className="mt-4 flex flex-wrap gap-2">
              {onShowTranscripts && (
                <Button variant="outline" onClick={onShowTranscripts.open}>
                  View failed transcripts
                  {onShowTranscripts.count > 0 && <span className="tabular-nums text-muted-foreground">{onShowTranscripts.count}</span>}
                </Button>
              )}
              {onShowSources && (
                <Button variant="outline" className="max-w-full" onClick={onShowSources}>
                  Inspect code &amp; sources
                  <span className="tabular-nums text-muted-foreground">{sources.length}</span>
                  <span className="truncate font-mono text-[11.5px] font-normal text-muted-foreground">
                    {files.slice(0, 3).join(", ")}
                    {files.length > 3 ? ` +${files.length - 3}` : ""}
                  </span>
                </Button>
              )}
            </div>
          )}
          {problems}
        </div>
        {footer(
          <>
            {reviewRow}
            {readFrom}
            {wrongForm}
          </>,
        )}
      </section>
    );
  }

  return (
    <div className="mt-4 border-t border-line pt-3" {...attributes}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="kicker">Root cause</h3>
        {analyseButton}
      </div>
      {found && (
        <div className="mt-2 space-y-2 text-[13px] leading-relaxed text-zinc-700">
          <p className="flex flex-wrap items-center gap-x-2 gap-y-1">
            {category}
            {causeLabel}
            {info && <span className="text-zinc-500">Who fixes it: {info.owner}</span>}
          </p>
          {notPrompt && (
            <p className="font-medium text-amber-700" data-testid="issue-cause-not-prompt">A prompt change probably won't fix this.</p>
          )}
          {found.reason && <p>{withCode(found.reason)}</p>}
          {evidence && (
            <div className="border-l-2 border-zinc-200 pl-3" data-testid="issue-cause-evidence" data-verified={found.evidence_verified ? "true" : "false"}>
              <blockquote className="whitespace-pre-wrap text-ink">“{evidence}”</blockquote>
              {!found.evidence_verified && <p className="text-[12px] text-amber-700">Unverified: this quote is not in what the analysis read, word for word.</p>}
            </div>
          )}
          {citations.length > 0 && <Citations key={found.analysed_at} citations={citations} />}
          {nextStep}
          {readFrom}
          {reviewRow}
          {wrongForm}
        </div>
      )}
      {problems}
    </div>
  );
}
