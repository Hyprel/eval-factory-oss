// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useMutation, useQuery } from "@tanstack/react-query";
import { ChevronRight, Play, RotateCcw } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { get, post } from "../../lib/api";
import { fmtPct, fmtRelative, plural } from "../../lib/format";
import { useCalls } from "../../lib/hooks";
import type { components } from "../../lib/api.gen";
import type { CallBrief, JudgeMessage, Metric, PreviewResponse, PromptPreview } from "../../lib/types";
import { CodeBlock, ErrorNote, Loading, Notice, cx } from "../ui";
import { TryItRows } from "./TryItResults";
import { changesAnswer, judged } from "./form";
import { type TryRow, agreement, comparisonSummary, fromComparison, fromPreview, previewSummary } from "./tryItRows";

type Schemas = components["schemas"];

/** The server takes this many conversations in one run. */
const MOST = 50;

type Show = "all" | "passed" | "failed" | "none" | "labelled";

const price = (cost: number | null) => (cost === null ? "price not known" : cost === 0 ? "no cost" : cost < 0.01 ? "under $0.01" : `about $${cost.toFixed(2)}`);

/** The value once it has stopped changing: the estimate is not asked for on every key press. */
function useSettled<T>(value: T, ms: number): T {
  const [settled, setSettled] = useState(value);
  useEffect(() => {
    const t = window.setTimeout(() => setSettled(value), ms);
    return () => window.clearTimeout(t);
  }, [value, ms]);
  return settled;
}

/** The conversations of one run, the definition it ran and the saved one it was compared with, so Retry sends that run again and nothing newer. */
interface Run {
  body: Record<string, unknown>;
  saved: Record<string, unknown>;
  ids: number[];
}

/**
 * A saved metric is compared with the draft in the editor (`saved` is what it is compared with; `edited`: the draft
 * differs from it at all, even where no result could change); a new one, with nothing to compare against, is previewed. Both answers become the
 * same rows (tryItRows.ts).
 */
export function TryIt({ metricId, body, isCode, edited, saved }: { metricId: number | null; body: Record<string, unknown>; isCode: boolean; edited: boolean; saved: Record<string, unknown> }) {
  const comparing = metricId !== null;
  const changed = edited && changesAnswer(saved, body);
  const calls = useCalls();
  const [picked, setPicked] = useState<Set<number>>(new Set());
  const [seen, setSeen] = useState<{ title: string; messages: JudgeMessage[] } | null>(null);
  const [seeing, setSeeing] = useState<string | null>(null);

  const bodyKey = useMemo(() => JSON.stringify(body), [body]);
  const ids = useMemo(() => [...picked], [picked]);
  const n = ids.length;

  const preview = useMutation({
    mutationFn: (r: Run) => post<PreviewResponse>("/metrics/preview", { metric: r.body, call_ids: r.ids }),
  });
  const start = useMutation({
    mutationFn: (r: Run) => post<{ run_id: number }>("/metrics/compare", { metric_id: metricId, draft: r.body, call_ids: r.ids }),
  });
  const last = comparing ? start.variables : preview.variables;
  const sent = last?.ids.length ?? 0;
  const runId = start.data?.run_id;
  const comparison = useQuery({
    queryKey: ["try-it", "compare", runId],
    queryFn: () => get<Schemas["Comparison"]>(`/metrics/compare/${runId}`),
    enabled: runId !== undefined,
    staleTime: Infinity,
    // a request that failed says nothing about the run: ask until the server says how it ended
    refetchInterval: (q) => (q.state.data?.status === "done" || q.state.data?.status === "failed" ? false : 1000),
  });
  const send = (r: Run) => (comparing ? start.mutate(r) : preview.mutate(r));
  const retry = () => last && send(last);

  const settledBody = useSettled(bodyKey, 500);
  const estimate = useQuery({
    queryKey: ["try-it", "estimate", metricId, settledBody, ids],
    queryFn: () => post<Schemas["Estimate"]>("/metrics/compare/estimate", { metric_id: metricId, draft: JSON.parse(settledBody), call_ids: ids }),
    enabled: comparing && changed && n > 0 && settledBody === bodyKey, // never for a draft already typed past
    retry: false,
  });

  const judgeView = useMutation({
    mutationFn: (row: TryRow) => post<PromptPreview>("/metrics/render-prompt", { metric: body, call_id: row.callId }),
    onMutate: (row) => setSeeing(`${row.target}:${row.callId}`),
    onSettled: () => setSeeing(null),
  });

  const nameOf = (row: TryRow): string => {
    const c = calls.data?.find((x) => x.id === row.callId);
    return c?.title || c?.external_id || `Call ${row.callId}`;
  };

  const finished = comparison.data?.status === "done" ? comparison.data : undefined;
  const running = preview.isPending || start.isPending || (runId !== undefined && comparison.data?.status !== "done" && comparison.data?.status !== "failed");
  const unread = running && (comparison.failureCount > 0 || comparison.errorUpdatedAt > comparison.dataUpdatedAt);
  const rows = comparing ? (finished ? fromComparison(finished) : undefined) : preview.data ? fromPreview(preview.data) : undefined;
  const summary = rows && (comparing ? comparisonSummary(rows, finished?.summary.total ?? sent) : previewSummary(rows));
  const agrees = rows && comparing ? agreement(rows) : null;
  // a later edit that cannot change an answer (its category, its role) leaves the results true
  const ranThis = !!last && !changesAnswer(last.body, body);
  const stale = !!rows && !ranThis;
  const nowSaved = !!rows && comparing && ranThis && !changed;
  const earlierPicks = !!rows && !!last && (last.ids.length !== n || last.ids.some((id) => !picked.has(id)));
  const nothingToRun = comparing && !changed;
  // once another version is saved, the same run would be compared with that one, at a cost nobody was shown
  const canRetry = !running && !nothingToRun && !!last && !changesAnswer(last.saved, saved);
  const priced = !comparing || (settledBody === bodyKey && !!estimate.data);

  return (
    <section className="card" data-testid="metric-try-it">
      <header className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 border-b border-line px-3.5 py-2.5">
        <h2 className="text-[16px] font-semibold tracking-[-0.02em]">{comparing ? "Did your edit help?" : "Try it"}</h2>
        <span className="text-[12px] text-muted-foreground">Runs the definition on the left as it is now. Nothing is saved.</span>
      </header>

      {/* the answer comes first: the controls below it are for the next run */}
      {rows && summary && (
        <div className="border-b border-line" data-testid="try-it-results" data-count={rows.length}>
          <div className="space-y-1 px-3.5 py-3">
            <p className="font-display text-[16px] font-semibold tracking-[-0.02em] text-ink" data-testid="try-it-summary">
              {summary.text}
            </p>
            {agrees && <p className="text-[12.5px] text-muted-foreground">{agrees}</p>}
            {!comparing && preview.data && <Agreement data={preview.data} />}
            {summary.notCompared > 0 && (
              <p className="flex flex-wrap items-center gap-x-2 text-[12.5px] text-amber-700">
                {summary.notCompared} could not be {comparing ? "compared" : "judged"}: a judge error or no value. {summary.notCompared === 1 ? "It counts" : "They count"} neither way.
                <Button variant="link" size="sm" data-testid="try-it-retry" className="h-auto px-0" disabled={!canRetry} onClick={retry}>
                  Retry
                </Button>
              </p>
            )}
          </div>
          {stale && (
            <Notice tone="amber" className="mx-3.5 mb-2.5" testId="try-it-stale">
              The definition has changed since these results.{nothingToRun ? "" : " Run again to see the effect."}
            </Notice>
          )}
          {nowSaved && (
            <p className="px-3.5 pb-2.5 text-[12.5px] text-muted-foreground" data-testid="try-it-saved">
              These results are for the version just saved.
            </p>
          )}
          {earlierPicks && (
            <p className="px-3.5 pb-2.5 text-[12.5px] text-muted-foreground" data-testid="try-it-earlier-picks">
              These results are for the conversations picked before, not the ones ticked now.
            </p>
          )}
          <div className="border-t border-line">
            <TryItRows
              rows={rows}
              nameOf={nameOf}
              judgeView={isCode ? undefined : { busy: judgeView.isPending, seeing, open: (row) => judgeView.mutate(row, { onSuccess: (d) => setSeen({ title: nameOf(row), messages: d.messages }) }) }}
            />
          </div>
        </div>
      )}

      <div className="space-y-3 p-3.5">
        {!rows && (
          <p className="text-[12.5px] text-muted-foreground">
            {comparing ? "Run it on conversations you pick. You will see only the ones where the answer changes." : "Run it on conversations you pick, before you create it."}
          </p>
        )}
        <Picker metricId={metricId} calls={calls} picked={picked} setPicked={setPicked} />
        <div className="flex flex-wrap items-center gap-3">
          <Button data-testid="try-it-run" disabled={n === 0 || nothingToRun || running || !priced} onClick={() => send({ body, saved, ids })}>
            <Play />
            {running ? `Running on ${plural(sent, "conversation")}` : `Run on ${plural(n, "conversation")}`}
          </Button>
          {nothingToRun ? (
            <span className="text-[12px] text-muted-foreground">
              {edited ? "Your edits cannot change an answer or a pass or fail, so there is nothing to compare." : "There is no draft to compare. Change the metric on the left, then run it."}
            </span>
          ) : n === 0 ? (
            <span className="text-[12px] text-muted-foreground">Tick at least one conversation.</span>
          ) : (
            <span className="text-[12px] text-muted-foreground" data-testid="try-it-estimate">
              {!comparing ? (
                isCode && body.type !== "extract_code" ? (
                  "No model calls: the code runs here."
                ) : (
                  `${judged(body as Pick<Metric, "type" | "trigger">, n).replace(/^u/, "U")}, each using one or more model calls.`
                )
              ) : priced && estimate.data ? (
                estimate.data.model_calls === 0 ? (
                  "No model calls."
                ) : (
                  `About ${plural(estimate.data.model_calls, "model call")}, ${price(estimate.data.cost_usd)}. It can take more if the judge looks things up.`
                )
              ) : estimate.isError ? (
                <>
                  The model calls and cost could not be worked out.{" "}
                  <Button variant="link" size="sm" data-testid="try-it-estimate-retry" className="h-auto px-0" onClick={() => void estimate.refetch()}>
                    Try again
                  </Button>
                </>
              ) : (
                "Counting the model calls…"
              )}
            </span>
          )}
        </div>
        {comparing && changed && n > 0 && estimate.data?.prompt && (
          <Collapsible>
            <CollapsibleTrigger asChild>
              <Button variant="link" size="sm" data-testid="try-it-prompt-toggle" className="group h-auto px-0">
                <ChevronRight className="transition-transform group-data-[state=open]:rotate-90" />
                See the exact prompt
              </Button>
            </CollapsibleTrigger>
            <CollapsibleContent className="mt-1.5">
              <p className="mb-1 text-[12px] text-muted-foreground">What the judge is sent about the first conversation, for your draft.</p>
              <CodeBlock className="max-h-64" testId="try-it-prompt">
                {estimate.data.prompt}
              </CodeBlock>
            </CollapsibleContent>
          </Collapsible>
        )}
        {comparing && changed && n > 0 && <ErrorNote error={estimate.error} />}
        <ErrorNote error={comparing ? start.error : preview.error} />
        <ErrorNote error={judgeView.error} />
        {running && comparison.data && (
          <p role="status" className="text-[12.5px] text-muted-foreground">
            Compared {comparison.data.rows.length} of {plural(comparison.data.summary.total, "conversation")}…
          </p>
        )}
        {unread && (
          <p role="status" className="text-[12.5px] text-amber-700" data-testid="try-it-unread">
            The progress of this run could not be read. Trying again.
          </p>
        )}
        {comparison.data?.status === "failed" && <NotCompared why={comparison.data.error || "The run stopped before it finished."} onRetry={retry} disabled={!canRetry} />}
      </div>

      <Dialog open={!!seen} onOpenChange={(open) => !open && setSeen(null)}>
        <DialogContent data-testid="judge-view-dialog" className="max-w-4xl">
          <DialogHeader>
            <DialogTitle>What the judge sees</DialogTitle>
            <DialogDescription>{seen && `The exact messages sent to the judge model for “${seen.title}”, with every variable filled in.`}</DialogDescription>
          </DialogHeader>
          <div className="min-w-0 space-y-3">
            {(seen?.messages ?? []).map((m, i) => (
              <div key={i}>
                <div className="mb-1 kicker">{m.role}</div>
                <CodeBlock className="max-h-[52vh]" testId="judge-view-message">
                  {typeof m.content === "string" ? m.content : JSON.stringify(m.content, null, 2)}
                </CodeBlock>
              </div>
            ))}
          </div>
        </DialogContent>
      </Dialog>
    </section>
  );
}

function NotCompared({ why, onRetry, disabled }: { why: string; onRetry: () => void; disabled?: boolean }) {
  return (
    <div role="alert" className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-amber-200 bg-amber-50 px-2.5 py-2 text-[12.5px] text-amber-900">
      <span className="min-w-0 break-words">Not compared. {why}</span>
      <Button variant="outline" size="sm" data-testid="try-it-retry" disabled={disabled} onClick={onRetry}>
        <RotateCcw />
        Retry
      </Button>
    </div>
  );
}

/** Choose conversations by words or result; at most the number one run takes. */
function Picker({ metricId, calls, picked, setPicked }: { metricId: number | null; calls: ReturnType<typeof useCalls>; picked: Set<number>; setPicked: (p: Set<number>) => void }) {
  const [search, setSearch] = useState("");
  const [show, setShow] = useState<Show>("all");
  const labels = useQuery({
    queryKey: ["metrics", metricId, "feedback"],
    queryFn: () => get<Schemas["FeedbackResponse"]>(`/metrics/${metricId}/feedback`),
    enabled: metricId !== null && show === "labelled",
  });
  const all = calls.data ?? [];
  const labelled = new Set((labels.data?.labels ?? []).map((l) => l.call_log_id));
  const words = search.trim().toLowerCase();
  const fits: Record<Show, (c: CallBrief) => boolean> = {
    all: () => true,
    passed: (c) => c.success === true,
    failed: (c) => c.success === false,
    none: (c) => c.success === null || c.success === undefined,
    labelled: (c) => labelled.has(c.id),
  };
  const listed = all.filter((c) => fits[show](c) && (!words || `${c.title ?? ""} ${c.external_id} ${c.agent_name ?? ""}`.toLowerCase().includes(words)));
  const full = picked.size >= MOST;
  const toggle = (id: number, on: boolean) => {
    const next = new Set(picked);
    if (on) next.add(id);
    else next.delete(id);
    setPicked(next);
  };

  if (calls.isLoading) return <Loading />;
  if (calls.isError) return <ErrorNote error={calls.error} />;
  if (!all.length)
    return (
      <p className="rounded-md border border-line px-3 py-6 text-center text-[12.5px] text-muted-foreground">
        No conversations yet.{" "}
        <Link to="/calls" className="font-medium text-link hover:underline">
          Send or sync conversations
        </Link>{" "}
        to try metrics on real traffic.
      </p>
    );
  return (
    <div className="space-y-2">
      <div className="flex gap-2">
        <Input type="search" data-testid="try-it-search" aria-label="Search conversations" placeholder="Search conversations" value={search} onChange={(e) => setSearch(e.target.value)} />
        <Select value={show} onValueChange={(v) => setShow(v as Show)}>
          <SelectTrigger className="w-44 shrink-0" data-testid="try-it-filter" aria-label="Show conversations">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="all">Any result</SelectItem>
            <SelectItem value="failed">Failed</SelectItem>
            <SelectItem value="passed">Passed</SelectItem>
            <SelectItem value="none">No outcome</SelectItem>
            {metricId !== null && <SelectItem value="labelled">Labelled by a person</SelectItem>}
          </SelectContent>
        </Select>
      </div>
      {show === "labelled" && <ErrorNote error={labels.error} />}
      <div className="scroll-thin max-h-52 overflow-y-auto rounded-md border border-line">
        <div className="sticky top-0 z-[1] flex flex-wrap items-center justify-between gap-2 border-b border-line bg-panel px-2.5 py-1 text-[11.5px] text-muted-foreground">
          <span>
            {plural(listed.length, "conversation")}, newest first
            {picked.size > 0 && ` · ${picked.size} picked${full ? " (the most one run takes)" : ""}`}
          </span>
          <span className="flex gap-2.5">
            <Button variant="link" size="sm" data-testid="try-it-select-all" className="h-auto px-0 text-[11.5px]" onClick={() => setPicked(new Set(listed.slice(0, MOST).map((c) => c.id)))}>
              Select all
            </Button>
            <Button variant="link" size="sm" data-testid="try-it-clear" className="h-auto px-0 text-[11.5px]" onClick={() => setPicked(new Set())}>
              Clear
            </Button>
          </span>
        </div>
        {listed.map((c) => (
          <label key={c.id} data-testid="try-it-call" data-call-id={c.id} className={cx("flex items-center gap-2 border-b border-line px-2.5 py-1.5 last:border-b-0 hover:bg-accent", !(full && !picked.has(c.id)) && "cursor-pointer")}>
            <Input
              type="checkbox"
              data-testid="try-it-call-checkbox"
              aria-label={`Try on ${c.external_id || `call ${c.id}`}${c.agent_name ? ` (${c.agent_name})` : ""}`}
              className="size-3.5 shrink-0 p-0 accent-[var(--color-accent-600)]"
              checked={picked.has(c.id)}
              disabled={full && !picked.has(c.id)}
              onChange={(e) => toggle(c.id, e.target.checked)}
            />
            <span className="min-w-0 flex-1">
              <span className="block truncate text-[12.5px] text-ink">{c.title || c.external_id || `call ${c.id}`}</span>
              <span className="block truncate text-[11.5px] text-muted-foreground">
                <span className="font-mono">{c.external_id || `call ${c.id}`}</span>
                <span> · {c.agent_name || "no agent"}</span>
              </span>
            </span>
            <span className="num shrink-0 whitespace-nowrap text-right text-muted-foreground">{fmtRelative(c.call_started_at ?? c.created_at)}</span>
          </label>
        ))}
        {!listed.length && <p className="px-3 py-4 text-center text-[12.5px] text-muted-foreground">{show === "labelled" && labels.isLoading ? "Loading…" : "No conversation matches."}</p>}
      </div>
    </div>
  );
}

function Agreement({ data }: { data: PreviewResponse }) {
  if (data.agreement === null || data.agreement === undefined) return null;
  const tone = data.agreement >= 0.8 ? "text-emerald-700" : data.agreement >= 0.5 ? "text-amber-700" : "text-red-700";
  return (
    <p className="text-[12.5px] text-muted-foreground">
      Agreement with human labels: <span className={cx("font-semibold", tone)}>{fmtPct(data.agreement)}</span> ({plural(data.labelled, "labelled call")})
    </p>
  );
}
