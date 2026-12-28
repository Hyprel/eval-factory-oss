// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useQuery } from "@tanstack/react-query";
import { Activity } from "lucide-react";
import { useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { get } from "../lib/api";
import { fmtMs, fmtNumber, fmtRelative, plural } from "../lib/format";
import type { SpansResponse, TracePage, TraceRow } from "../lib/types";
import { Waterfall } from "./TraceView";
import { Button, Card, CopyButton, EmptyState, Pill, QueryState, Select, TableSkeleton, cx } from "./ui";

const SOURCES: [string, string][] = [
  ["otel", "Production"],
  ["eval", "Eval"],
  ["loop", "Loop"],
  ["replay", "Replay"],
  ["simulate", "Simulate"],
  ["insights", "Insights"],
  ["harvester", "Harvester"],
  ["platform", "Platform"],
];
const LABEL: Record<string, string> = Object.fromEntries(SOURCES);

/** Human label for a trace source; unknown sources are capitalised. */
function sourceLabel(s: string) {
  return LABEL[s] ?? s.charAt(0).toUpperCase() + s.slice(1);
}

function AgentLink({ t }: { t: TraceRow }) {
  return (
    <Link to={`/agents/${t.agent_id}?tab=traces`} className="font-medium text-link hover:underline">
      {t.agent_name ?? `Agent ${t.agent_id}`}
    </Link>
  );
}

function TraceItem({ t, active, showAgent, onOpen }: { t: TraceRow; active: boolean; showAgent: boolean; onOpen: () => void }) {
  const meta = [fmtRelative(t.started_at), `${plural(t.llm_calls, "model call")} · ${plural(t.tool_calls, "tool")}`, t.tokens > 0 && `${fmtNumber(t.tokens)} tok`].filter(Boolean);
  const conversation = t.call_id != null && t.call_title ? `#${t.call_id} · ${t.call_title}` : "";
  return (
    <li className={cx("border-b border-line last:border-0", active ? "bg-accent-50" : "hover:bg-zinc-50")}>
      <button type="button" onClick={onOpen} className="block w-full px-3.5 py-2 text-left">
        <div className="flex items-center gap-2">
          <span className={cx("min-w-0 flex-1 truncate font-mono text-[12px]", t.errors ? "text-red-700" : "text-ink")} title={t.name}>{t.name}</span>
          {t.errors > 0 && <Pill tone="red" dot size="sm">{plural(t.errors, "error")}</Pill>}
          <Pill tone="grey" size="sm">{sourceLabel(t.source)}</Pill>
          <span className="num w-16 shrink-0 text-right text-[12px] text-zinc-600">{fmtMs(t.duration_ms)}</span>
        </div>
        <div className="mt-0.5 truncate text-[11.5px] text-zinc-500">{meta.join(" · ")}</div>
      </button>
      {(conversation || (showAgent && t.agent_id != null)) && (
        <div className="-mt-1.5 px-3.5 pb-2 text-[11.5px]">
          {conversation && (
            <Link to={`/calls/${t.call_id}`} title={conversation} data-testid="trace-conversation" className="block truncate text-link hover:underline">
              {conversation}
            </Link>
          )}
          {showAgent && t.agent_id != null && (
            <div className="truncate">
              <AgentLink t={t} />
            </div>
          )}
        </div>
      )}
    </li>
  );
}

function TraceDetail({ traceId, trace }: { traceId: string; trace: TraceRow | undefined }) {
  const q = useQuery({
    queryKey: ["traces", traceId],
    queryFn: () => get<SpansResponse>(`/traces/${encodeURIComponent(traceId)}`),
    retry: false,
  });
  return (
    <Card
      title={<span className="font-mono text-[13px]">{trace?.name ?? "Trace"}</span>}
      subtitle={
        <span className="flex items-center gap-2">
          <span className="truncate font-mono text-[11.5px]">{traceId}</span>
          <CopyButton text={traceId} />
        </span>
      }
      actions={
        trace && (
          <span className="flex items-center gap-3 text-[12.5px]">
            <Pill tone="grey" size="sm">{sourceLabel(trace.source)}</Pill>
            {trace.agent_id != null && <AgentLink t={trace} />}
            {trace.call_id != null && (
              <Link to={`/calls/${trace.call_id}`} className="font-medium text-link hover:underline">
                Open conversation
              </Link>
            )}
          </span>
        )
      }
      pad={false}
    >
      <QueryState query={q} label="Loading the trace">{(d) => <Waterfall data={d} empty="This trace has no spans." />}</QueryState>
    </Card>
  );
}

/** Every traced model and tool call, project-wide or for one agent, with a waterfall of the one opened (`?trace=`). */
export function Traces({ agentId }: { agentId?: number }) {
  const [params, setParams] = useSearchParams();
  const open = params.get("trace");
  const [source, setSource] = useState("");
  const [errors, setErrors] = useState(false);
  // Pages go by `before`: the stack holds the cursor of every page we came through.
  const [cursors, setCursors] = useState<(string | null)[]>([null]);
  const cursor = cursors[cursors.length - 1];

  const list = useQuery({
    queryKey: ["traces", "list", agentId ?? null, cursor, source, errors],
    queryFn: () => get<TracePage>("/traces", { agent_id: agentId ?? null, before: cursor, source: source || null, errors: errors || null, limit: 50 }),
  });
  const reset = () => setCursors([null]);
  const select = (id: string) => {
    const next = new URLSearchParams(params);
    next.set("trace", id);
    setParams(next, { replace: true });
  };
  const filtered = !!(source || errors);
  const empty = agentId
    ? "Traces appear when your agent sends OTLP to /v1/traces, or when the platform scores, replays or simulates its conversations."
    : "Traces appear when your agents send OTLP to /v1/traces, when the platform scores, replays or simulates conversations, and when insights run.";

  return (
    <div className="grid grid-cols-1 items-start gap-4 lg:grid-cols-12">
      <Card
        className="lg:col-span-5"
        title="Traces"
        subtitle="Newest first."
        pad={false}
        actions={
          <>
            <Select className="h-7 text-[12px]" value={source} onChange={(e) => { setSource(e.target.value); reset(); }} aria-label="Source">
              <option value="">All</option>
              {SOURCES.map(([v, l]) => (
                <option key={v} value={v}>{l}</option>
              ))}
            </Select>
            <label className="inline-flex items-center gap-1.5 text-[12px] text-zinc-600">
              <input type="checkbox" checked={errors} onChange={(e) => { setErrors(e.target.checked); reset(); }} />
              Errors only
            </label>
          </>
        }
      >
        <QueryState query={list} skeleton={<TableSkeleton rows={8} columns={2} />}>
          {(d) =>
            d.items.length === 0 ? (
              <EmptyState icon={Activity} title={filtered ? "Nothing matches" : "No traces yet"} compact>
                {filtered ? "No trace matches these filters. Clear them to see everything." : empty}
              </EmptyState>
            ) : (
              <>
                <ul className="scroll-thin max-h-[72vh] overflow-y-auto">
                  {d.items.map((t) => (
                    <TraceItem key={t.trace_id} t={t} active={open === t.trace_id} showAgent={!agentId} onOpen={() => select(t.trace_id)} />
                  ))}
                </ul>
                {(cursors.length > 1 || d.next_before) && (
                  <div className="flex items-center justify-between border-t border-line px-3.5 py-2 text-[12px] text-zinc-500">
                    <Button size="sm" disabled={cursors.length <= 1} onClick={() => setCursors(cursors.slice(0, -1))}>
                      Newer
                    </Button>
                    <span className="tabular-nums">Page {cursors.length}</span>
                    <Button size="sm" disabled={!d.next_before} onClick={() => setCursors([...cursors, d.next_before])}>
                      Older
                    </Button>
                  </div>
                )}
              </>
            )
          }
        </QueryState>
      </Card>
      <div className="lg:col-span-7">
        {open ? (
          <TraceDetail key={open} traceId={open} trace={list.data?.items.find((t) => t.trace_id === open)} />
        ) : (
          <Card>
            <EmptyState icon={Activity} title="Pick a trace" compact>
              Open a trace to see its spans as a waterfall: model calls, tool calls, tokens and errors.
            </EmptyState>
          </Card>
        )}
      </div>
    </div>
  );
}
