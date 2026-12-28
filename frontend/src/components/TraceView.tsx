// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useQuery } from "@tanstack/react-query";
import { ChevronRight } from "lucide-react";
import { Fragment, useMemo, useState } from "react";
import { get } from "../lib/api";
import { fmtMs, fmtNumber, plural, pretty } from "../lib/format";
import type { Span, SpansResponse } from "../lib/types";
import { CodeBlock, QueryState, cx } from "./ui";

const KIND_TONE: Record<string, { bar: string; chip: string }> = {
  llm: { bar: "bg-bright", chip: "!border-accent-200 !text-link" },
  generation: { bar: "bg-bright", chip: "!border-accent-200 !text-link" },
  tool: { bar: "bg-amber-500", chip: "!border-amber-200 !text-amber-700" },
  retriever: { bar: "bg-emerald-500", chip: "!border-emerald-200 !text-emerald-700" },
  embedding: { bar: "bg-emerald-500", chip: "!border-emerald-200 !text-emerald-700" },
};
const toneFor = (kind: string) => KIND_TONE[(kind || "").toLowerCase()] ?? { bar: "bg-zinc-400", chip: "" };
const isError = (s: Span) => /error|fail/i.test(s.status ?? "");

const hasValue = (v: unknown) => v !== undefined && v !== null && v !== "" && !(typeof v === "object" && Object.keys(v as object).length === 0);
const show = (v: unknown) => (typeof v === "string" ? v : pretty(v));

function SpanDetail({ span }: { span: Span }) {
  const parts: [string, unknown][] = [
    ["Input", span.input],
    ["Output", span.output],
    ["Attributes", span.attributes],
  ];
  const any = parts.some(([, v]) => hasValue(v)) || !!span.status_message;
  return (
    <div className="space-y-2.5 border-b border-zinc-100 bg-zinc-50 px-3.5 py-3">
      {span.status_message && <div className={cx("text-[12px]", isError(span) ? "text-red-700" : "text-zinc-600")}>{span.status_message}</div>}
      {parts.map(([label, value]) =>
        hasValue(value) ? (
          <div key={label}>
            <div className="kicker mb-1">{label}</div>
            <CodeBlock className="max-h-64 text-[11px]">{show(value)}</CodeBlock>
          </div>
        ) : null,
      )}
      {!any && <div className="text-[12px] text-zinc-500">This span carries no input, output or attributes.</div>}
      <div className="text-[11.5px] tabular-nums text-zinc-400">
        span {span.span_id}
        {span.parent_span_id ? ` · parent ${span.parent_span_id}` : " · root"}
      </div>
    </div>
  );
}

/** Waterfall of the spans recorded for one conversation. */
export function TraceView({ callId }: { callId: number }) {
  const spans = useQuery({ queryKey: ["calls", callId, "spans"], queryFn: () => get<SpansResponse>(`/calls/${callId}/spans`), retry: false });
  return (
    <QueryState query={spans} label="Loading the trace">
      {(d) => <Waterfall data={d} empty="No spans were recorded for this conversation." />}
    </QueryState>
  );
}

/** Spans drawn as a waterfall, trace by trace; a row opens to its input, output and attributes. */
export function Waterfall({ data, empty }: { data: SpansResponse | undefined; empty: string }) {
  const [open, setOpen] = useState<Set<string>>(new Set());

  const groups = useMemo(() => {
    if (!data) return [];
    const byTrace = new Map<string, Span[]>();
    for (const s of data.spans ?? []) byTrace.set(s.trace_id, [...(byTrace.get(s.trace_id) ?? []), s]);
    return Array.from(byTrace.entries()).map(([traceId, list]) => {
      const meta = (data.traces ?? []).find((t) => t.trace_id === traceId);
      const start = meta?.start_ms ?? Math.min(...list.map((s) => s.start_ms));
      const end = Math.max(start + (meta?.duration_ms ?? 0), ...list.map((s) => s.start_ms + s.duration_ms));
      return { traceId, list, start, span: Math.max(1, end - start), errors: meta?.error_count ?? list.filter(isError).length };
    });
  }, [data]);

  const t = data?.totals;
  if (!data || groups.length === 0) return <div className="px-3.5 py-8 text-center text-[13px] text-zinc-500">{empty}</div>;

  const toggle = (key: string) => {
    const next = new Set(open);
    if (next.has(key)) next.delete(key);
    else next.add(key);
    setOpen(next);
  };

  return (
    <div>
      {t && (
        <div className="flex flex-wrap gap-x-5 gap-y-1 border-b border-line px-3.5 py-2.5 text-[12px] text-zinc-500">
          <span>
            <span className="num text-ink">{fmtNumber(t.spans)}</span> spans in {plural(t.traces, "trace")}
          </span>
          <span>
            <span className="num text-ink">{fmtNumber(t.llm_calls)}</span> {t.llm_calls === 1 ? "model call" : "model calls"}
          </span>
          <span>
            <span className="num text-ink">{fmtNumber(t.tool_calls)}</span> {t.tool_calls === 1 ? "tool call" : "tool calls"}
          </span>
          <span className={t.errors ? "text-red-700" : undefined}>
            <span className={cx("num", !t.errors && "text-ink")}>{fmtNumber(t.errors)}</span> errors
          </span>
          {t.total_tokens > 0 && (
            <span>
              <span className="num text-ink">{fmtNumber(t.total_tokens)}</span> tokens ({fmtNumber(t.prompt_tokens)} in, {fmtNumber(t.completion_tokens)} out)
            </span>
          )}
        </div>
      )}
      <div className="tbl-scroll">
        <div className="min-w-[640px]">
          {groups.map((g, gi) => (
            <Fragment key={g.traceId}>
              {groups.length > 1 && (
                <div className="flex items-center gap-2 border-b border-line bg-zinc-50 px-3.5 py-1.5">
                  <span className="kicker">Trace {gi + 1}</span>
                  <span className="text-[11.5px] tabular-nums text-zinc-400">
                    {fmtMs(g.span)} · {plural(g.list.length, "span")}
                    {g.errors ? ` · ${plural(g.errors, "error")}` : ""}
                  </span>
                </div>
              )}
              {g.list.map((s) => {
                const key = `${s.trace_id}:${s.span_id}`;
                const tone = toneFor(s.kind);
                const bad = isError(s);
                const left = Math.min(99, Math.max(0, ((s.start_ms - g.start) / g.span) * 100));
                const width = Math.max(0.6, Math.min(100 - left, (s.duration_ms / g.span) * 100));
                const tokens = s.total_tokens ?? (s.prompt_tokens || s.completion_tokens ? (s.prompt_tokens ?? 0) + (s.completion_tokens ?? 0) : null);
                return (
                  <Fragment key={key}>
                    <button
                      type="button"
                      onClick={() => toggle(key)}
                      aria-expanded={open.has(key)}
                      className={cx("grid w-full grid-cols-[minmax(0,40%)_minmax(0,1fr)_150px] items-center gap-3 border-b border-zinc-100 px-3.5 py-1.5 text-left hover:bg-zinc-50", open.has(key) && "bg-zinc-50")}
                    >
                      <span className="flex min-w-0 items-center gap-1.5" style={{ paddingLeft: Math.min(8, s.depth ?? 0) * 14 }}>
                        <ChevronRight className={cx("h-3 w-3 shrink-0 text-zinc-400 transition-transform", open.has(key) && "rotate-90")} />
                        <span className={cx("chip shrink-0 uppercase tracking-[0.06em]", bad ? "!border-red-200 !text-red-700" : tone.chip)}>{s.kind || "span"}</span>
                        <span className={cx("truncate text-[12.5px]", bad && "text-red-700")} title={s.name}>{s.name}</span>
                        {s.model && <span className="truncate text-[11.5px] tabular-nums text-zinc-400">{s.model}</span>}
                      </span>
                      <span className="relative block h-3.5">
                        <span className="absolute inset-y-[6px] left-0 right-0 rounded-full bg-zinc-100" />
                        <span className={cx("absolute inset-y-0.5 rounded-[3px]", bad ? "bg-red-500" : tone.bar)} style={{ left: `${left}%`, width: `${width}%` }} />
                      </span>
                      <span className="num whitespace-nowrap text-right text-zinc-600">
                        {fmtMs(s.duration_ms)}
                        {tokens ? <span className="text-zinc-400"> · {fmtNumber(tokens)} tok</span> : null}
                      </span>
                    </button>
                    {open.has(key) && <SpanDetail span={s} />}
                  </Fragment>
                );
              })}
            </Fragment>
          ))}
        </div>
      </div>
    </div>
  );
}
