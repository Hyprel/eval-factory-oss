// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useQuery } from "@tanstack/react-query";
import { Radar, X } from "lucide-react";
import { type ReactNode, useState } from "react";
import { Link } from "react-router-dom";
import { Button, Card, CodeBlock, CopyButton, EmptyState, Pill, QueryState, Select, StatGroup, TableSkeleton, cx } from "../components/ui";
import { get } from "../lib/api";
import { useFeature } from "../lib/features";
import { fmtMs, fmtNumber, fmtPct, fmtRelative, plural } from "../lib/format";
import type { LogPage, LogRow, ObservabilitySummary } from "../lib/types";

const REFRESH_MS = 15_000;
const BAD_RATE = 0.05;
const TOP_NAMES = 8; // failing ones sort first, so the top rows are the ones that matter

/** Red, bold error rate when it crosses the alert line; plain grey otherwise. */
function Rate({ rate }: { rate: number }) {
  return <span className={cx("num", rate > BAD_RATE ? "font-semibold text-red-600" : "text-zinc-600")}>{fmtPct(rate, rate > 0 && rate < 0.1 ? 1 : 0)}</span>;
}

/** Error red, warning amber, everything else quiet grey. */
function LevelPill({ a }: { a: LogRow }) {
  if (a.level === "error") return <Pill tone="red" dot size="sm">{a.kind !== "log" && a.errors > 0 ? plural(a.errors, "error") : "error"}</Pill>;
  if (a.level === "warning") return <Pill tone="amber" size="sm">warning</Pill>;
  return <Pill tone="grey" size="sm">{a.kind === "log" ? "info" : "ok"}</Pill>;
}

const firstLine = (m: string | null) => (m ?? "").split("\n", 1)[0];

function modelCalls(a: LogRow) {
  if (!a.llm_calls) return "";
  return `${plural(a.llm_calls, "model call")}${a.llm_errors ? `, ${fmtNumber(a.llm_errors)} failed` : ""}`;
}

function Summary({ s, name, onName }: { s: ObservabilitySummary; name: string | null; onName: (n: string | null) => void }) {
  const t = s.totals;
  const [all, setAll] = useState(false);
  const shown = all ? s.by_name : s.by_name.slice(0, TOP_NAMES);
  return (
    <div className="mb-4 space-y-4">
      <StatGroup
        items={[
          { label: "Runs", value: fmtNumber(t.count), caption: `actions and jobs, last ${s.window_hours} h` },
          { label: "Error rate", value: fmtPct(t.error_rate, 1), tone: t.error_rate > BAD_RATE ? "bad" : undefined, caption: plural(t.errors, "run") + " failed" },
          { label: "Warnings", value: fmtNumber(t.warnings), tone: t.warnings ? "warn" : undefined, caption: `logged warnings · ${plural(t.logged_errors, "logged error")}` },
          { label: "p95", value: fmtMs(t.p95_ms), caption: "95% of runs finished within" },
        ]}
      />
      <div className="grid grid-cols-1 items-start gap-4 lg:grid-cols-2">
        <Card title="By action or job" subtitle="Failing ones first. Click a row to list only its runs." pad={false}>
          {s.by_name.length === 0 ? (
            <div className="px-4 py-6 text-center text-[12.5px] text-zinc-500">Nothing ran in this window.</div>
          ) : (
            <table className="tbl">
              <thead>
                <tr>
                  <th>Name</th>
                  <th className="text-right">Runs</th>
                  <th className="text-right">Error rate</th>
                  <th className="text-right">p95</th>
                </tr>
              </thead>
              <tbody>
                {shown.map((r) => (
                  <tr key={r.name} className={cx("row-link", name === r.name && "bg-accent-50")} onClick={() => onName(name === r.name ? null : r.name)}>
                    <td className="max-w-[320px]">
                      <div className="truncate font-mono text-[12px] text-ink" title={r.name}>{r.name}</div>
                      {r.refused > 0 && <div className="text-[11.5px] text-amber-700">{fmtNumber(r.refused)} refused</div>}
                    </td>
                    <td className="num text-right text-zinc-600">{fmtNumber(r.count)}</td>
                    <td className="text-right"><Rate rate={r.error_rate} /></td>
                    <td className="num whitespace-nowrap text-right text-zinc-600">{fmtMs(r.p95_ms)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          {s.by_name.length > TOP_NAMES && (
            <button type="button" onClick={() => setAll(!all)} className="w-full border-t border-line px-4 py-2 text-left text-[12.5px] text-link hover:bg-zinc-50">
              {all ? "Show fewer" : `Show all ${s.by_name.length}`}
            </button>
          )}
        </Card>
        <Card title="By model" subtitle="Every model call made by those runs, grouped by the model asked for." pad={false}>
          {s.by_model.length === 0 ? (
            <div className="px-4 py-6 text-center text-[12.5px] text-zinc-500">No model calls in this window.</div>
          ) : (
            <table className="tbl">
              <thead>
                <tr>
                  <th>Model</th>
                  <th className="text-right">Calls</th>
                  <th className="text-right">Error rate</th>
                  <th className="text-right">Tokens</th>
                </tr>
              </thead>
              <tbody>
                {s.by_model.map((m) => (
                  <tr key={m.model} className={m.error_rate > BAD_RATE ? "bg-red-50" : undefined}>
                    <td className="max-w-[260px] truncate font-mono text-[12px] text-ink" title={m.model}>{m.model}</td>
                    <td className="num text-right text-zinc-600">{fmtNumber(m.calls)}</td>
                    <td className="text-right">
                      <Rate rate={m.error_rate} />
                      {m.errors > 0 && <div className="text-[11.5px] text-zinc-500">{fmtNumber(m.errors)} failed</div>}
                    </td>
                    <td className="num text-right text-zinc-600">{fmtNumber(m.tokens)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </Card>
      </div>
    </div>
  );
}

function LogItem({ a, active, onOpen }: { a: LogRow; active: boolean; onOpen: () => void }) {
  const log = a.kind === "log";
  const meta = [a.kind, a.user, fmtRelative(a.started_at), modelCalls(a), a.started_by && `started by ${a.started_by}`].filter(Boolean);
  return (
    <li className={cx("border-b border-line last:border-0", active ? "bg-accent-50" : "hover:bg-zinc-50")}>
      <button type="button" onClick={onOpen} className="block w-full px-3.5 py-2 text-left">
        <div className="flex items-center gap-2">
          <span className="min-w-0 flex-1 truncate font-mono text-[12px] text-ink" title={a.name}>{a.name}</span>
          <LevelPill a={a} />
          <span className="num w-16 shrink-0 text-right text-[12px] text-zinc-600">{log ? "" : fmtMs(a.duration_ms)}</span>
        </div>
        {log && a.message && (
          <div className={cx("mt-0.5 truncate text-[11.5px]", a.level === "error" ? "text-red-700" : a.level === "warning" ? "text-amber-700" : "text-zinc-600")}>{firstLine(a.message)}</div>
        )}
        <div className={cx("mt-0.5 truncate text-[11.5px]", a.llm_errors ? "text-red-700" : "text-zinc-500")}>{meta.join(" · ")}</div>
      </button>
    </li>
  );
}

function Fact({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="grid grid-cols-[110px_minmax(0,1fr)] gap-3 py-1 text-[12.5px]">
      <dt className="text-zinc-500">{label}</dt>
      <dd className="min-w-0 text-ink">{children}</dd>
    </div>
  );
}

function Detail({ a, onName }: { a: LogRow; onName: (n: string) => void }) {
  const tracesOn = useFeature("traces");
  const models = Object.entries(a.models ?? {});
  const log = a.kind === "log";
  return (
    <div className="space-y-4">
      <Card
        title={<span className="font-mono text-[13px]">{a.name}</span>}
        subtitle={[a.kind, a.user, fmtRelative(a.started_at), !log && fmtMs(a.duration_ms)].filter(Boolean).join(" · ")}
        actions={
          <Button size="sm" onClick={() => onName(a.name)} title="List only runs with this name">
            Only these
          </Button>
        }
      >
        <dl>
          <Fact label="Level">
            <span className="inline-flex items-center gap-2">
              <LevelPill a={a} />
              {a.http_status !== null && <span className="num text-zinc-500">HTTP {a.http_status}</span>}
            </span>
          </Fact>
          {a.error && (
            <Fact label="Error">
              <span className="break-words text-red-700">{a.error}</span>
            </Fact>
          )}
          {a.started_by && <Fact label="Started by"><span className="font-mono text-[12px]">{a.started_by}</span></Fact>}
          {!log && <Fact label="Spans">{fmtNumber(a.spans)}{a.errors ? <span className="text-red-700">, {fmtNumber(a.errors)} failed</span> : null}</Fact>}
          {!log && <Fact label="Model calls">{a.llm_calls ? modelCalls(a) : "none"}</Fact>}
          {a.tokens > 0 && <Fact label="Tokens">{fmtNumber(a.tokens)}</Fact>}
          {a.trace_id && (
            <Fact label="Trace id">
              <span className="flex items-center gap-2">
                <span className="truncate font-mono text-[11.5px] text-zinc-600">{a.trace_id}</span>
                <CopyButton text={a.trace_id} />
                {tracesOn && (a.llm_calls > 0 || a.agent_id !== null) && (
                  <Link to={`/calls?tab=traces&trace=${encodeURIComponent(a.trace_id)}`} className="shrink-0 text-[12px] font-medium text-link hover:underline">
                    View trace
                  </Link>
                )}
              </span>
            </Fact>
          )}
        </dl>
        {a.message && <CodeBlock className="mt-3 max-h-[50vh] text-[11.5px]">{a.message}</CodeBlock>}
        {models.length > 0 && (
          <table className="tbl mt-3">
            <thead>
              <tr>
                <th>Model</th>
                <th className="text-right">Calls</th>
                <th className="text-right">Failed</th>
                <th className="text-right">Tokens</th>
              </tr>
            </thead>
            <tbody>
              {models.map(([m, v]) => (
                <tr key={m}>
                  <td className="max-w-[240px] truncate font-mono text-[12px]" title={m}>{m}</td>
                  <td className="num text-right text-zinc-600">{fmtNumber(v.calls)}</td>
                  <td className={cx("num text-right", v.errors ? "font-semibold text-red-600" : "text-zinc-600")}>{fmtNumber(v.errors)}</td>
                  <td className="num text-right text-zinc-600">{fmtNumber(v.tokens)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Card>
    </div>
  );
}

export default function Observability() {
  const [hours, setHours] = useState(24);
  const [name, setName] = useState<string | null>(null);
  const [kind, setKind] = useState("");
  const [level, setLevel] = useState("");
  // Pages go by before_id: the stack holds the cursor of every page we came through.
  const [cursors, setCursors] = useState<(number | null)[]>([null]);
  const cursor = cursors[cursors.length - 1];
  const [open, setOpen] = useState<LogRow | null>(null);

  const summary = useQuery({
    queryKey: ["observability", "summary", hours],
    queryFn: () => get<ObservabilitySummary>("/observability/summary", { hours }),
    refetchInterval: REFRESH_MS,
  });
  const list = useQuery({
    queryKey: ["observability", "logs", cursor, name, kind, level],
    queryFn: () => get<LogPage>("/observability/logs", { before_id: cursor, name, kind, level }),
    refetchInterval: cursor === null ? REFRESH_MS : false,
  });
  const reset = () => setCursors([null]);
  const filterName = (n: string | null) => {
    setName(n);
    reset();
  };
  const filtered = !!(name || kind || level);

  return (
    <div>
      <div className="mb-4 flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
        <p className="max-w-[640px] text-[12.5px] text-zinc-500">System logs for this project: actions people took, jobs they started, and warnings or errors the server logged. Failures first.</p>
        <Select className="!w-auto" value={hours} onChange={(e) => setHours(Number(e.target.value))} aria-label="Window">
          <option value={24}>Last 24 h</option>
          <option value={168}>Last 7 d</option>
          <option value={720}>Last 30 d</option>
        </Select>
      </div>

      <QueryState query={summary} skeleton={<TableSkeleton rows={4} columns={4} className="mb-4" />}>
        {(s) => <Summary s={s} name={name} onName={filterName} />}
      </QueryState>

      <div className="grid grid-cols-1 items-start gap-4 lg:grid-cols-12">
        <Card
          className="lg:col-span-5"
          title="Log"
          subtitle="Newest first, refreshed every 15 s."
          pad={false}
          actions={
            <>
              {name && (
                <Button size="sm" icon={X} onClick={() => filterName(null)} title="Show every name again">
                  <span className="max-w-[160px] truncate font-mono text-[11.5px]">{name}</span>
                </Button>
              )}
              <Select className="h-7 text-[12px]" value={level} onChange={(e) => { setLevel(e.target.value); reset(); }} aria-label="Level">
                <option value="">Any level</option>
                <option value="error">Errors</option>
                <option value="warning">Warnings</option>
                <option value="info">Info</option>
              </Select>
              <Select className="h-7 text-[12px]" value={kind} onChange={(e) => { setKind(e.target.value); reset(); }} aria-label="Kind">
                <option value="">Every kind</option>
                <option value="action">Actions</option>
                <option value="job">Jobs</option>
                <option value="log">Log records</option>
              </Select>
            </>
          }
        >
          <QueryState query={list} skeleton={<TableSkeleton rows={8} columns={2} />}>
            {(d) =>
              d.items.length === 0 ? (
                <EmptyState icon={Radar} title={filtered ? "Nothing matches" : "No logs yet"} compact>
                  {filtered
                    ? "No row matches these filters. Clear them to see everything."
                    : "Change something (save a metric, run the loop, add a conversation) and it shows up here within a few seconds."}
                </EmptyState>
              ) : (
                <>
                  <ul className="scroll-thin max-h-[72vh] overflow-y-auto">
                    {d.items.map((a) => (
                      <LogItem key={a.id} a={a} active={open?.id === a.id} onOpen={() => setOpen(a)} />
                    ))}
                  </ul>
                  {(cursors.length > 1 || d.next_before_id) && (
                    <div className="flex items-center justify-between border-t border-line px-3.5 py-2 text-[12px] text-zinc-500">
                      <Button size="sm" disabled={cursors.length <= 1} onClick={() => setCursors(cursors.slice(0, -1))}>
                        Newer
                      </Button>
                      <span className="tabular-nums">Page {cursors.length}</span>
                      <Button size="sm" disabled={!d.next_before_id} onClick={() => setCursors([...cursors, d.next_before_id])}>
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
            <Detail key={open.id} a={open} onName={filterName} />
          ) : (
            <Card>
              <EmptyState icon={Radar} title="Pick a row" compact>
                Open a row to see its level, error or full message, model calls and tokens.
              </EmptyState>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}
