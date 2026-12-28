// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Gauge, Library, Plus, Search } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { AdminToggle } from "../components/Access";
import { ROLES } from "../components/metric/form";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Card, EmptyState, ErrorNote, LinkButton, Notice, Page, PageHeader, Pill, QueryState, Skeleton, TableSkeleton } from "../components/ui";
import { get, patch } from "../lib/api";
import { useCanEdit } from "../lib/auth";
import { couldNotBeJudged, daysLabel, duplicateNames, fmtRate, rulesOf, targetFor } from "../lib/evalRules";
import { fmtPct } from "../lib/format";
import { useAgents, useJudgeKey, useMetrics } from "../lib/hooks";
import type { Metric, Monitor as MonitorData, MonitorMetric } from "../lib/types";
import { refreshVerdicts } from "../lib/verdicts";

/** CODE or LLM: how a metric is computed. */
export function KindChip({ type }: { type: string }) {
  const code = type === "custom_code";
  return (
    <Pill size="sm" tone={code ? "grey" : "accent"} title={code ? "Code-based: computed by a Python snippet, deterministic and free to run" : "LLM-based: a judge model reads the conversation and decides"}>
      {code ? "Code" : "LLM"}
    </Pill>
  );
}

export const UNCATEGORISED = "Other";
/** Categories in library order, then any others alphabetically, then metrics without one. */
export function groupByCategory<T extends { category?: string }>(items: T[], order: string[] = []): [string, T[]][] {
  const groups = new Map<string, T[]>();
  for (const it of items) {
    const key = (it.category ?? "").trim() || UNCATEGORISED;
    groups.set(key, [...(groups.get(key) ?? []), it]);
  }
  const rank = (c: string) => (c === UNCATEGORISED ? 1e6 : order.includes(c) ? order.indexOf(c) : 1e5);
  return Array.from(groups.entries()).sort((a, b) => rank(a[0]) - rank(b[0]) || a[0].localeCompare(b[0]));
}
export const CATEGORY_ORDER = ["Outcome", "Customer experience", "Conversation quality", "Accuracy", "Compliance & safety", "Contact-centre QA", "Indian languages", "Speech"];

export const VALUE_TYPE_LABEL: Record<string, string> = { binary: "Yes / no", score: "Score 0–5", numeric: "Number", enum: "Label" };
export const TRIGGER_LABEL: Record<string, string> = { always: "Always", automatic: "When relevant", custom: "On a condition", code: "When code says so" };

const bool = (v: string) => (v === "True" ? "Yes" : v === "False" ? "No" : v);
const orList = (items: string[]) => (items.length <= 1 ? items.join("") : `${items.slice(0, -1).join(", ")} or ${items[items.length - 1]}`);
/** "['Resolved', 'Handed off']" → ["Resolved", "Handed off"] */
function listItems(text: string): string[] {
  const quoted = [...text.matchAll(/'((?:[^'\\]|\\.)*)'|"((?:[^"\\]|\\.)*)"/g)].map((m) => m[1] ?? m[2]);
  if (quoted.length) return quoted;
  return text
    .replace(/^[[(]|[\])]$/g, "")
    .split(",")
    .map((x) => bool(x.trim()))
    .filter(Boolean);
}

/** A pass rule as the backend stores it ("in ['Resolved', 'Handed off']", ">= 4", "== True"), phrased for people. */
export function passRuleLabel(rule: string | undefined): string {
  const r = (rule ?? "").trim();
  if (!r || r === "informational") return r ? "Informational" : "";
  const m = r.match(/^(==|!=|>=|<=|>|<|not_in|not in|in)\s*(.+)$/);
  if (!m) return r.replace(/\bTrue\b/g, "Yes").replace(/\bFalse\b/g, "No");
  const [, op, raw] = m;
  const value = bool(raw.trim().replace(/^['"]|['"]$/g, ""));
  switch (op) {
    case "==":
      return value === "Yes" || value === "No" ? value : `is ${value}`;
    case "!=":
      return value === "Yes" ? "No" : value === "No" ? "Yes" : `is not ${value}`;
    case ">=":
      return `at least ${value}`;
    case "<=":
      return `at most ${value}`;
    case ">":
      return `more than ${value}`;
    case "<":
      return `less than ${value}`;
    case "in":
      return `is ${orList(listItems(raw))}`;
    default:
      return `is not ${orList(listItems(raw))}`;
  }
}

type Role = "deciding" | "observational" | "informational";
/** The role filter shows only when the answer carries roles. */
type Row = Metric & { role?: string | null };
/** `data-state` on `metric-health`: the server's word, or "none". */
type Health = NonNullable<MonitorMetric["health"]>["state"] | "none";

/** The editor's roles, with Deciding first in the filter. */
const ROLE_TABS = [...ROLES].sort((a, b) => Number(b.value === "deciding") - Number(a.value === "deciding"));
const roleOf = (m: Row) => (m.role ?? "").toLowerCase();
const PERIODS = ["7", "30", "90"] as const;
const SEVERITY: Record<Health, number> = { failing: 0, cannot_measure: 1, insufficient_data: 2, passing: 3, none: 4, off: 5 };

/** The address as it is now. The router's params are the last render's, so a second quick change built on them would undo the first. */
const here = () => new URLSearchParams(window.location.search);

/** ?days=N: 1 to 365, else the default 30 (as Trends reads it). */
function parseDays(raw: string | null): string {
  const n = Number(raw ?? "");
  return Number.isInteger(n) && n >= 1 && n <= 365 ? String(n) : "30";
}
/** ?role=: a role, else all. */
const parseRole = (raw: string | null): "all" | Role => ROLE_TABS.find((r) => r.value === raw)?.value ?? "all";
/** ?agent_id=: "all" or an agent id, else all. */
function parseAgent(raw: string | null): string {
  const n = Number(raw ?? "");
  return Number.isInteger(n) && n > 0 ? String(n) : "all";
}

/** Judged of applicable: the conversations the metric applies to (eligible, less "does not apply") and the ones with a result
 * the judge could read. `/monitor`'s coverage.scored also counts judge errors and values that could not be derived, so it is not used. */
function coverageOf(mon: MonitorMetric | undefined): { judged: number; applicable: number } | null {
  if (!mon?.coverage) return null;
  const applicable = Math.max(0, mon.coverage.eligible - (mon.not_applicable ?? 0));
  return applicable > 0 ? { judged: Math.min(mon.evaluations, applicable), applicable } : null;
}
/** A share in whole percent that is 100% only when everything was judged, and never 0% above zero. */
const sharePct = (part: number, whole: number) => `${part >= whole ? 100 : Math.min(99, Math.max(1, Math.round((part / whole) * 100)))}%`;

/** What one row shows: the server's health for this agent and period. "none": no pass rule, or never measured. */
function healthOf(m: Row, mon: MonitorMetric | undefined): Health {
  if (!m.enabled) return "off";
  if (mon ? mon.has_rule === false : m.pass_rule === "informational") return "none";
  const health = mon?.health;
  if (!health || (health.state === "insufficient_data" && health.applicable === 0)) return "none";
  return health.state;
}

const HEALTH_PILL: Record<Exclude<Health, "none">, { tone: "red" | "green" | "amber" | "grey"; dot: boolean }> = {
  failing: { tone: "red", dot: true },
  passing: { tone: "green", dot: true },
  cannot_measure: { tone: "amber", dot: true },
  insufficient_data: { tone: "grey", dot: false },
  off: { tone: "grey", dot: false },
};
const BAR: Record<Health, string> = { failing: "bg-red-500", passing: "bg-emerald-500", cannot_measure: "bg-amber-500", insufficient_data: "bg-zinc-300", off: "bg-zinc-300", none: "bg-zinc-300" };

const HEALTH_WORD: Record<Exclude<Health, "none">, string> = { failing: "Failing", passing: "Passing", off: "Off", insufficient_data: "Too few", cannot_measure: "Judge errors" };

function HealthCell({ state, unjudged, hasRule, title }: { state: Health; unjudged: string | null; hasRule: boolean; title?: string }) {
  if (state === "none") {
    return (
      <span data-testid="metric-health" data-state="none" className="text-[12.5px] text-zinc-500" title={title}>
        {hasRule ? "–" : "No pass rule"}
      </span>
    );
  }
  const { tone, dot } = HEALTH_PILL[state];
  return (
    <span data-testid="metric-health" data-state={state} title={title}>
      <Pill size="sm" tone={tone} dot={dot}>
        {HEALTH_WORD[state]}
      </Pill>
      {unjudged && <span className="mt-0.5 block whitespace-normal text-[12px] leading-snug text-zinc-500">{unjudged}</span>}
    </span>
  );
}

/** The pass rate, its target, and a bar with the target marked on it. "–" when there is no rate to judge by. */
function RateLine({ state, rate, target, hasRule }: { state: Health; rate: number | null | undefined; target: number; hasRule: boolean }) {
  if (!hasRule || state === "off" || state === "none") return <span data-testid="metric-rate-value" className="text-zinc-400">–</span>;
  const shown = state === "insufficient_data" ? null : rate;
  return (
    <div className="w-[190px] max-w-full">
      <div className="flex items-baseline justify-between gap-2">
        <span data-testid="metric-rate-value" className={shown === null || shown === undefined ? "text-zinc-400" : "num font-display font-semibold tracking-[-0.01em] text-ink"}>
          {shown === null || shown === undefined ? "–" : fmtRate(shown)}
        </span>
        <span className="whitespace-nowrap text-[12px] text-zinc-500">target {fmtPct(target)}</span>
      </div>
      <div className="relative mt-1.5 h-1.5 rounded-full bg-zinc-200" aria-hidden="true">
        {shown !== null && shown !== undefined && <span className={`absolute inset-y-0 left-0 rounded-full ${BAR[state]}`} style={{ width: `${Math.max(2, Math.round(shown * 100))}%` }} />}
        <span className="absolute -top-0.5 h-2.5 w-px bg-zinc-900" style={{ left: `${Math.round(target * 100)}%` }} />
      </div>
    </div>
  );
}

export default function Metrics() {
  const canEdit = useCanEdit();
  const metrics = useMetrics();
  const agents = useAgents();
  const judgeKey = useJudgeKey();
  const qc = useQueryClient();
  const navigate = useNavigate();
  const [params, setParams] = useSearchParams();
  const days = parseDays(params.get("days"));
  const agent = parseAgent(params.get("agent_id"));
  // the box keeps its own text so fast typing is never overwritten by a slower address update; the address follows it
  const urlQ = params.get("q") ?? "";
  const [search, setSearchText] = useState(urlQ);
  const written = useRef(urlQ);
  useEffect(() => {
    // read the address itself: `urlQ` can be a letter behind while someone types fast, and would drop that letter from the box
    const follow = () => {
      const q = here().get("q") ?? "";
      if (q !== written.current) {
        written.current = q; // a link, Back or Forward changed it
        setSearchText(q);
      }
    };
    follow();
    // Back pressed before a search edit was drawn: `urlQ` never changes then, so listen for the press itself
    window.addEventListener("popstate", follow);
    return () => window.removeEventListener("popstate", follow);
  }, [urlQ]);
  const role = parseRole(params.get("role"));
  const [busyId, setBusyId] = useState<number | null>(null);
  // typing replaces the history entry instead of adding one per letter; an empty search leaves no q
  const setSearch = (text: string) => {
    setSearchText(text);
    written.current = text;
    const p = here();
    if (text) p.set("q", text);
    else p.delete("q");
    setParams(p, { replace: true });
  };
  const setView = (next: { days?: string; agent?: string }) => {
    const p = here();
    p.set("days", next.days ?? parseDays(p.get("days")));
    p.set("agent_id", next.agent ?? parseAgent(p.get("agent_id")));
    setParams(p);
  };
  const setRole = (value: string) => {
    const p = here();
    if (parseRole(p.get("role")) === parseRole(value)) return; // a tab reports a click twice; one history entry
    if (parseRole(value) === "all") p.delete("role");
    else p.set("role", value);
    setParams(p);
  };
  // the period's numbers: the same answer Trends reads, for the same agent and days
  const monitor = useQuery({ queryKey: ["monitor", { agentId: agent, days }], queryFn: () => get<MonitorData>("/monitor", { agent_id: agent, days: Number(days) }), placeholderData: keepPreviousData });
  const toggle = useMutation({
    mutationFn: ({ id, enabled }: { id: number; enabled: boolean }) => patch<Metric>(`/metrics/${id}`, { enabled }),
    onMutate: ({ id }) => setBusyId(id),
    onSettled: () => {
      setBusyId(null);
      qc.invalidateQueries({ queryKey: ["metrics"] });
      qc.invalidateQueries({ queryKey: ["monitor"] });
    },
    onSuccess: () => refreshVerdicts(qc), // switching a metric on or off recomputes verdicts
  });
  // the numbers of another agent or period are never shown under this one's name: while they load, the cells wait
  // asked and never answered for this view; it stays so while the page asks again, so the notice does not blink
  const failed = monitor.dataUpdatedAt === 0 && monitor.errorUpdateCount > 0;
  const loading = !failed && (monitor.isPending || monitor.isPlaceholderData);
  const numbers = failed ? undefined : monitor.data;
  const mine = new Map((numbers?.metrics ?? []).filter((x) => x.metric_id !== null).map((x) => [x.metric_id as number, x]));
  const agentName = (id: number | null) => (id === null ? "All agents" : (agents.data ?? []).find((a) => a.id === id)?.name ?? `Agent ${id}`);
  const periodOptions: readonly string[] = (PERIODS as readonly string[]).includes(days) ? PERIODS : [...PERIODS, days];
  const periodWord = `last ${daysLabel(days)}`;

  return (
    <Page width="wide">
      <PageHeader
        kicker="Set up"
        title="Metrics"
        subtitle={`What gets measured on every conversation. Each metric is code-based or LLM-based${canEdit ? "; install ready-made ones from the library or write your own" : ""}. Only a Deciding metric decides whether a conversation passes.`}
        actions={
          <>
            <LinkButton to="/metrics/library" icon={Library} testId="metrics-library-button">
              {canEdit ? "Add from library" : "Metric library"}
            </LinkButton>
            {canEdit && (
              <LinkButton to="/metrics/new" variant="primary" icon={Plus} testId="metrics-new-button">
                New metric
              </LinkButton>
            )}
          </>
        }
      />
      <ErrorNote error={toggle.error} className="mb-3" />
      {judgeKey.missing && (metrics.data ?? []).some((m) => m.type !== "custom_code" && m.enabled) && (
        <Notice tone="blue" className="mb-3" testId="metrics-needs-judge-key">
          LLM metrics are read by a judge model and no model key is set up yet, so they are skipped for now. Code metrics run without one.{" "}
          {canEdit ? (
            <>
              <Link to="/settings/credentials" className="font-medium underline">
                Add a key in Settings → Credentials
              </Link>
              .
            </>
          ) : (
            "An admin can add one."
          )}
        </Notice>
      )}
      <QueryState query={metrics} skeleton={<TableSkeleton rows={10} columns={6} />}>
        {(all) => {
          if (all.length === 0) {
            return (
              <Card pad={false} testId="metrics-list">
                <EmptyState
                  testId="metrics-empty"
                  icon={Gauge}
                  title="No metrics"
                  accent="yet."
                  action={
                    canEdit && (
                      <>
                        <LinkButton to="/metrics/library" variant="primary" icon={Library} testId="metrics-empty-library-button">
                          Add from library
                        </LinkButton>
                        <LinkButton to="/metrics/new" icon={Plus} testId="metrics-empty-new-button">
                          New metric
                        </LinkButton>
                      </>
                    )
                  }
                >
                  {canEdit
                    ? "Install ready-made evals from the library, describe what a good conversation looks like and let Eval Factory draft a judge prompt, or write code that reads the transcript, timings and tool calls."
                    : "Metrics show up here once an admin adds them."}
                </EmptyState>
              </Card>
            );
          }
          // a metric of one agent shows only when that agent is picked; the others apply to every agent
          const inScope = (all as Row[]).filter((m) => agent === "all" || m.agent_id === null || String(m.agent_id) === agent);
          const dupes = duplicateNames(all.map((m) => ({ name: m.name, metric_id: m.id })));
          const hasRoles = inScope.some((m) => roleOf(m));
          const q = search.trim().toLowerCase();
          const rows = inScope
            .filter((m) => (!hasRoles || role === "all" || roleOf(m) === role) && (!q || [m.name, m.description, m.slug, m.category].some((t) => (t ?? "").toLowerCase().includes(q))))
            .map((m) => {
              const mon = mine.get(m.id);
              return { m, mon, state: healthOf(m, mon) };
            })
            .sort((a, b) => SEVERITY[a.state] - SEVERITY[b.state] || (a.mon?.pass_rate ?? 2) - (b.mon?.pass_rate ?? 2) || a.m.name.localeCompare(b.m.name));
          const off = inScope.filter((m) => !m.enabled).length;
          return (
            <>
              <div className="mb-3 flex flex-wrap items-center gap-2">
                {hasRoles && (
                  <Tabs value={role} onValueChange={setRole}>
                    <TabsList data-testid="metrics-role" className="w-auto">
                      <TabsTrigger value="all" className="flex-none">
                        All <span className="ml-1 tabular-nums text-zinc-400">{inScope.length}</span>
                      </TabsTrigger>
                      {ROLE_TABS.map(({ value, label }) => (
                        <TabsTrigger key={value} value={value} className="flex-none">
                          {label} <span className="ml-1 tabular-nums text-zinc-400">{inScope.filter((m) => roleOf(m) === value).length}</span>
                        </TabsTrigger>
                      ))}
                    </TabsList>
                  </Tabs>
                )}
                <span className="flex-1" />
                <Select value={agent} onValueChange={(v) => setView({ agent: v })}>
                  <SelectTrigger data-testid="metrics-agent" aria-label="Agent" className="w-44">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="all">All agents</SelectItem>
                    {(agents.data ?? []).map((a) => (
                      <SelectItem key={a.id} value={String(a.id)}>
                        {a.name}
                      </SelectItem>
                    ))}
                    {agent !== "all" && !(agents.data ?? []).some((a) => String(a.id) === agent) && <SelectItem value={agent}>{`Agent ${agent}`}</SelectItem>}
                  </SelectContent>
                </Select>
                <Select value={days} onValueChange={(v) => setView({ days: v })}>
                  <SelectTrigger data-testid="metrics-days" aria-label="Period" className="w-40">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {periodOptions.map((d) => (
                      <SelectItem key={d} value={d}>{`Last ${daysLabel(d)}`}</SelectItem>
                    ))}
                  </SelectContent>
                </Select>
                <div className="relative w-52">
                  <Search className="pointer-events-none absolute left-2.5 top-2 size-4 text-zinc-400" aria-hidden="true" />
                  <Input data-testid="metrics-search" aria-label="Search metrics" placeholder="Search metrics" value={search} onChange={(e) => setSearch(e.target.value)} className="pl-8" />
                </div>
              </div>
              {failed && (
                <Notice tone="amber" className="mb-3" testId="metrics-numbers-failed">
                  The pass rates and coverage for this period could not be loaded. Reload the page to try again.
                </Notice>
              )}
              {!failed && monitor.isRefetchError && (
                <Notice tone="amber" className="mb-3" testId="metrics-numbers-old">
                  The pass rates and coverage could not be refreshed, so they may be out of date. Reload the page to try again.
                </Notice>
              )}
              <Card pad={false} testId="metrics-list">
                <table className="tbl" data-testid="metrics-table">
                  <colgroup>
                    <col />
                    <col className="w-[170px]" />
                    <col className="w-[230px]" />
                    <col className="w-[190px] max-lg:hidden" />
                    <col className="w-[170px] max-lg:hidden" />
                    <col className="w-[72px]" />
                  </colgroup>
                  <thead>
                    <tr>
                      <th>Metric</th>
                      <th>Health</th>
                      <th title={`${agent === "all" ? "All agents" : agentName(Number(agent))}, ${periodWord}: production conversations, over the evaluated results that count now. A metric switched off for an agent leaves that agent's results out.`}>Pass rate</th>
                      <th className="max-lg:hidden" title={`${periodWord}: conversations the metric applies to that have a result, of all of them`}>
                        Coverage
                      </th>
                      <th className="max-lg:hidden" title="All time, not the period: the share of human labels that agree with the judge">
                        Agrees with humans <span className="font-normal text-zinc-400">· all time</span>
                      </th>
                      <th className="text-right">On</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map(({ m, mon, state }) => {
                      const st = m.stats;
                      const hasRule = mon ? mon.has_rule !== false : m.pass_rule !== "informational";
                      const target = mon ? targetFor(mon, rulesOf(numbers).target) : rulesOf(numbers).target;
                      const cover = coverageOf(mon);
                      const labels = st?.labels ?? 0;
                      const health = mon?.health;
                      const unjudged = state === "cannot_measure" && health ? couldNotBeJudged(health.unknown, health.applicable) : null;
                      const healthTitle =
                        state === "off"
                          ? "Switched off: it is not run on new conversations"
                          : state === "none" && !hasRule
                            ? "No pass rule: it records a value or label and decides nothing"
                            : state === "none"
                              ? failed ? "The numbers for this period could not be loaded" : `Nothing was measured in the ${periodWord}`
                              : state === "insufficient_data" && health
                                ? `Only ${health.applicable.toLocaleString()} results in the ${periodWord}: at least ${health.min_results.toLocaleString()} are needed`
                                : unjudged
                                  ? `${unjudged}, so they could change the answer.${judgeKey.waiting(m.id) ? " This LLM metric needs a judge model key (Settings → Credentials)." : ""}`
                                  : undefined;
                      return (
                        <tr key={m.id} className="row-link" data-testid="metric-row" data-id={m.id} data-metric-id={m.id} data-metric-type={m.type} data-eval-type={m.eval_type} data-enabled={m.enabled ? "true" : "false"} onClick={() => navigate(`/metrics/${m.id}`)}>
                          <td className="min-w-[230px] max-w-0 !py-2">
                            <Link to={`/metrics/${m.id}`} data-testid="metric-row-name" onClick={(e) => e.stopPropagation()} className={`block truncate font-medium hover:underline ${m.enabled ? "text-ink" : "text-zinc-400"}`}>
                              {m.name}
                            </Link>
                            <div className="truncate text-[12px] text-zinc-500" title={m.description || undefined}>
                              {[roleOf(m) ? roleOf(m).charAt(0).toUpperCase() + roleOf(m).slice(1) : "", m.type === "custom_code" ? "Code" : "Judge", agentName(m.agent_id), dupes.has(m.name) ? m.slug : ""].filter(Boolean).join(" · ")}
                            </div>
                          </td>
                          <td className="whitespace-nowrap">
                            {loading && m.enabled && hasRule ? <Skeleton className="h-4 w-16" /> : <HealthCell state={state} unjudged={unjudged} hasRule={hasRule} title={healthTitle} />}
                          </td>
                          <td data-testid="metric-pass-rate" data-pass-rate={state === "insufficient_data" || state === "off" ? undefined : (mon?.pass_rate ?? undefined)}>
                            {loading && m.enabled ? <Skeleton className="h-3 w-24" /> : <div data-testid="metric-row-pass-rate"><RateLine state={state} rate={mon?.pass_rate} target={target} hasRule={hasRule} /></div>}
                            {mon?.judging ? <div className="text-[11.5px] text-zinc-500" data-testid="metric-row-judging" title="Old results are being judged by the new pass rule. Until all are done, this is the old rule's number.">new rule being applied</div> : null}
                          </td>
                          <td className="whitespace-nowrap text-zinc-600 max-lg:hidden" data-testid="metric-coverage" title={cover ? `${cover.judged.toLocaleString()} of ${cover.applicable.toLocaleString()} conversations the metric applies to were judged, ${periodWord}. Ones the judge could not read or the metric could not be worked out for are not judged.` : undefined}>
                            {loading && m.enabled ? (
                              <Skeleton className="h-3 w-20" />
                            ) : cover && m.enabled ? (
                              <>
                                {cover.judged.toLocaleString()} of {cover.applicable.toLocaleString()}
                                {cover.judged > 0 && <span className="text-zinc-400"> · {sharePct(cover.judged, cover.applicable)}</span>}
                              </>
                            ) : (
                              <span className="text-zinc-400">–</span>
                            )}
                          </td>
                          <td className="max-lg:hidden" data-testid="metric-agreement" title={labels ? `${labels} human label${labels === 1 ? "" : "s"}, all time` : "No human labels yet"}>
                            <span data-testid="metric-row-agreement">{st?.agreement === null || st?.agreement === undefined ? <span className="text-zinc-400">–</span> : fmtPct(st.agreement)}</span>
                          </td>
                          <td onClick={(e) => e.stopPropagation()}>
                            <span className="flex justify-end">
                              <AdminToggle testId="metric-row-enabled" checked={m.enabled} busy={busyId === m.id} onChange={(enabled) => toggle.mutate({ id: m.id, enabled })} ariaLabel={`${m.name} enabled`} />
                            </span>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
                {rows.length === 0 && (
                  <EmptyState compact testId="metrics-no-match" title="No metric matches">
                    {agent !== "all" && inScope.length === 0 ? "No metric applies to this agent." : "Change the search or the filter."}
                  </EmptyState>
                )}
                <div className="flex min-h-10 flex-wrap items-center justify-between gap-x-4 border-t border-line px-4 py-2 text-[12.5px] text-zinc-500" data-testid="metrics-footer">
                  <span>{rows.length === all.length ? `${all.length} metrics, problems first` : `${rows.length} of ${all.length} shown, problems first`}</span>
                  {off > 0 && <span>{off} switched off</span>}
                </div>
              </Card>
            </>
          );
        }}
      </QueryState>
    </Page>
  );
}
