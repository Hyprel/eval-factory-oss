// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useQuery } from "@tanstack/react-query";
import { ChartLine, Download, TriangleAlert } from "lucide-react";
import { Fragment, type ReactNode, useEffect, useRef, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { Button, Card, EmptyState, LinkButton, Notice, Page, PageHeader, Pill, QueryState, Segmented, Select, Skeleton, StatGroup, cx } from "../components/ui";
import { get, isAway } from "../lib/api";
import { useCanEdit } from "../lib/auth";
import { CountNotes } from "../components/CountNotes";
import { useFeature } from "../lib/features";
import { DEFAULT_TARGET, MIN_SCORED, couldNotBeJudged, dateIn, metricState, downloadText, duplicateNames, failedCaption, fmtPoints, fmtRate, freshness, linkTo, overallVerdict, pointsDelta, daysLabel, previousPeriod, rulesOf, scoredOfMetric, targetFor, toCsv, tooFew, tzLabel } from "../lib/evalRules";
import { fmtDateTime, fmtDuration, fmtNumber, fmtPct, plural, resultName } from "../lib/format";
import { AdminOnly } from "../components/Access";
import { DailyChart, DailyLegend, shortDate } from "../components/DailyChart";
import { useAgents, AWAY_MS, useJudgeKey } from "../lib/hooks";
import { setAgentScope, useAgentScope } from "../lib/prefs";
import { linePath, splitRuns } from "../lib/smooth";
import type { ApiLink, Monitor as MonitorData, MonitorAgentRow, MonitorBreakdown, MonitorBreakdownValue, MonitorMetric } from "../lib/types";
import { KindChip, UNCATEGORISED, groupByCategory } from "./Metrics";


/**
 * One metric's daily values over the selected range. Rows share a scale so they can be compared:
 * rates on 0–100%, scores on 1–5. Other averages have no common unit, so their own range is printed beside them.
 */
function Sparkline({ metric }: { metric: MonitorMetric }) {
  const W = 104;
  const H = 24;
  const days = metric.daily;
  const useRate = days.some((d) => d.pass_rate !== null && d.pass_rate !== undefined);
  const raw = days.map((d) => (useRate ? d.pass_rate : d.avg_value));
  const present = raw.filter((v): v is number => v !== null && v !== undefined);
  if (present.length === 0) return <span className="text-zinc-400">–</span>;
  const isScore = !useRate && metric.eval_type === "score";
  const lo = useRate ? 0 : isScore ? 1 : Math.min(...present);
  const hi = useRate ? 1 : isScore ? 5 : Math.max(...present);
  const span = hi - lo || 1;
  const target = targetFor(metric);
  const px = (i: number) => (days.length <= 1 ? W / 2 : 2 + (i * (W - 4)) / (days.length - 1));
  const py = (v: number) => 3 + (H - 6) * (1 - (v - lo) / span);
  const { lines, dots } = splitRuns(raw, px, py);
  const parts = lines.map(linePath);
  const lastIdx = raw.reduce<number>((acc, v, i) => (v !== null && v !== undefined ? i : acc), -1);
  const last = raw[lastIdx] as number;
  const stroke = "var(--color-bright)";
  const editedAt = days.findIndex((d) => d.date === metric.edited_on);
  return (
    <span className="flex items-center gap-2">
      <svg width={W} height={H} aria-hidden="true" className="block shrink-0">
        {useRate && <line x1={0} x2={W} y1={py(target)} y2={py(target)} stroke="var(--color-zinc-400)" strokeDasharray="2 3" />}
        {editedAt >= 0 && (
          <line x1={px(editedAt)} x2={px(editedAt)} y1={0} y2={H} stroke="var(--color-amber-600)" strokeWidth={1.2} data-testid="monitor-edit-mark">
            <title>Edited on {shortDate(days[editedAt].date)}: only results made since count</title>
          </line>
        )}
        {parts.map((d, i) => (
          <path key={i} d={d} fill="none" stroke={stroke} strokeWidth={1.4} strokeLinejoin="round" strokeLinecap="round" />
        ))}
        {dots.map((i) => (
          <circle key={i} cx={px(i)} cy={py(raw[i] as number)} r={1.8} fill={stroke} />
        ))}
        <circle cx={px(lastIdx)} cy={py(last)} r={2} fill={stroke} />
      </svg>
      {!useRate && !isScore && (
        <span className="num whitespace-nowrap text-[10.5px] text-zinc-400">
          {fmtNumber(lo, 0)}–{fmtNumber(hi, 0)}
        </span>
      )}
    </span>
  );
}

/**
 * A pass rate as a short bar and a percentage, in neutral ink: the list a row sits in (Failing, All passing) already
 * says how it did, and a column of red figures reads as an alarm on every row. Under the shared "too few to judge"
 * threshold it is greyed and never judged. Never "100%" while anything failed. `bar={false}`: the figure alone, for a
 * row that already draws a bar (the breakdown's share), so the column stays narrow.
 */
function RateCell({ rate, n, target = DEFAULT_TARGET, minScored = MIN_SCORED, bar = true, unjudged = 0, few = n < minScored }: { rate: number | null; n: number; target?: number | null; minScored?: number; bar?: boolean; unjudged?: number; /** A metric's row: its health says so. */ few?: boolean }) {
  if (rate === null || rate === undefined) return <span className="num text-zinc-400">–</span>;
  const goal = target ?? DEFAULT_TARGET;
  const unknown = unjudged > 0;
  return (
    <span className="inline-flex items-center justify-end gap-2" title={few ? `Only ${n} scored: too few to judge` : unknown ? `${n} scored · target ${fmtPct(goal)} · ${couldNotBeJudged(unjudged, n + unjudged)}` : `${n} scored · target ${fmtPct(goal)}${rate < goal ? " · below target" : ""}`}>
      {bar && (
        <span className="relative hidden h-1.5 w-14 overflow-hidden rounded-full bg-zinc-200 sm:block" aria-hidden="true">
          <span className={cx("absolute inset-y-0 left-0 rounded-full", few ? "bg-zinc-300" : "bg-zinc-500")} style={{ width: `${Math.round(rate * 100)}%` }} />
        </span>
      )}
      <span className={cx("num w-11 text-right font-medium", few ? "text-zinc-400" : "text-ink")}>{fmtRate(rate)}</span>
    </span>
  );
}

const BREAKDOWN_ROWS = 12;
/** Recent failures listed; the rest are one click away under "All failing". */
const RECENT_FAILURES = 5;
// label, share and pass rate: fixed numeric columns as wide as their figures ("100% · 1,001", "99.9%"), so a row fits
// its card at every width from 768 px with no sideways scroll (the pass rate's own bar used to push it out of a 76 px
// column and cut it at about 1,000 px); the label takes what is left and truncates
const BREAKDOWN_GRID = "grid grid-cols-[minmax(0,1fr)_6.5rem_4rem] items-center gap-3 px-3.5";
const BY_AGENT = "agent";
const breakdownId = (b: MonitorBreakdown) => `${b.source ?? "metadata"}:${b.metric_id ?? ""}:${b.key}`;
// an older server sends no links: build the same filter, production only as everything on this page counts
const legacyBreakdownLink = (b: MonitorBreakdown, value: string) =>
  b.source === "metric" && b.metric_id
    ? `/calls?metric_id=${b.metric_id}&metric_value=${encodeURIComponent(value)}&environment=production`
    : `/calls?meta_key=${encodeURIComponent(b.key)}&meta_value=${encodeURIComponent(value)}&environment=production`;

/** The conversations a metric row opens: its failures, else what it passed, else what it measured, else why not. */
function metricLink(x: MonitorMetric): ApiLink | null | undefined {
  const l = x.links;
  if (!l) return x.link;
  if (x.not_measured) return x.link;
  if (x.failed > 0) return l.failed;
  if (x.pass_rate !== null) return l.passed;
  return l.evaluated ?? x.link;
}

/** What a metric's numbers rest on, when that is not every conversation it applies to. */
function coverageText(x: MonitorMetric): string {
  if (x.judging) return "old results are being judged by the new pass rule";
  const { scored, eligible } = x.coverage;
  return scored < eligible ? `from ${fmtNumber(scored)} of ${fmtNumber(eligible)} conversations` : "";
}

function MonitorSkeleton() {
  return (
    <div className="space-y-4" role="status" aria-label="Loading">
      <div className="stat-bar grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(160px, 1fr))" }}>
        {[0, 1, 2, 3].map((i) => (
          <div key={i} className="px-4 py-3.5">
            <Skeleton className="h-2.5 w-20" />
            <Skeleton className="mt-3 h-6 w-16" />
            <Skeleton className="mt-2.5 h-2.5 w-32" />
          </div>
        ))}
      </div>
      <div className="card h-[300px] p-4">
        <Skeleton className="h-3 w-56" />
      </div>
    </div>
  );
}

type MetricView = "failing" | "passing" | "measured" | "all";

const PERIODS = ["7", "30", "90"] as const;

/** ?days=N: 1 to 365, else the default 30. */
function parseDays(raw: string | null): string {
  const n = Number(raw ?? "");
  return Number.isInteger(n) && n >= 1 && n <= 365 ? String(n) : "30";
}
/** ?agent_id=: "all" or an agent id; null when absent or not one of those. */
function parseAgent(raw: string | null): string | null {
  if (raw === "all") return "all";
  const n = Number(raw ?? "");
  return Number.isInteger(n) && n > 0 ? String(n) : null;
}
const scopeParam = (scope: number | null) => (scope === null ? "all" : String(scope));

/**
 * The period and agent live in the URL (?days=&agent_id=), so refresh, Back and a shared link keep the view.
 * On load the URL wins and also sets the shared agent scope; with no agent in the URL the nav's pick is written into
 * it. Picking an agent here, or in the nav, updates both.
 */
function useMonitorView() {
  const [params, setParams] = useSearchParams();
  const scope = useAgentScope();
  const days = parseDays(params.get("days"));
  const urlAgent = parseAgent(params.get("agent_id"));
  const agent = urlAgent ?? scopeParam(scope);
  // the agent both sides last agreed on; undefined until the first sync
  const synced = useRef<string | undefined>(undefined);
  const setView = (next: { days?: string; agent?: string }, replace = false) => {
    const p = new URLSearchParams(params);
    p.set("days", next.days ?? days);
    p.set("agent_id", next.agent ?? agent);
    setParams(p, { replace });
  };
  useEffect(() => {
    if (urlAgent !== null && urlAgent !== synced.current) {
      // the URL changed (load, Back, a link): it wins, and the nav follows
      synced.current = urlAgent;
      const id = urlAgent === "all" ? null : Number(urlAgent);
      if (id !== scope) setAgentScope(id);
      if (!params.get("days")) setView({}, true);
      return;
    }
    const fromScope = scopeParam(scope);
    if (urlAgent === null || (fromScope !== synced.current && fromScope !== urlAgent)) {
      // nothing in the URL yet, or the nav's pick changed while on this page: write it in
      synced.current = fromScope;
      setView({ agent: fromScope }, true);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [urlAgent, scope]);
  return {
    days,
    agent,
    setDays: (d: string) => setView({ days: d }),
    setAgent: (a: string) => {
      synced.current = a;
      setAgentScope(a === "all" ? null : Number(a));
      setView({ agent: a });
    },
  };
}

export default function Monitor({ tabs }: { tabs?: ReactNode }) {
  const view = useMonitorView();
  const reviewOn = useFeature("review");
  const syncOn = useFeature("sync");
  const canEdit = useCanEdit();
  const { days, agent } = view;
  const navigate = useNavigate();
  const agents = useAgents();
  const [breakdownKey, setBreakdownKey] = useState<string | null>(null);
  const [allLabels, setAllLabels] = useState(false);
  const [show, setShow] = useState<MetricView>("failing");
  const judgeKey = useJudgeKey();
  const monitor = useQuery({
    queryKey: ["monitor", { agentId: agent, days }],
    queryFn: () => get<MonitorData>("/monitor", { agent_id: agent, days: Number(days) }),
    refetchInterval: (q) => (isAway(q.state.error) ? AWAY_MS : q.state.error ? false : q.state.data?.backfill_pending ? 10_000 : 60_000),
  });
  const empty = monitor.data?.totals.calls === 0;
  // an empty short period: is there anything in the last 90 days to offer instead?
  const longer = useQuery({
    queryKey: ["monitor", { agentId: agent, days: "90" }],
    queryFn: () => get<MonitorData>("/monitor", { agent_id: agent, days: 90 }),
    enabled: empty && Number(days) < 90,
    retry: false,
  });
  const agentList = agents.data ?? [];
  const agentName = agent === "all" ? "All agents" : (agentList.find((a) => String(a.id) === agent)?.name ?? monitor.data?.scope?.agent_name ?? `Agent ${agent}`);
  const tz = monitor.data?.range.tz;
  // data freshness: the newest production conversation in scope, when it is a few days old or more
  const fresh = freshness(monitor.data?.latest_call_at, tz);
  const periodOptions = (PERIODS as readonly string[]).includes(days) ? PERIODS : ([...PERIODS, days] as readonly string[]);

  const downloadCsv = (m: MonitorData, breakdown: MonitorBreakdown | null, byAgent: MonitorAgentRow[] | null) => {
    const metrics = m.metrics.filter((x) => x.type !== "sme");
    const rows: (string | number | null | undefined)[][] = [
      [`Trends: ${agentName}, last ${daysLabel(m.range.days)} (${m.range.tz ?? "UTC"}), production`],
      [`From ${m.range.from} to ${m.range.to} (UTC)`],
      [],
      ["metric_id", "metric", "slug", "kind", "scored", "passed", "failed", "pass_rate", "target", "target_source", "too_few_to_judge", "evaluated", "not_applicable", "errors", "not_measured", "not_measured_reason", "alert_breached", "average_value", "conversations_with_result", "conversations_it_applies_to"],
      ...metrics.map((x) => [
        x.metric_id,
        x.name,
        x.slug ?? "",
        x.type,
        scoredOfMetric(x),
        x.passed,
        x.failed,
        x.pass_rate,
        targetFor(x),
        x.target_source ?? (x.threshold !== null ? "alert" : "default"),
        tooFew(x) ? "yes" : "no",
        x.evaluations,
        x.not_applicable,
        x.errors,
        x.not_measured ? "yes" : "no",
        x.not_measured_reason ?? "",
        x.alert?.breached ? "yes" : "no",
        x.avg_value,
        x.coverage.scored,
        x.coverage.eligible,
      ]),
    ];
    if (byAgent) {
      rows.push([], ["breakdown", "agent", "conversations", "share_of_conversations", "scored", "passed", "failed", "pass_rate"]);
      for (const r of byAgent) rows.push(["by agent", r.name, r.calls, r.share, r.scored, r.passed, r.failed, r.pass_rate]);
    } else if (breakdown) {
      rows.push([], ["breakdown", "label", "conversations", "share_of_conversations", "scored", "failed", "pass_rate"]);
      for (const v of breakdown.values) rows.push([breakdown.key, v.value, v.calls, v.share ?? null, v.scored, v.failed, v.pass_rate]);
    }
    const slug = agentName.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
    downloadText(`trends-${slug}-${m.range.days}d-${dateIn(m.range.tz)}.csv`, toCsv(rows));
  };

  return (
    <Page width="wide">
      <PageHeader
        title="Overview"
        subtitle={
          <>
            Every production conversation is scored with the same metrics. Watch the pass rate, and see which checks fail most.
            <span className="mt-1 block text-zinc-600" data-testid="monitor-scope">
              {agentName} · last {daysLabel(days)} · production{tz ? ` · ${tzLabel(tz)}` : ""}
            </span>
            {fresh && (
              <span className="mt-0.5 block text-zinc-500" data-testid="monitor-freshness">
                {fresh.text}
                {fresh.offerLonger && Number(days) < 90 && !empty && ( /* an empty period offers longer periods itself */
                  <>
                    {" · "}
                    <button type="button" className="font-medium text-link hover:underline" data-testid="monitor-freshness-90" onClick={() => view.setDays("90")}>
                      Show 90 days
                    </button>
                  </>
                )}
              </span>
            )}
          </>
        }
        actions={
          <>
            <Select data-testid="monitor-agent" className="!w-48 max-sm:!w-full" value={agent} onChange={(e) => view.setAgent(e.target.value)} aria-label="Agent">
              <option value="all">All agents</option>
              {agentList.map((a) => (
                <option key={a.id} value={String(a.id)}>
                  {a.name}
                </option>
              ))}
              {agent !== "all" && !agentList.some((a) => String(a.id) === agent) && <option value={agent}>{agentName}</option>}
            </Select>
            <Segmented testId="monitor-period" value={days} onChange={view.setDays} options={periodOptions.map((d) => ({ value: d, label: daysLabel(d) }))} />
          </>
        }
      />
      {tabs}
      <QueryState query={monitor} skeleton={<MonitorSkeleton />}>
        {(m) => {
          const { minScored, target: overallTarget } = rulesOf(m);
          if (m.totals.calls === 0) {
            const older = longer.data;
            // the 90-day response holds 90 daily rows, oldest first: the last 30 of them are the 30-day period
            const in30 = older ? older.daily.slice(-30).reduce((n, d) => n + d.calls, 0) : 0;
            const offers = older && older.totals.calls > 0 ? ([...(Number(days) < 30 && in30 > 0 ? [["30", in30]] : []), ["90", older.totals.calls]] as [string, number][]) : [];
            const prev = m.previous?.calls ?? 0;
            return (
              <div className="space-y-3">
              <CountNotes m={m} />
              {m.backfill_pending > 0 ? (
                <Card>
                  <EmptyState icon={ChartLine} testId="monitor-copying" title="Older conversations are being copied">
                    They show up here as they are done, a few minutes for some thousand of them. Nothing is lost.
                  </EmptyState>
                </Card>
              ) : (
              <Card>
                <EmptyState
                  icon={ChartLine}
                  testId="monitor-empty"
                  title="No conversations"
                  accent={`in the last ${daysLabel(days)}.`}
                  action={
                    offers.length ? (
                      <>
                        {offers.map(([d, n]) => (
                          <Button key={d} variant={d === offers[0][0] ? "primary" : "secondary"} data-testid={`monitor-empty-show-${d}`} onClick={() => view.setDays(d)}>
                            Show {daysLabel(d)} ({fmtNumber(n)})
                          </Button>
                        ))}
                      </>
                    ) : (
                      canEdit && (
                        <LinkButton to="/calls" variant="primary">
                          {syncOn ? "Send or sync conversations" : "Add conversations"}
                        </LinkButton>
                      )
                    )
                  }
                >
                  {offers.length
                    ? `${agentName === "All agents" ? "No production conversation" : `${agentName} had no production conversation`} in this period${prev ? `; the ${daysLabel(days)} before it had ${plural(prev, "conversation")}` : ""}. Pick a longer period to see the older ones.`
                    : !canEdit
                      ? "They show up here once an admin adds them or your platform sends them."
                      : `Post finished conversations to the API${syncOn ? ", or sync them from the agent's voice platform" : ", or upload them"} (Conversations → Add conversations). Each one is scored on arrival by the metrics set to run on production conversations.`}
                </EmptyState>
              </Card>
              )}
              </div>
            );
          }
          const t = m.totals;
          const links = t.links;
          const { state, goal, below, unknown, unjudged, total, tone } = overallVerdict(t, { minScored, target: overallTarget });
          const prev = m.previous ?? { calls: 0, pass_rate: null };
          const delta = pointsDelta(t.pass_rate, prev.pass_rate);
          const breakdowns = m.breakdowns ?? [];
          const byAgent = agent === "all" && (m.by_agent ?? []).length > 1 ? (m.by_agent ?? []) : null;
          const options = [...(byAgent ? [{ id: BY_AGENT, label: "agent" }] : []), ...breakdowns.map((b) => ({ id: breakdownId(b), label: b.source === "metric" ? `${b.key} (metric)` : b.key }))];
          // the API ranks the keys by usefulness: its order, By agent first when every agent is shown
          const pickedId = options.some((o) => o.id === breakdownKey) ? breakdownKey : (options[0]?.id ?? null);
          const showAgents = pickedId === BY_AGENT && byAgent !== null;
          const breakdown = showAgents ? null : (breakdowns.find((b) => breakdownId(b) === pickedId) ?? null);
          const breakdownTotal = breakdown ? (breakdown.total ?? Math.max(1, breakdown.values.reduce((sum, v) => sum + v.calls, 0))) : 1;
          const shareOf = (v: MonitorBreakdownValue) => v.share ?? v.calls / Math.max(1, breakdownTotal);
          // an expert's verdict is not an eval; the server counts it apart (older servers sent it as a metric at 0%)
          const allMetrics = m.metrics.filter((x) => x.type !== "sme");
          const dupes = duplicateNames(allMetrics);
          const edits = new Map<string, string[]>();
          for (const x of allMetrics) if (x.edited_on) edits.set(x.edited_on, [...(edits.get(x.edited_on) ?? []), x.name]);
          // a metric that measured nothing in the period (only N/A or errors) is listed apart, with the reason
          const notMeasured = allMetrics.filter((x) => x.not_measured ?? x.evaluations === 0);
          const scoredMetrics = allMetrics.filter((x) => !notMeasured.includes(x));
          // most metrics pass everything or only measure; listing them all buries the ones that need attention
          const failingMetrics = scoredMetrics.filter((x) => x.failed > 0);
          const passingMetrics = scoredMetrics.filter((x) => x.failed === 0 && x.pass_rate !== null);
          const measuredMetrics = scoredMetrics.filter((x) => x.failed === 0 && x.pass_rate === null);
          const groupCount: Record<MetricView, number> = { failing: failingMetrics.length, passing: passingMetrics.length, measured: measuredMetrics.length, all: scoredMetrics.length };
          // an empty group is no use as a tab: it is hidden, and a pick that has emptied (another period or agent) shows All
          const metricView: MetricView = groupCount[show] > 0 ? show : "all";
          const viewTabs = (
            [
              { value: "failing", label: "Failing" },
              { value: "passing", label: passingMetrics.some((x) => x.has_rule !== false && metricState(x) !== "good") ? "No failures" : "All passing" },
              { value: "measured", label: "Measured only" },
              { value: "all", label: "All" },
            ] as { value: MetricView; label: string }[]
          )
            .filter((o) => groupCount[o.value] > 0 || o.value === metricView)
            .map((o) => ({ value: o.value, label: `${o.label} ${groupCount[o.value]}` }));
          const shownMetrics = metricView === "failing" ? failingMetrics : metricView === "passing" ? passingMetrics : metricView === "measured" ? measuredMetrics : scoredMetrics;
          const viewNote: Record<MetricView, string> = {
            failing: `Metrics that failed at least one conversation, worst first. Open a row to see the conversations that failed it.`,
            passing: `Metrics that passed every conversation they scored in this period. Open a row to see those conversations.`,
            measured: `Metrics that record a value or a label and have no pass rule, so nothing can fail them. Open a row to see the conversations they scored.`,
            all: `Every metric that scored a conversation in this period, worst first. Open a row to see its conversations.`,
          };
          const expertFailed = m.expert_failed ?? 0;
          const measured = t.measured;
          const scoreOthers = (x: MonitorMetric) =>
            canEdit && x.metric_id && !x.judging && x.coverage.scored < x.coverage.eligible ? (
              <>
                {" · "}
                <Link to={`/metrics/${x.metric_id}`} className="font-medium text-link hover:underline" onClick={(e) => e.stopPropagation()} data-testid="monitor-score-others">
                  Score the others
                </Link>
              </>
            ) : null;
          const metricName = (x: MonitorMetric) => (
            // wraps on a phone, so the pass rate stays on screen beside it
            <span className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1">
              {x.metric_id && linkTo(metricLink(x)) ? (
                <Link to={linkTo(metricLink(x))!} className="truncate font-medium text-ink hover:text-link hover:underline" title={x.name} onClick={(e) => e.stopPropagation()} data-testid="monitor-metric-link">
                  {x.name}
                </Link>
              ) : (
                <span className="truncate font-medium text-ink" title={x.name}>
                  {x.name}
                </span>
              )}
              {dupes.has(x.name) && x.slug && (
                <span className="shrink-0 font-mono text-[11px] text-zinc-500" title={`Two metrics are called “${x.name}”; this one's slug is ${x.slug} (id ${x.metric_id})`}>
                  {x.slug}
                </span>
              )}
              <KindChip type={x.type} />
              {x.health?.state === "off" && (
                <Pill size="sm" tone="grey" title="The metric is switched off: new conversations are not scored on it">
                  Off
                </Pill>
              )}
              {x.alert?.breached && (
                <Pill size="sm" tone="red" dot testId="monitor-alert-pill" title={x.alert.alerts.filter((a) => a.status === "breached" && a.applies !== false).map((a) => `${a.name || "Alert"}: below ${fmtPct(a.threshold)} over its own window`).join("\n")}>
                  Alerting
                </Pill>
              )}
            </span>
          );
          return (
            <div className="space-y-4">
              <StatGroup
                items={[
                  {
                    label: "Conversations",
                    testId: "monitor-tile-calls",
                    value: fmtNumber(t.calls),
                    caption: `${prev.calls > 0 ? `${t.calls - prev.calls > 0 ? "+" : t.calls - prev.calls < 0 ? "−" : "±"}${fmtNumber(Math.abs(t.calls - prev.calls), 0)} vs ${previousPeriod(days)}` : "no previous data"}${t.avg_duration_s ? ` · avg ${fmtDuration(t.avg_duration_s)}` : ""}`,
                    to: linkTo(links?.calls) ?? "/calls?environment=production",
                  },
                  {
                    label: "Pass rate",
                    testId: "monitor-tile-pass-rate",
                    value: (
                      <span className="inline-flex items-center gap-1.5">
                        {below && <TriangleAlert size={20} aria-label={`below the ${fmtPct(goal)} target`} />}
                        {unknown && <TriangleAlert size={20} className="text-amber-600" aria-label="judge errors" />}
                        {fmtRate(t.pass_rate)}
                      </span>
                    ),
                    caption: m.deciding_metrics === 0 ? undefined : unknown ? (
                      <span className="text-amber-700" data-testid="monitor-pass-rate-unjudged">{couldNotBeJudged(unjudged, total)}</span>
                    ) : (
                      <>
                        {unjudged > 0 && <span className="text-amber-700" data-testid="monitor-pass-rate-unjudged">{couldNotBeJudged(unjudged, total)} · </span>}
                        {`${failedCaption(t.failed, t.scored)} · ${delta !== null ? `${fmtPoints(delta)} vs ${previousPeriod(days)}` : "no previous data"}${state === "too_few" && t.pass_rate !== null ? " · too few to judge" : ""}`}
                      </>
                    ),
                    tone,
                  },
                  {
                    label: "Failing",
                    testId: "monitor-tile-failing",
                    value: fmtNumber(t.failed),
                    caption: t.failed ? "open the failing conversations" : t.incomplete ? `of ${fmtNumber(t.scored)} judged` : "nothing failing",
                    tone: t.failed ? "bad" : undefined,
                    to: linkTo(links?.failed) ?? "/calls?success=false&environment=production",
                  },
                  {
                    label: "Scored",
                    testId: "monitor-tile-scored",
                    value: fmtNumber(t.scored),
                    caption: t.calls ? `${fmtRate(t.scored / t.calls)} of conversations` : undefined,
                    to: linkTo(links?.scored),
                    captionLink: t.incomplete
                      ? { to: linkTo(links?.incomplete) ?? "/calls?success=incomplete&environment=production", text: `${fmtNumber(t.incomplete)} incomplete`, title: "Judge errors left these undecided; they are not counted as scored" }
                      : undefined,
                  },
                ]}
              />

              <CountNotes m={m} />

              {measured && measured.not_measured > 0 && (
                <Notice tone="amber" testId="monitor-not-measured">
                  <span>
                    Scored rests on {plural(measured.metrics, "metric")}. {plural(measured.not_measured, "metric")} measured nothing in this period
                    {measured.not_measured_names.length ? `: ${measured.not_measured_names.join(", ")}` : ""}. They are listed under Metrics with the reason.
                  </span>
                </Notice>
              )}

              <Card title="Daily conversations and pass rate" subtitle={tz ? `Days run midnight to midnight, ${tz === "Asia/Kolkata" ? "India time (IST)" : tz}.` : undefined} actions={<DailyLegend target={goal} minScored={minScored} edits={edits.size > 0} />}>
                <DailyChart days={m.daily} tz={tz} target={goal} minScored={minScored} edits={edits} />
              </Card>


              <div className="grid gap-4 xl:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
                <Card
                  title="Metrics"
                  subtitle={viewNote[metricView]}
                  testId="monitor-metrics"
                  actions={
                    <>
                      <Segmented<MetricView>
                        size="sm"
                        value={metricView}
                        onChange={setShow}
                        options={viewTabs}
                      />
                      <Button size="sm" variant="ghost" icon={Download} data-testid="monitor-csv" onClick={() => downloadCsv(m, breakdown, showAgents ? byAgent : null)} title="Download the metrics table and the breakdown shown as a CSV file">
                        CSV
                      </Button>
                    </>
                  }
                  pad={false}
                >
                  {scoredMetrics.length === 0 && notMeasured.length === 0 ? (
                    <EmptyState compact title="Nothing scored in this period">No metric has scored a conversation in these days.</EmptyState>
                  ) : (
                    <>
                      {shownMetrics.length === 0 && (
                        <EmptyState compact title={scoredMetrics.length === 0 ? "Nothing measured in this period" : metricView === "failing" ? "Nothing failed in this period" : "No metric in this group"}>
                          {scoredMetrics.length === 0 ? "Every metric was not applicable or could not be scored; see the reasons below." : metricView === "failing" ? "Every metric with a pass rule passed every conversation it scored." : "Pick another group above."}
                        </EmptyState>
                      )}
                      <table className="tbl" data-testid="monitor-metric-table">
                        {shownMetrics.length > 0 && (
                          <thead>
                            <tr>
                              <th>Metric</th>
                              <th className="text-right">Pass rate</th>
                              <th className="text-right max-sm:hidden">Failed</th>
                              <th className="max-lg:hidden">Daily, last {daysLabel(m.range.days)}</th>
                            </tr>
                          </thead>
                        )}
                        <tbody>
                          {groupByCategory(shownMetrics)
                            .sort((a, b) => shownMetrics.indexOf(a[1][0]) - shownMetrics.indexOf(b[1][0]))
                            .map(([category, group], _gi, groups) => (
                              <Fragment key={category}>
                                {(groups.length > 1 || category !== UNCATEGORISED) && (
                                  <tr className="tbl-group">
                                    <td colSpan={4}>
                                      {category}
                                      <span className="ml-1.5 font-normal tabular-nums text-zinc-400">{group.length}</span>
                                    </td>
                                  </tr>
                                )}
                                {group.map((x) => {
                                  const to = x.metric_id ? linkTo(metricLink(x)) : undefined;
                                  const few = tooFew(x);
                                  const unjudged = metricState(x) === "unknown" ? (x.health?.unknown ?? 0) : 0;
                                  const n = scoredOfMetric(x);
                                  const sub = [
                                    coverageText(x),
                                    x.pass_rate === null && x.avg_value !== null ? `average ${fmtNumber(x.avg_value)}` : "",
                                    x.pass_rate !== null && few ? `too few to judge (${n} scored)` : "",
                                    x.pass_rate !== null && x.target_source === "alert" ? `target ${fmtPct(targetFor(x))} (alert)` : "",
                                    unjudged ? `Judge errors: ${couldNotBeJudged(unjudged, x.health?.applicable ?? unjudged)}` : "",
                                    x.errors ? (judgeKey.waiting(x.metric_id) ? "needs a judge model key" : unjudged ? "" : `${fmtNumber(x.errors)} not scored`) : "",
                                  ].filter(Boolean);
                                  return (
                                    <tr
                                      key={x.metric_id ?? x.name}
                                      data-testid="monitor-metric-row"
                                      data-metric-id={x.metric_id ?? undefined}
                                      // every row opens something; the name inside is a real link for the keyboard
                                      className={to ? "row-link" : undefined}
                                      onClick={to ? () => navigate(to) : undefined}
                                      title={to ? (x.failed > 0 ? "Show the conversations that failed this metric" : x.pass_rate !== null ? "Show the conversations that passed this metric" : "Show the conversations this metric scored") : undefined}
                                    >
                                      {/* the name takes what the figures leave and truncates (w-full max-w-0), so the table never
                                          scrolls sideways from 768 px up; the figure columns are as wide as their content */}
                                      <td className="w-full max-w-0">
                                        {metricName(x)}
                                        {sub.length > 0 && (
                                          <div className="truncate text-[12px] text-zinc-500" title={x.errors && !judgeKey.waiting(x.metric_id) ? "The judge request failed for some conversations. Score them again from the conversation page." : undefined}>
                                            {sub.join(" · ")}
                                            {scoreOthers(x)}
                                          </div>
                                        )}
                                      </td>
                                      <td className="w-px whitespace-nowrap text-right">
                                        <RateCell rate={x.pass_rate} n={n} target={targetFor(x)} few={few} unjudged={unjudged} />
                                      </td>
                                      <td className="num w-px whitespace-nowrap text-right text-zinc-600 max-sm:hidden">{x.pass_rate !== null ? `${fmtNumber(x.failed)} of ${fmtNumber(n)}` : `${fmtNumber(x.evaluations)} scored`}</td>
                                      <td className="w-px max-lg:hidden">
                                        <Sparkline metric={x} />
                                      </td>
                                    </tr>
                                  );
                                })}
                              </Fragment>
                            ))}
                          {notMeasured.length > 0 && (
                            <>
                              <tr className="tbl-group">
                                <td colSpan={4}>
                                  Not measured in this period
                                  <span className="ml-1.5 font-normal tabular-nums text-zinc-400">{notMeasured.length}</span>
                                </td>
                              </tr>
                              {notMeasured.map((x) => {
                                const to = x.metric_id ? linkTo(x.link) : undefined;
                                return (
                                  <tr key={`nm-${x.metric_id ?? x.name}`} data-testid="monitor-not-measured-row" data-metric-id={x.metric_id ?? undefined} className={to ? "row-link" : undefined} onClick={to ? () => navigate(to) : undefined}>
                                    <td colSpan={4} className="max-w-0 whitespace-normal">
                                      {metricName(x)}
                                      <div className="text-[12px] leading-snug text-zinc-500">
                                        {/* the server's sentence already says "Not measured…"; no prefix of our own (it read twice) */}
                                        {x.not_measured_reason ?? `Not applicable on any of the ${fmtNumber(x.not_applicable)} conversations in this period.`}
                                        {x.not_applicable > 0 && x.errors > 0 ? ` (${fmtNumber(x.not_applicable)} not applicable, ${fmtNumber(x.errors)} not scored)` : ""}
                                        {scoreOthers(x)}
                                      </div>
                                    </td>
                                  </tr>
                                );
                              })}
                            </>
                          )}
                        </tbody>
                      </table>
                    </>
                  )}
                  {expertFailed > 0 && (
                    <p className="border-t border-line px-3.5 py-2.5 text-[12px] leading-snug text-zinc-500">
                      {expertFailed === 1 ? "1 conversation was" : `${fmtNumber(expertFailed)} conversations were`} failed by an expert. That counts in Failing above but is not a metric, so it is not listed here.{" "}
                      {reviewOn && (
                        <Link to="/sme" className="font-medium text-link hover:underline">
                          Open Expert review
                        </Link>
                      )}
                    </p>
                  )}
                </Card>

                <div className="min-w-0 space-y-4">
                  <Card
                    testId="monitor-breakdown"
                    title={showAgents ? "Breakdown by agent" : breakdown ? `Breakdown by ${breakdown.key.replace(/_/g, " ").toLowerCase()}` : "Breakdown"}
                    subtitle={
                      showAgents
                        ? "Every agent's share of the period's conversations and its pass rate. Open a row to see that agent here."
                        : breakdown
                          ? breakdown.source === "metric"
                            ? `Conversations grouped by the label the “${breakdown.key}” metric gave them.`
                            : `From metadata.${breakdown.key} on each conversation.`
                          : undefined
                    }
                    actions={
                      options.length > 1 ? (
                        <select
                          className="ctl !h-7 !w-40 !text-[12px] max-sm:!w-28"
                          aria-label="Break down by"
                          data-testid="monitor-breakdown-key"
                          value={pickedId ?? ""}
                          onChange={(e) => {
                            setBreakdownKey(e.target.value);
                            setAllLabels(false);
                          }}
                        >
                          {options.map((o) => (
                            <option key={o.id} value={o.id}>
                              {o.label}
                            </option>
                          ))}
                        </select>
                      ) : undefined
                    }
                    pad={false}
                  >
                    {(showAgents || (breakdown && breakdown.values.length > 0)) && (
                      <div className={cx(BREAKDOWN_GRID, "h-9 border-b border-line bg-zinc-50 text-[12px] font-medium text-zinc-500")}>
                        <span>{showAgents ? "Agent" : "Label"}</span>
                        <span className="truncate text-right" title="Share of the period's conversations, and how many">
                          Share
                        </span>
                        <span className="truncate text-right">Pass rate</span>
                      </div>
                    )}
                    {showAgents ? (
                      <ul>
                        {byAgent!.map((r) => (
                          <li key={r.agent_id ?? "none"} className="border-b border-zinc-100 last:border-b-0" data-testid="monitor-agent-row" data-agent-id={r.agent_id ?? "none"}>
                            <Link
                              to={(r.monitor_link ? linkTo(r.monitor_link) : linkTo(r.link)) ?? "/monitor"}
                              title={r.monitor_link ? `Show ${r.name} on this page` : "Open the conversations linked to no agent"}
                              className={cx(BREAKDOWN_GRID, "py-2.5 transition-colors hover:bg-zinc-50")}
                            >
                              <span className="min-w-0">
                                <span className={cx("block truncate text-[13px]", r.agent_id === null && "italic text-zinc-500")}>{r.name}</span>
                                <span className="mt-1 block h-1 overflow-hidden rounded-full bg-zinc-100">
                                  <span className="block h-full rounded-full bg-bright" style={{ width: `${r.share * 100}%` }} />
                                </span>
                              </span>
                              <span className="num truncate text-right text-zinc-400">
                                <span className="text-ink">{fmtRate(r.share)}</span> · {fmtNumber(r.calls)}
                              </span>
                              <span className="text-right">
                                <RateCell rate={r.pass_rate} n={r.scored} target={overallTarget} minScored={minScored} bar={false} />
                              </span>
                            </Link>
                          </li>
                        ))}
                      </ul>
                    ) : !breakdown || breakdown.values.length === 0 ? (
                      <div className="px-3.5 py-5 text-[12.5px] leading-relaxed text-zinc-500">
                        <AdminOnly fallback="No conversation in this period has a label to group by.">
                          Install a label metric such as Customer intent from the{" "}
                          <Link to="/metrics/library" className="font-medium text-link hover:underline">
                            eval library
                          </Link>
                          , or send <span className="font-mono text-[11px] text-zinc-700">metadata.intent</span> with each conversation, to see volume and quality by what people wanted.
                        </AdminOnly>
                      </div>
                    ) : (
                      <ul>
                        {(allLabels ? breakdown.values : breakdown.values.slice(0, BREAKDOWN_ROWS)).map((v) => (
                          <li key={`${v.no_label ? "nl:" : ""}${v.value}`} className="border-b border-zinc-100 last:border-b-0" data-testid="monitor-breakdown-row" data-no-label={v.no_label ? "true" : undefined}>
                            <Link to={linkTo(v.link) ?? legacyBreakdownLink(breakdown, v.value)} className={cx(BREAKDOWN_GRID, "py-2.5 transition-colors hover:bg-zinc-50")}>
                              <span className="min-w-0">
                                <span className={cx("block truncate text-[13px]", v.no_label && "italic text-zinc-500")} title={v.no_label ? "Conversations with no usable label: missing, empty, a number, or longer than 60 characters" : v.value}>
                                  {v.value || "(empty)"}
                                </span>
                                <span className="mt-1 block h-1 overflow-hidden rounded-full bg-zinc-100">
                                  <span className={cx("block h-full rounded-full", v.no_label ? "bg-zinc-300" : "bg-bright")} style={{ width: `${shareOf(v) * 100}%` }} />
                                </span>
                              </span>
                              <span className="num truncate text-right text-zinc-400">
                                <span className="text-ink">{fmtRate(shareOf(v))}</span> · {fmtNumber(v.calls)}
                              </span>
                              <span className="text-right">
                                <RateCell rate={v.pass_rate} n={v.scored} target={overallTarget} minScored={minScored} bar={false} />
                              </span>
                            </Link>
                          </li>
                        ))}
                      </ul>
                    )}
                    {breakdown && !showAgents && breakdown.values.length > BREAKDOWN_ROWS && (
                      <button type="button" className="w-full border-t border-line px-3.5 py-1.5 text-left text-[12px] text-zinc-500 hover:text-ink" onClick={() => setAllLabels(!allLabels)}>
                        {allLabels ? "Show fewer" : `Show all ${breakdown.values.length} labels`}
                      </button>
                    )}
                  </Card>

                  <Card
                    title="Recent failures"
                    actions={
                      <Link to={linkTo(links?.failed) ?? "/calls?success=false&environment=production"} className="text-[12.5px] font-medium text-link hover:underline" data-testid="monitor-all-failing">
                        All failing
                      </Link>
                    }
                    pad={false}
                  >
                    {m.recent_failures.length === 0 ? (
                      t.incomplete ? (
                        <EmptyState compact title={`No failures among the ${fmtNumber(t.scored)} judged`}>{fmtNumber(t.incomplete)} could not be judged.</EmptyState>
                      ) : (
                        <EmptyState compact title="Nothing failed">No conversation failed in this period.</EmptyState>
                      )
                    ) : (
                      <ul>
                        {m.recent_failures.slice(0, RECENT_FAILURES).map((f) => (
                          <li key={f.id} className="border-b border-zinc-100 last:border-b-0">
                            <Link to={`/calls/${f.id}`} className="block px-3.5 py-2.5 transition-colors hover:bg-zinc-50">
                              <div className="flex items-baseline justify-between gap-3">
                                <span className="min-w-0 truncate font-mono text-[12px] text-ink" title={f.external_id || undefined}>
                                  {f.external_id || `call ${f.id}`}
                                </span>
                                <span className="num shrink-0 text-[12px] text-zinc-400">{fmtDateTime(f.started_at)}</span>
                              </div>
                              <div className="mt-1.5 flex min-w-0 items-center gap-1">
                                {f.failed_metrics.slice(0, 2).map(resultName).map((name) => (
                                  <Pill key={name} size="sm" tone="grey" className="min-w-0 max-w-[60%] !shrink" title={name}>
                                    <span className="truncate">{name}</span>
                                  </Pill>
                                ))}
                                {f.failed_metrics.length > 2 && (
                                  <Pill size="sm" tone="grey" title={f.failed_metrics.slice(2).map(resultName).join(", ")}>
                                    +{f.failed_metrics.length - 2}
                                  </Pill>
                                )}
                                {f.agent_name && (
                                  <span className="ml-auto min-w-0 shrink truncate pl-2 text-[12px] text-zinc-500" title={f.agent_name}>
                                    {f.agent_name}
                                  </span>
                                )}
                              </div>
                            </Link>
                          </li>
                        ))}
                      </ul>
                    )}
                  </Card>
                </div>
              </div>
            </div>
          );
        }}
      </QueryState>
    </Page>
  );
}
