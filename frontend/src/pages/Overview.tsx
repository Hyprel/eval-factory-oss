// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useQuery } from "@tanstack/react-query";
import { Bell, CheckCircle2, TriangleAlert } from "lucide-react";
import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { AdminOnly } from "../components/Access";
import { CountNotes } from "../components/CountNotes";
import { DailyChart, DailyLegend } from "../components/DailyChart";
import { reasonFor, stateOf as alertStateOf } from "../components/alerts/model";
import { useFirstSetup } from "../components/GetStarted";
import { LoopBand, VoiceBand } from "../components/OverviewBands";
import { Card, Page, PageHeader, Pill, QueryState, Skeleton, StatGroup, cx } from "../components/ui";
import { get } from "../lib/api";
import { useCanEdit } from "../lib/auth";
import { couldNotBeJudged, duplicateNames, failedCaption, fmtPoints, fmtRate, freshness, linkTo, metricState, overallVerdict, pointsDelta, rateState, rulesOf, scoredOfMetric, targetFor, tzLabel } from "../lib/evalRules";
import { fmtNumber, fmtPct, plural } from "../lib/format";
import { useFeature } from "../lib/features";
import { useAlerts, useMe } from "../lib/hooks";
import type { VoiceOverview } from "../lib/overviewTypes";
import type { Monitor, MonitorMetric } from "../lib/types";
import { windowLabel } from "./Alerts";

/** The window every number on this page covers. */
const DAYS = 30;
/** The Overview is always every agent: the nav's agent pick never narrows it, and its links say so. */
const ALL = "all";
const ONLINE_EVALS = `/monitor?days=${DAYS}&agent_id=${ALL}`;
/** Where the freshness note sends the reader when the newest conversation is older than a week. */
const ONLINE_EVALS_90 = `/monitor?days=90&agent_id=${ALL}`;
const BELOW_TARGET_SHOWN = 5;

const linkCls = "text-[12.5px] font-medium text-link hover:underline";

function TilesSkeleton() {
  return (
    <div className="stat-bar grid grid-cols-2 xl:grid-cols-4" role="status" aria-label="Loading">
      {[0, 1, 2, 3].map((i) => (
        <div key={i} className="px-4 py-3.5">
          <Skeleton className="h-2.5 w-20" />
          <Skeleton className="mt-3 h-6 w-16" />
          <Skeleton className="mt-2.5 h-2.5 w-32" />
        </div>
      ))}
    </div>
  );
}

/** A change in points against the previous period, coloured only when both periods have enough to judge. */
function Delta({ now, before, judged }: { now: number | null; before: number | null; judged: boolean }) {
  const d = pointsDelta(now, before);
  if (d === null) return <span className="text-zinc-400">–</span>;
  return <span className={cx("num", !judged || d === 0 ? "text-zinc-500" : d > 0 ? "text-emerald-700" : "text-red-700")}>{fmtPoints(d)}</span>;
}

/** One row per agent: conversations, pass rate, against the previous 30 days, failing, open root causes. */
function AgentsCard({ m }: { m: Monitor }) {
  const loopOn = useFeature("loop");
  const rows = m.by_agent ?? [];
  const { minScored, target } = rulesOf(m);
  return (
    <Card
      title="Agents"
      subtitle={`Every agent, last ${DAYS} days. Open a row to see that agent on Trends.`}
      testId="overview-agents"
      pad={false}
      actions={
        <Link to={ONLINE_EVALS} className={linkCls}>
          Trends
        </Link>
      }
    >
      {rows.length === 0 ? (
        <div className="px-3.5 py-5 text-[12.5px] text-zinc-500">
          No agent yet.
          <AdminOnly>
            {" "}
            <Link to="/agents" className="font-medium text-link hover:underline">
              Add or import one
            </Link>
            .
          </AdminOnly>
        </div>
      ) : (
        <table className="tbl max-sm:[&_td]:px-2 max-sm:[&_th]:px-2">
          <thead>
            <tr>
              <th>Agent</th>
              <th className="text-right">
                <span className="max-sm:hidden">Conversations</span>
                <span className="sm:hidden" title="Conversations">Calls</span>
              </th>
              <th className="text-right">
                <span className="max-sm:hidden">Pass rate</span>
                <span className="sm:hidden" title="Pass rate">Pass</span>
              </th>
              <th className="text-right max-sm:hidden">vs previous</th>
              <th className="text-right">Failing</th>
              <th className="text-right max-lg:hidden" title="Root causes not closed yet, of any date">
                Open root causes
              </th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => {
              const to = linkTo(r.monitor_link) ?? linkTo(r.link) ?? ONLINE_EVALS;
              const rowState = rateState({ passed: r.passed, failed: r.failed, unknown: r.incomplete, rate: r.pass_rate, target, minScored });
              const few = rowState === "too_few";
              // the previous period sends no scored count: fewer conversations than the rule means fewer scored too
              const prevFew = r.previous.pass_rate === null || r.previous.calls < minScored;
              const low = rowState === "bad";
              return (
                <tr key={r.agent_id ?? "none"} data-testid="overview-agent-row" data-agent-id={r.agent_id ?? "none"}>
                  <td>
                    {/* the name is cut, not the numbers: at 375 px the row must fit the card without a hidden scroll */}
                    <Link to={to} className={cx("block max-w-[260px] truncate font-medium max-sm:max-w-[96px] hover:text-link hover:underline", r.agent_id === null ? "italic text-zinc-500" : "text-ink")} title={r.agent_id === null ? "Conversations linked to no agent" : `${r.name} on Trends, last ${DAYS} days`}>
                      {r.name}
                    </Link>
                  </td>
                  <td className="num text-right">
                    <Link to={linkTo(r.link) ?? to} className="hover:text-link hover:underline">
                      {fmtNumber(r.calls)}
                    </Link>
                  </td>
                  <td className="num whitespace-nowrap text-right" title={rowState === "unknown" ? couldNotBeJudged(r.incomplete, r.scored + r.incomplete) : few && r.pass_rate !== null ? `Only ${r.scored} scored: too few to judge` : failedCaption(r.failed, r.scored)}>
                    {rowState === "unknown" && <TriangleAlert className="mr-1 inline h-3.5 w-3.5 align-[-2px] text-amber-600" aria-label={couldNotBeJudged(r.incomplete, r.scored + r.incomplete)} />}
                    <span className={cx("font-display text-[14px] font-semibold tracking-[-0.01em]", few ? "text-zinc-400" : low ? "text-red-700" : "text-ink")}>{fmtRate(r.pass_rate)}</span>
                  </td>
                  <td className="whitespace-nowrap text-right max-sm:hidden">
                    <Delta now={rowState === "unknown" ? null : r.pass_rate} before={r.previous.pass_rate} judged={(rowState === "good" || rowState === "bad") && !prevFew} />
                  </td>
                  <td className="num text-right">
                    {r.failed ? (
                      <Link to={linkTo(r.links.failed) ?? to} className="font-medium text-red-700 hover:underline">
                        {fmtNumber(r.failed)}
                      </Link>
                    ) : (
                      <span className="text-zinc-400">0</span>
                    )}
                  </td>
                  <td className="num text-right text-zinc-600 max-lg:hidden">
                    {r.open_issues === null ? (
                      <span className="text-zinc-400">–</span>
                    ) : r.open_issues > 0 && r.agent_id !== null && loopOn ? (
                      <Link to={`/loop?agent_id=${r.agent_id}`} className="hover:text-link hover:underline">
                        {fmtNumber(r.open_issues)}
                      </Link>
                    ) : (
                      fmtNumber(r.open_issues)
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}
    </Card>
  );
}

/** Metrics with enough data below their target, biggest gap first. A breached alert adds a pill, never hides a row. */
function BelowTargetCard({ m }: { m: Monitor | undefined }) {
  const metrics = (m?.metrics ?? []).filter((x) => x.type !== "sme");
  const minResults = metrics.find((x) => x.health)?.health?.min_results ?? 20;
  const dupes = duplicateNames(metrics);
  const states = new Map(metrics.map((x) => [x, metricState(x)] as const)); // "none": no pass rule, never coloured
  const stateOf = (x: MonitorMetric) => states.get(x);
  const judged = metrics.filter((x) => !x.not_measured && x.pass_rate !== null);
  const below = metrics
    .filter((x) => stateOf(x) === "bad")
    .sort((a, b) => targetFor(b) - (b.pass_rate ?? 0) - (targetFor(a) - (a.pass_rate ?? 0)));
  // judge errors could decide these: neither met nor missed, so never the green check
  const unknown = metrics.filter((x) => stateOf(x) === "unknown").length;
  const thin = judged.filter((x) => stateOf(x) === "too_few").length;
  const notMeasured = metrics.filter((x) => x.not_measured).length;
  // why nothing is listed when no metric passes or has judge errors: too little data, all switched off, or none with a pass or fail
  const nothingJudged =
    metrics.length === 0 || metrics.some((x) => stateOf(x) !== "none")
      ? `No switched-on metric with a pass or fail has ${minResults} results in the last ${DAYS} days yet.`
      : metrics.some((x) => x.health?.state === "off")
        ? "Every metric with a pass or fail is switched off."
        : "No metric has a pass or fail to set against a target.";
  const shown = below.slice(0, BELOW_TARGET_SHOWN);
  const nameOf = (x: MonitorMetric) => (dupes.has(x.name) && x.slug ? `${x.name} (${x.slug})` : x.name);
  return (
    <Card
      title="Metrics below target"
      subtitle={`Pass rate over the last ${DAYS} days against each metric's target (its strictest alert, else ${fmtPct(m?.rules?.default_target ?? 0.9)}), biggest gap first.`}
      testId="overview-below-target"
      pad={false}
      actions={
        <Link to={ONLINE_EVALS} className={linkCls}>
          Trends
        </Link>
      }
    >
      {!m ? (
        <div className="px-3.5 py-5 text-[12.5px] text-zinc-500">Loading…</div>
      ) : shown.length === 0 ? (
        <div className="flex items-start gap-2.5 px-3.5 py-5 text-[12.5px] leading-relaxed text-zinc-500">
          {unknown > 0 ? (
            <>
              <TriangleAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
              <span data-testid="overview-below-target-unknown">{plural(unknown, "metric")} {unknown === 1 ? "has" : "have"} judge errors.</span>
            </>
          ) : metrics.some((x) => stateOf(x) === "good") ? (
            <>
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
              <span>Every metric with enough data meets its target.</span>
            </>
          ) : (
            <span>{nothingJudged}</span>
          )}
        </div>
      ) : (
        <ul>
          {shown.map((metric) => {
            const target = targetFor(metric);
            const n = scoredOfMetric(metric);
            return (
              <li key={metric.metric_id ?? metric.name} className="border-b border-zinc-100 last:border-b-0" data-testid="overview-below-target-row" data-metric-id={metric.metric_id ?? undefined}>
                <Link to={linkTo(metric.links?.failed ?? metric.link) ?? ONLINE_EVALS} className="block px-3.5 py-2.5 hover:bg-zinc-50">
                  <div className="flex items-baseline justify-between gap-3">
                    <span className="flex min-w-0 items-center gap-2">
                      <span className="truncate text-[13px] font-medium" title={nameOf(metric)}>
                        {nameOf(metric)}
                      </span>
                      {metric.alert?.breached && (
                        <Pill size="sm" tone="red" dot testId="overview-alert-pill">
                          Alerting
                        </Pill>
                      )}
                    </span>
                    <span className="num shrink-0 font-display font-semibold tracking-[-0.01em] text-red-700">{fmtRate(metric.pass_rate)}</span>
                  </div>
                  <div className="mt-1.5 flex items-center gap-2">
                    <span className="relative h-1 flex-1 overflow-hidden rounded-full bg-zinc-100">
                      <span className="block h-full rounded-full bg-red-500" style={{ width: `${(metric.pass_rate ?? 0) * 100}%` }} />
                      {/* the target, so the gap is visible */}
                      <span className="absolute inset-y-0 w-px bg-zinc-500" style={{ left: `${target * 100}%` }} />
                    </span>
                    <span className="num shrink-0 text-zinc-500">
                      {failedCaption(metric.failed, n)} · target {fmtPct(target)}
                    </span>
                  </div>
                </Link>
              </li>
            );
          })}
        </ul>
      )}
      {m && (below.length > BELOW_TARGET_SHOWN || (unknown > 0 && shown.length > 0) || thin > 0 || notMeasured > 0) && (
        <p className="border-t border-line px-3.5 py-2.5 text-[12px] leading-snug text-zinc-500">
          {[
            below.length > BELOW_TARGET_SHOWN ? `${below.length - BELOW_TARGET_SHOWN} more below target.` : "",
            unknown > 0 && shown.length > 0 ? `${plural(unknown, "other metric")} ${unknown === 1 ? "has" : "have"} judge errors.` : "",
            thin > 0 ? `${plural(thin, "metric")} ${thin === 1 ? "has" : "have"} too few to judge (under ${minResults} results).` : "",
            notMeasured > 0 ? `${plural(notMeasured, "metric")} measured nothing.` : "",
          ]
            .filter(Boolean)
            .join(" ")}{" "}
          <Link to={ONLINE_EVALS} className="font-medium text-link hover:underline">
            See all on Trends
          </Link>
        </p>
      )}
    </Card>
  );
}

export default function Overview({ tabs }: { tabs?: ReactNode }) {
  const me = useMe();
  const canEdit = useCanEdit();
  // never the nav's agent: the same query Trends makes for "All agents, 30 days", so the two share a cache
  const monitor = useQuery({
    queryKey: ["monitor", { agentId: ALL, days: String(DAYS) }],
    queryFn: () => get<Monitor>("/monitor", { days: DAYS, agent_id: ALL }),
    retry: false,
  });
  const alerts = useAlerts();
  const alertsOn = useFeature("alerts");
  const loopOn = useFeature("loop");
  const breached = (alerts.data ?? []).filter((a) => alertStateOf(a) === "breached");
  const watching = (alerts.data ?? []).filter((a) => a.enabled).length;
  const alertStates = (alerts.data ?? []).map(alertStateOf).filter((x) => x !== "disabled" && x !== "metric_off");
  const alertsUnknown = alertStates.filter((x) => x === "judge_errors").length;
  const alertsGood = alertStates.filter((x) => x === "ok").length;
  const alertsOff = (alerts.data ?? []).filter((a) => a.enabled && a.status === "metric_off").length;
  // an informational metric has no health: it is not switched off, it has no pass or fail
  const alertsUndecided = (alerts.data ?? []).filter((a) => a.enabled && a.status === "metric_off" && a.health === null).length;
  const alertsSwitchedOff = alertsOff - alertsUndecided;
  const judgeErrors = `${alertsUnknown} of ${plural(watching, "alert")} ${alertsUnknown === 1 ? "has" : "have"} judge errors`;
  const m = monitor.data;
  const tz = m?.range.tz ?? me.data?.project.timezone;
  const { minScored, target } = rulesOf(m);
  // data freshness: the newest production conversation (any agent), when it is a few days old or more
  const fresh = freshness(m?.latest_call_at, tz);
  // the same query as the Voice calls card: with no recorded call in the period and none ever, the card is left out
  const voice = useQuery({ queryKey: ["overview", "voice", { days: DAYS }], queryFn: () => get<VoiceOverview>("/overview/voice", { days: DAYS }) });
  const showVoice = !(voice.data && voice.data.calls === 0 && voice.data.recorded_ever === false);
  const setup = useFirstSetup(tabs); if (setup) return setup;

  return (
    <Page>
      <PageHeader
        title="Overview"
        subtitle={
          <>
            <span className="block font-medium text-zinc-700" data-testid="overview-scope">
              All agents · last {DAYS} days · production{tz ? ` · ${tzLabel(tz)}` : ""}
            </span>
            <span className="mt-0.5 block">What is failing, and how far each fix has got. The agent picked in the sidebar does not narrow this page.</span>
            {fresh && (
              <span className="mt-0.5 block" data-testid="overview-freshness">
                {fresh.text}
                {fresh.offerLonger && (
                  <>
                    {" · "}
                    <Link to={ONLINE_EVALS_90} className="font-medium text-link hover:underline" data-testid="overview-freshness-90">
                      Show 90 days
                    </Link>
                  </>
                )}
              </span>
            )}
          </>
        }
      />
      {tabs}
      <div className="space-y-4">
        <QueryState query={monitor} skeleton={<TilesSkeleton />}>
          {(d) => {
            const t = d.totals;
            const { state, goal, below, unknown, unjudged, total, tone } = overallVerdict(t, { minScored, target });
            const anyAlert = (alerts.data ?? []).length > 0;
            const delta = pointsDelta(t.pass_rate, d.previous?.pass_rate);
            // no metric decides: say so, and where nothing has an outcome at all, leave the two empty outcome tiles out
            const undecided = d.deciding_metrics === 0;
            const noOutcome = undecided && !t.scored;
            return (
              <>
              <StatGroup
                items={[
                  {
                    label: "Conversations",
                    testId: "overview-tile-calls",
                    value: fmtNumber(t.calls),
                    caption: t.calls ? `${fmtNumber(t.scored)} scored${t.incomplete ? ` · ${fmtNumber(t.incomplete)} incomplete` : ""}` : d.backfill_pending ? "not copied yet" : "nothing received yet",
                    to: linkTo(t.links?.calls) ?? `/calls?environment=production&days=${DAYS}&agent_id=${ALL}`,
                  },
                  ...(noOutcome ? [] : [{
                    label: "Pass rate",
                    testId: "overview-tile-pass-rate",
                    // the same treatment as on Trends: a warning icon and red when judged below the target
                    value: (
                      <span className="inline-flex items-center gap-1.5">
                        {below && <TriangleAlert size={20} aria-label={`below the ${fmtPct(goal)} target`} />}
                        {unknown && <TriangleAlert size={20} className="text-amber-600" aria-label="judge errors" />}
                        {fmtRate(t.pass_rate)}
                      </span>
                    ),
                    caption: d.deciding_metrics === 0 ? undefined : unknown ? (
                      <span className="text-amber-700" data-testid="overview-pass-rate-unjudged">{couldNotBeJudged(unjudged, total)}</span>
                    ) : (
                      <>
                        {unjudged > 0 && <span className="text-amber-700" data-testid="overview-pass-rate-unjudged">{couldNotBeJudged(unjudged, total)} · </span>}
                        {`${failedCaption(t.failed, t.scored)} · ${delta !== null ? `${fmtPoints(delta)} vs previous ${DAYS} days` : "no previous data"}${state === "too_few" && t.pass_rate !== null ? " · too few to judge" : ""}`}
                      </>
                    ),
                    tone,
                    to: ONLINE_EVALS,
                  },
                  {
                    label: "Failing",
                    testId: "overview-tile-failing",
                    value: fmtNumber(t.failed),
                    caption: t.failed ? "open the failing conversations" : t.incomplete ? `of ${fmtNumber(t.scored)} judged` : "nothing failing",
                    tone: t.failed ? ("bad" as const) : undefined,
                    to: linkTo(t.links?.failed) ?? `/calls?success=false&environment=production&days=${DAYS}&agent_id=${ALL}`,
                  }]),
                  ...(!alertsOn ? [] : [{
                    label: alerts.data && (!anyAlert || !watching) ? "Alerts" : "Alerting now",
                    testId: "overview-tile-alerts",
                    // no alert at all, or every alert turned off: a call to action, not a 0 that reads as "all clear"
                    value: !alerts.data ? "–" : !anyAlert ? "None set" : !watching ? "All off" : alertsUnknown === watching ? "–" : fmtNumber(breached.length),
                    caption: alerts.isError ? "could not be loaded" : !alerts.data ? undefined : !anyAlert ? (
                      canEdit ? <span className="font-medium text-link">Set an alert →</span> : "nothing is watching production"
                    ) : !watching ? (
                      <span className="font-medium text-link">All alerts are turned off →</span>
                    ) : breached.length ? (
                      "listed below"
                    ) : alertsUnknown ? (
                      judgeErrors
                    ) : (
                      `${plural(watching, "alert")} watching production`
                    ),
                    tone: breached.length ? ("bad" as const) : alertsUnknown ? ("warn" as const) : undefined,
                    to: "/alerts",
                  }]),
                ]}
              />
              {undecided && (
                <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-line bg-panel px-4 py-3.5" data-testid="no-deciding-metric">
                  <p className="text-[13.5px] font-medium text-ink">No metric decides whether a conversation passed yet</p>
                  <Button asChild size="sm">
                    <Link to="/metrics">Open Metrics</Link>
                  </Button>
                </div>
              )}
              <CountNotes m={d} decidingSaid />
              </>
            );
          }}
        </QueryState>

        <Card title="Daily conversations and pass rate" subtitle={`Every production conversation of the last ${DAYS} days, by the day it happened${tz ? ` (${tzLabel(tz)})` : ""}.`} actions={<DailyLegend target={target} minScored={minScored} />}>
          {/* the same height while loading, so the page does not jump when the chart arrives */}
          {m ? <DailyChart days={m.daily} compact tz={tz} target={m.totals.target ?? target} minScored={minScored} /> : <div className="h-[168px]" />}
        </Card>

        {m && <AgentsCard m={m} />}

        <div className={cx("grid grid-cols-1 gap-4", alertsOn && "lg:grid-cols-2")}>
          {alertsOn && (
          <Card
            title="Alerts"
            subtitle={breached.length ? `${fmtNumber(breached.length)} alerting right now. Each alert is judged over its own window.` : undefined}
            pad={false}
            actions={
              <Link to="/alerts" className={linkCls}>
                All alerts
              </Link>
            }
          >
            {breached.length > 0 ? (
              <ul>
                {breached.map((a) => {
                  // a breached alert stays breached with few results or judge errors: say that, as the Alerts page does
                  const reason = reasonFor(a.health);
                  return (
                  <li key={a.id} className="border-b border-zinc-100 last:border-b-0">
                    <Link to="/alerts" className="flex items-center justify-between gap-3 px-3.5 py-2.5 hover:bg-zinc-50">
                      <span className="min-w-0">
                        <span className="block truncate text-[13px] font-medium">{a.name || a.metric_name}</span>
                        <span className={cx("block text-[12px] text-zinc-500", !reason && "truncate")}>
                          {reason ? (
                            <>{a.metric_name} · {reason} ·</>
                          ) : (
                            <>{a.metric_name} is at <span className="font-medium text-red-700">{fmtRate(a.current.pass_rate)}</span></>
                          )}{" "}
                          over the {windowLabel(a.window_hours)}, alert below {fmtPct(a.threshold)}
                        </span>
                      </span>
                      <Pill tone="red" dot>
                        Alerting
                      </Pill>
                    </Link>
                  </li>
                  );
                })}
              </ul>
            ) : (
              <div className="flex items-start gap-2.5 px-3.5 py-5 text-[12.5px] leading-relaxed text-zinc-500">
                {alerts.isError ? (
                  <>
                    <TriangleAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
                    <span data-testid="overview-alerts-failed">The alerts could not be loaded, so this page cannot say whether anything is alerting.</span>
                  </>
                ) : (alerts.data ?? []).length > 0 && !watching ? (
                  <>
                    <Bell className="mt-0.5 h-4 w-4 shrink-0 text-zinc-400" />
                    <span>
                      All alerts are turned off, so nothing is watching production.
                      {canEdit && (
                        <>
                          {" "}
                          <Link to="/alerts" className="font-medium text-link hover:underline">
                            Turn one on
                          </Link>{" "}
                          to hear when a metric drops.
                        </>
                      )}
                    </span>
                  </>
                ) : (alerts.data ?? []).length > 0 && alertsUnknown > 0 ? (
                  <>
                    <TriangleAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
                    <span data-testid="overview-alerts-unknown" className="text-amber-700">
                      {judgeErrors}.
                    </span>
                  </>
                ) : (alerts.data ?? []).length > 0 && alertsGood < watching ? (
                  <>
                    <Bell className="mt-0.5 h-4 w-4 shrink-0 text-zinc-400" />
                    <span>
                      Nothing is alerting.
                      {alertsSwitchedOff > 0 && ` ${alertsSwitchedOff} of ${plural(watching, "alert")} ${alertsSwitchedOff === 1 ? "watches" : "watch"} a metric that is switched off.`}
                      {alertsUndecided > 0 && ` ${alertsUndecided} of ${plural(watching, "alert")} ${alertsUndecided === 1 ? "watches" : "watch"} a metric that has no pass or fail.`}
                      {watching - alertsGood - alertsOff > 0 && ` ${watching - alertsGood - alertsOff} of ${plural(watching, "alert")} ${watching - alertsGood - alertsOff === 1 ? "has" : "have"} too little data to judge yet.`}
                    </span>
                  </>
                ) : (alerts.data ?? []).length > 0 ? (
                  <>
                    <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
                    <span>Nothing is alerting. {plural(watching, "alert")} watching production.</span>
                  </>
                ) : (
                  <>
                    <Bell className="mt-0.5 h-4 w-4 shrink-0 text-zinc-400" />
                    <span>
                      Nothing is watching production yet.
                      {canEdit && (
                        <>
                          {" "}
                          <Link to="/alerts" className="font-medium text-link hover:underline">
                            Set an alert
                          </Link>{" "}
                          on the metric you care most about.
                        </>
                      )}
                    </span>
                  </>
                )}
              </div>
            )}
          </Card>

          )}
          <BelowTargetCard m={m} />
        </div>

        <div className={cx("grid grid-cols-1 gap-4", showVoice && loopOn && "lg:grid-cols-2")}>
          {loopOn && <LoopBand days={DAYS} />}
          {showVoice && <VoiceBand days={DAYS} conversations={m?.totals.calls} />}
        </div>
      </div>
    </Page>
  );
}
