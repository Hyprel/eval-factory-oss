// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useQuery } from "@tanstack/react-query";
import { PhoneCall, Play } from "lucide-react";
import { Link } from "react-router-dom";
import { get } from "../lib/api";
import { fmtDuration, fmtNumber, fmtRelative, plural } from "../lib/format";
import type { VoiceOverview } from "../lib/overviewTypes";
import type { LoopSummary } from "../lib/loopTypes";
import { Card, LinkButton, VerdictPill, cx } from "./ui";

/** Response times in one unit, so the average and the p95 read side by side. */
const seconds = (ms: number | null) => (ms === null ? "–" : ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`);

const linkCls = "text-[12.5px] font-medium text-link hover:underline";

/**
 * Where the root causes stand: one bar split three ways, so the parts add up to the total in front of the reader. Only
 * "fixed and confirmed" is drawn as progress (green); in progress is grey (3:1 or more on its track), needs a person amber, so 0 of 17
 * fixed reads as not started, never as a full bar. The legend dots use the same colours.
 */
function RootCauses({ summary }: { summary: LoopSummary }) {
  const i = summary.issues;
  if (!i) return null;
  const parts = [
    { key: "confirmed", label: "Fixed and confirmed", count: i.confirmed, bar: "bg-emerald-600", text: "text-emerald-700", to: "/loop?stage=closed" },
    { key: "progress", label: "In progress", count: i.in_progress, bar: "bg-zinc-400", text: "text-ink", to: "/loop?state=in_progress" },
    { key: "person", label: i.escalated === 1 ? "Needs a person" : "Need a person", count: i.escalated, bar: "bg-amber-600", text: "text-amber-700", to: "/loop?stage=escalated" },
    // closed by a person, not confirmed in production: its own grey segment so the parts still add up to the total
    ...(i.closed > i.confirmed ? [{ key: "closed_by_person", label: "Closed by a person", count: i.closed - i.confirmed, bar: "bg-zinc-300", text: "text-ink", to: "/loop?stage=closed" }] : []),
  ];
  const rate = i.total ? i.confirmed / i.total : 0;
  return (
    <div className="px-4 py-3.5">
      <div className="kicker">Root causes fixed · all time</div>
      <div className="mt-1 flex items-baseline gap-2">
        {/* ink, not green: the share still open is the news, and green is kept for what is confirmed */}
        <span className="font-display text-[30px] font-semibold leading-none tracking-[-0.03em] tabular-nums text-ink">{i.total ? `${Math.round(rate * 100)}%` : "–"}</span>
        <span className="text-[12.5px] text-zinc-500">
          {i.confirmed} of {plural(i.total, "root cause")} fixed and confirmed in production
        </span>
      </div>
      <div className="mt-3 flex h-2 gap-0.5 overflow-hidden rounded-full bg-zinc-100" role="img" aria-label={parts.map((x) => `${x.count} ${x.label.toLowerCase()}`).join(", ")}>
        {parts.filter((x) => x.count > 0).map((x) => (
          <span key={x.key} className={cx("h-full transition-[flex-grow] duration-500", x.bar)} style={{ flexGrow: x.count, flexBasis: 0 }} />
        ))}
      </div>
      <ul className={cx("mt-3 grid gap-2", parts.length > 3 ? "grid-cols-4" : "grid-cols-3")}>
        {parts.map((x) => (
          <li key={x.key} className="min-w-0">
            <Link to={x.to} className="group block rounded-md px-1 py-0.5 -mx-1 hover:bg-zinc-50">
              <span className="flex items-center gap-1.5 text-[12px] font-medium text-zinc-600">
                <span className={cx("h-2 w-2 shrink-0 rounded-full", x.count ? x.bar : "bg-zinc-200")} />
                <span className="truncate group-hover:underline">{x.label}</span>
              </span>
              <span className={cx("font-display mt-1 block text-[22px] font-semibold leading-none tracking-[-0.03em] tabular-nums", x.count ? x.text : "text-zinc-400")}>{fmtNumber(x.count)}</span>
            </Link>
          </li>
        ))}
      </ul>
    </div>
  );
}

/**
 * The loop on the Overview. Conversation counts cover the same `days` as the tiles (the API's window); root
 * causes have no date, so their counts are all time and say so.
 */
export function LoopBand({ days }: { days?: number }) {
  const scope = days ? { days } : {};
  const q = useQuery({ queryKey: ["loop", "summary", scope], queryFn: () => get<LoopSummary>("/loop/summary", scope) });
  const s = q.data;
  const i = s?.issues;
  const w = s?.window;
  const period = w && !w.all_time && w.days ? (w.days === 1 ? " today" : ` in the last ${w.days} days`) : days ? (days === 1 ? " today" : ` in the last ${days} days`) : "";
  // failing conversations with no agent: the pass rate above counts them, the loop cannot follow a fix for them
  const unlinked = w ? w.failed_no_agent : (i?.left_out?.failed_no_agent ?? 0);
  const noAgent = `${plural(unlinked, "failing conversation")}${period} ${unlinked === 1 ? "has" : "have"} no agent, so ${unlinked === 1 ? "it is" : "they are"} not in the loop.`;
  return (
    <Card
      title="Improvement loop"
      testId="overview-loop"
      subtitle={`Failing production conversations linked to an agent${period}, grouped into root causes and followed until the fix is confirmed.`}
      pad={false}
      actions={
        <Link to="/loop" className={linkCls}>
          Open the loop
        </Link>
      }
    >
      {!s ? (
        <div className="px-4 py-5 text-[12.5px] text-zinc-500">{q.isError ? "The loop could not be loaded." : "Loading…"}</div>
      ) : s.total === 0 || !i ? (
        <div className="px-4 py-5 text-[12.5px] text-zinc-500">
          {unlinked ? `No conversation linked to an agent failed in production${period}. ${noAgent}` : `Nothing failed in production${period}.`}
        </div>
      ) : (
        <>
          <RootCauses summary={s} />
          <p className="border-t border-line px-4 py-2.5 text-[12px] leading-relaxed text-zinc-500">
            {i.explained >= s.total
              ? `These ${plural(i.total, "root cause")} (all time) explain all ${fmtNumber(s.total)} failing production conversations linked to an agent${period}.`
              : `These ${plural(i.total, "root cause")} (all time) explain ${fmtNumber(i.explained)} of the ${fmtNumber(s.total)} failing production conversations linked to an agent${period}.`}{" "}
            {unlinked > 0 && `${noAgent} `}
            A fix is confirmed after {s.verify_min} live conversations pass the check that failed.
            {s.back > 0 && <span className="font-medium text-red-700"> {s.back} came back after a release.</span>}
          </p>
        </>
      )}
    </Card>
  );
}

/**
 * Recorded production calls in the Overview's window. `conversations`: every production conversation in the window
 * (the Overview's total), so an empty card can say none of them has a recording instead of "no voice conversation";
 * undefined while that total is loading or could not be loaded, when the card says only what it knows itself (CR-2).
 * The Overview leaves the card out when the project has never had a recorded call.
 */
export function VoiceBand({ days, conversations }: { days: number; conversations?: number }) {
  const q = useQuery({ queryKey: ["overview", "voice", { days }], queryFn: () => get<VoiceOverview>("/overview/voice", { days }) });
  const v = q.data;
  const testCall = v?.voice_agent ? `/agents/${v.voice_agent.id}?tab=calls` : null;
  return (
    <Card
      title="Voice calls"
      subtitle={`Recorded production calls, last ${days} days. UAT calls left out.`}
      pad={false}
      actions={
        testCall && (
          <LinkButton to={testCall} variant="secondary" size="sm" icon={PhoneCall}>
            Place a test call
          </LinkButton>
        )
      }
    >
      {!v ? (
        <div className="px-4 py-5 text-[12.5px] text-zinc-500">{q.isError ? "Voice calls could not be loaded." : "Loading…"}</div>
      ) : v.calls === 0 ? (
        <div className="px-4 py-5 text-[12.5px] text-zinc-500">
          {conversations === undefined
            ? `No recorded call in the last ${days} days.`
            : conversations
              ? `None of the ${conversations === 1 ? "1 conversation" : `${fmtNumber(conversations)} conversations`} in the last ${days} days has a recording.`
              : `No conversation in the last ${days} days.`}
          {testCall && (
            <>
              {" "}
              <Link to={testCall} className="font-medium text-link hover:underline">
                Place a test call
              </Link>{" "}
              to {v.voice_agent?.name}.
            </>
          )}
        </div>
      ) : (
        <>
          <div className="stat-bar grid grid-cols-3 rounded-none border-0 border-b shadow-none">
            {[
              { label: "Voice conversations", value: fmtNumber(v.calls), caption: v.passed || v.failed || v.incomplete ? `${v.passed} passed · ${v.failed} failed${v.incomplete ? ` · ${v.incomplete} incomplete` : ""}` : "not scored yet" },
              { label: "Average response", value: seconds(v.latency.avg_ms), caption: `over ${plural(v.latency.turns, "agent turn")}` },
              { label: "p95 response", value: seconds(v.latency.p95_ms), caption: "1 in 20 turns is slower" },
            ].map((it) => (
              <div key={it.label} className="min-w-0 px-4 py-3.5">
                <div className="kicker truncate">{it.label}</div>
                <div className="font-display mt-2 truncate text-[22px] font-semibold leading-none tracking-[-0.03em] text-ink">{it.value}</div>
                <div className="mt-1.5 truncate text-[12px] text-zinc-500">{it.caption}</div>
              </div>
            ))}
          </div>
          <ul>
            {v.recent.map((c) => (
              <li key={c.id} className="flex items-center gap-3 border-b border-zinc-100 px-4 py-2.5 last:border-b-0">
                <span className="min-w-0 flex-1">
                  <span className="block truncate text-[13px] font-medium text-ink">{c.agent_name || "Unknown agent"}</span>
                  <span className="block truncate text-[12px] text-zinc-500">
                    {fmtRelative(c.at)} · {fmtDuration(c.duration_s)}
                  </span>
                </span>
                <VerdictPill success={c.success} unscored={c.unscored} />
                <Link to={`/calls/${c.id}`} className={cx(linkCls, "inline-flex shrink-0 items-center gap-1")}>
                  {c.recording_missing ? (
                    "View"
                  ) : (
                    <>
                      <Play className="h-3 w-3" />
                      Listen
                    </>
                  )}
                </Link>
              </li>
            ))}
          </ul>
        </>
      )}
    </Card>
  );
}
