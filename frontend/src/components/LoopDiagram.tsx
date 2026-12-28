// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useEffect, useId, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { Loader2 } from "lucide-react";
import { Link } from "react-router-dom";
import { Button } from "@/components/ui/button";
import type { IssueSummary } from "../lib/loopTypes";
import { cx } from "./ui";

/**
 * The improvement loop drawn as a loop: a closed track read clockwise, a station per step, and a return segment that
 * carries every closed issue back to the start as a permanent test. Failures go in at the top left and come out fixed
 * at the bottom; the one exit is the red "Needs a person" branch off "Tested in UAT".
 */

export type StationKey = "scored" | "flagged" | "rca" | "fix" | "uat" | "released" | "closed" | "escalated";

interface Station {
  key: StationKey;
  label: string;
  sub?: string;
  count: number;
}

const plural = (n: number, one: string, many: string) => `${n.toLocaleString("en-US")} ${n === 1 ? one : many}`;
const causes = (n: number) => plural(n, "root cause", "root causes");

/** Scored and Flagged count conversations; Root cause and every station after it count root causes (issues). */
export function stations(s: IssueSummary): Station[] {
  return [
    {
      key: "scored",
      label: "Production conversations",
      sub: `judged · last ${s.days} days`,
      count: s.scored,
    },
    {
      key: "flagged",
      label: "Flagged",
      sub: `${plural(s.flagged, "conversation", "conversations")} failing now`,
      count: s.flagged,
    },
    {
      key: "rca",
      label: "Root causes",
      sub: `from ${plural(s.analyzed ?? 0, "conversation", "conversations")}`,
      count: s.total,
    },
    // every root cause that got a fix so far, wherever it is now: the "Fix in replay" filter counts only those still there
    { key: "fix", label: "Fix drafted", sub: `${causes(s.reached.fix)} so far`, count: s.reached.fix },
    { key: "uat", label: "Passed testing", sub: causes(s.reached.uat), count: s.reached.uat },
    { key: "released", label: "Released", sub: causes(s.reached.released), count: s.reached.released },
    {
      key: "closed",
      label: "Confirmed in production",
      // confirmations only; a root cause a person marked resolved is closed without production confirming it, so it is
      // not counted here but named beside the count
      sub: s.resolved ? `${causes(s.reached.closed)} · ${s.resolved} resolved by a person` : causes(s.reached.closed),
      count: s.reached.closed,
    },
    { key: "escalated", label: "Needs a person", sub: causes(s.escalated), count: s.escalated },
  ];
}

const fmt = (n: number) => n.toLocaleString("en-US");

function useWidth<T extends HTMLElement>(): [React.RefObject<T | null>, number] {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    setWidth(el.clientWidth);
    const ro = new ResizeObserver(([entry]) => setWidth(Math.round(entry.contentRect.width)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, width];
}

function useReducedMotion(): boolean {
  const [reduced, setReduced] = useState(() => typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches);
  useEffect(() => {
    const mq = window.matchMedia?.("(prefers-reduced-motion: reduce)");
    if (!mq) return;
    const on = () => setReduced(mq.matches);
    mq.addEventListener("change", on);
    return () => mq.removeEventListener("change", on);
  }, []);
  return reduced;
}

function Headline({ s, compact }: { s: IssueSummary; compact?: boolean }) {
  // only what production confirmed: an issue a person marked resolved is closed, but is not a confirmed fix
  const confirmed = s.confirmed ?? s.closed - (s.resolved ?? 0);
  const rate = s.total ? Math.round((confirmed / s.total) * 100) : null;
  const parts: ReactNode[] = [];
  if (s.escalated)
    parts.push(
      <span key="p" className="font-medium text-red-700">
        {s.escalated} {s.escalated === 1 ? "needs" : "need"} a person
      </span>,
    );
  if (s.in_progress) parts.push(<span key="i">{s.in_progress} in progress</span>);
  if (s.resolved) parts.push(<span key="r">{s.resolved} resolved by a person</span>);
  return (
    <div className="text-center">
      <div className={cx("kicker", compact && "!text-[10px]")}>Fix rate</div>
      <div className={cx("font-display font-semibold leading-none tracking-[-0.03em] tabular-nums", compact ? "mt-1 text-[34px]" : "mt-1.5 text-[52px]", confirmed ? "text-emerald-600" : "text-ink")}>
        {rate === null ? "–" : `${rate}%`}
      </div>
      <div className={cx("text-ink", compact ? "mt-1.5 text-[12px] leading-snug" : "mt-2 text-[13.5px]")}>
        {s.total ? (
          <>
            <span className="font-semibold">
              {confirmed} of {s.total}
            </span>{" "}
            root causes confirmed in production
          </>
        ) : (
          "No root cause found yet"
        )}
      </div>
      {parts.length > 0 && (
        <div className={cx("text-zinc-500", compact ? "mt-0.5 text-[11.5px]" : "mt-1 text-[12.5px]")}>{parts.flatMap((p, i) => (i ? [<span key={`s${i}`}> · </span>, p] : [p]))}</div>
      )}
    </div>
  );
}

/**
 * What the loop counts and what it leaves out, so its numbers can be squared with the Overview's, which counts every
 * production conversation. There is no Conversations filter for "no agent" or "no completed score", so this is a count only.
 */
export function LeftOut({ s, compact }: { s: IssueSummary; compact?: boolean }) {
  const lo = s.left_out;
  const parts: string[] = [];
  if (lo?.no_agent) parts.push(`${fmt(lo.no_agent)} ${lo.no_agent === 1 ? "has" : "have"} no agent`);
  if (lo?.no_score) parts.push(`${fmt(lo.no_score)} with an agent ${lo.no_score === 1 ? "has" : "have"} no completed score yet (not scored, or the judge errored)`);
  return (
    <p className={cx("mx-auto max-w-[640px] text-center leading-relaxed text-zinc-500", compact ? "mt-1 text-[11px]" : "mt-2 text-[12px]")}>
      The loop counts production conversations linked to an agent, with a completed score.
      {parts.length > 0 && ` Left out, last ${s.days} days: ${parts.join("; ")}.`}
      {lo?.failed_no_agent ? ` ${plural(lo.failed_no_agent, "failing conversation has", "failing conversations have")} no agent, so ${lo.failed_no_agent === 1 ? "it is" : "they are"} not in the loop (the Overview counts every production conversation).` : ""}
    </p>
  );
}

interface Props {
  summary: IssueSummary;
  active?: StationKey | null;
  onSelect?: (key: StationKey) => void;
  compact?: boolean;
  /** where the "not analyzed yet" line links, when nobody here can analyze them */
  unanalyzedTo?: string;
  /** an admin's "Analyze them": opens the dialog that says what the run reads and costs */
  onAnalyze?: () => void;
  analyzing?: boolean;
}

/** The same loop as a vertical list, for very narrow panes. */
function Vertical({ summary, active, onSelect }: Props) {
  const all = stations(summary);
  const track = all.filter((s) => s.key !== "escalated");
  const person = all.find((s) => s.key === "escalated")!;
  return (
    <div>
      <div className="mb-4">
        <Headline s={summary} compact />
      </div>
      <ol className="relative ml-1 border-l-2 border-zinc-200 pl-5">
        {track.map((st) => (
          <li key={st.key} className="relative py-1.5">
            <StationDot st={st} className="absolute -left-[33px] top-1.5" />
            <StationButton st={st} active={active === st.key} onSelect={onSelect} align="left" showCount />
            {st.key === "uat" && person.count > 0 && (
              <div className="mt-1.5 pl-3">
                <StationButton st={person} active={active === "escalated"} onSelect={onSelect} align="left" showCount />
              </div>
            )}
          </li>
        ))}
      </ol>
      <p className="mt-2 pl-1 text-[12px] font-medium text-emerald-700">↺ Kept as a permanent test, back to the start</p>
    </div>
  );
}

function nodeTone(st: Station): { fill: string; text: string; ring: string } {
  if (st.count === 0)
    return {
      fill: "fill-panel",
      text: "fill-zinc-400",
      ring: "stroke-zinc-300",
    };
  if (st.key === "closed")
    return {
      fill: "fill-emerald-500",
      text: "fill-panel",
      ring: "stroke-emerald-500",
    };
  if (st.key === "escalated") return { fill: "fill-red-500", text: "fill-panel", ring: "stroke-red-500" };
  // every other station is a plain count: neutral, so blue is left to mean "in progress" and "you can click this"
  return {
    fill: "fill-zinc-600",
    text: "fill-panel",
    ring: "stroke-zinc-600",
  };
}

function StationDot({ st, className }: { st: Station; className?: string }) {
  const tone =
    st.count === 0 ? "border-zinc-300 bg-panel" : st.key === "closed" ? "border-emerald-500 bg-emerald-500" : st.key === "escalated" ? "border-red-500 bg-red-500" : "border-zinc-600 bg-zinc-600";
  return <span className={cx("block h-3 w-3 rounded-full border-2", tone, className)} />;
}

function StationButton({
  st,
  active,
  onSelect,
  align = "center",
  showCount,
}: {
  st: Station;
  active: boolean;
  onSelect?: (k: StationKey) => void;
  align?: "center" | "left" | "right";
  showCount?: boolean;
}) {
  const red = st.key === "escalated";
  // a station nothing has reached opens an empty list, so it is not a button
  const empty = st.count === 0 && !active;
  return (
    <button
      type="button"
      data-testid="loop-station"
      data-station={st.key}
      data-count={st.count}
      onClick={() => onSelect?.(st.key)}
      disabled={empty || !onSelect}
      aria-pressed={active}
      title={empty ? `Nothing at "${st.label}" yet` : `Show "${st.label}"`}
      className={cx(
        "group rounded-md px-1.5 py-0.5 leading-tight outline-none transition-colors focus-visible:ring-2 focus-visible:ring-accent-500",
        align === "center" ? "text-center" : align === "right" ? "whitespace-nowrap text-right" : "whitespace-nowrap text-left",
        active ? (red ? "bg-red-50" : "bg-accent-50") : empty ? "cursor-default" : "hover:bg-zinc-100",
      )}
    >
      <span className={cx("block text-[12.5px] font-semibold", red ? "text-red-700" : active ? "text-link" : empty ? "text-zinc-500" : "text-ink")}>
        {st.label}
        {showCount && <span className={cx("ml-1.5 tabular-nums", red ? "text-red-700" : "text-zinc-500")}>{fmt(st.count)}</span>}
      </span>
      {st.sub && <span className="block text-[11.5px] font-normal text-zinc-500">{st.sub}</span>}
    </button>
  );
}

export function LoopDiagram(props: Props) {
  const { summary, active, onSelect, compact, unanalyzedTo = "/agents", onAnalyze, analyzing } = props;
  const [ref, width] = useWidth<HTMLDivElement>();
  const reduced = useReducedMotion();
  const uid = useId().replace(/:/g, "");
  const all = stations(summary);
  const by = Object.fromEntries(all.map((s) => [s.key, s])) as Record<StationKey, Station>;

  const unanalyzed = (
    <>
      {summary.unanalyzed > 0 && (
        <p data-testid="loop-unanalyzed" data-count={summary.unanalyzed} className={cx("flex flex-wrap items-center justify-center gap-x-2 gap-y-1 text-center text-zinc-500", compact ? "mt-1 text-[11.5px]" : "mt-2 text-[12.5px]")}>
          {onAnalyze ? (
            <>
              <span>
                {fmt(summary.unanalyzed)} flagged conversation
                {summary.unanalyzed === 1 ? " has" : "s have"} not been analyzed yet
              </span>
              <Button variant="outline" size="sm" data-testid="loop-analyze" disabled={analyzing} onClick={onAnalyze}>
                {analyzing && <Loader2 className="animate-spin" />}
                {analyzing ? "Analyzing…" : "Analyze them"}
              </Button>
            </>
          ) : (
            <Link to={unanalyzedTo} className="hover:text-link hover:underline">
              {fmt(summary.unanalyzed)} flagged conversation
              {summary.unanalyzed === 1 ? " has" : "s have"} not been analyzed yet
            </Link>
          )}
        </p>
      )}
      <LeftOut s={summary} compact={compact} />
    </>
  );

  if (width > 0 && width < 470) {
    return (
      <div ref={ref}>
        <Vertical {...props} />
        {unanalyzed}
      </div>
    );
  }

  // geometry, in real pixels so text never scales
  const W = Math.max(width, 470);
  const nodeR = compact ? 15 : 19;
  const wide = W >= 900;
  // narrow: "Tested in UAT" moves onto the bottom row and "Needs a person" drops below it, so the loop gets the full width
  const narrow = W < 820;
  const R = narrow ? (compact ? 76 : 86) : compact ? 74 : wide ? 98 : 82; // radius of the track's ends; the track is 2R tall
  const reserveR = narrow ? 0 : compact ? 156 : wide ? 176 : 156; // room right of the loop for "Tested in UAT" and "Needs a person"
  const labelTop = compact ? 44 : 50; // label space above the top row
  const labelBottom = compact ? 40 : 56;
  const x0 = compact ? 10 : 18;
  const xL = x0 + R; // the straight part runs from xL to xR
  const xR = W - reserveR - R - (narrow ? x0 : 0);
  const xApex = xR + R;
  const T = labelTop + nodeR;
  const B = T + 2 * R;
  const midY = (T + B) / 2;
  const span = xR - xL;
  // top row: four stations, the first just after the arrow that closes the loop
  const topX = [0, 1, 2, 3].map((i) => xL + nodeR + 14 + ((span - nodeR - 14 - 6) * i) / 3);
  // bottom row, read right to left: (UAT,) released, confirmed; the return segment runs on to the left
  const uatX = topX[3];
  const relX = narrow ? topX[2] : topX[2] + (topX[3] - topX[2]) * 0.35;
  const conX = narrow ? topX[1] : topX[1] + (topX[2] - topX[1]) * 0.2;
  // the red exit: from UAT, down and out to the right
  const personX = narrow ? xApex - 6 : xApex + (compact ? 26 : 34);
  const personY = narrow ? B + nodeR + 46 : B + (compact ? 6 : 4);
  const H = narrow && summary.escalated > 0 ? personY + nodeR + 8 : B + nodeR + labelBottom;

  const pos: Record<StationKey, [number, number]> = {
    scored: [topX[0], T],
    flagged: [topX[1], T],
    rca: [topX[2], T],
    fix: [topX[3], T],
    uat: narrow ? [uatX, B] : [xApex, midY],
    released: [relX, B],
    closed: [conX, B],
    escalated: [personX, personY],
  };

  const track = `M ${xL} ${T} H ${xR} A ${R} ${R} 0 0 1 ${xR} ${B} H ${xL} A ${R} ${R} 0 0 1 ${xL} ${T} Z`;
  const back = `M ${conX} ${B} H ${xL} A ${R} ${R} 0 0 1 ${xL} ${T} H ${topX[0] - nodeR - 3}`;
  const branch = narrow
    ? `M ${uatX + nodeR * 0.87} ${B + nodeR * 0.5} C ${uatX + nodeR + 30} ${B + 30}, ${personX} ${personY - 40}, ${personX} ${personY - nodeR + 2}`
    : `M ${xApex + nodeR * 0.5} ${midY + nodeR * 0.87} C ${xApex + 6} ${midY + R * 0.55}, ${personX} ${personY - R * 0.55}, ${personX} ${personY - nodeR}`;

  // where each station sits along the track, as a fraction of its length, so the travelling dots change colour there
  const L = 2 * span + 2 * Math.PI * R;
  const along = (x: number, top: boolean) => (top ? x - xL : span + Math.PI * R + (xR - x)) / L;
  const tFlag = along(topX[1], true);
  const tFix = along(topX[3], true);
  const tDone = along(conX, false);
  const keyTimes = `0;${tFlag.toFixed(4)};${tFix.toFixed(4)};${tDone.toFixed(4)};1`;
  // one circle per colour, shown in turn: grey until flagged, red until a fix is drafted, blue until confirmed, then green
  const DOT_FILLS = ["fill-zinc-400", "fill-red-500", "fill-accent-500", "fill-emerald-500"];
  const shown = (k: number) => [0, 1, 2, 3, 4].map((i) => (i === k || (k === 3 && i === 4) ? 1 : 0)).join(";");
  const DUR = 26;
  const DOTS = 4;

  // label boxes, in px; top labels sit above their node, bottom ones below
  const labelW = Math.min(170, Math.max(96, topX[1] - topX[0] - 8));
  const box = (key: StationKey): React.CSSProperties => {
    const [x, y] = pos[key];
    if (key === "uat" && !narrow) return { left: x + nodeR + 6, top: y - 20, width: reserveR - nodeR - 10 };
    if (key === "escalated" && narrow) return { right: W - (x - nodeR - 4), top: y - 12, width: 160 };
    if (key === "escalated") return { left: x + nodeR + 4, top: y - 14, width: W - (x + nodeR + 4) };
    if (y === T)
      return {
        left: x - labelW / 2,
        bottom: H - (y - nodeR - 4),
        width: labelW,
      };
    return { left: x - labelW / 2, top: y + nodeR + 4, width: labelW };
  };

  const node = (key: StationKey) => {
    const st = by[key];
    const [x, y] = pos[key];
    const tone = nodeTone(st);
    const r = key === "escalated" ? nodeR - 2 : nodeR;
    const selected = active === key;
    const text = st.count >= 10000 ? `${Math.round(st.count / 1000)}k` : fmt(st.count);
    return (
      <g key={key} onClick={st.count > 0 || selected ? () => onSelect?.(key) : undefined} className={onSelect && (st.count > 0 || selected) ? "cursor-pointer" : undefined} aria-hidden>
        {selected && (
          <circle cx={x} cy={y} r={r + 5} className={cx("fill-none", key === "escalated" ? "stroke-red-500" : key === "closed" ? "stroke-emerald-500" : "stroke-accent-500")} strokeWidth={2} />
        )}
        <circle cx={x} cy={y} r={r} className={cx(tone.fill, tone.ring)} strokeWidth={2} />
        <text
          x={x}
          y={y}
          dy="0.35em"
          textAnchor="middle"
          className={cx(tone.text, "font-semibold tabular-nums")}
          style={{
            fontSize: text.length > 3 ? (compact ? 9.5 : 11) : compact ? 12 : 14,
            fontFamily: "var(--font-sans)",
          }}
        >
          {text}
        </text>
      </g>
    );
  };

  const order: StationKey[] = ["scored", "flagged", "rca", "fix", "uat", "released", "closed"];
  if (summary.escalated > 0 || active === "escalated") order.push("escalated");
  const headW = Math.min(span - 40, compact ? 300 : 380);

  return (
    <div ref={ref}>
      <div className="relative" style={{ height: H }}>
        {width > 0 && (
          <>
            <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} className="absolute inset-0 overflow-visible" role="img" aria-label="The improvement loop">
              <defs>
                <marker id={`${uid}-arrow`} viewBox="0 0 10 10" refX="7" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
                  <path d="M 0 0 L 10 5 L 0 10 z" className="fill-emerald-500" />
                </marker>
                <path id={`${uid}-track`} d={track} />
              </defs>
              <path d={track} className="fill-none stroke-zinc-200" strokeWidth={compact ? 2 : 2.5} />
              <path d={back} className="fill-none stroke-emerald-500" strokeWidth={compact ? 2 : 2.5} strokeDasharray="0" markerEnd={`url(#${uid}-arrow)`} opacity={0.85} />
              {summary.escalated > 0 && <path d={branch} className="fill-none stroke-red-500" strokeWidth={2} strokeDasharray="4 4" />}
              {!reduced &&
                Array.from({ length: DOTS }, (_, i) => (
                  <g key={i} aria-hidden>
                    <animateMotion dur={`${DUR}s`} repeatCount="indefinite" begin={`-${((DUR / DOTS) * i).toFixed(2)}s`} calcMode="paced">
                      <mpath href={`#${uid}-track`} />
                    </animateMotion>
                    {DOT_FILLS.map((fill, k) => (
                      <circle key={k} r={compact ? 3 : 3.5} className={fill} opacity={k === 0 ? 1 : 0}>
                        <animate attributeName="opacity" dur={`${DUR}s`} repeatCount="indefinite" begin={`-${((DUR / DOTS) * i).toFixed(2)}s`} calcMode="discrete" keyTimes={keyTimes} values={shown(k)} />
                      </circle>
                    ))}
                  </g>
                ))}
              {order.map(node)}
            </svg>

            {/* labels and buttons, in HTML so they take the app's type and theme */}
            {order.map((key) => {
              const st = by[key];
              const style = box(key);
              const align = key === "escalated" && narrow ? "right" : (key === "uat" && !narrow) || key === "escalated" ? "left" : "center";
              return (
                <div key={key} className={cx("absolute flex", align === "left" ? "justify-start" : align === "right" ? "justify-end" : "justify-center", style.bottom !== undefined && "items-end")} style={style}>
                  <StationButton st={key === "uat" || key === "escalated" ? { ...st, sub: undefined } : st} active={active === key} onSelect={onSelect} align={align} />
                </div>
              );
            })}

            <div
              className="pointer-events-none absolute text-[11.5px] font-medium text-emerald-700"
              style={{
                left: x0 + R * 0.25,
                top: B + 7,
                width: Math.max(90, conX - nodeR - 8 - (x0 + R * 0.25)),
              }}
            >
              <span className="block leading-tight">kept as a permanent test</span>
            </div>
            {summary.reopened > 0 && (
              <div className="absolute" style={{ left: x0 - 4, top: midY - 11 }}>
                <span className="inline-flex h-[22px] items-center gap-1 rounded-full bg-amber-50 px-2 text-[11.5px] font-medium text-amber-800 ring-1 ring-inset ring-amber-200">
                  ↺ {summary.reopened} came back
                </span>
              </div>
            )}

            <div
              className="absolute flex items-center justify-center"
              style={{
                left: (xL + xR) / 2 - headW / 2,
                width: headW,
                top: T + nodeR + 4,
                height: B - T - 2 * nodeR - 8,
              }}
            >
              <Headline s={summary} compact={compact} />
            </div>
          </>
        )}
      </div>
      {unanalyzed}
    </div>
  );
}
