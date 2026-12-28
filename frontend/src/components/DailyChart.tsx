// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { type RefObject, useEffect, useId, useMemo, useRef, useState } from "react";
import { DEFAULT_TARGET, MIN_SCORED, fmtRate, tzLabel } from "../lib/evalRules";
import { fmtNumber, fmtPct } from "../lib/format";
import { areaPath, linePath, splitRuns } from "../lib/smooth";
import type { MonitorDay } from "../lib/types";

/** Target pass rate when no alert sets one (the shared rule in lib/evalRules). */
export const GOOD_RATE = DEFAULT_TARGET;
/** Fewer scored conversations than this and a rate is too noisy to judge (the shared rule in lib/evalRules). */
export const MIN_N = MIN_SCORED;

export function useWidth<T extends HTMLElement>(): [RefObject<T | null>, number] {
  const ref = useRef<T | null>(null);
  const [width, setWidth] = useState(0);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    setWidth(el.clientWidth);
    const ro = new ResizeObserver(() => setWidth(el.clientWidth));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, width];
}

export const shortDate = (iso: string) => {
  const d = new Date(`${iso}T00:00:00`);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleDateString(undefined, { month: "short", day: "numeric" });
};

export const scoredOf = (d: MonitorDay) => d.passed + d.failed;

/**
 * Two panels on one time axis, each with its own scale:
 * volume stacked as failing / passed / not scored, and the pass rate below it.
 * Days scored on fewer than MIN_N conversations get a hollow dot. The rate is a smooth line through the measured days
 * (lib/smooth.ts): it never draws across a day with no rate, and a day alone between two gaps is a dot.
 */
export function DailyChart({ days, compact, tz, target = GOOD_RATE, minScored = MIN_N, edits }: { days: MonitorDay[]; compact?: boolean; tz?: string | null; target?: number; minScored?: number; /** Metrics edited on a day (their names), so that what they measure changed. */ edits?: Map<string, string[]> }) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  // compact: the Overview's shorter chart (about 168 px), still two panels on one axis
  const volH = compact ? 64 : 104;
  const gap = compact ? 18 : 22;
  const rateH = compact ? 52 : 84;
  const pad = { l: 40, r: 12, t: 10, b: 24 };
  const H = pad.t + volH + gap + rateH + pad.b;
  const innerW = Math.max(10, width - pad.l - pad.r);
  const n = days.length;
  const band = n ? innerW / n : innerW;
  const maxCalls = Math.max(1, ...days.map((d) => d.calls));
  const niceMax = (() => {
    const p = 10 ** Math.floor(Math.log10(maxCalls));
    const steps = [1, 2, 5, 10];
    return (steps.find((s) => s * p >= maxCalls) ?? 10) * p;
  })();
  const rateTop = pad.t + volH + gap;
  const x = (i: number) => pad.l + band * (i + 0.5);
  const yCalls = (c: number) => pad.t + volH * (1 - c / niceMax);
  const yRate = (r: number) => rateTop + rateH * (1 - r);
  const barW = Math.max(2, Math.min(26, band * 0.62));
  const axisText = { fontSize: 10.5, fill: "var(--color-zinc-400)" };
  const fillId = `rate-fill-${useId().replace(/[^a-zA-Z0-9]/g, "")}`;

  const runs = useMemo(
    () => {
      const { lines, dots } = splitRuns(days.map((d) => d.pass_rate), x, yRate);
      return { lines: lines.map(linePath), areas: lines.map((l) => areaPath(l, yRate(0))), dots: new Set(dots) };
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [days, width],
  );

  const tickEvery = Math.max(1, Math.ceil(n / Math.max(2, Math.floor(innerW / 74))));
  const h = hover !== null ? days[hover] : null;

  return (
    <div ref={ref} className="relative w-full select-none" style={{ height: H }}>
      {width > 0 && (
        <svg
          width={width}
          height={H}
          // the figures are in the table below for screen readers (A11Y-5)
          aria-hidden="true"
          onMouseLeave={() => setHover(null)}
          onMouseMove={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            const i = Math.floor((e.clientX - rect.left - pad.l) / band);
            setHover(i >= 0 && i < n ? i : null);
          }}
        >
          <text x={pad.l} y={pad.t - 2} {...axisText}>
            conversations
          </text>
          {[0, 0.5, 1].map((r) =>
            Number.isInteger(niceMax * r) ? (
              <g key={`v${r}`}>
                <line x1={pad.l} x2={width - pad.r} y1={yCalls(niceMax * r)} y2={yCalls(niceMax * r)} stroke="var(--color-line)" strokeDasharray={r === 0 ? undefined : "2 4"} />
                <text x={pad.l - 8} y={yCalls(niceMax * r) + 3} textAnchor="end" {...axisText}>
                  {fmtNumber(niceMax * r, 0)}
                </text>
              </g>
            ) : null,
          )}
          <text x={pad.l} y={rateTop - 4} {...axisText}>
            pass rate
          </text>
          {[0, 0.5, 1].map((r) => (
            <g key={`r${r}`}>
              <line x1={pad.l} x2={width - pad.r} y1={yRate(r)} y2={yRate(r)} stroke="var(--color-line)" strokeDasharray={r === 0 ? undefined : "2 4"} />
              <text x={pad.l - 8} y={yRate(r) + 3} textAnchor="end" {...axisText}>
                {Math.round(r * 100)}%
              </text>
            </g>
          ))}
          <line x1={pad.l} x2={width - pad.r} y1={yRate(target)} y2={yRate(target)} stroke="var(--color-zinc-400)" strokeDasharray="4 3" />
          {hover !== null && (
            <>
              <rect x={pad.l + band * hover} y={pad.t} width={band} height={volH} fill="var(--color-zinc-100)" />
              <rect x={pad.l + band * hover} y={rateTop} width={band} height={rateH} fill="var(--color-zinc-100)" />
            </>
          )}
          {days.map((d, i) => {
            if (d.calls === 0) return null;
            const unscored = d.calls - scoredOf(d);
            // failing red, passed a cobalt of clearly different lightness, not scored an outline: each at least 3:1
            // against the card, and a 1 px gap between segments so they never read as one bar by hue alone (A11Y-4)
            const stack = [
              { v: d.failed, fill: "var(--color-red-500)" },
              { v: d.passed, fill: "var(--color-chart-pass)" },
              { v: unscored, outline: true },
            ];
            let base = 0;
            let drawn = 0;
            return (
              <g key={d.date}>
                {stack.map((s, j) => {
                  if (s.v <= 0) return null;
                  const y0 = yCalls(base) - (drawn++ ? 1 : 0);
                  base += s.v;
                  const top = yCalls(base);
                  const h = Math.max(1, y0 - top);
                  return s.outline ? (
                    <rect key={j} x={x(i) - barW / 2 + 0.5} y={top + 0.5} width={Math.max(1, barW - 1)} height={Math.max(0.5, h - 1)} fill="var(--color-panel)" stroke="var(--color-zinc-400)" strokeWidth={1} />
                  ) : (
                    <rect key={j} x={x(i) - barW / 2} y={top} width={barW} height={h} fill={s.fill} />
                  );
                })}
              </g>
            );
          })}
          {days.map((d, i) =>
            edits?.has(d.date) ? <line key={d.date} x1={x(i)} x2={x(i)} y1={rateTop} y2={rateTop + rateH} stroke="var(--color-amber-600)" strokeWidth={1.2} data-testid="daily-edit-mark" /> : null,
          )}
          <defs>
            <linearGradient id={fillId} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0" stopColor="var(--color-bright)" stopOpacity="0.28" />
              <stop offset="1" stopColor="var(--color-bright)" stopOpacity="0.02" />
            </linearGradient>
          </defs>
          {runs.areas.length > 0 && <path data-testid="chart-rate-area" d={runs.areas.join(" ")} fill={`url(#${fillId})`} stroke="none" />}
          {runs.lines.map((d, i) => (
            <path key={i} data-testid="chart-rate-line" d={d} fill="none" stroke="var(--color-bright)" strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
          ))}
          {days.map((d, i) => {
            if (d.pass_rate === null || d.pass_rate === undefined || (n > 45 && i !== hover && !runs.dots.has(i))) return null;
            const thin = scoredOf(d) < minScored;
            return (
              <circle
                key={d.date}
                cx={x(i)}
                cy={yRate(d.pass_rate)}
                r={i === hover ? 3.6 : 2.4}
                fill={thin ? "var(--color-panel)" : "var(--color-bright)"}
                stroke={thin ? "var(--color-bright)" : "var(--color-panel)"}
                strokeWidth={1.2}
              />
            );
          })}
          {days.map((d, i) =>
            i % tickEvery === 0 ? (
              <text key={d.date} x={x(i)} y={H - 7} textAnchor="middle" {...axisText}>
                {shortDate(d.date)}
              </text>
            ) : null,
          )}
        </svg>
      )}
      {/* in a box of its own: a hidden table keeps its width and would make a phone page scroll sideways */}
      <div className="sr-only">
      <table>
        <caption>Conversations per day and their pass rate{tz ? ` (${tzLabel(tz)})` : ""}</caption>
        <thead>
          <tr>
            <th scope="col">Date</th>
            <th scope="col">Conversations</th>
            <th scope="col">Failing</th>
            <th scope="col">Pass rate</th>
          </tr>
        </thead>
        <tbody>
          {days.map((d) => (
            <tr key={d.date}>
              <th scope="row">{shortDate(d.date)}</th>
              <td>{fmtNumber(d.calls)}</td>
              <td>{fmtNumber(d.failed)}</td>
              <td>{d.pass_rate === null || d.pass_rate === undefined ? (scoredOf(d) ? "no pass rate" : "no scored conversation") : `${fmtRate(d.pass_rate)} of ${fmtNumber(scoredOf(d))} scored`}{edits?.has(d.date) ? `; edited: ${edits.get(d.date)!.join(", ")}` : ""}</td>
            </tr>
          ))}
        </tbody>
      </table>
      </div>
      {h && hover !== null && (
        <div
          className="pointer-events-none absolute top-2 z-10 w-48 rounded-md border border-line bg-raised px-2.5 py-2 text-[12px] shadow-xl"
          style={{ left: Math.min(Math.max(pad.l, x(hover) + 12), Math.max(pad.l, width - 204)) }}
        >
          <div className="kicker mb-1">
            {shortDate(h.date)}
            {tz ? ` · ${tzLabel(tz)}` : ""}
          </div>
          {[
            ["Conversations", h.calls],
            ["Failing", h.failed],
            ["Passed", h.passed],
            ["Not scored", h.calls - scoredOf(h)],
          ].map(([k, v]) => (
            <div key={k} className="flex justify-between gap-3">
              <span className="text-zinc-500">{k}</span>
              <span className="num text-ink">{fmtNumber(Number(v))}</span>
            </div>
          ))}
          <div className="mt-1 flex justify-between gap-3 border-t border-line pt-1">
            <span className="text-zinc-500">Pass rate</span>
            <span className="num text-ink">
              {fmtRate(h.pass_rate)} <span className="text-zinc-400">of {scoredOf(h)}</span>
            </span>
          </div>
          {edits?.has(h.date) && <div className="mt-1 text-zinc-700">Edited: {edits.get(h.date)!.join(", ")}</div>}
        </div>
      )}
    </div>
  );
}

/** What the colours and marks of the daily chart mean; goes in the card's header. */
export function DailyLegend({ target = GOOD_RATE, minScored = MIN_N, edits }: { target?: number; minScored?: number; edits?: boolean } = {}) {
  // wraps inside the card header instead of widening the page at 375 px
  return (
    <span className="flex min-w-0 max-w-full flex-wrap items-center gap-x-3 gap-y-1 text-[11.5px] font-medium text-zinc-400">
      <span className="inline-flex items-center gap-1.5">
        <span className="h-2 w-2 bg-red-500" /> failing
      </span>
      <span className="inline-flex items-center gap-1.5">
        <span className="h-2 w-2 bg-chart-pass" /> passed
      </span>
      <span className="inline-flex items-center gap-1.5">
        <span className="h-2 w-2 border border-zinc-400 bg-panel" /> not scored
      </span>
      <span className="inline-flex items-center gap-1.5">
        <span className="h-0 w-3 border-t border-dashed border-zinc-400" /> {fmtPct(target)} target
      </span>
      <span className="inline-flex items-center gap-1.5">
        <span className="h-2 w-2 rounded-full border border-bright" /> under {minScored} scored
      </span>
      {edits && (
        <span className="inline-flex items-center gap-1.5">
          <span className="h-3 w-0 border-l border-amber-600" /> metric edited
        </span>
      )}
    </span>
  );
}
