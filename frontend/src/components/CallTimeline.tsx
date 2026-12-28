// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { Wrench, X } from "lucide-react";
import { type KeyboardEvent as ReactKeyboardEvent, type MouseEvent as ReactMouseEvent, type RefObject, memo, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { hasSpan, isTimed, startOf, toolRuns } from "../lib/callTurns";
import { mmss } from "../lib/format";
import type { TranscriptEntry } from "../lib/types";
import { type DataAttrs, cx } from "./ui";

/** A failed metric placed at the turn its evidence is in. */
export interface FailureMark {
  scoreId: number;
  name: string;
  /** Index of the turn. */
  turn: number;
}

/** Seconds between time-axis labels: at most `max` gaps, so labels never crowd a narrow track. */
function tickStep(total: number, max: number): number {
  for (const s of [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800]) if (total / s <= max) return s;
  return 3600;
}

/** About one "mm:ss" label per this many pixels of track. */
const TICK_PX = 64;

/** The element's width in pixels, kept up to date as it resizes (0 before it is measured). */
function useWidth(ref: RefObject<HTMLElement | null>): number {
  const [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    setWidth(el.clientWidth);
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width));
    ro.observe(el);
    return () => ro.disconnect();
  }, [ref]);
  return width;
}

interface Mark {
  key: string;
  /** Seconds from the start. */
  at: number;
  label: string;
  /** What it is, for the tooltip and screen readers. */
  title: string;
  bad: boolean;
  on: boolean;
  pick: () => void;
  attrs: DataAttrs;
}

const ROW_PX = 26;
const GAP_PX = 4;
/** Longest label, then the length tried when those do not fit. */
const LABEL_PX = [168, 104];
/** Shorter than this, a label ends at its position instead of being cut at the right edge. */
const LABEL_MIN_PX = 90;
const COUNT_PX = 50;

type Placed = { marks: Mark[]; left: number; width: number; row: number; /** The label ends at its position instead of starting there. */ flip: boolean };

/** Labels in up to `maxRows` rows, each starting (or, at the right edge, ending) at its own position; null when they
 * do not fit. */
function placeLabels(sorted: Mark[], x: (m: Mark) => number, track: number, maxRows: number, longest: number): Placed[] | null {
  const rows: [number, number][][] = Array.from({ length: maxRows }, () => []);
  const out: Placed[] = [];
  for (const m of sorted) {
    const wanted = Math.min(m.label.length * 6.6 + (m.bad ? 32 : 18), longest, track);
    const room = track - x(m);
    const flip = room < Math.min(wanted, LABEL_MIN_PX);
    const width = flip ? wanted : Math.min(wanted, room);
    const left = flip ? Math.max(0, x(m) - width) : x(m);
    const row = rows.findIndex((r) => r.every(([a, b]) => left + width + GAP_PX <= a || left >= b + GAP_PX));
    if (row < 0) return null;
    rows[row].push([left, left + width]);
    out.push({ marks: [m], left, width, row, flip });
  }
  return out;
}

/** Labels when they fit, else one row of counts: marks closer than a count's width share one. */
function place(marks: Mark[], total: number, track: number, maxRows: number): { counted: boolean; placed: Placed[] } {
  const sorted = [...marks].sort((a, b) => a.at - b.at);
  const x = (m: Mark) => Math.min(m.at / total, 1) * track;
  for (const longest of LABEL_PX) {
    const placed = placeLabels(sorted, x, track, maxRows, longest);
    if (placed) return { counted: false, placed };
  }
  const groups: Placed[] = [];
  for (const m of sorted) {
    const last = groups[groups.length - 1];
    const left = Math.max(0, Math.min(x(m), track - COUNT_PX));
    if (last && left - last.left < COUNT_PX + GAP_PX) last.marks.push(m);
    else groups.push({ marks: [m], left, width: COUNT_PX, row: 0, flip: x(m) > left });
  }
  return { counted: true, placed: groups };
}

/** A row of labelled buttons at their times; ones that crowd become a count that steps through them. */
const MarkRow = memo(function MarkRow({ marks, total, track, maxRows, side, testId }: { marks: Mark[]; total: number; track: number; maxRows: number; /** Which side the lanes are on. */ side: "above" | "below"; testId: string }) {
  const { counted, placed } = useMemo(() => place(track > 0 ? marks : [], total, track, maxRows), [marks, total, track, maxRows]);
  const rows = placed.reduce((m, p) => Math.max(m, p.row + 1), 1);
  return (
    <div className="relative" style={{ height: rows * ROW_PX }}>
      {placed.map(({ marks: group, left, width, row, flip }) => {
        const current = group.findIndex((m) => m.on);
        const bad = group.some((m) => m.bad);
        const next = group[(current + 1) % group.length];
        const shown = group[Math.max(current, 0)];
        const title = group.length === 1 ? shown.title : `${group.length} here: ${group.map((m) => m.title).join("; ")}. Press again for the next one.`;
        const Icon = bad ? X : Wrench;
        return (
          <Button
            key={shown.key}
            variant="ghost"
            data-testid={testId}
            data-count={group.length}
            {...shown.attrs}
            aria-pressed={current >= 0}
            aria-label={title}
            title={title}
            onClick={next.pick}
            className={cx(
              "absolute h-6 justify-start gap-1 rounded-md border px-1.5 text-[12px] leading-none focus-visible:z-10 focus-visible:ring-accent-500 [&_svg]:size-3",
              side === "above" ? (flip ? "rounded-br-none" : "rounded-bl-none") : flip ? "rounded-tr-none" : "rounded-tl-none",
              bad
                ? current >= 0
                  ? "border-red-600 bg-red-600 text-canvas hover:bg-red-600 hover:text-canvas"
                  : "border-red-300 bg-red-50 text-red-700 hover:bg-red-100 hover:text-red-700"
                : current >= 0
                  ? "border-accent-500 bg-accent-100 text-ink hover:bg-accent-100 hover:text-ink"
                  : "border-zinc-300 bg-panel text-zinc-600 hover:bg-zinc-100 hover:text-ink",
            )}
            // rows count away from the lanes, so the first one touches them
            style={{ left, width, [side === "above" ? "bottom" : "top"]: row * ROW_PX + 1 }}
          >
            {(bad || counted) && <Icon className="h-3 w-3 shrink-0" strokeWidth={2.6} aria-hidden="true" />}
            <span className="min-w-0 truncate">{counted ? (current >= 0 && group.length > 1 ? `${current + 1}/${group.length}` : group.length) : shown.label}</span>
          </Button>
        );
      })}
    </div>
  );
});

type Tone = "caller" | "agent";

type Turn = { entry: TranscriptEntry; index: number };

function Lane({ label, turns, total, tone, failing }: { label: string; turns: Turn[]; total: number; tone: Tone; failing: Set<number> }) {
  return (
    <div className="relative h-[18px] overflow-hidden rounded bg-zinc-100" data-testid="waveform-lane" data-lane={tone} data-turns={turns.length} aria-label={label}>
      {turns.map(({ entry, index }) => {
        const start = startOf(entry) as number;
        const end = hasSpan(entry) ? Number(entry.end_time) : start;
        return (
          <div
            key={index}
            title={`[${mmss(start)}] ${entry.content}`}
            className={cx("absolute inset-y-0 min-w-[2px] rounded-[3px]", failing.has(index) ? "bg-red-500" : tone === "caller" ? "bg-accent-500" : "bg-zinc-500")}
            style={{ left: `${Math.min((start / total) * 100, 100)}%`, width: `${Math.max(0, ((Math.min(end, total) - start) / total) * 100)}%` }}
          />
        );
      })}
    </div>
  );
}

const LABEL = "flex w-16 shrink-0 items-center text-[12px] text-zinc-500";

/**
 * The conversation on one time axis: failures, who spoke when (the transcript's turns), tool calls and the playhead. Only
 * what has a real time is drawn. With a recording the track is a seek slider; without one a click only shows the turn. The lanes' turns are not tab stops: hundreds of them would
 * bury the page's other controls, and each is reachable by its time in the transcript.
 */
export const CallTimeline = memo(function CallTimeline({
  entries,
  total,
  time = 0,
  seek,
  failures,
  selected,
  onFailure,
  onTurn,
  compact = false,
}: {
  /** One thin bar: who spoke when, the failures and the playhead, without lanes, labels, tools or a time axis. */
  compact?: boolean;
  entries: TranscriptEntry[];
  /** Length of the axis in seconds. */
  total: number;
  /** Playback position. */
  time?: number;
  /** Moves the playhead; absent when there is nothing to play. */
  seek?: (seconds: number) => void;
  failures: FailureMark[];
  /** The marked failure and turn. */
  selected: { scoreId: number | null; turn: number } | null;
  onFailure: (scoreId: number, turn: number) => void;
  onTurn: (index: number) => void;
}) {
  const boxRef = useRef<HTMLDivElement | null>(null);
  const trackRef = useRef<HTMLDivElement | null>(null);
  const track = useWidth(trackRef);
  const timed = useMemo(() => isTimed(entries), [entries]);
  const turns = useMemo(() => (timed ? entries.flatMap((entry, index) => (startOf(entry) === null ? [] : [{ entry, index }])) : []), [entries, timed]);
  const agent = useMemo(() => turns.filter((t) => t.entry.role === "agent"), [turns]);
  const caller = useMemo(() => turns.filter((t) => t.entry.role === "caller"), [turns]);
  const failing = useMemo(() => new Set(failures.map((f) => f.turn)), [failures]);
  const failureMarks = useMemo<Mark[]>(
    () =>
      failures.flatMap((f) => {
        const at = timed ? startOf(entries[f.turn]) : null;
        if (at === null) return [];
        return [
          {
            key: `${f.scoreId}-${f.turn}`,
            at,
            label: f.name,
            title: `${f.name}, failed at ${mmss(at)}`,
            bad: true,
            on: selected?.scoreId === f.scoreId && selected.turn === f.turn,
            pick: () => onFailure(f.scoreId, f.turn),
            attrs: { "data-score-id": f.scoreId, "data-index": f.turn },
          },
        ];
      }),
    [failures, entries, timed, selected, onFailure],
  );
  const toolMarks = useMemo<Mark[]>(
    () =>
      (timed ? toolRuns(entries) : []).flatMap((r) => {
        const at = startOf(entries[r.index]);
        if (at === null) return [];
        return [
          {
            key: `t${r.index}`,
            at,
            label: r.failed ? `${r.name} failed` : r.name,
            title: `Tool ${r.name}${r.failed ? " failed" : ""} at ${mmss(at)}`,
            bad: r.failed,
            on: selected?.turn === r.index && selected.scoreId === null,
            pick: () => onTurn(r.index),
            attrs: { "data-failed": r.failed ? "true" : "false", "data-index": r.index },
          },
        ];
      }),
    [entries, timed, selected, onTurn],
  );

  const spans = useMemo(() => turns.filter((t) => t.entry.role === "agent" || t.entry.role === "caller"), [turns]);
  const lanes: { label: string; tone: Tone; turns: Turn[] }[] = [
    { label: "Agent", tone: "agent", turns: agent },
    { label: "Customer", tone: "caller", turns: caller },
  ];

  // on a narrow page the track is wider than its box: bring the marked turn into the box (the page itself stays put)
  useEffect(() => {
    const box = boxRef.current;
    const at = timed && selected && selected.turn >= 0 ? startOf(entries[selected.turn]) : null;
    if (!box || at === null || box.scrollWidth <= box.clientWidth) return;
    const x = box.scrollWidth - track + (at / total) * track;
    if (x < box.scrollLeft + 80 || x > box.scrollLeft + box.clientWidth - 40) box.scrollTo({ left: x - box.clientWidth / 2 });
  }, [selected, entries, timed, total, track]);

  const step = tickStep(total, track > 0 ? Math.max(1, Math.floor(track / TICK_PX)) : 10);
  const ticks = Array.from({ length: Math.floor(total / step) + 1 }, (_, i) => i * step);

  // the track is a slider: arrows move 5 s, Page Up/Down 30 s, Home/End to the ends
  const seekByKey = (e: ReactKeyboardEvent) => {
    if (!seek) return;
    const moves: Record<string, number> = { ArrowLeft: -5, ArrowDown: -5, ArrowRight: 5, ArrowUp: 5, PageDown: -30, PageUp: 30 };
    let to: number;
    if (e.key === "Home") to = 0;
    else if (e.key === "End") to = total;
    else if (e.key in moves) to = time + moves[e.key];
    else return;
    e.preventDefault();
    seek(Math.max(0, Math.min(total, to)));
  };
  const secondsAt = (clientX: number) => {
    const rect = trackRef.current?.getBoundingClientRect();
    return rect && rect.width > 0 ? Math.min(1, Math.max(0, (clientX - rect.left) / rect.width)) * total : 0;
  };
  const press = (e: ReactMouseEvent) => {
    if (e.button !== 0) return;
    seek?.(secondsAt(e.clientX));
    const move = (ev: MouseEvent) => seek?.(secondsAt(ev.clientX));
    const up = (ev: MouseEvent) => {
      window.removeEventListener("mousemove", move);
      window.removeEventListener("mouseup", up);
      // the turn under the pointer; in a pause, the one before it
      const at = secondsAt(ev.clientX);
      const hit = spans.filter(({ entry }) => (startOf(entry) as number) <= at + 0.05).pop();
      if (hit) onTurn(hit.index);
    };
    window.addEventListener("mousemove", move);
    window.addEventListener("mouseup", up);
  };

  if (compact) {
    return (
      <div className="relative min-w-0 pt-1.5" data-testid="call-timeline" data-compact="true">
        <div
          ref={trackRef}
          data-testid="waveform"
          {...(seek
            ? {
                role: "slider",
                tabIndex: 0,
                "aria-label": "Seek in the recording",
                "aria-valuemin": 0,
                "aria-valuemax": Math.round(total),
                "aria-valuenow": Math.round(Math.min(time, total)),
                "aria-valuetext": `${mmss(time)} of ${mmss(total)}`,
              }
            : { role: "img", "aria-label": "When the agent and the customer spoke" })}
          className="relative h-2.5 min-w-0 cursor-pointer select-none rounded-full bg-zinc-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-600"
          onKeyDown={seekByKey}
          onMouseDown={press}
        >
          {spans.map(({ entry, index }) => {
            const start = startOf(entry) as number;
            const end = hasSpan(entry) ? Number(entry.end_time) : start;
            return (
              <div
                key={index}
                title={`[${mmss(start)}] ${entry.content}`}
                className={cx("absolute inset-y-0 min-w-[2px] rounded-[3px]", entry.role === "caller" ? "bg-accent-500" : "bg-zinc-500")}
                style={{ left: `${Math.min((start / total) * 100, 100)}%`, width: `${Math.max(0, ((Math.min(end, total) - start) / total) * 100)}%` }}
              />
            );
          })}
          {seek && <div className="pointer-events-none absolute -inset-y-1 !mt-0 w-0.5 -translate-x-1/2 rounded bg-ink" style={{ left: `${Math.min((time / total) * 100, 100)}%` }} />}
        </div>
        {failureMarks.map((m) => (
          <Button
            key={m.key}
            variant="ghost"
            data-testid="timeline-failure"
            data-count={1}
            {...m.attrs}
            aria-pressed={m.on}
            aria-label={m.title}
            title={m.title}
            onClick={m.pick}
            className={cx("absolute top-0 h-[18px] w-2 min-w-0 -translate-x-1/2 rounded-sm p-0 focus-visible:z-10 focus-visible:ring-accent-500", m.on ? "bg-red-700 hover:bg-red-700" : "bg-red-500 hover:bg-red-600")}
            style={{ left: `${Math.min((m.at / total) * 100, 100)}%` }}
          />
        ))}
      </div>
    );
  }

  return (
    // a phone scrolls the timeline sideways inside its card
    <div ref={boxRef} className="scroll-thin min-w-0 overflow-x-auto overflow-y-hidden p-0.5 max-sm:pb-2.5" data-testid="call-timeline">
      <div className="min-w-[480px]">
        {failureMarks.length > 0 && (
          <div className="mb-0.5 flex" role="group" aria-label="Failures on the timeline">
            <span className={cx(LABEL, "!items-end pb-1")}>Failures</span>
            <div className="min-w-0 flex-1">
              <MarkRow marks={failureMarks} total={total} track={track} maxRows={3} side="above" testId="timeline-failure" />
            </div>
          </div>
        )}
        <div className="flex">
          <div className="w-16 shrink-0 space-y-1" aria-hidden="true">
            {lanes.map((l) => (
              <div key={l.label} className={cx(LABEL, "h-[18px]")}>
                {l.label}
              </div>
            ))}
          </div>
          <div
            ref={trackRef}
            data-testid="waveform"
            {...(seek
              ? {
                  role: "slider",
                  tabIndex: 0,
                  "aria-label": "Seek in the recording",
                  "aria-valuemin": 0,
                  "aria-valuemax": Math.round(total),
                  "aria-valuenow": Math.round(Math.min(time, total)),
                  "aria-valuetext": `${mmss(time)} of ${mmss(total)}`,
                }
              : { role: "img", "aria-label": "When the agent and the customer spoke" })}
            className={cx("relative min-w-0 flex-1 cursor-pointer select-none space-y-1 rounded focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-600", !seek && spans.length === 0 && "!cursor-default")}
            onKeyDown={seekByKey}
            onMouseDown={press}
          >
            {lanes.map((l) => (
              <Lane key={l.label} {...l} total={total} failing={failing} />
            ))}
            {seek && <div className="pointer-events-none absolute -inset-y-0.5 !mt-0 w-0.5 -translate-x-1/2 rounded bg-ink" style={{ left: `${Math.min((time / total) * 100, 100)}%` }} />}
          </div>
        </div>
        {toolMarks.length > 0 && (
          <div className="mt-0.5 flex" role="group" aria-label="Tool calls on the timeline">
            <span className={cx(LABEL, "!items-start pt-1")}>Tools</span>
            <div className="min-w-0 flex-1">
              <MarkRow marks={toolMarks} total={total} track={track} maxRows={2} side="below" testId="timeline-tool" />
            </div>
          </div>
        )}
        <div className="relative ml-16 mt-1 h-4" aria-hidden="true">
          {ticks.map((t) => {
            const share = t / total;
            return (
              <span key={t} className={cx("absolute text-[11.5px] tabular-nums text-zinc-400", t > 0 && (share > 0.97 ? "-translate-x-full" : "-translate-x-1/2"))} style={{ left: `${share * 100}%` }}>
                {mmss(t)}
              </span>
            );
          })}
        </div>
      </div>
    </div>
  );
});
