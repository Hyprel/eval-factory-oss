// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { ChevronRight, X } from "lucide-react";
import { type ReactNode, memo, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { type QuoteMark, SPEAKER_LABEL, interruptions, isTimed, speakerOf, startOf, toolFailed, toolRuns, turnNumbers } from "../lib/callTurns";
import { fmtReply, mmss, pretty } from "../lib/format";
import type { TranscriptEntry } from "../lib/types";
import { cx } from "./ui";

/** A turn's words with the quotes of failed results marked: red where an agent said it, grey where anyone else did. */
function Words({ text, marks }: { text: string; marks: QuoteMark[] }) {
  const edges = [...new Set(marks.flatMap((m) => [m.start, m.end]))].sort((a, b) => a - b);
  const parts: ReactNode[] = [];
  let at = 0;
  const push = (to: number) => {
    if (to <= at) return;
    const inside = marks.filter((m) => m.start <= at && m.end >= to);
    const slice = text.slice(at, to);
    if (inside.length === 0) parts.push(slice);
    else {
      const failed = inside.some((m) => m.state === "failed");
      parts.push(
        <mark key={at} data-testid="turn-quote" data-quote={failed ? "failed" : "neutral"} className={cx("rounded-[2px] text-ink", failed ? "bg-red-100 underline decoration-red-500 decoration-2 underline-offset-[3px]" : "bg-zinc-200")}>
          {slice}
        </mark>,
      );
    }
    at = to;
  };
  for (const e of edges) push(e);
  push(text.length);
  return <>{parts}</>;
}

const hasData = (e: TranscriptEntry) => e.data !== undefined && e.data !== null && Object.keys(e.data).length > 0;

/** A tool call and its result on one line; Details opens the arguments and the result as they were sent. */
function ToolRow({ call, result, resultIndex, name, failed, later, time }: { call: TranscriptEntry; result: TranscriptEntry | null; resultIndex: number | null; name: string; failed: boolean; /** The result came after someone spoke, on a line of its own. */ later: boolean; time: string | null }) {
  const [open, setOpen] = useState(false);
  const data = (call.data ?? {}) as { arguments?: unknown };
  const shown: [string, unknown][] = [
    [call.role === "tool_result" ? "Result" : "Call", "arguments" in data ? data.arguments : hasData(call) ? call.data : call.content],
    ...(result ? ([["Result", hasData(result) ? result.data : result.content]] as [string, unknown][]) : []),
  ];
  const summary = call.role === "tool_result" ? call.content : result ? result.content : "";
  return (
    <>
      <button
        type="button"
        data-testid="transcript-tool-toggle"
        aria-expanded={open}
        aria-label={`${name}${failed ? ", failed" : ""}: ${open ? "hide" : "show"} details`}
        onClick={() => setOpen(!open)}
        className={cx(
          "flex w-full min-w-0 items-center gap-2 rounded-md border bg-zinc-50 px-2.5 py-1.5 text-left text-[12px] transition-colors hover:bg-zinc-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-500",
          failed ? "border-red-300" : "border-line",
        )}
      >
        <span className="max-w-[55%] shrink-0 truncate font-mono text-ink">{name}</span>
        {failed && (
          <span className="inline-flex shrink-0 items-center gap-1 font-medium text-red-700">
            <X className="h-3 w-3" strokeWidth={2.8} aria-hidden="true" />
            failed
          </span>
        )}
        <span
          className={cx("min-w-0 flex-1 truncate", failed ? "text-red-700" : "text-zinc-500")}
          {...(resultIndex !== null && { "data-testid": "transcript-turn", "data-role": "tool_result", "data-index": resultIndex })}
        >
          {summary || (call.role !== "tool_call" || result ? "" : later ? "result further down" : "no result recorded")}
        </span>
        {time && <span className="shrink-0 font-mono text-[11.5px] text-zinc-400 max-sm:hidden">{time}</span>}
        <span className="inline-flex shrink-0 items-center text-link">
          <span className="max-sm:hidden">{open ? "Hide" : "Details"}</span>
          <ChevronRight className={cx("h-3.5 w-3.5", open && "rotate-90")} aria-hidden="true" />
        </span>
      </button>
      {open &&
        shown.map(([label, value]) => (
          <div key={label} className="mt-1 rounded-md border border-line bg-zinc-50 p-2">
            <div className="kicker mb-1">{label}</div>
            <pre className="scroll-thin max-h-72 overflow-auto whitespace-pre-wrap break-words text-[11.5px] leading-relaxed text-zinc-700">{typeof value === "string" ? value : pretty(value)}</pre>
          </div>
        ))}
    </>
  );
}

/** The conversation as compact rows in a box that scrolls on its own; playback and selections scroll only that box. */
export const Transcript = memo(function Transcript({
  entries,
  active = -1,
  playing,
  onPlayFrom,
  emptyText = "No transcript yet.",
  marks,
  onFlag,
  focus,
  replies,
  className,
}: {
  entries: TranscriptEntry[];
  /** Index of the turn being played, highlighted; -1 for none. */
  active?: number;
  playing?: boolean;
  /** When given, each turn's time is a button that plays the recording from there. */
  onPlayFrom?: (seconds: number) => void;
  emptyText?: string;
  /** The quotes of failed metrics by the turn that says them. */
  marks?: Map<number, QuoteMark[]>;
  onFlag?: (scoreId: number, index: number) => void;
  /** Entry to scroll to and highlight; a new object scrolls again even for the same index. */
  focus?: { index: number } | null;
  /** Reply time in ms by agent turn, only where it was measured. */
  replies?: Map<number, number>;
  /** Sets the box's height; `var(--room)` is what is left of the window below its top. */
  className?: string;
}) {
  const boxRef = useRef<HTMLDivElement | null>(null);
  const timed = useMemo(() => isTimed(entries), [entries]);
  const cuts = useMemo(() => interruptions(entries), [entries]);
  const runs = useMemo(() => toolRuns(entries), [entries]);
  const tools = useMemo(() => new Map(runs.flatMap((r) => [[r.index, r] as const, ...(r.result === null ? [] : [[r.result, r] as const])])), [runs]);
  // a result sits on its call's line unless someone spoke in between: then it keeps its own place
  const joined = useMemo(() => {
    const out = new Set<number>();
    for (const r of runs) {
      if (r.result !== null && entries.slice(r.index + 1, r.result).every((e) => e.role === "tool_call" || e.role === "tool_result")) out.add(r.result);
    }
    return out;
  }, [runs, entries]);
  // the one emphasised reply is the slowest of this call: a fact about the call, not a pass threshold. None when
  // several tie as shown
  const numbers = useMemo(() => turnNumbers(entries), [entries]);
  const slowest = useMemo(() => {
    const [first, second] = [...(replies ?? [])].sort((a, b) => b[1] - a[1]);
    return first && second && fmtReply(first[1]) !== fmtReply(second[1]) ? first[0] : null;
  }, [replies]);

  const reveal = (index: number, block: "third" | "nearest") => {
    const box = boxRef.current;
    const row = box?.querySelector<HTMLElement>(`[data-testid="transcript-turn"][data-index="${index}"]`);
    if (!box || !row) return;
    const at = row.getBoundingClientRect();
    const view = box.getBoundingClientRect();
    if (block === "nearest" && at.top >= view.top && at.bottom <= view.bottom) return;
    const smooth = !window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    box.scrollTo({ top: box.scrollTop + at.top - view.top - box.clientHeight / 3, behavior: smooth ? "smooth" : "auto" });
  };

  // `--room`: the height from the box's top to the bottom of the window, so a box sized by it always shows its last
  // turns, and grows as the page scrolls and brings it up
  const filled = entries.length > 0;
  useLayoutEffect(() => {
    const box = boxRef.current;
    if (!box) return;
    const fit = () => box.style.setProperty("--room", `${Math.round(window.innerHeight - box.getBoundingClientRect().top - 12)}px`);
    fit();
    window.addEventListener("scroll", fit, { passive: true });
    window.addEventListener("resize", fit);
    // what is above can change height: the waveform loads, a notice goes
    const ro = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(fit);
    ro?.observe(document.body);
    return () => {
      window.removeEventListener("scroll", fit);
      window.removeEventListener("resize", fit);
      ro?.disconnect();
    };
  }, [filled]);

  useEffect(() => {
    if (playing && active >= 0) reveal(active, "nearest");
  }, [active, playing]);

  useEffect(() => {
    if (focus) reveal(focus.index, "third");
  }, [focus]);

  if (!entries.length)
    return (
      <div data-testid="transcript-empty" className="px-4 py-10 text-center text-[13px] text-zinc-500">
        {emptyText}
      </div>
    );

  const failedOf = (i: number) => marks?.get(i)?.filter((m) => m.state === "failed") ?? [];
  const flagsOf = (i: number): ReactNode =>
    [...new Map(failedOf(i).map((m) => [m.scoreId, m])).values()].map((f) => (
      <button
        key={f.scoreId}
        type="button"
        data-testid="transcript-turn-flag"
        data-score-id={f.scoreId}
        onClick={() => onFlag?.(f.scoreId, i)}
        className="mt-1 flex max-w-full items-start gap-1.5 rounded text-left text-[12px] font-medium leading-snug text-red-700 hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-500"
      >
        <X className="mt-0.5 h-3 w-3 shrink-0" strokeWidth={2.8} aria-hidden="true" />
        <span className="min-w-0 break-words">
          <span className="sr-only">Failed: </span>
          {f.name}
        </span>
      </button>
    ));

  return (
    <div
      ref={boxRef}
      data-testid="transcript"
      role="region"
      aria-label="Transcript"
      tabIndex={0}
      className={cx("scroll-thin relative overflow-y-auto rounded-b-xl p-2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-accent-500", className)}
    >
      {entries.map((e, i) => {
        if (joined.has(i)) return null;
        const start = timed ? startOf(e) : null;
        const time = start === null ? null : mmss(start);
        const isActive = i === active;
        const tool = tools.get(i);
        const result = tool && tool.index === i && tool.result !== null && joined.has(tool.result) ? tool.result : null;
        const flagged = failedOf(i).length > 0 || (result !== null && failedOf(result).length > 0);
        const row = { "data-testid": "transcript-turn", "data-role": e.role, "data-index": i, "data-flagged": flagged ? "true" : undefined };
        if (e.role === "tool_call" || e.role === "tool_result") {
          const isFocus = focus?.index === i || (result !== null && focus?.index === result);
          return (
            <div key={i} {...row} data-focused={isFocus ? "true" : undefined} className={cx("my-0.5 rounded-lg px-2 py-1 sm:pl-[112px]", isFocus && (flagged ? "bg-red-50 ring-1 ring-inset ring-red-300" : "bg-accent-50 ring-1 ring-inset ring-accent-200"))}>
              <ToolRow
                call={e}
                result={result === null ? null : entries[result]}
                resultIndex={result}
                name={tool?.name ?? (e.content || "tool result")}
                later={tool?.index === i && tool.result !== null && result === null}
                failed={toolFailed(result === null ? e : entries[result])}
                time={time}
              />
              {flagsOf(i)}
              {result !== null && flagsOf(result)}
            </div>
          );
        }
        const isFocus = focus?.index === i;
        const speaker = speakerOf(e.role);
        const who = speaker ? SPEAKER_LABEL[speaker] : e.role;
        const mine = marks?.get(i) ?? [];
        const quote = failedOf(i).length > 0 ? "failed" : mine.length > 0 ? "neutral" : undefined;
        const reply = replies?.get(i);
        const slow = reply !== undefined && i === slowest;
        const cut = cuts.get(i);
        const agentSide = speaker === "agent" || speaker === "human_agent";
        return (
          <div key={i}>
            <div {...row} data-active={isActive ? "true" : undefined} data-focused={isFocus ? "true" : undefined} className={cx("flex px-1 py-1", agentSide ? "justify-end" : "justify-start")}>
              <div data-testid="turn" data-role={speaker ?? e.role} data-quote={quote} className="min-w-0 max-w-[90%]">
                <div className={cx("mb-0.5 flex items-baseline gap-x-2 px-1 text-[12.5px]", agentSide && "justify-end")}>
                  {time && onPlayFrom ? (
                    <button
                      type="button"
                      data-testid="transcript-turn-play"
                      aria-label={`Play from ${time}, ${who}`}
                      title={`Play from ${time}`}
                      onClick={() => onPlayFrom(start as number)}
                      className="rounded text-left font-mono text-[12px] text-link hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-500"
                    >
                      {time}
                    </button>
                  ) : (
                    <span className={cx("text-zinc-500", time ? "font-mono text-[12px]" : "tabular-nums")}>{time ?? numbers.get(i)}</span>
                  )}
                  <span className={cx("truncate text-[13px] font-semibold", speaker === "customer" ? "text-link" : "text-ink")}>{who}</span>
                  {reply !== undefined && (
                    <span
                      data-testid="transcript-turn-reply"
                      data-ms={reply}
                      data-slowest={slow ? "true" : undefined}
                      title={`The agent started ${fmtReply(reply)} after the customer stopped${slow ? ": the slowest reply of this conversation" : ""}`}
                      className={cx("whitespace-nowrap text-[12px] tabular-nums", slow ? "font-semibold text-amber-700" : "text-zinc-500")}
                    >
                      <span className="sr-only">Replied after </span>
                      {fmtReply(reply)}
                      {slow && " · slowest"}
                    </span>
                  )}
                </div>
                <div
                  className={cx(
                    "rounded-xl border px-3 py-2",
                    quote === "failed" ? "border-red-300 bg-red-50" : speaker === "customer" ? "border-accent-200 bg-accent-50" : speaker === "human_agent" ? "border-line bg-zinc-100" : "border-line bg-zinc-50",
                    isFocus && (flagged ? "ring-2 ring-inset ring-red-500" : "ring-2 ring-inset ring-accent-500"),
                    isActive && !isFocus && "ring-1 ring-inset ring-zinc-400",
                  )}
                >
                  <p data-testid="transcript-turn-text" className="whitespace-pre-wrap break-words text-[13.5px] leading-relaxed text-ink">
                    <Words text={e.content ?? ""} marks={mine} />
                  </p>
                  {flagsOf(i)}
                </div>
              </div>
            </div>
            {cut !== undefined && (
              <div data-testid="transcript-interruption" title={`The customer started ${cut.toFixed(1)} s before the agent's turn ended`} className="mx-2 my-1 flex items-center gap-2.5 text-[12px] text-amber-700">
                <span className="flex-1 border-t border-dashed border-zinc-300" />
                Customer interrupted
                <span className="flex-1 border-t border-dashed border-zinc-300" />
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
});
