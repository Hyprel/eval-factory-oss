// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// What a conversation's turns support saying about time: which turn a quote points at, reply times, interruptions.
// Sources differ: some send only when a turn starts, some send start = end, chats send nothing. Nothing here guesses.
import { parseTimestamp } from "./format";
import { type QuoteHit, findQuote, hasWords } from "./quoteSearch";
import type { Evidence, Latency, Score, TranscriptEntry } from "./types";

export const isSpoken = (e: TranscriptEntry) => e.role !== "tool_call" && e.role !== "tool_result";

/** Whether the transcript carries times at all. Untimed ones have every turn at 0 or without a time. */
export const isTimed = (entries: TranscriptEntry[]) => entries.some((e) => Number(e.start_time ?? 0) > 0 || Number(e.end_time ?? 0) > 0);

/** When an entry of a timed transcript starts, in seconds; null when its source did not say. */
export const startOf = (e: TranscriptEntry | undefined): number | null => (e?.start_time === null || e?.start_time === undefined ? null : Number(e.start_time));

/** Real start and end times: an end that equals the start is a placeholder, not a measurement. */
export const hasSpan = (e: TranscriptEntry) => e.start_time != null && e.end_time != null && Number(e.end_time) > Number(e.start_time);

/** The latest second any entry names (0 when none does). */
export const lastTime = (entries: TranscriptEntry[]) => entries.reduce((m, e) => Math.max(m, Number(e.end_time ?? e.start_time ?? 0)), 0);

/** Index of the turn being spoken at `time`, or -1. */
export function activeIndex(entries: TranscriptEntry[], time: number | null | undefined): number {
  if (time === null || time === undefined) return -1;
  let idx = -1;
  for (let i = 0; i < entries.length; i++) {
    const start = startOf(entries[i]);
    if (start === null || !isSpoken(entries[i])) continue;
    if (start <= time + 0.05) idx = i;
    else break;
  }
  return idx;
}

/** Where the judge read a quote that is not part of the conversation; null for one that is. */
export const quotedFrom = (ev: Evidence): string | null => (ev.source === "prompt" ? "Agent instructions" : ev.source?.startsWith("knowledge:") ? "Knowledge base" : null);

/** Whether the server found the quote where the judge said it is. */
export const isProven = (ev: Evidence) => ev.match === "exact" || ev.match === "normalized";

/** Text with no spaces, quotation marks or case: JSON written by the server and by the browser reads the same. */
const compact = (s: string) => s.normalize("NFKC").toLowerCase().replace(/[\s"'“”‘’`]/g, "");

/** A tool call or result as the judge reads it (backend/app/eval/record.py): "Tool call name: {arguments}". */
function toolLines(e: TranscriptEntry, name: string): string[] {
  const data = (e.data ?? {}) as { arguments?: unknown; result?: unknown };
  const content = e.content ?? "";
  const call = e.role === "tool_call";
  const label = call ? `Tool call ${name}: ` : `Tool result ${name}${toolFailed(e) ? " (failed)" : ""}: `;
  const sent = call ? data.arguments : data.result;
  const said = call && content.startsWith(`${name}(`) && content.endsWith(")") ? content.slice(name.length + 1, -1) : content;
  return [said, ...(sent == null ? [] : [typeof sent === "string" ? sent : JSON.stringify(sent)])].map((text) => compact(label + text));
}

/** The tool calls and results that hold a quote, the one nearest its step first. */
function toolHits(entries: TranscriptEntry[], ev: Evidence): QuoteHit[] {
  const quote = compact(ev.quote ?? "");
  const away = (h: QuoteHit) => Math.abs(h.turn + 1 - (ev.step_idx ?? 0));
  return toolRuns(entries)
    .flatMap((r) => [r.index, ...(r.result === null ? [] : [r.result])].filter((i) => toolLines(entries[i], r.name).some((line) => line.includes(quote))))
    .map((turn) => ({ turn, start: 0, end: 0, ranges: [] }))
    .sort((a, b) => away(a) - away(b));
}

/** Every turn whose words contain a piece of metric evidence's quote (see `findQuote`), or the tool calls and results that
 * hold one the server proved. The agent's instructions and its knowledge are nobody's words, so they are in no turn. */
export function quoteHits(entries: TranscriptEntry[], ev: Evidence): QuoteHit[] {
  if (quotedFrom(ev)) return [];
  const said = findQuote(entries, ev.quote ?? "");
  return said.length > 0 || ev.source !== "step" || !isProven(ev) || !hasWords(ev.quote) ? said : toolHits(entries, ev);
}

/** Where to take a person who picks a quote said in several turns: the one nearest its timestamp. The time only chooses
 * among turns that say it; it never marks one. Null when no turn says it. */
export function quoteAt(entries: TranscriptEntry[], ev: Evidence): QuoteHit | null {
  const hits = quoteHits(entries, ev);
  if (hits.length === 0) return null;
  const time = isTimed(entries) ? parseTimestamp(ev.timestamp) : null;
  const away = (i: number) => (time === null ? 0 : Math.abs((startOf(entries[i]) ?? Infinity) - time));
  return hits.reduce((best, h) => (away(h.turn) < away(best.turn) ? h : best));
}

/** The entry a piece of metric evidence is said in; -1 when no turn says it. */
export const evidenceTurn = (entries: TranscriptEntry[], ev: Evidence): number => quoteAt(entries, ev)?.turn ?? -1;

/** Where each piece of a result's evidence is in the transcript (-1: not found). */
export const evidenceTurns = (entries: TranscriptEntry[], score: Score) => (Array.isArray(score.evidence) ? score.evidence : []).map((ev) => evidenceTurn(entries, ev));

/** What the page says a speaker is: the API's `caller` is the customer everywhere a person reads it. */
export type Speaker = "customer" | "agent" | "human_agent";
export const speakerOf = (role: string): Speaker | null => (role === "caller" ? "customer" : role === "agent" ? "agent" : role === "human_agent" ? "human_agent" : null);
export const SPEAKER_LABEL: Record<Speaker, string> = { customer: "Customer", agent: "Agent", human_agent: "Human agent" };

/** One result's own state, from its status and verdict: the one place that says what failed and what could not be scored. */
export type ResultState = "failed" | "error" | "passed" | "info" | "not_applicable";
export function resultState(s: Pick<Score, "status" | "passed">): ResultState {
  if (s.status === "error") return "error";
  if (s.status !== "ok") return "not_applicable";
  return s.passed === false ? "failed" : s.passed === true ? "passed" : "info";
}

/** A quote of a failed result, in the turn that says it. Red when an agent said it (the failure is the agent's); neutral
 * when anyone else did (what the customer said is context, not a fault). */
export interface QuoteMark {
  scoreId: number;
  name: string;
  state: "failed" | "neutral";
  start: number;
  end: number;
}

/** The marks of every failed result's quotes by the turn that says them: every turn that holds the quote, red for an agent's,
 * neutral for anyone else's. A quote said nowhere marks nothing. */
export function quoteMarks(entries: TranscriptEntry[], scores: Score[]): Map<number, QuoteMark[]> {
  const out = new Map<number, QuoteMark[]>();
  for (const s of scores) {
    if (resultState(s) !== "failed") continue;
    for (const ev of Array.isArray(s.evidence) ? s.evidence : []) {
      for (const hit of quoteHits(entries, ev)) {
        const by = entries[hit.turn].role;
        for (const [start, end] of hit.ranges) {
          const mark: QuoteMark = { scoreId: s.id, name: s.metric_name, state: by === "agent" || by === "human_agent" ? "failed" : "neutral", start, end };
          const here = out.get(hit.turn) ?? [];
          if (!here.some((m) => m.scoreId === s.id && m.start === start && m.end === end)) out.set(hit.turn, [...here, mark]);
        }
      }
    }
  }
  return out;
}

/** Spoken turns numbered from 1, for conversations that carry no times. */
export function turnNumbers(entries: TranscriptEntry[]): Map<number, number> {
  const out = new Map<number, number>();
  entries.forEach((e, i) => isSpoken(e) && out.set(i, out.size + 1));
  return out;
}

/** Agent start minus the end of the caller turn before it, as backend/app/latency.py measures it. `strict`: an agent
 * turn without an end time has no measured start either (its `measured_latency`). */
function gaps(entries: TranscriptEntry[], strict: boolean): { index: number; caller: number; ms: number }[] {
  const out: { index: number; caller: number; ms: number }[] = [];
  let caller = -1;
  entries.forEach((e, index) => {
    if (e.role === "caller") caller = e.end_time == null ? -1 : index;
    else if (e.role === "agent" && caller >= 0) {
      const start = strict && e.end_time == null ? null : startOf(e);
      const ms = start === null ? -1 : Math.round((start - Number(entries[caller].end_time)) * 1000);
      if (ms >= 0) out.push({ index, caller, ms });
      caller = -1;
    }
  });
  return out;
}

/**
 * Reply time in ms by agent turn. The values are the server's own (`latency.turn_ms`, which its average comes from),
 * placed on turns only when measuring the transcript the same way gives the same list. A platform's own figures (Vapi)
 * name no turns and do not match, so they stay in the header. A turn also needs real start and end times on both sides.
 */
export function replyTimes(entries: TranscriptEntry[], latency: Latency): Map<number, number> {
  const sent = Array.isArray(latency.turn_ms) ? latency.turn_ms : [];
  if (sent.length === 0) return new Map();
  const found = [false, true].map((strict) => gaps(entries, strict)).find((g) => g.length === sent.length && g.every((v, i) => Math.abs(v.ms - sent[i]) <= 1));
  return new Map((found ?? []).flatMap((v, i) => (hasSpan(entries[v.index]) && hasSpan(entries[v.caller]) ? [[v.index, sent[i]] as const] : [])));
}

/** Seconds two turns must overlap to count as an interruption: transcribers' turn edges are off by a few tenths. */
const OVERLAP_S = 0.3;

/** Agent turns the caller cut into, with the overlap in seconds: the caller started before the agent's turn ended and
 * was still speaking when it did (a "mm-hm" the agent talks through is not an interruption). */
export function interruptions(entries: TranscriptEntry[]): Map<number, number> {
  const out = new Map<number, number>();
  const spoken = entries.flatMap((e, i) => (isSpoken(e) ? [i] : []));
  spoken.forEach((i, n) => {
    const agent = entries[i];
    const next = entries[spoken[n + 1]];
    if (agent.role !== "agent" || next?.role !== "caller" || !hasSpan(agent) || !hasSpan(next)) return;
    const overlap = Number(agent.end_time) - Number(next.start_time);
    if (overlap >= OVERLAP_S && Number(next.start_time) > Number(agent.start_time) && Number(next.end_time) >= Number(agent.end_time)) out.set(i, overlap);
  });
  return out;
}

/** A tool result that reports a failure. */
export function toolFailed(entry: TranscriptEntry): boolean {
  if (entry.role !== "tool_result") return false;
  const data = entry.data as { error?: unknown; is_error?: unknown; result?: unknown } | undefined;
  if (data && typeof data === "object") {
    if (data.error || data.is_error === true) return true;
    const r = data.result;
    if (r && typeof r === "object" && "error" in r && r.error) return true;
  }
  return /^\s*(error\b|\{\s*"error"\s*:\s*(?!null|false|""))/i.test(entry.content ?? "");
}

export interface ToolRun {
  /** Index of the tool_call entry, or of a result whose call is not in the transcript. */
  index: number;
  /** Index of its result, when there is one. */
  result: number | null;
  name: string;
  failed: boolean;
}

const dataOf = (e: TranscriptEntry) => (e.data ?? {}) as { id?: unknown; name?: unknown };

/** Tool calls with their results: matched by call id, else (one of them has none) by name and order. */
export function toolRuns(entries: TranscriptEntry[]): ToolRun[] {
  const runs: ToolRun[] = [];
  entries.forEach((e, index) => {
    const { id, name } = dataOf(e);
    if (e.role === "tool_call") {
      runs.push({ index, result: null, name: typeof name === "string" && name ? name : (e.content ?? "").split("(")[0].trim() || "tool call", failed: false });
    } else if (e.role === "tool_result") {
      const open = runs.filter((r) => r.result === null && entries[r.index].role === "tool_call");
      const callId = (r: ToolRun) => dataOf(entries[r.index]).id;
      const run = open.find((r) => id && callId(r) === id) ?? open.find((r) => !(id && callId(r)) && (!name || r.name === name));
      if (run) {
        run.result = index;
        run.failed = toolFailed(e);
      } else runs.push({ index, result: null, name: typeof name === "string" && name ? name : "tool result", failed: toolFailed(e) });
    }
  });
  return runs;
}
