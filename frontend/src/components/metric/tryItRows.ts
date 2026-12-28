// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// Try it's own small row, fed by both answers: today's preview (one side) and the comparison (saved and draft).
import { fmtValue, plural } from "../../lib/format";
import type { components } from "../../lib/api.gen";
import type { PreviewResponse } from "../../lib/types";

type Schemas = components["schemas"];

/** What one definition said about one conversation. "unknown": a judge error or no value, which is neither pass nor fail. */
export type Kind = "pass" | "fail" | "na" | "unknown" | "info";

export interface Quote {
  timestamp?: string;
  quote?: string;
  role?: string;
}

export interface Side {
  kind: Kind;
  status: string;
  passed: boolean | null;
  evalType: string;
  value: unknown;
  explanation: string;
  evidence: Quote[];
  items: { verdict: string; item: string }[];
}

export interface Human {
  expected: unknown;
  comment: string;
  agreesWithStored: boolean;
  /** Preview only: the server's own comparison with the draft. */
  matches?: boolean;
}

export interface TryRow {
  callId: number;
  target: string;
  saved?: Side;
  draft: Side;
  human?: Human;
}

type Answered = { status: string; passed: boolean | null; eval_type: string; value?: unknown; explanation: string; evidence?: unknown[]; details?: Record<string, unknown> | null; state?: string };

function side(r: Answered): Side {
  // the comparison sends `state`; the preview only `status`
  const state = r.state ?? (r.status === "error" ? "error" : r.status === "not_applicable" ? "not_applicable" : "");
  const kind: Kind = state === "error" || state === "not_derivable" ? "unknown" : state === "not_applicable" ? "na" : r.passed === true ? "pass" : r.passed === false ? "fail" : "info";
  const items = r.details?.items;
  return { kind, status: r.status, passed: r.passed, evalType: r.eval_type, value: r.value, explanation: r.explanation, evidence: (r.evidence ?? []) as Quote[], items: Array.isArray(items) ? (items as Side["items"]) : [] };
}

export const fromPreview = (data: PreviewResponse): TryRow[] =>
  data.results.map((r) => ({
    callId: r.id,
    target: r.target,
    draft: side(r),
    human: r.human_label ? { expected: r.human_label.expected_value, comment: r.human_label.comment, agreesWithStored: r.human_label.agrees_with_stored, matches: r.human_label.matches_draft } : undefined,
  }));

export const fromComparison = (data: Schemas["Comparison"]): TryRow[] =>
  data.rows.map((r) => ({
    callId: r.call_id,
    target: "call",
    saved: side(r.saved),
    draft: side(r.draft),
    human: r.human_label ? { expected: r.human_label.expected_value, comment: r.human_label.comment, agreesWithStored: r.human_label.agrees_with_stored } : undefined,
  }));

const same = (a: unknown, b: unknown) => JSON.stringify(a ?? null) === JSON.stringify(b ?? null);

export type Change = "newly_failing" | "newly_passing" | "changed" | "same" | "unknown";

/** Counted here, not from the server's summary: a side with no result is never a change. */
export function changeOf(row: TryRow & { saved: Side }): Change {
  const { saved, draft } = row;
  if (saved.kind === "unknown" || draft.kind === "unknown") return "unknown";
  if (saved.kind === draft.kind && same(saved.value, draft.value)) return "same";
  if (saved.kind === "pass" && draft.kind === "fail") return "newly_failing";
  if (saved.kind === "fail" && draft.kind === "pass") return "newly_passing";
  return "changed";
}

export const CHANGE_ORDER: Change[] = ["newly_failing", "newly_passing", "changed", "same", "unknown"];

/** "Pass", "Fail", "N/A", "Not judged", or the value itself where the metric has no pass rule. */
export function word(s: Side): string {
  if (s.kind === "unknown") return "Not judged";
  if (s.kind === "na") return "N/A";
  if (s.kind === "info") return fmtValue(s.evalType, s.value);
  const verdict = s.kind === "pass" ? "Pass" : "Fail";
  return s.evalType === "binary" ? verdict : `${verdict} (${fmtValue(s.evalType, s.value)})`;
}

const hasExpected = (h?: Human) => !!h && h.expected !== null && h.expected !== undefined;

/** Which side of a comparison gives the value the person said is right. */
export function sided(row: TryRow): "draft" | "saved" | "both" | "neither" | "no_value" | null {
  if (!row.human || !row.saved) return null;
  if (!hasExpected(row.human)) return "no_value";
  const d = row.draft.kind !== "unknown" && same(row.draft.value, row.human.expected);
  const s = row.saved.kind !== "unknown" && same(row.saved.value, row.human.expected);
  return d && s ? "both" : d ? "draft" : s ? "saved" : "neither";
}

export function personSaid(row: TryRow): string {
  const who = sided(row);
  if (who === "no_value") return row.human?.agreesWithStored ? "a person agreed with the saved result" : "a person marked the saved result wrong";
  if (who === "draft" || who === "both") return `a person said ${word(row.draft)}`;
  if (who === "saved" && row.saved) return `a person said ${word(row.saved)}`;
  return `a person said ${fmtValue(row.draft.evalType, row.human?.expected)}`;
}

/** "It now agrees with people on 8 of 10 labelled conversations. Before, 6 of 10." Only rows both sides could judge. */
export function agreement(rows: TryRow[]): string | null {
  const labelled = rows.filter((r) => r.saved && hasExpected(r.human) && r.saved.kind !== "unknown" && r.draft.kind !== "unknown");
  if (!labelled.length) return null;
  const agree = (pick: (r: TryRow) => Side) => labelled.filter((r) => same(pick(r).value, r.human!.expected)).length;
  return `It now agrees with people on ${agree((r) => r.draft)} of ${plural(labelled.length, "labelled conversation")}. Before, ${agree((r) => r.saved!)} of ${labelled.length}.`;
}

/** The first sentence of a comparison. `total` is every conversation sent, listed back or not. */
export function comparisonSummary(rows: TryRow[], total: number): { text: string; notCompared: number } {
  const changes = rows.map((r) => changeOf(r as TryRow & { saved: Side }));
  const compared = changes.filter((c) => c !== "unknown").length;
  const count = (c: Change) => changes.filter((x) => x === c).length;
  const [failing, passing, other] = [count("newly_failing"), count("newly_passing"), count("changed")];
  const changed = failing + passing + other;
  const notCompared = Math.max(0, total - compared);
  if (!compared) return { text: "Nothing could be compared.", notCompared };
  if (!changed) return { text: "No result changes.", notCompared };
  const parts = [
    failing ? `${failing} now ${failing === 1 ? "fails" : "fail"}` : "",
    passing ? `${passing} now ${passing === 1 ? "passes" : "pass"}` : "",
    other && (failing || passing) ? `${other} ${other === 1 ? "changes" : "change"} otherwise` : "",
  ].filter(Boolean);
  return { text: `Of ${plural(total, "conversation")}, ${changed} ${changed === 1 ? "changes" : "change"}${parts.length ? `: ${parts.join(", ")}` : ""}.`, notCompared };
}

/** The first sentence of a preview, which has no saved side to compare with. */
export function previewSummary(rows: TryRow[]): { text: string; notCompared: number } {
  const count = (k: Kind) => rows.filter((r) => r.draft.kind === k).length;
  const [fail, pass, unknown] = [count("fail"), count("pass"), count("unknown")];
  const parts = [fail ? `${fail} ${fail === 1 ? "fails" : "fail"}` : "", pass ? `${pass} ${pass === 1 ? "passes" : "pass"}` : ""].filter(Boolean);
  const of = plural(rows.length, "conversation");
  return { text: parts.length ? `Of ${of}, ${parts.join(" and ")}.` : `Ran on ${of}.`, notCompared: unknown };
}
