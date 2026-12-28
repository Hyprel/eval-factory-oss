// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useMutation } from "@tanstack/react-query";
import { Check, ChevronDown, Code2, Minus, Sparkles, ThumbsDown, ThumbsUp, UserCheck, X } from "lucide-react";
import { type ReactNode, memo, useEffect, useRef, useState } from "react";
import { Link, useLocation, useSearchParams } from "react-router-dom";
import { del, post } from "../lib/api";
import { useCanEdit } from "../lib/auth";
import { fmtDateTime, fmtMs, fmtRelative, fmtValue, mmss, parseTimestamp, resultName } from "../lib/format";
import { useMetrics } from "../lib/hooks";
import { SPEAKER_LABEL, isProven, isTimed, quoteAt, quotedFrom, resultState, speakerOf, startOf } from "../lib/callTurns";
import { causeOf } from "../lib/errorCause";
import { hasWords } from "../lib/quoteSearch";
import type { ChecklistItem, Feedback, Metric, Score, TranscriptEntry } from "../lib/types";
import { Button, ErrorNote, Input, Pill, ScorePill, Segmented, Select, Textarea, cx } from "./ui";

export type ScoreTarget = { call_log_id: number };

/** Editor for a metric value of a given type; emits the typed value (or null when empty). */
export function ValueInput({ evalType, enumValues, value, onChange }: { evalType: string; enumValues?: string[]; value: unknown; onChange: (v: unknown) => void }) {
  if (evalType === "binary") {
    return (
      <Segmented
        size="sm"
        value={value === true ? "yes" : value === false ? "no" : ("" as "yes" | "no" | "")}
        onChange={(v) => onChange(v === "yes")}
        options={[
          { value: "yes", label: "Yes" },
          { value: "no", label: "No" },
        ]}
      />
    );
  }
  if (evalType === "score") {
    return (
      <Select className="!w-24" value={value === null || value === undefined ? "" : String(value)} onChange={(e) => onChange(e.target.value === "" ? null : Number(e.target.value))}>
        <option value="">–</option>
        {[0, 1, 2, 3, 4, 5].map((n) => (
          <option key={n} value={n}>
            {n} / 5
          </option>
        ))}
      </Select>
    );
  }
  if (evalType === "numeric") {
    return <Input type="number" className="!w-32" value={value === null || value === undefined ? "" : String(value)} onChange={(e) => onChange(e.target.value === "" ? null : Number(e.target.value))} placeholder="number" />;
  }
  if (enumValues && enumValues.length) {
    return (
      <Select className="!w-48" value={typeof value === "string" ? value : ""} onChange={(e) => onChange(e.target.value || null)}>
        <option value="">Choose a label</option>
        {enumValues.map((v) => (
          <option key={v} value={v}>
            {v}
          </option>
        ))}
      </Select>
    );
  }
  return <Input className="!w-48" value={typeof value === "string" ? value : ""} onChange={(e) => onChange(e.target.value || null)} placeholder="correct label" />;
}

function ChecklistRow({ item }: { item: ChecklistItem }) {
  const v = item.verdict ?? "";
  const tone = v === "met" ? "text-emerald-600" : v === "not_met" ? "text-red-600" : "text-zinc-400";
  const Icon = v === "met" ? Check : v === "not_met" ? X : Minus;
  return (
    <li className="flex items-start gap-2 py-1">
      <Icon className={cx("mt-0.5 h-3.5 w-3.5 shrink-0", tone)} strokeWidth={2.5} />
      <div className="min-w-0">
        <div className="text-[12.5px] leading-snug text-ink">
          {item.item}
          <span className={cx("ml-1.5 text-[11px] font-medium uppercase tracking-wide", tone)}>{v === "not_met" ? "not met" : v || "unknown"}</span>
        </div>
        {item.reason && <div className="text-[12px] leading-snug text-zinc-500">{item.reason}</div>}
      </div>
    </li>
  );
}

/** " by Asha, 2 h ago": who gave the label and when; the time's full value on hover and in `dateTime`. */
function LabelledBy({ fb, tz }: { fb: NonNullable<Score["feedback"]>; tz?: string }) {
  const at = fb.updated_at ?? fb.created_at;
  return (
    <>
      {fb.reviewer ? ` by ${fb.reviewer}` : ""}
      {at && (
        <>
          {fb.reviewer ? ", " : " "}
          <time dateTime={at} title={fmtDateTime(at, tz)}>
            {fmtRelative(at, tz)}
          </time>
        </>
      )}
    </>
  );
}

/** A result of a metric that was deleted since: it stays here and counts nowhere. */
const isDeleted = (s: Score) => s.not_counted?.startsWith("metric deleted") ?? false;

function FeedbackControls({ score, target, metric, onChanged, tz }: { score: Score; target: ScoreTarget; metric?: Metric; onChanged: () => void; tz?: string }) {
  const canEdit = useCanEdit();
  const fb = score.feedback;
  const [open, setOpen] = useState(false);
  const defaultExpected = score.eval_type === "binary" && typeof score.value === "boolean" ? !score.value : null;
  const [expected, setExpected] = useState<unknown>(defaultExpected);
  const [comment, setComment] = useState("");

  const send = useMutation({
    mutationFn: (body: { agrees: boolean; expected_value?: unknown; comment?: string }) =>
      post<Feedback>("/feedback", { metric_id: score.metric_id, ...target, agrees: body.agrees, expected_value: body.expected_value ?? null, comment: body.comment ?? "" }),
    onSuccess: () => {
      setOpen(false);
      onChanged();
    },
  });
  const clear = useMutation({ mutationFn: () => del(`/feedback/${fb!.id}`), onSuccess: onChanged });

  if (!score.metric_id || isDeleted(score)) return <span className="text-[11.5px] text-zinc-400">The metric was deleted, so this verdict cannot be labelled.</span>;

  const openDown = () => {
    setExpected(fb && !fb.agrees && fb.expected_value !== null && fb.expected_value !== undefined ? fb.expected_value : defaultExpected);
    setComment(fb && !fb.agrees ? fb.comment : "");
    send.reset();
    setOpen(true);
  };

  return (
    <div>
      {/* named with the metric: a call page has one Right/Wrong pair per metric */}
      {canEdit && (
        <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label={`Is the verdict on ${resultName(score.metric_name)} right?`}>
          <span className="text-[11.5px] text-zinc-500" aria-hidden="true">Is this verdict right?</span>
          <button
            type="button"
            data-testid="score-feedback-right"
            title="The judge got this right"
            aria-label={`Right: ${resultName(score.metric_name)}`}
            aria-pressed={!!fb?.agrees}
            disabled={send.isPending}
            onClick={() => send.mutate({ agrees: true })}
            className={cx(
              "inline-flex h-6 items-center gap-1 rounded border px-1.5 text-[11.5px] transition-colors",
              fb?.agrees ? "border-emerald-300 bg-emerald-50 text-emerald-700" : "border-zinc-200 text-zinc-500 hover:border-zinc-300 hover:text-ink",
            )}
          >
            <ThumbsUp className="h-3 w-3" /> Right
          </button>
          <button
            type="button"
            data-testid="score-feedback-wrong"
            title="The judge got this wrong"
            aria-label={`Wrong: ${resultName(score.metric_name)}`}
            aria-pressed={!!fb && !fb.agrees}
            disabled={send.isPending}
            onClick={openDown}
            className={cx(
              "inline-flex h-6 items-center gap-1 rounded border px-1.5 text-[11.5px] transition-colors",
              fb && !fb.agrees ? "border-red-300 bg-red-50 text-red-700" : "border-zinc-200 text-zinc-500 hover:border-zinc-300 hover:text-ink",
            )}
          >
            <ThumbsDown className="h-3 w-3" /> Wrong
          </button>
          {fb && (
            <button type="button" data-testid="score-feedback-remove" className="text-[11.5px] text-zinc-400 hover:text-ink" aria-label={`Remove label: ${resultName(score.metric_name)}`} disabled={clear.isPending} onClick={() => clear.mutate()}>
              {clear.isPending ? "Removing…" : "Remove label"}
            </button>
          )}
        </div>
      )}
      {fb && !open && (
        <div className="mt-1 text-[12px] leading-snug text-zinc-600" data-testid="score-feedback-label" data-agrees={fb.agrees ? "true" : "false"}>
          {fb.agrees ? (
            <>
              Labelled as correct
              <LabelledBy fb={fb} tz={tz} />.
            </>
          ) : (
            <>
              Labelled as wrong
              <LabelledBy fb={fb} tz={tz} />
              {fb.expected_value !== null && fb.expected_value !== undefined && (
                <>
                  ; correct value: <span className="font-medium text-ink">{fmtValue(score.eval_type, fb.expected_value)}</span>
                </>
              )}
              {fb.comment && <span className="text-zinc-500"> — “{fb.comment}”</span>}
            </>
          )}
        </div>
      )}
      {canEdit && open && (
        <div className="mt-2 space-y-2 rounded-md border border-line bg-zinc-50 p-2.5">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[12px] font-medium text-zinc-700">Correct value</span>
            <ValueInput evalType={score.eval_type} enumValues={metric?.enum_values} value={expected} onChange={setExpected} />
          </div>
          <Textarea rows={2} data-testid="score-feedback-comment" value={comment} onChange={(e) => setComment(e.target.value)} placeholder="Why is the verdict wrong? This note is used when improving the metric's prompt." />
          <ErrorNote error={send.error} />
          <div className="flex gap-2">
            <Button size="sm" variant="primary" data-testid="score-feedback-save" busy={send.isPending} onClick={() => send.mutate({ agrees: false, expected_value: expected, comment })}>
              Save label
            </Button>
            <Button size="sm" variant="ghost" onClick={() => setOpen(false)}>
              Cancel
            </Button>
          </div>
        </div>
      )}
      {!open && <ErrorNote error={send.error ?? clear.error} className="mt-1.5" />}
    </div>
  );
}

/** The conversation the results are about, and what is marked in it. */
export interface ScoreContext {
  target: ScoreTarget;
  entries: TranscriptEntry[];
  /** Spoken turns by their place in the transcript, numbered from 1 (what a conversation without times is read by). */
  numbers: Map<number, number>;
  hasAudio: boolean;
  /** The project's time zone: every clock time on the page is read in it. */
  tz: string;
  selected: { scoreId: number | null; turn: number } | null;
  /** Mark a result; `evidence` is one of its quotes, by position (absent: the first one found in the transcript). */
  onSelect: (score: Score, evidence?: number) => void;
  /** Bring the transcript into view (it is below the results on a narrow page). */
  onShowTranscript: () => void;
  onChanged: () => void;
}

/** An LLM metric that did not run because the project has no judge model key: a setup step, not a failure. */
export function needsJudgeKey(score: Pick<Score, "status" | "explanation">): boolean {
  return score.status === "error" && /^\s*no llm key found/i.test(score.explanation ?? "");
}

/** One result: its name, verdict and what happened always; its quotes, checklist and label buttons when it is open. */
export function ScoreCard({ score, metric, ctx, open = true, onToggle }: { score: Score; metric?: Metric; ctx: ScoreContext; open?: boolean; onToggle?: () => void }) {
  const canEdit = useCanEdit();
  const items = Array.isArray(score.details?.items) ? score.details.items : [];
  const evidence = Array.isArray(score.evidence) ? score.evidence : [];
  const logs = typeof score.details?.logs === "string" ? score.details.logs : "";
  // An expert's own verdict on the conversation: there is no metric behind it, and nothing to label.
  const isSme = score.metric_type === "sme";
  const TypeIcon = isSme ? UserCheck : score.metric_type === "custom_code" ? Code2 : Sparkles;
  const ignored = score.counts === false;
  const failed = resultState(score) === "failed";
  // a code metric's evidence is what it measured ("3.2s of silence"), not words someone said
  const measured = score.metric_type === "custom_code";
  const quotes = evidence.map((ev) => quoteAt(ctx.entries, ev));
  const first = quotes.find((q) => q !== null)?.turn;
  const at = first !== undefined && isTimed(ctx.entries) ? startOf(ctx.entries[first]) : null;
  const where = at !== null ? mmss(at) : first !== undefined && ctx.numbers.has(first) ? `Turn ${ctx.numbers.get(first)}` : null;
  const isSelected = ctx.selected?.scoreId === score.id;
  const toggle = onToggle ?? (() => ctx.onSelect(score));
  return (
    <article
      className={cx("card", isSelected && (failed ? "!border-red-500 !bg-red-50" : "!border-accent-500"))}
      data-testid="score-card"
      data-score-id={score.id}
      data-metric-id={score.metric_id ?? undefined}
      data-metric-name={score.metric_name}
      data-status={score.status}
      data-passed={score.passed === true ? "true" : score.passed === false ? "false" : undefined}
      data-counts={ignored ? "false" : "true"}
      data-version={score.metric_version}
      data-selected={isSelected ? "true" : undefined}
    >
      <button
        type="button"
        data-testid="score-select"
        aria-expanded={open}
        aria-pressed={isSelected}
        title={first === undefined ? undefined : "Show where in the conversation"}
        onClick={toggle}
        className="flex w-full items-start gap-2 rounded-t-xl px-3.5 pb-1 pt-3 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-accent-500"
      >
        <ChevronDown className={cx("mt-0.5 h-3.5 w-3.5 shrink-0 text-zinc-500", !open && "-rotate-90")} aria-hidden="true" />
        <span className="min-w-0 flex-1 break-words text-[13.5px] font-semibold leading-snug text-ink">{resultName(score.metric_name)}</span>
        <ScorePill status={score.status} passed={score.passed} />
        {where !== null && <span className="shrink-0 text-[12.5px] tabular-nums text-link">{where}</span>}
      </button>
      <div className="space-y-2.5 px-3.5 pb-3">
        {score.status === "error" ? (
          <div data-testid="score-explanation" className="rounded-md border border-amber-200 bg-amber-50 px-2.5 py-1.5 text-[12px] leading-snug text-amber-900 whitespace-pre-wrap break-words">{score.explanation || "The metric could not be evaluated."}</div>
        ) : (
          score.explanation && <p data-testid="score-explanation" className={cx("whitespace-pre-wrap break-words text-[13px] leading-relaxed text-zinc-700", !open && "line-clamp-2")}>{score.explanation}</p>
        )}
        {open && needsJudgeKey(score) && (
          <p className="text-[12.5px] leading-relaxed text-zinc-500">
            No model key is set up for this judge.{" "}
            {canEdit ? (
              <>
                <Link to="/settings/credentials" className="font-medium text-link hover:underline">
                  Add a key in Settings → Credentials
                </Link>
                , then use Score again.
              </>
            ) : (
              "An admin can add one."
            )}
          </p>
        )}
        {open && items.length > 0 && <ul className="divide-y divide-zinc-100 rounded-md border border-zinc-100 px-2.5">{items.map((it, i) => <ChecklistRow key={i} item={it} />)}</ul>}
        {open && evidence.length > 0 && (
          <ul className="space-y-1" aria-label="Evidence">
            {evidence.map((ev, i) => {
              const hit = quotes[i];
              const found = hit !== null;
              // a quote that is not in the transcript can still be listened to at its timestamp
              const reachable = found || (ctx.hasAudio && parseTimestamp(ev.timestamp) !== null);
              const current = isSelected && found && ctx.selected?.turn === hit.turn;
              const by = found ? speakerOf(ctx.entries[hit.turn].role) : null;
              const label = by ? SPEAKER_LABEL[by] : quotedFrom(ev);
              // what the server found in the instructions, the knowledge base or a step is not missing because no turn says it
              const missing = !found && !measured && hasWords(ev.quote) && !isProven(ev);
              // red only for what an agent said on a failed result; what a customer said is context
              const red = failed && (by === "agent" || by === "human_agent");
              return (
                <li key={i}>
                  <button
                    type="button"
                    data-testid="score-evidence"
                    data-index={found ? hit.turn : undefined}
                    data-quote={found ? (red ? "failed" : "neutral") : undefined}
                    title={found ? "Show in transcript" : reachable && missing ? "Not in the transcript: moves the recording to this time" : undefined}
                    aria-pressed={current}
                    disabled={!reachable}
                    onClick={() => ctx.onSelect(score, i)}
                    className="group flex w-full items-start gap-2 rounded text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-500 disabled:cursor-default"
                  >
                    {ev.timestamp && <span className="mt-px shrink-0 rounded bg-accent-50 px-1.5 font-mono text-[11.5px] tabular-nums text-link ring-1 ring-inset ring-accent-200 group-enabled:group-hover:bg-accent-100">{ev.timestamp}</span>}
                    <span className={cx("min-w-0 break-words border-l-2 pl-2 text-[12px] leading-relaxed group-enabled:group-hover:border-accent-500 group-enabled:group-hover:text-ink", current ? "border-accent-500 text-ink" : red ? "border-red-400 text-ink" : "border-zinc-200 text-zinc-700")}>
                      {label && <span className="mr-1 font-sans font-semibold">{label}:</span>}
                      {ev.quote}
                      {missing && (
                        <span data-testid="quote-missing" className="block font-sans text-[11.5px] text-zinc-500">
                          This quote is not in the transcript.
                        </span>
                      )}
                    </span>
                  </button>
                </li>
              );
            })}
          </ul>
        )}
        {open && evidence.length === 0 && score.status === "ok" && (
          <p className="text-[12px] text-zinc-500" data-testid="score-whole-call">
            Applies to the whole call: no single turn was quoted.
          </p>
        )}
        {open && isSelected && first !== undefined && (
          <button type="button" data-testid="score-show-transcript" onClick={ctx.onShowTranscript} className="rounded text-[12.5px] font-medium text-link hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-500 @min-[860px]:hidden">
            Go to the transcript
          </button>
        )}
        {open && logs && (
          <details className="text-[12px]">
            <summary className="text-zinc-500 hover:text-ink">Code output</summary>
            <pre className="mt-1 max-h-40 overflow-auto whitespace-pre-wrap rounded border border-line bg-zinc-50 p-2 font-mono text-[11.5px] text-zinc-700">{logs}</pre>
          </details>
        )}
        {open && (
          <div className="flex flex-wrap items-center gap-x-2 gap-y-1 border-t border-zinc-100 pt-2 text-[12px] text-zinc-500">
            {score.status === "ok" && !isSme && <span className="text-[12.5px] font-semibold tabular-nums text-ink" data-testid="score-value">{fmtValue(score.eval_type, score.value)}</span>}
            {ignored && <Pill tone="grey" testId="score-not-counted">{score.not_counted ?? "not counted"}</Pill>}
            {score.metric_changed && !ignored && (
              <Pill tone="amber" testId="score-earlier-version" title="The metric was changed after this result was made. It is not in the charts any more, and stays on this conversation until it is scored again.">
                Earlier version of this metric
              </Pill>
            )}
            <span className="inline-flex min-w-0 flex-wrap items-center gap-x-1">
              <TypeIcon className="h-3 w-3" aria-hidden="true" />
              {isSme ? "Subject-matter expert" : `${score.metric_type === "custom_code" ? "Code" : "LLM judge"}, v${score.metric_version}`}
              {score.details?.judge_model && <span className="break-all font-mono text-[11px]">· {String(score.details.judge_model)}</span>}
              {score.latency_ms > 0 && <span title="How long the metric took to run">· ran {fmtMs(score.latency_ms)}</span>}
            </span>
            {score.metric_id && !isDeleted(score) && (
              <Link to={`/metrics/${score.metric_id}`} data-testid="score-metric-link" aria-label={`Open metric ${resultName(score.metric_name)}`} className="ml-auto font-medium text-link hover:underline">
                Open metric
              </Link>
            )}
          </div>
        )}
        {/* an errored result has no verdict to label right or wrong; a viewer sees the label someone gave */}
        {open && !isSme && score.status !== "error" && (canEdit || score.feedback) && <FeedbackControls score={score} target={ctx.target} metric={metric} onChanged={ctx.onChanged} tz={ctx.tz} />}
      </div>
    </article>
  );
}

const heading = "text-[16px] font-semibold tracking-[-0.02em] text-ink";

/** Results of metrics that could not run for the same cause, as one card with the cause once and every metric's name. */
function ErrorGroup({ scores, current }: { scores: Score[]; /** The open result's key: when it is one of these, the group is the open one. */ current: string | null }) {
  const canEdit = useCanEdit();
  const [first] = scores;
  const isOpen = scores.some((s) => current === keyOf(s));
  return (
    <article className={cx("card px-4 py-3", isOpen && "!border-accent-500")} data-testid="error-group" data-count={scores.length} data-error-kind={first.error_kind ?? "other"} data-open={isOpen ? "true" : "false"}>
      <div className="text-[13px] font-semibold">{scores.length} metrics could not be scored, for the same reason</div>
      <div className="mt-1.5 rounded-md border border-amber-200 bg-amber-50 px-2.5 py-1.5 text-[12px] leading-snug text-amber-900 whitespace-pre-wrap break-words">{first.explanation || "The metric could not be evaluated."}</div>
      {needsJudgeKey(first) && (
        <p className="mt-1.5 text-[12.5px] leading-relaxed text-zinc-500">
          {canEdit ? (
            <>
              <Link to="/settings/credentials" className="font-medium text-link hover:underline">
                Add a key in Settings → Credentials
              </Link>
              , then use Score again.
            </>
          ) : (
            "An admin can add one."
          )}
        </p>
      )}
      <div className="mt-2 flex flex-wrap items-center gap-1">
        {scores.map((s) =>
          s.metric_id ? (
            <Link key={s.id} to={`/metrics/${s.metric_id}`} className={cx("chip hover:!text-ink", current === keyOf(s) && "!border-accent-500")} aria-current={current === keyOf(s) ? "true" : undefined}>
              {resultName(s.metric_name)}
            </Link>
          ) : (
            <span key={s.id} className={cx("chip", current === keyOf(s) && "!border-accent-500")} aria-current={current === keyOf(s) ? "true" : undefined}>
              {resultName(s.metric_name)}
            </span>
          ),
        )}
      </div>
    </article>
  );
}

/** Results that need no attention, folded away behind one line. */
function Folded({ count, label, text, icon, forceOpen, children }: { count: number; /** The group's name in `data-group`. */ label: string; /** What follows the count. */ text: string; icon?: ReactNode; /** A result inside is the open one. */ forceOpen?: boolean; children: ReactNode }) {
  const [open, setOpen] = useState(!!forceOpen);
  useEffect(() => {
    if (forceOpen) setOpen(true);
  }, [forceOpen]);
  return (
    <div className="space-y-2.5">
      <button
        type="button"
        data-testid="scores-group-toggle"
        data-group={label}
        aria-expanded={open}
        onClick={() => setOpen(!open)}
        className="card flex min-h-10 w-full items-center gap-2 px-3.5 py-2 text-left text-[13px] font-medium text-ink transition-colors hover:!bg-zinc-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-500"
      >
        {icon}
        <span className="min-w-0 flex-1">
          {count} {text}
        </span>
        <span className="text-link">{open ? "Hide" : "Show"}</span>
        <ChevronDown className={cx("h-3.5 w-3.5 text-link", !open && "-rotate-90")} aria-hidden="true" />
      </button>
      {open && children}
    </div>
  );
}

/** Why Score again is off for a conversation without transcript turns (the server refuses it too: QA-CALL-1). */
export const NO_TRANSCRIPT_TO_SCORE =
  "There is no transcript to score. Send a transcript with the same conversation id (external_id), or upload the recording again to transcribe it.";

/** The address names the open result by its metric (`?metric=<id>`); an expert's result has no metric and is kept here. */
const keyOf = (s: Score) => (s.metric_id ? String(s.metric_id) : `result-${s.id}`);

/** Every result on the conversation: the Deciding metrics that failed, what could not be scored, the Observational ones that
 * did not pass, then the rest folded away. One result is open at a time: the first Deciding failure until another is
 * picked, and it is the one in the address. */
export const ScoresPanel = memo(function ScoresPanel({ scores, ctx, pending, noTranscript }: { scores: Score[]; ctx: ScoreContext; pending?: boolean; noTranscript?: boolean }) {
  const canEdit = useCanEdit();
  const metrics = useMetrics();
  const byId = new Map((metrics.data ?? []).map((m) => [m.id, m]));
  const [params, setParams] = useSearchParams();
  const kept = useLocation().state; // how the page was reached (back to the list as it was left)
  const [own, setOwn] = useState<string | null>(null);
  const open = params.get("metric") ?? own;
  const pick = (next: string | null) => {
    setOwn(next?.startsWith("result-") ? next : null);
    setParams(
      (p) => {
        const q = new URLSearchParams(p);
        if (next && !next.startsWith("result-")) q.set("metric", next);
        else q.delete("metric");
        return q;
      },
      { replace: true, state: kept },
    );
  };
  // results kept from metrics that no longer count here (switched off, another agent's) sit apart, greyed out
  const ignored = scores.filter((s) => s.counts === false);
  const shown = scores.filter((s) => s.counts !== false);
  const of = (state: ReturnType<typeof resultState>) => shown.filter((s) => resultState(s) === state);
  const [failed, errored, passed, others, skipped] = [of("failed"), of("error"), of("passed"), of("info"), of("not_applicable")];
  // only these decide the outcome; an Observational metric that did not pass is listed apart
  const decidingFailed = failed.filter((s) => s.decides !== false);
  const observationalFailed = failed.filter((s) => s.decides === false);
  const defaulted = useRef(false);
  useEffect(() => {
    if (defaulted.current || decidingFailed.length === 0) return;
    defaulted.current = true;
    if (!params.get("metric")) pick(keyOf(decidingFailed[0]));
  });
  if (!scores.length) {
    return (
      <div className="space-y-2.5">
        <h2 className={heading}>Results</h2>
        <div data-testid="scores-empty" className="rounded-xl border border-dashed border-zinc-300 bg-panel px-4 py-8 text-center text-[13px] text-zinc-500">
          {pending
            ? "Scores appear here once the call has finished and the metrics have run."
            : !canEdit
              ? "No metric has scored this call yet."
              : noTranscript
                ? `No metric has scored this call. ${NO_TRANSCRIPT_TO_SCORE}`
                : "No metric has scored this call yet. Use Score again to run the enabled metrics."}
        </div>
      </div>
    );
  }
  const card = (s: Score) => {
    const isOpen = open === keyOf(s);
    return (
      <div key={s.id} data-testid="result-card" data-state={resultState(s)} data-score-id={s.id} data-metric-id={s.metric_id ?? undefined} data-open={isOpen ? "true" : "false"}>
        <ScoreCard
          score={s}
          metric={s.metric_id ? byId.get(s.metric_id) : undefined}
          ctx={ctx}
          open={isOpen}
          onToggle={() => {
            pick(isOpen ? null : keyOf(s));
            if (!isOpen) ctx.onSelect(s);
          }}
        />
      </div>
    );
  };
  const holds = (list: Score[]) => list.some((s) => open === keyOf(s));
  // errors that share a cause are one card; one that stands alone is a card of its own
  const causes = new Map<string, Score[]>();
  for (const s of errored) {
    const cause = causeOf(s);
    causes.set(cause, [...(causes.get(cause) ?? []), s]);
  }
  const metricsWord = (n: number) => (n === 1 ? "metric" : "metrics");
  return (
    <div className="space-y-2.5" data-testid="scores-panel">
      <div className="flex flex-wrap items-baseline gap-x-2.5 gap-y-1">
        <h2 className={heading}>{decidingFailed.length > 0 ? "What failed" : "Results"}</h2>
        {decidingFailed.length === 0 && (
          <span className="text-[12.5px] text-zinc-500">
            {observationalFailed.length > 0 ? "No Deciding metric failed" : passed.length > 0 ? (errored.length > 0 ? "Nothing that ran failed" : "Nothing failed") : "No metric gave a verdict"}
          </span>
        )}
        {pending && <span className="text-[12px] text-sky-700" data-testid="scores-running">Metrics are running…</span>}
      </div>
      {decidingFailed.map(card)}
      {errored.length > 0 && <h2 className={cx(heading, "pt-1.5")}>Could not be scored</h2>}
      {[...causes.values()].map((group) => (group.length > 1 ? <ErrorGroup key={group[0].id} scores={group} current={open} /> : card(group[0])))}
      {observationalFailed.length > 0 && (
        <div className="space-y-2.5" data-testid="scores-observational">
          <h2 className={cx(heading, "pt-1.5")}>Observational: did not pass, does not change the outcome</h2>
          {observationalFailed.map(card)}
        </div>
      )}
      {passed.length > 0 && (
        <Folded count={passed.length} label="passed conditions" text="passed" icon={<Check className="h-3.5 w-3.5 text-emerald-600" strokeWidth={2.6} aria-hidden="true" />} forceOpen={holds(passed)}>
          {passed.map(card)}
        </Folded>
      )}
      {others.length > 0 && (
        <Folded count={others.length} label="metrics without a pass rule" text={`${metricsWord(others.length)} without a pass rule`} forceOpen={holds(others)}>
          {others.map(card)}
        </Folded>
      )}
      {skipped.length > 0 && (
        <Folded count={skipped.length} label="skipped conditions, not applicable here" text="not applicable here" forceOpen={holds(skipped)}>
          {skipped.map(card)}
        </Folded>
      )}
      {ignored.length > 0 && (
        <Folded count={ignored.length} label="not counted: metric switched off or not for this agent" text="not counted: metric switched off, deleted or not for this agent" forceOpen={holds(ignored)}>
          {ignored.map(card)}
        </Folded>
      )}
    </div>
  );
});
