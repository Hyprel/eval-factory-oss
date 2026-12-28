// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useMutation, useQuery } from "@tanstack/react-query";
import { Check, MessageSquareText, Sparkles, ThumbsDown, ThumbsUp } from "lucide-react";
import { useMemo } from "react";
import { Link } from "react-router-dom";
import { get, post } from "../../lib/api";
import { useCanEdit } from "../../lib/auth";
import { fmtPct, fmtRelative, fmtValue } from "../../lib/format";
import type { FeedbackHistoryEntry, FeedbackResponse, Improvement, Metric } from "../../lib/types";
import { Button, Card, EmptyState, ErrorNote, Notice, QueryState, Stat, cx } from "../ui";

/** The labels a label replaced, newest first, one per line: "Right by Asha, 12 Dec 10:04 — comment". */
function historyText(evalType: string, history: FeedbackHistoryEntry[]): string {
  return [...history]
    .reverse()
    .map((h) => {
      const verdict = h.agrees ? "Right" : `Wrong${h.expected_value !== null && h.expected_value !== undefined ? ` (correct: ${fmtValue(evalType, h.expected_value)})` : ""}`;
      const when = h.at ? new Date(h.at).toLocaleString() : "an unknown time";
      return `${verdict} by ${h.reviewer || "an unrecorded reviewer"}, ${when}${h.comment ? ` — ${h.comment}` : ""}`;
    })
    .join("\n");
}

/** Line-level comparison: which lines exist only on one side. */
function DiffPane({ title, text, other, tone }: { title: string; text: string; other: string; tone: "old" | "new" }) {
  const otherLines = useMemo(() => new Set(other.split("\n").map((l) => l.trim())), [other]);
  return (
    <div className="min-w-0">
      <div className="mb-1 kicker">{title}</div>
      <div className="scroll-thin max-h-[60vh] overflow-auto rounded-md border border-line bg-zinc-50 py-1.5 font-mono text-[12px] leading-relaxed">
        {text.split("\n").map((line, i) => {
          const changed = line.trim() !== "" && !otherLines.has(line.trim());
          return (
            <div key={i} className={cx("whitespace-pre-wrap break-words px-2.5", changed && (tone === "new" ? "bg-emerald-100/70 text-emerald-900" : "bg-red-100/60 text-red-900"))}>
              {line || " "}
            </div>
          );
        })}
      </div>
    </div>
  );
}

export function FeedbackTab({ metric, currentPrompt = metric.prompt, onUsePrompt }: { metric: Metric; currentPrompt?: string; onUsePrompt?: (prompt: string) => void }) {
  const canEdit = useCanEdit();
  const feedback = useQuery({ queryKey: ["metrics", metric.id, "feedback"], queryFn: () => get<FeedbackResponse>(`/metrics/${metric.id}/feedback`) });
  const improve = useMutation({ mutationFn: () => post<Improvement>(`/metrics/${metric.id}/improve`) });
  const isJudge = metric.type === "llm_judge";

  return (
    <QueryState query={feedback}>
      {(fb) => {
        const disagreements = fb.disagreements;
        return (
          <div className="space-y-4" data-testid="metric-feedback" data-labels={fb.total} data-agreement={fb.agreement ?? undefined}>
            <Card>
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div className="grid grid-cols-3 gap-8">
                  <Stat label="Human labels" value={fb.total} />
                  <Stat label="Agreement" value={fb.agreement === null ? "–" : fmtPct(fb.agreement)} sub={fb.compared < fb.total ? `current results matching ${fb.compared} of ${fb.total} labels` : "current results matching the labels"} />
                  <Stat label="Disagree now" value={disagreements} sub={`${fb.labels.filter((l) => !l.agrees).length} marked wrong`} />
                </div>
                {canEdit && (
                  <div className="flex flex-col items-end gap-1">
                    <Button
                      variant="primary"
                      icon={Sparkles}
                      data-testid="metric-suggest-prompt"
                      busy={improve.isPending}
                      disabled={!isJudge || disagreements === 0}
                      onClick={() => improve.mutate()}
                      title={!isJudge ? "Only LLM-judged metrics have a prompt to improve" : disagreements === 0 ? "The current results match every label" : "Rewrite the prompt using the calls reviewers disagreed with"}
                    >
                      {improve.isPending ? "Reading the disagreements" : "Suggest a better prompt"}
                    </Button>
                    <span className="text-[12px] text-zinc-500">
                      {!isJudge ? "Code metrics are fixed by editing the code." : disagreements === 0 ? "Needs a current result that disagrees with a label." : "Uses the saved prompt and every label below. Nothing is saved."}
                    </span>
                  </div>
                )}
              </div>
              <ErrorNote error={improve.error} className="mt-3" />
            </Card>

            {canEdit && improve.data && (
              <Card
                testId="metric-suggestion"
                title="Suggested prompt"
                actions={
                  <Button variant="primary" size="sm" icon={Check} data-testid="metric-use-suggestion" onClick={() => onUsePrompt?.(improve.data.prompt)}>
                    Use this prompt
                  </Button>
                }
              >
                <div className="space-y-3">
                  {improve.data.diagnosis && (
                    <div>
                      <div className="mb-0.5 kicker">Diagnosis</div>
                      <p className="text-[13px] leading-relaxed text-zinc-800" data-testid="metric-suggestion-diagnosis">
                        {improve.data.diagnosis}
                      </p>
                    </div>
                  )}
                  {improve.data.changes.length > 0 && (
                    <div>
                      <div className="mb-0.5 kicker">Changes</div>
                      <ul className="list-disc space-y-0.5 pl-4 text-[13px] leading-relaxed text-zinc-800">
                        {improve.data.changes.map((c, i) => (
                          <li key={i}>{c}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                  <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
                    <DiffPane title="Saved prompt" text={metric.prompt} other={improve.data.prompt} tone="old" />
                    <DiffPane title="Suggested prompt" text={improve.data.prompt} other={metric.prompt} tone="new" />
                  </div>
                  {currentPrompt !== metric.prompt && <Notice tone="amber">The editor has unsaved prompt changes. “Use this prompt” replaces them.</Notice>}
                  <p className="text-[12px] text-zinc-500">“Use this prompt” loads it into the editor without saving. Try it on the labelled calls first, then save.</p>
                </div>
              </Card>
            )}

            <Card title="Labels" pad={false} testId="metric-labels">
              {fb.labels.length === 0 ? (
                <EmptyState icon={MessageSquareText} title="No human labels yet">
                  {canEdit && "Open a production conversation and mark this metric's verdict right or wrong. "}Labels measure how far the judge can be trusted and feed the prompt suggestions.
                </EmptyState>
              ) : (
                <table className="tbl">
                  <thead>
                    <tr>
                      <th>Call</th>
                      <th>Verdict</th>
                      <th>Reviewer</th>
                      <th>Judge said</th>
                      <th>Correct value</th>
                      <th>Now scores</th>
                      <th>Comment</th>
                      <th>Labelled</th>
                    </tr>
                  </thead>
                  <tbody>
                    {fb.labels.map((l) => (
                      <tr key={l.id} data-testid="metric-label-row" data-call-id={l.call_log_id} data-agrees={l.agrees ? "true" : "false"}>
                        <td className="max-w-[240px]">
                          <Link to={`/calls/${l.call_log_id}`} className="block truncate font-medium text-link hover:underline">
                            {l.label}
                          </Link>
                        </td>
                        <td>
                          {l.agrees ? (
                            <span className="inline-flex items-center gap-1 text-emerald-700">
                              <ThumbsUp className="h-3 w-3" /> Right
                            </span>
                          ) : (
                            <span className="inline-flex items-center gap-1 text-red-700">
                              <ThumbsDown className="h-3 w-3" /> Wrong
                            </span>
                          )}
                        </td>
                        <td className="max-w-[200px] truncate text-zinc-700" data-testid="metric-label-reviewer" title={l.reviewer_email ?? undefined}>
                          {l.reviewer || <span className="text-zinc-400">Not recorded</span>}
                        </td>
                        <td className="num">{fmtValue(metric.eval_type, l.judged_value)}</td>
                        <td className="num">{l.correct_value === null || l.correct_value === undefined ? "–" : fmtValue(metric.eval_type, l.correct_value)}</td>
                        <td className={cx("num", l.matches_now === false && "text-red-700", l.matches_now === true && "text-emerald-700")} title={l.explanation}>
                          {fmtValue(metric.eval_type, l.current_value)}
                        </td>
                        <td className="max-w-[320px] text-zinc-600">{l.comment || <span className="text-zinc-400">–</span>}</td>
                        <td className="num whitespace-nowrap text-zinc-500">
                          <span title={new Date(l.updated_at ?? l.created_at).toLocaleString()}>{fmtRelative(l.updated_at ?? l.created_at)}</span>
                          {!!l.history?.length && (
                            // a disclosure, not a hover title: reachable by keyboard and screen readers
                            <details className="text-[11.5px] text-zinc-500">
                              <summary className="cursor-pointer select-none text-zinc-500 hover:text-ink">
                                replaced {l.history.length === 1 ? "an earlier label" : `${l.history.length} earlier labels`}
                              </summary>
                              <ul className="mt-1 max-w-[320px] space-y-0.5 whitespace-normal">
                                {historyText(metric.eval_type, l.history)
                                  .split("\n")
                                  .map((line, i) => (
                                    <li key={i}>{line}</li>
                                  ))}
                              </ul>
                            </details>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </Card>
          </div>
        );
      }}
    </QueryState>
  );
}
