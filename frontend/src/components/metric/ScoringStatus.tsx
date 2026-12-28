// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { RefreshCw } from "lucide-react";
import { fmtRate } from "../../lib/evalRules";
import { fmtNumber } from "../../lib/format";
import type { Metric } from "../../lib/types";
import { AdminButton } from "../Access";
import { Notice } from "../ui";
import { callsEach } from "./form";

/** "Score the other 100 (one or more model calls each)" */
export function scoreOthersLabel(metric: Metric): string {
  const s = metric.scoring;
  const left = s?.to_score ?? 0;
  return `Score the ${s?.coverage?.scored ? "other " : ""}${fmtNumber(left)} (${callsEach(metric)})`;
}

/**
 * What the metric's numbers rest on after an edit: how many conversations have a result of the version that counts, and
 * whether old results are still being judged by a new pass rule. Nothing when every conversation has its result.
 */
export function ScoringStatus({ metric, busy, disabled, onScoreOthers }: { metric: Metric; busy?: string; disabled?: string; onScoreOthers?: () => void }) {
  const s = metric.scoring;
  if (!s || !metric.enabled) return null;
  const { coverage } = s;
  const missing = !!coverage && !!s.to_score;
  if (!s.judging && !missing && !busy && !s.copying) return null;
  const rate = metric.stats?.pass_rate;
  return (
    <div className="mb-3 space-y-2">
      {s.judging > 0 && (
        <Notice tone="blue" testId="metric-judging">
          {s.judging === 1 ? "1 old result is" : `${fmtNumber(s.judging)} old results are`} being judged by the new pass rule. Until {s.judging === 1 ? "that is" : "all are"} done, every page shows the numbers of the old rule.
        </Notice>
      )}
      {s.copying > 0 && (
        <Notice tone="blue" testId="metric-copying">
          The results of {s.copying === 1 ? "1 older conversation are" : `${fmtNumber(s.copying)} older conversations are`} still being copied. Until that is done, it is not known which conversations still need a result of this version.
        </Notice>
      )}
      {(missing || busy) && coverage && (
        <Notice tone="grey" testId="metric-coverage">
          <span className="flex flex-wrap items-center gap-x-3 gap-y-2">
            <span data-scored={coverage.scored} data-eligible={coverage.eligible}>
              {coverage.scored === 0 ? (
                `None of ${fmtNumber(coverage.eligible)} conversations has a result of this version yet.`
              ) : (
                <>
                  {rate !== null && rate !== undefined ? <><span className="font-semibold text-ink">{fmtRate(rate)}</span>, from </> : "Results on "}
                  {fmtNumber(coverage.scored)} of {fmtNumber(coverage.eligible)} conversations.
                </>
              )}
            </span>
            {onScoreOthers && (
              <AdminButton size="sm" icon={RefreshCw} data-testid="metric-score-others" busy={!!busy} disabled={!!busy || !!disabled} title={disabled} onClick={onScoreOthers}>
                {busy ?? scoreOthersLabel(metric)}
              </AdminButton>
            )}
          </span>
        </Notice>
      )}
    </div>
  );
}
