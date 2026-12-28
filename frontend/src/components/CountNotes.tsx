// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { Link } from "react-router-dom";
import { fmtNumber } from "../lib/format";
import type { Monitor } from "../lib/types";

/** What the counts of a period leave open: conversations of unknown origin, and ones that are not counted yet. */
/** `decidingSaid`: the page already says that no metric decides, in its own place. */
export function CountNotes({ m, decidingSaid }: { m: Monitor; decidingSaid?: boolean }) {
  const { unknown_environment: unknown, backfill_pending: pending } = m;
  const undecided = !decidingSaid && m.deciding_metrics === 0;
  if (!unknown && !pending && !undecided) return null;
  return (
    <div className="space-y-0.5 text-[12px] leading-snug text-zinc-500">
      {undecided && (
        <p data-testid="no-deciding-metric">
          No metric decides yet, so there is no pass rate:{" "}
          <Link to="/metrics" className="font-medium text-link hover:underline">
            choose one under Metrics
          </Link>
          .
        </p>
      )}
      {unknown > 0 && (
        <p data-testid="unknown-environment">
          {fmtNumber(unknown)} of {fmtNumber(m.totals.calls)} conversations came without an environment. They count as production.
        </p>
      )}
      {pending > 0 && (
        <p data-testid="backfill-pending">
          {pending === 1 ? "1 older conversation is" : `${fmtNumber(pending)} older conversations are`} not copied yet and not counted here.
        </p>
      )}
    </div>
  );
}
