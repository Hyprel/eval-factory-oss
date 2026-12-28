// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// Try it's table, the same for a preview and a comparison: one sentence, the rows that need attention, the rest folded.
import { ChevronRight, Eye } from "lucide-react";
import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { fmtValue } from "../../lib/format";
import { Pill, ScorePill, cx } from "../ui";
import { CHANGE_ORDER, type Change, type Side, type TryRow, changeOf, personSaid, sided, word } from "./tryItRows";

interface Props {
  rows: TryRow[];
  nameOf: (row: TryRow) => string;
  judgeView?: { busy: boolean; seeing: string | null; open: (row: TryRow) => void };
}

const changeIn = (row: TryRow): Change | undefined => (row.saved ? changeOf({ ...row, saved: row.saved }) : undefined);

/** A comparison shows what changes; a preview what did not pass, and what a person disagrees with. */
function needsAttention(row: TryRow): boolean {
  const change = changeIn(row);
  if (change) return change !== "same" && change !== "unknown";
  return row.draft.kind === "fail" || row.draft.kind === "info" || row.human?.matches === false;
}

/** "7 the same, 1 could not be judged": what the fold holds. */
function foldedText(rows: TryRow[]): string {
  const unknown = rows.filter((r) => r.draft.kind === "unknown" || r.saved?.kind === "unknown").length;
  const rest = rows.filter((r) => r.draft.kind !== "unknown" && r.saved?.kind !== "unknown");
  const passed = rest.filter((r) => !r.saved && r.draft.kind === "pass").length;
  const compared = rest.filter((r) => r.saved).length;
  const other = rest.length - passed - compared;
  return [compared ? `${compared} the same` : "", passed ? `${passed} pass` : "", other ? `${other} N/A` : "", unknown ? `${unknown} could not be judged` : ""].filter(Boolean).join(", ");
}

export function TryItRows({ rows, ...rest }: Props) {
  const rank = (r: TryRow) => CHANGE_ORDER.indexOf(changeIn(r) ?? "same");
  const shown = rows.filter(needsAttention).sort((a, b) => rank(a) - rank(b));
  const folded = rows.filter((r) => !needsAttention(r));
  const nothingElse = !shown.length && folded.some((r) => r.draft.kind === "unknown");
  return (
    <>
      {shown.length > 0 && (
        <ul className="divide-y divide-line">
          {shown.map((row) => (
            <Row key={`${row.target}:${row.callId}`} row={row} {...rest} />
          ))}
        </ul>
      )}
      {folded.length > 0 && (
        <Collapsible defaultOpen={nothingElse} className="border-t border-line">
          <CollapsibleTrigger asChild>
            <Button variant="ghost" data-testid="try-it-folded" data-count={folded.length} className="group h-auto w-full justify-between gap-3 whitespace-normal rounded-none px-3.5 py-2.5 text-left">
              <span className="flex items-center gap-2 text-foreground">
                <ChevronRight className="transition-transform group-data-[state=open]:rotate-90" />
                {folded.length} not shown
              </span>
              <span className="text-[12px] font-normal">{foldedText(folded)}</span>
            </Button>
          </CollapsibleTrigger>
          <CollapsibleContent>
            <ul className="divide-y divide-line border-t border-line">
              {folded.map((row) => (
                <Row key={`${row.target}:${row.callId}`} row={row} {...rest} />
              ))}
            </ul>
          </CollapsibleContent>
        </Collapsible>
      )}
    </>
  );
}

const WORD_CLS = { pass: "font-medium text-emerald-700", fail: "font-medium text-red-700", unknown: "font-medium text-amber-700", na: "text-muted-foreground", info: "font-medium text-ink" };
const Word = ({ side }: { side: Side }) => <span className={WORD_CLS[side.kind]}>{word(side)}</span>;

/** With a person's label the badge says whose side they are on, without one only what happens to the result. */
function ChangeBadge({ row, change }: { row: TryRow; change: Change }) {
  const who = sided(row);
  if (change === "same") return <Badge variant="outline">Same</Badge>;
  if (change === "unknown") return <Badge variant="warning">Not compared</Badge>;
  if (who === "draft") return <Badge variant="success">Fixed</Badge>;
  if (who === "saved") return <Badge variant="destructive">Broke</Badge>;
  if (change === "newly_failing") return <Badge variant="destructive">Now fails</Badge>;
  if (change === "newly_passing") return <Badge variant="success">Now passes</Badge>;
  return <Badge variant="outline">Changed</Badge>;
}

function Row({ row, nameOf, judgeView }: { row: TryRow } & Omit<Props, "rows">) {
  const change = changeIn(row);
  const { draft, saved, human } = row;
  const key = `${row.target}:${row.callId}`;
  return (
    <li data-testid="try-it-result" data-call-id={row.callId} data-target={row.target} data-status={draft.status} data-change={change} data-passed={draft.passed === true ? "true" : draft.passed === false ? "false" : undefined}>
      <Collapsible>
        <CollapsibleTrigger asChild>
          <Button variant="ghost" className="group h-auto w-full justify-start gap-2.5 whitespace-normal rounded-none px-3.5 py-2.5 text-left font-normal">
            <ChevronRight className="transition-transform group-data-[state=open]:rotate-90" />
            <span className="min-w-0 flex-1">
              <span className="block break-words text-[13px] font-medium text-ink">{nameOf(row)}</span>
              {saved ? (
                <span className="block text-[12px] text-muted-foreground">
                  Was <Word side={saved} /> → now <Word side={draft} />
                  {human && ` · ${personSaid(row)}`}
                </span>
              ) : (
                human && <HumanPill row={row} />
              )}
            </span>
            {change ? (
              <ChangeBadge row={row} change={change} />
            ) : (
              <span className="flex shrink-0 items-center gap-2">
                {draft.status === "ok" && (
                  <span className="text-[12.5px] font-semibold tabular-nums text-ink" data-testid="try-it-value">
                    {fmtValue(draft.evalType, draft.value)}
                  </span>
                )}
                <ScorePill status={draft.status} passed={draft.passed} testId="try-it-score-pill" />
              </span>
            )}
          </Button>
        </CollapsibleTrigger>
        <CollapsibleContent className="space-y-2 px-3.5 pb-3 pl-9">
          <Quotes quotes={draft.evidence} />
          {draft.explanation && (
            <p data-testid="try-it-explanation" className={cx("whitespace-pre-wrap break-words text-[12.5px] leading-relaxed", draft.kind === "unknown" ? "text-amber-800" : "text-ink")}>
              {change === "newly_failing" && <b className="font-semibold">Why it now fails: </b>}
              {change === "newly_passing" && <b className="font-semibold">Why it now passes: </b>}
              {draft.explanation}
            </p>
          )}
          {saved?.kind === "unknown" && saved.explanation && <p className="text-[12.5px] leading-relaxed text-amber-800">As saved: {saved.explanation}</p>}
          {draft.items.length > 0 && (
            <ul className="space-y-0.5">
              {draft.items.map((it, i) => (
                <li key={i} className="text-[12px] leading-snug text-muted-foreground">
                  <span className={cx("mr-1.5 font-medium", it.verdict === "met" ? "text-emerald-700" : it.verdict === "not_met" ? "text-red-700" : "")}>{it.verdict === "not_met" ? "not met" : it.verdict}</span>
                  {it.item}
                </li>
              ))}
            </ul>
          )}
          {human?.comment && (
            <p className="text-[12.5px] text-ink">
              <b className="font-semibold">The person wrote: </b>“{human.comment}”
            </p>
          )}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <Link to={`/calls/${row.callId}`} className="text-[12.5px] font-medium text-link hover:underline">
              Open conversation
            </Link>
            {/* N/A without a judge deciding it (a code trigger, nothing to judge): no judge ran, so nothing to show */}
            {judgeView && (
              <Button variant="ghost" size="sm" data-testid="try-it-judge-view" disabled={judgeView.busy} onClick={() => judgeView.open(row)}>
                <Eye />
                {judgeView.seeing === key ? "Rendering…" : "Show what the judge sees"}
              </Button>
            )}
          </div>
        </CollapsibleContent>
      </Collapsible>
    </li>
  );
}

function HumanPill({ row }: { row: TryRow }) {
  const human = row.human!;
  let pill: ReactNode = (
    <Pill tone="grey" title="A reviewer marked the saved verdict as wrong without giving the correct value">
      Labelled {human.agreesWithStored ? "right" : "wrong"}, no value to compare
    </Pill>
  );
  if (human.matches === true) pill = <Pill tone="green" title="This draft gives the value the reviewer said is right">Matches human label</Pill>;
  if (human.matches === false) pill = <Pill tone="red" title={human.comment || undefined}>Differs from human label: {fmtValue(row.draft.evalType, human.expected)}</Pill>;
  return <span className="mt-1 block">{pill}</span>;
}

function Quotes({ quotes }: { quotes: Side["evidence"] }) {
  if (!quotes.length) return null;
  return (
    <ul className="space-y-1">
      {quotes.map((q, i) => (
        <li key={i} className="flex items-start gap-2">
          {q.timestamp && <span className="mt-px shrink-0 font-mono text-[11px] tabular-nums text-muted-foreground">{q.timestamp}</span>}
          <span className={cx("min-w-0 border-l-2 pl-2 text-[12px] leading-relaxed text-ink", q.role === "violating" ? "border-red-500" : "border-line")}>{q.quote}</span>
        </li>
      ))}
    </ul>
  );
}
