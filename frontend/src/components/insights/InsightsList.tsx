// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { ArrowDown, X } from "lucide-react";
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { fmtRelative, plural } from "../../lib/format";
import { useCanEdit } from "../../lib/auth";
import type { FacetMap, MapPoint } from "../../lib/insightsTypes";
import { cx } from "../ui";

export type Sort = "conversations" | "failed";

/** The id of the last row, for conversations that fit no group clearly. */
export const NOT_CLEAR = "none";

const PAGE = 40;

export interface InsightRow {
  id: string;
  name: string;
  hint: string;
  count: number;
  /** Conversations judged passed or failed. */
  scored: number;
  failed: number;
  /** Of `count`, conversations that gave no answer (only the Not clear row has any); they have no conversation to open. */
  noAnswer: number;
}

/** Failed over passed plus failed; null when nothing was judged. */
export const failedShare = (r: Pick<InsightRow, "scored" | "failed">): number | null => (r.scored > 0 ? r.failed / r.scored : null);

/** What the rows add up to, and what shares are of: conversations on the map plus those that gave no answer. Read but not grouped yet (`unplaced`) is in no row. */
export const listed = (data: FacetMap): number => data.totals.items + data.totals.unanswered;

/** "12%", "<1%" for a small share that is not none, "–" when there is no share. */
export function pct(share: number | null): string {
  if (share === null) return "–";
  if (share > 0 && share < 0.005) return "<1%";
  return `${Math.round(share * 100)}%`;
}

const byName = (a: InsightRow, b: InsightRow) => a.name.localeCompare(b.name);

/** The groups, ranked, then "Not clear" last whatever the sort. */
export function rankRows(data: FacetMap, sort: Sort): InsightRow[] {
  const noAnswer = data.totals.unanswered;
  const groups: InsightRow[] = data.groups.map((g) => ({
    id: String(g.no),
    name: g.label,
    // an unnamed group is already labelled by its words: repeating them says nothing
    hint: g.description || (g.name ? g.keywords.slice(0, 5).join(", ") : ""),
    count: g.count,
    scored: g.scored,
    failed: g.failed,
    noAnswer: 0,
  }));
  const listed = groups.filter((g) => g.count > 0);
  listed.sort((a, b) => {
    if (sort === "failed") {
      const x = failedShare(a);
      const y = failedShare(b);
      if (x === null && y !== null) return 1;
      if (y === null && x !== null) return -1;
      if (x !== null && y !== null && x !== y) return y - x;
    } else if (a.count !== b.count) return b.count - a.count;
    return byName(a, b);
  });
  if (data.totals.none + noAnswer > 0) {
    // judged and failed come from the server's totals over every conversation of the row, never from the dots (there may be fewer dots)
    listed.push({
      id: NOT_CLEAR,
      name: "Not clear",
      hint: noAnswer > 0 ? "No answer, or too far from every group to belong to one" : "Too far from every group to belong to one",
      count: data.totals.none + noAnswer,
      scored: data.totals.unclear_judged,
      failed: data.totals.unclear_failed,
      noAnswer,
    });
  }
  return listed;
}

function Result({ ok }: { ok: boolean | null }) {
  if (ok === true) return <Badge variant="success">Passed</Badge>;
  if (ok === false) return <Badge variant="destructive">Failed</Badge>;
  return <Badge variant="outline">Not scored</Badge>;
}

function Panel({ row, rows, share, agentName, onClose, panelRef }: { row: InsightRow; rows: MapPoint[]; share: number | null; agentName: (id: number | null) => string; onClose: () => void; panelRef: React.RefObject<HTMLElement | null> }) {
  const [limit, setLimit] = useState(PAGE);
  useEffect(() => setLimit(PAGE), [row.id]);
  const noAnswer = row.noAnswer;
  // conversations of this row that are counted but have no dot: the answer holds only the newest MAX_POINTS dots
  const missing = row.count - noAnswer - rows.length;
  return (
    <aside
      ref={panelRef}
      tabIndex={-1}
      data-testid="insights-panel"
      data-id={row.id}
      aria-label={`Conversations: ${row.name}`}
      className={cx(
        "card flex min-h-0 flex-col overflow-hidden outline-none",
        "max-[1440px]:fixed max-[1440px]:inset-y-0 max-[1440px]:right-0 max-[1440px]:z-40 max-[1440px]:w-[min(440px,100vw)] max-[1440px]:rounded-none max-[1440px]:shadow-2xl",
        "min-[1440px]:sticky min-[1440px]:top-4 min-[1440px]:max-h-[calc(100vh-2rem)] min-[1440px]:self-start",
      )}
    >
      <header className="border-b border-line px-4 py-3">
        <div className="flex items-start justify-between gap-2">
          <h2 className="line-clamp-3 min-w-0 break-words text-[15px] font-semibold leading-snug tracking-[-0.01em] text-ink" title={row.name}>
            {row.name}
          </h2>
          <Button variant="ghost" size="icon" data-testid="insights-panel-close" aria-label="Close" title="Close (Esc)" onClick={onClose} className="-mr-1 -mt-1">
            <X />
          </Button>
        </div>
        {row.hint && <p className="mt-1 line-clamp-4 text-[12.5px] leading-snug text-zinc-600">{row.hint}</p>}
        <p className="mt-2 text-[12.5px] text-zinc-600">
          {plural(row.count, "conversation")}
          {share !== null && ` · ${pct(share)} of the list`}
          {row.scored > 0 ? ` · ${row.failed.toLocaleString()} failed of ${row.scored.toLocaleString()} judged` : " · None judged yet"}
        </p>
      </header>
      <ul className="scroll-thin min-h-0 flex-1 overflow-y-auto" data-testid="insights-panel-list">
        {rows.slice(0, limit).map((p) => (
          <li key={p.id} data-testid="insights-conversation" data-call-id={p.id} className="border-b border-line last:border-0">
            <Link to={`/calls/${p.id}`} className="block px-4 py-2.5 hover:bg-zinc-50">
              <p className="line-clamp-3 text-[13px] leading-snug text-ink">{p.text || p.ext || `Conversation ${p.id}`}</p>
              <div className="mt-1.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-[11.5px] text-zinc-500">
                <Result ok={p.ok} />
                {p.ext && <span className="max-w-[160px] truncate font-mono">{p.ext}</span>}
                {agentName(p.agent_id) && <span className="max-w-[140px] truncate">{agentName(p.agent_id)}</span>}
                {p.at && <span>{fmtRelative(p.at)}</span>}
              </div>
            </Link>
          </li>
        ))}
        {rows.length === 0 && missing <= 0 && noAnswer === 0 && <li className="px-4 py-6 text-center text-[12.5px] text-zinc-500">No conversations here in this view.</li>}
        {missing > 0 && (
          <li data-testid="insights-panel-partial" className="px-4 py-3 text-[12px] leading-snug text-zinc-500">
            This list holds only the newest {rows.length.toLocaleString()} of the {(row.count - noAnswer).toLocaleString()} conversations in this row. The other {missing.toLocaleString()} are counted but not listed.
          </li>
        )}
        {row.id === NOT_CLEAR && noAnswer > 0 && <li className="px-4 py-3 text-[12px] leading-snug text-zinc-500">{plural(noAnswer, "conversation")} gave no answer to this question, so there is nothing to show for {noAnswer === 1 ? "it" : "them"}.</li>}
      </ul>
      {rows.length > limit && (
        <Button variant="ghost" className="rounded-none border-t border-line" onClick={() => setLimit(limit + PAGE * 2)}>
          Show more ({(rows.length - limit).toLocaleString()} left)
        </Button>
      )}
    </aside>
  );
}

/** True while the panel lies over the list: below 1440 px wide, as the panel's `max-[1440px]` classes are. */
function useOverlay(): boolean {
  const query = "(min-width: 1440px)";
  const [beside, setBeside] = useState(() => window.matchMedia(query).matches);
  useEffect(() => {
    const m = window.matchMedia(query);
    const change = () => setBeside(m.matches);
    change();
    m.addEventListener("change", change);
    return () => m.removeEventListener("change", change);
  }, []);
  return !beside;
}

/** The ranked list: what customers ask for, with the conversations of the opened row beside it. */
export function InsightsList({
  data,
  sort,
  onSort,
  open,
  onOpen,
  agentName,
  periodLabel,
}: {
  data: FacetMap;
  sort: Sort;
  onSort: (s: Sort) => void;
  /** The id of the opened row, from the address. */
  open: string | null;
  onOpen: (id: string | null) => void;
  agentName: (id: number | null) => string;
  /** "in the last 7 days", or "" for all time. */
  periodLabel: string;
}) {
  const rows = useMemo(() => rankRows(data, sort), [data, sort]);
  const read = listed(data);
  const opened = rows.find((r) => r.id === open) ?? null;
  const panelRef = useRef<HTMLElement | null>(null);
  const rowRefs = useRef(new Map<string, HTMLButtonElement>());
  const canEdit = useCanEdit();
  const overlay = useOverlay();
  const byUser = useRef(false);

  const conversations = useMemo(() => {
    if (!opened) return [];
    return data.points.filter((p) => (opened.id === NOT_CLEAR ? p.fit === "none" : p.fit !== "none" && String(p.g) === opened.id));
  }, [data, opened]);

  const backTo = useRef<string | null>(null);
  const close = () => {
    backTo.current = open;
    onOpen(null);
  };
  const closeRef = useRef(close);
  closeRef.current = close;

  // a person who opens a row lands in its panel; a row opened by the address does not take focus. Closing goes back to the
  // row once the panel is gone: until then the list behind it is inert and refuses focus
  const openedId = opened?.id ?? null;
  // layout effects, both: a key pressed the moment the panel is drawn, or gone, already finds them done
  useLayoutEffect(() => {
    if (openedId && byUser.current) panelRef.current?.focus();
    if (!openedId && backTo.current) rowRefs.current.get(backTo.current)?.focus();
    byUser.current = false;
    backTo.current = null;
  }, [openedId]);

  useLayoutEffect(() => {
    if (!openedId) return;
    const onKey = (e: globalThis.KeyboardEvent) => {
      if (e.key !== "Escape" || e.defaultPrevented) return;
      if (document.querySelector('[role="dialog"]')) return;
      closeRef.current();
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [openedId]);

  const pick = (id: string) => {
    byUser.current = id !== open;
    onOpen(id === open ? null : id);
  };

  return (
    // a click on the covered list lands here, as the list is inert: it closes the panel
    <div className={cx("grid items-start gap-4", opened && "min-[1440px]:grid-cols-[minmax(0,1fr)_400px]")} onClick={(e) => opened && overlay && e.target === e.currentTarget && close()}>
      <section className="card min-w-0" inert={!!opened && overlay}>
        <p data-testid="insights-coverage" className="border-b border-line px-4 py-2.5 text-[12.5px] text-zinc-600">
          Read {plural(read + data.totals.unplaced, "conversation")}
          {periodLabel} for this question.
          {data.totals.unplaced > 0 && ` ${data.totals.unplaced.toLocaleString()} of them ${data.totals.unplaced === 1 ? "is" : "are"} not grouped yet and ${data.totals.unplaced === 1 ? "is" : "are"} not in the list below.${canEdit ? ` Rebuild the groups to place ${data.totals.unplaced === 1 ? "it" : "them"}.` : ""}`}
        </p>
        {rows.length === 0 ? (
          <p className="px-4 py-10 text-center text-[13px] text-zinc-500">No conversations match this view. Try another agent or a longer time range.</p>
        ) : (
          <div className="tbl-scroll">
            <table className="tbl" data-testid="insights-list" aria-label="What customers ask for">
              <thead>
                <tr>
                  <th scope="col">What they ask for</th>
                  <th scope="col" className="text-right" aria-sort={sort === "conversations" ? "descending" : "none"}>
                    <Button variant="ghost" size="sm" data-testid="insights-sort-conversations" aria-pressed={sort === "conversations"} onClick={() => onSort("conversations")} className={cx("-mr-2.5", sort === "conversations" && "text-ink")} title="Most conversations first">
                      {sort === "conversations" && <ArrowDown />}
                      Conversations
                    </Button>
                  </th>
                  <th scope="col" className="text-right" title="Share of the conversations read and grouped for this question">
                    Share
                  </th>
                  <th scope="col" className="text-right" aria-sort={sort === "failed" ? "descending" : "none"}>
                    <Button variant="ghost" size="sm" data-testid="insights-sort-failed" aria-pressed={sort === "failed"} onClick={() => onSort("failed")} className={cx("-mr-2.5", sort === "failed" && "text-ink")} title="Failed over passed plus failed, highest first">
                      {sort === "failed" && <ArrowDown />}
                      Failed %
                    </Button>
                  </th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => {
                  const failed = failedShare(r);
                  return (
                    <tr key={r.id} className={cx("row-link", opened?.id === r.id && "bg-zinc-50")} data-testid="insights-row" data-id={r.id} onClick={() => pick(r.id)}>
                      <td className="w-full max-w-0">
                        <Button
                          variant="link"
                          ref={(el: HTMLButtonElement | null) => {
                            if (el) rowRefs.current.set(r.id, el);
                            else rowRefs.current.delete(r.id);
                          }}
                          aria-expanded={opened?.id === r.id}
                          data-testid="insights-row-open"
                          title={r.name}
                          className="h-auto min-w-0 max-w-full justify-start p-0 text-left font-medium text-ink hover:no-underline"
                        >
                          <span className="truncate">{r.name}</span>
                        </Button>
                        {r.hint && (
                          <div className="truncate text-[12px] text-zinc-500" title={r.hint}>
                            {r.hint}
                          </div>
                        )}
                      </td>
                      <td className="num text-right" data-testid="insights-row-count">
                        {r.count.toLocaleString()}
                      </td>
                      <td className="num text-right text-zinc-600" data-testid="insights-row-share">
                        {read > 0 ? pct(r.count / read) : "–"}
                      </td>
                      <td className="num text-right" data-testid="insights-row-failed" title={failed === null ? "None of these conversations was judged" : `${r.failed.toLocaleString()} failed of ${r.scored.toLocaleString()} judged`}>
                        {failed === null ? <span className="text-zinc-400">–</span> : pct(failed)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
        {data.totals.shown < data.totals.items && <p className="border-t border-line px-4 py-2 text-[12px] text-zinc-600">Showing the newest {data.totals.shown.toLocaleString()} of {data.totals.items.toLocaleString()} conversations in the panel; the counts cover all of them.</p>}
      </section>
      {opened && <Panel row={opened} rows={conversations} share={read > 0 ? opened.count / read : null} agentName={agentName} onClose={close} panelRef={panelRef} />}
    </div>
  );
}
