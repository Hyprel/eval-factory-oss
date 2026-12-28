import { ChevronDown, ChevronRight, Search, X } from "lucide-react";
import type { MapGroup, Selection } from "../../lib/insightsTypes";
import { cx } from "../ui";

export interface ListGroup extends MapGroup {
  /** Colour of the dot in front of the row. */
  dotColour: string;
  /** Items of the group that match the search box; null when nothing is typed. */
  matches: number | null;
}

/** The numbered list of groups on the left of the map: search, expand to sub-groups, click to pick. */
export function GroupList({
  title,
  groups,
  selection,
  onSelect,
  open,
  onToggle,
  onCollapseAll,
  query,
  onQuery,
  noGroup,
  showFailed,
}: {
  title: string;
  groups: ListGroup[];
  selection: Selection;
  onSelect: (s: Selection) => void;
  open: Set<number>;
  onToggle: (no: number) => void;
  onCollapseAll: () => void;
  query: string;
  onQuery: (q: string) => void;
  /** Items that fit no group, listed as a last row. */
  noGroup: number;
  showFailed: boolean;
}) {
  const picked = selection?.kind === "group" ? selection : null;
  const shown = groups.filter((g) => g.matches === null || g.matches > 0);
  return (
    <section className="card flex min-h-0 flex-1 flex-col">
      <header className="border-b border-line px-3.5 pb-3 pt-3">
        <div className="flex items-baseline justify-between gap-2">
          <h2 className="truncate text-[14px] font-semibold tracking-[-0.01em] text-ink">{title}</h2>
          {open.size > 0 && (
            <button type="button" className="shrink-0 text-[12px] text-link hover:underline" onClick={onCollapseAll}>
              Collapse all
            </button>
          )}
        </div>
        <div className="relative mt-2.5">
          <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-zinc-400" />
          <input className="ctl !py-1.5 !pl-8 !pr-7 !text-[13px]" placeholder="Find a group or need" value={query} onChange={(e) => onQuery(e.target.value)} aria-label="Find a group or need" />
          {query && (
            <button type="button" className="absolute right-1.5 top-1/2 flex h-5 w-5 -translate-y-1/2 items-center justify-center rounded text-zinc-400 hover:bg-zinc-100 hover:text-ink" aria-label="Clear the search" onClick={() => onQuery("")}>
              <X className="h-3 w-3" />
            </button>
          )}
        </div>
      </header>
      <ol className="scroll-thin min-h-0 flex-1 overflow-y-auto py-1.5">
        {shown.length === 0 && <li className="px-3.5 py-6 text-center text-[12.5px] text-zinc-500">{query ? "Nothing matches. Try another word." : "No groups in this view."}</li>}
        {shown.map((g) => {
          const isOpen = open.has(g.no);
          const active = picked?.no === g.no;
          const failed = g.scored ? g.failed / g.scored : 0;
          return (
            <li key={g.no}>
              <div className={cx("group mx-1.5 flex items-center rounded-md", active && !picked?.sub ? "bg-zinc-100" : "hover:bg-zinc-50")}>
                <button
                  type="button"
                  disabled={g.subs.length === 0}
                  aria-label={isOpen ? "Hide sub-groups" : "Show sub-groups"}
                  aria-expanded={g.subs.length ? isOpen : undefined}
                  onClick={() => onToggle(g.no)}
                  className="flex h-8 w-6 shrink-0 items-center justify-center text-zinc-400 hover:text-ink disabled:opacity-0"
                >
                  {isOpen ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
                </button>
                <button type="button" onClick={() => onSelect(active && !picked?.sub ? null : { kind: "group", no: g.no })} className="flex min-w-0 flex-1 items-center gap-2 py-1.5 pr-2.5 text-left" title={g.description || g.keywords.join(" / ")}>
                  <span className="w-4 shrink-0 text-right text-[11.5px] tabular-nums text-zinc-400">{g.no}</span>
                  <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: g.dotColour }} />
                  <span className={cx("min-w-0 flex-1 truncate text-[13px]", active ? "font-medium text-ink" : "text-zinc-800")}>{g.label}</span>
                  {showFailed && g.scored > 0 && failed > 0 && <span className="shrink-0 text-[11.5px] tabular-nums text-red-700">{Math.round(failed * 100)}% failed</span>}
                  <span className="shrink-0 text-[12px] tabular-nums text-zinc-500">{g.matches !== null ? `${g.matches} of ${g.count.toLocaleString()}` : g.count.toLocaleString()}</span>
                </button>
              </div>
              {isOpen && g.subs.length > 0 && (
                <ol className="mb-1 ml-[34px] mr-1.5 border-l border-line">
                  {g.subs.map((s) => {
                    const on = active && picked?.sub === s.no;
                    return (
                      <li key={s.no}>
                        <button
                          type="button"
                          onClick={() => onSelect(on ? { kind: "group", no: g.no } : { kind: "group", no: g.no, sub: s.no })}
                          className={cx("flex w-full items-center gap-2 rounded-r-md py-1 pl-3 pr-2.5 text-left", on ? "bg-zinc-100" : "hover:bg-zinc-50")}
                          title={s.keywords.join(" / ")}
                        >
                          <span className={cx("min-w-0 flex-1 truncate text-[12.5px]", on ? "font-medium text-ink" : "text-zinc-600")}>{s.label}</span>
                          <span className="shrink-0 text-[11.5px] tabular-nums text-zinc-400">{s.count.toLocaleString()}</span>
                        </button>
                      </li>
                    );
                  })}
                </ol>
              )}
            </li>
          );
        })}
        {noGroup > 0 && !query && (
          <li className="mt-1 border-t border-line pt-1">
            <button
              type="button"
              onClick={() => onSelect(selection?.kind === "fit" && selection.fit === "none" ? null : { kind: "fit", fit: "none" })}
              className={cx("mx-1.5 flex w-[calc(100%-12px)] items-center gap-2 rounded-md py-1.5 pl-6 pr-2.5 text-left", selection?.kind === "fit" && selection.fit === "none" ? "bg-zinc-100" : "hover:bg-zinc-50")}
            >
              <span className="w-4 shrink-0" />
              <svg width="11" height="11" className="shrink-0 text-zinc-500" aria-hidden="true">
                <path d="M5.5 1 10 5.5 5.5 10 1 5.5Z" fill="none" stroke="currentColor" strokeWidth="1.3" />
              </svg>
              <span className="min-w-0 flex-1 truncate text-[13px] text-zinc-700">Fits no group</span>
              <span className="shrink-0 text-[12px] tabular-nums text-zinc-500">{noGroup.toLocaleString()}</span>
            </button>
          </li>
        )}
      </ol>
    </section>
  );
}
