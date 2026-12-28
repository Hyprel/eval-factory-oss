import { ArrowLeft, ArrowUpRight, Crosshair, X } from "lucide-react";
import { type ReactNode, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { fmtRelative, plural } from "../../lib/format";
import type { FacetMap, MapPoint, Selection } from "../../lib/insightsTypes";
import { Pill, cx } from "../ui";
import type { ListGroup } from "./GroupList";

const PAGE = 40;

function Tile({ label, value }: { label: string; value: number }) {
  return (
    <div className="min-w-0 bg-panel px-2.5 py-2.5">
      <div className="kicker whitespace-nowrap !text-[10px]">{label}</div>
      <div className="font-display mt-1.5 truncate text-[22px] font-semibold leading-none tracking-[-0.03em] text-ink">{value.toLocaleString()}</div>
    </div>
  );
}

function Bars({ rows, onPick }: { rows: { key: string; label: string; count: number; colour: string; onClick: () => void }[]; onPick?: boolean }) {
  const max = Math.max(1, ...rows.map((r) => r.count));
  return (
    <ul className="space-y-1.5">
      {rows.map((r) => (
        <li key={r.key}>
          <button type="button" onClick={r.onClick} disabled={!onPick} className="group block w-full text-left">
            <div className="flex items-baseline justify-between gap-2 text-[12.5px]">
              <span className="min-w-0 truncate text-zinc-700 group-hover:text-ink">{r.label}</span>
              <span className="shrink-0 tabular-nums text-zinc-500">{r.count.toLocaleString()}</span>
            </div>
            <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-zinc-100">
              <div className="h-full rounded-full" style={{ width: `${Math.max(2, (r.count / max) * 100)}%`, background: r.colour }} />
            </div>
          </button>
        </li>
      ))}
    </ul>
  );
}

function Verdict({ ok }: { ok: boolean | null }) {
  if (ok === true) return <span className="inline-flex items-center gap-1 text-emerald-700"><span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />Passed</span>;
  if (ok === false) return <span className="inline-flex items-center gap-1 text-red-700"><span className="h-1.5 w-1.5 rounded-full bg-red-500" />Failed</span>;
  return <span className="text-zinc-400">Not scored</span>;
}

function ConversationRow({ p, agent, note, active, onLocate }: { p: MapPoint; agent: string; note?: string | null; active: boolean; onLocate: () => void }) {
  return (
    <li className={cx("group relative border-b border-line last:border-0", active && "bg-zinc-50")}>
      <Link to={`/calls/${p.id}`} className="block px-3.5 py-2.5 pr-9 hover:bg-zinc-50" title="Open the conversation">
        <p className="line-clamp-3 text-[12.5px] leading-snug text-ink">{p.text}</p>
        {note && <p className="mt-1 truncate text-[11.5px] text-zinc-500">{note}</p>}
        <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[11.5px] text-zinc-500">
          <Verdict ok={p.ok} />
          {agent && <span className="max-w-[140px] truncate">{agent}</span>}
          {p.at && <span>{fmtRelative(p.at)}</span>}
          {p.fit === "loose" && <span className="text-amber-700">loose fit</span>}
          {p.new && <span className="text-link">new</span>}
        </div>
      </Link>
      <button type="button" onClick={onLocate} title="Show on the map" aria-label="Show on the map" className="absolute right-2 top-2 flex h-6 w-6 items-center justify-center rounded text-zinc-400 hover:bg-zinc-100 hover:text-ink">
        <Crosshair className="h-3.5 w-3.5" />
      </button>
    </li>
  );
}

function Section({ title, aside, children }: { title: string; aside?: ReactNode; children: ReactNode }) {
  return (
    <div className="border-t border-line px-3.5 py-3">
      <div className="mb-2 flex items-baseline justify-between gap-2">
        <div className="kicker">{title}</div>
        {aside}
      </div>
      {children}
    </div>
  );
}

/** The right-hand panel: the whole map in numbers, or the conversations behind what is picked. */
export function DetailPanel({
  data,
  groups,
  listTitle,
  selection,
  onSelect,
  rows,
  focus,
  onFocus,
  agentName,
  noteFor,
  describeFit,
  search,
}: {
  /** What is typed in the search box; with nothing picked, the panel lists what matches it. */
  search: string;
  data: FacetMap;
  groups: ListGroup[];
  listTitle: string;
  selection: Selection;
  onSelect: (s: Selection) => void;
  /** Conversations behind the selection, newest first. */
  rows: MapPoint[];
  focus: MapPoint | null;
  onFocus: (p: MapPoint | null, locate?: boolean) => void;
  agentName: (id: number | null) => string;
  /** A second line under a conversation, e.g. its answer to the facet the map is coloured by. */
  noteFor?: (p: MapPoint) => string | null;
  describeFit: (p: MapPoint) => string;
}) {
  const [limit, setLimit] = useState(PAGE);
  const selectionKey = JSON.stringify(selection);
  useEffect(() => setLimit(PAGE), [selectionKey]);

  const group = selection?.kind === "group" ? groups.find((g) => g.no === selection.no) : undefined;
  const sub = group && selection?.kind === "group" && selection.sub ? group.subs.find((s) => s.no === selection.sub) : undefined;
  const t = data.totals;
  const map = data.map;

  const focusCard = focus && (
    <div className="border-b border-line bg-zinc-50 px-3.5 py-3">
      <div className="flex items-start justify-between gap-2">
        <div className="kicker">Picked conversation</div>
        <button type="button" onClick={() => onFocus(null)} aria-label="Clear the picked conversation" className="-mr-1 -mt-1 flex h-6 w-6 items-center justify-center rounded text-zinc-400 hover:bg-zinc-100 hover:text-ink">
          <X className="h-3.5 w-3.5" />
        </button>
      </div>
      <p className="mt-1.5 text-[13px] leading-snug text-ink">{focus.text}</p>
      {noteFor?.(focus) && <p className="mt-1 text-[12px] text-zinc-500">{noteFor(focus)}</p>}
      <div className="mt-1.5 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[11.5px] text-zinc-500">
        <Verdict ok={focus.ok} />
        {agentName(focus.agent_id) && <span>{agentName(focus.agent_id)}</span>}
        {focus.at && <span>{fmtRelative(focus.at)}</span>}
      </div>
      <p className="mt-1.5 text-[12px] leading-snug text-zinc-600">{describeFit(focus)}</p>
      <Link to={`/calls/${focus.id}`} className="mt-2 inline-flex items-center gap-1 text-[12.5px] font-medium text-link hover:underline">
        Open the conversation <ArrowUpRight className="h-3.5 w-3.5" />
      </Link>
    </div>
  );

  const list = (
    <>
      <ul>
        {rows.slice(0, limit).map((p) => (
          <ConversationRow key={p.id} p={p} agent={agentName(p.agent_id)} note={noteFor?.(p)} active={focus?.id === p.id} onLocate={() => onFocus(p, true)} />
        ))}
      </ul>
      {rows.length > limit && (
        <button type="button" onClick={() => setLimit(limit + PAGE * 2)} className="w-full border-t border-line py-2 text-[12.5px] text-link hover:bg-zinc-50">
          Show more ({(rows.length - limit).toLocaleString()} left)
        </button>
      )}
      {rows.length === 0 && <p className="px-3.5 py-6 text-center text-[12.5px] text-zinc-500">No conversations here in this view.</p>}
    </>
  );

  if (selection || search) {
    const failed = group && group.scored ? (sub ? sub.failed / Math.max(sub.scored, 1) : group.failed / group.scored) : null;
    return (
      <section className="card flex min-h-0 flex-1 flex-col overflow-hidden">
        {focusCard}
        <header className="px-3.5 pb-3 pt-3">
          {selection && (
            <button type="button" onClick={() => onSelect(sub && group ? { kind: "group", no: group.no } : null)} className="mb-2 inline-flex items-center gap-1 text-[12px] text-zinc-500 hover:text-ink">
              <ArrowLeft className="h-3.5 w-3.5" />
              {sub && group ? group.label : "Whole map"}
            </button>
          )}
          {group ? (
            <>
              <div className="flex items-start gap-2">
                <span className="mt-[5px] h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: group.dotColour }} />
                <h2 className="min-w-0 text-[15px] font-semibold leading-snug tracking-[-0.01em] text-ink">
                  <span className="mr-1.5 font-normal tabular-nums text-zinc-400">{sub ? `${group.no}.${sub.no}` : group.no}</span>
                  {sub ? sub.label : group.label}
                </h2>
              </div>
              {!sub && group.description && <p className="mt-1.5 text-[12.5px] leading-relaxed text-zinc-600">{group.description}</p>}
              <div className="mt-2 flex flex-wrap gap-1">
                {(sub ?? group).keywords.map((k) => (
                  <span key={k} className="chip">
                    {k}
                  </span>
                ))}
              </div>
              <div className="mt-2.5 flex flex-wrap items-center gap-1.5">
                <Pill tone="grey">{plural((sub ?? group).count, "conversation")}</Pill>
                {(sub ?? group).loose > 0 && <Pill tone="amber">{(sub ?? group).loose} loose fit</Pill>}
                {failed !== null && failed > 0 && <Pill tone="red">{Math.round(failed * 100)}% failed</Pill>}
                {(sub ?? group).new > 0 && <Pill tone="accent">{(sub ?? group).new} new</Pill>}
              </div>
            </>
          ) : selection?.kind === "fit" ? (
            <>
              <h2 className="text-[15px] font-semibold tracking-[-0.01em] text-ink">{selection.fit === "none" ? "Fits no group" : "Loose fit"}</h2>
              <p className="mt-1.5 text-[12.5px] leading-relaxed text-zinc-600">
                {selection.fit === "none"
                  ? "These are too far from every group to belong to one. If more like them arrive, rebuilding the map will give them a group of their own."
                  : "These sit at the edge of their group: close enough to join it, different enough to be worth reading."}
              </p>
            </>
          ) : (
            <>
              <h2 className="text-[15px] font-semibold tracking-[-0.01em] text-ink">Matches for “{search}”</h2>
              <p className="mt-1.5 text-[12.5px] text-zinc-600">{plural(rows.length, "conversation")} on the map. The rest are faded.</p>
            </>
          )}
        </header>
        <div className="scroll-thin min-h-0 flex-1 overflow-y-auto">
          {group && !sub && group.subs.length > 0 && (
            <Section title="Sub-groups">
              <Bars onPick rows={group.subs.map((s) => ({ key: String(s.no), label: s.label, count: s.count, colour: group.dotColour, onClick: () => onSelect({ kind: "group", no: group.no, sub: s.no }) }))} />
            </Section>
          )}
          <div className="border-t border-line">
            <div className="kicker px-3.5 pb-1 pt-3">Conversations</div>
            {list}
          </div>
        </div>
      </section>
    );
  }

  const biggest = [...groups].sort((a, b) => b.count - a.count).slice(0, 6);
  return (
    <section className="card flex min-h-0 flex-1 flex-col overflow-hidden">
      {focusCard}
      <header className="px-3.5 pb-3 pt-3">
        <h2 className="text-[14px] font-semibold tracking-[-0.01em] text-ink">Whole map</h2>
        <div className="stat-bar mt-2.5 grid grid-cols-3 rounded-lg shadow-none">
          <Tile label="Items" value={t.items} />
          <Tile label="Groups" value={t.groups} />
          <Tile label="Sub-groups" value={t.subs} />
        </div>
      </header>
      <div className="scroll-thin min-h-0 flex-1 overflow-y-auto">
        <Section title={`Biggest groups · ${listTitle}`}>
          {biggest.length ? (
            <Bars onPick rows={biggest.map((g) => ({ key: String(g.no), label: g.label, count: g.count, colour: g.dotColour, onClick: () => onSelect({ kind: "group", no: g.no }) }))} />
          ) : (
            <p className="text-[12.5px] text-zinc-500">No groups in this view.</p>
          )}
        </Section>
        <Section title="Worth a second look">
          {t.loose + t.none === 0 ? (
            <p className="text-[12.5px] leading-relaxed text-zinc-600">Every item sits comfortably in its group.</p>
          ) : (
            <p className="text-[12.5px] leading-relaxed text-zinc-600">
              {t.loose > 0 && (
                <>
                  <button type="button" className="font-medium text-link hover:underline" onClick={() => onSelect({ kind: "fit", fit: "loose" })}>
                    {plural(t.loose, "item")}
                  </button>{" "}
                  {t.loose === 1 ? "is" : "are"} a loose fit for {t.loose === 1 ? "its" : "their"} group
                </>
              )}
              {t.loose > 0 && t.none > 0 && " and "}
              {t.none > 0 && (
                <>
                  <button type="button" className="font-medium text-link hover:underline" onClick={() => onSelect({ kind: "fit", fit: "none" })}>
                    {plural(t.none, "item")}
                  </button>{" "}
                  {t.none === 1 ? "fits" : "fit"} no group
                </>
              )}
              . They are where new or unusual requests show up first.
            </p>
          )}
          {t.new > 0 && <p className="mt-1.5 text-[12.5px] leading-relaxed text-zinc-600">{plural(t.new, "conversation")} arrived after the map was built and {t.new === 1 ? "was" : "were"} placed in the nearest group.</p>}
        </Section>
        {map && (
          <div className="border-t border-line px-3.5 py-3 text-[11.5px] leading-relaxed text-zinc-500">
            Built {fmtRelative(map.built_at)} from {plural(map.items_at_build, "conversation")}. Grouped on this machine.{" "}
            {map.named_by ? (
              <>
                Groups named by <span className="text-[11px]">{map.named_by}</span>.
              </>
            ) : (
              "Groups are labelled with their most telling words."
            )}
          </div>
        )}
      </div>
    </section>
  );
}
