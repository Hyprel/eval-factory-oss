// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// The project's append-only, hash-chained audit ledger (backend/app/services/sor_ledger.py): read it and check it.
import { keepPreviousData, useMutation, useQuery } from "@tanstack/react-query";
import { ChevronDown, ChevronRight, ShieldCheck } from "lucide-react";
import { Fragment, useDeferredValue, useState } from "react";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { TogglePill } from "@/components/ui/toggle-pill";
import { CopyButton, EmptyState, ErrorNote, Page, PageHeader, QueryState, SearchInput, StatGroup, TableSkeleton, cx } from "../components/ui";
import type { components } from "../lib/api.gen";
import { get, post } from "../lib/api";
import { useCanEdit } from "../lib/auth";
import { fmtDateTime, fmtNumber, fmtRelative, humanize, plural } from "../lib/format";

type Event = components["schemas"]["SorAuditEventRow"];
type EventList = components["schemas"]["SorEventList"];
type Summary = components["schemas"]["SorSummary"];
type Verification = components["schemas"]["Verification"];

const PAGE = 50;
const CATEGORIES = [
  { id: "", key: "all", label: "All" },
  { id: "auth", key: "auth", label: "Sign-in and keys" },
  { id: "configuration", key: "configuration", label: "Configuration" },
  { id: "evaluation", key: "evaluation", label: "Evaluation" },
  { id: "governance", key: "governance", label: "Governance" },
  { id: "ingestion", key: "ingestion", label: "Ingestion" },
];

const actorName = (e: Event) => e.actor_email || (e.actor_type === "api_key" ? `API key ${e.actor_id}` : e.actor_type === "system" ? "System" : (e.actor_id ?? "Unknown"));

const shown = (value: unknown) => (value === undefined ? "" : typeof value === "string" ? value : JSON.stringify(value, null, 2));

/** The fields that differ, each as it was and as it became. */
function Diff({ before, after }: { before: Event["before_state"]; after: Event["after_state"] }) {
  const keys = [...new Set([...Object.keys(before ?? {}), ...Object.keys(after ?? {})])].filter(
    (k) => !before || !after || JSON.stringify(before[k]) !== JSON.stringify(after[k]),
  );
  if (keys.length === 0) return <p className="text-[12.5px] text-zinc-500">{before || after ? "No field changed." : "No before or after was recorded for this event."}</p>;
  const side = (state: Event["before_state"], key: string, label: string) =>
    state && key in state ? (
      <div className="min-w-0">
        <span className="mr-1.5 text-[11px] text-zinc-500">{label}</span>
        <span className="whitespace-pre-wrap break-words font-mono text-[11.5px] text-ink [overflow-wrap:anywhere]">{shown(state[key])}</span>
      </div>
    ) : (
      <div className="text-[11.5px] text-zinc-400">{label}: none</div>
    );
  return (
    <dl className="max-h-[360px] overflow-y-auto rounded-lg border border-line">
      {keys.map((key) => (
        <div key={key} className="grid grid-cols-1 gap-1 border-b border-line px-3 py-2 last:border-0 md:grid-cols-[140px_minmax(0,1fr)_minmax(0,1fr)] md:gap-3">
          <dt className="truncate text-[12px] font-medium text-ink" title={key}>{key}</dt>
          <dd className="min-w-0">{side(before, key, "Before")}</dd>
          <dd className="min-w-0">{side(after, key, "After")}</dd>
        </div>
      ))}
    </dl>
  );
}

function Hash({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-start gap-2 text-[12px]">
      <span className="w-[86px] shrink-0 text-zinc-500">{label}</span>
      <code className="min-w-0 break-all font-mono text-[11.5px] text-ink">{value}</code>
    </div>
  );
}

function Detail({ e }: { e: Event }) {
  return (
    <div data-testid="sor-event-detail" className="space-y-3 py-2">
      <div data-testid="sor-diff">
        <Diff before={e.before_state} after={e.after_state} />
      </div>
      <div className="space-y-1">
        <Hash label="Entry hash" value={e.entry_hash} />
        <Hash label="Previous hash" value={e.prev_hash} />
        <Hash label="Client IP" value={e.client_ip ?? "not recorded"} />
        {e.request_id && <Hash label="Request id" value={e.request_id} />}
        <Hash label="Actor" value={[actorName(e), e.actor_role].filter(Boolean).join(" · ")} />
      </div>
    </div>
  );
}

function EventRow({ e, open, onToggle }: { e: Event; open: boolean; onToggle: () => void }) {
  const Chevron = open ? ChevronDown : ChevronRight;
  return (
    <Fragment>
      <tr data-testid="sor-event-row" data-seq={e.seq} className="cursor-pointer" onClick={onToggle}>
        <td className="w-8 !pr-0">
          <Button variant="ghost" size="icon" aria-expanded={open} aria-label={`Entry ${e.seq} details`} onClick={(ev) => { ev.stopPropagation(); onToggle(); }}>
            <Chevron />
          </Button>
        </td>
        <td className="num hidden whitespace-nowrap text-zinc-500 sm:table-cell">{e.seq}</td>
        <td className="hidden whitespace-nowrap text-zinc-600 md:table-cell" title={fmtDateTime(e.occurred_at)}>{fmtRelative(e.occurred_at)}</td>
        <td className="min-w-0">
          <div className="break-words text-ink [overflow-wrap:anywhere]">{e.summary}</div>
          <div className="mt-0.5 break-words text-[11.5px] text-zinc-500 [overflow-wrap:anywhere] md:hidden">{fmtRelative(e.occurred_at)} · {actorName(e)}</div>
        </td>
        <td className="hidden max-w-[220px] truncate text-zinc-600 md:table-cell" title={actorName(e)}>{actorName(e)}</td>
        <td className="hidden sm:table-cell"><Badge variant="outline">{CATEGORIES.find((c) => c.id === e.category)?.label ?? humanize(e.category)}</Badge></td>
      </tr>
      {open && (
        <tr>
          <td colSpan={6} className="!whitespace-normal">
            <Detail e={e} />
          </td>
        </tr>
      )}
    </Fragment>
  );
}

/** What is known about the chain: its head, and the outcome of the last check run from this page. */
function ChainStatus({ result, head, seq }: { result: Verification | undefined; head: string; seq: number }) {
  const hash = result?.valid ? result.head_hash : head;
  if (result && !result.valid) {
    return (
      <Alert variant="destructive" data-testid="sor-chain-status" className="mb-4">
        <AlertTitle>The chain is broken at entry {result.broken_at_seq}</AlertTitle>
        <AlertDescription>{result.reason}. {plural(result.checked, "entry", "entries")} before it verified.</AlertDescription>
      </Alert>
    );
  }
  return (
    <div data-testid="sor-chain-status" className="mb-4 flex flex-wrap items-center gap-2 text-[12.5px] text-zinc-500">
      {result ? <Badge variant="success">Verified · {plural(result.checked, "entry", "entries")}</Badge> : <Badge variant="outline">Not checked yet · {plural(seq, "entry", "entries")}</Badge>}
      {seq > 0 && (
        <>
          <span>Head</span>
          <code className="font-mono text-[11.5px] text-ink" title={hash}>{hash.slice(0, 12)}</code>
          <CopyButton text={hash} label="Copy hash" />
        </>
      )}
    </div>
  );
}

export default function SystemOfRecord() {
  const canVerify = useCanEdit();
  const [category, setCategory] = useState("");
  const [search, setSearch] = useState("");
  const [actor, setActor] = useState("");
  const [offset, setOffset] = useState(0);
  const [open, setOpen] = useState<number | null>(null);
  const q = useDeferredValue(search.trim());
  const who = useDeferredValue(actor.trim());

  const summary = useQuery({ queryKey: ["sor", "summary"], queryFn: () => get<Summary>("/sor/summary") });
  const list = useQuery({
    queryKey: ["sor", "events", category, q, who, offset],
    queryFn: () => get<EventList>("/sor/events", { category, q, actor: who, limit: PAGE, offset }),
    placeholderData: keepPreviousData,
  });
  const verify = useMutation({ mutationFn: () => post<Verification>("/sor/verify") });
  const filtered = !!(category || q || who);
  const reset = () => {
    setOffset(0);
    setOpen(null);
  };

  return (
    <Page width="wide">
      <div data-testid="sor-page">
        <PageHeader
          title="System of Record"
          subtitle="Who did what in this project. Entries are only ever added, and each one's hash covers the one before it, so a change after the fact shows."
          actions={
            canVerify && (
              <Button data-testid="sor-verify-btn" disabled={verify.isPending} onClick={() => verify.mutate()}>
                <ShieldCheck />
                Verify integrity
              </Button>
            )
          }
        />
        {verify.error && <ErrorNote error={verify.error} className="mb-4" />}
        {list.data && <ChainStatus result={verify.data} head={list.data.chain_head_hash} seq={list.data.chain_head_seq} />}

        <div data-testid="sor-summary" className="mb-4">
          <QueryState query={summary} skeleton={<TableSkeleton rows={2} columns={4} />}>
            {(s) => (
              <StatGroup
                items={[
                  { label: "Events", value: fmtNumber(s.total_events), caption: "since the ledger began" },
                  { label: "Sign-ins", value: fmtNumber(s.sign_ins_7d), caption: s.last_sign_in_at ? `last 7 days · latest ${fmtRelative(s.last_sign_in_at)}` : "last 7 days" },
                  { label: "Config changes", value: fmtNumber(s.config_changes_7d), caption: "last 7 days" },
                  { label: "Active actors", value: fmtNumber(s.active_actors_7d), caption: "people and keys, last 7 days" },
                ]}
              />
            )}
          </QueryState>
        </div>

        <div className="mb-3 flex flex-col gap-2 sm:flex-row">
          <SearchInput className="min-w-0 flex-1" data-testid="sor-search" aria-label="Search events" placeholder="Search summary, name or action" value={search} onChange={(e) => { setSearch(e.target.value); reset(); }} />
          <Input className="sm:w-[240px]" data-testid="sor-actor-filter" aria-label="Filter by actor" placeholder="Actor email or id" value={actor} onChange={(e) => { setActor(e.target.value); reset(); }} />
        </div>
        <div className="mb-3 flex flex-wrap gap-1.5">
          {CATEGORIES.map((c) => (
            <TogglePill key={c.key} data-testid={`sor-cat-${c.key}`} checked={category === c.id} onCheckedChange={() => { setCategory(c.id); reset(); }}>
              {c.label}
            </TogglePill>
          ))}
        </div>

        <QueryState query={list} skeleton={<TableSkeleton rows={8} columns={4} />}>
          {(d) =>
            d.events.length === 0 ? (
              <EmptyState icon={ShieldCheck} title={filtered ? "Nothing matches" : "No events yet"}>
                {filtered ? "No entry matches these filters. Clear them to see everything." : "Sign in, change a setting or score a conversation and it is recorded here."}
              </EmptyState>
            ) : (
              <>
                <div className="overflow-x-auto rounded-xl border border-line bg-card">
                  <table data-testid="sor-events-table" className="tbl w-full">
                    <thead>
                      <tr>
                        <th aria-label="Details" />
                        <th className="hidden sm:table-cell">#</th>
                        <th className="hidden md:table-cell">When</th>
                        <th>Event</th>
                        <th className="hidden md:table-cell">Actor</th>
                        <th className="hidden sm:table-cell">Category</th>
                      </tr>
                    </thead>
                    <tbody>
                      {d.events.map((e) => (
                        <EventRow key={e.id} e={e} open={open === e.id} onToggle={() => setOpen(open === e.id ? null : e.id)} />
                      ))}
                    </tbody>
                  </table>
                </div>
                <div className={cx("mt-3 flex items-center justify-between text-[12px] text-zinc-500", d.total <= PAGE && "hidden")}>
                  <Button variant="outline" size="sm" disabled={offset === 0} onClick={() => { setOffset(offset - PAGE); setOpen(null); }}>
                    Newer
                  </Button>
                  <span className="tabular-nums">{offset + 1} to {Math.min(offset + PAGE, d.total)} of {fmtNumber(d.total)}</span>
                  <Button variant="outline" size="sm" disabled={offset + PAGE >= d.total} onClick={() => { setOffset(offset + PAGE); setOpen(null); }}>
                    Older
                  </Button>
                </div>
              </>
            )
          }
        </QueryState>
      </div>
    </Page>
  );
}
