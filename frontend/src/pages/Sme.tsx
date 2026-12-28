// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { BrainCircuit, Sparkles, UserCheck } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import { MilestoneDots, MilestoneHead } from "../components/Ledger";
import { AdminToggle } from "../components/Access";
import { NoteNext, NotePlace } from "../components/SmePanel";
import { Button, Card, EmptyState, ErrorNote, LinkButton, Notice, Page, PageHeader, Pill, QueryState, Select, StatGroup, TableSkeleton, cx } from "../components/ui";
import { get, patch, post } from "../lib/api";
import { useCanEdit } from "../lib/auth";
import { fmtNumber, fmtPct, fmtRelative, plural, rootCauseTitle } from "../lib/format";
import { useAgents } from "../lib/hooks";
import { useAgentScope } from "../lib/prefs";
import type { components } from "../lib/api.gen";
import type { Memory, MemoryList, SmeJourneySummary, SmeNote, SmeNoteList } from "../lib/types";

const REFRESH_MS = 15_000;

const APPLIES: Record<Memory["applies_to"], { label: string; title: string }> = {
  judge: { label: "Judge", title: "Read by the judge when it scores a conversation" },
  agent: { label: "Agent", title: "Followed when a fix to the agent's prompt is drafted" },
  both: { label: "Judge and agent", title: "Read by the judge, and followed when a fix is drafted" },
};

/** How far the notes have travelled: each tile is a milestone a note reaches on its way to closed. */
function JourneyTiles({ summary }: { summary: SmeJourneySummary }) {
  const of = (n: number) => (summary.notes ? `${fmtPct(n / summary.notes)} of notes` : "no notes yet");
  return (
    <StatGroup
      items={[
        { label: "Expert notes", value: fmtNumber(summary.notes), caption: "written on conversations" },
        { label: "Turned into checks", value: fmtNumber(summary.checks), caption: summary.notes ? `${of(summary.checks)} · an eval each` : "no notes yet" },
        { label: "Fix released", value: fmtNumber(summary.released), caption: summary.notes ? `${of(summary.released)} · fix is live` : "no notes yet" },
        {
          label: "Closed",
          value: fmtNumber(summary.closed),
          caption: summary.notes ? `${of(summary.closed)} · confirmed in production or resolved by a person` : "no notes yet",
          tone: summary.closed > 0 ? "good" : undefined,
        },
      ]}
    />
  );
}

function NoteRow({ note, showAgent }: { note: SmeNote; showAgent: boolean }) {
  return (
    <li className="border-b border-line px-4 py-3 last:border-0">
      <div className="flex items-baseline gap-2 text-[12px]">
        <Link to={`/calls/${note.call_log_id}`} className="min-w-0 shrink truncate font-mono text-[12px] text-link hover:underline" title={note.external_id}>
          {note.external_id}
        </Link>
        {showAgent && note.agent_name && <span className="min-w-0 truncate text-zinc-500">{note.agent_name}</span>}
        <span className="ml-auto shrink-0 text-zinc-400">
          {note.author} · {fmtRelative(note.created_at)}
        </span>
      </div>
      <p className="mt-1.5 whitespace-pre-wrap border-l-2 border-red-300 pl-3 text-[13px] leading-relaxed text-ink">{note.reason}</p>
      <div className="mt-3 flex items-start gap-4">
        <div className="min-w-0 flex-1">
          <NotePlace note={note} />
          {note.issue && (
            <p className="mt-1 line-clamp-2 text-[12.5px] font-medium leading-snug text-ink" title={rootCauseTitle(note.issue.id, note.issue.title)}>
              {rootCauseTitle(note.issue.id, note.issue.title)}
            </p>
          )}
          <NoteNext note={note} className="mt-1" />
        </div>
        {note.progress && <MilestoneDots steps={note.progress} />}
      </div>
    </li>
  );
}

function MemoryRow({ memory, showAgent, onToggle, busy }: { memory: Memory; showAgent: boolean; onToggle: (on: boolean) => void; busy: boolean }) {
  const canEdit = useCanEdit();
  const applies = APPLIES[memory.applies_to] ?? APPLIES.both;
  return (
    <li className="flex items-start gap-3 border-b border-line px-4 py-3 last:border-0">
      <div className="min-w-0 flex-1">
        <p className={cx("text-[13px] leading-relaxed", memory.enabled ? "text-ink" : "text-zinc-400")}>{memory.text}</p>
        <div className="mt-1.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-[12px] text-zinc-500">
          <Pill tone={memory.enabled ? "accent" : "grey"} title={applies.title}>
            {applies.label}
          </Pill>
          <span>from {plural(memory.notes, "note")}</span>
          {showAgent && memory.agent_name && (
            <>
              <span className="text-zinc-300">·</span>
              <span className="truncate">{memory.agent_name}</span>
            </>
          )}
        </div>
      </div>
      <div className="pt-0.5" title={memory.enabled ? `In use.${canEdit ? " Switch off to stop applying it." : ""}` : `Switched off.${canEdit ? " Switch on to apply it again." : ""}`}>
        <AdminToggle checked={memory.enabled} busy={busy} onChange={onToggle} ariaLabel={`Use this memory: ${memory.text.length > 80 ? `${memory.text.slice(0, 80)}…` : memory.text}`} />
      </div>
    </li>
  );
}

const heading = (notes: SmeNote[]) => notes.find((n) => n.progress)?.progress ?? null;

export default function Sme() {
  const qc = useQueryClient();
  const canEdit = useCanEdit();
  const agents = useAgents();
  const scope = useAgentScope();
  const [agentId, setAgentId] = useState<number | null>(scope);
  const query = agentId ? { agent_id: agentId } : undefined;

  const notes = useQuery({ queryKey: ["sme", "notes", agentId], queryFn: () => get<SmeNoteList>("/sme/notes", query), refetchInterval: REFRESH_MS });
  const memories = useQuery({ queryKey: ["memories", agentId], queryFn: () => get<MemoryList>("/memories", query) });

  const optimize = useMutation({
    mutationFn: () => post<components["schemas"]["MemoryOptimized"]>("/memories/optimize", agentId ? { agent_id: agentId } : {}),
    onSuccess: (data) => {
      qc.setQueryData(["memories", agentId], data);
      qc.invalidateQueries({ queryKey: ["memories"] });
    },
  });
  const toggle = useMutation({
    mutationFn: (v: { id: number; enabled: boolean }) => patch<Memory>(`/memories/${v.id}`, { enabled: v.enabled }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["memories"] }),
  });

  const total = notes.data?.total ?? 0;
  const mem = memories.data;
  const inUse = (mem?.items ?? []).filter((m) => m.enabled).length;
  const memorySubtitle = !mem
    ? undefined
    : mem.items.length === 0
      ? "Nothing generated yet"
      : `${inUse} of ${mem.items.length} in use · generated ${fmtRelative(mem.generated_at)}`;

  return (
    <Page>
      <PageHeader
        kicker="Production"
        title="Expert review"
        subtitle="Experts mark conversations that did not go well and say why. Optimize memory turns those reasons into rules the judge reads on every later conversation."
        actions={
          <Select aria-label="Agent" className="!w-56" value={agentId ?? ""} onChange={(e) => setAgentId(e.target.value ? Number(e.target.value) : null)}>
            <option value="">Every agent</option>
            {(agents.data ?? []).map((a) => (
              <option key={a.id} value={a.id}>
                {a.name}
              </option>
            ))}
          </Select>
        }
      />

      {notes.data?.summary && notes.data.summary.notes > 0 && <JourneyTiles summary={notes.data.summary} />}

      <div className={cx("grid grid-cols-1 items-start gap-4 xl:grid-cols-12", notes.data?.summary?.notes ? "mt-4" : undefined)}>
        <Card
          className="xl:col-span-8"
          title="Expert notes"
          subtitle={notes.data ? `${plural(total, "note")} · each one becomes a check and is followed until it is confirmed in production` : undefined}
          pad={false}
        >
          <QueryState query={notes} skeleton={<TableSkeleton rows={3} columns={3} />}>
            {(data) =>
              data.items.length === 0 ? (
                <EmptyState icon={UserCheck} title="No expert notes yet" action={<LinkButton to="/calls">Open conversations</LinkButton>}>
                  {canEdit ? "Open a conversation and press “This did not go well” to say what went wrong. The note marks that conversation as failed." : "An expert's note says what went wrong in a conversation, and marks it as failed."}
                </EmptyState>
              ) : (
                <ul>
                  {heading(data.items) && (
                    <li className="flex min-h-9 items-center gap-4 border-b border-line bg-zinc-50 px-4 py-1.5" aria-hidden>
                      <span className="min-w-0 flex-1 text-[12px] font-medium text-zinc-500">Note</span>
                      <MilestoneHead steps={heading(data.items)!} />
                    </li>
                  )}
                  {data.items.map((n) => (
                    <NoteRow key={n.id} note={n} showAgent={agentId === null} />
                  ))}
                </ul>
              )
            }
          </QueryState>
        </Card>

        <Card
          className="xl:col-span-4"
          title="Memory"
          subtitle={memorySubtitle}
          pad={false}
          actions={canEdit && (
            <Button variant="primary" icon={Sparkles} busy={optimize.isPending} disabled={total === 0} title={total === 0 ? "Write an expert note first" : undefined} onClick={() => optimize.mutate()}>
              {optimize.isPending ? `Reading ${plural(total, "note")}` : "Optimize memory"}
            </Button>
          )}
        >
          <ErrorNote error={optimize.error ?? toggle.error} className="mx-4 mt-3" />
          <QueryState query={memories}>
            {(data) => (
              <>
                {data.items.length > 0 && data.new_notes > 0 && !optimize.isPending && (
                  <Notice tone="amber" className="mx-4 mt-3">
                    {plural(data.new_notes, "note")} {data.new_notes === 1 ? "is" : "are"} not in memory yet. {canEdit && `Optimize again to include ${data.new_notes === 1 ? "it" : "them"}.`}
                  </Notice>
                )}
                {data.items.length === 0 ? (
                  <EmptyState icon={BrainCircuit} title="No memory yet">
                    {!canEdit
                      ? "Memory is a short list of rules built from the expert notes. The judge reads it on every conversation."
                      : total === 0
                      ? "Memory is built from expert notes. Once there is a note, Optimize memory turns the notes into a short list of rules."
                      : `Optimize memory reads the ${plural(total, "note")} and writes a short list of rules, merging the ones that say the same thing.`}
                  </EmptyState>
                ) : (
                  <ul>
                    {data.items.map((m) => (
                      <MemoryRow
                        key={m.id}
                        memory={m}
                        showAgent={agentId === null}
                        busy={toggle.isPending && toggle.variables?.id === m.id}
                        onToggle={(enabled) => toggle.mutate({ id: m.id, enabled })}
                      />
                    ))}
                  </ul>
                )}
                {data.items.length > 0 && (
                  <p className="border-t border-line px-4 py-2.5 text-[12px] leading-snug text-zinc-500">
                    The judge reads the memories in use on every conversation scored from now on.{canEdit && " Score a conversation again to apply them to it."}
                  </p>
                )}
              </>
            )}
          </QueryState>
        </Card>
      </div>
    </Page>
  );
}
