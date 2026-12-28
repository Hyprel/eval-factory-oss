// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Bot, ChevronRight, Download, MessagesSquare, Mic, Plus } from "lucide-react";
import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { AgentFields, agentFormError, agentToForm, formToBody } from "../components/AgentForm";
import { Button, Card, EmptyState, ErrorNote, Loading, Modal, Page, PageHeader, Pill, QueryState, Segmented, cx } from "../components/ui";
import { get, post } from "../lib/api";
import { useCanEdit } from "../lib/auth";
import { useFeature } from "../lib/features";
import { RECENT_DAYS, countsCaption, passTone, recentCount, recentPassRate } from "../lib/agentStats";
import { fmtPct, fmtRelative, plural, providerLabel } from "../lib/format";
import { useAgents } from "../lib/hooks";
import { setAgentScope, useAgentScope } from "../lib/prefs";
import type { Agent, AgentRow, AgentUpdated, RemoteAgent } from "../lib/types";

/** `onCreated`: stay where you are instead of opening the new agent (the first-setup card on Overview). */
export function CreateAgentDialog({ open, onClose, onCreated }: { open: boolean; onClose: () => void; onCreated?: (agent: AgentRow) => void }) {
  const qc = useQueryClient();
  const navigate = useNavigate();
  const [form, setForm] = useState(agentToForm());
  const create = useMutation({
    mutationFn: () => post<AgentRow>("/agents", formToBody(form)),
    onSuccess: (agent) => {
      qc.invalidateQueries({ queryKey: ["agents"] });
      qc.invalidateQueries({ queryKey: ["overview"] });
      onClose();
      if (onCreated) onCreated(agent);
      else navigate(`/agents/${agent.id}`);
    },
  });
  useEffect(() => {
    if (open) {
      setForm(agentToForm());
      create.reset();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open]);
  return (
    <Modal
      open={open}
      onClose={onClose}
      testId="agent-create-dialog"
      title="New agent"
      subtitle="Tell Eval Factory which agent's conversations to score."
      width="max-w-2xl"
      footer={
        <>
          <Button data-testid="agent-create-cancel" onClick={onClose} disabled={create.isPending}>
            Cancel
          </Button>
          <Button variant="primary" data-testid="agent-create-submit" busy={create.isPending} disabled={!form.name.trim() || !!agentFormError(form)} title={agentFormError(form) || undefined} onClick={() => create.mutate()}>
            Create agent
          </Button>
        </>
      }
    >
      {/* the fields scroll, so Cancel and Create stay on screen for the longest form */}
      <div className="-mx-1 max-h-[calc(84vh-10rem)] overflow-y-auto px-1">
        <AgentFields form={form} onChange={setForm} promptRows={6} />
        <p className="mt-3 text-[12px] leading-snug text-zinc-500" data-testid="agent-create-knowledge-note">
          You can add knowledge base documents on the agent's page once it is saved.
        </p>
      </div>
      <ErrorNote error={create.error} className="mt-3" />
    </Modal>
  );
}

function ImportDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  const qc = useQueryClient();
  const navigate = useNavigate();
  const [provider, setProvider] = useState<"vapi" | "elevenlabs">("vapi");
  const remote = useQuery({
    queryKey: ["integrations", provider, "agents"],
    queryFn: () => get<RemoteAgent[]>(`/integrations/${provider}/agents`),
    enabled: open,
    retry: false,
    staleTime: 30_000,
  });
  const [importing, setImporting] = useState<string | null>(null);
  const imp = useMutation({
    mutationFn: (externalId: string) => post<AgentUpdated>("/agents/import", { provider, external_id: externalId }),
    onMutate: (id) => setImporting(id),
    onSettled: () => setImporting(null),
    onSuccess: (agent) => {
      qc.invalidateQueries({ queryKey: ["agents"] });
      qc.invalidateQueries({ queryKey: ["overview"] });
      onClose();
      navigate(`/agents/${agent.id}`);
    },
  });
  useEffect(() => {
    if (open) imp.reset();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, provider]);

  return (
    <Modal open={open} onClose={onClose} testId="agent-import-dialog" title="Import an agent" subtitle="Pick an agent from your platform account. Its prompt and greeting are copied in and can be re-synced later." width="max-w-2xl">
      <div className="mb-3">
        <Segmented
          testId="agent-import-provider"
          value={provider}
          onChange={setProvider}
          options={[
            { value: "vapi", label: "Vapi" },
            { value: "elevenlabs", label: "ElevenLabs" },
          ]}
        />
      </div>
      <ErrorNote error={imp.error} className="mb-3" />
      {remote.isLoading ? (
        <Loading label={`Listing ${providerLabel(provider)} agents`} />
      ) : remote.isError ? (
        <div className="space-y-2">
          <ErrorNote error={remote.error} />
          <p className="text-[12px] text-zinc-500">
            Add or check the {providerLabel(provider)} key under{" "}
            <Link to="/settings/credentials" className="font-medium text-link hover:underline">
              Settings → Credentials
            </Link>
            , then try again.
          </p>
          <Button size="sm" onClick={() => remote.refetch()} busy={remote.isFetching}>
            Try again
          </Button>
        </div>
      ) : (remote.data ?? []).length === 0 ? (
        <EmptyState icon={Bot} title={`No agents in this ${providerLabel(provider)} account`}>
          Create one on {providerLabel(provider)} first, or add an agent here by its ID.
        </EmptyState>
      ) : (
        <div className="scroll-thin max-h-[52vh] overflow-y-auto rounded-md border border-line">
          <table className="tbl">
            <thead>
              <tr>
                <th>Name</th>
                <th>ID</th>
                {provider === "vapi" && <th>Model</th>}
                <th />
              </tr>
            </thead>
            <tbody>
              {(remote.data ?? []).map((a) => (
                <tr key={a.id} data-testid="agent-import-row" data-external-id={a.id}>
                  <td className="max-w-[240px] truncate font-medium">{a.name || "Untitled"}</td>
                  <td className="num max-w-[200px] truncate text-zinc-500">{a.id}</td>
                  {provider === "vapi" && <td className="num text-zinc-500">{("model" in a && a.model) || "–"}</td>}
                  <td className="text-right">
                    <Button size="sm" icon={Download} data-testid="agent-import-submit" busy={importing === a.id} disabled={a.id === null || (imp.isPending && importing !== a.id)} onClick={() => a.id !== null && imp.mutate(a.id)}>
                      Import
                    </Button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Modal>
  );
}

/** A slim bar split by where the agent's issues sit: closed, in progress, with a person. */
function LoopBar({ closed, progress, person }: { closed: number; progress: number; person: number }) {
  const total = closed + progress + person;
  return (
    <div className="flex h-1.5 w-full gap-0.5 overflow-hidden rounded-full bg-zinc-100" aria-hidden>
      {total > 0 &&
        [
          [closed, "bg-emerald-500"],
          [progress, "bg-sky-500"],
          [person, "bg-red-500"],
        ].map(([n, color], i) => (n as number) > 0 && <span key={i} className={cx("h-full first:rounded-l-full last:rounded-r-full", color as string)} style={{ width: `${((n as number) / total) * 100}%` }} />)}
    </div>
  );
}

function VoicePill() {
  return (
    <Pill tone="accent" className="!h-5 !px-1.5 !text-[11px]" title="Can be phoned: test calls and voice UAT">
      <Mic className="h-3 w-3" /> Voice
    </Pill>
  );
}

/** A custom agent cannot be phoned, so it says which channel its conversations are on. */
function ChannelPill({ channel }: { channel: string }) {
  const chat = channel === "chat";
  const Icon = chat ? MessagesSquare : Mic;
  return (
    <Pill tone="accent" className="!h-5 !px-1.5 !text-[11px]" title={`${chat ? "Chat" : "Voice"} conversations`}>
      <Icon className="h-3 w-3" /> {chat ? "Chat" : "Voice"}
    </Pill>
  );
}

const agentPill = (a: Agent) => (a.provider === "custom" ? a.channel && <ChannelPill channel={a.channel} /> : a.voice && <VoicePill />);

function AgentCard({ agent, scoped, onConversations }: { agent: Agent; scoped: boolean; onConversations: () => void }) {
  const count = recentCount(agent);
  const rate = recentPassRate(agent);
  const canEdit = useCanEdit();
  const issues = agent.issues;
  const closed = issues?.closed ?? 0;
  const progress = issues?.in_progress ?? agent.open_issues ?? 0;
  const person = issues?.needs_person ?? 0;
  const failed = agent.failed_count ?? 0;
  const analyzed = (agent.issue_count ?? 0) > 0;
  return (
    <div
      data-testid="agent-card"
      data-agent-id={agent.id}
      data-provider={agent.provider}
      data-scoped={scoped ? "true" : "false"}
      className={cx("group relative flex min-w-0 flex-col rounded-[14px] border bg-panel shadow-[var(--shadow-card)] transition-colors", scoped ? "border-accent-500 ring-1 ring-accent-200" : "border-line hover:border-zinc-300")}>
      {/* The whole card opens the agent; the links inside stay clickable above it. */}
      <Link to={`/agents/${agent.id}`} data-testid="agent-card-link" className="absolute inset-0 rounded-[14px] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-200" aria-label={`Open ${agent.name}`} />
      <div className="flex items-start gap-3 px-4 pt-4">
        <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-zinc-100 text-zinc-600">
          <Bot className="h-[18px] w-[18px]" />
        </span>
        <div className="min-w-0 flex-1">
          <div className="truncate text-[14.5px] font-semibold tracking-[-0.01em] text-ink group-hover:text-link" title={agent.name} data-testid="agent-card-name">
            {agent.name}
          </div>
          <div className="mt-1 flex items-center gap-1.5 text-[12px] text-zinc-500">
            <span>{providerLabel(agent.provider)}</span>
            {agentPill(agent)}
          </div>
        </div>
        <ChevronRight className="mt-1 h-4 w-4 shrink-0 text-zinc-400 transition-colors group-hover:text-ink" />
      </div>

      <div className="mt-4 flex items-baseline gap-2 px-4" title={countsCaption(`last ${RECENT_DAYS} days`, count, agent.recent_scored, rate)}>
        <span data-testid="agent-card-pass-rate" data-pass-rate={rate ?? undefined} className={cx("text-[22px] font-semibold leading-none tabular-nums tracking-[-0.02em]", passTone(rate))}>{rate === null ? "–" : fmtPct(rate)}</span>
        <span className="text-[12px] text-zinc-500">pass rate</span>
      </div>
      <p className="mt-1 px-4 text-[12px] text-zinc-500" data-testid="agent-card-count" data-count={count}>
        {plural(count, "conversation")} · last {RECENT_DAYS} days
      </p>

      <div className="mt-4 px-4 pb-4">
        {analyzed ? (
          <>
            <LoopBar closed={closed} progress={progress} person={person} />
            <p className="mt-2 flex flex-wrap gap-x-1.5 text-[12px] text-zinc-500">
              <span className={closed ? "font-medium text-emerald-700" : undefined}>{closed} closed</span>
              <span aria-hidden>·</span>
              <span className={progress ? "font-medium text-sky-700" : undefined}>{progress} in progress</span>
              <span aria-hidden>·</span>
              <span className={person ? "font-medium text-red-700" : undefined}>
                {person} {person === 1 ? "needs" : "need"} a person
              </span>
            </p>
          </>
        ) : failed > 0 ? (
          <>
            <LoopBar closed={0} progress={0} person={0} />
            <p className="mt-2 flex flex-wrap items-center gap-x-2 text-[12px] text-zinc-500">
              <span>{plural(failed, "failed conversation")} not analyzed</span>
              {canEdit && (
                <Link to={`/agents/${agent.id}`} data-testid="agent-card-analyze" className="relative z-10 font-medium text-link hover:underline">
                  Analyze
                </Link>
              )}
            </p>
          </>
        ) : (
          <>
            <LoopBar closed={0} progress={0} person={0} />
            <p className="mt-2 text-[12px] text-zinc-500">No failed conversations</p>
          </>
        )}
      </div>

      <div className="mt-auto flex items-center justify-between gap-2 border-t border-line px-4 py-2.5 text-[12px] text-zinc-500">
        <span className="min-w-0 truncate">
          {agent.live_version ? <span className="font-medium text-ink">v{agent.live_version} live</span> : null}
          {agent.live_version && agent.last_conversation_at ? " · " : null}
          {agent.last_conversation_at && <>{agent.live_version ? "last" : "Last"} conversation {fmtRelative(agent.last_conversation_at)}</>}
        </span>
        <button
          type="button"
          data-testid="agent-card-conversations"
          onClick={onConversations}
          className="relative z-10 inline-flex shrink-0 items-center gap-1 rounded-md px-1.5 py-0.5 font-medium text-link hover:bg-accent-50"
          title={`Show only ${agent.name} in conversation lists`}
        >
          <MessagesSquare className="h-3.5 w-3.5" /> Conversations
        </button>
      </div>
    </div>
  );
}

/** Connected agents with no production traffic in the last RECENT_DAYS days, kept visible but quiet. */
function QuietAgents({ agents }: { agents: Agent[] }) {
  return (
    <section className="mt-8" data-testid="agents-quiet">
      <h2 className="mb-2 text-[13px] font-medium text-zinc-500">Connected, no traffic in the last {RECENT_DAYS} days</h2>
      <div className="card overflow-hidden">
        {agents.map((a) => {
          const n = recentCount(a);
          // an agent with older conversations is quiet, not new: say which (production QA)
          const quiet = (a.conversation_count ?? 0) > 0 ? `None in the last ${RECENT_DAYS} days` : "No conversations yet";
          return (
            <Link key={a.id} to={`/agents/${a.id}`} data-testid="agent-quiet-row" data-agent-id={a.id} className="group flex items-center gap-3 border-b border-line px-4 py-2.5 last:border-0 hover:bg-zinc-50">
              <Bot className="h-4 w-4 shrink-0 text-zinc-400" />
              <span className="min-w-0 flex-1 truncate text-[13px] font-medium text-ink">{a.name}</span>
              <span className="hidden shrink-0 items-center gap-1.5 text-[12px] text-zinc-500 sm:flex">
                {providerLabel(a.provider)}
                {agentPill(a)}
              </span>
              <span className="hidden w-40 shrink-0 text-right text-[12px] text-zinc-400 md:block">{n ? plural(n, "conversation") : quiet}</span>
              <span className="inline-flex shrink-0 items-center gap-0.5 text-[12px] font-medium text-link">
                Open <ChevronRight className="h-3.5 w-3.5" />
              </span>
            </Link>
          );
        })}
      </div>
    </section>
  );
}

const lastAt = (a: Agent) => (a.last_conversation_at ? new Date(a.last_conversation_at).getTime() : 0);

export default function Agents() {
  const agents = useAgents();
  const scope = useAgentScope();
  const navigate = useNavigate();
  const [creating, setCreating] = useState(false);
  const [importing, setImporting] = useState(false);
  const syncOn = useFeature("sync");
  const canEdit = useCanEdit();
  const queues = agents.data?.filter((a) => a.provider === "contact_center").length ?? 0;
  return (
    <Page>
      <PageHeader
        kicker="Set up"
        title="Agents"
        subtitle="Monitor performance, investigate failures, and improve your agents."
        actions={
          canEdit && (
            <>
              {syncOn && (
                <Button icon={Download} data-testid="agents-import-button" onClick={() => setImporting(true)}>
                  Import from Vapi / ElevenLabs
                </Button>
              )}
              <Button variant="primary" icon={Plus} data-testid="agents-new-button" onClick={() => setCreating(true)}>
                New agent
              </Button>
            </>
          )
        }
      />
      {queues > 0 && (
        <p className="mb-3 text-[12px] text-zinc-500" data-testid="agents-queues-note">
          Human queues are on the{" "}
          <Link to="/contact-center" className="font-medium text-link hover:underline">
            Contact center
          </Link>{" "}
          page ({plural(queues, "queue")}).
        </p>
      )}
      <QueryState query={agents}>
        {(every) => {
          const list = every.filter((a) => a.provider !== "contact_center"); // queues have their own page
          return list.length === 0 ? (
            <Card pad={false}>
              <EmptyState
                testId="agents-empty"
                icon={Bot}
                title="No agents yet"
                action={
                  canEdit && (
                    <>
                      <Button variant="primary" icon={Plus} data-testid="agents-empty-new-button" onClick={() => setCreating(true)}>
                        New agent
                      </Button>
                      {syncOn && (
                        <Button icon={Download} data-testid="agents-empty-import-button" onClick={() => setImporting(true)}>
                          Import from a platform
                        </Button>
                      )}
                    </>
                  )
                }
              >
                {canEdit
                  ? "Add the agent whose conversations you want to score: a Vapi assistant, an ElevenLabs agent, a Bolna agent, a Kore.ai project, a Sarvam agent, or a custom agent you built in-house."
                  : "Agents show up here once an admin adds them."}
              </EmptyState>
            </Card>
          ) : (
            <>
              {scope !== null && (
                <div className="mb-3 flex flex-wrap items-center gap-x-3 gap-y-1 text-[12px] text-zinc-500">
                  <span>
                    Conversation lists are narrowed to <span className="font-medium text-ink">{list.find((a) => a.id === scope)?.name ?? "one agent"}</span>.
                  </span>
                  <button type="button" data-testid="agents-scope-clear" className="text-link hover:underline" onClick={() => setAgentScope(null)}>
                    Show every agent
                  </button>
                </div>
              )}
              {(() => {
                const all = list;
                const active = all.filter((a) => recentCount(a) > 0).sort((a, b) => lastAt(b) - lastAt(a));
                const quiet = all.filter((a) => recentCount(a) === 0);
                return (
                  <>
                    {active.length > 0 && (
                      // one column of minmax(0, 1fr) on a phone: an implicit auto column grows to the longest name and the page scrolls sideways at 375 px
                      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3" data-testid="agents-active">
                        {active.map((a) => (
                          <AgentCard
                            key={a.id}
                            agent={a}
                            scoped={scope === a.id}
                            onConversations={() => {
                              setAgentScope(a.id);
                              navigate("/calls");
                            }}
                          />
                        ))}
                      </div>
                    )}
                    {quiet.length > 0 && <QuietAgents agents={quiet} />}
                  </>
                );
              })()}
            </>
          );
        }}
      </QueryState>
      {canEdit && <CreateAgentDialog open={creating} onClose={() => setCreating(false)} />}
      {canEdit && <ImportDialog open={importing} onClose={() => setImporting(false)} />}
    </Page>
  );
}
