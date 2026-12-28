// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { ClipboardList, Copy, Eye, EyeOff, Mic, RefreshCw, Save, Trash2 } from "lucide-react";
import { type ReactNode, useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router-dom";
import { FactText, Facts } from "../components/Access";
import { AgentFields, agentFormError, agentToForm, formToBody, platformIdOf } from "../components/AgentForm";
import { AgentMetrics } from "../components/AgentMetrics";
import { KnowledgeBase } from "../components/KnowledgeBase";
import AgentRepository from "../components/AgentRepository";
import { AgentSources } from "../components/ConnectData";
import { QuickConnect } from "../components/QuickConnect";
import { Traces } from "../components/Traces";
import { LoopTab, VersionsStrip } from "../components/LoopTab";
import { ChatTargetCard } from "../components/test-suites/ChatTargetCard";
import { TestCalls } from "../components/TestCalls";
import { Button, Card, ConfirmButton, ErrorNote, NotFoundState, Notice, Page, PageHeader, Pill, QueryState, Tabs, cx, parseRouteId } from "../components/ui";
import { del, get, patch, post } from "../lib/api";
import { useCanEdit } from "../lib/auth";
import { copyText } from "../lib/clipboard";
import { useFeatureCheck } from "../lib/features";
import { RECENT_DAYS, countsCaption, passTone, recentCount, recentPassRate } from "../lib/agentStats";
import { fmtPct, fmtRelative, plural, providerLabel } from "../lib/format";
import { loopKey, useAgent, useLoop } from "../lib/hooks";
import type { Agent, AgentUpdated, LoopData } from "../lib/types";

type Tab = "setup" | "metrics" | "loop" | "calls" | "traces" | "data";
const TABS: Tab[] = ["setup", "metrics", "loop", "calls", "traces", "data"];
/** Other names a link may use for a tab (?tab=issues opens Issues & fixes). */
const TAB_ALIASES: Record<string, Tab> = {
  issues: "loop", fixes: "loop", "issues-fixes": "loop", improve: "loop",
  "test-calls": "calls", test: "calls", tests: "calls",
  versions: "setup", prompt: "setup",
  evals: "metrics", eval: "metrics",
};

function tabOf(value: string | null): Tab | undefined {
  if (!value) return undefined;
  const v = value.toLowerCase();
  return (TABS as string[]).includes(v) ? (v as Tab) : TAB_ALIASES[v];
}

/** What the last Sync read from the platform agent: its greeting, model and tools, read-only (QA-AGT-2). Nothing
 * shows before a first Sync, or after the platform id changed (the old agent's details are dropped, QA-AGT-3). */
function PlatformDetails({ agent }: { agent: Agent }) {
  const cfg = agent.provider_config ?? {};
  const greeting = typeof cfg.first_message === "string" ? cfg.first_message : null;
  const model = typeof cfg.model === "string" ? cfg.model : "";
  const tools = Array.isArray(cfg.tools) ? (cfg.tools as { name?: string }[]) : [];
  const syncedAt = typeof cfg.synced_at === "string" ? cfg.synced_at : null;
  if (greeting === null && !model && tools.length === 0) return null;
  const label = providerLabel(agent.provider);
  return (
    <div className="mt-3.5 rounded-md border border-line bg-zinc-50 px-3 py-2.5" data-testid="agent-platform-details">
      <div className="mb-2 text-[12px] font-medium text-zinc-700">
        From {label}
        <span className="font-normal text-zinc-500" data-testid="agent-platform-synced-at">
          {syncedAt ? `, last synced ${fmtRelative(syncedAt)}` : ""} · read-only, change it on {label} and sync
        </span>
      </div>
      <dl className="space-y-1.5 text-[12.5px]">
        <div>
          <dt className="text-[11.5px] text-zinc-500">Greeting</dt>
          <dd className="whitespace-pre-wrap text-ink" data-testid="agent-platform-greeting">{greeting ? greeting : <span className="text-zinc-500">(none: the caller speaks first)</span>}</dd>
        </div>
        {model && (
          <div>
            <dt className="text-[11.5px] text-zinc-500">Model</dt>
            <dd className="font-mono text-[12px] text-ink" data-testid="agent-platform-model">{model}</dd>
          </div>
        )}
        <div>
          <dt className="text-[11.5px] text-zinc-500">Tools</dt>
          <dd data-testid="agent-platform-tools">
            {tools.length === 0 ? (
              <span className="text-zinc-500">None</span>
            ) : (
              <ul className="flex flex-wrap gap-1">
                {tools.map((t, i) => (
                  <li key={i} className="chip">
                    {t.name ?? "tool"}
                  </li>
                ))}
              </ul>
            )}
          </dd>
        </div>
      </dl>
    </div>
  );
}

/** A Bolna agent's webhook address, for admins only. Masked (the token ends with `hint`) until revealed or copied: it is
 * read on request from its own endpoint so the token is never in the agent's record. */
function WebhookAddress({ agentId, hint }: { agentId: number; hint: string }) {
  const [path, setPath] = useState<string | null>(null);
  const [shown, setShown] = useState(false);
  const [copied, setCopied] = useState<"" | "done" | "failed">("");
  const reveal = useMutation({ mutationFn: () => get<{ token: string; path: string }>(`/agents/${agentId}/webhook`) });
  const full = async (): Promise<string | null> => {
    if (path) return path;
    try {
      const r = await reveal.mutateAsync();
      setPath(r.path);
      return r.path;
    } catch {
      return null; // the error shows under the address
    }
  };
  const origin = window.location.origin;
  const masked = `${origin}/api/v1/hooks/bolna/${"•".repeat(12)}${hint.replace(/^…/, "")}`;
  return (
    <div className="mt-3.5" data-testid="agent-webhook">
      <div className="mb-1 text-[12px] font-medium text-zinc-700">Webhook address</div>
      <div className="flex flex-wrap items-center gap-2">
        <code data-testid="agent-webhook-address" data-revealed={shown && path ? "true" : "false"} className="min-w-0 flex-1 basis-[240px] break-all rounded-md border border-line bg-zinc-50 px-2.5 py-1.5 font-mono text-[12px] text-ink">
          {shown && path ? `${origin}${path}` : masked}
        </code>
        <Button size="sm" icon={shown ? EyeOff : Eye} data-testid="agent-webhook-reveal" busy={reveal.isPending && !shown} onClick={async () => {
            if (!shown && !(await full())) return;
            setShown(!shown);
          }}>
          {shown ? "Hide" : "Reveal"}
        </Button>
        <Button
          size="sm"
          icon={Copy}
          data-testid="agent-webhook-copy"
          onClick={async () => {
            const p = await full();
            if (!p) return;
            const ok = await copyText(`${origin}${p}`);
            if (!ok) setShown(true); // the browser refused the clipboard: show it to copy by hand
            setCopied(ok ? "done" : "failed");
          }}
        >
          {copied === "done" ? "Copied" : copied === "failed" ? "Select and copy" : "Copy"}
        </Button>
      </div>
      <ErrorNote error={reveal.error} className="mt-2" />
      <p className="mt-1 text-[12px] leading-snug text-zinc-500">
        Set this as the agent's webhook URL in Bolna and every finished call arrives here with its transcript and recording, then gets scored. The token in it lets anyone post calls to this agent: treat it as a secret. The server must be reachable from the internet for Bolna to post to it; "Sync calls" pulls the same calls without that.
      </p>
    </div>
  );
}

export default function AgentDetail() {
  const id = parseRouteId(useParams().id);
  const agent = useAgent(id);
  const loop = useLoop(id);
  const notFound = <NotFoundState what="Agent" back={{ to: "/agents", label: "Back to agents" }} />;
  return (
    <Page>
      {id === null ? notFound : <QueryState query={agent} notFound={notFound}>{(a) => <AgentView key={a.id} agent={a} loop={loop} />}</QueryState>}
    </Page>
  );
}

function Figure({ label, value, tone, title, id }: { label: string; value: ReactNode; tone?: string; title?: string; id: string }) {
  return (
    <span className="inline-flex min-w-0 flex-col px-4 py-2.5" title={title} data-testid="agent-figure" data-figure={id}>
      <span className="text-[11px] font-medium uppercase tracking-[0.06em] text-zinc-500">{label}</span>
      <span data-testid="agent-figure-value" className={cx("font-display mt-0.5 text-[20px] font-semibold tabular-nums leading-6 tracking-[-0.03em]", tone ?? "text-ink")}>{value}</span>
    </span>
  );
}

/** Pass rate, traffic and where the agent's issues sit, read at a glance under the title. */
function StatStrip({ agent, data }: { agent: Agent; data?: LoopData }) {
  const rate = recentPassRate(agent);
  // the loop is fresher than the agent record while fixes move: count from it when it is here
  const issues = data?.issues;
  const closed = issues ? issues.filter((i) => i.status === "verified" || i.status === "resolved").length : (agent.issues?.closed ?? 0);
  const progress = issues ? issues.filter((i) => i.status === "open" || i.status === "fixed").length : (agent.issues?.in_progress ?? 0);
  const person = issues ? issues.filter((i) => i.status === "escalated").length : (agent.issues?.needs_person ?? 0);
  const live = data ? data.versions.find((v) => v.status === "live")?.number : agent.live_version;
  return (
    <span className="stat-bar mt-2 inline-flex max-w-full flex-wrap items-stretch" data-testid="agent-stats" data-pass-rate={rate ?? undefined} data-conversations={recentCount(agent)}>
      {/* the header counts the last 30 days and says so; the Setup card counts all time and says so too */}
      <Figure id="pass-rate" label={`Pass rate · ${RECENT_DAYS}d`} value={rate === null ? "–" : fmtPct(rate)} tone={passTone(rate)} title={countsCaption(`last ${RECENT_DAYS} days`, recentCount(agent), agent.recent_scored, rate)} />
      <Figure id="conversations" label={`Conversations · ${RECENT_DAYS}d`} value={recentCount(agent).toLocaleString()} title={`${countsCaption(`last ${RECENT_DAYS} days`, recentCount(agent), agent.recent_scored, rate)}${agent.last_conversation_at ? ` · last one ${fmtRelative(agent.last_conversation_at)}` : ""}`} />
      <Figure id="closed" label="Closed" value={closed} tone={closed ? "text-emerald-700" : undefined} title="Issues confirmed in production or marked resolved by a person" />
      <Figure id="in-progress" label="In progress" value={progress} tone={progress ? "text-sky-700" : undefined} title="Open issues and fixes being confirmed" />
      {person > 0 && <Figure id="needs-person" label="Needs a person" value={person} tone="text-red-700" title="A prompt change cannot fix these" />}
      <Figure id="live" label="Live" value={live ? `v${live}` : "–"} title="Prompt version in production" />
    </span>
  );
}

/** The Setup card's figures: all time, labelled, with the header's 30-day figures beside them. */
function AllTimeCounts({ agent }: { agent: Agent }) {
  const total = agent.conversation_count ?? 0;
  const rate = agent.conversation_pass_rate ?? null;
  const recent = recentPassRate(agent);
  return (
    <>
      <span title={countsCaption("all time", total, agent.scored_count, rate)} data-testid="agent-all-time" data-count={total}>
        All time: {plural(total, "production conversation")}
        {rate !== null ? ` · ${fmtPct(rate)} passed` : ""}
        {agent.incomplete_count ? ` · ${agent.incomplete_count} incomplete (a metric could not be scored)` : ""}
      </span>
      {agent.recent_count !== undefined && (
        <span title={countsCaption(`last ${RECENT_DAYS} days`, recentCount(agent), agent.recent_scored, recent)}>
          {` · last ${RECENT_DAYS} days: ${recentCount(agent).toLocaleString()}${recent !== null ? ` (${fmtPct(recent)} passed)` : ""}, as in the header`}
        </span>
      )}
    </>
  );
}

/** The Setup card for a viewer: the agent as it is saved. */
function AgentSetupView({ agent }: { agent: Agent }) {
  const id = platformIdOf(agent);
  return (
    <Card title="Agent" testId="agent-setup">
      <Facts
        items={[
          { label: "Name", value: agent.name },
          { label: "Platform", value: providerLabel(agent.provider) },
          ...(id.value ? [{ label: id.label, value: <span className="break-all font-mono text-[12px]">{id.value}</span> }] : []),
          { label: "Language", value: agent.language },
        ]}
      />
      <FactText className="mt-3.5" label={agent.provider === "contact_center" ? "QA guidelines & coaching rubric" : "Prompt or description"} text={agent.description ?? ""} testId="agent-setup-prompt" />
      <PlatformDetails agent={agent} />
    </Card>
  );
}

function AgentView({ agent, loop }: { agent: Agent; loop: ReturnType<typeof useLoop> }) {
  const qc = useQueryClient();
  const navigate = useNavigate();
  const canEdit = useCanEdit();
  // the tab lives in the URL (?tab=), so back, refresh and a copied link keep it
  const [params, setParams] = useSearchParams();
  const on = useFeatureCheck();
  const asked = tabOf(params.get("tab"));
  const data: LoopData | undefined = loop.data;
  // Test calls is there only for an agent that can be phoned: anything else falls back to the default tab. A tab
  // whose feature is off (backend/app/features.py) falls back too; without the loop the default is Setup.
  const home: Tab = on("loop") ? "loop" : "setup";
  const hidden = (asked === "loop" && !on("loop")) || (asked === "calls" && !on("simulations")) || (asked === "traces" && !on("traces")) || (asked === "data" && !(canEdit && on("sources")));
  const tab: Tab = !asked || hidden || (asked === "calls" && (data ? !data.voice : loop.isError)) ? home : asked;
  const setTab = (t: Tab) =>
    setParams((p) => {
      const next = new URLSearchParams(p);
      next.set("tab", t);
      return next;
    });
  const [form, setForm] = useState(() => agentToForm(agent));
  const [savedAt, setSavedAt] = useState<number | null>(null);
  // issues whose released fix the last Setup save or Sync removed from the prompt: open again
  const [reopened, setReopened] = useState<number[]>([]);

  // only when what the form shows changed: saving the chat target must not throw away what is typed here
  const stored = JSON.stringify(agentToForm(agent));
  useEffect(() => {
    setForm(agentToForm(agent));
  }, [stored]);

  const dirty = useMemo(() => JSON.stringify(formToBody(form, agent)) !== JSON.stringify(formToBody(agentToForm(agent), agent)), [form, agent]);

  const refresh = (a: AgentUpdated) => {
    // the PATCH and sync answers carry no conversation stats: keep the cached ones, then read the agent again
    qc.setQueryData<Agent>(["agents", agent.id], (old) => old && { ...old, ...a });
    qc.invalidateQueries({ queryKey: ["agents", agent.id], exact: true });
    qc.invalidateQueries({ queryKey: ["agents"], exact: true });
    qc.invalidateQueries({ queryKey: loopKey(agent.id) }); // a prompt change is a new version
  };
  const save = useMutation({
    mutationFn: () => patch<AgentUpdated>(`/agents/${agent.id}`, formToBody(form, agent)),
    onSuccess: (a) => {
      refresh(a);
      setSavedAt(Date.now());
      setReopened(a.reopened ?? []);
    },
  });
  const sync = useMutation({
    mutationFn: () => post<AgentUpdated>(`/agents/${agent.id}/sync`),
    onSuccess: (a) => {
      refresh(a);
      setReopened(a.reopened ?? []);
    },
  });
  const remove = useMutation({
    mutationFn: () => del(`/agents/${agent.id}`),
    onSuccess: () => {
      qc.removeQueries({ queryKey: ["agents", agent.id] });
      qc.invalidateQueries({ queryKey: ["agents"] });
      navigate("/agents");
    },
  });
  const platform = agent.provider === "vapi" || agent.provider === "elevenlabs";
  const canSync = on("sync") && platform;
  const custom = agent.provider === "custom"; // runs in the team's own code: nothing to sync, phone or publish
  const formError = agentFormError(form);

  return (
    <>
      <PageHeader
        kicker="Agent"
        back={{ to: "/agents", label: "Agents" }}
        title={
          <span data-testid="agent-title" data-agent-id={agent.id}>
            {agent.name}
          </span>
        }
        docTitle={agent.name}
        badge={
          <span className="flex items-center gap-1.5">
            <Pill tone="grey" testId="agent-provider" attrs={{ "data-provider": agent.provider }}>
              {providerLabel(agent.provider)}
            </Pill>
            {data?.voice && (
              <Pill tone="accent" title="Can be phoned: test calls and voice UAT">
                <Mic className="h-3 w-3" /> Voice
              </Pill>
            )}
          </span>
        }
        subtitle={<StatStrip agent={agent} data={data} />}
        actions={
          canEdit && (
            <>
              {canSync && (
                // one width armed or not, and 10 s to confirm, so the confirm click lands on it (QA-AGT-5)
                <ConfirmButton variant="secondary" size="sm" icon={RefreshCw} testId="agent-sync-button" busy={sync.isPending} onConfirm={() => sync.mutate()} stableWidth armedMs={10000} confirmLabel={`Replace the prompt with the one on ${providerLabel(agent.provider)}?`}>
                  Sync from {providerLabel(agent.provider)}
                </ConfirmButton>
              )}
              <ConfirmButton variant="ghost" size="sm" icon={Trash2} testId="agent-delete" busy={remove.isPending} onConfirm={() => remove.mutate()} confirmLabel="Delete agent?">
                Delete
              </ConfirmButton>
            </>
          )
        }
      />

      <Tabs<Tab>
        testId="agent-tab"
        value={tab}
        onChange={(t) => {
          setTab(t);
          // new conversations may have failed since the loop was read
          if (t === "loop") qc.invalidateQueries({ queryKey: loopKey(agent.id) });
        }}
        className="mb-4"
        tabs={[
          ...(on("loop") ? [{ id: "loop" as Tab, label: "Issues & fixes" }] : []),
          ...(data?.voice && on("simulations") ? [{ id: "calls" as Tab, label: "Test calls" }] : []),
          ...(canEdit && on("sources") ? [{ id: "data" as Tab, label: "Data" }] : []),
          { id: "setup", label: "Setup" },
          { id: "metrics", label: "Metrics" },
          ...(on("traces") ? [{ id: "traces" as Tab, label: "Traces" }] : []),
        ]}
      />

      <ErrorNote error={sync.error ?? remove.error} className="mb-3" />
      {sync.isSuccess && !sync.isPending && (
        <Notice tone="green" className="mb-3" testId="agent-synced">
          Synced. The prompt, greeting, model and tools below now match {providerLabel(agent.provider)}.
        </Notice>
      )}

      {tab === home && canEdit && on("sources") && (
        <div className="mb-4">
          <AgentSources agentId={agent.id} />
        </div>
      )}

      {tab === "loop" &&
        (data ? (
          <LoopTab agent={agent} data={data} />
        ) : (
          <Card title="Issues & fixes">
            <p className="text-[13px] text-zinc-500">{loop.isError ? "Issues could not be loaded." : "Loading issues…"}</p>
          </Card>
        ))}

      {tab === "calls" && data && <TestCalls agent={agent} data={data} />}

      {tab === "data" && <AgentSources agentId={agent.id} />}

      {tab === "setup" && (
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
          <div className="space-y-4 xl:col-span-7">
            {!canEdit ? (
              <AgentSetupView agent={agent} />
            ) : (
              <Card
                title="Agent"
                testId="agent-setup"
                actions={
                  <>
                    {savedAt && !dirty && (
                      <span className="text-[12px] text-emerald-700" data-testid="agent-setup-saved">
                        Saved
                      </span>
                    )}
                    {dirty && (
                      <span className="text-[12px] text-amber-700" data-testid="agent-setup-unsaved">
                        Unsaved changes
                      </span>
                    )}
                    <Button variant="primary" size="sm" icon={Save} data-testid="agent-setup-save" busy={save.isPending} disabled={!dirty || !form.name.trim() || !!formError} title={formError || undefined} onClick={() => save.mutate()}>
                      Save
                    </Button>
                  </>
                }
              >
                <AgentFields form={form} onChange={setForm} lockProvider promptRows={16} />
                {platform && <PlatformDetails agent={agent} />}
                {on("webhooks") && agent.provider === "bolna" && typeof agent.provider_config?.webhook_token_hint === "string" && (
                  <WebhookAddress agentId={agent.id} hint={agent.provider_config.webhook_token_hint} />
                )}
                <p className="mt-3 text-[12px] leading-snug text-zinc-500">
                  {agent.provider === "contact_center"
                    ? "Saving changed guidelines records them as a new version under Versions, with your name."
                    : `Saving a changed prompt records it as a new version under Versions, with your name, and new fixes build on it.${custom ? "" : " Sync does the same with the platform's prompt."}`}
                </p>
                <ErrorNote error={save.error} className="mt-3" />
                {reopened.length > 0 && (
                  <Notice tone="amber" className="mt-3" testId="agent-reopened">
                    Reopened {reopened.length === 1 ? "1 issue" : `${reopened.length} issues`} ({reopened.map((id) => `#${id}`).join(", ")}) because the new prompt removed {reopened.length === 1 ? "its" : "their"} released fix.
                  </Notice>
                )}
              </Card>
            )}
            {on("test_suites") && <ChatTargetCard agent={agent} />}
            <KnowledgeBase agentId={agent.id} />
          </div>

          <div className="space-y-4 xl:col-span-5">
            {custom && <QuickConnect agentId={agent.id} />}
            {data && <VersionsStrip data={data} agentId={agent.id} />}
            {on("loop") && <AgentRepository agentId={agent.id} />}
            <Card title="Conversations" testId="agent-conversations">
              <div className="py-1 text-[13px] leading-relaxed text-zinc-500">
                {(agent.conversation_count ?? 0) === 0 ? (
                  <>
                    Nothing received from this agent yet.{" "}
                    {canEdit && `Send conversations to the API${on("sync") && !custom ? ", sync them from the platform" : ""}${on("traces") ? ", or export OTel traces to this server" : " or upload them"}; they are scored on arrival. `}
                    <Link to="/calls" className="font-medium text-link hover:underline">
                      Open conversations
                    </Link>
                    .
                  </>
                ) : (
                  <>
                    {/* all time, said in so many words: the header above counts the last 30 days */}
                    <AllTimeCounts agent={agent} />
                    .{" "}
                    <Link to={`/calls?agent_id=${agent.id}&environment=production`} data-testid="agent-view-conversations" className="font-medium text-link hover:underline">
                      <ClipboardList className="mr-1 inline h-3.5 w-3.5" />
                      View them
                    </Link>
                  </>
                )}
              </div>
            </Card>
          </div>
        </div>
      )}

      {tab === "metrics" && <AgentMetrics agentId={agent.id} />}

      {tab === "traces" && <Traces agentId={agent.id} />}
    </>
  );
}
