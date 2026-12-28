// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowDown, Check, ChevronDown, ChevronLeft, ChevronRight, Copy, MessagesSquare, Plus, RefreshCw, Search, Upload, X } from "lucide-react";
import { type ReactNode, useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { Button, Card, CodeBlock, CopyButton, EmptyState, ErrorNote, Field, Input, Modal, Notice, Page, PageHeader, Pill, QueryState, SearchInput, Segmented, Select, StatusPill, TableSkeleton, Tabs, VerdictPill, cx, isActiveStatus, useCopy } from "../components/ui";
import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";
import { Button as UiButton } from "@/components/ui/button";
import { Input as UiInput } from "@/components/ui/input";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Tabs as SwitchTabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { api, get, post, upload } from "../lib/api";
import { useDefaultTimezone, useFeature } from "../lib/features";
import { useCanEdit } from "../lib/auth";
import { dayBoundsIn, fmtDateTime, fmtDuration, plural, providerLabel, resultName } from "../lib/format";
import { asCallPage, pollWhile, useAgents, useMe, useMetrics } from "../lib/hooks";
import { tzLabel } from "../lib/evalRules";
import { setAgentScope, useAgentScope } from "../lib/prefs";
import type { Agent, CallAdded, CallBrief, CallPage, ElevenLabsHook, Metric, Monitor, SyncResult } from "../lib/types";

/** A call is being scored, or waits for it, however long the queue is. One kept without scoring is "stored", and
 * the workers' sweep queues or settles a "received" one whose job was lost (services/scoring.py reconcile). */
export function callIsScoring(c: { status: string }): boolean {
  return isActiveStatus(c.status);
}

/** The dialog footer, rendered by each tab so its buttons can change with the tab. */
function Actions({ children }: { children: ReactNode }) {
  return <div className="-mx-4 -mb-3.5 mt-4 flex items-center justify-end gap-2 rounded-b-2xl border-t border-line bg-zinc-50 px-4 py-2.5">{children}</div>;
}

function SyncPanel({ onClose, agents }: { onClose: () => void; agents: Agent[] }) {
  const qc = useQueryClient();
  const syncable = agents.filter((a) => a.provider === "vapi" || a.provider === "elevenlabs" || a.provider === "bolna" || a.provider === "koreai" || a.provider === "sarvam");
  const [agent, setAgent] = useState<number | "">(syncable[0]?.id ?? "");
  const [limit, setLimit] = useState(25);
  const sync = useMutation({
    mutationFn: () => post<SyncResult>("/calls/sync", { agent_id: Number(agent), limit, evaluate: true }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["calls"] });
      qc.invalidateQueries({ queryKey: ["overview"] });
    },
  });
  if (syncable.length === 0) {
    return (
      <Notice tone="amber" testId="add-conv-sync-none">
        Call sync works with Vapi, ElevenLabs, Bolna, Kore.ai and Sarvam agents, and this project has none.{" "}
        <Link to="/agents" className="font-medium underline">
          Add or import one
        </Link>
        , or upload or send conversations instead.
      </Notice>
    );
  }
  if (sync.isSuccess) {
    return (
      <>
        <Notice tone="green" testId="add-conv-sync-result">
          {sync.data.imported === 0 ? "No new finished calls were found. Calls already imported are skipped." : `Imported ${plural(sync.data.imported, "new call")}. They are being scored now and will show a verdict shortly.`}
          {/* the same platform call is imported once per project: say when another agent already has some (R2) */}
          {(sync.data.skipped_other_agent ?? 0) > 0 && (
            <span data-testid="add-conv-sync-other-agent">
              {" "}
              {sync.data.skipped_other_agent === 1 ? "1 call was" : `${sync.data.skipped_other_agent} calls were`} already imported under another agent.
            </span>
          )}
        </Notice>
        <Actions>
          <Button variant="primary" data-testid="add-conv-sync-done" onClick={onClose}>
            Done
          </Button>
        </Actions>
      </>
    );
  }
  return (
    <>
      <div className="space-y-3">
        <p className="text-[12.5px] text-zinc-600">Pulls the agent's recent finished calls from Vapi, ElevenLabs, Bolna, Kore.ai or Sarvam and scores each new one with your production metrics. Kore.ai conversations come as text, as its PII policy returns them (masked text stays masked), without a recording. Sarvam conversations come with the recording (a WAV) and no per-turn times, so no response latency is derived; test calls are imported too and marked in their metadata.</p>
        <div className="grid grid-cols-3 gap-3">
          <Field label="Agent" className="col-span-2" required>
            <Select data-testid="add-conv-sync-agent" value={agent} onChange={(e) => setAgent(e.target.value ? Number(e.target.value) : "")}>
              {syncable.map((a) => (
                <option key={a.id} value={a.id}>
                  {a.name} ({providerLabel(a.provider)})
                </option>
              ))}
            </Select>
          </Field>
          <Field label="Most recent" hint="Up to 100.">
            <Input data-testid="add-conv-sync-limit" type="number" min={1} max={100} value={limit} onChange={(e) => setLimit(Math.min(100, Math.max(1, Number(e.target.value) || 1)))} />
          </Field>
        </div>
        <ErrorNote error={sync.error} />
      </div>
      <Actions>
        <Button data-testid="add-conv-cancel" onClick={onClose} disabled={sync.isPending}>
          Cancel
        </Button>
        <Button variant="primary" icon={RefreshCw} data-testid="add-conv-sync-submit" busy={sync.isPending} disabled={agent === ""} onClick={() => sync.mutate()}>
          {sync.isPending ? "Fetching calls" : "Sync calls"}
        </Button>
      </Actions>
    </>
  );
}

function UploadPanel({ onClose, agents }: { onClose: () => void; agents: Agent[] }) {
  const qc = useQueryClient();
  const navigate = useNavigate();
  const [agent, setAgent] = useState<number | "">("");
  const [audio, setAudio] = useState<File | null>(null);
  const [agentChannel, setAgentChannel] = useState<"auto" | "left" | "right">("auto");
  const [transcript, setTranscript] = useState<File | null>(null);
  const [externalId, setExternalId] = useState("");
  const add = useMutation({
    mutationFn: async () => {
      const fields: Record<string, string | Blob> = {};
      if (externalId.trim()) fields.external_id = externalId.trim();
      if (agent !== "") fields.agent_id = String(agent);
      if (audio) fields.file = audio;
      if (audio && agentChannel !== "auto") fields.agent_channel = agentChannel;
      if (transcript) fields.transcript = await transcript.text();
      return upload<CallAdded>("/calls/add", fields);
    },
    onSuccess: (call) => {
      qc.invalidateQueries({ queryKey: ["calls"] });
      qc.invalidateQueries({ queryKey: ["overview"] });
      if (!call.warning) {
        onClose();
        navigate(`/calls/${call.id}`);
      }
    },
  });
  if (add.data?.warning) {
    const id = add.data.id;
    return (
      <>
        <Notice tone="amber" testId="add-conv-warning">{add.data.warning}</Notice>
        <Actions>
          <Button variant="primary" data-testid="add-conv-open-call" onClick={() => navigate(`/calls/${id}`)}>
            Open conversation
          </Button>
        </Actions>
      </>
    );
  }
  return (
    <>
      <div className="space-y-3">
        <p className="text-[12.5px] text-zinc-600">Add a transcript, an audio recording, or both. The conversation is scored with your production metrics.</p>
        <Field label="Transcript" hint="A .txt file of “Agent: …” / “Caller: …” lines, or a .json array of turns.">
          <Input type="file" data-testid="add-conv-transcript-input" accept=".txt,.json,text/plain,application/json" onChange={(e) => setTranscript(e.target.files?.[0] ?? null)} />
        </Field>
        <Field label="Audio" hint="MP3, WAV, OGG, FLAC, M4A or WebM, up to 80 MB. Audio without a transcript is transcribed on the server, then scored.">
          <Input type="file" data-testid="add-conv-audio-input" accept="audio/*,.wav,.mp3,.ogg,.flac,.m4a,.webm" onChange={(e) => setAudio(e.target.files?.[0] ?? null)} />
        </Field>
        {audio && (
          <Field label="Agent's channel" hint="For a stereo recording with the agent on one channel and the caller on the other. Each channel is transcribed on its own.">
            <Select data-testid="add-conv-agent-channel" value={agentChannel} onChange={(e) => setAgentChannel(e.target.value as "auto" | "left" | "right")}>
              <option value="auto">Automatic (the side that speaks first, unless it only says hello)</option>
              <option value="left">Left channel</option>
              <option value="right">Right channel</option>
            </Select>
          </Field>
        )}
        <Field label="Call id" hint="Optional: your platform's id for this call. Upload its audio and its transcript separately under the same id to get one conversation; audio under the id of a synced call is attached to that call.">
          <Input data-testid="add-conv-external-id" value={externalId} onChange={(e) => setExternalId(e.target.value)} placeholder="e.g. call-2041" maxLength={200} spellCheck={false} />
        </Field>
        <Field label="Agent">
          <Select data-testid="add-conv-agent" value={agent} onChange={(e) => setAgent(e.target.value ? Number(e.target.value) : "")}>
            <option value="">Not linked</option>
            {agents.map((a) => (
              <option key={a.id} value={a.id}>
                {a.name}
              </option>
            ))}
          </Select>
        </Field>
        <ErrorNote error={add.error} />
      </div>
      <Actions>
        <Button data-testid="add-conv-cancel" onClick={onClose} disabled={add.isPending}>
          Cancel
        </Button>
        <Button variant="primary" icon={Upload} data-testid="add-conv-submit" busy={add.isPending} disabled={!audio && !transcript} onClick={() => add.mutate()}>
          {add.isPending ? "Uploading" : "Upload"}
        </Button>
      </Actions>
    </>
  );
}

type SnippetTab = "native" | "observe" | "vapi" | "elevenlabs" | "sarvam";

/** The project's ElevenLabs post-call webhook: its address, the pasted HMAC secret (write-only) and the setup steps. */
function ElevenLabsWebhook() {
  const qc = useQueryClient();
  const admin = useCanEdit();
  const hook = useQuery({ queryKey: ["el-webhook"], queryFn: () => get<ElevenLabsHook>("/integrations/elevenlabs-webhook") });
  const [secret, setSecret] = useState("");
  const origin = window.location.origin.replace(/\/$/, "");
  const save = useMutation({
    mutationFn: () => api<ElevenLabsHook>("/integrations/elevenlabs-webhook/secret", { method: "PUT", body: { secret: secret.trim() } }),
    onSuccess: (data) => {
      setSecret("");
      qc.setQueryData(["el-webhook"], data);
    },
  });
  const regenerate = useMutation({
    mutationFn: () => post<ElevenLabsHook>("/integrations/elevenlabs-webhook/token"),
    onSuccess: (data) => qc.setQueryData(["el-webhook"], data),
  });
  return (
    <div className="space-y-3" data-testid="el-webhook">
      <p className="text-[12.5px] leading-relaxed text-zinc-600">
        ElevenLabs sends every finished conversation here by itself, so there is no need to press Sync. One webhook covers every ElevenLabs agent in this project; an agent is matched by its ElevenLabs agent id (set on the agent's Setup page).
      </p>
      <QueryState query={hook}>
        {(data) => (
          <>
            <Field label="Webhook address">
              {data.path ? (
                <div className="flex items-center gap-2">
                  <Input readOnly value={`${origin}${data.path}`} className="font-mono text-[12px]" data-testid="el-webhook-url" aria-label="ElevenLabs webhook address" />
                  <CopyButton text={`${origin}${data.path}`} />
                </div>
              ) : (
                <p className="text-[12.5px] text-zinc-600">Only admins can see the address (it ends in {data.token_hint || "…"}).</p>
              )}
            </Field>
            {admin && (
              <>
                <Field
                  label="ElevenLabs secret"
                  hint={data.secret_saved ? `Saved ${data.secret_hint}${data.secret_saved_at ? ` on ${fmtDateTime(data.secret_saved_at)}` : ""}. It is never shown again; paste a new one to replace it.` : "ElevenLabs shows the secret once, when you add the webhook. Paste it here."}
                >
                  <div className="flex items-center gap-2">
                    <Input type="password" autoComplete="off" value={secret} onChange={(e) => setSecret(e.target.value)} placeholder={data.secret_saved ? "Paste a new secret to replace it" : "Paste the secret"} data-testid="el-webhook-secret" aria-label="ElevenLabs webhook secret" />
                    <Button variant="primary" busy={save.isPending} disabled={!secret.trim()} onClick={() => save.mutate()} data-testid="el-webhook-save">
                      Save
                    </Button>
                  </div>
                </Field>
                {save.error && <ErrorNote error={save.error} />}
                <div className="flex items-center gap-2">
                  <Button
                    busy={regenerate.isPending}
                    onClick={() => {
                      if (window.confirm("Make a new address? The current one stops working, so paste the new one into ElevenLabs.")) regenerate.mutate();
                    }}
                  >
                    New address
                  </Button>
                  <span className="text-[12px] text-zinc-500">Use this if the address was shared by mistake.</span>
                </div>
                {regenerate.error && <ErrorNote error={regenerate.error} />}
              </>
            )}
            {!data.secret_saved && <Notice tone="amber">No secret saved yet: ElevenLabs' calls are refused until you save it.</Notice>}
          </>
        )}
      </QueryState>
      <ol className="list-decimal space-y-1 pl-5 text-[12.5px] leading-relaxed text-zinc-600">
        <li>In ElevenLabs, open Settings → Webhooks and add a webhook with the address above. Choose HMAC as the authentication.</li>
        <li>Copy the secret ElevenLabs shows you and paste it above, then Save.</li>
        <li>In the agents settings, set the post-call webhook to this one and turn on transcription events. Audio events are not needed.</li>
      </ol>
    </div>
  );
}

/** The project's Sarvam Voice Agents webhook: its address, the pasted signing secret (write-only) and the setup steps. */
function SarvamWebhook() {
  const qc = useQueryClient();
  const admin = useCanEdit();
  const hook = useQuery({ queryKey: ["sarvam-webhook"], queryFn: () => get<ElevenLabsHook>("/integrations/sarvam-webhook") });
  const [secret, setSecret] = useState("");
  const origin = window.location.origin.replace(/\/$/, "");
  const save = useMutation({
    mutationFn: () => api<ElevenLabsHook>("/integrations/sarvam-webhook/secret", { method: "PUT", body: { secret: secret.trim() } }),
    onSuccess: (data) => {
      setSecret("");
      qc.setQueryData(["sarvam-webhook"], data);
    },
  });
  const regenerate = useMutation({
    mutationFn: () => post<ElevenLabsHook>("/integrations/sarvam-webhook/token"),
    onSuccess: (data) => qc.setQueryData(["sarvam-webhook"], data),
  });
  return (
    <div className="space-y-3" data-testid="sarvam-webhook">
      <p className="text-[12.5px] leading-relaxed text-zinc-600">
        Sarvam sends each finished inbound call here by itself, so there is no need to press Sync. One webhook covers every Sarvam agent in this project; an agent is matched by its Sarvam agent id (app id, set on the agent's Setup page). Outbound calls and campaigns come in with Sync.
      </p>
      <QueryState query={hook}>
        {(data) => (
          <>
            <Field label="Webhook address">
              {data.path ? (
                <div className="flex items-center gap-2">
                  <Input readOnly value={`${origin}${data.path}`} className="font-mono text-[12px]" data-testid="sarvam-webhook-url" aria-label="Sarvam webhook address" />
                  <CopyButton text={`${origin}${data.path}`} />
                </div>
              ) : (
                <p className="text-[12.5px] text-zinc-600">Only admins can see the address (it ends in {data.token_hint || "…"}).</p>
              )}
            </Field>
            {admin && (
              <>
                <Field
                  label="Sarvam signing secret"
                  hint={data.secret_saved ? `Saved ${data.secret_hint}${data.secret_saved_at ? ` on ${fmtDateTime(data.secret_saved_at)}` : ""}. It is never shown again; paste a new one to replace it.` : "Sarvam returns the signing_secret once, when you create the webhook config. Paste it here."}
                >
                  <div className="flex items-center gap-2">
                    <Input type="password" autoComplete="off" value={secret} onChange={(e) => setSecret(e.target.value)} placeholder={data.secret_saved ? "Paste a new secret to replace it" : "Paste the signing secret"} data-testid="sarvam-webhook-secret" aria-label="Sarvam webhook signing secret" />
                    <Button variant="primary" busy={save.isPending} disabled={!secret.trim()} onClick={() => save.mutate()} data-testid="sarvam-webhook-save">
                      Save
                    </Button>
                  </div>
                </Field>
                {save.error && <ErrorNote error={save.error} />}
                <div className="flex items-center gap-2">
                  <Button
                    busy={regenerate.isPending}
                    onClick={() => {
                      if (window.confirm("Make a new address? The current one stops working, so create the webhook config in Sarvam again with the new address.")) regenerate.mutate();
                    }}
                  >
                    New address
                  </Button>
                  <span className="text-[12px] text-zinc-500">Use this if the address was shared by mistake.</span>
                </div>
                {regenerate.error && <ErrorNote error={regenerate.error} />}
              </>
            )}
            {!data.secret_saved && <Notice tone="amber">No signing secret saved yet: Sarvam's calls are refused until you save it.</Notice>}
          </>
        )}
      </QueryState>
      <ol className="list-decimal space-y-1 pl-5 text-[12.5px] leading-relaxed text-zinc-600">
        <li>In Sarvam, create a webhook config (Voice Agents API, webhook configs) with the address above as its https url. Copy the signing_secret from the response: it is shown only once.</li>
        <li>Paste the signing secret above, then Save.</li>
        <li>On the deployment, set the webhook to that config's webhook_id. An inline url is not signed, and unsigned calls are refused here.</li>
      </ol>
    </div>
  );
}

function ApiPanel({ agents }: { agents: Agent[] }) {
  const [tab, setTab] = useState<SnippetTab>("native");
  const webhooksOn = useFeature("webhooks");
  const [agent, setAgent] = useState<number | "">("");
  const origin = window.location.origin.replace(/\/$/, "");
  const agentId = agent === "" ? (agents[0]?.id ?? 1) : agent;

  const snippets = useMemo(() => {
    const native = `# a transcript
curl -X POST ${origin}/api/v1/calls/add \\
  -H "X-API-Key: $VOICE_BENCH_API_KEY" \\
  -F 'agent_id=${agentId}' \\
  -F 'external_id=call-2041' \\
  -F 'transcript=Agent: Thanks for calling. How can I help?
Caller: I would like to book a cleaning.' \\
  -F 'metadata={"queue": "front-desk"}'

# or an audio file
curl -X POST ${origin}/api/v1/calls/add \\
  -H "X-API-Key: $VOICE_BENCH_API_KEY" \\
  -F 'agent_id=${agentId}' \\
  -F 'file=@call.mp3'`;
    const observe = `curl -X POST ${origin}/observability/v1/observe/ \\
  -H "X-API-Key: $VOICE_BENCH_API_KEY" \\
  -H "Content-Type: application/json" \\
  -d '{
    "agent": ${agentId},
    "call_id": "call-2041",
    "transcript_type": "generic",
    "transcript_json": [
      {"role": "Main Agent", "content": "Thanks for calling. How can I help?", "start_time": 0.0, "end_time": 2.1},
      {"role": "Testing Agent", "content": "I would like to book a cleaning.", "start_time": 2.8, "end_time": 4.9}
    ],
    "call_ended_reason": "customer-ended-call",
    "metadata": {"queue": "front-desk"},
    "dynamic_variables": {},
    "voice_recording_url": ""
  }'`;
    const vapi = `Server URL
${origin}/observability/v1/vapi/observe/?agent_id=${agentId}

HTTP header
X-API-Key: <an Ingest key from Settings>`;
    return { native, observe, vapi, elevenlabs: "", sarvam: "" };
  }, [origin, agentId]);

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <Segmented
          testId="add-conv-api-format"
          value={tab}
          onChange={setTab}
          options={[
            { value: "native", label: "Eval Factory API" },
            { value: "observe", label: "Observe endpoint" },
            { value: "vapi", label: "Vapi webhook" },
            ...(webhooksOn
              ? [
                  { value: "elevenlabs" as const, label: "ElevenLabs webhook" },
                  { value: "sarvam" as const, label: "Sarvam webhook" },
                ]
              : []),
          ]}
        />
        <Select className="!w-56" value={agent} onChange={(e) => setAgent(e.target.value ? Number(e.target.value) : "")} aria-label="Agent used in the example">
          <option value="">Example agent: {agents[0]?.name ?? "none yet"}</option>
          {agents.map((a) => (
            <option key={a.id} value={a.id}>
              {a.name} (id {a.id})
            </option>
          ))}
        </Select>
      </div>

      {tab === "native" && (
        <p className="text-[12.5px] leading-relaxed text-zinc-600">
          <span className="font-mono text-[12px] text-ink">POST /api/v1/calls/add</span> with the header <span className="font-mono text-[12px] text-ink">X-API-Key</span>. Send a <span className="font-mono text-[12px]">transcript</span> (plain “Speaker: text” lines or a JSON array of turns), an audio file such as MP3, or both in one multipart request. An audio file on its own is transcribed, then scored. <span className="font-mono text-[12px]">agent_id</span> is optional; sending the same <span className="font-mono text-[12px]">external_id</span> again updates the call.
        </p>
      )}
      {tab === "observe" && (
        <div className="space-y-1.5">
          <Notice tone="blue">Already forwarding calls to an observability platform in this shape? Point the same request here.</Notice>
          <p className="text-[12.5px] leading-relaxed text-zinc-600">
            <span className="font-mono text-[12px] text-ink">POST /observability/v1/observe/</span> with the header <span className="font-mono text-[12px] text-ink">X-API-Key</span> set to an Eval Factory API key. <span className="font-mono text-[12px]">agent</span> is the Eval Factory agent id or the platform's own assistant id; <span className="font-mono text-[12px]">transcript_type</span> is one of generic (the default), vapi, retell, elevenlabs.
          </p>
        </div>
      )}
      {tab === "vapi" && (
        <p className="text-[12.5px] leading-relaxed text-zinc-600">
          In Vapi, set the assistant's Server URL to the address below and add the API key as an <span className="font-mono text-[12px] text-ink">X-API-Key</span> header. Every end-of-call report is then stored and scored here. The server must be reachable from the internet.
        </p>
      )}

      {tab === "elevenlabs" ? (
        <ElevenLabsWebhook />
      ) : tab === "sarvam" ? (
        <SarvamWebhook />
      ) : (
        <>
      <div className="relative">
        <CodeBlock wrap={false} className="max-h-[46vh] pr-24" testId="add-conv-api-snippet">
          {snippets[tab]}
        </CodeBlock>
        <div className="absolute right-2 top-2">
          <CopyButton text={snippets[tab]} />
        </div>
      </div>
      <p className="text-[12.5px] text-zinc-600">
        Create the key under{" "}
        <Link to="/settings/api-keys" className="font-medium text-link hover:underline">
          Settings → API keys
        </Link>
        ; the Ingest type is enough. It is shown once, so store it as <span className="font-mono text-[12px]">VOICE_BENCH_API_KEY</span> where your calls are sent from.
      </p>
        </>
      )}
    </div>
  );
}

type AddTab = "upload" | "sync" | "api";

function AddDialog({ open, onClose, agents }: { open: boolean; onClose: () => void; agents: Agent[] }) {
  const [tab, setTab] = useState<AddTab>("upload");
  const syncOn = useFeature("sync");
  return (
    <Modal open={open} onClose={onClose} testId="add-conv-dialog" title="Add conversations" width={tab === "api" ? "max-w-3xl" : "max-w-lg"}>
      <Tabs
        className="-mt-1.5 mb-3.5"
        testId="add-conv-tab"
        value={tab}
        onChange={setTab}
        tabs={[
          { id: "upload", label: "Upload file" },
          ...(syncOn ? [{ id: "sync" as const, label: "Sync from platform" }] : []),
          { id: "api", label: "Send by API" },
        ]}
      />
      {tab === "upload" && <UploadPanel onClose={onClose} agents={agents} />}
      {tab === "sync" && syncOn && <SyncPanel onClose={onClose} agents={agents} />}
      {tab === "api" && <ApiPanel agents={agents} />}
    </Modal>
  );
}

/** Where a conversation came from when it is not plain production traffic: one short label. */
function originTag(c: CallBrief): { label: string; title: string; tone: "blue" | "grey" } | null {
  if (c.environment === "uat") return { label: "UAT", title: "Placed in UAT: not counted in production", tone: "blue" };
  if (c.environment === "test") return { label: "Test suite", title: "From a test suite run: not counted in production", tone: "grey" };
  if (c.metadata?.check === true && c.metadata?.simulated === true) {
    return { label: "Simulated check", title: "Simulated check: replayed on the released prompt (a model played the caller), no live platform connected. Not counted in production", tone: "grey" };
  }
  if (c.metadata?.simulated === true) {
    return c.metadata.purpose === "confirm"
      ? { label: "Check call", title: "Production check call: placed to confirm a fix in production. Not counted in production", tone: "grey" }
      : { label: "Test call", title: "Test call", tone: "grey" };
  }
  return null;
}

/** Router state a conversation is opened with: the list's query string, so its back link returns to the same filters,
 * and the conversations of the list page as shown, so it can step to the previous and next one. */
export type FromList = { list?: string; ids?: number[]; total?: number };

/** A short id as it is, and the last 8 characters of a long one: enough to tell conversations apart in a list; the copy
 * button has the whole id. */
export const shortId = (id: string) => (id.length <= 12 ? id : id.slice(-8));

function CopyId({ id }: { id: string }) {
  const { copied, copy, manual } = useCopy();
  return (
    // a click in the copy dialog bubbles (React tree) to the row, which would open the conversation
    <span className="inline-flex" onClick={(e) => e.stopPropagation()}>
      <UiButton variant="ghost" size="icon" className="size-5" data-testid="call-row-copy-id" aria-label={`Copy conversation ID ${id}`} title={copied ? "Copied" : "Copy the full ID"} onClick={(e) => copy(id, e.currentTarget)}>
        {copied ? <Check /> : <Copy />}
      </UiButton>
      {manual}
    </span>
  );
}

function CallTable({ items, onOpen, from, tz }: { items: CallBrief[]; onOpen: (id: number) => void; from: FromList; tz: string }) {
  return (
    <table className="tbl" data-testid="calls-table">
      <thead>
        <tr>
          {/* on a phone (below sm) Time moves under the id and What failed is left out, so the result shows without swiping */}
          <th className="w-px whitespace-nowrap max-sm:hidden">
            <span className="inline-flex items-center gap-1" title="Newest first">
              Time <ArrowDown className="h-3 w-3" aria-label="newest first" />
            </span>
          </th>
          <th>Conversation</th>
          <th className="max-lg:hidden">Agent</th>
          <th>Result</th>
          <th className="max-sm:hidden" title="Metrics that missed their pass rule. Only a Deciding one fails the conversation">
            What failed
          </th>
          <th className="text-right max-md:hidden">Length</th>
        </tr>
      </thead>
      <tbody>
        {items.map((c) => {
          const failed = (c.failed_metrics ?? []).map(resultName);
          const id = c.external_id || `call ${c.id}`;
          const tag = originTag(c);
          const when = fmtDateTime(c.call_started_at ?? c.created_at, tz);
          return (
            <tr
              key={c.id}
              className="row-link"
              data-testid="call-row"
              data-call-id={c.id}
              data-external-id={c.external_id || undefined}
              data-status={c.status}
              data-scoring={callIsScoring(c) ? "true" : "false"}
              onClick={() => onOpen(c.id)}
            >
              <td className="num whitespace-nowrap font-mono text-[12px] text-zinc-500 max-sm:hidden" data-testid="call-row-time">
                {when}
              </td>
              <td className="max-w-[380px] max-sm:max-w-[200px]">
                <span className="flex min-w-0 items-center gap-2">
                  <Link
                    to={`/calls/${c.id}`}
                    state={from}
                    data-testid="call-row-link"
                    data-title-source={c.title_source}
                    onClick={(e) => e.stopPropagation()}
                    className="min-w-0 truncate font-medium text-ink hover:text-link hover:underline"
                    title={c.customer_number ? `${c.title} · ${c.customer_number}` : c.title}
                  >
                    {c.title}
                  </Link>
                  {tag && (
                    <Pill size="sm" tone={tag.tone} title={tag.title} testId="call-origin-tag" attrs={{ "data-origin": tag.label }}>
                      {tag.label}
                    </Pill>
                  )}
                </span>
                <span className="mt-0.5 flex items-center gap-1 text-[11.5px] text-zinc-500">
                  <span className="font-mono" data-testid="call-row-short-id" title={id}>
                    {shortId(id)}
                  </span>
                  <CopyId id={id} />
                  <span className="num whitespace-nowrap sm:hidden">· {when}</span>
                </span>
              </td>
              <td className="max-w-[240px] truncate text-zinc-600 max-lg:hidden" data-testid="call-row-agent" title={c.agent_name || undefined}>
                {c.agent_name || <span className="text-zinc-400">Not linked</span>}
              </td>
              <td className="whitespace-nowrap">{callIsScoring(c) || c.status === "failed" ? <StatusPill status={c.status} testId="call-status-pill" /> : <VerdictPill testId="call-verdict-pill" success={c.success} status={c.status} unscored={c.unscored} notScored={c.metrics_not_scored} />}</td>
              <td className="max-w-[320px] max-sm:hidden">
                {failed.length > 0 && (
                  <span className="flex flex-wrap items-center gap-1">
                    <Badge variant="destructive" className="h-auto max-w-full whitespace-normal text-left" title={`Missed its pass rule: ${failed[0]}`} data-testid="call-failed-metric" data-metric-name={failed[0]}>
                      {failed[0]}
                    </Badge>
                    {failed.length > 1 && (
                      <Badge variant="outline" title={failed.slice(1).join(", ")} data-testid="call-failed-more">
                        +{failed.length - 1}
                      </Badge>
                    )}
                  </span>
                )}
              </td>
              <td className="num whitespace-nowrap text-right text-zinc-600 max-md:hidden">{fmtDuration(c.duration_s)}</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

const PAGE_SIZE = 50;
const FILTER_KEYS = ["q", "success", "metric_id", "metric_passed", "metric_status", "metric_value", "meta_key", "meta_value", "no_label", "from", "to", "days"] as const;

/** ?metric_status= with a metric (from a Trends row): what the chip says. */
const METRIC_STATUS_CHIP: Record<string, string> = {
  ok: "scored by",
  not_applicable: "not applicable for",
  error: "could not be scored by",
};

/** ?days=N: the last N days in the project's time zone, as Overview and Trends count them (1 to 365). */
function parseDays(raw: string | null): string {
  const n = Number(raw ?? "");
  return Number.isInteger(n) && n >= 1 && n <= 365 ? String(n) : "";
}

/** ?environment=: what the Production / Tests / All switch shows (`production` when it is missing). `uat` and
 * `simulation` come from older links and name one kind of test conversation; the switch shows none of its three then. */
const SUBTITLE: Record<string, string> = {
  production: "Conversations your agents handled in production, scored with your metrics.",
  test: "Test conversations: test suite runs, simulated checks and UAT calls. They are never counted in production.",
  all: "Every conversation, production and test.",
  uat: "UAT calls only. They are never counted in production.",
  simulation: "Simulated checks only. They are never counted in production.",
};

/** The chip a non-default environment shows (production is the default view and All has no filter). */
const ENVIRONMENT_SWITCH: [string, string][] = [
  ["production", "Production"],
  ["test", "Tests"],
  ["all", "All"],
];

const ENVIRONMENT_CHIP: Record<string, string> = {
  test: "tests only (test suite runs, simulated checks and UAT calls)",
  uat: "UAT calls only",
  simulation: "simulated checks only",
};

/** ?success= as the chip says it. */
const VERDICT_CHIP: Record<string, string> = { true: "passed", false: "failed", scored: "passed or failed", incomplete: "incomplete", none: "not scored" };

type Chip = { key: string; testId: string; label: string; title?: string; aria?: string; attrs?: Record<`data-${string}`, string | number | undefined>; remove: () => void };

/** The failed-metric filter: a menu with a search box, as a project can have dozens of metrics. Down and Up move the
 * highlight, typing narrows the list and Enter picks the highlighted one; the chosen metric is ticked. */
function FailedMetricMenu({ metrics: loaded, value, onChange }: { metrics: Metric[] | undefined; value: string; onChange: (id: string) => void }) {
  const metrics = loaded ?? [];
  const [open, setOpen] = useState(false);
  const [text, setText] = useState("");
  const [active, setActive] = useState(0);
  const needle = text.trim().toLowerCase();
  const options = [...(needle || !loaded ? [] : [{ id: "", name: "Any failed metric" }]), ...metrics.filter((m) => m.name.toLowerCase().includes(needle)).map((m) => ({ id: String(m.id), name: m.name }))];
  const picked = metrics.find((m) => String(m.id) === value);
  const choose = (id: string) => {
    onChange(id);
    setOpen(false);
  };
  const move = (to: number) => {
    const next = Math.max(0, Math.min(options.length - 1, to));
    setActive(next);
    document.getElementById(`failed-metric-option-${next}`)?.scrollIntoView({ block: "nearest" });
  };
  return (
    <Popover
      open={open}
      onOpenChange={(next) => {
        setOpen(next);
        setText("");
        if (next) setActive(Math.max(0, [{ id: "" }, ...metrics.map((m) => ({ id: String(m.id) }))].findIndex((o) => o.id === value)));
      }}
    >
      <PopoverTrigger asChild>
        <UiButton variant="outline" className="w-[200px] justify-between font-normal" data-testid="failed-metric-filter" aria-label="Filter by failed metric">
          <span className="truncate">{picked ? `Failed: ${picked.name}` : "Any failed metric"}</span>
          <ChevronDown className="opacity-60" />
        </UiButton>
      </PopoverTrigger>
      <PopoverContent className="w-72">
        <UiInput
          autoFocus
          value={text}
          onChange={(e) => {
            setText(e.target.value);
            setActive(0);
          }}
          onKeyDown={(e) => {
            if (e.key === "ArrowDown" || e.key === "ArrowUp") {
              e.preventDefault();
              move(active + (e.key === "ArrowDown" ? 1 : -1));
            } else if (e.key === "Enter" && options[active]) {
              e.preventDefault();
              choose(options[active].id);
            }
          }}
          placeholder="Search metrics"
          aria-label="Search metrics"
          aria-controls="failed-metric-options"
          aria-activedescendant={options[active] ? `failed-metric-option-${active}` : undefined}
          data-testid="failed-metric-search"
        />
        <div id="failed-metric-options" className="mt-1 max-h-64 overflow-y-auto" role="listbox" aria-label="Failed metrics" data-testid="failed-metric-options">
          {options.map((o, i) => {
            const chosen = o.id === (picked ? value : "");
            return (
              <UiButton
                key={o.id || "any"}
                id={`failed-metric-option-${i}`}
                variant="ghost"
                tabIndex={-1}
                className={cn("h-auto min-h-7 w-full justify-between whitespace-normal py-1 text-left font-normal", i === active && "bg-accent text-accent-foreground")}
                role="option"
                aria-selected={chosen}
                aria-checked={chosen}
                data-checked={chosen ? "true" : undefined}
                data-testid="failed-metric-option"
                data-metric-id={o.id}
                data-active={i === active ? "true" : undefined}
                onMouseEnter={() => setActive(i)}
                onClick={() => choose(o.id)}
              >
                {o.name}
                {chosen && <Check className="shrink-0" />}
              </UiButton>
            );
          })}
          {options.length === 0 && <p className="px-2.5 py-2 text-[12.5px] text-zinc-500">{loaded ? `No metric matches "${text.trim()}".` : "Loading metrics…"}</p>}
        </div>
      </PopoverContent>
    </Popover>
  );
}

/** ?from= and ?to= as YYYY-MM-DD; anything else (a hand-typed link) is no date. */
function validDay(raw: string | null): string {
  if (!raw || !/^\d{4}-\d{2}-\d{2}$/.test(raw)) return "";
  const d = new Date(`${raw}T00:00:00Z`); // a real calendar day reads back the same; 2026-02-31 rolls over to March
  return !Number.isNaN(d.getTime()) && d.toISOString().startsWith(raw) ? raw : "";
}

// a day is the project's day, the same clock the Time column shows
const dayStart = (d: string, tz: string) => (d ? dayBoundsIn(d, tz).start : undefined);
const dayEnd = (d: string, tz: string) => (d ? dayBoundsIn(d, tz).end : undefined);

export default function Calls({ tabs }: { tabs?: ReactNode }) {
  const [params, setParams] = useSearchParams();
  const scope = useAgentScope();
  const agents = useAgents();
  const metrics = useMetrics();
  const navigate = useNavigate();
  const [adding, setAdding] = useState(false);
  const canEdit = useCanEdit();
  const evalsOn = useFeature("online_evals");
  const syncOn = useFeature("sync");

  const f = {
    q: params.get("q") ?? "",
    success: params.get("success") ?? "",
    metric_id: params.get("metric_id") ?? "",
    metric_passed: params.get("metric_passed") ?? "",
    metric_status: Object.hasOwn(METRIC_STATUS_CHIP, params.get("metric_status") ?? "") ? (params.get("metric_status") ?? "") : "",
    metric_value: params.get("metric_value") ?? "",
    meta_key: params.get("meta_key") ?? "",
    meta_value: params.get("meta_value") ?? "",
    no_label: params.get("no_label") === "true" ? "true" : "",
    from: validDay(params.get("from")),
    to: validDay(params.get("to")),
    days: parseDays(params.get("days")),
    environment: Object.hasOwn(SUBTITLE, params.get("environment") ?? "") ? (params.get("environment") ?? "") : "",
  };
  const view = f.environment || "production";
  const page = Math.max(0, Number(params.get("page") ?? 0) || 0);
  // From after To (typed, or from a link) matches nothing: say so instead of an unexplained empty list
  const inverted = !!f.from && !!f.to && f.from > f.to;
  const filtered = FILTER_KEYS.some((k) => f[k]) || Object.hasOwn(ENVIRONMENT_CHIP, view);
  // ?agent_id=N (e.g. from an agent's Setup tab) wins over the agent picked on the Agents page while it is in the URL;
  // so do ?agent_id=all (every agent: the Overview and Trends links, so the list matches the tile) and
  // ?agent_id=none (conversations linked to no agent).
  const urlAgentParam = params.get("agent_id") ?? "";
  const urlAgentRaw = Number(urlAgentParam);
  const urlAgent = Number.isInteger(urlAgentRaw) && urlAgentRaw > 0 ? urlAgentRaw : null;
  const urlAgentWord = urlAgentParam === "all" || urlAgentParam === "none" ? urlAgentParam : null;
  const agentId = urlAgentWord ? null : (urlAgent ?? scope);
  const me = useMe();
  const defaultTz = useDefaultTimezone(); // until the project's own zone arrives (older servers send none)
  const tz = me.data?.project.timezone || defaultTz;
  const agentName = (id: number | null) => (id === null ? "" : (agents.data ?? []).find((a) => a.id === id)?.name ?? `agent ${id}`);

  const [draft, setDraft] = useState(f.q);
  useEffect(() => setDraft(f.q), [f.q]);
  // the URL as of the latest render: the search box's delayed update must merge with a filter picked meanwhile, not
  // overwrite it with the params its timer captured (QA-CALL-3)
  const paramsRef = useRef(params);
  paramsRef.current = params;
  const update = (changes: Record<string, string>) => {
    const next = new URLSearchParams(paramsRef.current);
    for (const [k, v] of Object.entries(changes)) {
      if (v) next.set(k, v);
      else next.delete(k);
    }
    if (!("page" in changes)) next.delete("page");
    paramsRef.current = next;
    setParams(next, { replace: true });
  };
  useEffect(() => {
    if (draft === f.q) return;
    const t = window.setTimeout(() => update({ q: draft.trim() }), 350);
    return () => window.clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [draft]);

  // The agent picked in the sidebar is a filter like the others: it goes into the address, so it shows as a chip and a
  // copied link keeps it. Picking another agent there later changes the address with it.
  const lastScope = useRef(scope);
  useEffect(() => {
    const picked = lastScope.current !== scope;
    lastScope.current = scope;
    if (picked) update({ agent_id: scope === null ? "" : String(scope) });
    else if (scope !== null && !urlAgentParam) update({ agent_id: String(scope) });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [scope, urlAgentParam]);

  const query = {
    paged: true,
    limit: PAGE_SIZE,
    offset: page * PAGE_SIZE,
    agent_id: urlAgentWord ?? agentId ?? undefined,
    q: f.q || undefined,
    success: f.success || undefined,
    metric_id: f.metric_id || undefined,
    metric_passed: f.metric_id ? f.metric_passed || undefined : undefined,
    metric_status: f.metric_id ? f.metric_status || undefined : undefined,
    metric_value: f.metric_id && f.metric_value ? f.metric_value : undefined,
    meta_key: f.meta_key && (f.meta_value || f.no_label) ? f.meta_key : undefined,
    meta_value: f.meta_key && f.meta_value && !f.no_label ? f.meta_value : undefined,
    no_label: f.no_label && (f.meta_key || f.metric_id) ? "true" : undefined,
    from: dayStart(f.from, tz),
    to: dayEnd(f.to, tz),
    days: f.days || undefined,
    environment: view === "all" ? undefined : view,
  };
  const calls = useQuery({
    queryKey: ["calls", "page", query],
    queryFn: async () => asCallPage(await get<CallPage | CallBrief[]>("/calls", query)),
    placeholderData: (prev) => prev,
    refetchInterval: (q) => pollWhile(q, (d) => d.items.some(callIsScoring), 2000),
  });
  // Intent values for the filter come from the monitor's metadata breakdown.
  const intents = useQuery({
    queryKey: ["monitor", { agentId: urlAgentWord === "none" ? "all" : (agentId ?? "all"), days: "90" }],
    queryFn: () => get<Monitor>("/monitor", { agent_id: urlAgentWord === "none" ? "all" : (agentId ?? "all"), days: 90 }),
    staleTime: 60_000,
    retry: false,
    enabled: evalsOn, // the intent filter's values; without Trends the filter has none to offer
  });
  const intentValues = (intents.data?.breakdowns ?? []).find((b) => b.key === "intent" && b.source !== "metric")?.values.filter((v) => !v.no_label).map((v) => v.value).filter(Boolean) ?? [];
  const intentFilter = f.meta_key === "intent" && !f.no_label ? f.meta_value : "";

  const fromList = (data: CallPage): FromList => ({ list: params.toString(), ids: data.items.map((c) => c.id), total: data.total });

  const total = calls.data?.total ?? 0;
  const first = total === 0 ? 0 : page * PAGE_SIZE + 1;
  const last = Math.min(total, page * PAGE_SIZE + (calls.data?.items.length ?? 0));
  const metricName = f.metric_id ? (metrics.data ?? []).find((m) => String(m.id) === f.metric_id)?.name : undefined;

  const metricLabel = () => {
    const name = metricName ?? `metric ${f.metric_id}`;
    if (f.no_label && !f.meta_key) return `${name}: (no label)`;
    if (f.metric_value) return `${name}: ${f.metric_value}`;
    if (f.metric_status) return `${METRIC_STATUS_CHIP[f.metric_status]}: ${name}${f.metric_passed === "false" ? " (failed)" : ""}`;
    if (f.metric_passed === "true") return `passed: ${name}`;
    if (f.metric_passed === "false") return `failed: ${name}`;
    return `scored by: ${name}`;
  };
  // Every filter in force, each a chip that removes it (and each is in the address)
  const chips: Chip[] = [];
  if (f.q) chips.push({ key: "q", testId: "calls-chip-search", label: `search: "${f.q}"`, remove: () => { setDraft(""); update({ q: "" }); } });
  if (f.success) chips.push({ key: "success", testId: "calls-chip-verdict", label: `result: ${VERDICT_CHIP[f.success] ?? f.success}`, remove: () => update({ success: "" }) });
  if (f.metric_id) {
    chips.push({
      key: "metric",
      testId: "calls-chip-metric",
      attrs: { "data-metric-status": f.metric_status || undefined },
      label: metricLabel(),
      remove: () => update({ metric_id: "", metric_passed: "", metric_value: "", metric_status: "", no_label: f.meta_key ? f.no_label : "" }),
    });
  }
  if (f.meta_key && (f.meta_value || f.no_label)) {
    chips.push({
      key: "meta",
      testId: "calls-chip-meta",
      label: `${f.meta_key}: ${f.no_label ? "(no label)" : f.meta_value}`,
      title: f.no_label ? `Conversations with no usable metadata.${f.meta_key} (missing, empty, a number, or longer than 60 characters). Remove this filter` : undefined,
      remove: () => update({ meta_key: "", meta_value: "", no_label: "" }),
    });
  }
  if (f.from) chips.push({ key: "from", testId: "calls-chip-from", label: `from ${f.from}`, remove: () => update({ from: "" }) });
  if (f.to) chips.push({ key: "to", testId: "calls-chip-to", label: `to ${f.to}`, remove: () => update({ to: "" }) });
  if (f.days) {
    chips.push({
      key: "days",
      testId: "calls-chip-days",
      attrs: { "data-days": f.days },
      label: `${f.days === "1" ? "today" : `last ${f.days} days`} (${tzLabel(tz)})`,
      title: `Conversations of today and the ${Number(f.days) - 1} days before, midnight to midnight in the project's time zone (${tz}), as Overview and Trends count them. Remove this filter to show every date.`,
      aria: `Remove period filter: last ${f.days} days`,
      remove: () => update({ days: "" }),
    });
  }
  if (urlAgentWord !== null) {
    chips.push({
      key: "agent-word",
      testId: "calls-chip-agent",
      attrs: { "data-agent-id": urlAgentWord },
      label: urlAgentWord === "all" ? "all agents" : "no agent",
      title:
        urlAgentWord === "all"
          ? `Every agent, whatever is picked on the Agents page.${scope !== null ? ` Remove this filter to show only ${agentName(scope)}'s conversations (the agent picked on the Agents page).` : ""}`
          : "Conversations linked to no agent. Remove this filter to show every agent's conversations.",
      aria: `Remove agent filter: ${urlAgentWord === "all" ? "all agents" : "no agent"}`,
      remove: () => update({ agent_id: "" }),
    });
  }
  if (urlAgent !== null) {
    chips.push({
      key: "agent",
      testId: "calls-chip-agent",
      attrs: { "data-agent-id": urlAgent },
      label: `agent: ${agentName(urlAgent)}`,
      title: "Remove this filter to show every agent's conversations",
      aria: `Remove agent filter: ${agentName(urlAgent)}`,
      remove: () => {
        setAgentScope(null); // every agent: the link's and the sidebar's choice both go
        update({ agent_id: "" });
      },
    });
  }
  if (Object.hasOwn(ENVIRONMENT_CHIP, view)) {
    chips.push({ key: "environment", testId: "calls-chip-environment", attrs: { "data-environment": view }, label: ENVIRONMENT_CHIP[view], title: "Remove this filter to go back to production conversations", remove: () => update({ environment: "" }) });
  }

  return (
    <Page width="wide">
      <PageHeader
        kicker="Production"
        title="Conversations"
        subtitle={SUBTITLE[view]}
        actions={
          canEdit && (
            <Button variant="primary" icon={Plus} data-testid="calls-add-button" onClick={() => setAdding(true)}>
              Add conversations
            </Button>
          )
        }
      />
      {tabs}

      <div className="mb-3 flex flex-wrap items-center gap-2">
        <SwitchTabs activationMode="manual" value={view} onValueChange={(v) => update({ environment: v === "production" ? "" : v })}>
          <TabsList className="h-8 w-auto" data-testid="calls-environment" aria-label="Which conversations">
            {ENVIRONMENT_SWITCH.map(([value, label]) => (
              <TabsTrigger key={value} value={value} className="flex-none" data-testid={`calls-environment-${value}`}>
                {label}
              </TabsTrigger>
            ))}
          </TabsList>
        </SwitchTabs>
        <SearchInput data-testid="calls-search" className="w-72 max-sm:w-full" placeholder="Search id, number or transcript" value={draft} onChange={(e) => setDraft(e.target.value)} aria-label="Search conversations" />
        <Select data-testid="verdict-filter" className="!w-[132px]" value={f.success} onChange={(e) => update({ success: e.target.value })} aria-label="Filter by verdict">
          <option value="">Any verdict</option>
          <option value="true">Passed</option>
          <option value="false">Failed</option>
          <option value="scored">Scored</option>
          <option value="incomplete">Incomplete</option>
          <option value="none">Not scored</option>
        </Select>
        <FailedMetricMenu
          metrics={metrics.data ?? (metrics.isError ? [] : undefined)}
          value={f.metric_id && f.metric_passed === "false" ? f.metric_id : ""}
          onChange={(id) => update({ metric_id: id, metric_passed: id ? "false" : "", metric_value: "", metric_status: "", no_label: f.meta_key ? f.no_label : "" })}
        />
        <Select
          className="!w-[150px]"
          data-testid="intent-filter"
          value={intentFilter}
          onChange={(e) => update({ meta_key: e.target.value ? "intent" : "", meta_value: e.target.value })}
          aria-label="Filter by intent"
          title="Uses metadata.intent sent with each conversation"
        >
          <option value="">Any intent</option>
          {intentValues.map((v) => (
            <option key={v} value={v}>
              {v}
            </option>
          ))}
          {intentFilter && !intentValues.includes(intentFilter) && <option value={intentFilter}>{intentFilter}</option>}
        </Select>
        <span className="inline-flex items-center gap-1.5">
          <input type="date" data-testid="calls-from-date" className={cx("ctl !w-[132px]", !f.from && "ctl-empty")} value={f.from} max={f.to || undefined} onChange={(e) => update({ from: e.target.value })} aria-label="From date" />
          <span className="text-[12px] text-zinc-400">to</span>
          <input type="date" data-testid="calls-to-date" className={cx("ctl !w-[132px]", !f.to && "ctl-empty")} value={f.to} min={f.from || undefined} onChange={(e) => update({ to: e.target.value })} aria-label="To date" />
        </span>
        {(filtered || urlAgent !== null || urlAgentWord !== null) && (
          <Button
            variant="ghost"
            size="sm"
            icon={X}
            data-testid="calls-clear-filters"
            onClick={() => {
              setDraft("");
              setAgentScope(null);
              setParams(new URLSearchParams(), { replace: true });
            }}
          >
            Clear filters
          </Button>
        )}
      </div>
      {inverted && (
        <Notice tone="amber" className="mb-3" testId="calls-inverted-dates">
          <span>
            The From date ({f.from}) is after the To date ({f.to}), so no conversation can match.{" "}
            <button type="button" data-testid="calls-swap-dates" className="font-medium text-link hover:underline" onClick={() => update({ from: f.to, to: f.from })}>
              Swap the dates
            </button>
          </span>
        </Notice>
      )}
      {chips.length > 0 && (
        <div className="mb-3 flex flex-wrap items-center gap-1.5 text-[12px] text-zinc-500" data-testid="calls-extra-filters">
          Filtered by
          {chips.map((c) => (
            <UiButton key={c.key} variant="outline" className="h-[22px] gap-1 rounded-md px-[7px] text-[11.5px] font-medium text-zinc-600" data-testid={c.testId} {...c.attrs} onClick={c.remove} title={c.title ?? "Remove this filter"} aria-label={c.aria ?? `Remove filter: ${c.label}`}>
              {c.label} <X />
            </UiButton>
          ))}
        </div>
      )}

      {calls.data?.searched_from && !f.from && !f.to && !f.days && (
        <p className="mb-2 text-[12px] text-zinc-500" data-testid="calls-search-range">
          Words are searched in the last 31 days. Choose a date to search further back. Ids and numbers are found at any time.
        </p>
      )}
      <Card pad={false} testId="calls-list">
        <QueryState query={calls} skeleton={<TableSkeleton rows={12} columns={6} />}>
          {(data) => {
            const scoring = data.items.filter(callIsScoring).length; // only this page's rows are known
            return data.items.length === 0 ? (
              filtered ? (
                <EmptyState icon={Search} title="No conversations match these filters" testId="calls-empty-filtered">
                  Widen the date range or clear a filter{metricName ? ` (currently: failed ${metricName})` : ""}.
                </EmptyState>
              ) : (
                <EmptyState
                  testId="calls-empty"
                  icon={MessagesSquare}
                  title={agentId ? `No conversations for ${agentName(agentId)}` : urlAgentWord === "none" ? "No conversations without an agent" : view === "production" ? "No production conversations" : "No conversations"}
                  accent={agentId || urlAgentWord === "none" ? undefined : "yet."}
                  action={
                    canEdit && (
                      <Button variant="primary" icon={Plus} data-testid="calls-empty-add-button" onClick={() => setAdding(true)}>
                        Add conversations
                      </Button>
                    )
                  }
                >
                  {!canEdit ? "They show up here once an admin adds them or your platform sends them." : syncOn ? "Upload a transcript or recording, pull recent calls from Vapi or ElevenLabs, or post them from any platform." : "Upload a transcript or recording, or post them from any platform."} Each conversation is scored by the metrics set to run on production conversations.
                </EmptyState>
              )
            ) : (
              <>
                {scoring > 0 && (
                  <p role="status" data-testid="calls-scoring-banner" className="border-b border-line px-3.5 py-2 text-[12.5px] text-sky-700">
                    Scoring {plural(scoring, "conversation")}
                    {data.total > PAGE_SIZE ? " on this page" : ""}…
                  </p>
                )}
                <CallTable items={data.items} tz={tz} from={fromList(data)} onOpen={(id) => navigate(`/calls/${id}`, { state: fromList(data) })} />
              </>
            );
          }}
        </QueryState>
      </Card>
      {total > 0 && (
        <div className="mt-3 flex items-center justify-between gap-3">
          <span className="text-[11.5px] font-medium text-zinc-400" data-testid="calls-range" data-total={total}>
            {first.toLocaleString()}–{last.toLocaleString()} of {total.toLocaleString()}, newest first
            {calls.isFetching && calls.isPlaceholderData ? " · loading" : ""}
          </span>
          <span className="flex items-center gap-2">
            <Button size="sm" icon={ChevronLeft} data-testid="calls-page-newer" disabled={page === 0} onClick={() => update({ page: page > 1 ? String(page - 1) : "" })}>
              Newer
            </Button>
            <Button size="sm" data-testid="calls-page-older" disabled={last >= total} onClick={() => update({ page: String(page + 1) })}>
              Older <ChevronRight className="h-3.5 w-3.5" />
            </Button>
          </span>
        </div>
      )}
      {canEdit && <AddDialog open={adding} onClose={() => setAdding(false)} agents={agents.data ?? []} />}
    </Page>
  );
}
