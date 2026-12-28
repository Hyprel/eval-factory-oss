// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// Queues of human reps and their scored calls. A queue is an agent with provider "contact_center": its calls, metrics
// and sources are the agent's own.
import { useMutation, useQueries, useQuery, useQueryClient } from "@tanstack/react-query";
import { Headphones, Plus, RefreshCw, Upload } from "lucide-react";
import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Card, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { ConnectData, DryRunResult, Failed, useConnectors, useReadNow, type Preview, type Source } from "../components/ConnectData";
import { EmptyState, ErrorNote, Field, Modal, Notice, Page, PageHeader, Pill, QueryState, StatusPill, VerdictPill } from "../components/ui";
import { get, patch, post, upload } from "../lib/api";
import { useCanEdit } from "../lib/auth";
import { asCallPage } from "../lib/hooks";
import { recentCount, recentPassRate, passTone } from "../lib/agentStats";
import { fmtDuration, fmtPct, fmtRelative, plural } from "../lib/format";
import type { Agent, AgentRow, CallAdded, CallBrief, CallPage } from "../lib/types";
import { callIsScoring } from "./Calls";

type Channel = "auto" | "left" | "right";
const CHANNELS: [Channel, string][] = [
  ["auto", "Automatic"],
  ["left", "Left channel"],
  ["right", "Right channel"],
];
const CALLS_PER_QUEUE = 50;

const text = (value: unknown) => (typeof value === "string" ? value : "");
const department = (queue: Agent) => text(queue.provider_config?.department);
const defaultChannel = (queue: Agent | undefined): Channel => CHANNELS.find(([c]) => c === queue?.provider_config?.default_agent_channel)?.[0] ?? "auto";

function ChannelChoice({ value, onChange, testId, label }: { value: Channel; onChange: (c: Channel) => void; testId: string; label: string }) {
  return (
    <div role="group" aria-label={label} data-testid={testId} className="flex flex-wrap gap-2">
      {CHANNELS.map(([channel, name]) => (
        <Button key={channel} size="sm" variant={value === channel ? "default" : "outline"} aria-pressed={value === channel} onClick={() => onChange(channel)}>
          {name}
        </Button>
      ))}
    </div>
  );
}

function CreateQueue({ onClose }: { onClose: () => void }) {
  const qc = useQueryClient();
  const [name, setName] = useState("");
  const [dept, setDept] = useState("");
  const [guidelines, setGuidelines] = useState("");
  const [language, setLanguage] = useState("en");
  const [channel, setChannel] = useState<Channel>("auto");
  const create = useMutation({
    mutationFn: () =>
      post<AgentRow>("/agents", {
        name: name.trim(),
        provider: "contact_center",
        description: guidelines,
        language: language.trim() || "en",
        provider_config: { queue_name: name.trim(), default_agent_channel: channel, ...(dept.trim() ? { department: dept.trim() } : {}) },
      }),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ["agents"] });
      onClose();
    },
  });
  return (
    <Modal
      open
      onClose={onClose}
      testId="cc-create-queue-modal"
      title="New queue"
      subtitle="A queue of human reps. Its calls are scored against the guidelines below."
      footer={
        <>
          <Button variant="outline" onClick={onClose}>
            Cancel
          </Button>
          <Button data-testid="cc-queue-submit" disabled={!name.trim() || create.isPending} onClick={() => create.mutate()}>
            {create.isPending ? "Creating…" : "Create queue"}
          </Button>
        </>
      }
    >
      <div className="space-y-3.5">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <Field label="Name" required>
            <Input aria-label="Name" data-testid="cc-queue-name" value={name} maxLength={200} onChange={(e) => setName(e.target.value)} placeholder="Card support" />
          </Field>
          <Field label="Department">
            <Input aria-label="Department" data-testid="cc-queue-department" value={dept} onChange={(e) => setDept(e.target.value)} placeholder="Customer care" />
          </Field>
        </div>
        <Field label="QA guidelines & coaching rubric" hint="What a good call sounds like. Judges read this to score each rep's call.">
          <Textarea rows={6} aria-label="QA guidelines & coaching rubric" data-testid="cc-queue-guidelines" value={guidelines} onChange={(e) => setGuidelines(e.target.value)} placeholder="Greet the caller, confirm who they are, …" />
        </Field>
        <Field label="Language" hint="A language code, such as en or hi.">
          <Input aria-label="Language" data-testid="cc-queue-language" value={language} onChange={(e) => setLanguage(e.target.value)} />
        </Field>
        <Field label="Default stereo agent channel" hint="The rep's side when a recording has the rep and the caller on separate channels. Automatic takes the side that speaks first, unless it only says hello.">
          <ChannelChoice label="Default stereo agent channel" testId="cc-queue-channel" value={channel} onChange={setChannel} />
        </Field>
        <ErrorNote error={create.error} />
      </div>
    </Modal>
  );
}

function UploadCall({ queues, onClose }: { queues: Agent[]; onClose: () => void }) {
  const qc = useQueryClient();
  const navigate = useNavigate();
  const [queueId, setQueueId] = useState(String(queues[0]?.id ?? ""));
  const queue = queues.find((q) => String(q.id) === queueId);
  const [repName, setRepName] = useState("");
  const [repId, setRepId] = useState("");
  const [transcript, setTranscript] = useState<File | null>(null);
  const [audio, setAudio] = useState<File | null>(null);
  const [picked, setPicked] = useState<Channel | null>(null);
  const channel = picked ?? defaultChannel(queue);
  const [externalId, setExternalId] = useState("");
  const add = useMutation({
    mutationFn: async () => {
      const metadata = { ...(repName.trim() ? { human_rep_name: repName.trim() } : {}), ...(repId.trim() ? { human_rep_id: repId.trim() } : {}), queue_name: queue?.name ?? "" };
      const fields: Record<string, string | Blob> = { agent_id: queueId, metadata: JSON.stringify(metadata) };
      if (externalId.trim()) fields.external_id = externalId.trim();
      if (audio) fields.file = audio;
      if (audio && channel !== "auto") fields.agent_channel = channel;
      if (transcript) fields.transcript = await transcript.text();
      return upload<CallAdded>("/calls/add", fields);
    },
    onSuccess: (call) => {
      for (const key of ["calls", "agents", "overview"]) void qc.invalidateQueries({ queryKey: [key] });
      if (!call.warning) {
        onClose();
        navigate(`/calls/${call.id}`);
      }
    },
  });
  const warned = add.data?.warning ? add.data : null;
  return (
    <Modal
      open
      onClose={onClose}
      testId="cc-upload-modal"
      title="Upload a call"
      subtitle="Add a transcript, a recording, or both. It is scored with the queue's metrics."
      footer={
        warned ? (
          <Button onClick={() => navigate(`/calls/${warned.id}`)}>Open conversation</Button>
        ) : (
          <>
            <Button variant="outline" onClick={onClose} disabled={add.isPending}>
              Cancel
            </Button>
            <Button data-testid="cc-upload-submit" disabled={!queueId || (!audio && !transcript) || add.isPending} onClick={() => add.mutate()}>
              {add.isPending ? "Uploading…" : "Upload"}
            </Button>
          </>
        )
      }
    >
      {warned ? (
        <Notice tone="amber">{warned.warning}</Notice>
      ) : (
        <div className="space-y-3">
          <Field label="Queue" required>
            <Select value={queueId} onValueChange={setQueueId}>
              <SelectTrigger aria-label="Queue" data-testid="cc-upload-queue">
                <SelectValue placeholder="Pick the queue" />
              </SelectTrigger>
              <SelectContent>
                {queues.map((q) => (
                  <SelectItem key={q.id} value={String(q.id)}>
                    {q.name}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </Field>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <Field label="Rep name">
              <Input aria-label="Rep name" data-testid="cc-upload-rep-name" value={repName} onChange={(e) => setRepName(e.target.value)} placeholder="Priya Nair" />
            </Field>
            <Field label="Rep ID">
              <Input aria-label="Rep ID" data-testid="cc-upload-rep-id" value={repId} onChange={(e) => setRepId(e.target.value)} placeholder="rep-1042" />
            </Field>
          </div>
          <Field label="Transcript" hint="A .txt file of “Agent: …” / “Caller: …” lines, or a .json array of turns.">
            <Input type="file" aria-label="Transcript" data-testid="cc-upload-transcript" accept=".txt,.json,text/plain,application/json" onChange={(e) => setTranscript(e.target.files?.[0] ?? null)} />
          </Field>
          <Field label="Audio" hint="MP3, WAV, OGG, FLAC, M4A or WebM, up to 80 MB. Audio without a transcript is transcribed, then scored.">
            <Input type="file" aria-label="Audio" data-testid="cc-upload-audio" accept="audio/*,.wav,.mp3,.ogg,.flac,.m4a,.webm" onChange={(e) => setAudio(e.target.files?.[0] ?? null)} />
          </Field>
          <Field label="Agent's channel" hint="For a stereo recording: the rep's side. Automatic takes the side that speaks first, unless it only says hello.">
            <ChannelChoice label="Agent's channel" testId="cc-upload-channel" value={channel} onChange={setPicked} />
          </Field>
          <Field label="Call ID" hint="Optional: your phone system's id for this call.">
            <Input aria-label="Call ID" data-testid="cc-upload-external-id" value={externalId} maxLength={200} spellCheck={false} onChange={(e) => setExternalId(e.target.value)} />
          </Field>
          <ErrorNote error={add.error} />
        </div>
      )}
    </Modal>
  );
}

/** One Genesys source of a queue: what it last did, a test read that stores nothing, and a read now. */
function SourceControls({ source }: { source: Source }) {
  const run = useReadNow(source);
  const canEdit = useCanEdit();
  const qc = useQueryClient();
  const toggle = useMutation({ mutationFn: () => patch<Source>(`/sources/${source.id}`, { enabled: !source.enabled }), onSuccess: () => qc.invalidateQueries({ queryKey: ["sources"] }) });
  const dryRun = useMutation({ mutationFn: () => post<Preview>(`/sources/${source.id}/dry-run`) });
  const last = source.latest_run;
  return (
    <div className="space-y-2" data-testid="cc-source" data-source-id={source.id}>
      <div className="flex flex-wrap items-center gap-2 text-[12px] text-zinc-500">
        <Pill tone={source.enabled ? "green" : "grey"}>{source.enabled ? "Genesys connected" : "Genesys off"}</Pill>
        <span role="status">{run.reading ? "Reading now…" : run.late ? "Still reading." : last ? `${last.status === "done" ? "Last read" : "Last read failed"} ${fmtRelative(last.started_at)}` : "Not read yet"}</span>
        <Button variant="outline" size="sm" data-testid="cc-dry-run" disabled={dryRun.isPending} onClick={() => dryRun.mutate()}>
          {dryRun.isPending ? "Testing…" : "Dry run"}
        </Button>
        <Button variant="outline" size="sm" data-testid="cc-pull-now" disabled={run.reading} onClick={run.start}>
          <RefreshCw /> Pull now
        </Button>
        {canEdit && (
          <Button variant="outline" size="sm" data-testid="cc-toggle-source" disabled={toggle.isPending} onClick={() => toggle.mutate()}>
            {source.enabled ? "Turn off" : "Turn on"}
          </Button>
        )}
      </div>
      <Failed error={dryRun.error ?? run.error ?? toggle.error} />
      {dryRun.data && <DryRunResult preview={dryRun.data} />}
    </div>
  );
}

function QueueRow({ queue, sources }: { queue: Agent; sources: Source[] }) {
  const count = recentCount(queue);
  const rate = recentPassRate(queue);
  return (
    <div className="space-y-2 border-b border-line px-4 py-3 last:border-0" data-testid="cc-queue-row" data-agent-id={queue.id}>
      <div className="flex flex-wrap items-center gap-x-5 gap-y-1">
        <div className="min-w-0 flex-1">
          <Link to={`/agents/${queue.id}`} className="text-[14px] font-semibold text-ink hover:text-link">
            {queue.name}
          </Link>
          <p className="text-[12px] text-zinc-500">{department(queue) || "No department"}</p>
        </div>
        <span className="text-[12px] text-zinc-500">{plural(count, "call")}</span>
        <span className={`text-[13px] font-medium ${passTone(rate)}`}>{rate === null ? "–" : fmtPct(rate)} passed</span>
        <span className="text-[12px] text-zinc-500">{queue.failed_count ?? 0} failed</span>
        <Link to={`/agents/${queue.id}?tab=metrics`} data-testid="cc-queue-metrics" className="text-[12px] font-medium text-link hover:underline">
          Metrics
        </Link>
      </div>
      {sources.length === 0 ? <p className="text-[12px] text-zinc-500">No connected source: calls are uploaded.</p> : sources.map((s) => <SourceControls key={s.id} source={s} />)}
    </div>
  );
}

function CallsTable({ queues }: { queues: Agent[] }) {
  const pages = useQueries({
    queries: queues.map((q) => ({
      queryKey: ["calls", "contact-center", q.id],
      queryFn: async () => asCallPage(await get<CallPage | CallBrief[]>("/calls", { agent_id: q.id, paged: true, limit: CALLS_PER_QUEUE })),
      refetchInterval: (query: { state: { data?: CallPage } }) => (query.state.data?.items.some(callIsScoring) ? 2000 : false),
    })),
  });
  const calls = pages.flatMap((p) => p.data?.items ?? []).sort((a, b) => Date.parse(b.call_started_at ?? b.created_at) - Date.parse(a.call_started_at ?? a.created_at));
  const error = pages.find((p) => p.error)?.error;
  return (
    <Card className="gap-2 pb-0" data-testid="cc-calls">
      <CardHeader>
        <CardTitle>Recent calls</CardTitle>
      </CardHeader>
      <ErrorNote error={error} className="m-3" />
      {calls.length === 0 ? (
        <p className="px-4 py-3 text-[13px] text-zinc-500">{pages.some((p) => p.isPending) ? "Loading calls…" : error ? "" : "No calls yet. Upload one, or connect Genesys."}</p>
      ) : (
        <div className="scroll-thin overflow-x-auto">
          <table className="tbl" data-testid="cc-calls-table">
            <thead>
              <tr>
                <th>Rep</th>
                <th>Queue</th>
                <th>Call</th>
                <th>Duration</th>
                <th>Verdict</th>
              </tr>
            </thead>
            <tbody>
              {calls.map((c) => (
                <tr key={c.id} data-testid="cc-call-row" data-call-id={c.id}>
                  <td className="whitespace-nowrap font-medium">{text(c.metadata?.human_rep_name) || "Not named"}</td>
                  <td className="whitespace-nowrap">{c.agent_name}</td>
                  <td className="max-w-[320px]">
                    <Link to={`/calls/${c.id}`} className="block truncate text-link hover:underline">
                      {c.title}
                    </Link>
                  </td>
                  <td className="whitespace-nowrap">
                    {fmtDuration(c.duration_s)} {c.has_recording && <Pill tone="grey">Audio</Pill>}
                  </td>
                  <td className="whitespace-nowrap">{callIsScoring(c) || c.status === "failed" ? <StatusPill status={c.status} /> : <VerdictPill success={c.success} status={c.status} unscored={c.unscored} notScored={c.metrics_not_scored} />}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Card>
  );
}

export default function ContactCenter() {
  const canEdit = useCanEdit();
  const connectors = useConnectors();
  // offered when the server has the connector (with data sources off there is none); the source routes are an admin's
  const sourcesOn = canEdit && !!connectors.data?.some((c) => c.name === "genesys_cloud");
  const queues = useQuery({ queryKey: ["agents", "contact-center"], queryFn: () => get<Agent[]>("/agents", { kind: "contact_center" }) });
  const sources = useQuery({ queryKey: ["sources"], queryFn: () => get<Source[]>("/sources"), enabled: sourcesOn });
  const [dialog, setDialog] = useState<"create" | "upload" | "connect" | null>(null);
  const none = !queues.data?.length;
  const genesys = (sources.data ?? []).filter((s) => s.connector === "genesys_cloud");
  return (
    <Page>
      <div data-testid="contact-center-page" className="space-y-4">
        <PageHeader
          kicker="Production"
          title="Contact center"
          subtitle="Score your human reps' calls against the same kind of metrics as your AI agents."
          actions={
            canEdit && (
              <>
                {sourcesOn && (
                  <Button variant="outline" data-testid="cc-connect-genesys" disabled={none} title={none ? "Create a queue first" : undefined} onClick={() => setDialog("connect")}>
                    Connect Genesys
                  </Button>
                )}
                <Button variant="outline" data-testid="cc-upload-call" disabled={none} title={none ? "Create a queue first" : undefined} onClick={() => setDialog("upload")}>
                  <Upload /> Upload call
                </Button>
                <Button data-testid="cc-create-queue" onClick={() => setDialog("create")}>
                  <Plus /> New queue
                </Button>
              </>
            )
          }
        />
        <Failed error={sources.error} />
        <QueryState query={queues}>
          {(list) =>
            list.length === 0 ? (
              <Card>
                <EmptyState testId="cc-empty" icon={Headphones} title="No queues yet">
                  {canEdit ? "Create a queue with New queue, then upload a call or connect Genesys." : "Queues show up here once an admin adds them."}
                </EmptyState>
              </Card>
            ) : (
              <div className="space-y-4">
                <Card className="gap-2 pb-0" data-testid="cc-queue-list">
                  <CardHeader>
                    <CardTitle>Queues</CardTitle>
                  </CardHeader>
                  {list.map((q) => (
                    <QueueRow key={q.id} queue={q} sources={genesys.filter((s) => s.agent_id === q.id)} />
                  ))}
                </Card>
                <CallsTable queues={list} />
              </div>
            )
          }
        </QueryState>
      </div>
      {dialog === "create" && <CreateQueue onClose={() => setDialog(null)} />}
      {dialog === "upload" && <UploadCall queues={queues.data ?? []} onClose={() => setDialog(null)} />}
      <ConnectData open={dialog === "connect"} onOpenChange={(open) => setDialog(open ? "connect" : null)} connector="genesys_cloud" agentFilter={(a) => a.provider === "contact_center"} />
    </Page>
  );
}
