// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// Connect data: pick a connector, fill its form, save the source off, test read it, then turn it on or keep it off.
// Opened from an agent's Data tab and from Settings → Ingestion. Admins only (the routes are).
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Database, Plus, RefreshCw } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import type { components } from "../lib/api.gen";
import { ApiError, errorText, get, patch, post } from "../lib/api";
import { fmtDateTime, fmtRelative, plural } from "../lib/format";
import { useAgents } from "../lib/hooks";
import type { Agent, Credential } from "../lib/types";

type Schemas = components["schemas"];
export type Connector = Schemas["Connector"];
export type Source = Schemas["SourceRow"];
export type Run = Schemas["SourceRunRow"];
export type Preview = Schemas["DryRunPreview"];

/** The connectors of this server. Everything that shows a connector to a person shares this one query. */
export function useConnectors() {
  return useQuery({ queryKey: ["connectors"], queryFn: () => get<Connector[]>("/connectors") });
}

/** What a person reads for a stored source's connector: its display name, or the plain name when the file is gone. */
export function useConnectorName(): (name: string) => string {
  const { data } = useConnectors();
  return (name) => data?.find((c) => c.name === name)?.display_name ?? name;
}

type Field = { enum?: string[]; items?: { type?: string }; type?: string; title?: string; description?: string; default?: unknown; $ref?: string; properties?: Record<string, Field>; required?: string[]; anyOf?: Field[] };
type Schema = Field & { $defs?: Record<string, Field> };
export type Values = Record<string, unknown>;

const ROLE_LABEL: Record<string, string> = { user: "User", assistant: "Agent", human_agent: "Human agent", system: "System" };
const EVERY: [string, string][] = [
  ["15", "Every 15 minutes"],
  ["60", "Every hour"],
  ["120", "Every 2 hours"],
  ["360", "Every 6 hours"],
  ["1440", "Every day"],
];

const MAX_PER_RUN = "500";
const MAX_PER_RUN_LABEL = "Most conversations per read";
const MAX_PER_RUN_WRONG = "Enter a whole number from 1 to 2000.";
const maxPerRunOk = (text: string) => /^\d+$/.test(text) && Number(text) >= 1 && Number(text) <= 2000;

/** A `str | None` field: one plain type and null. Blank text then means null. */
function nullable(field: Field): { type: string } | null {
  const plain = (field.anyOf ?? []).filter((f) => f.type !== "null");
  const type = plain.length === 1 ? plain[0].type : undefined;
  return field.anyOf?.some((f) => f.type === "null") && (type === "string" || type === "integer" || type === "number") ? { type } : null;
}

/** A required yes/no with no default starts answered "off"; a required one that may be null starts as null. */
function startingConfig(schema: Schema | undefined): Values {
  const out: Values = {};
  for (const key of schema?.required ?? []) {
    const field = schema?.properties?.[key];
    if (!field || field.default !== undefined) continue;
    if (field.type === "boolean") out[key] = false;
    else if (nullable(field)) out[key] = null;  // blank is an answer for a field that may be null
  }
  return out;
}

/** `missing_external_id` → `Missing external ID`. */
export function humanize(code: string) {
  const text = code.replace(/_/g, " ").replace(/\bid\b/g, "ID");
  return text.charAt(0).toUpperCase() + text.slice(1);
}

export function Failed({ error }: { error: unknown }) {
  if (!error) return null;
  return (
    <Alert variant="destructive">
      <AlertDescription className="min-w-0 whitespace-pre-wrap [overflow-wrap:anywhere]">{errorText(error)}</AlertDescription>
    </Alert>
  );
}

/** One sentence for a person, with the server's own words folded below it. */
function Problem({ error, said, testId }: { error: unknown; said: string; testId: string }) {
  if (!error) return null;
  return (
    <Alert variant="destructive" data-testid={testId}>
      <AlertDescription className="min-w-0 [overflow-wrap:anywhere]">
        <p>{said}</p>
        <Collapsible>
          <CollapsibleTrigger className="mt-1 text-[12px] underline underline-offset-2">Technical details</CollapsibleTrigger>
          <CollapsibleContent>
            <p className="mt-1 whitespace-pre-wrap text-[11.5px]">{errorText(error)}</p>
          </CollapsibleContent>
        </Collapsible>
      </AlertDescription>
    </Alert>
  );
}

function saidOfSave(error: unknown): string {
  const status = error instanceof ApiError ? error.status : 0;
  const text = errorText(error);
  if (status === 409 && text.includes("connector credential")) return "A key with that name already exists: pick another key name, nothing you typed is lost.";
  if (status === 409) return "A source with that name already exists: pick another name, nothing you typed is lost.";
  if (status === 422 && text.includes("new_credential.secret")) return "The key does not match what this connector needs, and nothing you typed is lost.";
  if (status === 422) return `Not accepted, and nothing you typed is lost: ${text.split("\n")[0]}`;
  return "This could not be saved, and nothing you typed is lost.";
}

function saidOfTest(error: unknown): string {
  return error instanceof ApiError && error.status === 504 ? "The test read took too long to finish." : "The test read did not work.";
}

export function Row({ label, hint, error, errorId, children }: { label: string; hint?: string; error?: string; errorId?: string; children: ReactNode }) {
  return (
    <div className="space-y-1.5">
      <Label>{label}</Label>
      {children}
      {hint && <p className="text-[12px] text-muted-foreground">{hint}</p>}
      {error && (
        <p id={errorId} role="alert" className="text-[12px] text-destructive" data-testid="field-error">
          {error}
        </p>
      )}
    </div>
  );
}

/** The settings of a connector, from its Config's JSON schema. A field left empty is not sent, so the default holds. */
export function ConfigFields({ schema, defs, values, onChange, missing = [] }: { schema: Field; defs: Record<string, Field>; values: Values; onChange: (v: Values) => void; missing?: string[] }) {
  const set = (key: string, value: unknown) => {
    const next = { ...values };
    if (value === undefined) delete next[key];
    else next[key] = value;
    onChange(next);
  };
  return (
    <>
      {Object.entries(schema.properties ?? {}).map(([key, raw]) => {
        const field: Field = raw.$ref ? { ...defs[raw.$ref.split("/").pop() ?? ""], title: raw.title } : raw;
        const label = `${field.title ?? key}${schema.required?.includes(key) ? " *" : ""}`;
        const shown = field.default === undefined ? undefined : typeof field.default === "string" ? field.default : JSON.stringify(field.default);
        if (field.properties) {
          return (
            <fieldset key={key} className="space-y-3 rounded-lg border border-border p-3">
              <legend className="px-1 text-[12.5px] font-medium">{humanize(label)}</legend>
              <ConfigFields schema={field} defs={defs} values={(values[key] as Values) ?? {}} onChange={(v) => set(key, Object.keys(v).length ? v : undefined)} />
            </fieldset>
          );
        }
        if (field.type === "boolean") {
          return (
            <div key={key} className="flex items-center gap-2">
              <Switch aria-label={label} checked={Boolean(values[key] ?? field.default)} onCheckedChange={(v) => set(key, v)} />
              <Label>{label}</Label>
            </div>
          );
        }
        if (field.enum?.every((v) => typeof v === "string")) {
          return (
            <Row key={key} label={label} hint={field.description}>
              <Select value={String(values[key] ?? field.default ?? "")} onValueChange={(v) => set(key, v)}>
                <SelectTrigger aria-label={label} data-testid={`source-config-${key}`}>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {field.enum.map((v) => (
                    <SelectItem key={v} value={v}>
                      {humanize(v)}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </Row>
          );
        }
        if (field.type === "array" && field.items?.type === "string") {
          // split and join round-trip exactly, so a comma can be typed; the connector trims and drops blank entries
          return (
            <Row key={key} label={label} hint={field.description ?? "Separate with commas."} error={missing.includes(key) ? "Fill this in." : undefined} errorId={`source-config-${key}-error`}>
              <Input aria-label={label} data-testid={`source-config-${key}`} value={((values[key] as string[] | undefined) ?? []).join(",")} onChange={(e) => set(key, e.target.value === "" ? undefined : e.target.value.split(","))} />
            </Row>
          );
        }
        const orNull = nullable(field);
        const kind = field.type ?? orNull?.type;
        const numeric = kind === "integer" || kind === "number";
        if (kind === "string" || numeric) {
          return (
            <Row key={key} label={label} hint={field.description} error={missing.includes(key) ? "Fill this in." : undefined} errorId={`source-config-${key}-error`}>
              <Input
                aria-label={label}
                aria-invalid={missing.includes(key) || undefined}
                aria-describedby={missing.includes(key) ? `source-config-${key}-error` : undefined}
                data-testid={`source-config-${key}`}
                type={numeric ? "number" : "text"}
                placeholder={shown}
                value={String(values[key] ?? "")}
                onChange={(e) => set(key, e.target.value === "" ? (orNull ? null : undefined) : numeric ? Number(e.target.value) : e.target.value)}
              />
            </Row>
          );
        }
        return (
          <Row key={key} label={label} hint="JSON" error={missing.includes(key) ? "Fill this in." : undefined} errorId={`source-config-${key}-error`}>
            <Textarea
              aria-label={label}
              aria-invalid={missing.includes(key) || undefined}
              aria-describedby={missing.includes(key) ? `source-config-${key}-error` : undefined}
              data-testid={`source-config-${key}`}
              placeholder={shown}
              value={typeof values[key] === "string" ? (values[key] as string) : values[key] === undefined ? "" : JSON.stringify(values[key])}
              onChange={(e) => {
                const text = e.target.value;
                let value: unknown = text === "" ? undefined : text;
                try {
                  value = JSON.parse(text);
                } catch {
                  // kept as typed; the server says what does not fit
                }
                set(key, value);
              }}
            />
          </Row>
        );
      })}
    </>
  );
}

export function Rejections({ list }: { list: Run["rejections"] }) {
  if (!list.length) return null;
  return (
    <ul className="min-w-0 space-y-0.5 whitespace-pre-wrap text-[12px] text-red-700 [overflow-wrap:anywhere]" data-testid="source-rejections">
      {list.slice(0, 20).map((r, i) => (
        <li key={i}>
          {r.ref}: {humanize(r.reason_code)}
          {r.detail ? ` (${r.detail})` : ""}
        </li>
      ))}
      {list.length > 20 && <li>and {list.length - 20} more</li>}
    </ul>
  );
}

export function DryRunResult({ preview }: { preview: Preview }) {
  const { report } = preview;
  return (
    <div className="min-w-0 space-y-3" data-testid="dry-run-result">
      <p className="text-[12.5px]">
        {fmtDateTime(preview.last_cutoff)} to {fmtDateTime(preview.cutoff)}: {report.accepted} accepted, {report.rejected.length} rejected. Nothing was stored.
      </p>
      {report.warnings.map((w) => (
        <Alert key={w} variant="warning">
          <AlertDescription className="min-w-0 whitespace-pre-wrap [overflow-wrap:anywhere]">{w}</AlertDescription>
        </Alert>
      ))}
      <Rejections list={report.rejected} />
      {preview.conversations.map((c) => (
        <div key={c.external_id} className="min-w-0 overflow-hidden rounded-lg border border-border p-3" data-testid="dry-run-conversation">
          <div className="mb-1 font-mono text-[12px] text-muted-foreground [overflow-wrap:anywhere]">{c.external_id}</div>
          {c.steps
            .filter((s) => s.kind === "turn")
            .map((s, i) => (
              <p key={i} className="whitespace-pre-wrap text-[12.5px] [overflow-wrap:anywhere]">
                <span className="font-medium">{ROLE_LABEL[String(s.role)] ?? String(s.role)}: </span>
                {String(s.content)}
              </p>
            ))}
        </div>
      ))}
    </div>
  );
}

/** A connector as one pickable card. One that cannot be used says so, and why on request. */
function ConnectorCard({ connector, onPick }: { connector: Connector; onPick: () => void }) {
  const broken = Boolean(connector.error);
  return (
    <div className="flex min-w-0 flex-col gap-2 rounded-lg border border-border p-3" data-testid="connect-connector" data-connector={connector.name} data-usable={broken ? "false" : "true"}>
      <div className="flex items-center gap-2">
        <Database className="size-4 shrink-0 text-muted-foreground" />
        <span className="min-w-0 text-[13px] font-medium [overflow-wrap:anywhere]" data-testid="connector-display-name">{connector.display_name}</span>
        {connector.custom && <Badge variant="secondary" data-testid="connector-custom">Custom</Badge>}
      </div>
      <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-0.5 text-[12px] text-muted-foreground">
        <code className="select-all font-mono text-[11.5px] [overflow-wrap:anywhere]" data-testid="connector-name" title="Click to select the name">{connector.name}</code>
        <span className="[overflow-wrap:anywhere]">{connector.file}</span>
      </div>
      {connector.description && <p className="text-[12.5px] text-muted-foreground [overflow-wrap:anywhere]">{connector.description}</p>}
      {broken ? (
        <Collapsible>
          <div className="flex items-center justify-between gap-2">
            <span className="text-[12.5px] text-amber-800">Not working yet</span>
            <CollapsibleTrigger asChild>
              <Button size="sm" variant="outline">
                See why
              </Button>
            </CollapsibleTrigger>
          </div>
          <CollapsibleContent>
            <p className="mt-2 whitespace-pre-wrap text-[12px] text-muted-foreground [overflow-wrap:anywhere]" data-testid="connector-error">
              {connector.error}
            </p>
          </CollapsibleContent>
        </Collapsible>
      ) : (
        <div className="flex justify-end">
          <Button size="sm" data-testid={`connect-pick-${connector.name}`} onClick={onPick}>
            Connect
          </Button>
        </div>
      )}
    </div>
  );
}

type Props = {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  agentId?: number;
  /** Opens on this connector's form; "Back" still shows the others. */
  connector?: string;
  /** Narrows the agents offered when no `agentId` is given. */
  agentFilter?: (agent: Agent) => boolean;
};

export function ConnectData({ open, onOpenChange, agentId, connector, agentFilter }: Props) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-xl scroll-pb-24 pb-0" data-testid="connect-data">
        {open && <Connect agentId={agentId} connector={connector} agentFilter={agentFilter} close={() => onOpenChange(false)} />}
      </DialogContent>
    </Dialog>
  );
}

function Connect({ agentId, connector, agentFilter, close }: Omit<Props, "open" | "onOpenChange"> & { close: () => void }) {
  const qc = useQueryClient();
  const connectors = useConnectors();
  const credentials = useQuery({ queryKey: ["credentials"], queryFn: () => get<Credential[]>("/credentials") });
  const agents = useAgents();
  const [picked, setPicked] = useState<Connector | null>(null);
  const [lastPicked, setLastPicked] = useState("");
  const [saved, setSaved] = useState<Source | null>(null);
  const [preview, setPreview] = useState<Preview | null>(null);
  const [failedAt, setFailedAt] = useState<"save" | "test">("save");
  const [seeThem, setSeeThem] = useState(false);
  const [name, setName] = useState<string | null>(null);
  const [agent, setAgent] = useState(agentId === undefined ? "" : String(agentId));
  const [config, setConfig] = useState<Values>({});
  const [credential, setCredential] = useState("");
  const [newKey, setNewKey] = useState(false);
  const [keyName, setKeyName] = useState("");
  const [secrets, setSecrets] = useState<Record<string, string>>({});
  const [poll, setPoll] = useState("120");
  const [maxPerRun, setMaxPerRun] = useState(MAX_PER_RUN);
  const [start, setStart] = useState("");
  const [evaluate, setEvaluate] = useState(true);
  const [testedSnap, setTestedSnap] = useState("");
  const [savedSnap, setSavedSnap] = useState("");
  const [savedEvaluate, setSavedEvaluate] = useState(true);
  const [savedMaxPerRun, setSavedMaxPerRun] = useState(MAX_PER_RUN);
  const [replacedKey, setReplacedKey] = useState("");
  const [tried, setTried] = useState(false);

  const keys = (credentials.data ?? []).filter((c) => c.provider === "connector");
  const agentName = agents.data?.find((a) => String(a.id) === agent)?.name;
  const shownName = name ?? [picked?.display_name, agentName].filter(Boolean).join(" · ");
  const schema = picked?.config_schema as Schema | undefined;
  const secretNames = picked?.secret_names ?? [];
  const labelOf = (n: string) => picked?.secret_labels[n] ?? n;
  const makingKey = secretNames.length > 0 && (newKey || (credentials.isSuccess && keys.length === 0 && !saved));
  const missingConfig = (schema?.required ?? []).filter((k) => config[k] === undefined);
  const configOk = missingConfig.length === 0;
  const keyComplete = keyName.trim() !== "" && secretNames.every((n) => (secrets[n] ?? "") !== "");
  const usingNewKey = makingKey && keyComplete;  // an unfinished new key is never sent
  const keyOk = secretNames.length === 0 || (makingKey ? keyComplete : credential !== "");
  const maxOk = maxPerRunOk(maxPerRun);
  const ready = Boolean(picked) && shownName.trim() !== "" && agent !== "" && configOk && keyOk && maxOk;
  const fingerprint = (key: string) => JSON.stringify([shownName.trim(), agent, config, key, poll, start]);
  const current = fingerprint(usingNewKey ? `new:${keyName.trim()}:${JSON.stringify(secrets)}` : `id:${credential}`);
  const stale = preview !== null && testedSnap !== current;
  const unsaved = saved !== null && (savedSnap !== current || savedEvaluate !== evaluate || savedMaxPerRun !== maxPerRun);
  const found = preview ? preview.report.accepted + preview.report.updated + preview.report.skipped : 0;
  const unread = preview ? preview.report.rejected.length : 0;
  const unreadable = found === 0 && unread > 0;
  const canTurnOn = preview !== null && !stale && !unreadable;
  const nameMissing = shownName.trim() === "";
  const blocked = nameMissing || !configOk || !maxOk;

  const refresh = () => {
    qc.invalidateQueries({ queryKey: ["sources"] });
    qc.invalidateQueries({ queryKey: ["credentials"] });
  };

  /** Saves the source off; what it saved, and the form's fingerprint once the key is the stored one. */
  const persist = async (): Promise<{ source: Source; snap: string }> => {
    if (!picked) throw new Error("No connector");
    const shared = { name: shownName.trim(), agent_id: Number(agent), config, poll_interval_minutes: Number(poll), evaluate, max_conversations_per_run: Number(maxPerRun) };
    const secret = () => Object.fromEntries(secretNames.map((n) => [n, secrets[n]]));
    let source: Source;
    let credentialId = credential;
    if (saved) {
      if (usingNewKey) {  // a key made after the first save goes through the key route; PATCH takes only an id
        const earlier = keys.find((k) => String(k.id) === credential)?.name;
        const made = await post<Credential>("/credentials", { provider: "connector", name: keyName.trim(), secret: secret() });
        credentialId = String(made.id);
        if (credential !== "") setReplacedKey(earlier ?? "the earlier key");
        setCredential(credentialId);
        setSecrets({});
        setNewKey(false);
        setKeyName("");
      }
      source = await patch<Source>(`/sources/${saved.id}`, { ...shared, credential_id: credentialId === "" ? null : Number(credentialId), quiet_window_minutes: saved.quiet_window_minutes, enabled: false });
    } else {
      source = await post<Source>("/sources", {
        ...shared,
        connector: picked.name,
        ...(secretNames.length === 0 ? {} : usingNewKey ? { new_credential: { name: keyName.trim(), secret: secret() } } : { credential_id: Number(credential) }),
        start_at: start ? new Date(`${start}T00:00:00`).toISOString() : null,
      });
      credentialId = source.credential_id === null ? "" : String(source.credential_id);
      setSecrets({}); // the key is stored now; its text is not kept in the page
      setNewKey(false);
      setCredential(credentialId);
    }
    const snap = fingerprint(`id:${credentialId}`);
    setSaved(source);
    setSavedSnap(snap);
    setSavedEvaluate(evaluate);
    setSavedMaxPerRun(maxPerRun);
    return { source, snap };
  };

  const test = useMutation({
    mutationFn: async () => {
      setPreview(null);
      setFailedAt("save");
      const { source, snap } = await persist();
      setFailedAt("test");
      return { preview: await post<Preview>(`/sources/${source.id}/dry-run`), snap };
    },
    onSuccess: (r) => {
      setPreview(r.preview);
      setTestedSnap(r.snap);
      setSeeThem(true);
    },
    onSettled: refresh,
  });
  // the judge switch and the limit are sent here: they need no new test, but must not be lost
  const turnOn = useMutation({
    mutationFn: () => patch<Source>(`/sources/${saved?.id}`, { enabled: true, evaluate, ...(maxPerRun === savedMaxPerRun ? {} : { max_conversations_per_run: Number(maxPerRun) }) }),
    onSuccess: () => {
      refresh();
      close();
    },
  });
  const keepOff = useMutation({
    mutationFn: async () => {
      if (unsaved) await persist();
    },
    onSuccess: () => {
      refresh();
      close();
    },
  });

  const pick = (c: Connector) => {
    if (c.name !== lastPicked) {  // another connector: a clean form, the agent kept, no typed secret carried over
      setName(null);
      setConfig(startingConfig(c.config_schema as Schema));
      setCredential("");
      setNewKey(false);
      setKeyName("");
      setSecrets({});
      setPoll("120");
      setMaxPerRun(MAX_PER_RUN);
      setStart("");
      setEvaluate(true);
      setPreview(null);
      setTestedSnap("");
      test.reset();
    }
    setLastPicked(c.name);
    setPicked(c);
  };
  const preselected = connectors.data?.find((c) => c.name === connector && !c.error);
  useEffect(() => {
    if (preselected && !lastPicked) pick(preselected);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [preselected?.name]);

  if (!picked) {
    return (
      <>
        <DialogHeader>
          <DialogTitle>Connect data</DialogTitle>
          <DialogDescription>Pick where {agentName ? `${agentName}'s` : "this agent's"} conversations come from. You can add another later.</DialogDescription>
        </DialogHeader>
        <div className="grid min-w-0 gap-3" data-testid="connect-picker">
          {connectors.isPending && <p className="text-[12.5px] text-muted-foreground">Loading…</p>}
          <Failed error={connectors.error} />
          {connectors.data?.length === 0 && <p className="text-[12.5px] text-muted-foreground">No connectors are installed on this server. Your engineers add one as a Python file in the connectors folder.</p>}
          {[...(connectors.data ?? [])].sort((a, b) => a.display_name.localeCompare(b.display_name)).map((c) => (
            <ConnectorCard
              key={`${c.file}:${c.name}`}
              connector={c}
              onPick={() => pick(c)}
            />
          ))}
        </div>
      </>
    );
  }

  return (
    <>
      <DialogHeader>
        <div className="flex min-w-0 items-center gap-2 pr-6">
          <DialogTitle className="min-w-0 [overflow-wrap:anywhere]">Connect {picked.display_name}</DialogTitle>
          {picked.custom && <Badge variant="secondary" data-testid="connector-custom">Custom</Badge>}
        </div>
        <DialogDescription>
          {agentName ? `For ${agentName}. ` : ""}
          {picked.description}
        </DialogDescription>
      </DialogHeader>
      <form
        className="min-w-0 space-y-3"
        autoComplete="off"
        onSubmit={(e) => {
          e.preventDefault();
          if (ready && !test.isPending) test.mutate();
        }}
      >
        <Row label="Name *" error={tried && nameMissing ? "Give it a name." : undefined} errorId="source-name-error">
          <Input aria-label="Name" aria-invalid={(tried && nameMissing) || undefined} aria-describedby={tried && nameMissing ? "source-name-error" : undefined} data-testid="source-name" value={shownName} onChange={(e) => setName(e.target.value)} />
        </Row>
        {agentId === undefined && (
          <Row label="Agent *">
            <Select value={agent} onValueChange={setAgent}>
              <SelectTrigger aria-label="Agent" data-testid="source-agent">
                <SelectValue placeholder="Pick the agent" />
              </SelectTrigger>
              <SelectContent>
                {(agents.data ?? []).filter(agentFilter ?? (() => true)).map((a) => (
                  <SelectItem key={a.id} value={String(a.id)}>
                    {a.name}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </Row>
        )}
        {secretNames.length > 0 &&
          (makingKey ? (
            <fieldset className="grid gap-3 rounded-lg border border-border p-3" data-testid="connect-new-key">
              <legend className="px-1 text-[12.5px] font-medium">New key</legend>
              <Row label="Key name *" hint="Saved in Settings, so other sources can use it.">
                <Input aria-label="Key name" data-testid="connect-key-name" autoFocus value={keyName} onChange={(e) => setKeyName(e.target.value)} />
              </Row>
              {secretNames.map((n) => (
                <Row key={n} label={labelOf(n)}>
                  <Input aria-label={labelOf(n)} data-testid={`secret-${n}`} type="password" autoComplete="new-password" value={secrets[n] ?? ""} onChange={(e) => setSecrets({ ...secrets, [n]: e.target.value })} />
                </Row>
              ))}
              {keys.length > 0 && (
                <Button size="sm" variant="ghost" onClick={() => setNewKey(false)}>
                  Use a saved key instead
                </Button>
              )}
            </fieldset>
          ) : (
            <Row label="Key *" hint={`Needs ${secretNames.map(labelOf).join(", ")}. Saved keys live in Settings.`}>
              <div className="flex items-center gap-2">
                <Select value={credential} onValueChange={setCredential}>
                  <SelectTrigger aria-label="Key" data-testid="source-credential">
                    <SelectValue placeholder="Pick a saved key" />
                  </SelectTrigger>
                  <SelectContent>
                    {keys.map((c) => (
                      <SelectItem key={c.id} value={String(c.id)}>
                        {c.name} ({c.hint})
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
                <Button variant="outline" data-testid="connect-new-key-open" onClick={() => setNewKey(true)}>
                  <Plus /> New key
                </Button>
              </div>
            </Row>
          ))}
        {schema && <ConfigFields schema={schema} defs={schema.$defs ?? {}} values={config} onChange={setConfig} missing={tried ? missingConfig : []} />}
        <div className="grid grid-cols-2 gap-3">
          <Row label="Check for new calls">
            <Select value={poll} onValueChange={setPoll}>
              <SelectTrigger aria-label="Check for new calls" data-testid="connect-poll">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {EVERY.map(([minutes, label]) => (
                  <SelectItem key={minutes} value={minutes}>
                    {label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </Row>
          <Row label="Start from" hint={saved ? "Fixed once saved: it is where reading began. To start from another date, delete this source in Settings and connect again." : "Empty: the last 24 hours."}>
            <Input aria-label="Start from" data-testid="connect-start" type="date" disabled={Boolean(saved)} value={start} onChange={(e) => setStart(e.target.value)} />
          </Row>
        </div>
        <Row label={MAX_PER_RUN_LABEL} hint="What is left over is read the next time." error={maxOk ? undefined : MAX_PER_RUN_WRONG} errorId="source-max-per-run-error">
          <Input
            aria-label={MAX_PER_RUN_LABEL}
            aria-invalid={!maxOk || undefined}
            aria-describedby={maxOk ? undefined : "source-max-per-run-error"}
            data-testid="source-max-per-run"
            type="number"
            min={1}
            max={2000}
            value={maxPerRun}
            onChange={(e) => setMaxPerRun(e.target.value)}
          />
        </Row>
        <div className="flex items-center gap-2">
          <Switch aria-label="Judge new calls as they arrive" checked={evaluate} onCheckedChange={setEvaluate} />
          <Label>Judge new calls as they arrive</Label>
        </div>
        <div role="status" aria-live="polite" className="min-w-0 space-y-3" data-testid="connect-status">
          {test.isPending && <p className="text-[12.5px] text-muted-foreground">Testing…</p>}
          {saved && !preview && !test.isPending && !test.error && <p className="text-[12.5px] text-muted-foreground">Saved, and still off.</p>}
          {replacedKey && (
            <p className="text-[12.5px] text-muted-foreground" data-testid="connect-old-key">
              {replacedKey === "the earlier key" ? "The earlier key is" : `The earlier key "${replacedKey}" is`} still in Settings.
            </p>
          )}
          {preview && stale && !test.isPending && (
            <p className="text-[12.5px] text-amber-800" data-testid="connect-stale">
              You changed something after the test. Test again before turning on.
            </p>
          )}
          {preview && !stale && !test.isPending && !unreadable && (
            <div className="min-w-0 space-y-2 rounded-lg border border-emerald-200 bg-emerald-50 p-3" data-testid="connect-test-result" data-ok="true">
              <div className="flex flex-wrap items-center gap-2">
                <Badge variant="success">Test read worked</Badge>
                <span className="text-[12.5px]">
                  {found + unread === 0 ? "Found no conversations in this window." : unread > 0 ? `Read ${found} of ${plural(found + unread, "conversation")}.` : `Found ${plural(found, "conversation")}.`} The source is saved and still off.
                </span>
                {preview.conversations.length > 0 && (
                  <Button size="sm" variant="link" className="ml-auto" data-testid="connect-see-them" onClick={() => setSeeThem(!seeThem)}>
                    {seeThem ? "Hide them" : "See them"}
                  </Button>
                )}
              </div>
              {(seeThem || unread > 0) && <DryRunResult preview={preview} />}
              {seeThem && preview.conversations.length > 0 && preview.conversations.length < found && (
                <p className="text-[12px] text-muted-foreground" data-testid="connect-showing">
                  Showing {preview.conversations.length} of {found}.
                </p>
              )}
            </div>
          )}
        </div>
        <Problem error={test.error} said={failedAt === "save" ? saidOfSave(test.error) : saidOfTest(test.error)} testId="connect-error" />
        {preview && !stale && !test.isPending && unreadable && (
          <Alert variant="destructive" data-testid="connect-test-result" data-ok="false">
            <AlertDescription className="min-w-0 space-y-2 [overflow-wrap:anywhere]">
              <div className="flex flex-wrap items-center gap-2">
                <Badge variant="destructive">Test read failed</Badge>
                <span>Found {plural(unread, "conversation")}, but none could be read.</span>
              </div>
              <DryRunResult preview={preview} />
            </AlertDescription>
          </Alert>
        )}
        <Problem error={turnOn.error} said="It could not be turned on." testId="connect-on-error" />
        <Problem error={keepOff.error} said={saidOfSave(keepOff.error)} testId="connect-keep-error" />
        <DialogFooter className="sticky bottom-0 -mx-5 border-t border-border bg-popover px-5 pb-5 pt-3" data-testid="connect-footer">
          {!saved && (
            <Button variant="ghost" className="sm:mr-auto" data-testid="connect-back" disabled={test.isPending} onClick={() => setPicked(null)}>
              Back
            </Button>
          )}
          {saved ? (
            <Button variant="outline" data-testid="connect-keep-off" disabled={turnOn.isPending || keepOff.isPending || test.isPending} onClick={() => {
              if (unsaved && blocked) setTried(true);  // a save that is sure to be refused is not sent
              else keepOff.mutate();
            }}>
              Keep off
            </Button>
          ) : (
            <Button variant="outline" data-testid="connect-cancel" onClick={close}>
              Cancel
            </Button>
          )}
          <Button type="submit" variant={canTurnOn ? "outline" : "default"} data-testid="source-save" disabled={!ready || test.isPending}>
            {test.isPending ? "Testing…" : saved ? <><RefreshCw /> Test again</> : "Save it off and test read"}
          </Button>
          {preview && (
            <Button variant={canTurnOn ? "default" : "outline"} data-testid="connect-turn-on" disabled={!canTurnOn || !maxOk || turnOn.isPending || test.isPending || keepOff.isPending} onClick={() => turnOn.mutate()}>
              {turnOn.isPending ? "Turning on…" : "Turn on"}
            </Button>
          )}
        </DialogFooter>
      </form>
    </>
  );
}

/** What a source last did, in a few words. */
function lastRead(run: Run | null | undefined): string {
  if (!run) return "Not read yet";
  if (run.status !== "done") return `Last read failed ${fmtRelative(run.started_at)}`;
  const news = run.accepted + run.updated;
  return `Last read ${fmtRelative(run.started_at)}: ${news === 0 ? "nothing new" : `${run.accepted} new, ${run.updated} updated`}`;
}

/** What a new run can change: this agent's numbers, the sidebar's count, the lists and Overview. */
const AFTER_A_RUN = ["agents", "calls", "overview", "monitor", "loop"];
const ASK_EVERY_MS = 2_000;
const ASK_FOR_MS = 60_000;

/** Starts a run of a source and follows it. A run is listed only once it has finished, so the sources are asked again until
 * a newer one shows, for a minute at most; `late` when it takes longer. The numbers it changed are then read again. */
export function useReadNow(source: Source) {
  const qc = useQueryClient();
  const last = source.latest_run?.id ?? 0;
  const [asked, setAsked] = useState<{ after: number; late: boolean } | null>(null);
  const run = useMutation({
    mutationFn: async () => {
      // the newest run as of now: one that finished since the page was read is not the one asked for
      const [newest] = await get<Run[]>(`/sources/${source.id}/runs`, { limit: 1 });
      const follow = () => setAsked({ after: Math.max(last, newest?.id ?? 0), late: false });
      try {
        await post(`/sources/${source.id}/run`);
      } catch (e) {
        if (e instanceof ApiError && e.status === 409) follow(); // one is waiting already
        throw e;
      }
      follow();
    },
  });
  const arrived = asked !== null && last > asked.after;
  const reading = asked !== null && !asked.late && !arrived;
  useEffect(() => {
    if (!reading) return;
    const ask = () => void qc.invalidateQueries({ queryKey: ["sources"] });
    ask();
    const every = setInterval(ask, ASK_EVERY_MS);
    const stop = setTimeout(() => setAsked((a) => a && { ...a, late: true }), ASK_FOR_MS);
    return () => {
      clearInterval(every);
      clearTimeout(stop);
    };
  }, [reading, qc]);
  useEffect(() => {
    if (!arrived) return;
    setAsked(null);
    for (const key of AFTER_A_RUN) void qc.invalidateQueries({ queryKey: [key] });
  }, [arrived, qc]);
  return { start: () => run.mutate(), reading: run.isPending || reading, late: Boolean(asked?.late), error: run.error };
}

function AgentSource({ source: s }: { source: Source }) {
  const qc = useQueryClient();
  const connectorName = useConnectorName();
  const toggle = useMutation({ mutationFn: (enabled: boolean) => patch<Source>(`/sources/${s.id}`, { enabled }), onSuccess: () => qc.invalidateQueries({ queryKey: ["sources"] }) });
  const run = useReadNow(s);
  const stored = String(s.max_conversations_per_run ?? MAX_PER_RUN);  // a server from before the limit sends none
  const [maxPerRun, setMaxPerRun] = useState(stored);
  useEffect(() => setMaxPerRun(stored), [stored]);
  const limit = useMutation({
    mutationFn: (max_conversations_per_run: number) => patch<Source>(`/sources/${s.id}`, { max_conversations_per_run }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["sources"] }),
  });
  const maxOk = maxPerRunOk(maxPerRun);
  const saveLimit = () => {
    const next = Number(maxPerRun);
    if (maxOk && next !== Number(stored) && !(limit.isPending && limit.variables === next)) limit.mutate(next);
  };
  const capped = s.latest_run?.warnings.find((w) => w.includes("per-run safety cap"));
  return (
    <Card data-testid="agent-source-row" data-source-id={s.id} data-enabled={s.enabled}>
      <CardContent className="flex flex-wrap items-center gap-3">
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[14px] font-medium [overflow-wrap:anywhere]">{s.name}</span>
            <Badge variant="outline">{connectorName(s.connector)}</Badge>
            <Badge variant={s.enabled ? "success" : "secondary"}>{s.enabled ? "Reading" : "Off"}</Badge>
          </div>
          <p className="mt-0.5 text-[12.5px] text-muted-foreground" role="status" data-testid="agent-source-last-run">
            {run.reading ? "Reading now…" : run.late ? "Still reading. Check back in a few minutes." : `${lastRead(s.latest_run)} · every ${s.poll_interval_minutes} minutes`}
          </p>
        </div>
        <Button size="sm" variant="outline" data-testid="agent-source-read-now" disabled={run.reading || !s.enabled} title={s.enabled ? undefined : "Turn it on first"} onClick={run.start}>
          <RefreshCw className={run.reading ? "animate-spin" : undefined} /> {run.reading ? "Reading…" : "Read now"}
        </Button>
        <Switch aria-label={`Read from ${s.name}`} data-testid="agent-source-enabled" checked={s.enabled} disabled={toggle.isPending} onCheckedChange={(enabled) => toggle.mutate(enabled)} />
        <div className="w-full space-y-1.5">
          <div className="flex flex-wrap items-center gap-2 text-[12.5px] text-muted-foreground">
            <span>{MAX_PER_RUN_LABEL}</span>
            <Input
              className="w-24"
              aria-label={MAX_PER_RUN_LABEL}
              aria-invalid={!maxOk || undefined}
              data-testid="agent-source-max-per-run"
              type="number"
              min={1}
              max={2000}
              value={maxPerRun}
              onChange={(e) => setMaxPerRun(e.target.value)}
              onBlur={saveLimit}
              onKeyDown={(e) => e.key === "Enter" && saveLimit()}
            />
          </div>
          {!maxOk && (
            <p role="alert" className="text-[12px] text-destructive" data-testid="field-error">
              {MAX_PER_RUN_WRONG}
            </p>
          )}
          {capped && (
            <p className="text-[12.5px] text-amber-800 [overflow-wrap:anywhere]" data-testid="agent-source-warning">
              {capped}
            </p>
          )}
        </div>
        <Failed error={toggle.error ?? run.error ?? limit.error} />
      </CardContent>
    </Card>
  );
}

/** The agent's own sources with their last run, and the way to add one. */
export function AgentSources({ agentId }: { agentId: number }) {
  const [open, setOpen] = useState(false);
  const sources = useQuery({ queryKey: ["sources", { agentId }], queryFn: () => get<Source[]>("/sources", { agent_id: agentId }) });
  const list = sources.data ?? [];
  const empty = sources.isSuccess && list.length === 0;
  return (
    <div className="space-y-3" data-testid="agent-sources">
      <div className="flex items-center justify-between gap-3">
        <p className="text-[13px] text-muted-foreground">{empty ? "Pick where this agent's conversations come from. You can add another later." : "Where this agent's conversations come from."}</p>
        <Button size="sm" variant={empty ? "default" : "outline"} data-testid="connect-data-open" onClick={() => setOpen(true)}>
          <Plus /> {empty ? "Connect data" : "Add another source"}
        </Button>
      </div>
      <Failed error={sources.error} />
      {list.map((s) => (
        <AgentSource key={s.id} source={s} />
      ))}
      <ConnectData open={open} onOpenChange={setOpen} agentId={agentId} />
    </div>
  );
}
