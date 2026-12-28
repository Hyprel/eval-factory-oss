// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { CheckCircle2, CircleAlert, KeyRound, Lock, Mail, Pencil, Plus, Save, ShieldCheck, Trash2, Upload, UserPlus, Zap } from "lucide-react";
import QRCode from "react-qr-code";
import { type FormEvent, useEffect, useRef, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { AdminOnlyNote, Facts } from "../components/Access";
import IngestionTab from "../components/IngestionTab";
import IntegrationsTab from "../components/IntegrationsTab";
import PiiPolicyTab from "../components/PiiPolicyTab";
import Observability from "./Observability";
import { Button, Card, CodeBlock, ConfirmButton, CopyButton, EmptyState, ErrorNote, Field, Input, Notice, Page, PageHeader, Pill, QueryState, Select, Stat, Tabs, Textarea } from "../components/ui";
import type { components } from "../lib/api.gen";
import { del, get, patch, post } from "../lib/api";
import { useDefaultTimezone, useFeature } from "../lib/features";
import { Input as FileInput } from "@/components/ui/input";
import { PROVIDER_LABEL, ROLES, ROLE_HELP, ROLE_LABEL, type Role, appStatus, authClient, must, mustRead, roleLabel, useCanEdit, useSession } from "../lib/auth";
import { fmtDateTime, fmtRelative, missingKeysText, providerLabel } from "../lib/format";
import { useSettings } from "../lib/hooks";
import type { ApiKey, ApiKeyCreated, Credential, ModelChoice, SettingsResponse, StackKey } from "../lib/types";

type Tab = "models" | "project" | "privacy" | "credentials" | "ingestion" | "integrations" | "api-keys" | "members" | "security" | "activity";
const TABS: { id: Tab; label: string; adminOnly?: boolean }[] = [
  { id: "models", label: "Models" },
  { id: "project", label: "Project" },
  { id: "privacy", label: "PII privacy" },
  { id: "credentials", label: "Credentials", adminOnly: true },
  { id: "ingestion", label: "Ingestion", adminOnly: true },
  { id: "integrations", label: "Integrations", adminOnly: true },
  { id: "api-keys", label: "API keys", adminOnly: true },
  { id: "members", label: "Members" },
  { id: "security", label: "Your account" },
  { id: "activity", label: "Activity log", adminOnly: true },
];

export default function Settings() {
  const params = useParams();
  const navigate = useNavigate();
  const canEdit = useCanEdit();
  const sources = useFeature("sources");
  const logs = useFeature("logs");
  const loop = useFeature("loop");
  const offered = TABS.filter((t) => (t.id !== "ingestion" || sources) && (t.id !== "activity" || logs) && (t.id !== "integrations" || loop));
  const asked = offered.find((t) => t.id === params.tab) ?? TABS[0];
  const tab = asked.id;
  // a viewer who opens an admin's tab by its address: a plain note, and no request for what is on it
  const refused = !!asked.adminOnly && !canEdit;
  const settings = useSettings();
  return (
    <Page>
      <PageHeader kicker="Set up" title="Settings" subtitle={
          canEdit
            ? "Models, time zone, provider keys, API access and members of this project, and your own sign-in. Eval Factory runs entirely on your own keys."
            : "Models, time zone and members of this project, and your own sign-in. An admin changes the project's settings."
        } />
      <Tabs
        className="mb-4"
        testId="settings-tab"
        value={tab}
        onChange={(t) => navigate(`/settings/${t}`)}
        tabs={offered.filter((t) => canEdit || !t.adminOnly).map(({ id, label }) => ({ id, label }))}
      />
      {refused && <AdminOnlyNote />}
      {tab === "models" && <QueryState query={settings}>{(s) => (canEdit ? <ModelsTab settings={s} /> : <ModelsView settings={s} />)}</QueryState>}
      {tab === "project" && <QueryState query={settings}>{(s) => <ProjectTab settings={s} />}</QueryState>}
      {tab === "privacy" && <PiiPolicyTab />}
      {tab === "credentials" && !refused && <QueryState query={settings}>{(s) => <CredentialsTab settings={s} />}</QueryState>}
      {tab === "ingestion" && !refused && <IngestionTab />}
      {tab === "integrations" && !refused && <IntegrationsTab />}
      {tab === "api-keys" && !refused && <ApiKeysTab />}
      {tab === "members" && <MembersTab />}
      {tab === "security" && <SecurityTab />}
      {tab === "activity" && !refused && <Observability />}
    </Page>
  );
}

type Choices = Record<StackKey, { provider: string; model: string; credentialId: string }>;

function toChoices(s: SettingsResponse): Choices {
  const pick = (c?: ModelChoice) => ({ provider: c?.provider ?? "", model: c?.model ?? "", credentialId: c?.credential_id ? String(c.credential_id) : "" });
  const ps = s.project.settings ?? {};
  return { judge_llm: pick(ps.judge_llm) };
}

function toSettingsBody(c: Choices) {
  const one = (key: StackKey) => {
    const v = c[key];
    if (!v.provider) return {}; // Automatic
    const out: ModelChoice = { provider: v.provider };
    if (v.model.trim()) out.model = v.model.trim();
    if (v.credentialId) out.credential_id = Number(v.credentialId);
    return out;
  };
  return { judge_llm: one("judge_llm") };
}

const PART_HELP: Record<StackKey, string> = {
  judge_llm: "Scores conversations for LLM-judged metrics, and drafts metric prompts. Use your strongest model.",
};

const PART_LABEL: Record<StackKey, string> = {
  judge_llm: "Judge model",
};

/** A stored key by name for people to tell apart, never its secret. */
function credentialLabel(c: { name: string; provider: string }) {
  return c.name && c.name !== "default" ? c.name : `${providerLabel(c.provider)} (default)`;
}

/** Which model a part runs on now and with which key, or why it cannot run. */
function ModelStatus({ item }: { item: SettingsResponse["stack"][StackKey] | undefined }) {
  return (
    <div className="mt-2 flex items-start gap-1.5 text-[12px] leading-snug" data-testid="settings-model-status" data-ok={item?.ok ? "true" : "false"} data-using={item?.using ?? undefined}>
      {item?.ok ? (
        <>
          <CheckCircle2 className="mt-px h-3.5 w-3.5 shrink-0 text-emerald-600" />
          <span className="text-zinc-600">
            Currently using <span className="text-[12px] text-ink">{item.using}</span>
            {item.credential && (
              <>
                {" "}with the key <span className="font-medium text-ink">{credentialLabel(item.credential)}</span>
              </>
            )}
          </span>
        </>
      ) : (
        <>
          <CircleAlert className="mt-px h-3.5 w-3.5 shrink-0 text-amber-500" />
          <span className="text-amber-800">{item?.error ?? "Not configured"}</span>
        </>
      )}
    </div>
  );
}

/** The models for a viewer: what is in use, without the stored keys (which only admins may list). */
function ModelsView({ settings }: { settings: SettingsResponse }) {
  return (
    <Card testId="settings-models" title="Models">
      {(["judge_llm"] as StackKey[]).map((key) => (
        <div key={key} data-testid="settings-model-part" data-part={key}>
          <div className="text-[13px] font-semibold">{PART_LABEL[key]}</div>
          <p className="mt-0.5 text-[12px] leading-snug text-zinc-500">Scores conversations for LLM-judged metrics, and drafts metric prompts.</p>
          {/* the server's own message for a missing key tells an admin where to add one */}
          <ModelStatus item={settings.stack[key]?.ok ? settings.stack[key] : { ...settings.stack[key], error: "Not set up yet: LLM metrics are skipped until an admin adds a model key." }} />
        </div>
      ))}
    </Card>
  );
}

function ModelsTab({ settings }: { settings: SettingsResponse }) {
  const qc = useQueryClient();
  const creds = useQuery({ queryKey: ["credentials"], queryFn: () => get<Credential[]>("/credentials") });
  const [choices, setChoices] = useState<Choices>(() => toChoices(settings));
  useEffect(() => setChoices(toChoices(settings)), [settings]);
  const dirty = JSON.stringify(toSettingsBody(choices)) !== JSON.stringify(toSettingsBody(toChoices(settings)));
  const save = useMutation({
    mutationFn: () => {
      // a chosen key deleted since: save without it, so the judge falls back to the oldest key
      const ids = new Set((creds.data ?? []).map((k) => String(k.id)));
      const kept = Object.fromEntries(
        Object.entries(choices).map(([k, v]) => [k, creds.data && v.credentialId && !ids.has(v.credentialId) ? { ...v, credentialId: "" } : v]),
      ) as Choices;
      return patch<Pick<SettingsResponse, "project" | "stack">>("/settings", { settings: toSettingsBody(kept) });
    },
    onSuccess: (d) => {
      qc.setQueryData<SettingsResponse>(["settings"], (old) => (old ? { ...old, project: d.project, stack: d.stack } : old));
      qc.invalidateQueries({ queryKey: ["settings"] });
    },
  });
  const o = settings.options;
  const set = (key: StackKey, part: Partial<Choices[StackKey]>) => setChoices((c) => ({ ...c, [key]: { ...c[key], ...part } }));

  return (
    <Card
      testId="settings-models"
      title="Models"
      subtitle="“Automatic” uses the first provider you have a key for, with its default model."
      actions={
        <>
          {save.isSuccess && !dirty && (
            <span className="text-[12px] text-emerald-700" data-testid="settings-models-saved">
              Saved
            </span>
          )}
          <Button variant="primary" size="sm" icon={Save} data-testid="settings-models-save" busy={save.isPending} disabled={!dirty} onClick={() => save.mutate()}>
            Save
          </Button>
        </>
      }
      pad={false}
    >
      <ErrorNote error={save.error} className="m-3.5" />
      <div className="divide-y divide-zinc-100">
        {(["judge_llm"] as StackKey[]).map((key) => {
          const c = choices[key];
          const item = settings.stack[key];
          return (
            <div key={key} className="grid grid-cols-1 gap-x-6 gap-y-3 px-3.5 py-3.5 lg:grid-cols-12" data-testid="settings-model-part" data-part={key}>
              <div className="lg:col-span-4">
                <div className="text-[13px] font-semibold">{PART_LABEL[key]}</div>
                <p className="mt-0.5 text-[12px] leading-snug text-zinc-500">{PART_HELP[key]}</p>
              </div>
              <div className="lg:col-span-8">
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                  <Field label="Provider">
                    <Select data-testid="settings-model-provider" value={c.provider} onChange={(e) => set(key, { provider: e.target.value, model: "", credentialId: "" })}>
                      <option value="">Automatic</option>
                      {o.llm_providers.map((p) => (
                        <option key={p} value={p}>
                          {providerLabel(p)}
                        </option>
                      ))}
                      {c.provider && !o.llm_providers.includes(c.provider) && <option value={c.provider}>{c.provider}</option>}
                    </Select>
                  </Field>
                  <Field label="Model">
                    <Input mono data-testid="settings-model-name" disabled={!c.provider} value={c.model} onChange={(e) => set(key, { model: e.target.value })} placeholder={c.provider ? o.default_models.judge[c.provider] || "model name" : "provider default"} />
                  </Field>
                  <Field label="Key">
                    {(() => {
                      const keys = (creds.data ?? []).filter((k) => k.provider === c.provider);
                      const stale = c.credentialId && !keys.some((k) => String(k.id) === c.credentialId);
                      return (
                        <Select data-testid="settings-model-key" disabled={!c.provider || keys.length === 0} value={stale ? "" : c.credentialId} onChange={(e) => set(key, { credentialId: e.target.value })}>
                          <option value="">{c.provider ? (keys.length ? "Oldest key" : "No key stored") : "Automatic"}</option>
                          {keys.map((k) => (
                            <option key={k.id} value={String(k.id)}>
                              {credentialLabel(k)}
                            </option>
                          ))}
                        </Select>
                      );
                    })()}
                  </Field>
                </div>
                <ModelStatus item={item} />
              </div>
            </div>
          );
        })}
      </div>
    </Card>
  );
}

/** Every IANA zone the browser knows, plus the stored one and the default (some browsers list India as Asia/Calcutta). */
function timeZones(current: string, fallback: string): string[] {
  let all: string[] = [];
  try {
    all = (Intl as unknown as { supportedValuesOf?: (k: string) => string[] }).supportedValuesOf?.("timeZone") ?? [];
  } catch {
    all = [];
  }
  return [...new Set([...all, current, fallback, "UTC"].filter(Boolean))].sort();
}

/** "UTC+05:30" for a zone right now, so a reader can check the pick. */
function utcOffset(tz: string): string {
  try {
    const part = new Intl.DateTimeFormat("en-US", { timeZone: tz, timeZoneName: "longOffset" }).formatToParts(new Date()).find((x) => x.type === "timeZoneName");
    return part ? part.value.replace("GMT", "UTC").replace(/^UTC$/, "UTC+00:00") : "";
  } catch {
    return "";
  }
}

/** The project's time zone: where each day of "last N days" starts and ends on every page. Admins edit it. */
function ProjectTab({ settings }: { settings: SettingsResponse }) {
  const qc = useQueryClient();
  const admin = useCanEdit();
  const defaultTz = useDefaultTimezone(); // the server's DEFAULT_TIMEZONE, else this browser's
  const stored = settings.project.timezone || defaultTz;
  const [tz, setTz] = useState(stored);
  useEffect(() => setTz(stored), [stored]);
  const dirty = tz !== stored;
  const save = useMutation({
    mutationFn: () => patch<Pick<SettingsResponse, "project" | "stack">>("/settings", { timezone: tz }),
    onSuccess: (d) => {
      qc.setQueryData<SettingsResponse>(["settings"], (old) => (old ? { ...old, project: d.project, stack: d.stack } : old));
      // every window on every page moves with the zone
      for (const key of ["settings", "me", "monitor", "calls", "loop", "overview", "agents"]) qc.invalidateQueries({ queryKey: [key] });
    },
  });
  return (
    <Card
      testId="settings-project"
      title="Time zone"
      subtitle="Where a day starts and ends for this project. “Last 30 days”, the daily chart and every count on Overview, Trends, Conversations and the loop use it."
      actions={
        admin ? (
          <>
            {save.isSuccess && !dirty && (
              <span className="text-[12px] text-emerald-700" data-testid="settings-timezone-saved">
                Saved
              </span>
            )}
            <Button variant="primary" size="sm" icon={Save} data-testid="settings-timezone-save" busy={save.isPending} disabled={!dirty} onClick={() => save.mutate()}>
              Save
            </Button>
          </>
        ) : undefined
      }
    >
      <ErrorNote error={save.error} className="mb-3" />
      {admin ? (
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <Field label="Project time zone" hint={`Now ${utcOffset(tz)}. Changing it moves every day boundary at once.`}>
            <Select data-testid="settings-timezone" value={tz} disabled={save.isPending} onChange={(e) => setTz(e.target.value)}>
              {timeZones(stored, defaultTz).map((z) => (
                <option key={z} value={z}>
                  {z === defaultTz ? `${z} (default)` : z}
                </option>
              ))}
            </Select>
          </Field>
        </div>
      ) : (
        <Facts items={[{ label: "Project time zone", value: `${stored} (now ${utcOffset(stored)})`, testId: "settings-timezone-value" }]} />
      )}
    </Card>
  );
}

function CredentialsTab({ settings }: { settings: SettingsResponse }) {
  const qc = useQueryClient();
  const creds = useQuery({ queryKey: ["credentials"], queryFn: () => get<Credential[]>("/credentials") });
  const providers = settings.options.credential_providers;
  const [provider, setProvider] = useState(Object.keys(providers)[0] ?? "openai");
  const [secret, setSecret] = useState("");
  const [name, setName] = useState("");
  const [baseUrl, setBaseUrl] = useState("");
  const [koreHost, setKoreHost] = useState("");
  const [koreProject, setKoreProject] = useState("");
  const [sarvamOrg, setSarvamOrg] = useState("");
  const [sarvamWorkspace, setSarvamWorkspace] = useState("");
  const [sarvamApp, setSarvamApp] = useState("");
  const [gcpProject, setGcpProject] = useState("");
  const [gcpProjectEdited, setGcpProjectEdited] = useState(false); // typed by hand: an uploaded file leaves it
  const [gcpLocation, setGcpLocation] = useState("global");
  const [model, setModel] = useState(""); // a key's own judge model, kept when the key is replaced
  const [keyFile, setKeyFile] = useState("");
  const keyPicker = useRef<HTMLInputElement>(null);
  const [editing, setEditing] = useState<number | null>(null);
  const [tests, setTests] = useState<Record<number, { ok: boolean; detail: string } | "pending">>({});

  const refresh = () => {
    qc.invalidateQueries({ queryKey: ["credentials"] });
    qc.invalidateQueries({ queryKey: ["settings"] });
  };
  const add = useMutation({
    mutationFn: () => {
      const meta: Record<string, string> = {};
      if (provider === "custom_openai" && baseUrl.trim()) meta.base_url = baseUrl.trim();
      if (provider === "koreai") {
        if (koreHost.trim()) meta.host = koreHost.trim();
        if (koreProject.trim()) meta.project_id = koreProject.trim();
      }
      if (provider === "sarvam_agents") {
        meta.org_id = sarvamOrg.trim();
        meta.workspace_id = sarvamWorkspace.trim();
        if (sarvamApp.trim()) meta.app_id = sarvamApp.trim();
      }
      if (provider === "vertex_ai") {
        if (gcpProject.trim()) meta.project_id = gcpProject.trim();
        meta.location = gcpLocation.trim() || "global";
        if (model) meta.model = model;
      }
      return post<Credential>("/credentials", { provider, secret, name: name.trim() || "default", meta, replace: editing !== null });
    },
    onSuccess: () => {
      setSecret("");
      setName("");
      setBaseUrl("");
      setKoreHost("");
      setKoreProject("");
      setSarvamOrg("");
      setSarvamWorkspace("");
      setSarvamApp("");
      resetVertex();
      setEditing(null);
      refresh();
    },
  });
  const resetVertex = () => {
    setGcpProject("");
    setGcpProjectEdited(false);
    setGcpLocation("global");
    setModel("");
    setKeyFile("");
  };
  /** The key file is read here, in the browser; only its text is sent, on Save. */
  const readKeyFile = async (file: File) => {
    const text = await file.text();
    setSecret(text);
    setKeyFile(file.name);
    add.reset();
    try {
      const id = (JSON.parse(text) as { project_id?: unknown } | null)?.project_id;
      if (!gcpProjectEdited && typeof id === "string" && id.trim()) setGcpProject(id.trim());
    } catch {
      // not JSON: Save says what is wrong with it
    }
  };
  /** Load a stored key into the form; saving with the same provider and label replaces it. */
  const startEdit = (c: Credential) => {
    setEditing(c.id);
    setProvider(c.provider);
    setName(c.name ?? "default");
    setBaseUrl(String(c.meta?.base_url ?? ""));
    setKoreHost(String(c.meta?.host ?? ""));
    setKoreProject(String(c.meta?.project_id ?? ""));
    setSarvamOrg(String(c.meta?.org_id ?? ""));
    setSarvamWorkspace(String(c.meta?.workspace_id ?? ""));
    setSarvamApp(String(c.meta?.app_id ?? ""));
    setGcpProject(String(c.meta?.project_id ?? ""));
    setGcpProjectEdited(false);
    setGcpLocation(String(c.meta?.location ?? "global"));
    setModel(String(c.meta?.model ?? ""));
    setKeyFile("");
    setSecret("");
    add.reset();
  };
  const cancelEdit = () => {
    setEditing(null);
    setName("");
    setBaseUrl("");
    setKoreHost("");
    setKoreProject("");
    setSarvamOrg("");
    setSarvamWorkspace("");
    setSarvamApp("");
    resetVertex();
    setSecret("");
    add.reset();
  };
  const [deleting, setDeleting] = useState<number | null>(null);
  const remove = useMutation({
    mutationFn: (id: number) => del(`/credentials/${id}`),
    onMutate: (id) => setDeleting(id),
    onSettled: () => setDeleting(null),
    onSuccess: refresh,
  });
  const runTest = async (id: number) => {
    setTests((t) => ({ ...t, [id]: "pending" }));
    try {
      const r = await post<components["schemas"]["CredentialTest"]>(`/credentials/${id}/test`);
      setTests((t) => ({ ...t, [id]: r }));
    } catch (err) {
      setTests((t) => ({ ...t, [id]: { ok: false, detail: err instanceof Error ? err.message : String(err) } }));
    }
  };
  const onSubmit = (e: FormEvent) => {
    e.preventDefault();
    add.mutate();
  };

  const missing = settings.missing_credentials ?? [];
  const missingKeys = missingKeysText(missing);
  return (
    <div className="grid grid-cols-1 items-start gap-4 xl:grid-cols-12">
      {missing.length > 0 && (
        <Notice tone="amber" icon={CircleAlert} className="xl:col-span-12" testId="settings-missing-keys">
          Required: add {missingKeys.keys}. {missingKeys.effect}
        </Notice>
      )}
      <Card title="Stored keys" className="xl:col-span-8" pad={false} testId="settings-credentials">
        <ErrorNote error={remove.error} className="m-3.5" />
        <QueryState query={creds}>
          {(list) =>
            list.length === 0 ? (
              <EmptyState icon={KeyRound} title="No provider keys yet">
                Add at least one LLM key (OpenAI, Anthropic, OpenRouter or Groq) to run LLM judges.
              </EmptyState>
            ) : (
              <table className="tbl">
                <thead>
                  <tr>
                    <th>Provider</th>
                    <th>Key</th>
                    <th>Details</th>
                    <th>Source</th>
                    <th>Added</th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {list.map((c) => {
                    const t = tests[c.id];
                    const meta = Object.entries(c.meta ?? {}).filter(([, v]) => v !== "" && v !== null && v !== undefined);
                    return (
                      <tr key={c.id} data-testid="credential-row" data-credential-id={c.id} data-provider={c.provider} data-source={c.source}>
                        <td>
                          <div className="font-medium">{providerLabel(c.provider)}</div>
                          {c.name && c.name !== "default" && <div className="text-[12px] text-zinc-500">{c.name}</div>}
                        </td>
                        <td className="num text-zinc-600">{c.hint || "••••"}</td>
                        <td className="max-w-[260px]">
                          {meta.length === 0 ? (
                            <span className="text-zinc-400">–</span>
                          ) : (
                            meta.map(([k, v]) => (
                              <div key={k} className="truncate text-[11.5px] text-zinc-600">
                                {k}: {String(v)}
                              </div>
                            ))
                          )}
                          {t && t !== "pending" && (
                            <div data-testid="credential-test-result" data-ok={t.ok ? "true" : "false"} className={`mt-1 flex items-start gap-1 text-[12px] leading-snug ${t.ok ? "text-emerald-700" : "text-red-700"}`}>
                              {t.ok ? <CheckCircle2 className="mt-px h-3.5 w-3.5 shrink-0" /> : <CircleAlert className="mt-px h-3.5 w-3.5 shrink-0" />}
                              <span className="break-words">{t.detail}</span>
                            </div>
                          )}
                        </td>
                        <td>
                          <Pill tone="grey" title={c.source === "env" ? "Loaded from the server's environment file" : "Added in this app"}>
                            {c.source === "env" ? "Environment" : "App"}
                          </Pill>
                        </td>
                        <td className="num text-zinc-500">{fmtRelative(c.created_at)}</td>
                        <td>
                          <div className="flex justify-end gap-1.5">
                            <Button size="sm" icon={Zap} data-testid="credential-test" busy={t === "pending"} disabled={c.provider === "connector"}
                              title={c.provider === "connector" ? "Use Dry Run on the source" : undefined} onClick={() => runTest(c.id)}>
                              Test
                            </Button>
                            <Button size="sm" icon={Pencil} data-testid="credential-edit" onClick={() => startEdit(c)}>
                              Edit
                            </Button>
                            <ConfirmButton size="sm" icon={Trash2} testId="credential-delete" busy={deleting === c.id} onConfirm={() => remove.mutate(c.id)} confirmLabel="Delete key?">
                              Delete
                            </ConfirmButton>
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            )
          }
        </QueryState>
      </Card>

      <Card title={editing ? "Edit key" : "Add a key"} className="xl:col-span-4" testId="credential-form">
        <form onSubmit={onSubmit} className="space-y-3" autoComplete="off">
          <Field label="Provider" hint={providers[provider]}>
            <Select
              data-testid="credential-provider"
              value={provider}
              disabled={editing !== null}
              onChange={(e) => {
                setProvider(e.target.value);
                add.reset();
              }}
            >
              {Object.keys(providers).map((p) => (
                <option key={p} value={p}>
                  {providerLabel(p)}
                </option>
              ))}
            </Select>
          </Field>
          {provider === "custom_openai" && (
            <Field label="Base URL" required hint="The endpoint that serves /chat/completions, for example https://llm.internal.example.com/v1.">
              <Input mono data-testid="credential-base-url" value={baseUrl} onChange={(e) => setBaseUrl(e.target.value)} placeholder="https://…/v1" />
            </Field>
          )}
          {provider === "koreai" && (
            <>
              <Field label="Host" hint="Your Kore.ai Agent Platform address (https only). Empty means https://agents.kore.ai; regions and on-premise installs differ.">
                <Input mono data-testid="credential-koreai-host" value={koreHost} onChange={(e) => setKoreHost(e.target.value)} placeholder="https://agents.kore.ai" />
              </Field>
              <Field label="Project ID" hint="Optional. Only used by Test; each agent names its own project. The key needs the session:read and analytics:read scopes.">
                <Input mono data-testid="credential-koreai-project" value={koreProject} onChange={(e) => setKoreProject(e.target.value)} placeholder="proj_…" />
              </Field>
            </>
          )}
          {provider === "sarvam_agents" && (
            <>
              <Field label="Organization ID" required hint="From the Sarvam dashboard (the same ids as in the Analytics API address). The key is a workspace API key: Settings → API Key.">
                <Input mono data-testid="credential-sarvam-org" value={sarvamOrg} onChange={(e) => setSarvamOrg(e.target.value)} />
              </Field>
              <Field label="Workspace ID" required>
                <Input mono data-testid="credential-sarvam-workspace" value={sarvamWorkspace} onChange={(e) => setSarvamWorkspace(e.target.value)} />
              </Field>
              <Field label="Agent ID" hint="Optional. Only used by Test; each agent names its own id (the agent's ··· menu → Copy agent ID).">
                <Input mono data-testid="credential-sarvam-app" value={sarvamApp} onChange={(e) => setSarvamApp(e.target.value)} />
              </Field>
            </>
          )}
          {provider === "vertex_ai" ? (
            <>
              <Field label="Service Account JSON" required hint="The .json key file of a service account that has the Vertex AI User role.">
                {/* ui-ok(json-field): Google hands out this credential as one JSON file, uploaded or pasted whole */}
                <Textarea mono rows={4} data-testid="credential-secret" className="[-webkit-text-security:disc]" // ui-ok(bare-secret): many lines, so no password input; drawn as dots
                  value={secret} onChange={(e) => { setSecret(e.target.value); setKeyFile(""); }} autoComplete="off" spellCheck={false} placeholder={editing ? "Upload or paste the new key file" : "Upload or paste the key file"} />
              </Field>
              <div className="flex flex-wrap items-center gap-2">
                <FileInput ref={keyPicker} type="file" accept=".json,application/json" className="hidden" data-testid="credential-vertex-file"
                  onChange={(e) => {
                    const chosen = e.target.files?.[0];
                    e.target.value = ""; // the same file can be chosen again
                    if (chosen) void readKeyFile(chosen);
                  }} />
                <Button size="sm" icon={Upload} data-testid="credential-vertex-upload" onClick={() => keyPicker.current?.click()}>
                  Upload .json key file
                </Button>
                {keyFile && <span className="break-all text-[12px] text-zinc-500">{keyFile}</span>}
              </div>
              <Field label="GCP Project ID" hint="Empty: the project named in the key file.">
                <Input mono data-testid="credential-vertex-project" value={gcpProject} onChange={(e) => { setGcpProject(e.target.value); setGcpProjectEdited(true); }} placeholder="my-project-123" />
              </Field>
              <Field label="Location" hint="global, us, eu, or a region such as us-central1.">
                <Input mono data-testid="credential-vertex-location" value={gcpLocation} onChange={(e) => setGcpLocation(e.target.value)} placeholder="global" />
              </Field>
            </>
          ) : provider === "connector" ? (
            <Field label="Secrets" required hint={'A JSON object of text values, for example {"dsn": "postgresql://…"}. Only the key names are shown afterwards.'}>
              <Textarea mono rows={4} data-testid="credential-secret" value={secret} onChange={(e) => setSecret(e.target.value)} autoComplete="off" />
            </Field>
          ) : (
            <Field label="API key" required>
              <Input mono type="password" data-testid="credential-secret" value={secret} onChange={(e) => setSecret(e.target.value)} autoComplete="new-password" placeholder={editing ? "Paste the new key" : "Paste the key"} />
            </Field>
          )}
          <Field label="Label" hint={provider === "connector" ? "Optional. A name already in use is refused: pick another, or use Edit to replace it." : "Optional. Saving a key with the same provider and label replaces the stored one."}>
            <Input data-testid="credential-label" value={name} onChange={(e) => setName(e.target.value)} placeholder="default" disabled={editing !== null} />
          </Field>
          <ErrorNote error={add.error} />
          {add.isSuccess && <Notice tone="green" testId="credential-saved">{provider === "connector" ? "Saved. Use Dry Run on a source to try it." : "Key saved. Use Test to confirm the provider accepts it."}</Notice>}
          <div className="flex gap-1.5">
            <Button type="submit" variant="primary" icon={editing ? Save : Plus} data-testid="credential-save" busy={add.isPending} disabled={!secret.trim()}>
              Save key
            </Button>
            {editing !== null && (
              <Button data-testid="credential-cancel" onClick={cancelEdit}>
                Cancel
              </Button>
            )}
          </div>
          <Notice icon={Lock}>Keys are encrypted at rest and never shown again. For identification we keep the last few characters of an API key, and the key names of a connector credential. To change a key, use Edit and paste the new one.</Notice>
        </form>
      </Card>
    </div>
  );
}

type KeyScope = "ingest" | "admin";
const SCOPE_LABEL: Record<KeyScope, string> = { ingest: "Ingest", admin: "Admin" };
const SCOPE_HELP: Record<KeyScope, string> = {
  ingest: "Can only send conversations and traces. Use it wherever your calls run.",
  admin: "Can read and change this project through the API, except its keys. Keep it for your own scripts.",
};

function ApiKeysTab() {
  const qc = useQueryClient();
  const keys = useQuery({ queryKey: ["api-keys"], queryFn: () => get<ApiKey[]>("/api-keys") });
  const [name, setName] = useState("");
  const [scope, setScope] = useState<KeyScope>("ingest");
  const [fresh, setFresh] = useState<ApiKeyCreated | null>(null);
  const create = useMutation({
    mutationFn: () => post<ApiKeyCreated>("/api-keys", { name: name.trim(), scope }),
    onSuccess: (k) => {
      setFresh(k);
      setName("");
      setScope("ingest"); // the wider key is chosen each time, never left over from the last one
      qc.invalidateQueries({ queryKey: ["api-keys"] });
    },
  });
  const [deleting, setDeleting] = useState<number | null>(null);
  const remove = useMutation({
    mutationFn: (id: number) => del(`/api-keys/${id}`),
    onMutate: (id) => setDeleting(id),
    onSettled: () => setDeleting(null),
    onSuccess: (_d, id) => {
      if (fresh?.id === id) setFresh(null);
      qc.invalidateQueries({ queryKey: ["api-keys"] });
    },
  });
  const onSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (name.trim()) create.mutate();
  };

  return (
    <div className="space-y-4">
      <Card testId="api-key-create" title="Create an API key" subtitle="For sending production conversations, or scripting anything this app does. Send it as the X-API-Key header.">
        <form onSubmit={onSubmit}>
          <div className="flex flex-wrap items-end gap-2">
            <Field label="Name" className="w-72">
              <Input data-testid="api-key-name" value={name} onChange={(e) => setName(e.target.value)} placeholder="CI pipeline" />
            </Field>
            <Field label="Type" className="w-32">
              <Select data-testid="api-key-scope" aria-describedby="api-key-scope-help" value={scope} onChange={(e) => setScope(e.target.value as KeyScope)}>
                {(["ingest", "admin"] as KeyScope[]).map((s) => (
                  <option key={s} value={s}>
                    {SCOPE_LABEL[s]}
                  </option>
                ))}
              </Select>
            </Field>
            <Button type="submit" variant="primary" icon={Plus} data-testid="api-key-submit" busy={create.isPending} disabled={!name.trim()}>
              Create key
            </Button>
          </div>
          <p id="api-key-scope-help" className="mt-1.5 text-[12px] leading-snug text-zinc-500">
            {SCOPE_LABEL[scope]}: {SCOPE_HELP[scope].charAt(0).toLowerCase() + SCOPE_HELP[scope].slice(1)}
          </p>
        </form>
        <ErrorNote error={create.error} className="mt-3" />
        {fresh?.key && (
          <div className="mt-3 rounded-md border border-emerald-200 bg-emerald-50 p-3" data-testid="api-key-fresh" data-api-key-id={fresh.id}>
            <div className="text-[13px] font-medium text-emerald-900">Copy “{fresh.name}” now. It will not be shown again.</div>
            <div className="mt-2 flex items-center gap-2">
              <CodeBlock wrap={false} className="flex-1 bg-panel !py-1.5" testId="api-key-value">
                {fresh.key}
              </CodeBlock>
              <CopyButton text={fresh.key} size="md" />
              <Button variant="ghost" data-testid="api-key-done" onClick={() => setFresh(null)}>
                Done
              </Button>
            </div>
          </div>
        )}
      </Card>

      <Card title="Keys" pad={false} testId="api-keys">
        <ErrorNote error={remove.error} className="m-3.5" />
        <QueryState query={keys}>
          {(list) =>
            list.length === 0 ? (
              <EmptyState icon={KeyRound} title="No API keys yet">
                Create a key above to post production conversations to <span className="font-mono text-[12px]">/api/v1/calls/add</span>.
              </EmptyState>
            ) : (
              <table className="tbl">
                <thead>
                  <tr>
                    <th>Name</th>
                    <th>Type</th>
                    <th>Key</th>
                    <th>Last used</th>
                    <th>Created</th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {list.map((k) => (
                    <tr key={k.id} data-testid="api-key-row" data-api-key-id={k.id} data-prefix={k.prefix} data-scope={k.scope}>
                      <td className="font-medium">{k.name}</td>
                      <td>
                        <Pill tone={k.scope === "admin" ? "accent" : "grey"} title={k.scope in SCOPE_HELP ? SCOPE_HELP[k.scope as KeyScope] : undefined}>
                          {k.scope in SCOPE_LABEL ? SCOPE_LABEL[k.scope as KeyScope] : k.scope}
                        </Pill>
                      </td>
                      <td className="num text-zinc-600">{k.prefix}…</td>
                      <td className="num text-zinc-500">{k.last_used_at ? fmtRelative(k.last_used_at) : "Never"}</td>
                      <td className="num text-zinc-500">{fmtDateTime(k.created_at)}</td>
                      <td className="text-right">
                        <ConfirmButton size="sm" icon={Trash2} testId="api-key-revoke" busy={deleting === k.id} onConfirm={() => remove.mutate(k.id)} confirmLabel="Revoke key?">
                          Delete
                        </ConfirmButton>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )
          }
        </QueryState>
      </Card>

      <SendTracesCard />
    </div>
  );
}

/** How to send OpenTelemetry traces so a conversation page can show its trace. */
function SendTracesCard() {
  const tracesOn = useFeature("traces");
  const origin = typeof window !== "undefined" ? window.location.origin : "";
  const snippet = `# OTLP over HTTP. Works with OpenInference and OpenTelemetry GenAI instrumentation.
export OTEL_EXPORTER_OTLP_TRACES_ENDPOINT="${origin}/v1/traces"
export OTEL_EXPORTER_OTLP_TRACES_HEADERS="Authorization=Bearer $VOICE_BENCH_API_KEY"`;
  if (!tracesOn) return null;
  return (
    <Card title="Send traces" subtitle="See every model call, tool call and retrieval behind a conversation, as a waterfall on its Trace tab.">
      <div className="space-y-3">
        <div className="stat-bar grid rounded-lg shadow-none sm:grid-cols-2">
          <div className="min-w-0 px-3.5 py-3">
            <Stat label="OTLP / HTTP endpoint" value={<span className="font-mono text-[12px]">POST {origin}/v1/traces</span>} sub={<span className="font-mono text-[11px]">alias /api/public/otel/v1/traces</span>} />
          </div>
          <div className="min-w-0 px-3.5 py-3">
            <Stat label="Authentication" value={<span className="font-mono text-[12px]">Authorization: Bearer &lt;API key&gt;</span>} sub="An API key from the list above; an Ingest key is enough" />
          </div>
        </div>
        <div className="relative">
          <CodeBlock wrap={false} className="pr-24">
            {snippet}
          </CodeBlock>
          <div className="absolute right-2 top-2">
            <CopyButton text={snippet} />
          </div>
        </div>
        <p className="text-[12.5px] leading-relaxed text-zinc-600">
          Point any OTLP/HTTP exporter at this endpoint. It works with OpenInference and with OpenTelemetry GenAI instrumentation, the two conventions used for Arize Phoenix and Langfuse, so if you already export traces
          to one of those tools you can add this endpoint as a second exporter.
        </p>
      </div>
    </Card>
  );
}

/** Who is in this project, what they may do, and invitation links for new members. The auth server checks every change. */
function MembersTab() {
  const session = useSession();
  const qc = useQueryClient();
  const admin = useCanEdit();
  const orgId = session.data?.organization?.id;
  const members = useQuery({ queryKey: ["members", orgId], queryFn: () => mustRead(authClient.organization.listMembers()) });
  // a viewer may not list the invitations, whose ids are what let someone join
  const invitations = useQuery({ queryKey: ["invitations", orgId], queryFn: () => mustRead(authClient.organization.listInvitations()), enabled: admin });
  const refresh = () => {
    qc.invalidateQueries({ queryKey: ["members"] });
    qc.invalidateQueries({ queryKey: ["invitations"] });
  };
  const [email, setEmail] = useState("");
  const [role, setRole] = useState<Role>("viewer");
  const invite = useMutation({
    mutationFn: () => must(authClient.organization.inviteMember({ email: email.trim(), role })),
    onSuccess: () => {
      setEmail("");
      refresh();
    },
  });
  const changeRole = useMutation({ mutationFn: (v: { memberId: string; role: Role }) => must(authClient.organization.updateMemberRole(v)), onSuccess: refresh });
  const remove = useMutation({ mutationFn: (memberIdOrEmail: string) => must(authClient.organization.removeMember({ memberIdOrEmail })), onSuccess: refresh });
  const cancel = useMutation({ mutationFn: (invitationId: string) => must(authClient.organization.cancelInvitation({ invitationId })), onSuccess: refresh });
  const link = (id: string) => `${window.location.origin}/invite/${id}`;
  const onInvite = (e: FormEvent) => {
    e.preventDefault();
    if (email.trim()) invite.mutate();
  };

  return (
    <div className="space-y-4">
      {admin && (
        <Card testId="member-invite" title="Invite someone" subtitle="Eval Factory does not send email: copy the link and send it yourself. It works for that email address only and expires after 48 hours.">
          <form onSubmit={onInvite}>
            <div className="flex flex-wrap items-end gap-2">
              <Field label="Email" className="w-72">
                <Input type="email" data-testid="member-invite-email" value={email} onChange={(e) => setEmail(e.target.value)} placeholder="teammate@company.com" />
              </Field>
              <Field label="Role" className="w-32">
                <Select data-testid="member-invite-role" aria-describedby="member-invite-role-help" value={role} onChange={(e) => setRole(e.target.value as Role)}>
                  {ROLES.map((r) => (
                    <option key={r} value={r}>
                      {ROLE_LABEL[r]}
                    </option>
                  ))}
                </Select>
              </Field>
              <Button type="submit" variant="primary" icon={UserPlus} data-testid="member-invite-submit" busy={invite.isPending} disabled={!email.trim()}>
                Create invitation
              </Button>
            </div>
            <p id="member-invite-role-help" className="mt-1.5 text-[12px] leading-snug text-zinc-500">
              {ROLE_LABEL[role]}: {ROLE_HELP[role].charAt(0).toLowerCase() + ROLE_HELP[role].slice(1)}
            </p>
          </form>
          <ErrorNote error={invite.error} className="mt-3" />
          {invite.data && (
            <div className="mt-3 rounded-md border border-emerald-200 bg-emerald-50 p-3">
              <div className="text-[13px] font-medium text-emerald-900">Send this link to {invite.data.email}.</div>
              <div className="mt-2 flex items-center gap-2">
                <CodeBlock wrap={false} className="flex-1 bg-panel !py-1.5" testId="member-invite-link">
                  {link(invite.data.id)}
                </CodeBlock>
                <CopyButton text={link(invite.data.id)} size="md" />
              </div>
            </div>
          )}
        </Card>
      )}

      <Card title="Members" subtitle={`${ROLE_LABEL.admin}: ${ROLE_HELP.admin} ${ROLE_LABEL.viewer}: ${ROLE_HELP.viewer}`} pad={false} testId="members">
        <ErrorNote error={changeRole.error ?? remove.error} className="m-3.5" />
        <QueryState query={members}>
          {(o) => (
            <table className="tbl">
              <thead>
                <tr>
                  <th>Name</th>
                  <th>Role</th>
                  <th>Joined</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {o.members.map((m) => {
                  const self = m.userId === session.data?.user.id;
                  return (
                    <tr key={m.id} data-testid="member-row" data-member-id={m.id} data-role={m.role} data-email={m.user.email}>
                      <td>
                        <div className="font-medium">
                          {m.user.name || m.user.email}
                          {self && <span className="font-normal text-zinc-400"> (you)</span>}
                        </div>
                        <div className="text-[12px] text-zinc-500">{m.user.email}</div>
                      </td>
                      <td>
                        {admin && !self ? (
                          <Select data-testid="member-role" aria-label={`Role of ${m.user.name || m.user.email}`} value={m.role} disabled={changeRole.isPending} onChange={(e) => changeRole.mutate({ memberId: m.id, role: e.target.value as Role })} className="!h-7 !w-28 !py-0 text-[12.5px]">
                            {/* a role this version does not know gives no access: show it, so an admin can pick one that does */}
                            {[...ROLES, ...(ROLES.includes(m.role as Role) ? [] : [m.role])].map((r) => (
                              <option key={r} value={r}>
                                {roleLabel(r)}
                              </option>
                            ))}
                          </Select>
                        ) : (
                          <Pill tone="grey">{roleLabel(m.role)}</Pill>
                        )}
                      </td>
                      <td className="num text-zinc-500">{fmtDateTime(String(m.createdAt))}</td>
                      <td className="text-right">
                        {admin && !self && (
                          <ConfirmButton size="sm" icon={Trash2} testId="member-remove" busy={remove.isPending && remove.variables === m.id} onConfirm={() => remove.mutate(m.id)} confirmLabel="Remove member?">
                            Remove
                          </ConfirmButton>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}
        </QueryState>
      </Card>

      {admin && (
        <Card title="Pending invitations" pad={false} testId="invitations">
          <ErrorNote error={cancel.error} className="m-3.5" />
          <QueryState query={invitations}>
            {(list) => {
            const pending = list.filter((i) => i.status === "pending");
            return pending.length === 0 ? (
              <EmptyState icon={Mail} title="No pending invitations">
                Invitations that have not been accepted yet show up here, with their link.
              </EmptyState>
            ) : (
              <table className="tbl">
                <thead>
                  <tr>
                    <th>Email</th>
                    <th>Role</th>
                    <th>Expires</th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {pending.map((i) => (
                    <tr key={i.id} data-testid="invitation-row" data-invitation-id={i.id} data-email={i.email}>
                      <td className="font-medium">{i.email}</td>
                      <td>
                        <Pill tone="grey">{roleLabel(i.role)}</Pill>
                      </td>
                      <td className="num text-zinc-500">{fmtDateTime(String(i.expiresAt))}</td>
                      <td>
                        <div className="flex justify-end gap-1.5">
                          <CopyButton text={link(i.id)} label="Copy link" />
                          <ConfirmButton size="sm" icon={Trash2} testId="invitation-withdraw" busy={cancel.isPending && cancel.variables === i.id} onConfirm={() => cancel.mutate(i.id)} confirmLabel="Withdraw?">
                            Withdraw
                          </ConfirmButton>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            );
            }}
          </QueryState>
        </Card>
      )}
    </div>
  );
}

function SecurityTab() {
  const session = useSession();
  const enabled = !!session.data?.user.twoFactorEnabled;
  const [password, setPassword] = useState("");
  const [setup, setSetup] = useState<{ uri: string; codes: string[] } | null>(null);
  const [code, setCode] = useState("");
  const [codes, setCodes] = useState<string[] | null>(null);
  const done = () => setPassword("");
  const enable = useMutation({
    mutationFn: () => must(authClient.twoFactor.enable({ password })),
    onSuccess: (d) => {
      if (d && "totpURI" in d) setSetup({ uri: d.totpURI, codes: d.backupCodes });
      done();
    },
  });
  const verify = useMutation({
    mutationFn: () => must(authClient.twoFactor.verifyTotp({ code: code.trim() })),
    onSuccess: () => {
      setCodes(setup?.codes ?? null);
      setSetup(null);
      setCode("");
    },
  });
  const disable = useMutation({ mutationFn: () => must(authClient.twoFactor.disable({ password })), onSuccess: done });
  const regenerate = useMutation({
    mutationFn: () => must(authClient.twoFactor.generateBackupCodes({ password })),
    onSuccess: (d) => {
      setCodes(d.backupCodes);
      done();
    },
  });
  const busy = enable.isPending || disable.isPending || regenerate.isPending;

  return (
    <div className="grid grid-cols-1 items-start gap-4 xl:grid-cols-2">
      <Card
        title="Two-step sign-in"
        subtitle="After your password, sign-in asks for a code from an authenticator app (Google Authenticator, 1Password, Authy and the like)."
        actions={enabled ? <Pill tone="green">On</Pill> : <Pill tone="grey">Off</Pill>}
      >
        {setup ? (
          <div className="space-y-3">
            <p className="text-[12.5px] text-zinc-600">Scan this code with your authenticator app, then enter the 6-digit code it shows.</p>
            <div className="inline-block rounded-lg bg-white p-3">
              <QRCode value={setup.uri} size={168} />
            </div>
            <form
              className="flex flex-wrap items-end gap-2"
              onSubmit={(e) => {
                e.preventDefault();
                verify.mutate();
              }}
            >
              <Field label="Code" className="w-40">
                <Input value={code} onChange={(e) => setCode(e.target.value)} inputMode="numeric" autoComplete="one-time-code" autoFocus />
              </Field>
              <Button type="submit" variant="primary" busy={verify.isPending} disabled={!code.trim()}>
                Turn on
              </Button>
            </form>
            <ErrorNote error={verify.error} />
          </div>
        ) : (
          <form
            className="space-y-3"
            onSubmit={(e) => {
              e.preventDefault();
              (enabled ? disable : enable).mutate();
            }}
          >
            <Field label="Your password" hint={enabled ? "Needed to turn it off or to make new backup codes." : "Needed to turn it on."}>
              <Input type="password" value={password} onChange={(e) => setPassword(e.target.value)} autoComplete="current-password" />
            </Field>
            <ErrorNote error={enable.error ?? disable.error ?? regenerate.error} />
            <div className="flex flex-wrap gap-2">
              <Button type="submit" variant={enabled ? "secondary" : "primary"} icon={ShieldCheck} busy={enable.isPending || disable.isPending} disabled={!password || busy}>
                {enabled ? "Turn off" : "Set up"}
              </Button>
              {enabled && (
                <Button busy={regenerate.isPending} disabled={!password || busy} onClick={() => regenerate.mutate()}>
                  New backup codes
                </Button>
              )}
            </div>
          </form>
        )}
        {codes && (
          <div className="mt-3 rounded-md border border-emerald-200 bg-emerald-50 p-3">
            <div className="text-[13px] font-medium text-emerald-900">Save these backup codes now. Each one signs you in once if you lose your device; they will not be shown again.</div>
            <div className="mt-2 flex items-start gap-2">
              <CodeBlock className="flex-1 bg-panel">{codes.join("\n")}</CodeBlock>
              <CopyButton text={codes.join("\n")} size="md" />
              <Button variant="ghost" onClick={() => setCodes(null)}>
                Done
              </Button>
            </div>
          </div>
        )}
      </Card>
      <PasswordCard />
      <ConnectedCard />
    </div>
  );
}

function PasswordCard() {
  const [current, setCurrent] = useState("");
  const [next, setNext] = useState("");
  const change = useMutation({
    mutationFn: () => must(authClient.changePassword({ currentPassword: current, newPassword: next, revokeOtherSessions: true })),
    onSuccess: () => {
      setCurrent("");
      setNext("");
    },
  });
  return (
    <Card title="Password" subtitle="Changing it signs you out everywhere else.">
      <form
        className="space-y-3"
        autoComplete="off"
        onSubmit={(e) => {
          e.preventDefault();
          change.mutate();
        }}
      >
        <Field label="Current password">
          <Input type="password" value={current} onChange={(e) => setCurrent(e.target.value)} autoComplete="current-password" />
        </Field>
        <Field label="New password" hint="At least 8 characters.">
          <Input type="password" value={next} onChange={(e) => setNext(e.target.value)} autoComplete="new-password" minLength={8} />
        </Field>
        <ErrorNote error={change.error} />
        {change.isSuccess && <Notice tone="green">Password changed.</Notice>}
        <Button type="submit" variant="primary" busy={change.isPending} disabled={!current || next.length < 8}>
          Change password
        </Button>
      </form>
    </Card>
  );
}

/** Google or Microsoft accounts that can sign in to this one. Linking happens while signed in, which proves both are yours. */
function ConnectedCard() {
  const qc = useQueryClient();
  const status = useQuery({ queryKey: ["auth-status"], queryFn: appStatus });
  const accounts = useQuery({ queryKey: ["linked-accounts"], queryFn: () => mustRead(authClient.listAccounts()) });
  const link = useMutation({
    mutationFn: (provider: "google" | "microsoft") => must(authClient.linkSocial({ provider, callbackURL: window.location.href, errorCallbackURL: window.location.href })),
  });
  const unlink = useMutation({
    mutationFn: (accountId: string) => must(authClient.unlinkAccount({ accountId })),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["linked-accounts"] }),
  });
  const linkError = new URLSearchParams(window.location.search).get("error");
  const providers = status.data?.providers ?? [];
  if (!providers.length) return null;
  const linked = new Map((accounts.data ?? []).map((a) => [a.providerId, a.id]));  // unlink takes Better Auth's row id

  return (
    <Card title="Connected accounts" subtitle="Sign in with Google or Microsoft instead of the password. Connect while signed in here.">
      <div className="space-y-2">
        {providers.map((p) => (
          <div key={p} className="flex items-center justify-between gap-2">
            <span className="text-[13px] font-medium">{PROVIDER_LABEL[p]}</span>
            {linked.has(p) ? (
              <div className="flex items-center gap-2">
                <Pill tone="green">Connected</Pill>
                <ConfirmButton size="sm" busy={unlink.isPending && unlink.variables === linked.get(p)} onConfirm={() => unlink.mutate(linked.get(p)!)} confirmLabel="Disconnect?">
                  Disconnect
                </ConfirmButton>
              </div>
            ) : (
              <Button size="sm" busy={link.isPending && link.variables === p} onClick={() => link.mutate(p)}>
                Connect
              </Button>
            )}
          </div>
        ))}
      </div>
      <ErrorNote error={link.error ?? unlink.error ?? (linkError ? `Connecting did not work (${linkError.replace(/_/g, " ")}).` : null)} className="mt-3" />
    </Card>
  );
}
