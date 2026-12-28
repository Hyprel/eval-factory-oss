// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { CATEGORY_ORDER, VALUE_TYPE_LABEL } from "./Metrics";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { CheckCircle2, Code2, Copy, FileCode2, RefreshCw, Save, Sparkles, Trash2, Wand2, X } from "lucide-react";
import { type ReactNode, useEffect, useMemo, useRef, useState } from "react";
import { useBlocker, useNavigate, useParams, useSearchParams } from "react-router-dom";
import { Button as ActionButton } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { FactText, Facts } from "../components/Access";
import { CodeEditor } from "../components/CodeEditor";
import { FeedbackTab } from "../components/metric/FeedbackTab";
import { UnsavedDialog } from "../components/UnsavedDialog";
import { hasUnsavedWork, setUnsavedWork } from "../lib/unsavedWork";
import { type MetricForm, ROLES, editEffect, editKind, formSnapshot, isList, judgeReturns, judged, labelsProblem, opsFor, parseLabels, passRuleText, ruleProblem, savable, toBody, toForm } from "../components/metric/form";
import { ScoringStatus } from "../components/metric/ScoringStatus";
import { TryIt } from "../components/metric/TryIt";
import { VersionsTab } from "../components/metric/VersionsTab";
import {
  Button,
  Card,
  CodeBlock,
  ConfirmButton,
  ErrorNote,
  Field,
  NotFoundState,
  Input,
  Modal,
  Notice,
  Page,
  PageHeader,
  Pill,
  QueryState,
  Segmented,
  Select,
  Tabs,
  Textarea,
  Toggle,
} from "../components/ui";
import { ApiError, del, get, isAway, patch, post } from "../lib/api";
import { useCanEdit } from "../lib/auth";
import { fmtPct, fmtRelative, plural, providerLabel } from "../lib/format";
import { AWAY_MS, useAgents, useMetricReference, useMetrics, useSettings } from "../lib/hooks";
import type { Metric, MetricDraft, MetricReference, RescoreQueued, RescoreState } from "../lib/types";
import { refreshVerdicts } from "../lib/verdicts";

type Tab = "definition" | "feedback" | "versions";

const TRIGGERS: { value: MetricForm["trigger"]; label: string; hint: string }[] = [
  { value: "always", label: "Always", hint: "The metric is evaluated on every call in its scope." },
  { value: "automatic", label: "When relevant (judge decides)", hint: "The judge first decides whether the situation this metric measures came up. If not, the call is marked N/A." },
  { value: "custom", label: "When a condition is met (describe it)", hint: "Describe the calls this metric applies to. Other calls are marked N/A." },
  { value: "code", label: "When code says so", hint: "A short piece of code decides, without an LLM call, whether the metric runs on a call." },
];

const roleName = (role: string) => ROLES.find((r) => r.value === role)?.label ?? role;

/** What a save that made a new version means for earlier results (a rename asked for a re-score). */
function savedText(before: Metric, after: Metric): string {
  const head = `Saved as version ${after.version}.`;
  // a new role beside a new pass rule would otherwise go unsaid
  const role = before.role === after.role ? "" : ` Its role is now ${roleName(after.role)}.`;
  switch (editKind(before, after)) {
    case "measuring":
      return `${head} Only results made with it count from now on. Earlier ones stay on their conversations.`;
    case "role":
      return `${head} It counts differently from now on. No model was called.`;
    case "rule":
      return (after.scoring?.judging ? `${head} No model is called.` : `${head} Earlier results were judged again by the new pass rule. No model was called.`) + role;
    default:
      return `${head} No number changes.`;
  }
}

/** A metric asked for again while old results are being judged by its new pass rule. */
const JUDGING_MS = 3000;

/** The API's cap on a metric name. */
const NAME_MAX = 200;

/** Conversations one re-score covers, newest first. */
const RESCORE_CALLS = 50;

export default function MetricEditor() {
  const params = useParams();
  const canEdit = useCanEdit();
  // only a whole number is a metric id: /metrics/abc is not asked of the API, whose answer is a raw validation error
  const valid = params.id === undefined || /^[1-9]\d{0,15}$/.test(params.id);
  const id = params.id && valid ? Number(params.id) : null;
  // once deleted, nothing on this page asks for the metric again (its queries would 404) while the app leaves for the list
  const [deleted, setDeleted] = useState<number | null>(null);
  const qc = useQueryClient();
  const metric = useQuery({
    queryKey: ["metrics", id],
    queryFn: () => get<Metric>(`/metrics/${id}`),
    enabled: id !== null && id !== deleted,
    refetchInterval: (q) => (isAway(q.state.error) ? AWAY_MS : q.state.data?.scoring?.judging ? JUDGING_MS : false),
  });
  const judging = !!metric.data?.scoring?.judging;
  const judged = useRef(false);
  useEffect(() => {
    if (judged.current && !judging) refreshVerdicts(qc); // the numbers changed everywhere in one step
    judged.current = judging;
  }, [judging, qc]);
  if (!valid || (metric.error instanceof ApiError && metric.error.status === 404)) {
    // the shared not-found page, as agents and conversations: a heading and the tab titled "Metric not found"
    return (
      <Page width="wide">
        <NotFoundState what="Metric" back={{ to: "/metrics", label: "Back to metrics" }} />
      </Page>
    );
  }
  if (id === null) {
    return (
      <Page width="wide">
        <Editor key="new" metric={null} />
      </Page>
    );
  }
  return (
    <Page width="wide">
      {id !== deleted && <QueryState query={metric}>{(m) => (canEdit ? <Editor key={m.id} metric={m} onDeleted={setDeleted} /> : <MetricView key={m.id} metric={m} />)}</QueryState>}
    </Page>
  );
}

const kindOf = (metric: Metric) => (metric.type === "custom_code" ? "Code metric" : metric.type === "extract_code" ? "Extract and code metric" : "LLM judge metric");

/** An extract-and-code metric's fields and code, to read. */
function KnowledgeToggle({ form, set }: { form: MetricForm; set: Setter }) {
  const named = /\{\{\s*knowledge\s*\}\}/.test(form.prompt);
  return (
    <div className="mt-3.5">
      <Toggle
        testId="metric-uses-knowledge"
        checked={form.uses_knowledge}
        onChange={(v) => set("uses_knowledge", v)}
        label="Check against knowledge base"
        hint={
          named && !form.uses_knowledge
            ? "The prompt uses {{knowledge}}, so the judge reads the agent's knowledge documents either way."
            : "The judge also reads the agent's knowledge documents. Long documents make each check cost more."
        }
      />
    </div>
  );
}

function ExtractDefinition({ form, set }: { form: MetricForm; set?: Setter }) {
  return (
    <Card title="Fields and code" testId="metric-extraction">
      <p className="mb-2.5 text-[12.5px] text-zinc-600">The model fills these fields from the conversation and the code decides. Both are edited through the API; saving here leaves them as they are.</p>
      <ul className="mb-3 space-y-1 text-[12.5px] text-zinc-700">
        {form.extraction.map((f) => (
          <li key={f.name} data-testid="metric-extraction-field">
            <span className="font-mono font-semibold text-ink">{f.name}</span> ({f.type}
            {f.enum_values?.length ? `: ${f.enum_values.join(", ")}` : ""}): {f.description}
          </li>
        ))}
      </ul>
      <CodeBlock className="max-h-[50vh]" testId="metric-code">
        {form.code || "(empty)"}
      </CodeBlock>
      {set && <KnowledgeToggle form={form} set={set} />}
    </Card>
  );
}

function MetricBadge({ metric }: { metric: Metric }) {
  return (
    <>
      <Pill tone="grey" testId="metric-version" attrs={{ "data-version": metric.version }}>
        v{metric.version}
      </Pill>
      {metric.builtin_key && <Pill tone="accent" title="Created with the project. It is an ordinary metric: edit it or duplicate it.">Starter</Pill>}
      {!metric.enabled && <Pill tone="amber" testId="metric-disabled">Disabled</Pill>}
    </>
  );
}

/** When the metric last changed and how it is doing, under its name. */
function MetricSubtitle({ metric, stats }: { metric: Metric; stats: Metric["stats"] | undefined }) {
  return (
    <>
      <span className="font-mono text-[12px]">{metric.slug}</span> · updated {fmtRelative(metric.updated_at)}
      {stats && (
        <>
          {" "}
          · <span title="All time, production conversations. Trends shows the last 30 days.">all time:</span> {stats.evaluations.toLocaleString()} evaluated
          {!!stats.not_applicable && ` · ${stats.not_applicable.toLocaleString()} not applicable`}
          {!!stats.errors && ` · ${stats.errors.toLocaleString()} not scored`}
          {stats.pass_rate !== null && ` · ${fmtPct(stats.pass_rate)} pass rate`}
          {stats.agreement !== null && ` · ${fmtPct(stats.agreement)} agreement over ${plural(stats.agreement_labels ?? stats.labels, "label")}`}
        </>
      )}
    </>
  );
}

/** A metric for a viewer: its definition to read, with its labels and versions. */
function MetricView({ metric }: { metric: Metric }) {
  const agents = useAgents();
  const list = useMetrics();
  const [params, setParams] = useSearchParams();
  const asked = params.get("tab");
  const tab: Tab = asked === "feedback" || asked === "versions" ? asked : "definition";
  const stats = list.data?.find((m) => m.id === metric.id)?.stats;
  const form = toForm(metric);
  const agentName = metric.agent_id ? (agents.data?.find((a) => a.id === metric.agent_id)?.name ?? `Agent ${metric.agent_id}`) : "All agents";
  return (
    <>
      <PageHeader
        kicker={kindOf(metric)}
        back={{ to: "/metrics", label: "Metrics" }}
        title={
          <span data-testid="metric-title" data-metric-id={metric.id} data-version={metric.version}>
            {metric.name}
          </span>
        }
        docTitle={metric.name}
        badge={<MetricBadge metric={metric} />}
        subtitle={<MetricSubtitle metric={metric} stats={stats} />}
      />
      <ScoringStatus metric={metric} />
      <MetricTabs metric={metric} labels={stats?.labels} value={tab} onChange={(t) => setParams(t === "definition" ? {} : { tab: t })} />
      {tab === "definition" && (
        <div className="space-y-4" data-testid="metric-definition">
          <Card title="What it measures">
            <Facts
              items={[
                { label: "Description", value: metric.description },
                { label: "Value type", value: VALUE_TYPE_LABEL[metric.eval_type] ?? metric.eval_type },
                { label: "Pass rule", value: passRuleText(form), testId: "metric-pass-rule-text" },
                { label: "Category", value: metric.category },
                ...(form.eval_type === "enum" ? [{ label: "Labels", value: form.enum_values.join(", ") }] : []),
                ...(form.type === "llm_judge" && form.model_provider ? [{ label: "Judge model", value: [providerLabel(form.model_provider), form.model_name].filter(Boolean).join(" · ") }] : []),
              ]}
            />
          </Card>
          <Card title="When it runs">
            <Facts
              items={[
                { label: "Enabled", value: metric.enabled ? "On" : "Off" },
                {
                  label: "Role",
                  value: (
                    <>
                      <span data-testid="metric-role-text">{roleName(form.role)}</span>. <span data-testid="metric-role-hint">{ROLES.find((r) => r.value === form.role)?.hint}</span>
                    </>
                  ),
                },
                { label: "Applies to", value: agentName },
                { label: "Trigger", value: TRIGGERS.find((t) => t.value === form.trigger)?.label },
                ...(form.type !== "custom_code" ? [{ label: "Knowledge base", value: <span data-testid="metric-uses-knowledge-text">{form.uses_knowledge ? "Read by the judge" : "Not read"}</span> }] : []),
                ...(form.trigger === "custom" ? [{ label: "Condition", value: form.trigger_prompt }] : []),
              ]}
            />
            {form.trigger === "code" && <FactText className="mt-3.5" label="Trigger code" text={form.trigger_code} code />}
          </Card>
          {form.type === "extract_code" ? (
            <ExtractDefinition form={form} />
          ) : (
            <Card title={form.type === "custom_code" ? "Code" : "Judge prompt"}>
              <CodeBlock wrap={form.type !== "custom_code"} className="max-h-[70vh]" testId={form.type === "custom_code" ? "metric-code" : "metric-prompt"}>
                {(form.type === "custom_code" ? form.code : form.prompt) || "(empty)"}
              </CodeBlock>
            </Card>
          )}
        </div>
      )}
      {tab === "feedback" && <FeedbackTab metric={metric} />}
      {tab === "versions" && <VersionsTab metric={metric} />}
    </>
  );
}

function MetricTabs({ metric, labels, value, onChange }: { metric: Metric; labels: number | undefined; value: Tab; onChange: (t: Tab) => void }) {
  return (
    <Tabs
      className="mb-4"
      testId="metric-tab"
      value={value}
      onChange={onChange}
      tabs={[
        { id: "definition", label: "Definition" },
        { id: "feedback", label: "Feedback", count: labels },
        { id: "versions", label: "Versions", count: metric.version },
      ]}
    />
  );
}

function Toast({ text, onClose }: { text: string; onClose: () => void }) {
  useEffect(() => {
    const t = window.setTimeout(onClose, 6000);
    return () => window.clearTimeout(t);
  }, [text, onClose]);
  return (
    <div role="status" data-testid="metric-toast" className="fixed bottom-5 right-5 z-50 flex max-w-sm items-start gap-2 rounded-lg border border-line bg-raised px-3.5 py-2.5 text-[13px] text-ink shadow-xl">
      <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
      <span className="min-w-0">{text}</span>
      <button type="button" aria-label="Dismiss" className="ml-1 rounded p-0.5 text-zinc-400 hover:text-ink" onClick={onClose}>
        <X className="h-3.5 w-3.5" />
      </button>
    </div>
  );
}

function Editor({ metric, onDeleted }: { metric: Metric | null; onDeleted?: (id: number) => void }) {
  const qc = useQueryClient();
  const navigate = useNavigate();
  const reference = useMetricReference();
  const agents = useAgents();
  const list = useMetrics();
  // the tab lives in the URL (?tab=), so a link to a metric's Feedback or Versions opens there, and back and refresh keep it
  const [params, setParams] = useSearchParams();
  const forAgent = metric ? null : Number(params.get("agent")) || null; // a new metric started from an agent's Metrics tab
  // the saved copy the form was filled from: what a save is checked against and what its time guard carries
  const [loaded, setLoaded] = useState<Metric | null>(metric);
  const [form, setForm] = useState<MetricForm>(() => ({ ...toForm(metric), ...(forAgent ? { agent_id: forAgent } : {}) }));
  const [baseline, setBaseline] = useState(() => formSnapshot({ ...toForm(metric), ...(forAgent ? { agent_id: forAgent } : {}) }));
  const asked = params.get("tab");
  const tab: Tab = metric && (asked === "feedback" || asked === "versions") ? asked : "definition";
  const definitionOpened = useRef(false);
  definitionOpened.current ||= tab === "definition";
  // pushes a history entry, as an agent's tabs do; Definition is the default and leaves the URL bare
  const setTab = (t: Tab) =>
    setParams((p) => {
      const next = new URLSearchParams(p);
      if (t === "definition") next.delete("tab");
      else next.set("tab", t);
      return next;
    });
  const [flash, setFlash] = useState<{ text: string; tone: "green" | "blue" } | null>(null);
  const [toast, setToast] = useState("");
  const set = <K extends keyof MetricForm>(k: K, v: MetricForm[K]) => setForm((f) => ({ ...f, [k]: v }));

  // A new metric left without a category is sorted into one of the project's categories once, when it is created
  // (the server asks the judge model once, else compares it locally). Nothing is asked while typing or drafting
  const categories = useMemo(() => [...new Set((list.data ?? []).map((m) => (m.category ?? "").trim()).filter(Boolean))], [list.data]);

  // What a copy of the metric becomes in the form: after a save, a restore, a reload, or a first load.
  const take = (m: Metric | null) => {
    const f = { ...toForm(m), ...(!m && forAgent ? { agent_id: forAgent } : {}) };
    setLoaded(m);
    setForm(f);
    setBaseline(formSnapshot(f));
  };
  const dirtyRef = useRef(false);
  const body = useMemo(() => toBody(form), [form]);
  const snapshot = formSnapshot(form);
  const dirty = snapshot !== baseline;
  dirtyRef.current = dirty;
  // The metric is read again while its results are judged or scored. Only a changed definition reloads the form, and never over
  // what is typed (a save then finds that someone else was faster, 409, and the person decides). Once what is typed is undone
  // or saved, the form shows the newest copy
  useEffect(() => {
    if (!dirty && metric && (metric.id !== loaded?.id || metric.updated_at !== loaded.updated_at)) take(metric);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [metric, dirty]);
  const saved = useMemo(() => toForm(loaded), [loaded]);
  const stats = metric ? list.data?.find((m) => m.id === metric.id)?.stats : undefined;
  const ref = reference.data;
  const isCode = form.type === "custom_code";
  // A rule or labels that were stored incomplete stay saveable until they are edited: the server checks only what a save changes
  const ruleChanged = form.eval_type !== saved.eval_type || form.pass_op !== saved.pass_op || form.pass_value !== saved.pass_value;
  const labelsChanged = form.eval_type !== saved.eval_type || JSON.stringify(form.enum_values) !== JSON.stringify(saved.enum_values);
  // a rule that points at a label taken out of the list is unfinished too
  const ruleError = ruleChanged || (form.eval_type === "enum" && labelsChanged) ? ruleProblem(form) : "";
  const labelsError = labelsChanged ? labelsProblem(form) : "";
  // what a save would be refused for; the server checks the same
  const missing = !form.name.trim()
    ? "Give the metric a name first"
    : form.type === "llm_judge" && !form.prompt.trim()
      ? "Write the judge prompt first: say what counts as a pass and a fail"
      : labelsError || ruleError;

  const adopt = (m: Metric) => {
    qc.setQueryData(["metrics", m.id], m);
    qc.invalidateQueries({ queryKey: ["metrics"], exact: true });
    refreshVerdicts(qc); // on/off, "Applies to", the pass rule or a restore recompute verdicts
  };

  const allowLeave = useRef(false);
  const sent = useRef("");
  const formSnapshotRef = useRef(snapshot);
  formSnapshotRef.current = snapshot;
  const save = useMutation({
    // the time this copy was loaded goes with the save: someone else's newer save is not overwritten
    mutationFn: () => {
      sent.current = snapshot;
      // a rule or labels left as they were stored are not sent: a metric stored incomplete can be renamed without the server being asked about them
      const { pass_condition, enum_values, ...rest } = savable(form, body);
      const send = { ...rest, ...(ruleChanged ? { pass_condition } : {}), ...(labelsChanged ? { enum_values } : {}) };
      return metric ? patch<Metric>(`/metrics/${metric.id}`, { ...(loaded ? send : savable(form, body)), note: form.note.trim() || undefined, base_updated_at: loaded?.updated_at }) : post<Metric>("/metrics", { ...body, note: form.note.trim() || undefined });
    },
    onSuccess: (m) => {
      adopt(m);
      setFlash(loaded ? { tone: "green", text: m.version !== loaded.version ? savedText(loaded, m) : "Saved." } : null);
      if (!metric) {
        allowLeave.current = true; // saved: nothing is left to lose
        navigate(`/metrics/${m.id}`, { replace: true });
      } else if (formSnapshotRef.current === sent.current) take(m);
      else {
        // typed on while the save was in flight: that stays, measured against what was saved
        setLoaded(m);
        setBaseline(formSnapshot(toForm(m)));
      }
    },
  });
  const duplicate = useMutation({
    mutationFn: () => post<Metric>(`/metrics/${metric!.id}/duplicate`),
    onSuccess: (m) => {
      qc.invalidateQueries({ queryKey: ["metrics"], exact: true });
      navigate(`/metrics/${m.id}`);
    },
  });
  const remove = useMutation({
    mutationFn: () => del(`/metrics/${metric!.id}`),
    onSuccess: () => {
      const gone = metric!.id;
      // unmount this editor and its tabs and stop their queries first, so none of them asks for the deleted metric again
      timers.current.forEach((t) => window.clearTimeout(t));
      timers.current = [];
      allowLeave.current = true;
      onDeleted?.(gone);
      qc.setQueryData<Metric[]>(["metrics"], (all) => all?.filter((m) => m.id !== gone));
      navigate("/metrics");
      void qc.cancelQueries({ queryKey: ["metrics", gone] });
      qc.removeQueries({ queryKey: ["metrics", gone] }); // the metric, its re-score estimate, feedback and versions
      refreshVerdicts(qc); // its results stop counting
    },
  });
  const timers = useRef<number[]>([]);
  useEffect(() => () => timers.current.forEach((t) => window.clearTimeout(t)), []);
  // a re-score is asked first, with what it covers and costs, and one runs at a time per metric
  const [rescoreAsk, setRescoreAsk] = useState<"recent" | "others" | null>(null);
  const rescoreKey = ["metrics", metric?.id, "backfill"];
  const rescore = useQuery({
    queryKey: rescoreKey,
    queryFn: () => get<RescoreState>(`/metrics/${metric!.id}/backfill`, { calls: RESCORE_CALLS }),
    enabled: !!metric,
    // while a run is in flight, look again until it is done; each look shows how far it is
    refetchInterval: (q) => (isAway(q.state.error) ? AWAY_MS : q.state.data?.running ? 1500 : false),
  });
  const rescoring = !!rescore.data?.running;
  const progress = rescore.data?.progress ?? null;
  // a run this page started or watched: when it finishes, say so and refresh the stats once
  const watching = useRef<number | null>(null);
  useEffect(() => {
    if (!progress) return;
    if (rescoring) {
      watching.current = progress.run;
      return;
    }
    if (watching.current === progress.run && progress.finished_at) {
      watching.current = null;
      setToast(`Scored ${plural(progress.done - progress.failed, "conversation")}${progress.failed ? `; ${progress.failed} could not be scored` : ""}.`);
      refreshVerdicts(qc);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [rescoring, progress?.run, progress?.finished_at]);
  // the visible label is the button's accessible name; its title stays a description
  const othersLeft = metric?.enabled ? (metric.scoring?.to_score ?? 0) : 0;
  const rescoreLabel = rescoring ? (progress ? `Re-scoring ${progress.done} of ${progress.total}…` : "Re-scoring…") : "Re-score recent conversations";
  const backfill = useMutation({
    mutationFn: (what: "recent" | "others") => post<RescoreQueued>(`/metrics/${metric!.id}/backfill`, what === "others" ? { others: true } : { calls: RESCORE_CALLS }),
    onSettled: () => qc.invalidateQueries({ queryKey: rescoreKey }),
    onSuccess: (d) => {
      watching.current = d.progress.run;
      setToast(`Scoring ${plural(d.queued.calls, "conversation")}. The button shows how far it is.`);
    },
  });

  const asksOthers = rescoreAsk === "others";
  // Leaving with unsaved changes asks first: a link in the app, the browser's Back, closing the tab. After a save, nothing asks.
  // The one flag (lib/unsavedWork.ts) the project switcher and sign-out ask by too; "Leave" is recorded there apart from the form being dirty
  const blocker = useBlocker(({ currentLocation, nextLocation }) => dirtyRef.current && hasUnsavedWork() && !allowLeave.current && currentLocation.pathname !== nextLocation.pathname);
  useEffect(() => setUnsavedWork(dirty), [dirty]);
  useEffect(() => () => setUnsavedWork(false), []);
  useEffect(() => {
    if (!dirty) return;
    const warn = (e: BeforeUnloadEvent) => {
      if (!hasUnsavedWork()) return;
      e.preventDefault();
      e.returnValue = "";
    };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);
  // saved while the question is open: it closes and the move goes ahead
  useEffect(() => {
    if (blocker.state === "blocked" && !dirty) blocker.proceed();
  }, [blocker, dirty]);

  const error = save.error ?? duplicate.error ?? remove.error ?? backfill.error;

  return (
    <>
      <PageHeader
        kicker={metric ? kindOf(metric) : "Metrics"}
        back={{ to: "/metrics", label: "Metrics" }}
        title={
          <span data-testid="metric-title" data-metric-id={metric?.id} data-version={metric?.version}>
            {metric ? metric.name : "New metric"}
          </span>
        }
        docTitle={metric ? metric.name : "New metric"}
        badge={
          metric ? (
            <MetricBadge metric={metric} />
          ) : undefined
        }
        subtitle={
          metric ? (
            <MetricSubtitle metric={metric} stats={stats} />
          ) : (
            "Define what to measure, try it on real calls on the right, then save."
          )
        }
        actions={
          <>
            {metric && (
              <>
                <Button icon={Copy} data-testid="metric-duplicate" busy={duplicate.isPending} disabled={dirty} title={dirty ? "Save your changes first; a copy is made from the saved definition" : undefined} onClick={() => duplicate.mutate()}>
                  Duplicate
                </Button>
                <ConfirmButton icon={Trash2} testId="metric-delete" busy={remove.isPending} onConfirm={() => remove.mutate()} confirmLabel="Delete? Results stay" title="The metric scores and counts no more. Its results stay on their conversations, marked." stableWidth>
                  Delete
                </ConfirmButton>
                {/* while conversations lack a result, "Score the others" below is the one to press */}
                {othersLeft === 0 && <Button
                  icon={RefreshCw}
                  data-testid="metric-rescore"
                  data-running={rescoring ? "true" : "false"}
                  data-done={progress?.done}
                  data-total={progress?.total}
                  aria-label={rescoreLabel}
                  busy={backfill.isPending || rescoring}
                  disabled={dirty || !metric.enabled || rescoring}
                  title={
                    dirty
                      ? "Save your changes first; re-scoring uses the saved definition"
                      : !metric.enabled
                        ? "Switch the metric on first"
                        : rescoring
                          ? "A re-score of this metric is running; wait for it to finish"
                          : `Score again, with this metric, the ${RESCORE_CALLS} most recent production conversations of the agents it runs for`
                  }
                  onClick={() => setRescoreAsk("recent")}
                >
                  {rescoreLabel}
                </Button>}
              </>
            )}
            {metric && dirty && (
              <Input
                className="!w-56"
                data-testid="metric-version-note"
                value={form.note}
                onChange={(e) => set("note", e.target.value)}
                placeholder="What changed? (optional)"
                aria-label="Version note"
                title="Recorded with the new version when this save changes what the metric measures"
              />
            )}
            <Button variant="primary" icon={Save} data-testid="metric-save" data-dirty={dirty ? "true" : "false"} busy={save.isPending} disabled={!!missing || (!!metric && !dirty)} title={missing || undefined} onClick={() => save.mutate()}>
              {metric ? (dirty ? "Save changes" : "Saved") : "Create metric"}
            </Button>
          </>
        }
      />
      <ErrorNote error={error} className="mb-3" />
      {save.error instanceof ApiError && save.error.status === 409 && metric && (
        <div className="-mt-1 mb-3">
          <Button
            size="sm"
            icon={RefreshCw}
            data-testid="metric-reload-conflict"
            onClick={() => {
              save.reset();
              // the saved copy replaces the form, which a background refresh never does
              void qc.fetchQuery({ queryKey: ["metrics", metric.id], queryFn: () => get<Metric>(`/metrics/${metric.id}`), staleTime: 0 }).then(take, () => undefined);
            }}
          >
            Reload the saved metric (discards your unsaved changes)
          </Button>
        </div>
      )}
      {flash && !error && (
        <Notice tone={flash.tone} className="mb-3" testId="metric-saved-notice">
          {flash.text}
        </Notice>
      )}

      {metric && dirty && editEffect(metric, body) && (
        <Notice tone="grey" className="mb-3" testId="metric-edit-effect">
          {editEffect(metric, body)}
        </Notice>
      )}
      {metric && (
        <ScoringStatus
          metric={metric}
          busy={rescoring && othersLeft > 0 ? (progress ? `Scoring ${progress.done} of ${progress.total}…` : "Scoring…") : backfill.isPending ? "Starting…" : undefined}
          disabled={dirty ? "Save your changes first; scoring uses the saved definition" : undefined}
          onScoreOthers={() => setRescoreAsk("others")}
        />
      )}

      {metric && (
        <MetricTabs metric={metric} labels={stats?.labels} value={tab} onChange={setTab} />
      )}

      {definitionOpened.current && (
        // hidden, not unmounted, on another tab: Try it keeps its picks and a paid result
        <div className={tab === "definition" ? "contents" : "hidden"}>
          {!metric && <DraftBox initialAgent={forAgent} onDraft={(d) => setForm((f) => ({ ...f, ...toForm({ ...toBody(f), ...d } as Partial<Metric>), note: f.note }))} />}
          {/* while a new metric is being created, nothing can be typed that the create would not carry */}
          <fieldset disabled={!metric && save.isPending} className="contents">
          <div className="grid grid-cols-1 items-start gap-4 xl:grid-cols-12">
            <div className="space-y-4 xl:col-span-7">
              <Card title="What it measures">
                <div className="space-y-3">
                  <Field label="Name" required aside={<span className={`text-[11.5px] tabular-nums ${form.name.length >= NAME_MAX ? "text-amber-700" : "text-zinc-400"}`}>{form.name.length}/{NAME_MAX}</span>}>
                    <Input data-testid="metric-name" value={form.name} maxLength={NAME_MAX} onChange={(e) => set("name", e.target.value)} placeholder="Confirms the appointment before ending the call" />
                  </Field>
                  <Field label="Description" hint="One sentence for people reading results. LLM judges also see it.">
                    <Textarea rows={2} data-testid="metric-description" value={form.description} onChange={(e) => set("description", e.target.value)} />
                  </Field>
                  <div className="flex flex-wrap items-start gap-x-6 gap-y-3">
                    <Field label="Evaluated by">
                      {form.type === "extract_code" ? (
                        <Pill tone="grey" testId="metric-type">
                          Extract and code
                        </Pill>
                      ) : (
                        <Segmented
                          testId="metric-type"
                          value={form.type}
                          onChange={(v) => set("type", v)}
                          options={[
                            { value: "llm_judge", label: <span className="inline-flex items-center gap-1.5"><Sparkles className="h-3 w-3" /> LLM judge</span> },
                            { value: "custom_code", label: <span className="inline-flex items-center gap-1.5"><Code2 className="h-3 w-3" /> Code</span> },
                          ]}
                        />
                      )}
                    </Field>
                    <Field label="Value type">
                      <Select className="!w-52" data-testid="metric-value-type" value={form.eval_type} onChange={(e) => setForm((f) => ({ ...f, eval_type: e.target.value as MetricForm["eval_type"], pass_op: "", pass_value: "" }))}>
                        <option value="binary">Yes / no (binary)</option>
                        <option value="score">Score from 0 to 5</option>
                        <option value="numeric">Number (count, %, ms …)</option>
                        <option value="enum">One of a set of labels (enum)</option>
                      </Select>
                    </Field>
                    <Field
                      label="Category"
                      hint={
                        !metric && !form.category.trim()
                          ? "Left blank, it is sorted into one of your categories when you create the metric: one short call to the project's judge model, or a local comparison without one."
                          : "Groups metrics in lists and on Trends."
                      }
                    >
                      <Input
                        className="!w-52"
                        data-testid="metric-category"
                        value={form.category}
                        onChange={(e) => set("category", e.target.value)}
                        placeholder={metric ? "None" : "Sorted when you create it"}
                        list="metric-categories"
                      />
                      <datalist id="metric-categories">
                        {[...new Set([...categories, ...CATEGORY_ORDER])].map((c) => (
                          <option key={c} value={c} />
                        ))}
                      </datalist>
                    </Field>
                  </div>
                  {form.eval_type === "enum" && (
                    <Field label="Labels" required hint="Comma-separated, at least two; the values the metric may return." error={labelsError}>
                      <LabelsInput values={form.enum_values} onChange={(v) => set("enum_values", v)} invalid={!!labelsError} />
                    </Field>
                  )}
                </div>
              </Card>

              <Card title="Pass rule" testId="metric-pass-rule-card">
                <div className="space-y-3.5">
                  <RoleField value={form.role} onChange={(v) => set("role", v)} />
                  <div className="flex flex-wrap items-end gap-2">
                    <Field label="A call passes this metric when the value">
                      <Select className="!w-72" data-testid="metric-pass-rule" value={form.pass_op} onChange={(e) =>
                        // a list ("4, 5") is not a single value, nor the other way round: the value starts again
                        setForm((f) => ({ ...f, pass_op: e.target.value, pass_value: e.target.value && f.eval_type === "binary" ? f.pass_value || "true" : isList(e.target.value) !== isList(f.pass_op) ? "" : f.pass_value }))
                      }>
                        <option value="">
                          {form.eval_type === "binary" ? "Default: is Yes" : form.eval_type === "score" ? "Default: is at least 3" : "Informational (no pass/fail)"}
                        </option>
                        {opsFor(form.eval_type).map((o) => (
                          <option key={o.value} value={o.value}>
                            {o.label} ({o.value})
                          </option>
                        ))}
                      </Select>
                    </Field>
                    {form.pass_op && <PassValue form={form} set={set} />}
                  </div>
                  {ruleError ? (
                    <p className="-mt-1.5 text-[12px] leading-snug text-red-600" data-testid="metric-pass-rule-error">
                      {ruleError}
                    </p>
                  ) : (
                    <p className="text-[12.5px] text-zinc-600" data-testid="metric-pass-rule-text">
                      {passRuleText(form)}
                    </p>
                  )}
                </div>
              </Card>

              {form.type === "extract_code" ? <ExtractDefinition form={form} set={set} /> : isCode ? <CodeCard form={form} set={set} reference={ref} /> : <PromptCard form={form} set={set} reference={ref} />}

              <Card title="When it runs" testId="metric-when-card">
                <div className="space-y-3.5">
                  <Toggle testId="metric-enabled" checked={form.enabled} onChange={(v) => set("enabled", v)} label="Enabled" hint="Switched off, it is skipped on new calls and its earlier results stop counting in verdicts and stats. They are kept, and count again when you switch it back on." />
                  <Field label="Applies to" hint="Runs on production conversations from this agent, or from every agent in the project. Results on other agents' conversations are kept but stop counting.">
                    <Select className="!w-80" data-testid="metric-applies-to" value={form.agent_id} onChange={(e) => set("agent_id", e.target.value ? Number(e.target.value) : "")}>
                      <option value="">All agents</option>
                      {(agents.data ?? []).map((a) => (
                        <option key={a.id} value={a.id}>
                          {a.name}
                        </option>
                      ))}
                    </Select>
                  </Field>
                  <Field label="Trigger" hint={TRIGGERS.find((t) => t.value === form.trigger)?.hint}>
                    <Select className="!w-80" data-testid="metric-trigger" value={form.trigger} onChange={(e) => set("trigger", e.target.value as MetricForm["trigger"])}>
                      {TRIGGERS.map((t) => (
                        <option key={t.value} value={t.value} disabled={form.type !== "llm_judge" && (t.value === "automatic" || t.value === "custom")}>
                          {t.label}
                          {form.type !== "llm_judge" && (t.value === "automatic" || t.value === "custom") ? " (LLM judge only)" : ""}
                        </option>
                      ))}
                    </Select>
                  </Field>
                  {form.trigger === "custom" && (
                    <Field label="Condition" hint="Plain language. You can use the same {{variables}} as in the prompt.">
                      <Textarea rows={3} data-testid="metric-trigger-condition" value={form.trigger_prompt} onChange={(e) => set("trigger_prompt", e.target.value)} placeholder="The caller asked to book, change or cancel an appointment." />
                    </Field>
                  )}
                  {form.trigger === "code" && (
                    <Field
                      label="Trigger code"
                      hint={ref?.trigger_contract ?? "The code receives `data`. Assign `_result`: truthy runs the metric on this call, falsy skips it (shown as N/A). Optional `_explanation` says why."}
                      aside={
                        ref?.trigger_template ? (
                          <button type="button" data-testid="metric-trigger-code-template" className="text-[12px] text-zinc-500 hover:text-link" onClick={() => set("trigger_code", ref.trigger_template ?? "")}>
                            {form.trigger_code.trim() ? "Replace with template" : "Start from template"}
                          </button>
                        ) : undefined
                      }
                    >
                      <CodeEditor testId="metric-trigger-code" rows={6} value={form.trigger_code} onChange={(v) => set("trigger_code", v)} placeholder={ref?.trigger_template ?? "_result = data['call_duration'] >= 30"} ariaLabel="Trigger code" />
                    </Field>
                  )}
                </div>
              </Card>
            </div>

            <div className="xl:sticky xl:top-3 xl:col-span-5 xl:max-h-[calc(100vh-24px)] xl:overflow-y-auto scroll-thin">
              {/* "what the judge sees" is a judge prompt's: only an LLM judge has one */}
              <TryIt metricId={metric?.id ?? null} body={body} isCode={form.type !== "llm_judge"} edited={dirty} saved={toBody(saved)} />
            </div>
          </div>
          </fieldset>
        </div>
      )}

      {metric && tab === "feedback" && (
        <FeedbackTab
          metric={metric}
          currentPrompt={form.prompt}
          onUsePrompt={(prompt) => {
            set("prompt", prompt);
            setFlash({ tone: "blue", text: "Loaded the suggested prompt into the editor. It is not saved yet: try it on the labelled calls, then save." });
            setTab("definition");
          }}
        />
      )}
      {metric && tab === "versions" && (
        <VersionsTab
          metric={metric}
          onRestored={(m) => {
            adopt(m);
            take(m);
            setFlash({ tone: "green", text: `Restored. The metric is now at version ${m.version}.` });
            setTab("definition");
          }}
        />
      )}
      {toast && <Toast text={toast} onClose={() => setToast("")} />}
      <UnsavedDialog open={blocker.state === "blocked"} onStay={() => blocker.state === "blocked" && blocker.reset()} onLeave={() => blocker.state === "blocked" && blocker.proceed()} />
      {metric && (
        <Modal
          testId="metric-rescore-dialog"
          open={rescoreAsk !== null}
          onClose={() => setRescoreAsk(null)}
          title={asksOthers ? "Score the others" : "Re-score recent conversations"}
          subtitle={asksOthers ? `Scores every production conversation that has no result of version ${metric.scoring?.version ?? metric.version} yet.` : "Scores recent production conversations with this metric's saved definition again, replacing its results on them."}
          footer={
            <>
              <Button data-testid="metric-rescore-cancel" onClick={() => setRescoreAsk(null)}>
                Cancel
              </Button>
              <Button
                variant="primary"
                icon={RefreshCw}
                data-testid="metric-rescore-confirm"
                data-calls={asksOthers ? othersLeft : rescore.data?.calls}
                disabled={rescoring || (asksOthers ? othersLeft === 0 : !rescore.data || rescore.data.calls === 0)}
                onClick={() => {
                  backfill.mutate(asksOthers ? "others" : "recent");
                  setRescoreAsk(null);
                }}
              >
                {asksOthers ? `Score ${plural(othersLeft, "conversation")}` : rescore.data ? `Re-score ${plural(rescore.data.calls, "conversation")}` : "Re-score"}
              </Button>
            </>
          }
        >
          {asksOthers ? (
            <p className="text-[13px] leading-relaxed text-zinc-700">
              <span className="font-medium text-ink">{judged(metric, othersLeft).replace(/^u/, "U")}</span>
              {metric.type === "custom_code" ? ", no model calls: a code metric runs here." : ", each using one or more judge-model calls, on the project's judge key."} It goes on in the background, newest first, and each conversation is scored once.
            </p>
          ) : !rescore.data ? (
            rescore.isError ? <ErrorNote error={rescore.error} /> : <p className="text-[13px] text-zinc-500">Counting the conversations…</p>
          ) : rescoring ? (
            <p className="text-[13px] text-zinc-700">
              A re-score of this metric is already running{progress ? ` (${progress.done} of ${progress.total} done)` : ""}. Wait for it to finish; its results update the stats when it is done.
            </p>
          ) : (
            <p className="text-[13px] leading-relaxed text-zinc-700">
              Covers the <span className="font-medium text-ink">{plural(rescore.data.calls, "most recent production conversation")}</span> of the agents this metric is on for.{" "}
              {rescore.data.several_per_call ? (
                <>
                  <span className="font-medium text-ink">
                    {rescore.data.code_trigger ? "Up to " : ""}
                    {plural(rescore.data.model_calls, "conversation")}
                  </span>
                  , each using one or more judge-model calls. They go on the project's judge key.
                  {rescore.data.code_trigger && " Its code trigger runs first, and the conversations it skips cost nothing."}
                </>
              ) : (
                "A code metric runs here, with no model calls."
              )}
            </p>
          )}
        </Modal>
      )}
    </>
  );
}

/** The role picker. Making a metric Deciding asks first, as it changes which conversations count as failed. */
function RoleField({ value, onChange }: { value: MetricForm["role"]; onChange: (v: MetricForm["role"]) => void }) {
  const [asking, setAsking] = useState(false);
  return (
    <>
      <Field label="Role" hint={ROLES.find((r) => r.value === value)?.hint}>
        <Select className="!w-72" data-testid="metric-role" value={value} onChange={(e) => (e.target.value === "deciding" ? setAsking(true) : onChange(e.target.value as MetricForm["role"]))}>
          {ROLES.map((r) => (
            <option key={r.value} value={r.value}>
              {r.label}
            </option>
          ))}
        </Select>
      </Field>
      <Dialog open={asking} onOpenChange={setAsking}>
        <DialogContent data-testid="metric-role-dialog">
          <DialogHeader>
            <DialogTitle>Make this a Deciding metric?</DialogTitle>
            <DialogDescription>A conversation that fails this metric will count as failed.</DialogDescription>
          </DialogHeader>
          <p className="text-[13px]">When you save, conversation outcomes are worked out again, with no model call.</p>
          <DialogFooter>
            <ActionButton variant="outline" data-testid="metric-role-cancel" onClick={() => setAsking(false)}>
              Cancel
            </ActionButton>
            <ActionButton
              data-testid="metric-role-confirm"
              onClick={() => {
                onChange("deciding");
                setAsking(false);
              }}
            >
              Make it Deciding
            </ActionButton>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </>
  );
}

type Setter = <K extends keyof MetricForm>(k: K, v: MetricForm[K]) => void;

/** The Labels field keeps what was typed, commas and spaces included: the labels are read from it, never written back into it. */
function LabelsInput({ values, onChange, invalid }: { values: string[]; onChange: (v: string[]) => void; invalid: boolean }) {
  const [text, setText] = useState(values.join(", "));
  // labels that did not come from typing here (a draft, a restore, a reload) replace the text
  useEffect(() => {
    if (JSON.stringify(parseLabels(text)) !== JSON.stringify(values)) setText(values.join(", "));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [values]);
  return (
    <Input
      data-testid="metric-enum-values"
      value={text}
      onChange={(e) => {
        setText(e.target.value);
        onChange(parseLabels(e.target.value));
      }}
      placeholder="resolved, escalated, abandoned"
      aria-invalid={invalid || undefined}
    />
  );
}

function PassValue({ form, set }: { form: MetricForm; set: Setter }) {
  const multi = form.pass_op === "in" || form.pass_op === "not_in";
  if (form.eval_type === "binary") {
    return (
      <Select className="!w-28" data-testid="metric-pass-value" value={form.pass_value === "true" || form.pass_value === "false" ? form.pass_value : ""} onChange={(e) => set("pass_value", e.target.value)} aria-label="Value">
        {form.pass_value !== "true" && form.pass_value !== "false" && <option value="">Choose…</option>}
        <option value="true">Yes</option>
        <option value="false">No</option>
      </Select>
    );
  }
  if (form.eval_type === "enum" && !multi && form.enum_values.length > 0) {
    return (
      <Select className="!w-52" data-testid="metric-pass-value" value={form.pass_value} onChange={(e) => set("pass_value", e.target.value)} aria-label="Value">
        <option value="">Choose a label</option>
        {form.enum_values.map((v) => (
          <option key={v} value={v}>
            {v}
          </option>
        ))}
        {form.pass_value && !form.enum_values.includes(form.pass_value) && <option value={form.pass_value}>{form.pass_value}</option>}
      </Select>
    );
  }
  if (multi) return <Input className="!w-64" data-testid="metric-pass-value" value={form.pass_value} onChange={(e) => set("pass_value", e.target.value)} placeholder="comma-separated values" aria-label="Values" />;
  if (form.eval_type === "score") {
    return (
      <Select className="!w-24" data-testid="metric-pass-value" value={form.pass_value} onChange={(e) => set("pass_value", e.target.value)} aria-label="Value">
        <option value="">–</option>
        {[0, 1, 2, 3, 4, 5].map((n) => (
          <option key={n} value={n}>
            {n}
          </option>
        ))}
      </Select>
    );
  }
  return <Input type={form.eval_type === "numeric" ? "number" : "text"} className="!w-36" data-testid="metric-pass-value" value={form.pass_value} onChange={(e) => set("pass_value", e.target.value)} placeholder="value" aria-label="Value" />;
}

function PromptCard({ form, set, reference }: { form: MetricForm; set: Setter; reference?: MetricReference }) {
  const output = judgeReturns(form);
  const settings = useSettings();
  const providers = settings.data?.options.llm_providers ?? [];
  const area = useRef<HTMLTextAreaElement | null>(null);
  const insert = (name: string) => {
    const token = `{{${name}}}`;
    const el = area.current;
    const start = el?.selectionStart ?? form.prompt.length;
    const end = el?.selectionEnd ?? form.prompt.length;
    set("prompt", form.prompt.slice(0, start) + token + form.prompt.slice(end));
    requestAnimationFrame(() => {
      if (!el) return;
      el.focus();
      el.selectionStart = el.selectionEnd = start + token.length;
    });
  };
  return (
    <Card testId="metric-prompt-card" title="Judge prompt" subtitle="Say exactly what counts as a pass and a fail, including the borderline cases. The transcript is added automatically.">
      <div className="mb-2">
        <div className="mb-1 kicker">Variables — click to insert at the cursor</div>
        <div className="flex flex-wrap gap-1">
          {(reference?.template_variables ?? []).map((v) => (
            <button
              key={v.name}
              type="button"
              data-testid="metric-prompt-variable"
              data-variable={v.name}
              title={v.description}
              onClick={() => insert(v.name)}
              className="inline-flex h-[22px] items-center rounded border border-zinc-200 bg-zinc-50 px-1.5 font-mono text-[11.5px] text-zinc-700 transition-colors hover:border-accent-200 hover:bg-accent-50 hover:text-link"
            >
              {`{{${v.name}}}`}
            </button>
          ))}
          {!reference && <span className="text-[12px] text-zinc-400">Loading variables…</span>}
        </div>
      </div>
      <div className="@container">
        <div className="flex flex-col gap-3 @min-[520px]:flex-row @min-[520px]:items-start">
          <div className="min-w-0 flex-1">
            <Textarea
              ref={area}
              mono
              rows={18}
              data-testid="metric-prompt"
              value={form.prompt}
              onChange={(e) => set("prompt", e.target.value)}
              placeholder={"Decide whether the agent confirmed the appointment details before the call ended.\n\nPass: the agent read back the date, time and service, and the caller agreed.\nFail: the call ended without a read-back, or the read-back was wrong.\nNot applicable: no appointment was booked or changed."}
              aria-label="Judge prompt"
              aria-required="true"
              aria-invalid={!form.prompt.trim() || undefined}
            />
            {!form.prompt.trim() && <p className="mt-1 text-[12px] text-red-600">Required: the judge has nothing to go on without a prompt.</p>}
          </div>
          <aside data-testid="metric-output-summary" className="space-y-2 rounded-lg border border-line bg-zinc-50 p-3 text-[12px] leading-snug text-zinc-600 @min-[520px]:w-[220px] @min-[520px]:shrink-0">
            <h3 className="text-[12.5px] font-semibold text-ink">What the judge returns &amp; what counts as passing</h3>
            <p>{output.returns}</p>
            <p className="font-medium text-ink">{output.passes}</p>
            <p>It also gives an explanation and quotes. It can answer “not applicable”, or that it cannot decide.</p>
            <p>You do not need to describe the output format, or what to answer when it cannot decide, in your prompt.</p>
          </aside>
        </div>
      </div>
      <div className="mt-3.5 grid grid-cols-1 gap-3 border-t border-zinc-100 pt-3.5 sm:grid-cols-2">
        <Field label="Judge model provider" hint="Leave on the project's judge model unless this metric needs a different one.">
          <Select data-testid="metric-model-provider" value={form.model_provider} onChange={(e) => set("model_provider", e.target.value)}>
            <option value="">Project judge model{settings.data?.stack.judge_llm.using ? ` (${settings.data.stack.judge_llm.using})` : ""}</option>
            {providers.map((p) => (
              <option key={p} value={p}>
                {providerLabel(p)}
              </option>
            ))}
            {form.model_provider && !providers.includes(form.model_provider) && <option value={form.model_provider}>{form.model_provider}</option>}
          </Select>
        </Field>
        <Field label="Model">
          <Input mono data-testid="metric-model-name" disabled={!form.model_provider} value={form.model_name} onChange={(e) => set("model_name", e.target.value)} placeholder={form.model_provider ? settings.data?.options.default_models.judge[form.model_provider] ?? "provider default" : "–"} />
        </Field>
      </div>
      <KnowledgeToggle form={form} set={set} />
    </Card>
  );
}

function RefBlock({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div>
      <div className="mb-1 kicker">{title}</div>
      {children}
    </div>
  );
}

function CodeCard({ form, set, reference }: { form: MetricForm; set: Setter; reference?: MetricReference }) {
  const hasCode = form.code.trim().length > 0;
  const template = reference?.code_template ?? "";
  return (
    <Card
      testId="metric-code-card"
      title="Code"
      subtitle="Python, run in a sandbox for each call. It reads `data` and assigns `_result`."
      actions={
        hasCode ? (
          <ConfirmButton size="sm" variant="secondary" icon={FileCode2} testId="metric-code-template" disabled={!template} onConfirm={() => set("code", template)} confirmLabel="Replace the current code?">
            Start from template
          </ConfirmButton>
        ) : (
          <Button size="sm" icon={FileCode2} data-testid="metric-code-template" disabled={!template} onClick={() => set("code", template)}>
            Start from template
          </Button>
        )
      }
    >
      <div className="grid grid-cols-1 gap-3.5 xl:grid-cols-[minmax(0,1fr)_248px]">
        <div className="min-w-0">
          <CodeEditor testId="metric-code" rows={22} value={form.code} onChange={(v) => set("code", v)} placeholder={template || "_result = True"} ariaLabel="Metric code" />
        </div>
        <div className="scroll-thin min-w-0 space-y-3 xl:max-h-[440px] xl:overflow-y-auto xl:pr-1">
          <RefBlock title="Contract">
            <p className="text-[12px] leading-relaxed text-zinc-700">{reference?.code_contract ?? "Assign `_result`."}</p>
          </RefBlock>
          <RefBlock title="Fields of data">
            <dl className="space-y-1">
              {(reference?.code_data_fields ?? []).map((f) => (
                <div key={f.name} className="text-[12px] leading-snug">
                  <dt className="inline font-mono text-[11.5px] text-link">{f.name}</dt> <span className="font-mono text-[11px] text-zinc-400">{f.type}</span>
                  <dd className="text-zinc-600">{f.description}</dd>
                </div>
              ))}
            </dl>
          </RefBlock>
          <RefBlock title="Allowed imports">
            <div className="flex flex-wrap gap-1">
              {(reference?.allowed_imports ?? []).map((m) => (
                <span key={m} className="rounded bg-zinc-100 px-1.5 font-mono text-[11.5px] text-zinc-700">
                  {m}
                </span>
              ))}
            </div>
          </RefBlock>
        </div>
      </div>
    </Card>
  );
}

function dryRunText(d: NonNullable<MetricDraft["dry_run"]>): string {
  const where = d.synthetic ? "an empty sample call (this project has no calls yet)" : `${plural(d.calls, "recent call")}`;
  const na = d.results.filter((r) => !r.applicable).length;
  if (d.tested === "trigger") {
    // only the trigger code ran: say so, and what it decided, not that the metric ran without errors
    const runs = d.results.length - na;
    const parts = [runs ? `it would run on ${runs}` : "", na ? `${na} skipped` : ""].filter(Boolean);
    return `Trigger tested on ${where}; the judge itself wasn't run${parts.length ? `: ${parts.join(", ")}` : ""}.`;
  }
  const values = d.results.filter((r) => r.applicable && r.value !== null && r.value !== undefined).map((r) => String(r.value));
  const parts = [values.length ? `values ${values.join(", ")}` : "", na ? `${na} N/A` : ""].filter(Boolean);
  return `Test run on ${where} without errors${parts.length ? `: ${parts.join("; ")}` : ""}.`;
}

function DraftBox({ onDraft, initialAgent }: { onDraft: (d: Partial<Metric>) => void; initialAgent: number | null }) {
  const agents = useAgents();
  const [text, setText] = useState("");
  const [agent, setAgent] = useState<number | "">(initialAgent ?? "");
  const draft = useMutation({
    mutationFn: () => post<MetricDraft>("/metrics/draft", { description: text.trim(), agent_id: agent === "" ? undefined : agent }),
    // the chosen agent, or All agents (null), becomes "Applies to", replacing an earlier draft's scope
    onSuccess: (d) => onDraft({ ...d, agent_id: agent === "" ? null : agent }),
  });
  const d = draft.data;
  const scopedTo = d?.agent_id ? agents.data?.find((a) => a.id === d.agent_id)?.name : undefined;
  return (
    <section className="mb-4 rounded-lg border border-accent-200 bg-accent-50/50 p-3.5" data-testid="metric-draft-box">
      <div className="mb-2 flex items-center gap-2">
        <Wand2 className="h-3.5 w-3.5 text-link" />
        <h2 className="text-[13px] font-semibold">Describe what you want to measure</h2>
        <span className="text-[12px] text-zinc-500">A first version is written into the form below: code for mechanical checks, an LLM judge otherwise. Nothing is saved until you press Create.</span>
      </div>
      <div className="flex flex-col gap-2 lg:flex-row lg:items-start">
        <Textarea rows={2} className="flex-1" data-testid="metric-draft-input" aria-label="Describe what you want to measure" value={text} onChange={(e) => setText(e.target.value)} placeholder="The agent must never quote a price that is not in its instructions, and should offer to check with staff instead." />
        <div className="flex shrink-0 items-start gap-2">
          <Select className="!w-48" data-testid="metric-draft-agent" value={agent} onChange={(e) => setAgent(e.target.value ? Number(e.target.value) : "")} aria-label="Agent the metric is for" title="The metric is drafted for this agent and applies only to its calls.">
            <option value="">All agents</option>
            {(agents.data ?? []).map((a) => (
              <option key={a.id} value={a.id}>
                {a.name}
              </option>
            ))}
          </Select>
          <Button variant="primary" icon={Wand2} data-testid="metric-draft-submit" busy={draft.isPending} disabled={text.trim().length < 5} onClick={() => draft.mutate()}>
            {draft.isPending ? "Drafting" : "Draft metric"}
          </Button>
        </div>
      </div>
      <ErrorNote error={draft.error} className="mt-2" />
      {d && draft.isSuccess && !draft.isPending && (
        <div className="mt-2 space-y-1.5 text-[12.5px]" data-testid="metric-draft-result" data-type={d.type}>
          <p className="text-emerald-700">
            Drafted as {d.type === "custom_code" ? <strong>code</strong> : <strong>an LLM judge</strong>}
            {d.draft_reason ? `: ${d.draft_reason}` : "."}
          </p>
          {d.dry_run && (
            <p className="text-zinc-600" data-testid="metric-draft-dry-run">
              {dryRunText(d.dry_run)}
            </p>
          )}
          <p className="text-zinc-600">{scopedTo ? `Applies to ${scopedTo} only.` : "Applies to all agents."} Change it under When it runs.</p>
          {(d.draft_notes ?? []).map((n) => (
            <Notice key={n} tone="amber">
              {n}
            </Notice>
          ))}
          <p className="text-zinc-600">Read the draft and the pass rule, try it on a few calls, then create the metric.</p>
        </div>
      )}
    </section>
  );
}
