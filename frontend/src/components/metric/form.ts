// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { plural } from "../../lib/format";
import type { Metric } from "../../lib/types";

export interface MetricForm {
  name: string;
  description: string;
  category: string;
  /** "" means the metric runs on every agent's conversations. */
  agent_id: number | "";
  type: "llm_judge" | "custom_code" | "extract_code";
  /** An extract-and-code metric's fields: shown, never edited here. */
  extraction: Metric["extraction"];
  eval_type: "binary" | "score" | "numeric" | "enum";
  enum_values: string[];
  prompt: string;
  /** The judge also reads the agent's knowledge documents. */
  uses_knowledge: boolean;
  code: string;
  trigger: "always" | "automatic" | "custom" | "code";
  trigger_prompt: string;
  trigger_code: string;
  /** "" means no explicit rule: the default for yes/no and score metrics, informational otherwise. */
  pass_op: string;
  pass_value: string;
  model_provider: string;
  model_name: string;
  enabled: boolean;
  role: "deciding" | "observational" | "informational";
  note: string;
}

export const ROLES: { value: MetricForm["role"]; label: string; hint: string }[] = [
  { value: "observational", label: "Observational", hint: "Shows a pass rate and can alert. Never changes a conversation's outcome." },
  { value: "deciding", label: "Deciding", hint: "A conversation that fails this counts as failed." },
  { value: "informational", label: "Informational", hint: "Shows a value. No pass or fail, no alert." },
];

export const OPS: { value: string; label: string }[] = [
  { value: "==", label: "is exactly" },
  { value: "!=", label: "is not" },
  { value: ">=", label: "is at least" },
  { value: ">", label: "is more than" },
  { value: "<=", label: "is at most" },
  { value: "<", label: "is less than" },
  { value: "in", label: "is one of" },
  { value: "not_in", label: "is none of" },
];

export function opsFor(evalType: string): { value: string; label: string }[] {
  if (evalType === "binary") return OPS.filter((o) => o.value === "==");
  if (evalType === "enum") return OPS.filter((o) => ["==", "!=", "in", "not_in"].includes(o.value));
  return OPS;
}

const oneOf = <T extends string>(v: unknown, allowed: readonly T[], fallback: T): T => (allowed.includes(v as T) ? (v as T) : fallback);

export function toForm(m?: Partial<Metric> | null): MetricForm {
  const pc = m?.pass_condition ?? {};
  const hasRule = typeof pc.op === "string" && "value" in pc;
  return {
    name: m?.name ?? "",
    description: m?.description ?? "",
    category: m?.category ?? "",
    agent_id: m?.agent_id ?? "",
    type: oneOf(m?.type, ["llm_judge", "custom_code", "extract_code"] as const, "llm_judge"),
    extraction: m?.extraction ?? [],
    eval_type: oneOf(m?.eval_type, ["binary", "score", "numeric", "enum"] as const, "binary"),
    enum_values: m?.enum_values ?? [],
    prompt: m?.prompt ?? "",
    uses_knowledge: m?.uses_knowledge ?? false,
    code: m?.code ?? "",
    trigger: oneOf(m?.trigger, ["always", "automatic", "custom", "code"] as const, "always"),
    trigger_prompt: m?.trigger_prompt ?? "",
    trigger_code: m?.trigger_code ?? "",
    pass_op: hasRule ? String(pc.op) : "",
    pass_value: hasRule ? (Array.isArray(pc.value) ? pc.value.join(", ") : pc.value == null ? "" : String(pc.value)) : "",
    model_provider: m?.model?.provider ?? "",
    model_name: m?.model?.model ?? "",
    enabled: m?.enabled ?? true,
    role: oneOf(m?.role, ["deciding", "observational", "informational"] as const, "observational"),
    note: "",
  };
}

/** The labels typed in the Labels field: one per comma or line, trimmed, none empty. */
export function parseLabels(text: string): string[] {
  return text
    .split(/[,\n]/)
    .map((x) => x.trim())
    .filter(Boolean);
}

/** What the Labels field is missing for a save, or "". The server refuses the same. */
export function labelsProblem(f: MetricForm): string {
  if (f.eval_type !== "enum") return "";
  return new Set(f.enum_values.map((v) => v.trim()).filter(Boolean)).size < 2 ? "Add at least two different labels, separated by commas." : "";
}

export const isList = (op: string) => op === "in" || op === "not_in";
const asNumber = (raw: string) => (raw.trim() === "" ? NaN : Number(raw));
const listOf = (raw: string) => raw.split(",").map((s) => s.trim()).filter(Boolean);

/** An operator with nothing usable to compare with: no value, a value that is not a number where one is needed, no Yes or No. */
function noUsableValue(f: MetricForm): boolean {
  if (!f.pass_op) return false;
  const raw = f.pass_value.trim();
  const numeric = f.eval_type === "score" || f.eval_type === "numeric";
  if (f.eval_type === "binary") return raw !== "true" && raw !== "false";
  if (isList(f.pass_op)) return !listOf(raw).length || (numeric && listOf(raw).some((p) => Number.isNaN(asNumber(p))));
  return numeric ? Number.isNaN(asNumber(raw)) : raw === "";
}

/** What the pass rule is missing for a save, or "". The server refuses a rule with no value; the rest it cannot know. */
export function ruleProblem(f: MetricForm): string {
  if (!f.pass_op) return "";
  const numeric = f.eval_type === "score" || f.eval_type === "numeric";
  const parts = listOf(f.pass_value);
  if (noUsableValue(f)) {
    if (f.eval_type === "binary") return "Choose Yes or No.";
    if (isList(f.pass_op)) return parts.length ? "Every value must be a number." : "Enter at least one value, separated by commas.";
    return f.eval_type === "score" ? "Choose the pass score." : numeric ? "Enter the number a call must be compared with." : "Choose the label a call must be compared with.";
  }
  if (f.eval_type === "enum") {
    const gone = (isList(f.pass_op) ? parts : [f.pass_value.trim()]).find((p) => !f.enum_values.includes(p));
    if (gone) return `“${gone}” is not one of the labels. Choose from the labels above.`;
  }
  return "";
}

/**
 * A rule stored without a usable value, in the words for what the server really does with it (`eval/verdict.passes`):
 * an ordering comparison cannot be evaluated, so the result is neither pass nor fail; "is" and "is one of" never match,
 * "is not" and "is none of" always do.
 */
export function unfinishedRuleText(f: MetricForm): string {
  if (!noUsableValue(f)) return "";
  if (["<", "<=", ">", ">="].includes(f.pass_op)) return "This pass rule is unfinished, so the metric never passes or fails. Choose a value.";
  return f.pass_op === "!=" || f.pass_op === "not_in" ? "This pass rule is unfinished, so every result passes. Choose a value." : "This pass rule is unfinished, so every result fails. Choose a value.";
}

/** The form as saved and as typed: the definition the API takes, plus the rule's own fields (a half-filled rule is not in it). */
export function formSnapshot(f: MetricForm): string {
  return JSON.stringify([toBody(f), f.pass_op, f.pass_op ? f.pass_value : ""]);
}

function passCondition(f: MetricForm): Record<string, unknown> {
  if (!f.pass_op) return {};
  const raw = f.pass_value.trim();
  const numeric = f.eval_type === "score" || f.eval_type === "numeric";
  if (f.pass_op === "in" || f.pass_op === "not_in") {
    const parts = raw
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    return { op: f.pass_op, value: numeric ? parts.map(Number).filter((n) => !Number.isNaN(n)) : parts };
  }
  if (f.eval_type === "binary") return { op: f.pass_op, value: raw !== "false" };
  if (numeric) {
    const n = Number(raw);
    if (raw === "" || Number.isNaN(n)) return {};
    return { op: f.pass_op, value: n };
  }
  if (raw === "") return {};
  return { op: f.pass_op, value: raw };
}

/** The metric definition as the API takes it (without the version note). */
export function toBody(f: MetricForm): Record<string, unknown> {
  return {
    name: f.name.trim(),
    description: f.description,
    category: f.category.trim(),
    agent_id: f.agent_id === "" ? null : f.agent_id,
    type: f.type,
    eval_type: f.eval_type,
    enum_values: f.eval_type === "enum" ? f.enum_values : [],
    prompt: f.prompt,
    uses_knowledge: f.type !== "custom_code" && f.uses_knowledge,
    code: f.code,
    trigger: f.trigger,
    trigger_prompt: f.trigger_prompt,
    trigger_code: f.trigger_code,
    pass_condition: passCondition(f),
    model: f.type !== "custom_code" && f.model_provider ? { provider: f.model_provider, ...(f.model_name.trim() ? { model: f.model_name.trim() } : {}) } : {},
    enabled: f.enabled,
    role: f.role,
    ...(f.type === "extract_code" ? { extraction: f.extraction } : {}),
  };
}

/** What a save may send of `body`: the form has no way to edit an extract-and-code metric's definition, so it leaves it alone. */
export function savable(f: MetricForm, body: Record<string, unknown>): Record<string, unknown> {
  if (f.type !== "extract_code") return body;
  const { type: _type, code: _code, extraction: _extraction, prompt: _prompt, model: _model, ...rest } = body;
  return rest;
}

/** What an edit of these changes is the measuring itself, so results from before it no longer count. */
const MEASURING = ["type", "eval_type", "enum_values", "prompt", "uses_knowledge", "criteria", "code", "extraction", "trigger", "trigger_prompt", "trigger_code", "model"] as const;

/** As the server compares them: a field that is empty or off in either way is the same. */
function differs(a: unknown, b: unknown): boolean {
  const said = (v: unknown) => JSON.stringify(v === undefined || v === "" || v === false || (v && typeof v === "object" && Object.keys(v).length === 0) ? null : v);
  return said(a) !== said(b);
}

export type EditKind = "measuring" | "rule" | "role" | "words" | "scope" | "none";

/** What a change from one definition of a metric to another does to its results. */
export function editKind(before: object, after: object): EditKind {
  const [a, b] = [before as Record<string, unknown>, after as Record<string, unknown>];
  const changed = (keys: readonly string[]) => keys.some((k) => k in b && differs(a[k], b[k]));
  if (changed(MEASURING)) return "measuring";
  if (changed(["pass_condition"])) return "rule";
  if (changed(["role"])) return "role";
  if (changed(["agent_id", "enabled"])) return "scope";
  return changed(["name", "description"]) ? "words" : "none";
}

/**
 * Whether an edit can change this metric's answer or pass/fail, so that comparing is worth paying for. An LLM judge is
 * also sent the name and description (backend/app/eval/judge.py build_prompt), though they start no new scoring version.
 */
export function changesAnswer(before: object, after: object): boolean {
  const [a, b] = [before as Record<string, unknown>, after as Record<string, unknown>];
  const kind = editKind(a, b);
  return kind === "measuring" || kind === "rule" || (b.type === "llm_judge" && ["name", "description"].some((k) => differs(a[k], b[k])));
}

/** "100 conversations", or "up to 100 conversations" when a code trigger may skip some before a judge is asked. */
export function judged(metric: Pick<Metric, "type" | "trigger">, n: number): string {
  const upTo = metric.type !== "custom_code" && metric.trigger === "code" ? "up to " : "";
  return `${upTo}${plural(n, "conversation")}`;
}

/** What one conversation asks of the judge model. A judge looks things up and is asked again: no number of calls is a limit. */
export function callsEach(metric: Pick<Metric, "type">): string {
  return metric.type === "custom_code" ? "no model calls" : "one or more model calls each";
}

/** What saving (or restoring) does to the numbers and what it costs, in one sentence. */
export function editEffect(metric: Metric, next: object, doing = "Saving"): string {
  const coverage = metric.scoring?.coverage;
  const has = coverage?.scored ?? metric.stats?.evaluations ?? 0;
  const results = plural(has, "result");
  switch (editKind(metric, next)) {
    case "measuring":
      return has || coverage?.eligible
        ? `${doing} takes ${has ? `the ${results} so far` : "earlier results"} out of the charts (they stay on their conversations) and calls no model; scoring ${coverage ? judged({ type: metric.type, trigger: metric.trigger, ...next }, coverage.eligible) : "them"} again afterwards is up to you and takes ${callsEach({ type: metric.type, ...next })}.`
        : `${doing} changes no number, as there are no results yet, and calls no model.`;
    case "rule":
      return has ? `${doing} judges the ${results} so far again by the new pass rule: the numbers change in one step, and no model is called.` : `${doing} changes no number, as there are no results yet, and calls no model.`;
    case "role":
      return `${doing} changes what this metric counts for; conversations follow at once, and no model is called.`;
    case "scope":
      return `${doing} changes which conversations count in the numbers; no model is called.`;
    case "words":
      return `${doing} changes no number and calls no model.`;
    default:
      return "";
  }
}

/** Plain-language reading of the pass rule currently in the form. */
export function passRuleText(f: MetricForm): string {
  if (f.role === "informational") return "Informational: the value is recorded but the metric never passes or fails.";
  const unfinished = unfinishedRuleText(f);
  if (unfinished) return unfinished;
  const pc = passCondition(f);
  if (!pc.op) {
    if (f.eval_type === "binary") return "Passes when the answer is Yes (default).";
    if (f.eval_type === "score") return "Passes when the score is 3 or higher (default).";
    return "Informational: the value is recorded but the metric never passes or fails.";
  }
  const label = OPS.find((o) => o.value === pc.op)?.label ?? String(pc.op);
  const v = Array.isArray(pc.value) ? pc.value.join(", ") : pc.value === true ? "Yes" : pc.value === false ? "No" : String(pc.value);
  return `Passes when the value ${label} ${v}.`;
}

/** What an LLM judge hands back for the form as typed, and what of it passes (backend/app/eval/judge.py, verdict.passes). */
export function judgeReturns(f: MetricForm): { returns: string; passes: string } {
  const labels = f.enum_values.map((v) => v.trim()).filter(Boolean);
  const returns = {
    binary: "Returns yes or no.",
    score: "Returns a score from 0 to 5.",
    numeric: "Returns a number.",
    enum: labels.length ? `Returns one of: ${labels.join(", ")}.` : "Returns one of your labels.",
  }[f.eval_type];
  const never = "No pass rule: the result is shown but never passes or fails.";
  const unfinished = unfinishedRuleText(f);
  if (f.role === "informational") return { returns, passes: never };
  if (unfinished) return { returns, passes: unfinished };
  const { op, value } = passCondition(f) as { op?: string; value?: unknown };
  // the values that pass, of the few there are
  const meets = (v: unknown) => {
    const listed = (Array.isArray(value) ? value : [value]).includes(v);
    return op === "!=" || op === "not_in" ? !listed : listed;
  };
  if (f.eval_type === "binary") {
    const yes = !op || meets(true);
    const no = !!op && meets(false);
    if (yes && no) return { returns, passes: "Yes and no both pass." };
    return { returns, passes: yes ? "Yes passes, no fails." : no ? "No passes, yes fails." : "Yes and no both fail." };
  }
  if (f.eval_type === "score") {
    if (!op) return { returns, passes: "3 or more passes." };
    const v = Array.isArray(value) ? value.join(" or ") : String(value);
    const words: Record<string, string> = {
      "==": `Only ${v} passes.`,
      "!=": `Any score except ${v} passes.`,
      ">=": `${v} or more passes.`,
      ">": `More than ${v} passes.`,
      "<=": `${v} or less passes.`,
      "<": `Less than ${v} passes.`,
      in: `${v} passes.`,
      not_in: `Any score except ${v} passes.`,
    };
    return { returns, passes: words[op] };
  }
  if (!op) return { returns, passes: never };
  if (f.eval_type === "numeric" || !labels.length) return { returns, passes: passRuleText(f) };
  const pass = labels.filter(meets);
  const fail = labels.filter((l) => !meets(l));
  if (!pass.length) return { returns, passes: "No label passes." };
  return { returns, passes: fail.length ? `Passes: ${pass.join(", ")}. Fails: ${fail.join(", ")}.` : "Every label passes." };
}
