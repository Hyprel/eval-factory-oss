// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// The case editor's state: what it starts from, what it sends, and why it cannot save yet.
import type { CaseBody, Script, ScriptLine, TestCase } from "../../lib/testSuites";
import { newKey } from "./reorder";
import { DEFAULT_VOICE_TRIGGERS, type VoiceTriggers, voiceTriggerErrors } from "./VoicePersonaControls";

export type FormLine = ScriptLine & { key: number };
export type FormTurn = FormLine & { then: FormLine[] };
export interface FormScript { role: string; first_message: string; turns: FormTurn[] }
export interface Statement { key: number; text: string }

export interface CaseForm {
  name: string; mode: "goal" | "script"; goal: string; script: FormScript; expected_outcome: Statement[]; metric_ids: number[];
  persona_id: number | null; profile_id: number | null; language: string; max_turns: string;
  /** The chips, and what is typed but not a chip yet: it is saved too. */
  exit_phrases: string[]; exit_draft: string; stop_on_transfer: boolean;
  voice_triggers: VoiceTriggers;
}

export const MAX_TURNS = 50;
const MAX_NAME = 200;

export const newLine = (): FormLine => ({ key: newKey(), when: "", say: "", mode: "fixed" });
export const newTurn = (): FormTurn => ({ ...newLine(), then: [] });
export const newStatement = (text = ""): Statement => ({ key: newKey(), text });

const keyed = (s: Script): FormScript => ({ ...s, turns: s.turns.map((t) => ({ ...t, key: newKey(), then: t.then.map((f) => ({ ...f, key: newKey() })) })) });

/** The script as it is saved: without the row keys. */
export const toScript = ({ turns, ...script }: FormScript): Script => ({ ...script, turns: turns.map(({ key: _, then, ...turn }) => ({ ...turn, then: then.map(({ key: _key, ...line }) => line) })) });

/** `more` added to the phrases: trimmed, none empty, none twice. */
export const withPhrases = (phrases: string[], more: string[]) => [...new Set([...phrases, ...more].map((s) => s.trim()).filter(Boolean))];

export function toForm(c: TestCase | undefined, script: Script): CaseForm {
  return {
    name: c?.name ?? "",
    mode: c?.mode === "script" ? "script" : "goal",
    goal: c?.goal ?? "",
    script: keyed(script),
    expected_outcome: (c?.expected_outcome ?? []).map(newStatement),
    metric_ids: c?.metric_ids ?? [],
    persona_id: c?.persona_id ?? null,
    profile_id: c?.profile_id ?? null,
    language: c?.language ?? "en",
    max_turns: String(c?.max_turns ?? 15),
    exit_phrases: c?.exit_phrases ?? [],
    exit_draft: "",
    stop_on_transfer: c?.stop_on_transfer ?? true,
    voice_triggers: c?.voice_triggers ?? DEFAULT_VOICE_TRIGGERS,
  };
}

/** `saved` is the case as stored: triggers it never had and still lacks are left out. */
export function toBody(f: CaseForm, saved?: TestCase): CaseBody {
  const { barge_in, dtmf, silence_ms } = f.voice_triggers;
  const triggers = barge_in || dtmf || silence_ms !== null ? f.voice_triggers : null;
  return {
    name: f.name.trim(),
    mode: f.mode,
    goal: f.goal,
    ...(f.mode === "script" ? { script: toScript(f.script) } : {}),
    expected_outcome: f.expected_outcome.map((s) => s.text.trim()).filter(Boolean),
    metric_ids: f.metric_ids,
    persona_id: f.persona_id,
    profile_id: f.profile_id,
    language: f.language.trim(),
    max_turns: Number(f.max_turns),
    exit_phrases: withPhrases(f.exit_phrases, [f.exit_draft]),
    stop_on_transfer: f.stop_on_transfer,
    // voice_checks is left out: the API keeps what a case has
    ...(triggers || saved?.voice_triggers ? { voice_triggers: triggers } : {}),
  };
}

export function scenarioProblem(f: CaseForm): string {
  if (f.mode === "goal") return f.goal.trim() ? "" : "Write the instructions on Scenario Input.";
  if (!f.script.turns.length) return "Add at least one condition on Scenario Input.";
  return f.script.turns.some((t) => !t.say.trim() || t.then.some((n) => !n.say.trim())) ? 'Every condition and follow-up needs a "Say".' : "";
}

export function nameProblem(f: CaseForm): string {
  const length = [...f.name.trim()].length;
  if (!length) return "Give the case a name on Basics.";
  return length > MAX_NAME ? `The name is longer than ${MAX_NAME} characters.` : "";
}

export const basicsProblem = (f: CaseForm) => nameProblem(f) || (f.language.trim() ? "" : "Set a language on Basics.");

export function configProblem(f: CaseForm): string {
  const n = Number(f.max_turns);
  return Number.isInteger(n) && n >= 1 && n <= MAX_TURNS ? "" : `Max turns is a whole number from 1 to ${MAX_TURNS}.`;
}

export function triggerProblem(f: CaseForm): string {
  const { dtmf, silence_ms } = voiceTriggerErrors(f.voice_triggers);
  return dtmf ? `Keypad digits on Configuration: ${dtmf}` : silence_ms ? `Caller silence on Configuration: ${silence_ms}` : "";
}

export const formProblem = (f: CaseForm) => scenarioProblem(f) || basicsProblem(f) || configProblem(f) || triggerProblem(f);
