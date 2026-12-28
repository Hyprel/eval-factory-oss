// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// Test suites: the shapes the pages read, their queries and the few rules they share.
import { useQuery } from "@tanstack/react-query";
import { get, isAway } from "./api";
import type { components } from "./api.gen";
import { AWAY_MS } from "./hooks";

/** Generated from the backend's OpenAPI, as in types.ts: a renamed or removed field fails `tsc`. */
type Schemas = components["schemas"];
export type RunStatus = Schemas["TestRunStatus"];
export type ResultStatus = Schemas["TestResultStatus"];
export type ExecutionMode = Schemas["TestExecutionMode"];
export type Channel = Schemas["Channel"];
export type Variables = Schemas["SuiteProfileRow"]["main_agent_variables"];
export type Persona = Schemas["SuitePersonaRow"];
export type Profile = Schemas["SuiteProfileRow"];
export type ScriptLine = Schemas["ScriptLine"];
export type ScriptTurn = Schemas["ScriptTurn"];
export type Script = Schemas["Script"];
export type TestCase = Schemas["CaseRow"];
export type CaseBody = Schemas["CaseIn"];
export type Counts = Schemas["RunCounts"];
export type Run = Schemas["RunListRow"];
export type Check = Schemas["TestCheck"];
export type Result = Schemas["ResultRow"];
export type RunDetail = Schemas["RunDetail"];
export type Suite = Schemas["SuiteListRow"];
export type SuiteDetail = Schemas["SuiteDetail"];
export type Proposal = Schemas["Proposal"];
export type BuilderAnswer = Schemas["BuilderReply"];
export type ChatTarget = Schemas["ChatTargetIn"];
export type TargetMode = NonNullable<ChatTarget["mode"]>;
export type TargetMethod = NonNullable<ChatTarget["method"]>;
export type ChatTargetCheck = Schemas["ChatTargetCheck"];
/** A row of the launch's 422; an error body, so it is not in the OpenAPI. */
export interface MissingVariable { case_id: number; case_name: string; profile_id: number | null; profile_name: string | null; field: string }

export const suiteKey = (id: number) => ["test-suites", id] as const;
export const useSuites = () => useQuery({ queryKey: ["test-suites"], queryFn: () => get<Suite[]>("/test-suites") });
export const useSuite = (id: number) => useQuery({ queryKey: suiteKey(id), queryFn: () => get<SuiteDetail>(`/test-suites/${id}`) });
export const usePersonas = () => useQuery({ queryKey: ["test-personas"], queryFn: () => get<Persona[]>("/test-personas") });
export const useProfiles = () => useQuery({ queryKey: ["test-profiles"], queryFn: () => get<Profile[]>("/test-profiles") });

export const isActive = (status: RunStatus) => status === "queued" || status === "running";
const POLL_MS = 2_000;

/** Every 2 s while something in the answer is queued or running, then not at all. */
export const useRuns = (suiteId?: number) =>
  useQuery({
    queryKey: ["test-runs", { suiteId: suiteId ?? null }],
    queryFn: () => get<Run[]>("/test-runs", { suite_id: suiteId }),
    refetchInterval: (q) => (isAway(q.state.error) ? AWAY_MS : q.state.data?.some((r) => isActive(r.status)) ? POLL_MS : false),
  });
export const useRun = (id: number, enabled = true) =>
  useQuery({
    enabled,
    queryKey: ["test-runs", id],
    queryFn: () => get<RunDetail>(`/test-runs/${id}`),
    refetchInterval: (q) => (isAway(q.state.error) ? AWAY_MS : q.state.data && isActive(q.state.data.status) ? POLL_MS : false),
  });

/** The most conversations one run may hold; the launch answers 422 above it. */
export const MAX_CONVERSATIONS = 200;
export const MODE_LABEL: Record<ExecutionMode, string> = { live_http: "Live HTTP", prompt_simulation: "Prompt simulation" };
export const VOICE_RUN_LABEL = "Local simulated voice";
export const PROMPT_SIMULATION_NOTE = "The model plays the agent from its prompt, with no tools. This does not test your real bot.";
export const PROFILE_NOTE = "Use made-up staging test accounts only, never real customers.";

/** The chat target saved on an agent, or null. */
export function chatTargetOf(agent: { provider_config?: Record<string, unknown> | null } | undefined): ChatTarget | null {
  const t = agent?.provider_config?.chat_target as ChatTarget | null | undefined;
  return t?.url ? t : null;
}

export const emptyScript = (): Script => ({ role: "", first_message: "", turns: [] });
export const scriptOf = (s: Partial<Script> | null | undefined): Script => ({ ...emptyScript(), ...s, turns: (s?.turns ?? []).map((t) => ({ ...t, then: t.then ?? [] })) });

/** The names `{{ }}` can take from this profile (testing and main variables are one namespace). */
export const variableNames = (p: Profile) => [...new Set([...Object.keys(p.testing_agent_variables), ...Object.keys(p.main_agent_variables)])].sort();
