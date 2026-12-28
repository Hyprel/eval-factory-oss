// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// Shapes returned by the API (column names of the backend models plus a few computed fields).
import type { components } from "./api.gen";

export type Dict = Record<string, unknown>;

/** The signed-in person as the auth server knows them; null when the caller is an API key. */
export interface User {
  id: string;
  email: string;
  name: string;
}

export interface ModelChoice {
  provider?: string;
  model?: string;
  /** Which of the provider's keys the judge uses; absent: the oldest. */
  credential_id?: number | null;
}

/** The open project. Its `settings` are a free-form blob on the server; the judge's choice is the part the pages read. */
export type Project = Omit<Schemas["ProjectRow"], "settings"> & { settings: { judge_llm?: ModelChoice } };

/** /api/auth/app-status: is this the first account, and is sign-up open? */
export interface AuthStatus {
  app_name: string;
  has_users: boolean;
  allow_signup: boolean;
  providers: ("google" | "microsoft")[];
  /** The first account needs the code the sign-in service printed when it started. Missing: no. */
  setup_code_required?: boolean;
  /** May the signed-in person create a project? null when signed out. Missing (an older service): yes. */
  may_create_project?: boolean | null;
}

export type StackItem = Schemas["StackItem"];
export type StackKey = keyof Schemas["Stack"];
export type Stack = Schemas["Stack"];

/** GET /settings. `project.settings` is read through `Project`, which names the judge's choice. */
export type SettingsResponse = Omit<Schemas["SettingsResponse"], "project"> & { project: Project };

export type Credential = Schemas["CredentialRow"];

/** A key as the list shows it: the secret is only ever in the answer that created it (`ApiKeyCreated`). */
export type ApiKey = Schemas["ApiKeyRow"];
export type ApiKeyCreated = Schemas["ApiKeyCreated"];

/** Generated from the backend's OpenAPI (api.gen.ts, scripts/gen-api-types.sh): a renamed or removed field fails `tsc`. */
type Schemas = components["schemas"];
export type AgentProvider = "vapi" | "elevenlabs" | "bolna" | "koreai" | "sarvam";

/** An agent as GET /agents and GET /agents/{id} send it: its row, its conversation and issue counts, and whether it can be phoned. */
export type Agent = Schemas["AgentWithStats"];
/** What POST /agents answers: the row alone, without the counts. */
export type AgentRow = Schemas["AgentRowOut"];
/** What PATCH, Sync and Import answer: the row, and the issues a new prompt put back to open. */
export type AgentUpdated = Schemas["AgentUpdated"];
/** GET /agents/{id}/knowledge: an agent's documents and the space they take. */
export type Knowledge = Schemas["Knowledge"];
export type KnowledgeDoc = Schemas["KnowledgeDoc"];
/** The import picker lists Vapi's assistants with what Sync reads, and ElevenLabs' agents by id and name. */
export type RemoteAgent = Schemas["AssistantSummary"] | Schemas["RemoteAgent"];

export type EvalType = "binary" | "score" | "numeric" | "enum";

export interface PassCondition {
  op?: string;
  value?: unknown;
}

export type MetricStats = Schemas["MetricStats"];

/** A metric as the API answers; `stats` comes with a read, not with what a save or an install answers. */
export type Metric = Omit<Schemas["MetricOut"], "pass_condition" | "model"> & {
  /** The backend declares both as free-form objects; this is the shape the editor writes into them. */
  pass_condition: PassCondition;
  model: ModelChoice;
};

export type LibraryItem = Schemas["LibraryItem"];
export type MetricLibrary = Schemas["MetricLibrary"];

/** One row of a waterfall: GET /calls/{id}/spans and GET /traces/{id}. `start_ms` counts from the earliest span shown. */
export type Span = Schemas["WaterfallSpan"];
export type SpanTrace = Schemas["WaterfallTrace"];
export type SpansResponse = Schemas["SpansResponse"];

/** One trace: sent by a customer's agent over OTLP ("otel") or the platform's own AI work (eval, loop, replay, ...). */
export type TraceRow = Schemas["TraceRow"];
export type TracePage = Schemas["TracePage"];

export type LogStatus = Schemas["ActivityStatus"];

/** One row of the project's system log: an action, a background job, or a logged warning/error. */
export type LogRow = Schemas["LogRow"];
export type LogPage = Schemas["LogPage"];
export type ObservabilitySummary = Schemas["ObservabilitySummary"];

export type MetricReference = Schemas["MetricReference"];

export type MetricVersion = Schemas["MetricVersionRow"];

export type Evidence = Schemas["ScoreEvidence"];

export interface ChecklistItem {
  item?: string;
  verdict?: string;
  reason?: string;
}

export type Feedback = Schemas["FeedbackRow"];

export type FeedbackHistoryEntry = Schemas["FeedbackHistoryEntry"];

export type FeedbackLabel = Schemas["FeedbackLabel"];
export type FeedbackResponse = Schemas["FeedbackResponse"];

/** A result on a conversation as GET /calls/{id} sends it: the stored result, the label on it, and whether it counts in the verdict.
 * `details` is JSON the judge or the metric's code made up, so the shape pages read is kept here. */
export type Score = Omit<Schemas["CallScore"], "details"> & {
  details: { items?: ChecklistItem[]; judge_model?: string; logs?: string; [k: string]: unknown };
};

export type JudgeErrorKind = "billing" | "auth" | "model" | "rate_limit" | "network" | "code" | "other";

/** One turn of a transcript. */
export type TranscriptEntry = Schemas["TranscriptTurn"];

export interface Latency {
  source?: string;
  turn_ms?: number[];
  avg_ms?: number;
  p50_ms?: number;
  p95_ms?: number;
  max_ms?: number;
}

/** A conversation in the list, without its transcript. */
export type CallBrief = Schemas["CallBrief"];

/** GET /calls?paged=true */
export type CallPage = Schemas["CallPage"];

export type MonitorDay = Schemas["MonitorDay"];

/** A link the API built to open exactly what a number counts: a frontend route and its query (all strings). */
export type ApiLink = Schemas["ApiLink"];

/** The period a number covers: today so far plus the days before it, midnight to midnight in `tz`. */
export type MonitorRange = Schemas["WindowRange"];

export type MonitorAlertRef = Schemas["MonitorAlertRef"];

export type MonitorMetric = Schemas["MonitorMetric"];

export type MonitorBreakdownValue = Schemas["MonitorBreakdownValue"];

export type MonitorBreakdown = Schemas["MonitorBreakdown"];

/** One agent's row: Overview's Agents card and Online evals' "By agent". agent_id null = calls linked to no agent. */
export type MonitorAgentRow = Schemas["MonitorAgentRow"];

export type MonitorTotals = Schemas["MonitorTotals"];

export type Monitor = Schemas["Monitor"];

export type Alert = Schemas["AlertOut"];
/** What a create or an update answers: the alert, and a warning when its metric is switched off. */
export type SavedAlert = Schemas["AlertSaved"];

/** What POST /calls/add answers: the row and whether it has a recording, and a warning when the audio was kept without a transcript. */
export type CallAdded = Schemas["CallAdded"];

/** What POST /calls/sync answers: how many conversations came in, their ids, and how many another agent already has. */
export type SyncResult = Schemas["SyncResult"];

/** The project's ElevenLabs webhook: whether its secret is saved, and the address for an admin. */
export type ElevenLabsHook = Schemas["ElevenLabsHook"];

/** The waveform of a recording (GET /calls/{id}/recording/peaks): one array of peaks (0..1) per audio channel, all the same length. */
export type Waveform = Schemas["Peaks"];

/** A conversation with its transcript and results (GET /calls/{id}, and what PATCH, evaluate and a recording upload answer).
 * The latency is JSON from many platforms, so the shape pages read is kept here. */
export type CallDetail = Omit<Schemas["CallDetail"], "latency" | "scores"> & {
  latency: Latency;
  scores: Score[];
};

export type PreviewLabel = Schemas["HumanLabel"];

/** `evidence` is what the judge model or the metric's code wrote: the backend declares it free-form; {timestamp, quote} is what it asks for. */
export type PreviewRow = Omit<Schemas["PreviewResult"], "evidence"> & { evidence: Evidence[] };

export type PreviewResponse = Omit<Schemas["PreviewResponse"], "results"> & { results: PreviewRow[] };

export type JudgeMessage = Schemas["JudgeMessage"];
/** What render-prompt answers. */
export type PromptPreview = Schemas["PromptPreview"];

export type Improvement = Schemas["Improvement"];

// the fix loop

export type IssueEvidence = Schemas["IssueEvidence"];

/** An issue as the loop lists it: its row and where it sits in the loop (stage, note, live checks). */
export type Issue = Schemas["LoopDataIssue"];

/** A version as the loop shows it: its row and what the server works out from its test record. The blobs it holds (the
 * patch, the edits set aside, the replay, UAT and check records) are typed here. */
export type AgentVersion = Omit<Schemas["AgentVersionOut"], "test"> & { test: AttemptTest };

export type FixHunk = Schemas["FixHunk"];

/** A proposed edit that was not applied: outside the chosen issues, a line not in the prompt, or a suggestion. */
export type SetAsideHunk = Schemas["SetAsideHunk"];

export interface TestRow {
  issue_id: number;
  title: string;
  passed: number;
  total: number;
  failing: number[];
  /** a closed issue kept as a permanent test */
  locked?: boolean;
  /** replayed on its newest `total` conversations out of this many it cites */
  sampled_from?: number;
}

export interface RunStep {
  text: string;
  /** running | done */
  state: string;
  at?: string;
}

/** A UAT run of a draft: voice calls to the UAT copy of the agent, or the replay when no voice platform is connected. */
export interface UatRun {
  /** running | passed | failed | untested (the loop cannot phone agents on this platform) */
  status: string;
  /** voice | replay */
  mode: string;
  steps?: RunStep[];
  sim_ids?: number[];
  call_ids?: number[];
  rows?: { issue_id: number; title: string; passed: number; total: number; failing: number[] }[];
  regressions?: { call_id: number; metric_name: string }[];
  error?: string;
  created_copy?: boolean;
  /** who released an untested draft, and when */
  accepted_by?: string;
  accepted_at?: string;
  started_at?: string;
  finished_at?: string;
}

/** Check calls sent to the production agent after a release. */
export interface ConfirmRun {
  /** running | done | failed */
  status: string;
  steps?: RunStep[];
  sim_ids?: number[];
  call_ids?: number[];
  error?: string;
  /** "replay" when no platform is connected: simulated conversations on the released prompt */
  mode?: string;
}

export interface AttemptTest {
  call_ids?: number[];
  control_ids?: number[];
  /** conversations of closed issues, replayed with every later fix */
  locked_ids?: number[];
  rows?: TestRow[];
  controls?: { passed: number; total: number; regressions: number[]; unjudged?: number[] };
  uat?: UatRun;
  confirm?: ConfirmRun;
  /** the last try to write this version to the platform: running | done | failed, and why it failed */
  publish?: { status?: string; error?: string };
  /** the Replay job on this draft (runs in the background) */
  replay?: LoopJob;
}

/** A loop step running on the server in the background: Find issues, Draft fix, Replay or the root cause analysis. */
export type LoopJob = Schemas["LoopJob"];

/** A root cause the analysis may name: its label, who fixes it, and whether a prompt change can. */
export type CauseInfo = Schemas["CauseInfo"];

export type LoopStage = Schemas["LoopStage"];

/** An issue a prompt change has not fixed, set aside for a person. */
export type EscalatedIssue = Schemas["EscalatedIssue"];

/** `GET /agents/{id}/loop`: the agent's versions, issues and failing conversations, and where the loop stands. */
export type LoopData = Omit<Schemas["LoopData"], "versions" | "failing"> & {
  versions: AgentVersion[];
  /** the rows GET /calls sends; the page still reads them as CallBrief until that type is the generated one */
  failing: CallBrief[];
};
/** What POST /loop/fix answers: the loop, and the new draft (null while the job runs). */
export type LoopFixed = LoopData & { version: AgentVersion | null };
/** What a replay, UAT run or production check answers: the version with its record. */
export type VersionAnswer = { version: AgentVersion };
/** What a release or rollback answers. */
export type Deployed = Omit<Schemas["Deployed"], "version" | "versions"> & { version: AgentVersion; versions: AgentVersion[] };

/** `GET /agents/{id}/loop/diagnose/estimate`: what one Analyze run reads and roughly costs, before it runs. */
export type DiagnoseEstimate = Schemas["DiagnoseEstimate"];

/** `GET/PATCH /loop/settings`: the project's automatic chain switch and the server default it follows when unset, and its
 * root cause analysis switch. */
export type LoopSettings = Schemas["LoopSettings"];

/** One simulated phone call: a spoken caller talking to the agent on its voice platform. */
export type SimRun = Schemas["SimRunOut"];

export type SmeNote = Schemas["SmeNoteOut"];

/** How far the expert notes in scope have travelled round the loop. */
export type SmeJourneySummary = Schemas["SmeJourneySummary"];

export type SmeNoteList = Schemas["SmeNoteList"];

export type Memory = Schemas["MemoryOut"];

export type MemoryList = Schemas["MemoryList"];

/** One milestone of one observation, computed by the server from scores, issues, versions and live verdicts. */
export type LedgerStep = Schemas["LedgerStep"];

/** A production conversation an online eval failed, and how far its fix has come. */
export type LedgerItem = Schemas["LedgerItem"];

export type LedgerItemList = Schemas["LedgerItemList"];

export type LedgerSummary = Omit<Schemas["LoopSummary"], "issues" | "window" | "agents">;

export type LedgerEvent = Schemas["LedgerEvent"];

export type LedgerDetail = Schemas["LedgerDetail"];

export type MetricDraft = Schemas["MetricDraft"];
export type RescoreProgress = Schemas["RescoreProgress"];
export type RescoreState = Schemas["RescoreEstimate"];
export type RescoreQueued = Schemas["RescoreQueued"];
export type AgentMetricList = Schemas["AgentMetricList"];
export type AgentMetricRow = Schemas["AgentMetricRow"];
export type LibraryInstalled = Schemas["LibraryInstalled"];
