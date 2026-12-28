// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// How a run, its mode and each conversation's outcome read. Only a certain pass is green.
import { type Channel, type Counts, type ExecutionMode, MODE_LABEL, type ResultStatus, type RunStatus, VOICE_RUN_LABEL } from "../../lib/testSuites";
import { Pill, VerdictPill } from "../ui";

export function ResultPill({ status }: { status: ResultStatus }) {
  if (status === "pass") return <VerdictPill success />;
  if (status === "fail") return <VerdictPill success={false} />;
  if (status === "inconclusive") return <Pill tone="amber">Inconclusive</Pill>;
  if (status === "no_verdict") return <Pill tone="grey">No verdict</Pill>;
  if (status === "running") return <Pill tone="blue" pulse>Running</Pill>;
  return <Pill tone="grey">Queued</Pill>;
}

export function RunStatusPill({ status }: { status: RunStatus }) {
  if (status === "queued") return <Pill tone="grey">Queued</Pill>;
  if (status === "running") return <Pill tone="blue" pulse>Running</Pill>;
  // the run itself broke: not a verdict on the agent
  if (status === "failed") return <Pill tone="amber">Interrupted</Pill>;
  return <Pill tone="grey">Completed</Pill>;
}

export function ModePill({ mode, testId }: { mode: ExecutionMode; testId?: string }) {
  return (
    <Pill tone={mode === "live_http" ? "accent" : "amber"} testId={testId}>
      {MODE_LABEL[mode]}
    </Pill>
  );
}

/** A voice run says so; a chat run, the usual one, says nothing. */
export function ChannelPill({ channel }: { channel: Channel }) {
  if (channel !== "voice") return null;
  return (
    <Pill tone="accent" testId="run-channel">
      {VOICE_RUN_LABEL}
    </Pill>
  );
}

const COUNTED: [keyof Counts, string, string][] = [
  ["pass", "passed", "text-emerald-700"],
  ["fail", "failed", "text-red-700"],
  ["inconclusive", "inconclusive", "text-amber-800"],
  ["no_verdict", "with no verdict", "text-muted-foreground"],
  ["running", "running", "text-muted-foreground"],
  ["queued", "queued", "text-muted-foreground"],
];

/** "2 passed, 1 failed", only what is not zero; nothing at all reads as a dash. */
export function RunCounts({ counts }: { counts: Counts | undefined }) {
  const shown = COUNTED.filter(([key]) => counts?.[key]);
  if (!shown.length) return <span className="text-muted-foreground">–</span>;
  return (
    <span className="tnum">
      {shown.map(([key, word, tone], i) => (
        <span key={key}>
          {i > 0 && ", "}
          <span className={tone}>
            {counts![key]} {word}
          </span>
        </span>
      ))}
    </span>
  );
}
