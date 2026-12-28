// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Check, ChevronDown, ChevronLeft, ChevronUp, Copy, RefreshCw, Trash2, Upload, X } from "lucide-react";
import { type ReactNode, useCallback, useMemo, useRef, useState } from "react";
import { Link, useLocation, useNavigate, useParams } from "react-router-dom";
import { CallAgentPicker } from "../components/CallAgentPicker";
import { CallTimeline, type FailureMark } from "../components/CallTimeline";
import { CheckList } from "../components/test-suites/CheckList";
import { RecordingPlayer, recordingUrl, usePlayer } from "../components/RecordingPlayer";
import { NO_TRANSCRIPT_TO_SCORE, type ScoreContext, ScoresPanel } from "../components/ScoresPanel";
import { SmePanel } from "../components/SmePanel";
import { type TestCall, TestResultPanel, TestVerdict, useTestCall } from "../components/test-suites/callTest";
import { TraceView } from "../components/TraceView";
import { Transcript } from "../components/Transcript";
import { Button, Card, CodeBlock, ConfirmButton, ErrorNote, IconButton, NotFoundState, Notice, Page, Pill, QueryState, Skeleton, StatusPill, Tabs, VerdictPill, isNotFound, parseRouteId, cx, unscoredText, useCopy, useDocumentTitle } from "../components/ui";
import { del, get, post, upload } from "../lib/api";
import { useCanEdit } from "../lib/auth";
import { activeIndex, evidenceTurns, isTimed, lastTime, quoteMarks, replyTimes, resultState, startOf, turnNumbers } from "../lib/callTurns";
import { useDefaultTimezone, useFeatureCheck } from "../lib/features";
import { fmtDateTime, fmtDuration, fmtReply, parseTimestamp, plural, pretty, providerLabel, resultName } from "../lib/format";
import { pollWhile, useMe } from "../lib/hooks";
import type { CallDetail as CallT, JudgeErrorKind, Score } from "../lib/types";
import { type FromList, callIsScoring } from "./Calls";

type Tab = "transcript" | "trace" | "details";

/** What to do about an Incomplete call, from its errored results' kinds of failure: the most pressing kind
 * wins; unknown kinds keep the general advice. */
const ERROR_ADVICE: [JudgeErrorKind, string][] = [
  ["billing", "The judge's model provider turned the request down: the account behind its key is out of credit. Add credit there, or pick another key under Settings → Models, then score again."],
  ["auth", "The judge's key was refused or is missing. Fix or replace it under Settings → Credentials, then score again."],
  ["model", "The judge model was not found, or its key may not use it. Check the model under Settings → Models, then score again."],
  ["rate_limit", "The judge's provider was rate-limiting or overloaded. Wait a few minutes, then score again."],
  ["network", "The judge's provider could not be reached. Score again once it is reachable."],
  ["code", "A code metric failed or timed out. Check its code on the metric's page, then score again."],
];

/** The judge answered, and its answer was that it cannot decide (`UNDECIDABLE` in backend/app/services/scores.py). */
const UNDECIDABLE = ["judge_uncertain", "unverified_evidence", "budget_exceeded"];

function incompleteAdvice(errored: Score[], canEdit: boolean) {
  // the kind of failure is read from the explanation's words, which say nothing about the judge when the judge wrote them
  const broken = errored.filter((s) => !UNDECIDABLE.includes(String(s.details?.reason_code)));
  if (errored.length > 0 && broken.length === 0)
    return `The judge did not find enough in this conversation to decide. ${canEdit ? "Review it below or add an expert verdict." : "An admin can review it."}`;
  if (!canEdit) return "An admin can score it again.";
  if (errored.length > 0 && broken.every((s) => s.details?.reason_code === "context_too_long")) return "The conversation does not fit the judge model. Choose one with a larger context window under Settings → Models, then score again.";
  const kinds = new Set(broken.map((s) => s.error_kind));
  return ERROR_ADVICE.find(([kind]) => kinds.has(kind))?.[1] ?? "Score again once the judge is reachable.";
}

export default function CallDetail() {
  const id = parseRouteId(useParams().id);
  // back to the list as it was left: its filters and page come with the conversation when opened from it
  const from = useLocation().state as FromList | null;
  const back = from?.list ? `/calls?${from.list}` : "/calls";
  const call = useQuery({
    queryKey: ["calls", id],
    queryFn: () => get<CallT>(`/calls/${id}`),
    enabled: id !== null,
    refetchInterval: (q) => pollWhile(q, callIsScoring, 1500),
  });
  const test = useTestCall(call.data);
  // a test conversation goes back to its run, until the run turns out to be gone
  const up = test && !test.deleted ? { to: `/test-suites/runs/${test.runId}`, label: "Back to test run" } : { to: back, label: "Back to conversations" };
  const notFound = <NotFoundState what="Conversation" back={{ to: back, label: "Back to conversations" }} />;
  return (
    <Page width="wide">
      {id === null ? (
        notFound
      ) : (
        <>
          {/* outside the conversation, so stepping through the list keeps keyboard focus on the arrow pressed */}
          <div className="mb-2 flex min-h-8 items-center justify-between gap-3">
            {isNotFound(call.error) ? (
              <span />
            ) : (
              <Link to={up.to} data-testid="page-back" className="inline-flex items-center gap-0.5 rounded text-[12.5px] text-link hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-500">
                <ChevronLeft className="h-3.5 w-3.5" aria-hidden="true" />
                {up.label}
              </Link>
            )}
            <ListSteps id={id} from={from} />
          </div>
          <QueryState query={call} skeleton={<CallSkeleton />} notFound={notFound}>
            {(c) => <CallView key={c.id} call={c} test={test} back={back} refetch={call.refetch} />}
          </QueryState>
        </>
      )}
    </Page>
  );
}

/** Previous and next conversation, in the order of the list page this one was opened from. That page is a snapshot in
 * the router state, so there is nothing to step through on a direct link, and it ends where that page ended. */
function ListSteps({ id, from }: { id: number; from: FromList | null }) {
  const navigate = useNavigate();
  const ids = from?.ids ?? [];
  const at = ids.indexOf(id);
  if (at < 0 || ids.length < 2) return null;
  const go = (to: number) => navigate(`/calls/${to}`, { state: from });
  // aria-disabled, not disabled: a disabled button drops the keyboard focus that is on it when the list ends
  const step = (to: number | undefined) => ({
    className: cx("!h-8 !w-8 border border-zinc-300 bg-panel", to === undefined && "!cursor-default !text-zinc-500 hover:!bg-panel hover:!text-zinc-500"),
    "aria-disabled": to === undefined,
    onClick: () => to !== undefined && go(to),
  });
  return (
    <nav aria-label="Conversations in the list" className="flex items-center gap-1.5" data-testid="call-steps">
      <span className="mr-1 text-[12.5px] tabular-nums text-zinc-500" data-testid="call-position">
        {at + 1} of {ids.length}
        {(from?.total ?? 0) > ids.length && " on this page"}
      </span>
      <IconButton icon={ChevronUp} label="Previous conversation" data-testid="call-previous" {...step(ids[at - 1])} />
      <IconButton icon={ChevronDown} label="Next conversation" data-testid="call-next" {...step(ids[at + 1])} />
    </nav>
  );
}

/** Metric names inside the verdict banner. */
function MetricNames({ scores }: { scores: Score[] }) {
  return scores.map((s, i) => (
    <span key={s.id}>
      {i > 0 && ", "}
      <span className="font-medium" data-testid="call-verdict-metric" data-metric-id={s.metric_id ?? undefined}>
        {resultName(s.metric_name)}
      </span>
    </span>
  ));
}

/** The verdict beside the title. A plain pass or fail is one pill; what needs explaining follows it in words. */
function Verdict({ call, counting }: { call: CallT; counting: Score[] }) {
  const canEdit = useCanEdit();
  // an Observational metric that did not pass has its own section, and is never why the conversation passed or failed
  const deciding = counting.filter((s) => s.decides !== false);
  const decided = deciding.filter((s) => ["failed", "passed"].includes(resultState(s)));
  const failed = deciding.filter((s) => resultState(s) === "failed");
  const errored = deciding.filter((s) => resultState(s) === "error");
  // metrics that apply but have no result yet (e.g. just moved to another agent). Of a pass none decides, so they are named apart
  const notScored = call.unscored_metrics?.length ?? 0;
  const unscored = call.unscored ?? 0;
  const box = "flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1 text-[13px]";
  const big = "!h-[26px] !rounded-md !px-2.5 !text-[13px] !font-semibold";
  if (call.success === false && call.status !== "failed")
    return (
      <div data-testid="call-verdict-banner" data-verdict="failed" className={box}>
        <Pill tone="red" className={big} title={failed.map((s) => resultName(s.metric_name)).join(", ")}>
          <X className="h-3.5 w-3.5" strokeWidth={2.6} aria-hidden="true" />
          Failed{failed.length > 0 && ` ${failed.length} of ${decided.length}`}
        </Pill>
        {/* the names are the cards under What failed; here for screen readers */}
        {failed.length > 0 && (
          <span className="sr-only">
            on <MetricNames scores={failed} />
          </span>
        )}
        {unscored > 0 && <span className="font-medium text-amber-800">{unscoredText(unscored)}</span>}
        {notScored > 0 && <span className="font-medium text-amber-800">{notScored} not scored yet</span>}
      </div>
    );
  if (call.success === true && call.status !== "failed")
    return (
      <div data-testid="call-verdict-banner" data-verdict="passed" data-partial={notScored > 0 ? "true" : undefined} className={box}>
        <Pill tone="green" className={big} title="No Deciding metric failed.">
          <Check className="h-3.5 w-3.5" strokeWidth={2.6} aria-hidden="true" />
          Passed {decided.length > 0 && `${decided.length} of ${decided.length}`}
        </Pill>
        {notScored > 0 && <span className="font-medium text-amber-800">{notScored} not scored yet</span>}
      </div>
    );
  if (call.success === null && unscored > 0 && call.status !== "failed")
    return (
      <div data-testid="call-verdict-banner" data-verdict="incomplete" className="contents">
        <Pill tone="amber" className={big}>
          Incomplete
        </Pill>
        <span className="min-w-0 basis-full text-[13px] leading-relaxed text-amber-900">
          {unscoredText(unscored)}
          {errored.length > 0 && (
            <>
              {": "}
              <MetricNames scores={errored} />
            </>
          )}
          . No Deciding metric failed, but this is not a pass. {incompleteAdvice(errored, canEdit)}
        </span>
      </div>
    );
  return (
    <div className={box} data-testid="call-verdict-banner" data-verdict="other">
      <VerdictPill testId="call-verdict-pill" success={call.success} status={call.status} pending={callIsScoring(call)} unscored={call.unscored} />
    </div>
  );
}

/** One fact of the line under the title. */
function Fact({ name, title, children }: { name: string; title?: string; children: ReactNode }) {
  return (
    <>
      {" · "}
      <span data-testid="call-stat" data-stat={name} title={title}>
        {children}
      </span>
    </>
  );
}

function CopyId({ id }: { id: string }) {
  const { copied, copy, manual } = useCopy();
  return (
    <>
      <IconButton icon={copied ? Check : Copy} label={copied ? "Copied" : "Copy conversation id"} data-testid="call-copy-id" className="!h-6 !w-6 shrink-0 align-middle" onClick={(e) => copy(id, e.currentTarget)} />
      {manual}
    </>
  );
}

function CallView({ call, test, back, refetch }: { call: CallT; test: TestCall | null; back: string; refetch: () => unknown }) {
  const qc = useQueryClient();
  const navigate = useNavigate();
  const canEdit = useCanEdit();
  const [tab, setTab] = useState<Tab>("transcript");
  const on = useFeatureCheck();
  const me = useMe();
  const defaultTz = useDefaultTimezone(); // until the project's own zone arrives (older servers send none)
  const tz = me.data?.project.timezone || defaultTz;
  // the marked result and turn; a new object scrolls the transcript again, even to the same turn
  const [selected, setSelected] = useState<{ scoreId: number | null; turn: number } | null>(null);
  const player = usePlayer();
  const contentRef = useRef<HTMLDivElement | null>(null);
  const hasAudio = call.has_recording ?? !!call.recording_url;
  // why there is no player: the platform said it has no audio (metadata.audio_error), or the stored file is gone
  const audioError = typeof call.metadata?.audio_error === "string" ? call.metadata.audio_error.trim().replace(/\.+$/, "") : "";
  const noAudioReason = hasAudio ? "" : call.recording_missing ? "the stored recording file is missing" : audioError;
  const recordingSrc = recordingUrl(hasAudio ? `/calls/${call.id}/recording` : null);
  const fileRef = useRef<HTMLInputElement | null>(null);
  const attach = useMutation({
    mutationFn: (file: File) => upload<CallT>(`/calls/${call.id}/recording`, { file }),
    onSuccess: (c) => qc.setQueryData(["calls", call.id], c),
  });

  const rescore = useMutation({
    mutationFn: () => post<CallT>(`/calls/${call.id}/evaluate`, {}),
    onSuccess: (c) => {
      qc.setQueryData(["calls", call.id], c);
      qc.invalidateQueries({ queryKey: ["calls"], exact: false, refetchType: "inactive" });
      qc.invalidateQueries({ queryKey: ["metrics"] });
    },
  });
  const remove = useMutation({
    mutationFn: () => del(`/calls/${call.id}`),
    onSuccess: () => {
      qc.removeQueries({ queryKey: ["calls", call.id] });
      qc.invalidateQueries({ queryKey: ["calls"] });
      qc.invalidateQueries({ queryKey: ["overview"] });
      navigate(back);
    },
  });

  const { transcript, duration_s: duration } = call;
  const lat = call.latency ?? {};
  const turns = transcript.filter((t) => t.role === "agent" || t.role === "caller");
  // Chat conversations arrive without timing: say so instead of showing zeros.
  const timedTurns = useMemo(() => isTimed(transcript), [transcript]);
  const timed = duration > 0 || timedTurns;
  const hasLatency = lat.avg_ms !== undefined && lat.avg_ms !== null;
  const slowest = lat.max_ms ?? (Array.isArray(lat.turn_ms) && lat.turn_ms.length > 0 ? Math.max(...lat.turn_ms) : null);
  const replies = useMemo(() => replyTimes(transcript, call.latency ?? {}), [transcript, call.latency]);
  // a recording without a transcript (e.g. transcription found no speech) is not a chat: its length comes from
  // the player's metadata, which loads with the page (preload="metadata")
  const noTranscript = hasAudio && turns.length === 0;
  const recordingDuration = hasAudio && player.duration > 0 ? player.duration : 0;
  const untimedWhy = noTranscript ? "no transcript" : "chat, no timing";
  // where it failed: a call with no transcript failed before scoring (transcription errors start "Transcription")
  const failedIn = call.error && (/^Transcription/.test(call.error) || noTranscript) ? "Transcription failed" : "Scoring this conversation failed";
  const hasTrace = on("traces") && (call.span_count ?? 0) > 0;
  // the heading is the title the API wrote (a summary, the intent, the first thing the customer said, else the time); an
  // older answer without one reads the intent, else the id
  const intent = call.title?.trim() || (typeof call.metadata?.intent === "string" ? call.metadata.intent.trim() : "");
  const shownId = call.external_id || `call ${call.id}`;
  useDocumentTitle(intent || call.external_id || `Call ${call.id}`);
  const hasContext = Object.keys(call.metadata ?? {}).length > 0 || Object.keys(call.dynamic_variables ?? {}).length > 0;
  // only results that count in the verdict: a switched-off metric's old result is kept but is no failure
  const counting = useMemo(() => (call.scores ?? []).filter((s) => s.counts !== false), [call.scores]);

  // the quotes of failed metrics, in the turns that say them; a quote said nowhere marks nothing
  const marks = useMemo(() => quoteMarks(transcript, counting), [transcript, counting]);
  // red ones, on the audio bar too: what an agent said on a failed result
  const failures = useMemo<FailureMark[]>(() => [...marks].flatMap(([turn, list]) => [...new Map(list.filter((m) => m.state === "failed").map((m) => [m.scoreId, m])).values()].map((m) => ({ scoreId: m.scoreId, name: m.name, turn }))), [marks]);
  const numbers = useMemo(() => turnNumbers(transcript), [transcript]);

  const { seek, playing } = player;
  const mark = useCallback(
    (scoreId: number | null, turn: number, seconds: number | null) => {
      setSelected({ scoreId, turn });
      if (turn >= 0) setTab("transcript");
      if (recordingSrc && seconds !== null) seek(seconds, playing);
    },
    [recordingSrc, seek, playing],
  );
  const startAt = useCallback((turn: number) => (timedTurns ? startOf(transcript[turn]) : null), [timedTurns, transcript]);
  const onFailure = useCallback((scoreId: number, turn: number) => mark(scoreId, turn, startAt(turn)), [mark, startAt]);
  const showTurn = useCallback((turn: number) => {
    setSelected({ scoreId: null, turn });
    setTab("transcript");
  }, []);
  const onSelect = useCallback(
    (score: Score, evidence?: number) => {
      const where = evidenceTurns(transcript, score);
      const i = evidence ?? where.findIndex((t) => t >= 0);
      const turn = where[i] ?? -1;
      mark(score.id, turn, (turn >= 0 ? startAt(turn) : null) ?? parseTimestamp(score.evidence?.[i]?.timestamp));
    },
    [transcript, mark, startAt],
  );
  const onShowTranscript = useCallback(() => contentRef.current?.scrollIntoView({ block: "start" }), []);
  const onChanged = useCallback(() => void refetch(), [refetch]);
  const ctx = useMemo<ScoreContext>(
    () => ({ target: { call_log_id: call.id }, entries: transcript, numbers, hasAudio, tz, selected, onSelect, onShowTranscript, onChanged }),
    [call.id, transcript, numbers, hasAudio, tz, selected, onSelect, onShowTranscript, onChanged],
  );
  const focus = useMemo(() => (selected && selected.turn >= 0 ? { index: selected.turn } : null), [selected]);
  const active = recordingSrc && timedTurns && (player.playing || player.time > 0) ? activeIndex(transcript, player.time) : -1;
  const timeline = { failures, selected, onFailure };

  return (
    <>
      <header className="mb-4 flex flex-wrap items-start justify-between gap-x-4 gap-y-3">
        <div className="min-w-0 flex-1 basis-[420px]">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
            <h1 data-testid="page-title" className="flex min-w-0 items-center gap-1 text-[26px] font-semibold leading-[1.25] tracking-[-0.03em] text-ink">
              <span
                className={cx("min-w-0 break-words", !intent && "font-mono text-[18px] tracking-[-0.02em]")}
                data-testid="call-title"
                data-call-id={call.id}
                data-external-id={call.external_id || undefined}
                data-status={call.status}
                title={call.title_source === "intent" ? "The intent sent with this conversation (metadata.intent)" : undefined}
              >
                {intent || shownId}
              </span>
              {!intent && <CopyId id={call.external_id || String(call.id)} />}
            </h1>
            {/* a failed call's "Processing error" is already the verdict: shown once (QA-CALL-4) */}
            {/* only while it waits or is in progress: a call stored without scoring reads "Not scored" in the verdict */}
            {callIsScoring(call) && <StatusPill status={call.status} testId="call-status-pill" />}
            {/* a test conversation is judged by its test result: the metrics alone could read as passed when it failed */}
            {test ? <TestVerdict test={test} /> : call.environment !== "test" && <Verdict call={call} counting={counting} />}
          </div>
          <div className="mt-1.5 text-[13px] leading-relaxed text-zinc-600" data-testid="call-stats">
            <CallAgentPicker call={call} />
            {" · "}
            {call.call_started_at ? `started ${fmtDateTime(call.call_started_at, tz)}` : `received ${fmtDateTime(call.created_at, tz)}`}
            <Fact name="Duration">
              {timed || recordingDuration ? (
                <>
                  {fmtDuration(duration > 0 ? duration : recordingDuration || lastTime(transcript))} long{duration > 0 || !recordingDuration ? "" : " (from the recording)"}
                </>
              ) : (
                `duration not applicable (${untimedWhy})`
              )}
            </Fact>
            <Fact name="Turns">{plural(turns.length, "turn")}</Fact>
            <Fact name="Latency avg / p95" title={hasLatency && lat.source === "vapi" ? "As Vapi measured them. It does not say which turn each one belongs to, so turns show none." : undefined}>
              {hasLatency
                ? `replies average ${fmtReply(Number(lat.avg_ms))}${lat.p95_ms != null ? `, p95 ${fmtReply(lat.p95_ms)}` : ""}${slowest !== null ? `, slowest ${fmtReply(slowest)}` : ""}`
                : `reply times not applicable (${timed ? "no turn timing sent" : untimedWhy})`}
            </Fact>
            {call.customer_number ? ` · ${call.customer_number}` : ""}
            {call.ended_reason && (
              <Fact name="Ended">
                ended: <span className="break-words text-[12px]">{call.ended_reason}</span>
              </Fact>
            )}
            {intent && (
              <>
                {" · "}
                <span className="break-words font-mono text-[12px]" data-testid="call-id">
                  {shownId}
                </span>
                <CopyId id={call.external_id || String(call.id)} />
              </>
            )}
            <span className="ml-2 inline-flex max-w-full flex-wrap gap-1.5 align-middle">
              <Pill tone="grey" testId="call-source" attrs={{ "data-source": call.source }}>
                {providerLabel(call.source)}
              </Pill>
              {call.environment === "uat" && <Pill tone="blue" testId="call-environment" attrs={{ "data-environment": "uat" }}>UAT · not counted in production</Pill>}
              {call.environment === "test" && <Pill tone="grey" testId="call-environment" attrs={{ "data-environment": "test" }}>Test suite</Pill>}
              {call.metadata?.simulated === true && call.environment !== "uat" && (
                <Pill tone="grey" testId="call-simulated" className="!h-auto min-h-[22px] !shrink !whitespace-normal py-1">
                  {call.metadata.check === true ? "Simulated check: replayed on the released prompt · not counted in production" : call.metadata.purpose === "confirm" ? "Production check call · not counted in production" : "Test call"}
                </Pill>
              )}
            </span>
          </div>
        </div>
        {canEdit && (
          <div className="flex flex-wrap items-center gap-2">
            <Button
              icon={RefreshCw}
              data-testid="call-score-again"
              busy={rescore.isPending}
              disabled={turns.length === 0}
              title={turns.length === 0 ? NO_TRANSCRIPT_TO_SCORE : undefined}
              onClick={() => rescore.mutate()}
            >
              {rescore.isPending ? "Scoring" : "Score again"}
            </Button>
            {!hasAudio && (
              <Button icon={Upload} data-testid="call-attach-recording" busy={attach.isPending} onClick={() => fileRef.current?.click()}>
                Attach recording
              </Button>
            )}
            <input
              ref={fileRef}
              type="file"
              data-testid="call-attach-recording-input"
              accept="audio/*,.wav,.mp3,.ogg,.flac,.m4a,.webm"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) attach.mutate(f);
                e.target.value = "";
              }}
            />
            <ConfirmButton icon={Trash2} testId="call-delete" busy={remove.isPending} onConfirm={() => remove.mutate()}>
              Delete
            </ConfirmButton>
          </div>
        )}
      </header>
      <ErrorNote error={rescore.error ?? remove.error ?? attach.error} className="mb-3" />
      {call.error && (
        <Notice tone="amber" className="mb-3" testId="call-error">
          <div className="font-medium">{failedIn}</div>
          <div className="mt-0.5 whitespace-pre-wrap break-words text-[12px]">{call.error}</div>
        </Notice>
      )}
      {/* a re-send changed the transcript (or what metrics read) and was not scored: the results below are from before */}
      {call.metadata?.scores_stale === true && call.status !== "evaluating" && (
        <Notice tone="amber" className="mb-3" testId="call-scores-stale">
          Scored on an earlier version of this transcript.{canEdit && " Score again to update."}
        </Notice>
      )}
      {noAudioReason && (
        <p className="mb-3 rounded-lg border border-line bg-zinc-50 px-3 py-2 text-[12.5px] text-zinc-600" data-testid="call-no-recording">
          <span className="font-medium text-ink">No recording:</span> <span className="break-words">{noAudioReason}</span>.{canEdit && " Use Attach recording to add the audio."}
        </p>
      )}

      {hasAudio ? (
        <Card pad={false} className="mb-3 px-3.5 py-2" testId="call-recording">
          <h2 className="sr-only">Recording</h2>
          <div data-testid="audio-bar">
            <RecordingPlayer
              {...timeline}
              onTurn={showTurn}
              player={player}
              src={recordingSrc}
              transcript={transcript}
              fallbackDuration={duration}
              downloadName={`conversation-${call.id}`}
              agentChannel={call.metadata?.agent_channel === "left" ? "left" : call.metadata?.agent_channel === "right" ? "right" : undefined}
              agentChannelSource={typeof call.metadata?.agent_channel_source === "string" ? call.metadata.agent_channel_source : undefined}
            />
          </div>
        </Card>
      ) : (
        timedTurns && (
          <Card className="mb-4" testId="call-timeline-card">
            <h2 className="sr-only">Timeline</h2>
            <CallTimeline {...timeline} onTurn={showTurn} entries={transcript} total={Math.max(duration, lastTime(transcript), 1)} />
          </Card>
        )
      )}

      {/* the transcript on the left and what failed on the right when the page itself has the room (the sidebar takes some); else the results come first */}
      <div className="@container">
        <div className="flex flex-col gap-4 @min-[860px]:flex-row @min-[860px]:items-start">
          {/* stays in view beside a long list of results */}
          <div ref={contentRef} className="order-2 min-w-0 scroll-mt-2 @min-[860px]:sticky @min-[860px]:top-2 @min-[860px]:order-none @min-[860px]:flex-1">
            <Card pad={false} testId="call-content">
              <div className="border-b border-line px-3.5 py-2.5">
                <Tabs
                  className="scroll-thin max-sm:overflow-x-auto max-sm:overflow-y-hidden"
                  testId="call-tabs"
                  value={tab}
                  onChange={setTab}
                  tabs={[
                    { id: "transcript", label: "Transcript" },
                    ...(hasTrace ? [{ id: "trace" as const, label: <span className="whitespace-nowrap">Trace ({call.span_count})</span> }] : []),
                    { id: "details", label: "Details" },
                  ]}
                />
              </div>
              {tab === "transcript" && (
                <Transcript
                  className="max-h-[70vh] @min-[860px]:max-h-[max(340px,var(--room))]"
                  entries={transcript}
                  active={active}
                  playing={player.playing}
                  onPlayFrom={recordingSrc ? seek : undefined}
                  emptyText="This conversation has no transcript."
                  marks={marks}
                  onFlag={onFailure}
                  focus={focus}
                  replies={replies}
                />
              )}
              {tab === "trace" && hasTrace && <TraceView callId={call.id} />}
              {tab === "details" && (
                <div className="space-y-3 p-3.5">
                  {!hasContext && <p className="text-[13px] text-zinc-500">No metadata or dynamic variables were sent with this conversation.</p>}
                  <div>
                    <div className="kicker mb-1">Metadata</div>
                    <CodeBlock testId="call-metadata">{pretty(call.metadata ?? {})}</CodeBlock>
                  </div>
                  <div>
                    <div className="kicker mb-1">Dynamic variables</div>
                    <CodeBlock testId="call-dynamic-variables">{pretty(call.dynamic_variables ?? {})}</CodeBlock>
                  </div>
                </div>
              )}
            </Card>
          </div>
          <div className="order-1 min-w-0 space-y-4 @min-[860px]:order-none @min-[860px]:w-[38%] @min-[860px]:max-w-[520px] @min-[860px]:shrink-0">
            {test && <TestResultPanel test={test} />}
            {/* a test is scored by its case's metrics only: without any, "no metric has scored this" says nothing */}
            {(call.environment !== "test" || (call.scores?.length ?? 0) > 0) && <ScoresPanel scores={call.scores ?? []} ctx={ctx} pending={callIsScoring(call)} noTranscript={turns.length === 0} />}
            {!test && (call.audio_delivery?.length ?? 0) > 0 && (
              <Card testId="call-audio-delivery">
                <div className="flex flex-wrap items-center gap-2">
                  <h2 className="text-[14px] font-semibold text-ink">Audio delivery</h2>
                  <Pill tone="grey">Observational</Pill>
                  <span className="text-[12px] text-zinc-500">Does not affect pass/fail</span>
                </div>
                <CheckList checks={call.audio_delivery} titled={false} />
              </Card>
            )}
            {on("review") && <SmePanel callId={call.id} onChanged={onChanged} tz={tz} />}
          </div>
        </div>
      </div>
    </>
  );
}

function CallSkeleton() {
  return (
    <div role="status" aria-label="Loading">
      <Skeleton className="h-6 w-80 max-w-full" />
      <Skeleton className="mt-3 h-3 w-64 max-w-full" />
      <div className="card mt-6 h-[150px]" />
      <div className="mt-4 grid grid-cols-1 gap-4 xl:grid-cols-12">
        <div className="card h-[260px] xl:col-span-5" />
        <div className="card h-[420px] xl:col-span-7" />
      </div>
    </div>
  );
}
