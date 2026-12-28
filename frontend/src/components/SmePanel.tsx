// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Check, ThumbsDown, Trash2, UserCheck, X } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import { del, get, post } from "../lib/api";
import { useCanEdit } from "../lib/auth";
import { useFeature } from "../lib/features";
import { fmtRelative, rootCauseTitle } from "../lib/format";
import type { components } from "../lib/api.gen";
import type { LoopData, SmeNote } from "../lib/types";
import { AdminButton, AdminIconButton, AdminOnly } from "./Access";
import { Button, ErrorNote, Pill, Textarea, cx } from "./ui";

const LOOP_PLACE: Record<string, { label: string; tone: "accent" | "amber" | "green" | "red" }> = {
  flagged: { label: "Flagged", tone: "accent" },
  rca: { label: "Not analyzed yet", tone: "accent" },
  replay: { label: "Fix in testing", tone: "amber" },
  released: { label: "Ready to release", tone: "amber" },
  confirmed: { label: "Checking live", tone: "green" },
  closed: { label: "Closed", tone: "green" },
  escalated: { label: "Needs a person", tone: "red" },
};

/** Where a note's conversation sits in the loop, as a small label in the same tones as the loop's stage chips. */
export function NotePlace({ note }: { note: SmeNote }) {
  const loopOn = useFeature("loop");
  if (!loopOn || !note.position) return null;
  if (note.position === "escalated") return <Pill tone="red">{LOOP_PLACE.escalated.label}</Pill>;
  const step = note.progress?.find((s) => s.key === note.position);
  if (note.issue && step?.status === "failed") return <Pill tone="red">{note.position === "confirmed" ? "Came back live" : "Fix failed"}</Pill>;
  // the "replay" milestone is next also before any fix exists ("No fix drafted yet"): only a draft is "in testing"
  const noFix = note.position === "replay" && (step?.status === "pending" || step?.status === "blocked");
  const place = !note.issue ? LOOP_PLACE.rca : noFix ? { label: "Waiting for a fix", tone: "accent" as const } : LOOP_PLACE[note.position];
  if (!place) return null;
  return (
    <Pill tone={place.tone} dot={note.position === "confirmed"} pulse={note.position === "confirmed"}>
      {place.label}
    </Pill>
  );
}

/** Start Find issues for one conversation and wait for it: it runs on the server in the background, so the
 * loop's job is polled until it has ended (and the conversation is no longer queued on it). Throws the job's error. */
async function findRootCause(agentId: number, callId: number): Promise<void> {
  let data = await post<LoopData>(`/agents/${agentId}/loop/diagnose`, { call_ids: [callId] });
  const deadline = Date.now() + 20 * 60_000;
  let wait = 2000;
  for (;;) {
    const job = data.jobs?.diagnose;
    if (!job || (job.status !== "running" && !job.queued?.includes(callId))) {
      if (job?.status === "failed") throw new Error(job.error || "Find issues failed");
      return;
    }
    if (Date.now() > deadline) throw new Error("It is still running on the server. Look at the agent's Issues tab later.");
    await new Promise((r) => window.setTimeout(r, wait));
    try {
      data = await get<LoopData>(`/agents/${agentId}/loop`);
      wait = 2000;
    } catch {
      wait = Math.min(wait * 2, 30_000); // the server did not answer: ask again, less often
    }
  }
}

/** What Find the root cause costs, said where it is offered: one diagnosis call for the conversation, and one
 * more to group what it finds with the agent's open root causes. A new root cause may set off the automatic chain. */
const ANALYZE_COST = "runs root-cause analysis, about 1–2 model calls";
const ANALYZE_CHAIN = "If it finds a new root cause, the loop may go on by itself to draft a fix and replay it, which takes more model calls. Release stays yours.";

/** Finds the root cause for one note's conversation. Saving a note never starts it: a person presses this,
 * told first what it runs. */
function AnalyzeNote({ note }: { note: SmeNote }) {
  const qc = useQueryClient();
  const run = useMutation({
    mutationFn: () => findRootCause(note.agent_id as number, note.call_log_id),
    onSettled: () => {
      for (const key of [["sme"], ["loop"], ["calls", note.call_log_id, "sme"]]) qc.invalidateQueries({ queryKey: key });
    },
  });
  return (
    <>
      <button type="button" onClick={() => run.mutate()} disabled={run.isPending} title={ANALYZE_CHAIN} className="font-medium text-link hover:underline disabled:text-zinc-400 disabled:no-underline">
        {run.isPending ? "Finding the root cause…" : `Find the root cause now (${ANALYZE_COST})`}
      </button>
      {!run.isPending && <span className="mt-0.5 block text-[11.5px] text-zinc-400">{ANALYZE_CHAIN}</span>}
      {run.isError && <span className="ml-1.5 text-red-700">It did not finish: {(run.error as Error).message}</span>}
    </>
  );
}

/** One plain line on what happens to the note next, with the link that does it. */
export function NoteNext({ note, className }: { note: SmeNote; className?: string }) {
  const loopOn = useFeature("loop");
  if (!loopOn) return null; // without the fix loop a note only teaches the judge (Expert review → memories)
  if (!note.progress) {
    return <p className={cx("text-[12px] leading-snug text-zinc-500", className)}>This conversation has no agent, so its note cannot go round the loop.</p>;
  }
  const loopLink = (
    <Link to={`/loop?q=${encodeURIComponent(note.external_id)}`} className="shrink-0 font-medium text-link hover:underline">
      Follow in Loop
    </Link>
  );
  if (!note.issue) {
    return (
      <p className={cx("text-[12px] leading-snug text-zinc-500", className)}>
        No root cause has been found for this note yet.{" "}
        <AdminOnly>
          <AnalyzeNote note={note} />
        </AdminOnly>
      </p>
    );
  }
  if (note.position === "escalated") {
    return (
      <p className={cx("text-[12px] leading-snug text-zinc-500", className)}>
        <span className="text-zinc-700">A person needs to look at this.</span>{" "}
        <Link to={`/agents/${note.agent_id}`} className="shrink-0 font-medium text-link hover:underline">
          Open the agent page.
        </Link>
      </p>
    );
  }
  const closed = note.position === "closed";
  const step = note.progress.find((s) => s.key === (closed ? "confirmed" : note.position));
  // a person resolved its issue: closed without a fix being tested, released or confirmed in production
  const resolved = closed && note.issue?.status === "resolved";
  const text = resolved
    ? `${step?.detail || "Resolved by a person"}.`
    : closed ? `Closed: confirmed in production${step?.detail ? `. ${step.detail}` : ""}.` : step?.detail ? `${step.detail}.` : "";
  return (
    <p className={cx("text-[12px] leading-snug text-zinc-500", className)}>
      <span className="text-zinc-700">{text}</span> {loopLink}
    </p>
  );
}

const STEP_DONE = new Set(["complete", "passed"]);
const STEP_WORD: Record<string, string> = { complete: "Done", passed: "Passed", failed: "Failed", in_progress: "In progress", pending: "Next", blocked: "Waiting", skipped: "Not applicable" };

/** The note's five loop milestones as a compact rail: green done, red failed, amber under way, ringed next, grey waiting. */
function LoopRail({ steps }: { steps: NonNullable<SmeNote["progress"]> }) {
  return (
    <ol className="mt-2.5 grid" style={{ gridTemplateColumns: `repeat(${steps.length}, minmax(0, 1fr))` }} aria-label={steps.map((s) => `${s.label}: ${STEP_WORD[s.status] ?? s.status}`).join(", ")}>
      {steps.map((s, i) => {
        const done = STEP_DONE.has(s.status);
        const joinedLeft = i > 0 && STEP_DONE.has(steps[i - 1].status) && done;
        const joinedRight = i < steps.length - 1 && done && STEP_DONE.has(steps[i + 1].status);
        return (
          <li key={s.key} className="relative flex min-w-0 flex-col items-center" title={`${s.label} · ${STEP_WORD[s.status] ?? s.status}${s.detail ? ` · ${s.detail}` : ""}`}>
            {i > 0 && <span className={cx("absolute left-0 right-1/2 top-[7px] h-0.5", joinedLeft ? "bg-emerald-500" : "bg-zinc-200")} />}
            {i < steps.length - 1 && <span className={cx("absolute left-1/2 right-0 top-[7px] h-0.5", joinedRight ? "bg-emerald-500" : "bg-zinc-200")} />}
            <span
              className={cx(
                "relative grid h-4 w-4 place-items-center rounded-full",
                done ? "bg-emerald-500 text-on" : s.status === "failed" ? "bg-red-500 text-on" : s.status === "in_progress" ? "dot-pulse bg-amber-400" : s.status === "pending" ? "bg-panel ring-2 ring-inset ring-accent-500" : "bg-zinc-200",
              )}
            >
              {done ? <Check className="h-2.5 w-2.5" strokeWidth={3.2} /> : s.status === "failed" ? <X className="h-2.5 w-2.5" strokeWidth={3.2} /> : null}
            </span>
            <span className={cx("mt-1 w-full truncate px-0.5 text-center text-[11px] leading-tight", done ? "text-zinc-600" : s.status === "failed" ? "text-red-700" : "text-zinc-400")}>{s.short || s.label}</span>
          </li>
        );
      })}
    </ol>
  );
}

/** Where a subject-matter expert says a conversation did not go well, and why. A note fails the conversation. */
export function SmePanel({ callId, onChanged, className, tz }: { callId: number; onChanged: () => void; className?: string; tz?: string }) {
  const qc = useQueryClient();
  const loopOn = useFeature("loop");
  const canEdit = useCanEdit();
  const key = ["calls", callId, "sme"];
  const notes = useQuery({ queryKey: key, queryFn: () => get<components["schemas"]["CallNotes"]>(`/calls/${callId}/sme`) });
  const [open, setOpen] = useState(false);
  const [reason, setReason] = useState("");

  const changed = () => {
    qc.invalidateQueries({ queryKey: key });
    qc.invalidateQueries({ queryKey: ["sme"] });
    qc.invalidateQueries({ queryKey: ["memories"] });
    qc.invalidateQueries({ queryKey: ["calls"], exact: false, refetchType: "inactive" });
    onChanged();
  };
  // saving a note only marks the conversation failed: finding its root cause is paid model work, so the note offers
  // it as its next step (NoteNext) and nothing runs until someone presses it
  const save = useMutation({
    mutationFn: () => post<components["schemas"]["NoteAdded"]>(`/calls/${callId}/sme`, { reason }),
    onSuccess: () => {
      setOpen(false);
      setReason("");
      changed();
      qc.invalidateQueries({ queryKey: ["loop"] });
    },
  });
  const remove = useMutation({ mutationFn: (id: number) => del(`/sme/${id}`), onSuccess: changed });

  const list = notes.data?.notes ?? [];
  const flagged = list.length > 0;
  return (
    <section className={cx("card overflow-hidden", className)}>
      <header className="flex items-start justify-between gap-3 px-4 py-3 max-sm:flex-col">
        <div className="flex min-w-0 items-start gap-2.5">
          <span className={cx("mt-px grid h-7 w-7 shrink-0 place-items-center rounded-lg", flagged ? "bg-red-50 text-red-600 ring-1 ring-inset ring-red-200" : "bg-zinc-100 text-zinc-500")}>
            <UserCheck className="h-3.5 w-3.5" />
          </span>
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-[16px] font-semibold tracking-[-0.02em] text-ink">Expert review</h2>
              {flagged && (
                <Pill size="sm" tone="red">
                  {list.length === 1 ? "1 note" : `${list.length} notes`}
                </Pill>
              )}
            </div>
            <p className="mt-px text-[12.5px] leading-snug text-zinc-500">
              {flagged ? "An expert marked this conversation as failed, whatever the metrics say." : canEdit ? "Did the metrics miss something? An expert's word overrules them." : "No expert has written a note on this conversation."}
            </p>
          </div>
        </div>
        {!open && (
          <AdminButton size="sm" icon={ThumbsDown} className="shrink-0" onClick={() => { save.reset(); setOpen(true); }}>
            {flagged ? "Add a reason" : "This did not go well"}
          </AdminButton>
        )}
      </header>

      {list.map((n) => (
        <div key={n.id} className="border-t border-line px-4 py-3">
          <div className="flex items-start gap-2">
            <div className="min-w-0 flex-1">
              <p className="whitespace-pre-wrap border-l-2 border-red-300 pl-3 text-[13px] leading-relaxed text-ink">{n.reason}</p>
              <div className="mt-1.5 pl-3.5 text-[12px] text-zinc-500">
                {n.author} · {fmtRelative(n.created_at, tz)}
              </div>
            </div>
            <AdminIconButton icon={Trash2} label="Remove this note" className="-mr-1.5 -mt-1 shrink-0" disabled={remove.isPending} onClick={() => remove.mutate(n.id)} />
          </div>
          {n.progress && loopOn && (
            <div className="mt-3 rounded-lg border border-line bg-zinc-50 px-3 py-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-[12px] font-medium text-zinc-600">In the loop</span>
                <NotePlace note={n} />
              </div>
              {n.issue && <p className="mt-1.5 text-[13px] font-medium leading-snug text-ink">{rootCauseTitle(n.issue.id, n.issue.title)}</p>}
              <LoopRail steps={n.progress} />
              <NoteNext note={n} className="mt-2.5" />
            </div>
          )}
        </div>
      ))}

      {canEdit && open && (
        <div className="space-y-2 border-t border-line px-4 py-3">
          <Textarea
            rows={3}
            autoFocus
            value={reason}
            onChange={(e) => setReason(e.target.value)}
            placeholder="Why did it not go well? Say what the agent did and what it should have done."
          />
          <p className="text-[12px] leading-snug text-zinc-500">Saving marks this conversation as failed. It does not start any analysis: finding the root cause is offered next, and runs only when you press it.</p>
          <ErrorNote error={save.error} />
          <div className="flex flex-wrap items-center gap-2">
            <Button size="sm" variant="primary" busy={save.isPending} disabled={!reason.trim()} onClick={() => save.mutate()}>
              Save and mark as failed
            </Button>
            <Button size="sm" variant="ghost" onClick={() => setOpen(false)}>
              Cancel
            </Button>
          </div>
        </div>
      )}
      {!open && <ErrorNote error={notes.error ?? remove.error} className="mx-4 mb-3" />}

      {flagged && !open && (
        <div className="border-t border-line bg-zinc-50 px-4 py-2 text-[12px] leading-snug text-zinc-500">
          These reasons feed the agent's memory.{" "}
          <Link to="/sme" className="font-medium text-link hover:underline">
            Open Expert review
          </Link>
        </div>
      )}
    </section>
  );
}
