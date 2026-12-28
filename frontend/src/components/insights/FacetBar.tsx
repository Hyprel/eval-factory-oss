// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { Plus, Trash2 } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import { useCanEdit } from "../../lib/auth";
import { plural } from "../../lib/format";
import type { InsightFacet, InsightsOverview } from "../../lib/insightsTypes";
import { Button, ErrorNote, Field, Input, Modal, Notice, Select, Textarea, cx } from "../ui";
import { AdminButton, AdminConfirmButton, AdminToggle } from "../Access";

const STARTERS = [
  { name: "Why it went wrong", instruction: "What went wrong in this conversation from the caller's point of view? Leave it empty if nothing went wrong." },
  { name: "Product or service", instruction: "Which product or service was this conversation about?" },
  { name: "How it ended", instruction: "How did the conversation end for the caller: sorted out, handed to a person, refused, given up on, or something else?" },
  { name: "How the caller felt", instruction: "How did the caller feel by the end of the conversation?" },
];
const READ_SIZES = [25, 50, 100, 250, 500];

/** The form for a new custom question. Adding one reads nothing: the user then chooses how many conversations to read. */
export function AddFacetModal({ open, onClose, onAdd, busy, error, judge }: { open: boolean; onClose: () => void; onAdd: (name: string, instruction: string) => void; busy: boolean; error: unknown; judge: InsightsOverview["judge"] }) {
  const [name, setName] = useState("");
  const [instruction, setInstruction] = useState("");
  return (
    <Modal
      open={open}
      onClose={onClose}
      title="Add a question"
      subtitle="A question is asked of every conversation. Each answer is a short phrase, and the answers are grouped by meaning."
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            Cancel
          </Button>
          <Button variant="primary" busy={busy} disabled={!name.trim() || !instruction.trim()} onClick={() => onAdd(name, instruction)}>
            Add question
          </Button>
        </>
      }
    >
      <div className="space-y-3.5">
        <div>
          <div className="mb-1.5 text-[12px] font-medium text-zinc-700">Start from an example</div>
          <div className="flex flex-wrap gap-1.5">
            {STARTERS.map((s) => (
              <button
                key={s.name}
                type="button"
                onClick={() => {
                  setName(s.name);
                  setInstruction(s.instruction);
                }}
                className={cx("chip !h-6 transition-colors hover:border-zinc-300 hover:text-ink", name === s.name && "!border-accent-200 !bg-accent-50 !text-link")}
              >
                {s.name}
              </button>
            ))}
          </div>
        </div>
        <Field label="Name" required>
          <Input value={name} maxLength={120} onChange={(e) => setName(e.target.value)} placeholder="Why it went wrong" />
        </Field>
        <Field label="What to look for in each conversation" required hint="Write it as a question. The judge model answers it in one short phrase per conversation, or leaves it empty when it does not apply.">
          <Textarea rows={3} value={instruction} maxLength={1200} onChange={(e) => setInstruction(e.target.value)} placeholder="What went wrong in this conversation from the caller's point of view?" />
        </Field>
        {judge.ok ? (
          <Notice>
            Nothing is read when you add a question. You then choose how many conversations to read; each one is one request to <span className="text-[11.5px]">{judge.using}</span>.
          </Notice>
        ) : (
          <Notice tone="amber">
            A custom question is read by the judge model, and this project has no LLM key yet. Add one under{" "}
            <Link to="/settings/credentials" className="underline">
              Settings → Credentials
            </Link>
            .
          </Notice>
        )}
        <ErrorNote error={error} />
      </div>
    </Modal>
  );
}

function Progress({ facet }: { facet: InsightFacet }) {
  const job = facet.job;
  if (!job || job.status !== "running") return null;
  const share = job.total ? Math.min(1, job.done / job.total) : null;
  return (
    <div className="min-w-[240px] flex-1">
      <div className="flex items-baseline justify-between gap-3 text-[12.5px]">
        <span className="font-medium text-ink">{job.stage || "Starting"}…</span>
        <span className="tabular-nums text-zinc-500">
          {job.total > 0 && job.stage.startsWith("Reading") ? `${job.done.toLocaleString()} of ${job.total.toLocaleString()}` : ""}
          {job.requests > 0 ? ` · ${plural(job.requests, "judge-model request")}` : ""}
        </span>
      </div>
      <div className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-zinc-100">
        {share !== null && job.stage.startsWith("Reading") ? (
          <div className="h-full rounded-full bg-accent-500 transition-[width] duration-300" style={{ width: `${Math.max(3, share * 100)}%` }} />
        ) : (
          <div className="bar-slide h-full w-1/3 rounded-full bg-accent-500" />
        )}
      </div>
    </div>
  );
}

/** The question picker (the main switch of the page) and, under it, what the picked question has read and what it can do next. */
export function FacetBar({
  overview,
  facet,
  onPick,
  onAddClick,
  onRead,
  onDelete,
  onAuto,
  busy,
  error,
}: {
  overview: InsightsOverview;
  facet: InsightFacet;
  onPick: (key: string) => void;
  onAddClick: () => void;
  onRead: (limit: number | null) => void;
  onDelete: () => void;
  onAuto: (on: boolean) => void;
  busy: boolean;
  error: unknown;
}) {
  const canEdit = useCanEdit();
  const [size, setSize] = useState(50);
  const running = facet.job?.status === "running";
  const custom = facet.kind === "custom";
  const next = Math.min(size, facet.pending);
  return (
    <div className="card mb-4">
      <div className="flex flex-wrap items-center gap-1.5 border-b border-line px-3 py-2.5">
        <span className="kicker mr-1.5">Group by</span>
        {overview.facets.map((f) => (
          <button
            key={f.id}
            type="button"
            onClick={() => onPick(f.key)}
            title={f.instruction}
            className={cx(
              "inline-flex h-8 items-center gap-2 rounded-lg border px-3 text-[13px] font-medium transition-colors",
              f.id === facet.id ? "border-accent-200 bg-accent-50 text-link" : "border-zinc-200 bg-panel text-zinc-700 hover:bg-zinc-50 hover:text-ink",
            )}
          >
            {f.name}
            <span className={cx("text-[11.5px] font-normal tabular-nums", f.id === facet.id ? "text-link" : "text-zinc-400")}>{f.answered.toLocaleString()}</span>
            {f.job?.status === "running" && <span className="dot-pulse h-1.5 w-1.5 rounded-full bg-sky-500" />}
          </button>
        ))}
        <AdminButton variant="ghost" icon={Plus} onClick={onAddClick}>
          Add question
        </AdminButton>
      </div>

      <div className="flex flex-wrap items-center gap-x-5 gap-y-3 px-3.5 py-3">
        <div className="min-w-[260px] flex-1">
          <p className="text-[13px] leading-snug text-ink">{custom ? facet.instruction : "What each caller asked for, in their own words."}</p>
          <p className="mt-0.5 text-[12px] leading-snug text-zinc-500">
            {custom ? (
              <>
                Read {facet.read.toLocaleString()} of {plural(overview.conversations, "conversation")}
                {facet.read > facet.answered ? `; ${facet.read - facet.answered} had no answer` : ""}. The judge model answers in a short phrase, which is then grouped by meaning on this machine.
              </>
            ) : (
              <>Taken from the caller's first turns and grouped by meaning on this machine. To name the groups, a few sample requests from each group are sent to your judge model. Each new conversation joins a group as it is scored.</>
            )}
          </p>
        </div>

        {running ? (
          <Progress facet={facet} />
        ) : custom ? (
          <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
            {canEdit && facet.pending > 0 && overview.judge.ok && (
              <div className="flex items-center gap-1.5" title={`One request to ${overview.judge.using} per conversation, newest conversations first`}>
                <Select className="!h-8 !w-auto !py-0 !text-[12.5px]" value={size} onChange={(e) => setSize(Number(e.target.value))} aria-label="How many conversations to read">
                  {READ_SIZES.filter((n) => n <= overview.max_read).map((n) => (
                    <option key={n} value={n}>
                      {n}
                    </option>
                  ))}
                </Select>
                <Button variant="primary" busy={busy} onClick={() => onRead(next)}>
                  Read {next === facet.pending ? `the last ${next}` : `the next ${next}`}
                </Button>
                <span className="text-[12px] text-zinc-500">
                  {plural(next, "judge-model request")} · {(facet.pending - next).toLocaleString()} left after
                </span>
              </div>
            )}
            <AdminToggle checked={facet.auto} onChange={onAuto} label="Read new conversations as they arrive" hint="One judge-model request for each." />
            <AdminConfirmButton size="sm" variant="ghost" icon={Trash2} onConfirm={onDelete} confirmLabel="Delete this question and its answers?">
              Delete
            </AdminConfirmButton>
          </div>
        ) : facet.pending > 0 && facet.map ? (
          <div className="flex items-center gap-2">
            <span className="text-[12.5px] text-zinc-600">{plural(facet.pending, "conversation")} not grouped yet</span>
            <AdminButton busy={busy} onClick={() => onRead(null)}>
              Add {facet.pending === 1 ? "it" : "them"}
            </AdminButton>
          </div>
        ) : null}
      </div>

      {(error || facet.job?.status === "failed" || facet.job?.note || (custom && !overview.judge.ok) || overview.embedder.error) && (
        <div className="space-y-2 border-t border-line px-3.5 py-2.5">
          <ErrorNote error={error} />
          {facet.job?.status === "failed" && <ErrorNote error={facet.job.error || "The last run stopped with an error."} />}
          {facet.job?.status !== "running" && facet.job?.note && <Notice tone="amber">{facet.job.note}</Notice>}
          {overview.embedder.error && <Notice tone="amber">{overview.embedder.error}</Notice>}
          {custom && !overview.judge.ok && (
            <Notice tone="amber">
              This question is read by the judge model, and the project has no LLM key.{" "}
              {canEdit ? (
                <>
                  Add one under{" "}
                  <Link to="/settings/credentials" className="underline">
                    Settings → Credentials
                  </Link>
                  .
                </>
              ) : (
                "An admin can add one."
              )}
            </Notice>
          )}
        </div>
      )}
    </div>
  );
}
