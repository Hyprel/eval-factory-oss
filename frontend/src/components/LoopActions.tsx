// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useQueries, useQueryClient } from "@tanstack/react-query";
import { Loader2, TriangleAlert } from "lucide-react";
import { type ReactNode, useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Textarea } from "@/components/ui/textarea";
import { ApiError, errorText, get, post } from "../lib/api";
import { copyTextAfter } from "../lib/clipboard";
import { providerLabel, rootCauseTitle } from "../lib/format";
import { loopKey } from "../lib/hooks";
import type { LoopIssue } from "../lib/loopTypes";
import { type LoadState, type NextStep, sentence } from "../lib/loopNextStep";
import type { Agent, DiagnoseEstimate, LoopData } from "../lib/types";

const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? "" : "s"}`;

/** One thing a person can press on a root cause's row. Each one asks first, and says what will happen. */
export type Ask =
  | { kind: "release" | "test" | "draft_fix"; issue: LoopIssue; step: NextStep }
  | { kind: "retry" | "close"; issue: LoopIssue };

/** A server answer as one sentence, for the row it came from. */
function oneSentence(e: unknown): string {
  return sentence(errorText(e)) || "That did not work. Nothing was changed.";
}

const WORKING: Record<Ask["kind"], string> = {
  release: "Releasing",
  test: "Testing the fix",
  draft_fix: "Drafting the fix",
  retry: "Putting it back in the loop",
  close: "Closing it",
};

/** Everything an action on a row needs to know about its agent. */
interface Ctx {
  agent: Agent | undefined;
  loop: LoopData | undefined;
}

/** The platform's name, or "this platform" when none is known (never a dash). */
function platformName(c: Ctx): string {
  return c.loop?.no_uat || (c.agent?.provider ? providerLabel(c.agent.provider) : "") || "this platform";
}

/** The plain sentence for an agent nothing can phone, here and beside the row's Release button. */
export const noLiveTest = (platform: string) => `No live test can be run on this platform (${platform}).`;

function alsoLine(step: NextStep, verb: string): ReactNode {
  const also = step.also ?? [];
  if (!also.length) return null;
  return (
    <p data-testid="loop-action-also">
      v{step.version} also carries {also.length === 1 ? "another root cause" : `${also.length} other root causes`}: {also.map((a) => `“${rootCauseTitle(a.id, a.title)}”`).join(", ")}. {verb}
    </p>
  );
}

function describe(a: Ask, c: Ctx): { title: string; confirm: string; body: ReactNode } {
  const agent = c.agent?.name ?? "the agent";
  const platform = platformName(c);
  const n = a.issue.conversations;
  switch (a.kind) {
    case "release": {
      const v = a.step.version;
      const push = canPush(c);
      return {
        title: `Release v${v} of ${agent}`,
        confirm: a.step.untested ? "Release without a test" : push ? `Release to ${platform}` : "Release",
        body: (
          <>
            <p>
              {push
                ? `This writes v${v}'s prompt to the live ${platform} agent. Callers get the new prompt from their next call.`
                : `This makes v${v} the live version here and copies its prompt, so you can paste it into ${platform}. Nothing is written to the platform for you.`}
            </p>
            {a.step.untested && (
              <p>
                {a.step.noLive && `${noLiveTest(a.step.noLive)} `}
                {a.step.record
                  ? `v${v} has only been replayed as text. Try it on ${platform} yourself first. Releasing it here records that it was not tested, with your name.`
                  : `v${v} passed a text replay but could not be tested on ${platform}. Your name is recorded with the release.`}
              </p>
            )}
            {alsoLine(a.step, "Releasing it releases their changes too.")}
            <p className="text-muted-foreground">After the release, live conversations decide whether the fix holds.</p>
          </>
        ),
      };
    }
    case "test": {
      const v = a.step.version;
      if (a.step.testKind === "uat") {
        return {
          title: `Test v${v} on calls`,
          confirm: a.step.record ? "Record the test" : "Start the test",
          body: a.step.record ? (
            <>
              <p>{`No voice platform is connected for ${agent}, so no live test can be run. This records that the replay of the failed conversations stands as v${v}'s test. Nothing is run and nothing is spent.`}</p>
              {alsoLine(a.step, "It is recorded for them too.")}
            </>
          ) : (
            <>
              <p>{`This phones the test copy of ${agent} with simulated callers, so it uses model and phone credits. The live agent is not touched.`}</p>
              {alsoLine(a.step, "Their conversations are phoned too.")}
            </>
          ),
        };
      }
      return {
        title: `Test v${v}`,
        confirm: "Start the test",
        body: (
          <>
            <p>
              {`This replays the ${plural(n, "conversation")} behind this root cause on v${v}, with some conversations that passed before as controls, and has the judge model score each one, so it uses model credits. The live agent is not touched.`}
            </p>
            {alsoLine(a.step, "Their conversations are replayed too.")}
          </>
        ),
      };
    }
    case "draft_fix":
      return {
        title: "Draft a fix",
        confirm: "Draft the fix",
        body: (
          <>
            {a.step.notPromptFixable && (
              <p className="flex items-start gap-2 text-amber-700" data-testid="loop-workaround-warning">
                <TriangleAlert className="mt-0.5 size-3.5 shrink-0" aria-hidden />
                Root cause analysis indicated that a prompt change probably won't fix this. A workaround may only hide the problem.
              </p>
            )}
            <p>{`A model reads the ${plural(n, "conversation")} behind “${rootCauseTitle(a.issue.id, a.issue.title)}” and ${agent}'s prompt, then writes a change to the prompt. This uses model credits. It is a draft of its own for this root cause: the live agent is not changed.`}</p>
          </>
        ),
      };
    case "retry":
      return {
        title: "Let it try again",
        confirm: "Put it back in the loop",
        body: <p>This puts the root cause back in the loop with no fix, so a new fix is drafted for it. The live agent is not changed.</p>,
      };
    case "close":
      return {
        title: "Close without a fix",
        confirm: "Close it",
        body: <p>This closes the root cause as handled by a person. It does not count as fixed in the fix rate. If the same cause fails again, it opens again.</p>,
      };
  }
}

/** Publish to the platform: offered for agents on Vapi and ElevenLabs when the agent's own loop says it can be done. */
function canPush(c: Ctx): boolean {
  const p = c.agent?.provider;
  return (p === "vapi" || p === "elevenlabs") && c.loop?.publish_block === "";
}

async function request(a: Ask, c: Ctx, note: string): Promise<string | undefined> {
  const aid = a.issue.agent_id;
  switch (a.kind) {
    case "release": {
      const v = a.step.version;
      const push = canPush(c);
      const prompt = c.loop?.versions.find((x) => x.number === v)?.prompt ?? "";
      // nothing is released that could not be copied: an empty clipboard would replace what the person had
      if (!push && !prompt.trim()) throw new Error("This version has no prompt text to copy, so nothing was released. Open the agent to check it.");
      const releasing = (async () => {
        // nothing could phone this agent: the server records the draft as not tested, which is what lets a person release it
        if (a.step.record) await post(`/agents/${aid}/versions/${v}/uat`, {});
        await post(`/agents/${aid}/versions/${v}/deploy`, { push, accept_untested: !!a.step.untested, draft_only: true });
      })();
      // the copy waits for the server's yes: a refused release leaves the clipboard as it was
      const copying = push ? Promise.resolve(true) : copyTextAfter(releasing, prompt);
      try {
        await releasing;
      } catch (e) {
        if (e instanceof ApiError && e.status === 412) throw new Error(`${e.message.split(/(?<=[.!?])\s+/)[0]} Open the agent to publish it anyway.`);
        throw e;
      }
      return push || (await copying) ? undefined : "Released here, but the prompt could not be copied: open the agent to copy it.";
    }
    case "test":
      await post(`/agents/${aid}/versions/${a.step.version}/${a.step.testKind === "uat" ? "uat" : "test"}`, {});
      return undefined;
    case "draft_fix":
      await post(`/agents/${aid}/loop/fix`, { issue_ids: [a.issue.id], fresh: true });
      return undefined;
    case "retry":
      await post(`/agents/${aid}/issues/${a.issue.id}/reopen`, {});
      return undefined;
    case "close":
      await post(`/agents/${aid}/issues/${a.issue.id}/resolve`, { note: note.trim() || null });
      return undefined;
  }
}

const SETTLE_MS = 30_000;
const rowKey = (i: LoopIssue) => `${i.state}|${i.updated_at}|${i.fixed_in ?? ""}`;

/** A dialog opened from code has no trigger to give focus back to: remember what had it, and return it when the dialog closes. */
export function useReturnFocus() {
  const from = useRef<HTMLElement | null>(null);
  return {
    remember: () => {
      from.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    },
    onCloseAutoFocus: (e: Event) => {
      e.preventDefault();
      const el = from.current;
      if (el?.isConnected) el.focus();
      else document.querySelector<HTMLElement>('[data-testid="loop-issue-toggle"]')?.focus();
    },
  };
}

/** What the page shows for one row right now: the row as it is and its next step, to tell a question that went out of date. */
export type RowNow = { issue: LoopIssue; step: NextStep };

/** The actions on the Loop page's rows: the confirm dialog, which rows are busy, and the one-line failure a row keeps. */
export function useLoopActions(loops: Map<number, LoopData>, agents: Agent[] | undefined, rowNow: (issueId: number) => RowNow | undefined) {
  const qc = useQueryClient();
  const [asking, setAsking] = useState<Ask | null>(null);
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState<Record<number, string>>({});
  const [errors, setErrors] = useState<Record<number, string>>({});
  // a press that went through stays "running" until the row changes, so it cannot be pressed twice while the page catches up
  const [settling, setSettling] = useState<Record<number, { text: string; key: string }>>({});
  const focus = useReturnFocus();
  const ctxOf = (issue: LoopIssue): Ctx => ({ agent: agents?.find((x) => x.id === issue.agent_id), loop: loops.get(issue.agent_id) });

  const refresh = async (agentId: number) => {
    await Promise.all([qc.invalidateQueries({ queryKey: ["loop"] }), qc.invalidateQueries({ queryKey: loopKey(agentId) }), qc.invalidateQueries({ queryKey: ["agents"], exact: true })]);
  };

  const run = async (a: Ask, text: string) => {
    const id = a.issue.id;
    setErrors(({ [id]: _gone, ...rest }) => rest);
    setBusy((b) => ({ ...b, [id]: WORKING[a.kind] }));
    try {
      const warn = await request(a, ctxOf(a.issue), text);
      if (warn) setErrors((e) => ({ ...e, [id]: warn }));
      setSettling((s) => ({ ...s, [id]: { text: WORKING[a.kind], key: rowKey(a.issue) } }));
      setTimeout(() => setSettling(({ [id]: _gone, ...rest }) => rest), SETTLE_MS);
    } catch (e) {
      setErrors((x) => ({ ...x, [id]: oneSentence(e) }));
    } finally {
      await refresh(a.issue.agent_id).catch(() => undefined);
      setBusy(({ [id]: _done, ...rest }) => rest);
    }
  };

  const ask = (a: Ask) => {
    focus.remember();
    setNote("");
    setAsking(a);
  };
  const close = () => setAsking(null);

  // the question must still be about what the row offers: a draft released, replaced or handed on while it stood open closes it
  const now = asking ? rowNow(asking.issue.id) : undefined;
  const outdated =
    !!asking &&
    (!now ||
      ("step" in asking
        ? now.step.action !== asking.step.action || now.step.version !== asking.step.version || now.step.testKind !== asking.step.testKind || now.step.notPromptFixable !== asking.step.notPromptFixable
        : now.issue.stage !== "escalated"));
  useEffect(() => {
    if (!asking || !outdated) return;
    setErrors((e) => ({ ...e, [asking.issue.id]: "This changed while the question was open, so nothing was sent. Check the row, then press again." }));
    setAsking(null);
  }, [asking, outdated]);

  const info = asking ? describe(asking, ctxOf(asking.issue)) : null;

  const dialog = (
    <Dialog open={!!asking} onOpenChange={(o) => !o && close()}>
      <DialogContent data-testid="loop-action-dialog" data-action={asking?.kind} onCloseAutoFocus={focus.onCloseAutoFocus}>
        {asking && info && (
          <>
            <DialogHeader>
              <DialogTitle>{info.title}</DialogTitle>
              <DialogDescription>
                {rootCauseTitle(asking.issue.id, asking.issue.title)} · {ctxOf(asking.issue).agent?.name ?? asking.issue.agent_name}
              </DialogDescription>
            </DialogHeader>
            <div className="space-y-2 text-[13px] leading-relaxed" data-testid="loop-action-says">
              {info.body}
              {asking.kind === "close" && <Textarea data-testid="loop-action-note" aria-label="Note" placeholder="What was done, for the record (optional)" value={note} onChange={(e) => setNote(e.target.value)} />}
            </div>
            <DialogFooter>
              <Button variant="outline" data-testid="loop-action-cancel" onClick={close}>
                Cancel
              </Button>
              <Button
                data-testid="loop-action-confirm"
                onClick={() => {
                  const a = asking;
                  close();
                  void run(a, note);
                }}
              >
                {info.confirm}
              </Button>
            </DialogFooter>
          </>
        )}
      </DialogContent>
    </Dialog>
  );

  const busyOf = (i: LoopIssue) => busy[i.id] ?? (settling[i.id]?.key === rowKey(i) ? settling[i.id].text : undefined);

  return { ask, busyOf, errors, clearError: (id: number) => setErrors(({ [id]: _gone, ...rest }) => rest), dialog };
}

export type AgentLoops = { loops: Map<number, LoopData>; state: (id: number) => LoadState; retry: (id: number) => void; running: Set<number> };

/** The agents' own loop answers (versions, jobs, which cause a prompt can fix) for the agents asked about: each kept fresh on
 * its own, and every 3 seconds only while that agent has something running. */
export function useAgentLoops(agentIds: number[]): AgentLoops {
  const results = useQueries({
    queries: agentIds.map((id) => ({
      queryKey: loopKey(id),
      queryFn: () => get<LoopData>(`/agents/${id}/loop`),
      refetchInterval: (q: { state: { data?: LoopData } }) => (isRunning(q.state.data) ? 3000 : 15_000),
      retry: false,
    })),
  });
  const loops = new Map<number, LoopData>();
  const failed = new Set<number>();
  const running = new Set<number>();
  results.forEach((r, i) => {
    if (r.data) {
      loops.set(agentIds[i], r.data);
      if (isRunning(r.data)) running.add(agentIds[i]);
    } else if (r.isError) failed.add(agentIds[i]);
  });
  return {
    loops,
    running,
    state: (id) => (loops.has(id) ? "ready" : failed.has(id) ? "failed" : "loading"),
    retry: (id) => void results[agentIds.indexOf(id)]?.refetch(),
  };
}

function isRunning(d: LoopData | undefined): boolean {
  if (!d) return false;
  const jobs = d.jobs;
  return [jobs?.diagnose, jobs?.fix, jobs?.root_cause].some((j) => j?.status === "running") || d.versions.some((v) => v.test.replay?.status === "running" || v.test.uat?.status === "running" || v.test.publish?.status === "running");
}

/** What a run would cost for one agent: its estimate, plus the cause analysis that follows each root cause when that is on. */
function callsOf(e: DiagnoseEstimate): number {
  return e.model_calls.max + (e.root_cause ? 3 * e.conversations : 0);
}

type Started = { started: string[]; failed: { name: string; why: string }[] };

/** "Analyze them": what the run reads and costs, per agent with something not yet analyzed, before any model is asked. */
export function AnalyzeDialog({ open, agents, onClose, onStarted }: { open: boolean; agents: { id: number; name: string }[]; onClose: () => void; onStarted: (ids: number[]) => void }) {
  const qc = useQueryClient();
  const focus = useReturnFocus();
  const [starting, setStarting] = useState(false);
  const [result, setResult] = useState<Started | null>(null);
  const wasOpen = useRef(false);
  useEffect(() => {
    if (open && !wasOpen.current) {
      focus.remember();
      setResult(null);
    }
    wasOpen.current = open;
  });
  const estimates = useQueries({
    queries: agents.map((a) => ({
      queryKey: ["agents", a.id, "loop", "estimate", "new"],
      queryFn: () => get<DiagnoseEstimate>(`/agents/${a.id}/loop/diagnose/estimate`, { only_new: true }),
      enabled: open,
      staleTime: 0,
      retry: false,
    })),
  });
  const ready = estimates.every((e) => !e.isLoading);
  const broken = agents.filter((_, i) => estimates[i].isError);
  const rows = agents.map((a, i) => ({ ...a, est: estimates[i].data })).filter((r) => (r.est?.conversations ?? 0) > 0);
  const conversations = rows.reduce((n, r) => n + (r.est?.conversations ?? 0), 0);
  const calls = rows.reduce((n, r) => n + (r.est ? callsOf(r.est) : 0), 0);
  const auto = rows.some((r) => r.est?.auto);

  const start = async () => {
    setStarting(true);
    const out: Started = { started: [], failed: [] };
    const ids: number[] = [];
    // one agent turning it down does not stop the others
    for (const r of rows) {
      try {
        await post(`/agents/${r.id}/loop/diagnose`, { only_new: true });
        out.started.push(r.name);
        ids.push(r.id);
      } catch (e) {
        out.failed.push({ name: r.name, why: oneSentence(e) });
      }
    }
    setStarting(false);
    if (ids.length) onStarted(ids);
    await qc.invalidateQueries({ queryKey: ["loop"] });
    await Promise.all(rows.map((r) => qc.invalidateQueries({ queryKey: loopKey(r.id) })));
    if (out.failed.length) setResult(out);
    else onClose();
  };

  return (
    <Dialog open={open} onOpenChange={(o) => !o && !starting && onClose()}>
      <DialogContent data-testid="loop-analyze-dialog" onCloseAutoFocus={focus.onCloseAutoFocus}>
        <DialogHeader>
          <DialogTitle>Analyze flagged conversations</DialogTitle>
          <DialogDescription>A model reads each flagged conversation that has not been analyzed yet, to find its root cause.</DialogDescription>
        </DialogHeader>
        <div className="space-y-2 text-[13px] leading-relaxed">
          {!ready ? (
            <p className="text-muted-foreground">Counting what this would read…</p>
          ) : broken.length > 0 ? (
            <p role="alert" data-testid="loop-analyze-error" className="text-destructive">
              {`The estimate failed for ${broken.map((b) => b.name).join(", ")}, so nothing can be started. Close this and try again.`}
            </p>
          ) : rows.length === 0 ? (
            <p>Nothing is left to analyze.</p>
          ) : (
            <>
              <p data-testid="loop-analyze-says">
                This reads <span className="font-medium">{plural(conversations, "conversation")}</span> and uses up to <span className="font-medium">{calls} model calls</span>.
              </p>
              <ul className="list-disc space-y-0.5 pl-5">
                {rows.map((r) => (
                  <li key={r.id}>
                    {r.name}: {plural(r.est?.conversations ?? 0, "conversation")}
                  </li>
                ))}
              </ul>
              {rows.some((r) => r.est?.root_cause) && <p>Analyzing causes automatically is on: each root cause found or updated adds up to 3 model calls, which are counted above.</p>}
              {auto && <p>Fix automatically is on, so a new root cause also goes on to a drafted fix and a test without another press. Releasing stays yours.</p>}
            </>
          )}
          {result && (
            <p role="alert" data-testid="loop-analyze-error" className="text-destructive">
              {result.started.length ? `Started for ${result.started.join(", ")}. ` : ""}
              {`Not started for ${result.failed.map((f) => `${f.name} (${f.why})`).join("; ")}.`}
            </p>
          )}
        </div>
        <DialogFooter>
          <Button variant="outline" data-testid="loop-analyze-cancel" onClick={onClose} disabled={starting}>
            {result ? "Close" : "Cancel"}
          </Button>
          {!result && (
            <Button data-testid="loop-analyze-confirm" data-conversations={conversations} onClick={start} disabled={!ready || broken.length > 0 || rows.length === 0 || starting}>
              {starting && <Loader2 className="animate-spin" />}
              {ready && rows.length > 0 && broken.length === 0 ? `Analyze ${plural(conversations, "conversation")}` : "Analyze"}
            </Button>
          )}
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
