// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { Button } from "@/components/ui/button";
import { Card, CardAction, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { type UseQueryResult, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Check } from "lucide-react";
import { type ReactNode, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import type { components } from "../lib/api.gen";
import { ApiError, get, post } from "../lib/api";
import { useCanEdit } from "../lib/auth";
import { demoOf } from "../lib/demo";
import { plural, providerLabel } from "../lib/format";
import { asCallPage, pollWhile, useAgents, useMe, useSettings } from "../lib/hooks";
import type { Agent, CallBrief, CallPage } from "../lib/types";
import { CreateAgentDialog } from "../pages/Agents";
import { QuickConnectSnippets } from "./QuickConnect";
import { ErrorNote, Page, PageHeader, Skeleton } from "./ui";

type StepId = "model_key" | "agent" | "conversation" | "result";
type StepState = "done" | "current" | "todo";

/** How often the card asks again while it is on screen, so a step ticks soon after the conversation arrives. */
const POLL_MS = 5_000;

/** The newest conversations the card looks through for a result. */
const RECENT = 50;
const RECENT_KEY = ["get-started", "recent"];
const VERDICT_KEY = ["get-started", "verdict"];

/** A conversation with at least one real result (a judge error and a metric still waiting are not one), or a verdict. */
const hasResult = (c: CallBrief) => (c.metrics_scored ?? 0) > 0 || (c.success !== null && c.success !== undefined);

/**
 * Whether a conversation is scored: one in the newest page has a metric result, with or without a pass rule, or any
 * conversation passed or failed (that count reaches past the page). Undefined until both have answered. A result with
 * no pass rule on a conversation older than the page cannot be seen, as /calls has no filter for it, so a project with
 * more conversations than the page is past its first setup and always gets its Overview.
 */
function scoredIn(recent: CallPage | undefined, verdict: CallPage | undefined): boolean | undefined {
  if ((verdict?.total ?? 0) > 0 || (recent && (recent.total > RECENT || recent.items.some(hasResult)))) return true;
  return recent && verdict ? false : undefined;
}

/** What stops a query that has failed: a refusal (4xx) will not pass by itself. */
const refused = (error: unknown) => error instanceof ApiError && error.status < 500;

/**
 * What the card reads, of production conversations only (a test run is not a first conversation): the newest page, the count of passed or failed, the model key and the agents. All four are asked
 * again while nothing is scored, so a step ticks soon after it becomes true, and never once something is. A read that never
 * answered is asked again every few seconds too, so a server that comes back needs no reload.
 */
function useProgress() {
  const qc = useQueryClient();
  const finished = () => scoredIn(qc.getQueryData<CallPage>(RECENT_KEY), qc.getQueryData<CallPage>(VERDICT_KEY)) === true;
  const poll = (q: { state: { data: unknown; error: unknown } }): number | false => {
    if (finished()) return false;
    if (q.state.data === undefined) return refused(q.state.error) ? false : POLL_MS;
    return pollWhile(q, () => true, POLL_MS);
  };
  const recent = useQuery<CallPage>({ queryKey: RECENT_KEY, queryFn: async () => asCallPage(await get<CallPage | CallBrief[]>("/calls", { paged: true, limit: RECENT, environment: "production" })), refetchInterval: poll });
  const verdict = useQuery<CallPage>({ queryKey: VERDICT_KEY, queryFn: async () => asCallPage(await get<CallPage | CallBrief[]>("/calls", { paged: true, limit: 1, success: "scored", environment: "production" })), refetchInterval: poll });
  const settings = useSettings(poll);
  const agents = useAgents(poll);
  const queries = [settings, agents, recent, verdict];
  const failure = useFailure(queries);
  return { recent, verdict, settings, agents, scored: scoredIn(recent.data, verdict.data), failure, retry: () => queries.forEach((q) => q.errorUpdateCount > 0 && q.data === undefined && q.refetch()) };
}

/**
 * The error of the first query that has failed and never answered, kept while it is asked again: a refetch of a query with
 * no data clears its error and calls it pending, which would swap the error for the loading state every few seconds.
 */
function useFailure(queries: UseQueryResult<unknown>[]): unknown {
  const last = useRef(new Map<number, unknown>());
  queries.forEach((q, i) => {
    if (q.error) last.current.set(i, q.error);
  });
  const i = queries.findIndex((q) => q.data === undefined && q.errorUpdateCount > 0);
  return i < 0 ? undefined : (last.current.get(i) ?? new Error("The server did not answer"));
}

const judgeLabel = (using: string | undefined) => {
  if (!using) return "Model key added";
  const [provider, ...rest] = using.split("/");
  const model = rest.join("/");
  return model && model !== provider ? `${providerLabel(provider)} · ${model}` : providerLabel(provider);
};

function Marker({ n, state }: { n: number; state: StepState }) {
  const base = "mt-px flex size-6 shrink-0 items-center justify-center rounded-full border text-[12px] font-semibold";
  if (state === "done")
    return (
      <span className={`${base} border-emerald-200 bg-emerald-50 text-emerald-700`}>
        <Check className="size-3.5" aria-hidden />
        <span className="sr-only">Done: </span>
      </span>
    );
  return <span className={`${base} ${state === "current" ? "border-primary bg-primary text-primary-foreground" : "border-border text-muted-foreground"}`}>{n}</span>;
}

function Step({ n, id, state, title, line, done, children }: { n: number; id: StepId; state: StepState; title: string; line: string; done?: ReactNode; children?: ReactNode }) {
  return (
    <li data-testid="get-started-step" data-step={id} data-state={state} aria-current={state === "current" ? "step" : undefined} className="flex gap-3 border-t border-border py-3.5 first:border-t-0 first:pt-0 last:pb-0">
      <Marker n={n} state={state} />
      <div className="min-w-0 flex-1">
        <div className="flex flex-wrap items-baseline gap-x-2">
          <h3 className="text-[13.5px] font-semibold text-foreground">{title}</h3>
          {state === "done" && done && <span className="min-w-0 truncate text-[12.5px] text-muted-foreground">{done}</span>}
        </div>
        {state !== "done" && <p className="mt-0.5 text-[12.5px] text-muted-foreground">{line}</p>}
        {state === "current" && <div className="mt-3 space-y-3">{children}</div>}
      </div>
    </li>
  );
}

/** The card's one button; a viewer gets `waiting` in words instead. */
function Action({ canEdit, waiting, children }: { canEdit: boolean; waiting: string; children: ReactNode }) {
  return canEdit ? <div>{children}</div> : <p className="text-[12.5px] text-muted-foreground">{waiting}</p>;
}

const HANDLED = "conversation_handled";

/**
 * The ready-made metric that says whether a conversation was handled, offered where the first result is read. It is added
 * once: an installed one is linked, not added again. Only an admin is offered it, and only an admin's "this decides" counts.
 */
function Handled({ canEdit }: { canEdit: boolean }) {
  const qc = useQueryClient();
  const [decides, setDecides] = useState(true);
  const library = useQuery({ queryKey: ["metrics", "library"], queryFn: () => get<components["schemas"]["MetricLibrary"]>("/metrics/library") });
  const install = useMutation({
    mutationFn: () => post("/metrics/library/install", { keys: [HANDLED], roles: decides ? { [HANDLED]: "deciding" } : {} }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["metrics"] }),
  });
  const item = library.data?.items?.find((x) => x.key === HANDLED);
  if (library.isError && !item) return <p className="text-[12.5px] text-muted-foreground">The ready-made metrics could not be loaded.</p>;
  if (!item) return null;
  if (item.installed_metric_id !== null)
    return (
      <p data-testid="get-started-handled" data-installed="true" className="text-[12.5px] text-muted-foreground">
        <Link to={`/metrics/${item.installed_metric_id}`} className="font-medium text-link hover:underline">
          {item.name}
        </Link>{" "}
        is already added. To score a conversation that is already in, open the metric and re-score.
      </p>
    );
  return (
    <div data-testid="get-started-handled" data-installed="false" className="space-y-2 rounded-lg border border-border p-3">
      <p className="text-[13px] font-medium text-foreground">{item.name}</p>
      <p className="text-[12.5px] text-muted-foreground">{item.description}</p>
      {canEdit ? (
        <>
          <label className="flex items-center gap-2 text-[12.5px] text-foreground">
            <Input type="checkbox" data-testid="get-started-decides" className="size-3.5 shrink-0 p-0 accent-[var(--color-accent-600)]" checked={decides} onChange={(e) => setDecides(e.target.checked)} />
            This decides whether a conversation passed
          </label>
          <Button size="sm" variant="outline" data-testid="get-started-add-handled" disabled={install.isPending || install.isSuccess} onClick={() => install.mutate()}>
            Add this metric
          </Button>
          <ErrorNote error={install.error} />
        </>
      ) : (
        <p className="text-[12.5px] text-muted-foreground">An admin can add it.</p>
      )}
    </div>
  );
}

/** Four steps that tick from what the server holds: a model key, an agent, a conversation, a scored result. */
function GetStarted({ progress: { recent: received, settings, agents, scored, failure, retry }, onAdd }: { progress: ReturnType<typeof useProgress>; onAdd: () => void }) {
  const canEdit = useCanEdit();
  const header = (progress?: string) => (
    <CardHeader>
      <CardTitle>Get your first scored conversation</CardTitle>
      <CardDescription>Four steps. Each one ticks by itself once it is true on the server.</CardDescription>
      {progress && (
        <CardAction>
          <span data-testid="get-started-progress" className="text-[12.5px] font-medium text-muted-foreground">
            {progress}
          </span>
        </CardAction>
      )}
    </CardHeader>
  );

  // until the model key, the agents and what is scored are all known, no step is claimed, and the title makes no claim either
  if (!settings.data || !agents.data || !received.data || scored === undefined)
    return failure ? (
      <Card data-testid="get-started" data-state="error" className="max-w-[720px]">
        <CardHeader>
          <CardTitle>Overview could not be loaded</CardTitle>
        </CardHeader>
        <CardContent className="space-y-2" data-testid="get-started-error">
          <ErrorNote error={failure} />
          <Button size="sm" variant="outline" data-testid="get-started-retry" onClick={retry}>
            Try again
          </Button>
        </CardContent>
      </Card>
    ) : (
      <GetStartedSkeleton />
    );

  const list: Agent[] = agents.data ?? [];
  const done: Record<StepId, boolean> = {
    model_key: settings.data?.stack?.judge_llm?.ok === true,
    agent: list.length > 0,
    conversation: (received.data?.total ?? 0) > 0,
    result: scored === true,
  };
  const order: StepId[] = ["model_key", "agent", "conversation", "result"];
  const first = order.find((id) => !done[id]);
  const stateOf = (id: StepId): StepState => (done[id] ? "done" : id === first ? "current" : "todo");
  const doneCount = order.filter((id) => done[id]).length;
  const agent = list[0];
  const agentNames = list.length > 1 ? `${list[0].name} and ${list.length - 1} more` : list[0]?.name;

  return (
    <Card data-testid="get-started" data-state="ready" className="max-w-[720px]">
        {header(`${doneCount} of 4 done`)}
        <CardContent>
          <ol>
            <Step n={1} id="model_key" state={stateOf("model_key")} title="Add a model key" line="A model reads each conversation and scores it. Uses your own key." done={judgeLabel(settings.data?.stack?.judge_llm?.using)}>
              <Action canEdit={canEdit} waiting="Waiting for an admin to add a model key.">
                <Button asChild data-testid="get-started-action">
                  <Link to="/settings/credentials">Add a model key</Link>
                </Button>
              </Action>
            </Step>
            <Step n={2} id="agent" state={stateOf("agent")} title="Add your agent" line="Paste its prompt so we can check it followed it." done={agentNames}>
              <Action canEdit={canEdit} waiting="Waiting for an admin to add an agent.">
                <Button data-testid="get-started-action" onClick={onAdd}>
                  Add your agent
                </Button>
              </Action>
            </Step>
            <Step n={3} id="conversation" state={stateOf("conversation")} title="Send a conversation" line="Upload a transcript, or send one from your code." done={plural(received.data?.total ?? 0, "conversation") + " received"}>
              <Action canEdit={canEdit} waiting="Waiting for an admin to send a conversation.">
                <div className="space-y-3">
                  <Button asChild data-testid="get-started-action">
                    <Link to="/calls">Upload a transcript</Link>
                  </Button>
                  {agent && (
                    <div data-testid="get-started-snippets">
                      <p className="mb-2 text-[12.5px] text-muted-foreground">
                        Or send one from your code. These use this server's address and the ID of <span className="font-medium text-foreground">{agent.name}</span> ({agent.id}).
                      </p>
                      <QuickConnectSnippets agentId={agent.id} />
                      <p className="mt-2 text-[12.5px] text-muted-foreground">
                        Replace <span className="font-mono">&lt;project API key&gt;</span> with a key from{" "}
                        <Link to="/settings/api-keys" className="font-medium text-link hover:underline">
                          Settings → API keys
                        </Link>
                        .
                      </p>
                    </div>
                  )}
                </div>
              </Action>
            </Step>
            <Step n={4} id="result" state={stateOf("result")} title="Read the result" line={done.conversation ? "Your conversation is in and waiting for a score. If this stays, open it to see why." : "Opens when the first conversation is scored."}>
              <Handled canEdit={canEdit} />
              <Action canEdit={canEdit} waiting="The result shows here once the first conversation is scored.">
                <Button asChild data-testid="get-started-action">
                  {/* a test call counts as the first conversation, and the plain list leaves test calls out */}
                  <Link to="/calls?environment=all">Open conversations</Link>
                </Button>
              </Action>
            </Step>
          </ol>
        </CardContent>
    </Card>
  );
}

/**
 * The Overview of a project with no scored conversation: the card, under the page's own title. `null` once one is
 * scored, and in a demo project, so the page shows as usual. The "Add your agent" form lives here, not in the card, so
 * whatever the card's reads answer, and also a first score, never takes away a form someone is filling in.
 */
export function useFirstSetup(tabs: ReactNode): ReactNode {
  const me = useMe();
  const canEdit = useCanEdit();
  const [adding, setAdding] = useState(false);
  // read once, here: a second reader inside the card restarts a failed read as it mounts, which takes the card away again, without end
  const progress = useProgress();
  const { scored } = progress;
  const qc = useQueryClient();
  const showedCard = useRef(false);
  useEffect(() => {
    if (scored === false) showedCard.current = true;
    // the page under the card was read while the project was empty: read it again now that there is something in it
    else if (scored && showedCard.current) {
      showedCard.current = false;
      qc.invalidateQueries({ predicate: (q) => q.queryKey[0] !== "get-started" });
    }
  }, [scored, qc]);
  if (!adding && (demoOf(me.data?.project) || scored === true)) return null;
  return (
    <>
      <Page>
        <PageHeader title="Overview" subtitle={scored === false ? "Your results show here once the first conversation is scored." : undefined} />
        {tabs}
        {me.isLoading ? <GetStartedSkeleton /> : <GetStarted progress={progress} onAdd={() => setAdding(true)} />}
      </Page>
      {canEdit && <CreateAgentDialog open={adding} onClose={() => setAdding(false)} onCreated={() => undefined} />}
    </>
  );
}

function GetStartedSkeleton() {
  return (
    <div data-testid="get-started-loading" role="status" aria-label="Loading" className="max-w-[720px] space-y-4 rounded-xl border border-border bg-card p-5">
      {[0, 1, 2, 3].map((i) => (
        <Skeleton key={i} className="h-4 w-2/3" />
      ))}
    </div>
  );
}
