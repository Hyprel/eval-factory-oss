// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Check, PhoneCall, PhoneOff } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { get, post } from "../lib/api";
import { useCanEdit } from "../lib/auth";
import { fmtRelative, mmss, providerLabel, resultName } from "../lib/format";
import { agentKey, loopKey } from "../lib/hooks";
import type { Agent, LoopData, SimRun } from "../lib/types";
import { Button, Card, ErrorNote, Field, Pill, Segmented, Spinner, Textarea, cx, unscoredText } from "./ui";

const ACTIVE = new Set(["queued", "calling", "importing", "scoring"]);
const STATE: Record<string, string> = { queued: "Queued", calling: "On the call", importing: "Fetching the recording", scoring: "Scoring", done: "Done", failed: "Failed" };
const PURPOSE: Record<string, string> = { manual: "Test call", uat: "UAT run", confirm: "Production check" };

/** The error of a call whose job was cut off: INTERRUPTED in backend/app/services/jobs.py, word for word
 * (tests/test_interrupted_text.py). Nothing else in the answer tells it from a call that never connected. */
const INTERRUPTED = "Interrupted. A call may already have been placed; check before running it again.";
/** How the error of a call that ran into its job's time limit begins (guard in backend/app/tasks.py). */
const TIMED_OUT = "Stopped: it was not finished after ";
const wasCutOff = (sim: SimRun) => sim.status === "failed" && !sim.call && (sim.error === INTERRUPTED || !!sim.error?.startsWith(TIMED_OUT));

/** The caller's own first words in a call log, when the call got that far. */
function openingLine(sim: SimRun): string {
  const line = sim.log.find((l) => l.text.startsWith("Caller: "))?.text.slice(8).trim() ?? "";
  // greetings say nothing about the call: start at the first word that does
  const rest = line.replace(/^((hi|hello|hey|yeah|yes|um|uh|oh)\b[,.!]?\s*)+/i, "").trim();
  return rest ? rest[0].toUpperCase() + rest.slice(1) : line;
}

/** What a call was about, in a few words: the scenario's name, else the caller's opening line. */
function title(sim: SimRun, picks: Pick[]): string {
  const pick = picks.find((p) => p.scenario.trim() === sim.scenario.trim());
  if (pick) return pick.title;
  const opening = openingLine(sim);
  if (opening) return `“${opening}”`;
  if (sim.source_call_id) return `Conversation ${sim.source_call_id} phoned in again`;
  return sim.scenario.replace(/^You are /, "").split(/[.\n]/)[0] || "Scripted call";
}

/** Calls of one run: a draft's UAT, a release's production check, or the calls placed by hand. */
interface Group {
  key: string;
  label: string;
  sims: SimRun[];
}

function groupRuns(list: SimRun[]): Group[] {
  const groups = new Map<string, Group>();
  for (const sim of list) {
    const key = sim.purpose === "manual" ? "manual" : `${sim.purpose}:${sim.version_number ?? ""}`;
    const label =
      sim.purpose === "uat" ? `UAT · draft v${sim.version_number ?? "?"}`
      : sim.purpose === "confirm" ? `Production check · v${sim.version_number ?? "?"}`
      : sim.purpose === "manual" ? "Test calls"
      : (PURPOSE[sim.purpose] ?? sim.purpose);
    const g = groups.get(key) ?? { key, label, sims: [] };
    g.sims.push(sim);
    groups.set(key, g);
  }
  const newest = (g: Group) => Math.max(...g.sims.map((s) => new Date(s.created_at).getTime()));
  return [...groups.values()].sort((a, b) => newest(b) - newest(a));
}

/** 24-hour "14:05": short enough for a narrow column in every locale. */
function clock(iso: string): string {
  const d = new Date(iso);
  return `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`;
}

interface Pick {
  title: string;
  scenario: string;
}

/** Place a real voice call to the agent with a simulated, spoken caller, and watch it arrive as a scored conversation. */
export function TestCalls({ agent, data }: { agent: Agent; data: LoopData }) {
  const qc = useQueryClient();
  const canEdit = useCanEdit();
  const key = ["agents", agent.id, "simulations"];
  const picks = (Array.isArray(agent.provider_config?.sim_scenarios) ? agent.provider_config.sim_scenarios : []) as Pick[];
  const [scenario, setScenario] = useState(picks[0]?.scenario ?? "");
  const [environment, setEnvironment] = useState<"production" | "uat">("production");
  const [open, setOpen] = useState<number | null>(null);
  const provider = providerLabel(agent.provider);

  const sims = useQuery({
    queryKey: key,
    queryFn: () => get<SimRun[]>(`/agents/${agent.id}/simulations`, { limit: 60 }),
    refetchInterval: (q) => ((q.state.data ?? []).some((s) => ACTIVE.has(s.status)) ? 1500 : false),
  });
  // A call that just finished may have failed a metric: refresh Issues & fixes and the agent's counts.
  const lastStatus = useRef(new Map<number, string>());
  useEffect(() => {
    const seen = lastStatus.current;
    let finished = false;
    for (const s of sims.data ?? []) {
      const before = seen.get(s.id);
      if (before && ACTIVE.has(before) && !ACTIVE.has(s.status)) finished = true;
      seen.set(s.id, s.status);
    }
    if (finished) {
      qc.invalidateQueries({ queryKey: loopKey(agent.id) });
      qc.invalidateQueries({ queryKey: agentKey(agent.id), exact: true });
    }
  }, [sims.data, qc, agent.id]);
  const place = useMutation({
    mutationFn: () => post<SimRun>(`/agents/${agent.id}/simulate`, { scenario, environment }),
    onSuccess: (sim) => {
      setOpen(sim.id);
      qc.invalidateQueries({ queryKey: key });
    },
  });
  const list = sims.data ?? [];
  const shown = open ?? list.find((s) => ACTIVE.has(s.status))?.id ?? null;

  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
      {canEdit && (
        <div className="xl:col-span-5">
          <Card title="Place a test call" subtitle={`A simulated caller phones the agent on ${provider} and speaks out loud. The call is recorded, transcribed and scored like any live conversation.`}>
            <div className="space-y-3">
              {picks.length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                  {picks.map((p) => {
                    const on = scenario === p.scenario;
                    return (
                      <button
                        key={p.title}
                        type="button"
                        aria-pressed={on}
                        onClick={() => setScenario(p.scenario)}
                        className={cx(
                          "inline-flex h-7 items-center gap-1.5 rounded-lg border px-2.5 text-[12.5px] font-medium transition-colors",
                          on ? "border-accent-500 bg-accent-50 text-link" : "border-zinc-200 bg-panel text-zinc-600 hover:border-zinc-300 hover:text-ink",
                        )}
                      >
                        {on && <Check className="h-3.5 w-3.5" />}
                        {p.title}
                      </button>
                    );
                  })}
                </div>
              )}
              <Field label="Who is calling, and why" hint="The caller follows this. Details are given only when the agent asks for them.">
                <Textarea rows={6} value={scenario} onChange={(e) => setScenario(e.target.value)} placeholder="You are a customer calling about…" />
              </Field>
              {data.uat_agent && (
                <Field label="Which agent to call" hint={environment === "uat" ? "The UAT copy runs the latest draft. Customers never reach it." : "The agent customers reach. The call counts as a production conversation."}>
                  <Segmented<"production" | "uat"> value={environment} onChange={setEnvironment} options={[{ value: "production", label: "Production" }, { value: "uat", label: "UAT copy" }]} />
                </Field>
              )}
              <ErrorNote error={place.error} />
              <Button variant="primary" icon={PhoneCall} busy={place.isPending} disabled={!scenario.trim()} onClick={() => place.mutate()}>
                Place call
              </Button>
            </div>
          </Card>
        </div>
      )}

      <div className={canEdit ? "xl:col-span-7" : "xl:col-span-12"}>
        <Card title={canEdit ? "Calls placed from here" : "Test calls"} subtitle="Grouped by run, newest first. Open a call to follow it live." pad={false}>
          {list.length === 0 && <p className="px-4 py-4 text-[13px] text-zinc-500">{sims.isLoading ? "Loading…" : "No test calls yet."}</p>}
          {groupRuns(list).map((group) => {
            const scored = group.sims.filter((s) => s.call && s.call.success !== null);
            const passed = scored.filter((s) => s.call?.success).length;
            const lost = group.sims.filter((s) => s.status === "failed" && !s.call);
            const interrupted = lost.filter(wasCutOff).length;
            const dropped = lost.length - interrupted;
            const running = group.sims.some((s) => ACTIVE.has(s.status));
            return (
              <section key={group.key} className="border-b border-line last:border-0">
                <header className="flex items-center gap-2 bg-zinc-50/70 px-4 py-2">
                  <h3 className="min-w-0 flex-1 truncate text-[12.5px] font-semibold text-ink">{group.label}</h3>
                  {group.sims[0]?.environment === "uat" && group.key !== "manual" && <span className="hidden text-[12px] text-zinc-500 sm:inline">UAT copy</span>}
                  {interrupted > 0 && <span className="text-[12px] text-amber-700">{interrupted} interrupted</span>}
                  {dropped > 0 && <span className="text-[12px] text-zinc-400">{dropped} did not connect</span>}
                  {running ? (
                    <Pill tone="blue" pulse>Running</Pill>
                  ) : scored.length > 0 ? (
                    <Pill tone={passed === scored.length ? "green" : passed === 0 ? "red" : "amber"}>
                      {passed} of {scored.length} passed
                    </Pill>
                  ) : null}
                </header>
                {group.sims.map((sim) => {
                  const active = ACTIVE.has(sim.status);
                  const isOpen = shown === sim.id;
                  const interrupted = wasCutOff(sim);
                  const noCall = sim.status === "failed" && !sim.call && !interrupted;
                  return (
                    <div key={sim.id} className="border-t border-line">
                      <button
                        type="button"
                        className={cx("flex w-full items-center gap-2.5 px-4 py-2 text-left hover:bg-zinc-50", noCall && "text-zinc-400")}
                        aria-expanded={isOpen}
                        title={interrupted ? sim.error : noCall ? sim.error || "The call did not connect" : undefined}
                        onClick={() => setOpen(isOpen ? -1 : sim.id)}
                      >
                        {active ? (
                          <Spinner className="h-3.5 w-3.5 shrink-0 text-accent-600" />
                        ) : noCall ? (
                          <PhoneOff className="h-3.5 w-3.5 shrink-0 text-zinc-400" />
                        ) : (
                          <PhoneCall className="h-3.5 w-3.5 shrink-0 text-zinc-400" />
                        )}
                        <span className={cx("min-w-0 flex-1 truncate text-[13px]", noCall ? "text-zinc-400" : "text-ink")}>{interrupted ? "A call may already have been placed" : noCall ? "Did not connect" : title(sim, picks)}</span>
                        {group.key === "manual" && sim.environment === "uat" && <Pill tone="blue">UAT</Pill>}
                        <span className="hidden w-11 shrink-0 text-right text-[12px] tabular-nums text-zinc-500 sm:block">{sim.call?.duration_s ? mmss(sim.call.duration_s) : ""}</span>
                        <span className="w-10 shrink-0 text-right text-[12px] tabular-nums text-zinc-500" title={fmtRelative(sim.created_at)}>
                          {clock(sim.created_at)}
                        </span>
                        <span className="flex w-[78px] shrink-0 justify-end">
                          {sim.call && sim.call.success !== null ? (
                            <Pill tone={sim.call.success ? "green" : "red"}>{sim.call.success ? "Passed" : "Failed"}</Pill>
                          ) : sim.call?.unscored && !active ? (
                            <Pill tone="amber" title={unscoredText(sim.call.unscored)}>Incomplete</Pill>
                          ) : interrupted ? (
                            <Pill tone="amber">Interrupted</Pill>
                          ) : noCall ? (
                            <Pill tone="grey">No call</Pill>
                          ) : (
                            <Pill tone={active ? "blue" : "grey"}>{active ? (STATE[sim.status] ?? sim.status) : "Not scored"}</Pill>
                          )}
                        </span>
                      </button>
                      {isOpen && (
                        <div className="space-y-2 border-t border-line bg-zinc-50/60 px-4 py-3">
                          <ol className="scroll-thin max-h-72 space-y-1 overflow-auto text-[12.5px] leading-relaxed">
                            {sim.log.map((l, i) => {
                              const who = l.text.startsWith("Agent: ") ? "agent" : l.text.startsWith("Caller: ") ? "caller" : "";
                              return (
                                <li key={i} className={cx(who === "agent" ? "text-ink" : who === "caller" ? "text-link" : "text-zinc-500")}>
                                  {l.text}
                                </li>
                              );
                            })}
                          </ol>
                          {sim.error && <p className="text-[12.5px] text-amber-700">{sim.error}</p>}
                          {sim.call && (
                            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[12.5px]">
                              <Link to={`/calls/${sim.call.id}`} className="font-medium text-link hover:underline">
                                Open the conversation: recording, transcript and scores
                              </Link>
                              {sim.call.failed_metrics.length > 0 && <span className="text-zinc-500">Failed: {sim.call.failed_metrics.map(resultName).join(", ")}</span>}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  );
                })}
              </section>
            );
          })}
        </Card>
      </div>
    </div>
  );
}
