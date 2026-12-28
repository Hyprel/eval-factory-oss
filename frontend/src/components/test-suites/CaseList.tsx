// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// The suite's cases as one table: find them, read one without leaving, run the ticked ones.
import { useQueryClient } from "@tanstack/react-query";
import { ChevronDown, Pencil, Play, Plus, Sparkles } from "lucide-react";
import { type ReactNode, useState } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { useCanEdit } from "../../lib/auth";
import { plural } from "../../lib/format";
import { useMetrics } from "../../lib/hooks";
import { scriptOf, suiteKey, type SuiteDetail, type TestCase, usePersonas, useProfiles } from "../../lib/testSuites";
import { EmptyState, ErrorNote } from "../ui";
import { ConfirmDelete } from "./ConfirmDelete";
import { Segments } from "./fields";
import { languageName } from "./languages";
import { RunCasesDialog } from "./RunCasesDialog";
import { ScriptPreview } from "./ScriptPreview";

type Mode = "all" | "goal" | "script";

/** What the search reads: the name and what the case actually says. */
function textOf(c: TestCase) {
  if (c.mode !== "script") return `${c.name}\n${c.goal}`;
  const s = scriptOf(c.script);
  return [c.name, s.role, s.first_message, ...s.turns.flatMap((t) => [t, ...t.then]).flatMap((line) => [line.when, line.say])].join("\n");
}

export function CaseList({ suite, onAdd, onOpen, onBuild }: { suite: SuiteDetail; onAdd: () => void; onOpen: (id: number) => void; onBuild: () => void }) {
  const canEdit = useCanEdit();
  const qc = useQueryClient();
  const personas = usePersonas();
  const profiles = useProfiles();
  const metrics = useMetrics();
  const [search, setSearch] = useState("");
  const [mode, setMode] = useState<Mode>("all");
  const [ticked, setTicked] = useState<ReadonlySet<number>>(new Set());
  const [shown, setShown] = useState<ReadonlySet<number>>(new Set());
  const [running, setRunning] = useState<TestCase[] | null>(null);
  if (suite.cases.length === 0) {
    return (
      <div className="card">
        {/* one action: building with AI is a link under it, not a second button of equal weight */}
        <EmptyState title="No cases yet" action={canEdit && <Button onClick={onAdd}>Add test case</Button>}>
          A case says what the customer wants and what a good answer does.
          {canEdit && (
            <>
              {" "}
              Or{" "}
              <Button variant="link" className="h-auto p-0" onClick={onBuild}>
                Build with AI
              </Button>
              .
            </>
          )}
        </EmptyState>
      </div>
    );
  }
  const query = search.trim().toLowerCase();
  const visible = suite.cases.filter((c) => (mode === "all" || c.mode === mode) && textOf(c).toLowerCase().includes(query));
  // only what is on screen runs: a ticked case that the search or the mode hides keeps its tick and stays out
  const picked = visible.filter((c) => ticked.has(c.id));
  const hidden = suite.cases.filter((c) => ticked.has(c.id)).length - picked.length;
  const all = visible.length > 0 && picked.length === visible.length;
  const flip = (set: ReadonlySet<number>, id: number) => new Set(set.has(id) ? [...set].filter((x) => x !== id) : [...set, id]);
  const metricName = (id: number) => metrics.data?.find((m) => m.id === id)?.name ?? `Metric #${id}`;
  const columns = canEdit ? 9 : 7;
  return (
    <TooltipProvider delayDuration={300}>
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <Input type="search" aria-label="Search test cases" placeholder="Search name or text" className="w-full sm:w-64" value={search} onChange={(e) => setSearch(e.target.value)} />
        <Segments
          label="Mode"
          value={mode}
          options={[
            { value: "all", label: "All" },
            { value: "goal", label: "Goal" },
            { value: "script", label: "Script" },
          ]}
          onChange={setMode}
        />
        <span className="flex-1" />
        {canEdit && (
          <>
            <span className="text-[12px] text-muted-foreground">
              {hidden > 0 ? `${plural(hidden, "ticked case")} hidden here will not run.` : picked.length ? "" : "Tick cases to run a selection."}
            </span>
            <Button variant="outline" disabled={!picked.length} onClick={() => setRunning(picked)}>
              <Play aria-hidden />
              {picked.length ? `Run selected (${picked.length})` : "Run selected"}
            </Button>
            <Button variant="outline" onClick={onBuild}>
              <Sparkles aria-hidden />
              Build with AI
            </Button>
            <Button onClick={onAdd}>
              <Plus aria-hidden />
              Add test case
            </Button>
          </>
        )}
      </div>
      {[personas, profiles, metrics].map((q, i) => (
        <ErrorNote key={i} error={q.error} className="mb-3" />
      ))}
      {!visible.length ? (
        <div className="card">
          <EmptyState
            compact
            title="No test case matches"
            action={
              <Button
                variant="outline"
                onClick={() => {
                  setSearch("");
                  setMode("all");
                }}
              >
                Clear filters
              </Button>
            }
          >
            Nothing in this suite fits the search and the mode.
          </EmptyState>
        </div>
      ) : (
        <div className="card tbl-scroll">
          <table className="tbl">
            <thead>
              <tr>
                {canEdit && (
                  <th className="w-10">
                    <Tick label="Select all test cases" checked={all} mixed={!all && picked.length > 0} onChange={() => setTicked(new Set(all ? [...ticked].filter((id) => !visible.some((c) => c.id === id)) : [...ticked, ...visible.map((c) => c.id)]))} />
                  </th>
                )}
                <th className="w-10">
                  <span className="sr-only">Details</span>
                </th>
                <th>Name</th>
                <th>Mode</th>
                <th>Persona</th>
                <th>Test profile</th>
                <th>Language</th>
                <th>Checks</th>
                {canEdit && <th className="text-right!">Actions</th>}
              </tr>
            </thead>
            {visible.map((c, i) => {
              const open = shown.has(c.id);
              const checks = [c.expected_outcome.length && plural(c.expected_outcome.length, "statement"), c.metric_ids.length && plural(c.metric_ids.length, "metric")].filter(Boolean).join(", ");
              // .tbl drops the line under a body's last row, and here every case is a body of its own
              const line = i < visible.length - 1 ? "border-b!" : "";
              const cell = open ? "" : line;
              return (
                <tbody key={c.id} data-testid="case-row" data-id={c.id}>
                  <tr>
                    {canEdit && (
                      <td className={cell}>
                        <Tick label={`Select ${c.name}`} checked={ticked.has(c.id)} onChange={() => setTicked(flip(ticked, c.id))} />
                      </td>
                    )}
                    <td className={cell}>
                      <Button variant="ghost" size="icon" aria-expanded={open} aria-label={`${open ? "Hide" : "Show"} details of ${c.name}`} onClick={() => setShown(flip(shown, c.id))}>
                        <ChevronDown aria-hidden className={open ? "" : "-rotate-90"} />
                      </Button>
                    </td>
                    <td className={`w-full min-w-56 ${cell}`}>
                      {canEdit ? (
                        <Button variant="link" className="h-auto max-w-full justify-start whitespace-normal p-0 text-left" title={c.name} onClick={() => onOpen(c.id)}>
                          <span className="line-clamp-2 min-w-0 [overflow-wrap:anywhere]">{c.name}</span>
                        </Button>
                      ) : (
                        <span className="line-clamp-2 font-medium [overflow-wrap:anywhere]" title={c.name}>
                          {c.name}
                        </span>
                      )}
                    </td>
                    <td className={cell}>{c.mode === "script" ? "Script" : "Goal"}</td>
                    <td className={cell}>
                      <Named id={c.persona_id} list={personas} />
                    </td>
                    <td className={cell}>
                      <Named id={c.profile_id} list={profiles} />
                    </td>
                    <td className={cell}>{languageName(c.language)}</td>
                    <td className={`whitespace-nowrap ${cell}`}>{checks || <span className="text-muted-foreground">None (No verdict)</span>}</td>
                    {canEdit && (
                      <td className={cell}>
                        <div className="flex items-center justify-end gap-0.5">
                          <IconAction label={`Run ${c.name}`} tip="Run" onClick={() => setRunning([c])}>
                            <Play aria-hidden />
                          </IconAction>
                          <IconAction label={`Edit ${c.name}`} tip="Edit" onClick={() => onOpen(c.id)}>
                            <Pencil aria-hidden />
                          </IconAction>
                          <ConfirmDelete what="case" name={c.name} path={`/test-cases/${c.id}`} lost="it is removed from the suite. Past runs keep their results." onDeleted={() => qc.invalidateQueries({ queryKey: suiteKey(suite.id) })} />
                        </div>
                      </td>
                    )}
                  </tr>
                  {open && (
                    <tr>
                      <td colSpan={columns} className={`bg-zinc-50 ${line}`}>
                        <Details c={c} metricName={metricName} />
                      </td>
                    </tr>
                  )}
                </tbody>
              );
            })}
          </table>
        </div>
      )}
      {running && <RunCasesDialog suite={suite} cases={running} onClose={() => setRunning(null)} />}
    </TooltipProvider>
  );
}

function Tick({ label, checked, mixed = false, onChange }: { label: string; checked: boolean; mixed?: boolean; onChange: () => void }) {
  return (
    // ui-ok(raw-element): no checkbox primitive is installed, and the native one has the mixed state
    <input
      type="checkbox"
      aria-label={label}
      className="size-4 cursor-pointer align-middle accent-primary"
      checked={checked}
      ref={(el) => {
        if (el) el.indeterminate = mixed;
      }}
      onChange={onChange}
    />
  );
}

/** "None" only when the case has none: a list that is loading or failed says so. */
function Named({ id, list }: { id: number | null; list: { data?: { id: number; name: string }[]; isError: boolean } }) {
  if (id === null) return <span className="text-muted-foreground">None</span>;
  const name = list.data?.find((x) => x.id === id)?.name;
  if (!name) return <span className="text-muted-foreground">{list.data || list.isError ? "Unknown" : "Loading…"}</span>;
  return (
    <div className="max-w-48 truncate" title={name}>
      {name}
    </div>
  );
}

function IconAction({ label, tip, onClick, children }: { label: string; tip: string; onClick: () => void; children: ReactNode }) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Button variant="ghost" size="icon" aria-label={label} onClick={onClick}>
          {children}
        </Button>
      </TooltipTrigger>
      <TooltipContent>{tip}</TooltipContent>
    </Tooltip>
  );
}

function Details({ c, metricName }: { c: TestCase; metricName: (id: number) => string }) {
  const script = scriptOf(c.script);
  return (
    <dl className="grid max-w-4xl grid-cols-[8.5rem_minmax(0,1fr)] gap-x-4 gap-y-3 py-1.5 text-[13px]">
      {c.mode === "script" ? (
        <Part title="Script">
          {script.role && <p className="mb-2 text-muted-foreground [overflow-wrap:anywhere]">Role: {script.role}</p>}
          <ScriptPreview script={script} />
        </Part>
      ) : (
        <Part title="Instructions">
          <p className="whitespace-pre-wrap [overflow-wrap:anywhere]">{c.goal}</p>
        </Part>
      )}
      <Part title="Expected outcome">
        {c.expected_outcome.length ? (
          <ul className="list-disc pl-4">
            {c.expected_outcome.map((s, i) => (
              <li key={i} className="[overflow-wrap:anywhere]">
                {s}
              </li>
            ))}
          </ul>
        ) : (
          <span className="text-muted-foreground">{c.metric_ids.length ? "No statements." : "None, so it can only end as No verdict."}</span>
        )}
      </Part>
      <Part title="Metrics">{c.metric_ids.length ? c.metric_ids.map(metricName).join(", ") : <span className="text-muted-foreground">None</span>}</Part>
      <Part title="Turns">At most {plural(c.max_turns, "customer turn")}</Part>
      <Part title="Exit phrases">{c.exit_phrases.length ? c.exit_phrases.map((p) => `"${p}"`).join(", ") : <span className="text-muted-foreground">None</span>}</Part>
      <Part title="On transfer">{c.stop_on_transfer ? "The conversation stops" : "The conversation goes on"}</Part>
    </dl>
  );
}

function Part({ title, children }: { title: string; children: ReactNode }) {
  return (
    <>
      <dt className="text-[12px] font-medium text-muted-foreground">{title}</dt>
      <dd className="min-w-0">{children}</dd>
    </>
  );
}
