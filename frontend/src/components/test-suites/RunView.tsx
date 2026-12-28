// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useState } from "react";
import { Link } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { fmtDateTime, plural } from "../../lib/format";
import { isActive, PROMPT_SIMULATION_NOTE, type Result, type RunDetail } from "../../lib/testSuites";
import { EmptyState, ErrorNote, Notice, PageHeader } from "../ui";
import { ResultRow } from "./ResultRow";
import { Breakdown, type Filters, matches, NO_FILTERS, RunFilters } from "./RunFilters";
import { ChannelPill, ModePill, RunCounts, RunStatusPill } from "./status";

/** The results of one case stand together, in the order the run started them. */
function byCase(results: Result[]): Result[][] {
  const groups = new Map<string, Result[]>();
  for (const r of [...results].sort((a, b) => a.position - b.position)) {
    const key = r.case_id === null ? `name:${r.case_name}` : String(r.case_id);
    groups.set(key, [...(groups.get(key) ?? []), r]);
  }
  return [...groups.values()];
}

export function RunView({ run }: { run: RunDetail }) {
  const finished = run.results.filter((r) => r.status !== "queued" && r.status !== "running").length;
  const total = run.total || run.results.length;
  const [filters, setFilters] = useState<Filters>(NO_FILTERS);
  const shown = byCase(run.results).filter((group) => group.some((r) => matches(r, filters)));
  return (
    <>
      <PageHeader
        kicker="Test run"
        back={{ to: "/test-suites/runs", label: "Runs" }}
        title={<span className="break-words">Run of {run.suite_name}</span>}
        docTitle={`Run of ${run.suite_name}`}
        badge={
          <span className="flex flex-wrap gap-1.5">
            <ModePill mode={run.execution_mode} testId="run-mode" />
            <ChannelPill channel={run.channel} />
            <RunStatusPill status={run.status} />
          </span>
        }
        subtitle={`Started ${fmtDateTime(run.started_at ?? run.created_at)}${run.finished_at ? `, finished ${fmtDateTime(run.finished_at)}` : ""}.`}
        actions={
          <Button asChild variant="outline">
            <Link to={`/test-suites/${run.suite_id}`}>Open suite</Link>
          </Button>
        }
      />
      {run.execution_mode === "prompt_simulation" && (
        <Notice tone="amber" className="mb-3">
          {PROMPT_SIMULATION_NOTE}
        </Notice>
      )}
      <ErrorNote error={run.error} className="mb-3" />
      <div data-testid="run-progress" role="status" className="card mb-4 p-4">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <span className="text-[13px] font-medium">
            {finished} of {plural(total, "conversation")} finished{isActive(run.status) ? ". This page updates by itself." : "."}
          </span>
          <span className="text-[13px]">
            <RunCounts counts={run.counts} />
          </span>
        </div>
        <div aria-hidden className="mt-2 h-1.5 overflow-hidden rounded-full bg-secondary">
          <div className="h-full bg-primary" style={{ width: `${total ? (finished / total) * 100 : 0}%` }} />
        </div>
      </div>
      {run.results.length === 0 ? (
        <div className="card">
          <EmptyState
            title="No conversations in this run"
            action={
              <Button asChild>
                <Link to={`/test-suites/${run.suite_id}`}>Open the suite</Link>
              </Button>
            }
          />
        </div>
      ) : (
        <>
          <Breakdown results={run.results} />
          <RunFilters results={run.results} filters={filters} onChange={setFilters} />
          {shown.length === 0 && (
            <div className="card">
              <EmptyState compact title="No conversations match these filters" action={<Button variant="outline" onClick={() => setFilters(NO_FILTERS)}>Clear filters</Button>} />
            </div>
          )}
          <div className="space-y-4">
            {shown.map((group) => (
              <section key={group[0].id} className="card">
                <header className="flex flex-wrap items-baseline justify-between gap-2 border-b border-line px-4 py-2.5">
                  <h2 className="min-w-0 break-words text-[15px] font-semibold">{group[0].case_name}</h2>
                  {group.length > 1 && (
                    <span className="text-[12.5px] text-muted-foreground tnum">
                      {group.filter((r) => r.status === "pass").length}/{group.length} passed
                    </span>
                  )}
                </header>
                <ul>
                  {group.filter((r) => matches(r, filters)).map((r) => (
                    <ResultRow key={r.id} result={r} repeated={group.some((o) => o.repeat > 1)} />
                  ))}
                </ul>
              </section>
            ))}
          </div>
        </>
      )}
    </>
  );
}
