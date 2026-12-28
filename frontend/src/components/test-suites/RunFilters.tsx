// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// A run's matrix: which rows to show (several of one group are "or", groups are "and") and the pass count of each
// persona and test profile.
import { Button } from "@/components/ui/button";
import type { Result, ResultStatus } from "../../lib/testSuites";
import { personName } from "./WhoChips";

export type Filters = { status: string[]; persona: string[]; profile: string[] };
export const NO_FILTERS: Filters = { status: [], persona: [], profile: [] };

const KINDS = [
  { kind: "persona", field: "persona_name", title: "Persona" },
  { kind: "profile", field: "profile_name", title: "Test profile" },
] as const;

const STATUS_LABEL: Record<ResultStatus, string> = { pass: "Passed", fail: "Failed", inconclusive: "Inconclusive", no_verdict: "No verdict", running: "Running", queued: "Queued" };

const allows = (chosen: string[], value: string) => chosen.length === 0 || chosen.includes(value);
export const matches = (r: Result, f: Filters) => allows(f.status, r.status) && allows(f.persona, r.persona_name) && allows(f.profile, r.profile_name);

const namesOf = (results: Result[], field: "persona_name" | "profile_name") => [...new Set([...results].sort((a, b) => a.position - b.position).map((r) => r[field]))];

export function RunFilters({ results, filters, onChange }: { results: Result[]; filters: Filters; onChange: (f: Filters) => void }) {
  // a status that is chosen keeps its button when the last row leaves it, or it could not be switched off
  const statuses = (Object.keys(STATUS_LABEL) as ResultStatus[]).filter((s) => filters.status.includes(s) || results.some((r) => r.status === s));
  const groups = [
    { kind: "status" as const, title: "Status", options: statuses.map((s) => ({ value: s as string, label: STATUS_LABEL[s] })) },
    ...KINDS.map((k) => ({ kind: k.kind, title: k.title, options: namesOf(results, k.field).map((n) => ({ value: n, label: personName(n) })) })).filter((g) => g.options.length > 1),
  ];
  const toggle = (kind: keyof Filters, value: string) => onChange({ ...filters, [kind]: filters[kind].includes(value) ? filters[kind].filter((v) => v !== value) : [...filters[kind], value] });
  return (
    <div className="mb-4 space-y-2">
      {groups.map((g) => (
        <div key={g.kind} data-testid={`filter-${g.kind}`} role="group" aria-label={`Filter by ${g.title.toLowerCase()}`} className="flex flex-wrap items-center gap-1.5">
          <span aria-hidden className="w-24 shrink-0 text-[12.5px] font-medium text-muted-foreground">
            {g.title}
          </span>
          {g.options.map((o) => {
            const on = filters[g.kind].includes(o.value);
            return (
              <Button key={o.value} size="sm" variant={on ? "default" : "outline"} aria-pressed={on} className="h-auto min-h-7 max-w-full whitespace-normal break-words py-1 text-left" onClick={() => toggle(g.kind, o.value)}>
                {o.label}
              </Button>
            );
          })}
        </div>
      ))}
    </div>
  );
}

/** Over every conversation of a name, whatever is filtered. Only a pass counts as passed. */
export function Breakdown({ results }: { results: Result[] }) {
  const groups = KINDS.map((k) => ({ ...k, names: namesOf(results, k.field) })).filter((g) => g.names.length > 1);
  if (!groups.length) return null;
  return (
    <div data-testid="breakdown" className="card mb-4 grid gap-x-8 gap-y-4 p-4 sm:grid-cols-2">
      {groups.map((g) => (
        <div key={g.kind} className="min-w-0">
          <h2 className="mb-1.5 text-[13px] font-semibold">By {g.title.toLowerCase()}</h2>
          <ul className="space-y-1">
            {g.names.map((name) => {
              const own = results.filter((r) => r[g.field] === name);
              return (
                <li key={name} data-testid="breakdown-row" data-kind={g.kind} data-name={name} className="flex items-baseline justify-between gap-3 text-[13px]">
                  <span className="min-w-0 break-words">{personName(name)}</span>{" "}
                  <span className="shrink-0 text-muted-foreground tnum">
                    {own.filter((r) => r.status === "pass").length}/{own.length} passed
                  </span>
                </li>
              );
            })}
          </ul>
        </div>
      ))}
    </div>
  );
}
