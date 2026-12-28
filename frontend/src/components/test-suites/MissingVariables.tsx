// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// Why a run did not start: one row per case and test profile, however many variables it lacks.
import { ApiError } from "../../lib/api";
import type { MissingVariable } from "../../lib/testSuites";
import { Notice } from "../ui";

/** The rows of a launch refused for missing variables, or null for any other refusal. */
export function missingOf(error: unknown): MissingVariable[] | null {
  const detail = error instanceof ApiError ? (error.detail as { code?: string; missing?: MissingVariable[] } | undefined) : undefined;
  return detail?.code === "missing_variables" ? (detail.missing ?? []) : null;
}

export function MissingVariables({ rows }: { rows: MissingVariable[] }) {
  const cells = new Map<string, MissingVariable[]>();
  for (const m of rows) {
    const key = `${m.case_id}:${m.profile_id ?? ""}`;
    cells.set(key, [...(cells.get(key) ?? []), m]);
  }
  return (
    <div data-testid="missing-variables" role="alert">
      <Notice tone="amber">Nothing was started. These variables have no value: add them to the test profile, or pick another one.</Notice>
      {/* reachable by keyboard, so a long list can be scrolled without a mouse */}
      <ul tabIndex={0} aria-label="Missing variables" className="mt-2 max-h-40 divide-y divide-line overflow-y-auto rounded-lg border border-line text-[12.5px] outline-none focus-visible:ring-2 focus-visible:ring-ring">
        {[...cells].map(([key, cell]) => (
          <li key={key} className="px-2.5 py-1.5">
            <div className="flex flex-wrap gap-x-2.5 gap-y-0.5">
              {cell.map((m) => (
                <code key={m.field} className="break-all font-mono text-[12px] font-semibold">
                  {m.field}
                </code>
              ))}
            </div>
            <div className="break-words text-muted-foreground">
              Case: {cell[0].case_name}. Profile: {cell[0].profile_name ?? "none"}.
            </div>
          </li>
        ))}
      </ul>
    </div>
  );
}
