// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { type ReactNode, useState } from "react";
import { Link } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { useCanEdit } from "../../lib/auth";
import { fmtRelative } from "../../lib/format";
import { useSuites } from "../../lib/testSuites";
import { EmptyState, QueryState, TableSkeleton } from "../ui";
import { SuiteDialog } from "./SuiteDialog";
import { RunCounts } from "./status";
import { TabHeader } from "./TabHeader";

export function SuitesTab({ tabs }: { tabs: ReactNode }) {
  const suites = useSuites();
  const canEdit = useCanEdit();
  const [creating, setCreating] = useState(false);
  const create = canEdit && <Button onClick={() => setCreating(true)}>New suite</Button>;
  return (
    <>
      <TabHeader tabs={tabs} about="Simulated customers talk to an agent before release, and each conversation gets a verdict." actions={suites.data?.length ? create : undefined} />
      <div className="card">
        <QueryState query={suites} skeleton={<TableSkeleton rows={4} columns={4} />}>
          {(list) =>
            list.length === 0 ? (
              <EmptyState title="No test suites yet" action={create}>
                A suite is a set of cases for one agent: what the customer wants and what a good answer does.
              </EmptyState>
            ) : (
              <div className="tbl-scroll">
                <table className="tbl">
                  <thead>
                    <tr>
                      <th>Suite</th>
                      <th>Agent</th>
                      <th className="text-right">Cases</th>
                      <th>Last run</th>
                    </tr>
                  </thead>
                  <tbody>
                    {list.map((s) => (
                      <tr key={s.id} data-testid="suite-row" data-id={s.id}>
                        <td className="max-w-[360px]">
                          <Link to={`/test-suites/${s.id}`} className="block break-words font-medium text-link hover:underline">
                            {s.name}
                          </Link>
                          {s.description && <div className="truncate text-[12px] text-muted-foreground">{s.description}</div>}
                        </td>
                        <td className="max-w-[220px] break-words">{s.agent_name}</td>
                        <td className="text-right tnum">{s.case_count}</td>
                        <td>
                          {s.last_run ? (
                            <>
                              <Link to={`/test-suites/runs/${s.last_run.id}`} className="text-link hover:underline">
                                {fmtRelative(s.last_run.created_at)}
                              </Link>
                              <div className="text-[12px]">
                                <RunCounts counts={s.last_run.counts} />
                              </div>
                            </>
                          ) : (
                            <span className="text-muted-foreground">Not run yet</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )
          }
        </QueryState>
      </div>
      {creating && <SuiteDialog onClose={() => setCreating(false)} />}
    </>
  );
}
