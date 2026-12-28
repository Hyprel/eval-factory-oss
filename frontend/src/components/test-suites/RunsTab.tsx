// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import type { ReactNode } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { fmtDateTime } from "../../lib/format";
import { useRuns } from "../../lib/testSuites";
import { EmptyState, QueryState, TableSkeleton } from "../ui";
import { ChannelPill, ModePill, RunCounts, RunStatusPill } from "./status";
import { TabHeader } from "./TabHeader";

export function RunsTab({ tabs }: { tabs: ReactNode }) {
  const [params] = useSearchParams();
  const suiteId = Number(params.get("suite_id")) || undefined;
  const runs = useRuns(suiteId);
  return (
    <>
      <TabHeader tabs={tabs} about="Every run of every suite, newest first." />
      {suiteId && (
        <p className="mb-3 text-[12.5px] text-muted-foreground">
          Showing the runs of {runs.data?.[0]?.suite_name ?? "one suite"}.{" "}
          <Link to="/test-suites/runs" className="text-link underline">
            Show all runs
          </Link>
        </p>
      )}
      <div className="card">
        <QueryState query={runs} skeleton={<TableSkeleton rows={5} columns={5} />}>
          {(list) =>
            list.length === 0 ? (
              <EmptyState
                title="No runs yet"
                action={
                  <Button asChild>
                    <Link to={suiteId ? `/test-suites/${suiteId}` : "/test-suites"}>{suiteId ? "Open the suite" : "Go to suites"}</Link>
                  </Button>
                }
              >
                A run is one pass of a suite's cases against its agent. Start one from a suite.
              </EmptyState>
            ) : (
              <div className="tbl-scroll">
                <table className="tbl">
                  <thead>
                    <tr>
                      <th>Started</th>
                      <th>Suite</th>
                      <th>Mode</th>
                      <th>Status</th>
                      <th>Results</th>
                      <th className="text-right">Conversations</th>
                    </tr>
                  </thead>
                  <tbody>
                    {list.map((r) => (
                      <tr key={r.id} data-testid="run-row" data-id={r.id}>
                        <td className="whitespace-nowrap">
                          <Link to={`/test-suites/runs/${r.id}`} className="font-medium text-link hover:underline">
                            {fmtDateTime(r.created_at)}
                          </Link>
                        </td>
                        <td className="max-w-[280px] break-words">{r.suite_name}</td>
                        <td>
                          <span className="flex flex-wrap gap-1.5">
                            <ModePill mode={r.execution_mode} />
                            <ChannelPill channel={r.channel} />
                          </span>
                        </td>
                        <td>
                          <RunStatusPill status={r.status} />
                        </td>
                        <td>
                          <RunCounts counts={r.counts} />
                        </td>
                        <td className="text-right tnum">{r.total}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )
          }
        </QueryState>
      </div>
    </>
  );
}
