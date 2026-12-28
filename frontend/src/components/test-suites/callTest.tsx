// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// The conversation page of a test conversation: the verdict and checks of its result, read from its test run.
import { Button } from "@/components/ui/button";
import { useFeatures } from "../../lib/features";
import { type Result, useRun } from "../../lib/testSuites";
import type { CallDetail } from "../../lib/types";
import { ErrorNote, isNotFound, Skeleton } from "../ui";
import { CheckList, whyResult } from "./CheckList";
import { ResultPill } from "./status";
import { WhoChips } from "./WhoChips";

export interface TestCall {
  runId: number;
  pending: boolean;
  /** The run is gone, or no longer holds this result. */
  deleted: boolean;
  error: unknown;
  result: Result | undefined;
  retry: () => unknown;
}

/** Null for any other conversation, and with test suites switched off. Only the environment says it is a test. */
export function useTestCall(call: CallDetail | undefined): TestCall | null {
  const features = useFeatures();
  const runId = call?.environment === "test" ? Number(call.metadata?.test_run_id) || null : null;
  // as everywhere, a feature list that cannot be read hides nothing; one still loading is waited for
  const applies = runId !== null && (features.data?.enabled.includes("test_suites") ?? true);
  const run = useRun(runId ?? 0, applies && !features.isPending);
  if (!applies) return null;
  const result = run.data?.results.find((r) => r.id === Number(call?.metadata?.test_result_id));
  const deleted = isNotFound(run.error) || (!!run.data && !result);
  return { runId, pending: run.isPending, deleted, error: result || deleted ? null : run.error, result: deleted ? undefined : result, retry: run.refetch };
}

export function TestVerdict({ test }: { test: TestCall }) {
  if (test.pending)
    return (
      <span role="status" aria-label="Loading the test verdict">
        <Skeleton className="block h-[22px] w-20" />
      </span>
    );
  if (!test.result) return null;
  return (
    <span data-testid="call-test-verdict" data-status={test.result.status} className="inline-flex">
      <ResultPill status={test.result.status} />
    </span>
  );
}

export function TestResultPanel({ test }: { test: TestCall }) {
  const { result } = test;
  const reason = result ? whyResult(result) : "";
  return (
    <section data-testid="test-result-panel" aria-labelledby="test-result-title" className="card">
      <header className="border-b border-line px-4 py-2.5">
        <h2 id="test-result-title" className="text-[15px] font-semibold">
          Test result
        </h2>
        {result && <p className="break-words text-[12.5px] text-muted-foreground">{result.case_name}</p>}
      </header>
      <div className="px-4 py-3">
        {result ? (
          <>
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
              <ResultPill status={result.status} />
              <WhoChips persona={result.persona_name} profile={result.profile_name} />
            </div>
            {reason && <p className="mt-1.5 break-words text-[12.5px] text-muted-foreground">{reason}</p>}
            <CheckList checks={result.checks} />
          </>
        ) : test.deleted ? (
          <p className="text-[13px] text-muted-foreground">The test run was deleted</p>
        ) : test.error ? (
          <>
            <ErrorNote error={test.error} />
            <Button size="sm" variant="outline" className="mt-2" onClick={() => test.retry()}>
              Retry
            </Button>
          </>
        ) : (
          <div role="status" aria-label="Loading" className="space-y-2">
            <Skeleton className="block h-[22px] w-24" />
            <Skeleton className="block w-full" />
            <Skeleton className="block w-3/4" />
          </div>
        )}
      </div>
    </section>
  );
}
