// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useParams } from "react-router-dom";
import { RunView } from "../components/test-suites/RunView";
import { NotFoundState, Page, QueryState, TableSkeleton, parseRouteId } from "../components/ui";
import { useRun } from "../lib/testSuites";

const BACK = { to: "/test-suites/runs", label: "Runs" };

export default function TestRun() {
  const id = parseRouteId(useParams().id);
  return <Page>{id === null ? <NotFoundState what="Run" back={BACK} /> : <Loaded key={id} id={id} />}</Page>;
}

function Loaded({ id }: { id: number }) {
  const run = useRun(id);
  return (
    <QueryState query={run} skeleton={<TableSkeleton rows={5} columns={3} />} notFound={<NotFoundState what="Run" back={BACK} />}>
      {(r) => <RunView run={r} />}
    </QueryState>
  );
}
