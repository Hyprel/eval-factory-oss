// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// One suite: its cases, and in its place the case editor (?case=) or AI mode (?view=builder).
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { BuilderPanel } from "../components/test-suites/BuilderPanel";
import { CaseEditor } from "../components/test-suites/CaseEditor";
import { CaseList } from "../components/test-suites/CaseList";
import { RunDialog } from "../components/test-suites/RunDialog";
import { SuiteDialog } from "../components/test-suites/SuiteDialog";
import { ConfirmDelete } from "../components/test-suites/ConfirmDelete";
import { RunCounts, RunStatusPill } from "../components/test-suites/status";
import { NotFoundState, Page, PageHeader, QueryState, TableSkeleton, parseRouteId } from "../components/ui";
import { useCanEdit } from "../lib/auth";
import { fmtRelative } from "../lib/format";
import { type SuiteDetail, useSuite } from "../lib/testSuites";

const BACK = { to: "/test-suites", label: "Test suites" };

export default function TestSuite() {
  const id = parseRouteId(useParams().id);
  return <Page>{id === null ? <NotFoundState what="Test suite" back={BACK} /> : <Loaded key={id} id={id} />}</Page>;
}

function Loaded({ id }: { id: number }) {
  const suite = useSuite(id);
  return (
    <QueryState query={suite} skeleton={<TableSkeleton rows={4} columns={4} />} notFound={<NotFoundState what="Test suite" back={BACK} />}>
      {(s) => <SuiteView suite={s} />}
    </QueryState>
  );
}

function SuiteView({ suite }: { suite: SuiteDetail }) {
  const canEdit = useCanEdit();
  const qc = useQueryClient();
  const navigate = useNavigate();
  const [params, setParams] = useSearchParams();
  const [running, setRunning] = useState(false);
  const [editing, setEditing] = useState(false);
  const asked = params.get("case");
  const open = asked === "new" ? null : suite.cases.find((c) => String(c.id) === asked);
  const openCase = (caseId: number | "new") => setParams({ case: String(caseId) });
  const close = () => setParams({});

  if (canEdit && (asked === "new" || open)) return <CaseEditor key={asked} suite={suite} testCase={open ?? undefined} onClose={close} />;
  if (canEdit && params.get("view") === "builder") return <BuilderPanel suite={suite} onClose={close} />;

  const last = suite.last_run;
  return (
    <>
      <PageHeader
        kicker="Test suite"
        back={BACK}
        title={<span className="break-words">{suite.name}</span>}
        docTitle={suite.name}
        subtitle={
          <>
            Tests{" "}
            <Link to={`/agents/${suite.agent_id}?tab=setup`} className="text-link hover:underline">
              {suite.agent_name}
            </Link>
            .{suite.description ? ` ${suite.description}` : ""}
          </>
        }
        actions={
          canEdit && (
            <>
              <Button variant="ghost" size="sm" onClick={() => setEditing(true)}>
                Edit
              </Button>
              <ConfirmDelete
                what="suite"
                name={suite.name}
                path={`/test-suites/${suite.id}`}
                lost="its cases, runs and results are deleted. The test conversations stay."
                onDeleted={() => {
                  qc.removeQueries({ queryKey: ["test-suites", suite.id] });
                  void qc.invalidateQueries({ queryKey: ["test-suites"], exact: true });
                  navigate("/test-suites");
                }}
              />
              {suite.cases.length > 0 && (
                <Button variant="outline" onClick={() => setRunning(true)}>
                  Run suite
                </Button>
              )}
            </>
          )
        }
      />
      {last && (
        <p className="-mt-3 mb-4 flex flex-wrap items-center gap-x-2 gap-y-1 text-[12.5px] text-muted-foreground">
          <Link to={`/test-suites/runs/${last.id}`} className="text-link hover:underline">
            Last run {fmtRelative(last.created_at)}
          </Link>
          <RunStatusPill status={last.status} />
          <RunCounts counts={last.counts} />
          <Link to={`/test-suites/runs?suite_id=${suite.id}`} className="text-link hover:underline">
            All runs
          </Link>
        </p>
      )}
      <CaseList suite={suite} onAdd={() => openCase("new")} onOpen={openCase} onBuild={() => setParams({ view: "builder" })} />
      {running && <RunDialog suite={suite} onClose={() => setRunning(false)} />}
      {editing && <SuiteDialog suite={suite} onClose={() => setEditing(false)} />}
    </>
  );
}
