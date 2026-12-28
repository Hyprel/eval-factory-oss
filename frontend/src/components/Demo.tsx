// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { FlaskConical } from "lucide-react";
import { Link } from "react-router-dom";
import { authClient, useCanEdit, useSession } from "../lib/auth";
import { type DemoJob, deleteDemo, demoOf, isDemoOrg, reopenApp } from "../lib/demo";
import { useFeature } from "../lib/features";
import { useMe } from "../lib/hooks";
import { AuthCard } from "../pages/Onboarding";
import { Button, ErrorNote, Loading } from "./ui";

/** The whole screen while a demo project is being made or deleted, and what went wrong if it was not. */
export function DemoJobScreen({ job }: { job: DemoJob }) {
  const creating = job.action === "create";
  if (job.error === null) {
    return (
      <div data-testid="demo-job" className="flex min-h-screen items-center justify-center bg-canvas">
        <Loading label={creating ? "Preparing the demo project" : "Deleting the demo project"} />
      </div>
    );
  }
  return (
    <AuthCard kicker="Demo project" title={creating ? "The demo could not be opened" : "The demo could not be deleted"}>
      <ErrorNote error={job.error} />
      <div className="flex justify-end gap-2">
        <Button data-testid="demo-job-back" onClick={reopenApp}>
          Back
        </Button>
        <Button variant="primary" autoFocus data-testid="demo-job-retry" onClick={job.retry}>
          Try again
        </Button>
      </div>
    </AuthCard>
  );
}

const LINK = "rounded-sm font-medium underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-500";
const ACTION = `inline-flex items-center max-sm:min-h-[24px] ${LINK}`;

/**
 * On every page of a demo project: what it is and the ways out. `null` in any other project, so the shell can show
 * its missing-keys banner instead. A demo whose data is gone (deleting it stopped half-way) still offers Delete.
 */
export function useDemoBanner(onCreateOwn: () => void) {
  const me = useMe();
  const session = useSession();
  const canEdit = useCanEdit();
  const orgs = authClient.useListOrganizations();
  const conversations = useFeature("conversations");
  const orgId = session.data?.organization?.id;
  const demo = demoOf(me.data?.project);
  const emptied = !demo && !!me.data && (orgs.data ?? []).some((o) => o.id === orgId && isDemoOrg(o));
  if (!demo && !emptied) return null;

  const onDelete = () => {
    if (orgId && window.confirm("Delete the demo project? Everything in it is deleted for good, including anything you added. Your other projects are not touched.")) deleteDemo(orgId);
  };
  return (
    <div data-testid="demo-banner" role="region" aria-label="Demo project" className="flex flex-wrap items-center gap-x-4 gap-y-1 border-b border-sky-200 bg-sky-50 px-6 py-2 text-[12.5px] text-sky-900 max-sm:px-4">
      <span className="flex min-w-0 flex-1 basis-72 items-start gap-2">
        <FlaskConical className="mt-[3px] h-3.5 w-3.5 shrink-0" aria-hidden="true" />
        <span className="min-w-0">
          {demo ? (
            <>
              Demo data, scored in advance{demo.judge ? ` with ${demo.judge}` : ""}.
              {canEdit && (
                <>
                  {" "}
                  Adding calls or scoring again needs{" "}
                  <Link to="/settings/credentials" className={LINK}>
                    your own AI key
                  </Link>
                  .
                </>
              )}
            </>
          ) : (
            "This demo project has no demo data."
          )}
        </span>
      </span>
      <span className="flex flex-wrap items-center gap-x-4 gap-y-1">
        {conversations && demo?.start_call_id && (
          <Link to={`/calls/${demo.start_call_id}`} data-testid="demo-start" className={ACTION}>
            See a failed call
          </Link>
        )}
        {canEdit && (
          <>
            <button type="button" data-testid="demo-create-own" onClick={onCreateOwn} className={ACTION}>
              Create your own project
            </button>
            <button type="button" data-testid="demo-delete" onClick={onDelete} className={ACTION}>
              Delete demo
            </button>
          </>
        )}
      </span>
    </div>
  );
}
