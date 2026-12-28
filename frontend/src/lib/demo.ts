// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// The demo project: opening one and deleting it, for the first screen, the project switcher and the demo banner.
//
// Both take several requests, during which the open project on the session changes. So they run as one job outside the
// screen that started it: while there is a job, App shows only DemoJobScreen (no page reads or writes a half-made
// project, and the "project switched in another tab" dialog cannot appear), and a finished job loads the app afresh.
import { useSyncExternalStore } from "react";
import { ApiError, del, errorText, get, post } from "./api";
import { authClient, must, mustRead, slugFor } from "./auth";
import { setAgentScope } from "./prefs";
import { PROJECT_CHANGED_TEXT, announceSwitch, expectProject, pinProject } from "./projectTab";

/** `project.settings.demo` in GET /auth/me: set while the open project is a demo. */
export interface DemoSettings {
  version?: number;
  start_call_id?: number | null;
  /** The model that scored the demo's calls. */
  judge?: string | null;
}
/** POST /demo */
interface DemoLoaded {
  calls: number;
  agents: number;
  start_call_id: number;
}

export const demoOf = (project: { settings?: unknown } | null | undefined): DemoSettings | null =>
  (project?.settings as { demo?: DemoSettings } | null | undefined)?.demo ?? null;

/** Was this organization made as a demo? The list answers metadata as JSON text, other calls as an object. */
export function isDemoOrg(org: { metadata?: unknown }): boolean {
  let metadata = org.metadata;
  if (typeof metadata === "string") {
    try {
      metadata = JSON.parse(metadata);
    } catch {
      return false;
    }
  }
  return (metadata as { demo?: unknown } | null | undefined)?.demo === true;
}

/* the running job */

export interface DemoJob {
  action: "create" | "delete";
  /** Null while it runs. */
  error: string | null;
  /** Do again what failed. */
  retry: () => void;
}

let job: DemoJob | null = null;
const listeners = new Set<() => void>();
const setJob = (next: DemoJob | null) => {
  job = next;
  listeners.forEach((fn) => fn());
};
const subscribe = (fn: () => void) => {
  listeners.add(fn);
  return () => listeners.delete(fn);
};
export const useDemoJob = (): DemoJob | null => useSyncExternalStore(subscribe, () => job);

/** Load the app again on whatever project is open now (none: the first screen). */
export function reopenApp(): void {
  setAgentScope(null);
  window.location.replace("/");
}

/** An error whose retry is not the whole job again. */
class StepError extends Error {
  constructor(message: string, readonly retry: () => Promise<void>) {
    super(message);
  }
}

/** Resolves `false` when the job stopped on an error (the banner shows it), otherwise `true`: done, or already running. */
function run(action: DemoJob["action"], steps: () => Promise<void>): Promise<boolean> {
  if (job && job.error === null) return Promise.resolve(true); // a second click while it runs
  const retry = () => void run(action, steps);
  setJob({ action, error: null, retry });
  return steps().then(
    () => {
      reopenApp();
      return true;
    },
    (err) => {
      expectProject(null);
      setJob({ action, error: errorText(err), retry: err instanceof StepError ? () => void run(action, err.retry) : retry });
      return false;
    },
  );
}

/* steps */

/** Delete the organization. One that is already gone (the answer got lost) counts as deleted. */
async function deleteOrg(id: string): Promise<void> {
  try {
    await must(authClient.organization.delete({ organizationId: id }));
  } catch (err) {
    const left = await mustRead(authClient.organization.list()).catch(() => null);
    if (!left || left.some((o) => o.id === id)) throw err;
  }
}

/** Open a project after the demo is gone. If that fails, the first screen lists the projects to pick from. */
const openOrg = (id: string) => must(authClient.organization.setActive({ organizationId: id })).catch(() => null);

/** Make a demo project and open it. `previous`: the project open now, to go back to if the demo cannot be loaded. */
export function createDemo(previous: string | null): Promise<boolean> {
  return run("create", async () => {
    expectProject(true);
    const org = await must(authClient.organization.create({ name: "Demo project", slug: slugFor("demo"), metadata: { demo: true } }));
    pinProject({ id: org.id, name: org.name }); // POST /demo must carry the new project's id, not the previous one's
    try {
      await post<DemoLoaded>("/demo");
    } catch (err) {
      const reason = errorText(err);
      const undo = async () => {
        await del("/demo").catch(() => null); // it may have loaded although the answer got lost
        await deleteOrg(org.id);
        if (previous) await openOrg(previous);
      };
      try {
        await undo();
      } catch (undoErr) {
        throw new StepError(`${reason}\n\nThe empty demo project could not be removed: ${errorText(undoErr)}. Try again removes it.`, undo);
      }
      throw err;
    }
    announceSwitch(org.id);
  });
}

/** Delete the open demo project `orgId` with everything in it, then open another project if there is one. */
export function deleteDemo(orgId: string): Promise<boolean> {
  const removeProject = async () => {
    try {
      await deleteOrg(orgId);
    } catch (err) {
      throw new StepError(`The demo data is deleted, but the empty project could not be removed: ${errorText(err)}`, removeProject);
    }
    const rest = await mustRead(authClient.organization.list()).catch(() => null);
    const next = rest?.[0]?.id;
    if (next) await openOrg(next);
    announceSwitch(next ?? "");
  };
  return run("delete", async () => {
    try {
      await del("/demo");
    } catch (err) {
      // 409 also means the data went in an earlier try; then only the project is left to remove
      if (!(err instanceof ApiError) || err.status !== 409 || err.message.startsWith(PROJECT_CHANGED_TEXT)) throw err;
      const me = await get<{ project: { settings?: unknown } }>("/auth/me");
      if (demoOf(me.project)) throw err;
    }
    await removeProject();
  });
}
