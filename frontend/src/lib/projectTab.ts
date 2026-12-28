// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// the open project lives on the login session, which every tab of the browser shares. This tab remembers which
// project it is showing; when the session's project is no longer that one (someone switched in another tab or on
// another device), the app blocks the tab until the user picks one, instead of silently reading and writing the other.
import { useEffect } from "react";
import { authClient, must } from "./auth";

export interface TabProject {
  id: string;
  name: string;
}

/** The message the API answers (409) when a write comes from a tab whose project is no longer the open one. */
export const PROJECT_CHANGED_TEXT = "Project changed in another tab";
const CONFLICT_EVENT = "vb-project-conflict";
const CHANNEL = "voicebench-project";

let shown: TabProject | null = null;
// Set just before this tab switches (or creates) a project itself, so the new project is not taken for someone else's
// switch. `true` stands for a project that does not exist yet (the id comes back from the create call).
let expected: string | true | null = null;
let channel: BroadcastChannel | null = null;

/** The project this tab is showing: sent as X-Project-Id so the API can refuse a write meant for another project. */
export const shownProject = (): TabProject | null => shown;
export const shownProjectId = (): string | null => shown?.id ?? null;
export const pinProject = (p: TabProject | null): void => {
  shown = p;
  expected = null;
};
export const expectProject = (id: string | true | null): void => {
  expected = id;
};

/** Is the session's project `orgId` not the one this tab shows, and not one this tab just switched to itself? */
export function isStale(orgId: string | null | undefined): boolean {
  return !!(orgId && shown && shown.id !== orgId && expected !== true && expected !== orgId);
}

function chan(): BroadcastChannel | null {
  if (channel === null && typeof BroadcastChannel !== "undefined") channel = new BroadcastChannel(CHANNEL);
  return channel;
}

/** Tell the other tabs of this browser that the project changed (a channel never delivers to its own tab). */
export function announceSwitch(orgId: string): void {
  chan()?.postMessage({ orgId });
}

/** Open a project on the session from this tab: the other tabs are told, this one does not warn itself. */
export async function setActiveProject(orgId: string): Promise<void> {
  expectProject(orgId);
  try {
    await must(authClient.organization.setActive({ organizationId: orgId }));
  } catch (err) {
    expectProject(null);
    throw err;
  }
  announceSwitch(orgId);
}

/** Ask the auth server who is signed in and which project is open (the session hook then updates). */
const recheck = () => authClient.$store.notify("$sessionSignal");
/** Another tab switched, made or deleted a project: the list of projects may have changed too. */
const recheckAll = () => {
  recheck();
  authClient.$store.notify("$listOrg");
};

/**
 * Keeps the tab's pinned project and re-reads the session at the moments it may have changed elsewhere: when another
 * tab says so, when this tab becomes visible or gets focus, and when the API refused a write with a 409. No polling.
 */
export function useProjectTab(orgId: string | undefined, orgName: string | undefined): void {
  useEffect(() => {
    if (!orgId) {
      pinProject(null); // signed out, or no project yet: the next one opened is this tab's
      return;
    }
    if (!shown) pinProject({ id: orgId, name: orgName ?? "" });
    else if (shown.id === orgId || expected === true || expected === orgId) pinProject({ id: orgId, name: orgName ?? shown.name });
  }, [orgId, orgName]);

  useEffect(() => {
    const onVisible = () => document.visibilityState === "visible" && recheck();
    const ch = chan();
    ch?.addEventListener("message", recheckAll);
    document.addEventListener("visibilitychange", onVisible);
    window.addEventListener("focus", recheck);
    window.addEventListener(CONFLICT_EVENT, recheck);
    return () => {
      ch?.removeEventListener("message", recheckAll);
      document.removeEventListener("visibilitychange", onVisible);
      window.removeEventListener("focus", recheck);
      window.removeEventListener(CONFLICT_EVENT, recheck);
    };
  }, []);
}

/** The API refused a write because the open project is not the one this tab shows: find out and warn. */
export function reportProjectConflict(): void {
  window.dispatchEvent(new Event(CONFLICT_EVENT));
}
