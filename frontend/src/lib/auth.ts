// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// Better Auth client: sign-in, two-factor, projects (organizations), members and invitations, all under /api/auth.
import { organizationClient, twoFactorClient } from "better-auth/client/plugins";
import { createAccessControl } from "better-auth/plugins/access";
import { adminAc, defaultStatements } from "better-auth/plugins/organization/access";
import { createAuthClient } from "better-auth/react";
import { useSyncExternalStore } from "react";
import type { AuthStatus } from "./types";

// Names the two roles for the client's types; what each may do is decided by the auth server.
const ac = createAccessControl(defaultStatements);
const roles = { admin: ac.newRole(adminAc.statements), viewer: ac.newRole({}) };

export const authClient = createAuthClient({ plugins: [organizationClient({ ac, roles }), twoFactorClient()] });

export type Role = "admin" | "viewer";

export const ROLES: Role[] = ["viewer", "admin"];
export const ROLE_LABEL: Record<Role, string> = { admin: "Admin", viewer: "Viewer" };
export const ROLE_HELP: Record<Role, string> = {
  admin: "Can change everything: agents, metrics, keys, settings and members.",
  viewer: "Can look at everything in the project, but change nothing.",
};
/** A role for people to read; one this version does not know is shown as it is. */
export const roleLabel = (role: string) => (role in ROLE_LABEL ? ROLE_LABEL[role as Role] : role);

/** get-session as the auth server answers it: the user, plus their role in the open project and its name. */
export interface SessionData {
  user: { id: string; email: string; name: string; twoFactorEnabled?: boolean | null };
  session: { activeOrganizationId?: string | null };
  role: Role | null;
  organization: { id: string; name: string; slug: string } | null;
}

export function useSession() {
  const s = authClient.useSession();
  return { ...s, data: s.data as unknown as SessionData | null };
}

/** The API answered 401: forget the session so the app redirects to /login. A refetch would not do, since
 * Better Auth keeps the old session when get-session fails with anything but a 401. */
export function dropSession(): void {
  const s = authClient.$store.atoms.session;
  s.set({ ...s.get(), data: null, error: null, isPending: false });
}

/** What the sign-in service refused; `code` names the reason, e.g. "SETUP_CODE_REQUIRED". */
export class AuthError extends Error {
  constructor(message: string, readonly code?: string) {
    super(message);
    this.name = "AuthError";
  }
}

type AuthAnswer<T> = Promise<{ data: T | null; error: { message?: string; statusText?: string; status?: number; code?: string } | null }>;

async function answer<T>(call: AuthAnswer<T>, onForbidden: () => void): Promise<T> {
  const { data, error } = await call;
  if (!error) return data as T;
  if (error.status === 403) onForbidden();
  throw new AuthError(error.message || error.statusText || "The sign-in service refused the request", error.code);
}

/** Send a change to the sign-in service. Better Auth answers `{ data, error }`; throw the error so react-query shows it. */
export const must = <T>(call: AuthAnswer<T>): Promise<T> => answer(call, watchWrite());
/** `must` for a call that only reads. */
export const mustRead = <T>(call: AuthAnswer<T>): Promise<T> => answer(call, recheckRole);

/** Only "admin" may change things. No role, one still loading and one this version does not know may not. */
export const isAdmin = (role: string | null | undefined) => role === "admin";

/** May the signed-in person change things in the open project? False until the session is known. The one check every
 * control that writes goes through (components/Access.tsx); the server decides again on each request. */
export const useCanEdit = (): boolean => isAdmin(useSession().data?.role);

let checkedAt = 0;
/** The API answered 403: the role may have changed since the session was read, so read it again (at most every 5 s,
 * so that a page asking for something forbidden does not turn into a loop). The person stays signed in. Without a
 * session there is no role to read, and reading would take the sign-in form off the screen. */
export function recheckRole(): void {
  if (Date.now() - checkedAt < 5000 || !currentSession()) return;
  checkedAt = Date.now();
  authClient.$store.notify("$sessionSignal");
}

const currentSession = () => authClient.$store.atoms.session.get().data as SessionData | null;

/** Whose change was refused, and in which project. */
interface RefusedWrite {
  userId: string;
  orgId: string;
}
let refused: RefusedWrite | null = null;
const listeners = new Set<() => void>();
const setRefused = (next: RefusedWrite | null) => {
  refused = next;
  listeners.forEach((fn) => fn());
};
const subscribe = (fn: () => void) => {
  listeners.add(fn);
  return () => void listeners.delete(fn);
};
/** An admin's change that was refused, for components/RefusedNotice.tsx, which decides whether the role was why. */
export const useRefusedWrite = () => useSyncExternalStore(subscribe, () => refused);
export const clearRefusedWrite = () => setRefused(null);

/** Call when a change is sent; call what it returns when the answer is 403. Someone who was an admin at that moment has
 * their role read again at once (a click, so no loop) and is told that the change was not saved if they lost it. */
export function watchWrite(): () => void {
  const sentBy = currentSession();
  return () => {
    if (!sentBy?.organization || !isAdmin(sentBy.role)) return recheckRole();
    const { user, organization } = sentBy;
    void Promise.resolve(authClient.$store.atoms.session.get().refetch()).then(() => setRefused({ userId: user.id, orgId: organization.id }));
  };
}

/** A URL-safe slug for a new project; the random tail keeps two projects of the same name apart. */
export function slugFor(name: string): string {
  const base = name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 40) || "project";
  return `${base}-${Math.random().toString(36).slice(2, 7)}`;
}

/** Whether this is the first account, whether sign-up is open, and which sign-in providers are on. */
export async function appStatus(): Promise<AuthStatus> {
  const resp = await fetch("/api/auth/app-status");
  if (!resp.ok) throw new Error("The sign-in service is not reachable. Check that it is running.");
  return resp.json();
}

export const PROVIDER_LABEL = { google: "Google", microsoft: "Microsoft" } as const;
