// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
/**
 * The check before (and a touch-up after) every Better Auth route, for what the organization plugin does not do itself:
 * refuse a member whose role is neither admin nor viewer, answer a viewer's write with one clear 403, let membership
 * changes through one at a time (lock.js), and close any organization route not listed here, such as one a later
 * version of the plugin adds.
 *
 * Runs as Better Auth's `hooks`, where `ctx.path` is the matched route itself, so no spelling of the URL gets around it.
 */
import { APIError, createAuthMiddleware, getSessionFromCtx } from "better-auth/api";
import { ADMIN, isRole } from "./roles.js";
import { PROVIDER_PATHS, checkSignup, requireSetupCode } from "./signup.js";

const PREFIX = "/organization/";
/** Who may call each organization route. admin / member: of the project it acts on (member: admin or viewer).
 * self: anyone signed in, about themselves; the route checks the rest (the invitation's address, who may create). */
export const ORGANIZATION_ROUTES = {
  update: "admin",
  delete: "admin",
  "invite-member": "admin",
  "cancel-invitation": "admin",
  "list-invitations": "admin",
  "remove-member": "admin",
  "update-member-role": "admin",
  leave: "member",
  "set-active": "member",
  "get-organization": "member",
  "get-full-organization": "member",
  "get-active-member": "member",
  "get-active-member-role": "member",
  "list-members": "member",
  "has-permission": "member",
  create: "self",
  list: "self",
  "check-slug": "self",
  "get-invitation": "self",
  "accept-invitation": "self",
  "reject-invitation": "self",
  "list-user-invitations": "self",
};
/** Routes that read who is a member and then write on the strength of it. */
const ONE_AT_A_TIME = new Set(["create", "delete", "invite-member", "accept-invitation", "cancel-invitation", "remove-member", "update-member-role", "leave"]);

const LAST_ADMIN = ["YOU_CANNOT_LEAVE_THE_ORGANIZATION_AS_THE_ONLY_OWNER", "YOU_CANNOT_LEAVE_THE_ORGANIZATION_WITHOUT_AN_OWNER"];

/** The projects a request acts on: every one it names, else the open one. Read where the route itself reads them. */
async function targets(ctx, name, session, adapter) {
  const input = (ctx.method === "GET" ? ctx.query : ctx.body) || {};
  if (name === "cancel-invitation") {
    const id = input.invitationId;
    const invitation = typeof id === "string" && (await adapter.findOne({ model: "invitation", where: [{ field: "id", value: id }] }));
    return invitation ? [invitation.organizationId] : [];
  }
  const ids = [];
  if (typeof input.organizationId === "string" && input.organizationId) ids.push(input.organizationId);
  if (typeof input.organizationSlug === "string" && input.organizationSlug) {
    const org = await adapter.findOne({ model: "organization", where: [{ field: "slug", value: input.organizationSlug }] });
    ids.push(org?.id);
  }
  return (ids.length ? ids : [session.session.activeOrganizationId]).filter(Boolean);
}

/** `deps`: `db` (the adapter of the running request), `lock`, `allowSignup` and `setup` (the setup code where it applies). */
export function accessHooks(deps) {
  const { db, lock, allowSignup, setup } = deps;

  async function beforeSignup(ctx) {
    if (allowSignup && !setup) return;
    const first = !(await (await db()).count({ model: "user" }));
    if (first) await lock.take();
    // also asked when the account is created; here so that a closed server never tells whose address has an account
    if (ctx.path === "/sign-up/email") await checkSignup(deps, { email: ctx.body?.email }, ctx);
    // before the trip to the provider; on the way back (/callback) the refusal is a redirect to the sign-in page
    else if (first && setup && ctx.path === "/sign-in/social") requireSetupCode(setup, ctx);
  }

  async function beforeOrganization(ctx) {
    const name = ctx.path.slice(PREFIX.length);
    const allowed = Object.hasOwn(ORGANIZATION_ROUTES, name) ? ORGANIZATION_ROUTES[name] : null;
    if (!allowed) throw new APIError("NOT_FOUND");
    const session = await getSessionFromCtx(ctx);
    if (!session) throw new APIError("UNAUTHORIZED", { message: "Not signed in" });
    if (ONE_AT_A_TIME.has(name)) await lock.take(); // before any role is read
    if (allowed === "self") return;
    const adapter = await db();
    for (const organizationId of await targets(ctx, name, session, adapter)) {
      const member = await adapter.findOne({ model: "member", where: [{ field: "organizationId", value: organizationId }, { field: "userId", value: session.user.id }] });
      if (!member) continue; // not a member: the route itself refuses
      if (!isRole(member.role)) throw new APIError("FORBIDDEN", { code: "NO_ROLE", message: "You have no role in this project. Ask an admin to give you one." });
      if (allowed === "admin" && member.role !== ADMIN) throw new APIError("FORBIDDEN", { code: "VIEW_ONLY", message: "Viewers can only look. Ask an admin to make this change." });
    }
  }

  const before = createAuthMiddleware(async (ctx) => {
    // no request: this server calling its own API, which has no such routes to guard
    if (!ctx.request || !ctx.path) return;
    if (ctx.path === "/sign-up/email" || PROVIDER_PATHS.includes(ctx.path)) await beforeSignup(ctx);
    else if (ctx.path.startsWith(PREFIX)) await beforeOrganization(ctx);
    // whatever the client asks: a new password signs every other device out (this one gets a new session)
    else if (ctx.path === "/change-password") return { context: { body: { revokeOtherSessions: true } } };
  });

  const after = createAuthMiddleware(async (ctx) => {
    const returned = ctx.context.returned;
    if (LAST_ADMIN.includes(returned?.body?.code)) {
      throw new APIError("BAD_REQUEST", { code: "LAST_ADMIN", message: "A project needs at least one admin. Make someone else an admin first." });
    }
    // a project where the caller has no valid role is not theirs to see, by name either
    if (ctx.request && ctx.path === "/organization/list" && Array.isArray(returned) && returned.length) {
      const members = await (await db()).findMany({ model: "member", where: [{ field: "userId", value: ctx.context.session.user.id }] });
      const mine = new Set(members.filter((m) => isRole(m.role)).map((m) => m.organizationId));
      return ctx.json(returned.filter((org) => mine.has(org.id)));
    }
  });

  /** databaseHooks.user.create.before: every way to a new account ends here. */
  const beforeUserCreate = (user, ctx) => checkSignup(deps, user, ctx);

  return { hooks: { before, after }, beforeUserCreate };
}
