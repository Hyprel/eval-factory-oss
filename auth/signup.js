// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
/** Who may create an account, and who may create a project. `db` gives the adapter of the running request. */
import { APIError } from "better-auth/api";
import { ADMIN, isRole } from "./roles.js";
import { SETUP_HEADER } from "./setup-code.js";

export const INVITATION_HEADER = "x-invitation-id";
/** The routes that can create an account through Google or Microsoft, whose word on the email address is taken. */
export const PROVIDER_PATHS = ["/callback/:id", "/sign-in/social"];

const open = (invitation, email) =>
  !!invitation && invitation.status === "pending" && new Date(invitation.expiresAt) > new Date() && isRole(invitation.role) && invitation.email.toLowerCase() === email;

const refuse = (code, message) => {
  // the code reaches /login?error= after a Google sign-in; the message answers email sign-up
  throw new APIError("FORBIDDEN", { code, message });
};
const closed = () => refuse("signup_disabled", "Sign-up is turned off on this server. Ask an admin to invite you, then open the link they send you.");

/** The first account on a server others can reach: by email and password, with the setup code. */
export function requireSetupCode(setup, ctx) {
  if (ctx?.path !== "/sign-up/email") refuse("SETUP_CODE_REQUIRED", "Create the first account with email and password, using the setup code.");
  if (!setup.matches(ctx.headers?.get(SETUP_HEADER))) {
    refuse("SETUP_CODE_REQUIRED", "The first account needs the setup code: the SETUP_CODE setting, or the code in the sign-in service's log (docker compose logs auth).");
  }
}

/** Is the setup code what stands between a visitor and the first account right now? */
export const setupCodeRequired = ({ setup }, users) => !!setup && users === 0;

/**
 * Throws unless this new account may be created. The first one: with the setup code where that applies. Later ones:
 * anyone with ALLOW_SIGNUP on; otherwise invited people only: by email and password with the invitation's id (from the
 * link the admin sent) and its address; through Google or Microsoft, which send no header of ours, with an address the
 * provider verified that has an open invitation. `ctx` is the running endpoint's context.
 */
export async function checkSignup({ db, lock, allowSignup, setup }, user, ctx) {
  if (allowSignup && !setup) return;
  const adapter = await db();
  if (!(await adapter.count({ model: "user" }))) {
    // only under the lock, so that of two people racing to be first one waits and then counts the other
    if (!lock.held()) closed();
    if (setup) requireSetupCode(setup, ctx);
    return;
  }
  if (allowSignup) return;
  if (typeof user.email !== "string") closed();
  const email = user.email.toLowerCase();
  if (ctx?.path === "/sign-up/email") {
    const id = ctx.headers?.get(INVITATION_HEADER);
    if (id && open(await adapter.findOne({ model: "invitation", where: [{ field: "id", value: id }] }), email)) return;
  } else if (PROVIDER_PATHS.includes(ctx?.path) && user.emailVerified === true) {
    const invitations = await adapter.findMany({ model: "invitation", where: [{ field: "email", value: email }, { field: "status", value: "pending" }] });
    if (invitations.some((invitation) => open(invitation, email))) return;
  }
  closed();
}

/** May this user create a project? An admin of any project; anyone while there is none; with ALLOW_SIGNUP on, also
 * someone who belongs to no project (their first one). */
export async function mayCreateProject({ db, allowSignup }, user) {
  const adapter = await db();
  const mine = { field: "userId", value: user.id };
  if (await adapter.count({ model: "member", where: [mine, { field: "role", value: ADMIN }] })) return true;
  if (!(await adapter.count({ model: "organization" }))) return true;
  return allowSignup && !(await adapter.count({ model: "member", where: [mine] }));
}
