// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
/**
 * Better Auth server: accounts, sessions, organizations (one per project), roles and two-factor sign-in.
 *
 * It shares the app's Postgres database (DATABASE_URL). FastAPI forwards
 * /api/auth/* here and asks /api/auth/get-session who is calling.
 */
import { randomBytes } from "node:crypto";
import { lookup } from "node:dns/promises";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { join, resolve } from "node:path";
import { betterAuth, getCurrentAdapter } from "better-auth";
import { getMigrations } from "better-auth/db/migration";
import { fromNodeHeaders, toNodeHandler } from "better-auth/node";
import { customSession, organization, twoFactor } from "better-auth/plugins";
import { accessHooks } from "./access.js";
import { readConfig } from "./config.js";
import { startProblem } from "./database-check.js";
import { openDatabase } from "./database.js";
import { isDemo } from "./demo-organization.js";
import { checkGoogleIdentity, googleDomain } from "./google-domain.js";
import { LOCK_POOL, createLock } from "./lock.js";
import { organizationOptions } from "./organization.js";
import { countLegacyRoles, isRole, migrateRoles, unknownRoles } from "./roles.js";
import { createSetupCode } from "./setup-code.js";
import { mayCreateProject, setupCodeRequired } from "./signup.js";

const ROOT = resolve(import.meta.dirname, "..");
const DATA = process.env.DATA_DIR || join(ROOT, "data");
const HOST = process.env.AUTH_HOST || "127.0.0.1";
const PORT = Number(process.env.AUTH_PORT || 3001);
const APP_NAME = process.env.APP_NAME || "Eval Factory";

const CONFIG = readConfig();
if (CONFIG.problems.length) {
  refuseToStart(CONFIG.problems.join("; ")); // before touching the database
}
/** One line naming every problem, then exit. */
function refuseToStart(why) {
  console.error(`voice-bench auth: refusing to start${CONFIG.env ? ` with ENV=${CONFIG.env}` : ""}: ${why}`);
  process.exit(1);
}
const { appUrl: APP_URL, allowSignup: ALLOW_SIGNUP } = CONFIG;
// Hosts whose x-forwarded-for is believed (the compose file: "app", whose /api/auth proxy sets it to the real
// caller). From any other peer the header is replaced with the peer's own address, so nothing else on the network can
// pick its own rate-limit key. Empty (a laptop): every peer is believed, as before.
const TRUSTED_PROXIES = (process.env.AUTH_TRUSTED_PROXIES || "").split(",").map((h) => h.trim()).filter(Boolean);

/** Google and Microsoft sign-in, each on when its client id is set. Register {APP_URL}/api/auth/callback/<provider>.
 * Google takes verified accounts only, of GOOGLE_HOSTED_DOMAIN when it is set, by checkGoogleIdentity below. */
const GOOGLE_DOMAIN = googleDomain();
function socialProviders() {
  const env = process.env;
  const out = {};
  if (env.GOOGLE_CLIENT_ID && env.GOOGLE_CLIENT_SECRET) {
    // No provider `hd` option: with it, Better Auth drops an account of another domain with an opaque
    // "unable_to_get_user_info"; checkGoogleIdentity refuses the same accounts with a message that says why.
    out.google = { clientId: env.GOOGLE_CLIENT_ID, clientSecret: env.GOOGLE_CLIENT_SECRET, prompt: "select_account" };
  } else if (env.GOOGLE_CLIENT_ID || env.GOOGLE_CLIENT_SECRET) {
    console.warn("voice-bench auth: Google sign-in is off: set both GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET");
  }
  if (env.MICROSOFT_CLIENT_ID) {
    out.microsoft = {
      clientId: env.MICROSOFT_CLIENT_ID,
      clientSecret: env.MICROSOFT_CLIENT_SECRET,
      tenantId: env.MICROSOFT_TENANT_ID || "common", // "common": any work, school or personal account
      prompt: "select_account",
    };
  }
  return out;
}
const SOCIAL = socialProviders();

/** BETTER_AUTH_SECRET (or the content of BETTER_AUTH_SECRET_FILE), or a random one kept in data/auth.secret (like data/vault.key). */
function loadSecret() {
  if (CONFIG.secret) return CONFIG.secret;
  mkdirSync(DATA, { recursive: true });
  const path = join(DATA, "auth.secret");
  if (!existsSync(path)) writeFileSync(path, randomBytes(32).toString("base64url"), { mode: 0o600, flag: "wx" });
  return readFileSync(path, "utf8").trim();
}

/** The adapter of the running request, inside its transaction when there is one, so hooks see what it wrote. */
async function db() {
  return getCurrentAdapter((await auth.$context).adapter);
}

/** A new session opens the first project the user belongs to, so they land somewhere after signing in. */
async function firstOrganizationId(userId) {
  const adapter = await db();
  const members = await adapter.findMany({ model: "member", where: [{ field: "userId", value: userId }] });
  return members.find((m) => isRole(m.role))?.organizationId ?? null;
}

/** get-session also answers with the caller's role in the open project and that project's name, read on every call, so a
 * role change or removal applies to the next request. No valid role: as if not a member. */
async function withMembership({ user, session }) {
  const orgId = session.activeOrganizationId;
  if (!orgId) return { user, session, role: null, organization: null };
  const adapter = await db();
  const member = await adapter.findOne({
    model: "member",
    where: [{ field: "organizationId", value: orgId }, { field: "userId", value: user.id }],
  });
  if (!isRole(member?.role)) return { user, session, role: null, organization: null };
  const org = await adapter.findOne({ model: "organization", where: [{ field: "id", value: orgId }] });
  return { user, session, role: member.role, organization: org && { id: org.id, name: org.name, slug: org.slug, demo: isDemo(org) } };
}

const unusable = await startProblem();
if (unusable) refuseToStart(unusable);
const database = await openDatabase();
const lock = createLock(await openDatabase(LOCK_POOL));
const setup = CONFIG.setupCodeApplies ? createSetupCode(CONFIG.setupCode, DATA) : null;
const access = { db, lock, allowSignup: ALLOW_SIGNUP, setup };
const { hooks, beforeUserCreate } = accessHooks(access);

const auth = betterAuth({
  appName: APP_NAME,
  baseURL: APP_URL,
  secret: loadSecret(),
  database: lock.guard(database),
  trustedOrigins: CONFIG.origins,
  telemetry: { enabled: false },
  // get-session is a read keyed by the session cookie, called by the app on every API request: nothing to guess there,
  // and limiting it only turns busy tabs into "Not signed in". Sign-in, sign-up and the rest keep their limits.
  rateLimit: { enabled: true, customRules: { "/get-session": false } },
  // The client address for rate limits. Only the app reaches this server, and its /api/auth proxy
  // (backend/app/routers/auth.py client_ip) sets x-forwarded-for to the caller's real address alone: Cloudflare's
  // cf-connecting-ip on requests with a valid Access JWT. Other headers are not trusted, and with
  // AUTH_TRUSTED_PROXIES set, neither is x-forwarded-for from any other peer (pinClientAddress).
  advanced: { cookiePrefix: CONFIG.cookiePrefix, ipAddress: { ipAddressHeaders: ["x-forwarded-for"] } },
  // A forgotten password: reset-password.js, run on the server, prints a one-time link (there is no email server).
  emailAndPassword: { enabled: true, minPasswordLength: 8, revokeSessionsOnPasswordReset: true },
  socialProviders: SOCIAL,
  // Google: only verified accounts (of GOOGLE_DOMAIN when set), checked on the server for new users, links and every sign-in.
  user: { validateUserInfo: (data) => checkGoogleIdentity(data, GOOGLE_DOMAIN) },
  // Linking a Google identity to an existing user. Never with an unverified provider email (no provider is trusted
  // to skip that), never to a different email, and never implicitly to an account whose own email was not verified:
  // email-and-password accounts here are not verified, so a password account adds Google from Settings → Your
  // account while signed in (Login shows that hint on "account_not_linked"). This stops someone who registered a
  // colleague's address with a password from inheriting that colleague's Google sign-in.
  account: {
    accountLinking: { enabled: true, trustedProviders: [], allowDifferentEmails: false, requireLocalEmailVerified: true },
  },
  hooks,
  databaseHooks: {
    user: { create: { before: beforeUserCreate } },
    session: {
      create: {
        before: async (session, ctx) => {
          // a changed password replaces the session: the project that was open stays open
          const open = ctx?.path === "/change-password" ? ctx.context.session?.session.activeOrganizationId : null;
          return { data: { ...session, activeOrganizationId: open ?? (await firstOrganizationId(session.userId)) } };
        },
      },
    },
  },
  plugins: [
    // Data lives in the project; deleting the organization would orphan it, so only a demo project can be deleted.
    organization(organizationOptions(access)),
    twoFactor({ issuer: APP_NAME }),
    customSession(withMembership),
  ],
});

/** May the signed-in caller create a project? null when signed out, or when the cookie cannot be read. */
async function callerMayCreateProject(req) {
  try {
    const session = await auth.api.getSession({ headers: fromNodeHeaders(req.headers), query: { disableRefresh: true } });
    return session ? await mayCreateProject(access, session.user) : null;
  } catch (error) {
    console.error(`voice-bench auth: app-status could not read the session: ${error.message}`);
    return null;
  }
}

/** Answers the sign-in page: is this the first account, is sign-up open, which sign-in providers are on? */
async function appStatus(req, res) {
  const mayCreate = await callerMayCreateProject(req);
  const adapter = await db();
  const users = await adapter.count({ model: "user" });
  res.writeHead(200, { "content-type": "application/json" });
  res.end(JSON.stringify({
    app_name: APP_NAME,
    has_users: users > 0,
    allow_signup: ALLOW_SIGNUP || users === 0,
    providers: Object.keys(SOCIAL),
    setup_code_required: setupCodeRequired(access, users),
    may_create_project: mayCreate,
  }));
}

if (!CONFIG.migrateRoles) {
  const legacy = await countLegacyRoles(database);
  if (legacy) {
    refuseToStart(`${legacy} members and invitations still have the older roles (owner, member). This version knows only admin and viewer: ` +
      "set MIGRATE_ROLES=true to change them (member becomes viewer), or MIGRATE_ROLES=everyone-admin (member becomes admin; " +
      "docs/auth/server.md, The two roles). Nothing was changed");
  }
}
// Every refusal above, and nothing else: a deploy asks before it replaces the running service.
if (process.argv.includes("--check")) {
  const legacy = CONFIG.migrateRoles ? await countLegacyRoles(database, CONFIG.migrateRoles) : 0;
  console.log(`voice-bench auth: can start${legacy ? `; it will move ${legacy} members and invitations with older roles (member becomes ${CONFIG.migrateRoles})` : ""}`);
  process.exit(0);
}
const { runMigrations } = await getMigrations(auth.options);
await runMigrations();
const moved = CONFIG.migrateRoles ? await migrateRoles(database, CONFIG.migrateRoles) : 0;
if (moved) console.log(`voice-bench auth: moved ${moved} members and invitations to the roles admin and viewer, member to ${CONFIG.migrateRoles} (the old ones are in role_migration_backup)`);
const unknown = CONFIG.migrateRoles ? await unknownRoles(database) : "";
if (unknown) console.log(`voice-bench auth: roles of members and invitations that are neither admin nor viewer, and give no access: ${unknown}`);
if (setup && !(await (await db()).count({ model: "user" }))) {
  console.log(`voice-bench auth: no accounts yet. The first one needs the setup code: ${CONFIG.setupCode ? "the SETUP_CODE setting" : setup.code()}`);
}

/** Liveness for docker healthchecks and the app's /api/health: the process answers. No database, no auth. */
function healthz(res) {
  res.writeHead(200, { "content-type": "application/json", "cache-control": "no-store" });
  res.end('{"ok":true}');
}

/** The addresses AUTH_TRUSTED_PROXIES names, resolved again at most every 30 s (compose may give the app a new one). */
let trusted = { at: 0, ips: new Set() };
async function trustedIps() {
  if (Date.now() - trusted.at < 30_000) return trusted.ips;
  const ips = new Set();
  for (const host of TRUSTED_PROXIES) {
    try {
      for (const { address } of await lookup(host, { all: true })) ips.add(address);
    } catch {
      // unresolvable right now: that host is not trusted until it resolves
    }
  }
  trusted = { at: Date.now(), ips };
  return ips;
}

const plainIp = (ip) => (ip || "").replace(/^::ffff:/, "");

/** x-forwarded-for only from a trusted proxy; from anyone else, the socket peer's own address. */
async function pinClientAddress(req) {
  if (!TRUSTED_PROXIES.length) return;
  const peer = plainIp(req.socket.remoteAddress);
  const ips = await trustedIps();
  if (peer === "127.0.0.1" || peer === "::1" || ips.has(peer)) return;
  req.headers["x-forwarded-for"] = peer;
}

// lock.run: a request that took the lock gives it back when its answer is ready, before the answer is sent
const handler = toNodeHandler((request) => lock.run(() => auth.handler(request)));
const server = createServer(async (req, res) => {
  if (req.url === "/healthz") return healthz(res);
  res.setHeader("cache-control", "no-store"); // who is signed in, and invitation ids: never kept by a proxy on the way
  await pinClientAddress(req);
  try {
    await (req.url === "/api/auth/app-status" ? appStatus(req, res) : handler(req, res));
  } catch (error) {
    // the database is away: this request fails, the server stays
    console.error(`voice-bench auth: ${error.message}`);
    if (res.headersSent) return res.end();
    res.writeHead(500, { "content-type": "application/json" });
    res.end('{"code":"INTERNAL_SERVER_ERROR","message":"The sign-in service had a problem. Try again in a moment."}');
  }
}).listen(PORT, HOST, () =>
  console.log(`auth server on http://${HOST}:${PORT} for ${APP_URL}; sign-in providers: ${Object.keys(SOCIAL).join(", ") || "none"}` +
    (SOCIAL.google ? ` (Google: ${GOOGLE_DOMAIN ? `@${GOOGLE_DOMAIN} only` : "any verified account"}, callback ${APP_URL}/api/auth/callback/google)` : "")),
);

// docker stop sends SIGTERM (node as PID 1 would otherwise ignore it): stop accepting, let open requests finish for
// up to 5 s, exit.
process.once("SIGTERM", () => {
  server.close(() => process.exit(0));
  setTimeout(() => process.exit(0), 5000).unref();
});
