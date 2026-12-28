// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
/**
 * The settings that decide whether the sign-in service may start, read from the environment without side effects so
 * they can be tested alone (config.test.js). server.js prints the problems and exits.
 */
import { databaseProblem } from "./database-url.js";
import { googleDomain } from "./google-domain.js";
import { ADMIN, VIEWER } from "./roles.js";
import { fromFile } from "./secret-files.js";
import { MIN_LENGTH } from "./setup-code.js";

export const DEFAULT_COOKIE_PREFIX = "better-auth";

const isOn = (value) => ["1", "true", "yes", "on"].includes((value || "").trim().toLowerCase());
/** MIGRATE_ROLES: what the older role `member` becomes ("": nothing is moved). undefined: not a known value. */
function memberBecomes(value) {
  const word = (value || "").trim().toLowerCase();
  if (word === "everyone-admin") return ADMIN;
  if (isOn(word)) return VIEWER;
  return ["", "0", "false", "no", "off"].includes(word) ? "" : undefined;
}
const list = (value) => (value || "").split(",").map((v) => v.trim()).filter(Boolean);

/** Same rule and words as backend/app/config.py restore_problem. */
function restoreProblem(env) {
  const project = (env.RESTORE_UNFINISHED || "").trim().split("/")[0]; // PROJECT/RUN
  return project && `the restore into ${project} did not finish, so its data is not complete. Run restore.py again in the same folder: it says how to remove what was made`;
}

/** Does this address name the machine itself? */
function isLoopback(url) {
  try {
    return ["localhost", "127.0.0.1", "::1"].includes(new URL(url).hostname.replace(/^\[|\]$/g, "").toLowerCase());
  } catch {
    return false;
  }
}

/** An address a hardened server may use: https, or (ENV=selfhost only) plain http: to this machine for a trial on
 * localhost, or to any host with ALLOW_INSECURE_HTTP=true. Same rule as backend/app/config.py public_url_ok. */
export function publicUrlOk(url, { selfhost, insecureHttp }) {
  if (url.startsWith("https://")) return true;
  if (!selfhost || !url.startsWith("http://")) return false;
  return URL.canParse(url) && (insecureHttp || isLoopback(url));
}

/** The settings, plus `problems`: why this server must not start (empty when it may). */
export function readConfig(env = process.env) {
  const name = (env.ENV || "").trim().toLowerCase();
  const production = name === "production";
  // ENV=selfhost: hardened like production (the address and origins must be given) but with no Cloudflare Access in
  // front, so this server's sign-in is the only gate; the secret is generated into data/ on first start, as on a laptop.
  const selfhost = name === "selfhost";
  const config = {
    env: name,
    production,
    selfhost,
    appUrl: env.APP_URL || "http://127.0.0.1:8765",
    // Plain http on any host, for a trusted network. Means nothing outside selfhost.
    insecureHttp: selfhost && isOn(env.ALLOW_INSECURE_HTTP),
    // Self-host: closed by default (the first account, then invited people only); anywhere else open by default.
    allowSignup: !["0", "false", "no", "off"].includes((env.ALLOW_SIGNUP || (selfhost ? "false" : "true")).trim().toLowerCase()),
    // Browsers share cookies between the ports of one host: two installs there need two prefixes.
    cookiePrefix: env.COOKIE_PREFIX || DEFAULT_COOKIE_PREFIX,
  };
  // A server others can reach: its first account needs the setup code (setup-code.js).
  config.setupCodeApplies = selfhost && !isLoopback(config.appUrl);
  const setupCode = fromFile("SETUP_CODE", env);
  const secret = fromFile("BETTER_AUTH_SECRET", env);
  config.setupCode = setupCode.value.trim();
  config.secret = secret.value; // empty: one kept in data/auth.secret (server.js)
  // Moving older roles cannot be undone by going back a version, so only a self-hosted server does it unasked (roles.js).
  const moves = memberBecomes(env.MIGRATE_ROLES);
  config.migrateRoles = selfhost ? VIEWER : moves;
  config.origins = [config.appUrl.trim(), ...list(env.CORS_ORIGINS || "http://localhost:5173,http://127.0.0.1:5173")].filter(Boolean);
  config.problems = [restoreProblem(env), databaseProblem(env), setupCode.problem, secret.problem].filter(Boolean);
  if (production || selfhost) config.problems.push(...hardeningProblems(env, config, !!secret.problem));
  if (moves === undefined) {
    config.problems.push("MIGRATE_ROLES must be true (owner becomes admin, member becomes viewer), everyone-admin (both become admin) or false");
  } else if (selfhost && moves === ADMIN) {
    config.problems.push("MIGRATE_ROLES=everyone-admin is not for ENV=selfhost, where member always becomes viewer: unset it");
  }
  if (!/^[A-Za-z0-9_-]+$/.test(config.cookiePrefix)) {
    config.problems.push("COOKIE_PREFIX may only contain letters, digits, '-' and '_'");
  }
  // sent in a header, so printable ASCII only
  if (config.setupCode && (config.setupCode.length < MIN_LENGTH || !/^[\x20-\x7e]+$/.test(config.setupCode))) {
    config.problems.push(`SETUP_CODE must have at least ${MIN_LENGTH} characters, plain letters, digits and symbols only (leave it empty to have one generated)`);
  }
  return config;
}

/** ENV=production or ENV=selfhost: the public address and the trusted origins must be given, never
 * defaulted, and in production the secret too (never generated there). */
function hardeningProblems(env, config, secretRefused) {
  const problems = [];
  const ok = (url) => publicUrlOk(url, config);
  // names the way out, but only where it exists: an http address with ENV=selfhost
  const hint = (urls) => (config.selfhost && urls.some((u) => u.startsWith("http://") && !ok(u)) ? " (set ALLOW_INSECURE_HTTP=true to allow plain http on a network you trust)" : "");
  if (config.production && !config.secret && !secretRefused) {
    problems.push("BETTER_AUTH_SECRET is not set (data/auth.secret is never generated in production)");
  }
  if (!ok(config.appUrl)) problems.push(`APP_URL must be the public https:// address, not '${env.APP_URL || "unset"}'${hint([env.APP_URL || ""])}`);
  const origins = list(env.CORS_ORIGINS);
  if (!origins.length || !origins.every(ok)) {
    problems.push(`CORS_ORIGINS must list the public https:// origins explicitly (the localhost defaults are for development)${hint(origins)}`);
  }
  // production's Google sign-in is for one Workspace domain only; never open it to every Google account by omission
  if (config.production && env.GOOGLE_CLIENT_ID && env.GOOGLE_CLIENT_SECRET && !googleDomain(env)) {
    problems.push("GOOGLE_HOSTED_DOMAIN is not set while Google sign-in is on");
  }
  return problems;
}
