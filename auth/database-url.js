// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
/**
 * What DATABASE_URL and DATABASE_CA_FILE mean. The backend reads the same two settings with another driver
 * (backend/app/database_url.py, which has the table of `sslmode` values), and libpq and node-postgres disagree on
 * `sslmode`, so neither driver is left to interpret them: both services apply the same rules.
 * tests/fixtures/database_settings.json holds the cases both are tested with.
 */
import { X509Certificate } from "node:crypto";
import { rootCertificates } from "node:tls";
import { fromFile, readText, reason, unusable } from "./secret-files.js";

export const SSL_MODES = ["disable", "prefer", "require", "verify-ca", "verify-full"];
// What both drivers understand; anything else would work in one service and be ignored or refused in the other.
const OPTIONS = ["host", "application_name", "connect_timeout", "options", "channel_binding"];
const LOCAL = "postgresql://voicebench:voicebench@127.0.0.1:5432/voicebench";
const SHAPE =
  /^postgres(?:ql)?(?:\+\w+)?:\/\/(?:(?<user>[^@/?#\s:]*)(?::(?<password>[^@/?#\s]*))?@)?(?<host>\[[0-9A-Fa-f:.]+\]|[^@/?#\s:%[\]]*)(?::(?<port>\d{1,5}))?(?:\/(?<name>[^/?#\s]*))?(?:\?(?<query>[^#\s]*))?$/i;
const UNREADABLE =
  "cannot be read: write it as postgresql://USER:PASSWORD@HOST:5432/DATABASE, with special characters in the password percent-encoded (@ is %40, / is %2F, % is %25)";

/** One sentence for the person who set it: names the setting and the fix, never the value. */
export class SettingProblem extends Error {}
const refuse = (message) => {
  throw new SettingProblem(message);
};

/** The CA file's certificates; every one must parse, as node would skip a broken one in silence. */
function readCa(path) {
  const noCertificate = unusable("DATABASE_CA_FILE", path, (p) => `${p} holds no valid PEM certificate`);
  let text;
  try {
    text = readText(path);
  } catch (error) {
    if (error instanceof TypeError) refuse(noCertificate);
    refuse(unusable("DATABASE_CA_FILE", path, (p) => `cannot read ${p} (${reason(error)})`));
  }
  const found = text.match(/-----BEGIN CERTIFICATE-----[^-]*-----END CERTIFICATE-----/g) ?? [];
  try {
    for (const one of found) new X509Certificate(one);
  } catch {
    found.length = 0;
  }
  if (!found.length) refuse(noCertificate);
  return found;
}

/** `{ mode, ssl }`; `ssl` is node-postgres's option, undefined for prefer: only asking the server decides that. */
function tls(given, caFile, setting) {
  if (given && !SSL_MODES.includes(given)) refuse(`sslmode in ${setting} must be one of ${SSL_MODES.join(", ")}`);
  const mode = given || (caFile ? "verify-full" : "prefer");
  if (!caFile) {
    if (mode === "verify-ca") refuse(`sslmode=verify-ca in ${setting} needs DATABASE_CA_FILE, the certificate of the authority that signed the database's`);
    // named, so that NODE_EXTRA_CA_CERTS, meant for calls to providers, does not widen what is trusted here
    const ssl = { disable: false, require: { rejectUnauthorized: false }, "verify-full": { rejectUnauthorized: true, ca: [...rootCertificates] } }[mode];
    return { mode, ssl };
  }
  if (mode === "disable" || mode === "prefer") {
    refuse(`DATABASE_CA_FILE is set, but sslmode=${mode} in ${setting} checks no certificate: use sslmode=verify-full, or unset DATABASE_CA_FILE`);
  }
  const ssl = { rejectUnauthorized: true, ca: readCa(caFile) };
  if (mode !== "verify-full") ssl.checkServerIdentity = () => undefined; // signed by the CA, whatever name it carries
  return { mode: mode === "require" ? "verify-ca" : mode, ssl };
}

function decoded(text) {
  return text === undefined ? undefined : decodeURIComponent(text); // throws on a stray %
}

/** `{ setting, mode, host, port, name, password, client }`; `client` is for node-postgres and holds the password. Throws
 * SettingProblem when the settings cannot be used. */
export function readDatabase(env = process.env) {
  const shown = (env.DATABASE_URL_SETTING || "").trim() || "DATABASE_URL"; // what whoever runs it calls it (compose.yaml)
  const given = fromFile("DATABASE_URL", env, shown);
  if (given.problem) refuse(given.problem);
  const bundled = (env.DEFAULT_DATABASE_URL || "").trim(); // the bundled database: only its password is anyone's choice
  let setting = shown;
  if (given.value) setting = (env.DATABASE_URL_FILE || "").trim() ? `${shown}_FILE` : shown;
  else if (bundled) setting = "POSTGRES_PASSWORD";
  const caFile = (env.DATABASE_CA_FILE || "").trim();
  if (caFile && !given.value) refuse(`DATABASE_CA_FILE is set without ${shown}: it is for your own Postgres`);

  const url = (given.value || bundled || LOCAL).trim();
  if (!/^postgres(ql)?(\+\w+)?:\/\//i.test(url)) refuse(`${setting} must be a Postgres URL (postgresql://USER:PASSWORD@HOST:5432/DATABASE)`);
  let user, password, name, port, timeout;
  const parts = SHAPE.exec(url)?.groups;
  const options = Object.fromEntries(new URLSearchParams(parts?.query ?? ""));
  try {
    if (!parts) throw new Error("shape");
    [user, password, name] = [decoded(parts.user), decoded(parts.password), decoded(parts.name)];
    port = Number(parts.port ?? 5432);
    timeout = Number(options.connect_timeout || 0);
    if (!(port > 0 && port < 65536) || !Number.isInteger(timeout) || timeout < 0) throw new Error("number");
  } catch {
    refuse(`${setting} ${UNREADABLE}`);
  }
  // the bundled database's password comes beside its URL, as it is: it may hold any character
  if (!given.value && bundled) password = env.DEFAULT_DATABASE_PASSWORD || password;
  const { sslmode = "", sslrootcert = "", ...rest } = options;
  const unknown = Object.keys(rest).filter((key) => !OPTIONS.includes(key)).sort();
  if (unknown.length) refuse(`${setting} has an option that is not supported: ${unknown.join(", ")} (supported: sslmode, sslrootcert, ${OPTIONS.join(", ")})`);
  const host = rest.host || parts.host.replace(/^\[|\]$/g, "");
  if (!host) refuse(`${setting} names no host: write it as postgresql://USER:PASSWORD@HOST:5432/DATABASE`);
  if (sslrootcert.trim() && caFile) refuse(`DATABASE_CA_FILE and sslrootcert in ${setting} are both set: keep one of them`);
  const { mode, ssl } = tls(sslmode.trim(), caFile || sslrootcert.trim(), setting);
  const client = { host, port, ssl };
  for (const [key, value] of Object.entries({ user, password, database: name, application_name: rest.application_name, options: rest.options })) if (value) client[key] = value;
  if (rest.channel_binding && rest.channel_binding !== "disable") client.enableChannelBinding = true;
  if (timeout) client.connectionTimeoutMillis = timeout * 1000;
  return { setting, mode, host, port, name: name || user || "", password, client };
}

/** Why the settings cannot be used, or "". */
export function databaseProblem(env = process.env) {
  try {
    readDatabase(env);
    return "";
  } catch (error) {
    if (error instanceof SettingProblem) return error.message;
    throw error;
  }
}
