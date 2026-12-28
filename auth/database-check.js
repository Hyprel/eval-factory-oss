// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
/**
 * Can this service run on the database? Asked at start, before anything is created, and answered in one sentence that
 * says what to do. backend/app/database_check.py asks the same with the same words.
 */
import pg from "pg";
import { clientOptions } from "./database.js";
import { readDatabase } from "./database-url.js";

/** The oldest release the Postgres project still maintains (14 ended in November 2026). Tested on 18. */
export const MIN_VERSION = 15;
const CONNECT_MS = 10_000;
const QUESTIONS = `SELECT current_setting('server_version_num')::int AS version, current_setting('server_encoding') AS encoding,
  current_setting('transaction_read_only') = 'on' AS read_only, current_schema() IS NOT NULL AS schema,
  coalesce(has_schema_privilege(current_schema(), 'CREATE'), false) AS may_create`;

const WHY = { ECONNREFUSED: "connection refused", ENOTFOUND: "the host name was not found", EAI_AGAIN: "the host name was not found", ETIMEDOUT: "no answer" };
const UNTRUSTED = ["SELF_SIGNED_CERT_IN_CHAIN", "DEPTH_ZERO_SELF_SIGNED_CERT", "UNABLE_TO_VERIFY_LEAF_SIGNATURE", "UNABLE_TO_GET_ISSUER_CERT", "UNABLE_TO_GET_ISSUER_CERT_LOCALLY", "CERT_HAS_EXPIRED", "CERT_NOT_YET_VALID", "CERT_SIGNATURE_FAILURE", "INVALID_CA"];

/** What a failed connection means. */
export function connectProblem(error, { host, port, name, setting, mode, password }) {
  const text = password ? error.message.replaceAll(password, "***") : error.message;
  const where = `the database at ${host}:${port}`;
  // 28000 is also pg_hba.conf's refusal; "client password must be a string": the server wants one and none was given
  if (error.code === "28P01" || (error.code === "28000" && /role ".*" does not exist/.test(text)) || text.includes("client password must be a string")) {
    if (setting === "POSTGRES_PASSWORD") {
      return `${where} refused the password in POSTGRES_PASSWORD: the bundled database keeps the password of its first start, so put that one back`;
    }
    return `${where} refused the user name or password in ${setting} (special characters must be percent-encoded, @ as %40)`;
  }
  if (error.code === "3D000") return `${where} has no database named ${name}: create it with encoding UTF8, or correct ${setting}`;
  if (text.includes("does not support SSL")) return `${where} does not offer TLS, which sslmode=${mode} needs: turn it on there, or change sslmode in ${setting}`;
  if (error.code === "28000") {
    return `${where} does not accept this user from this address (pg_hba.conf)${text.includes("no encryption") ? "; it may accept TLS connections only: add ?sslmode=require" : ""}`;
  }
  if (error.code === "ERR_TLS_CERT_ALTNAME_INVALID") {
    return `${where} has a certificate made out to another name: use the name in the certificate in ${setting}, or sslmode=verify-ca with DATABASE_CA_FILE`;
  }
  if (UNTRUSTED.includes(error.code)) {
    return `${where} has a certificate that is not signed by a trusted authority, or has expired: put the certificate of the authority that signed it in DATABASE_CA_FILE`;
  }
  const why = WHY[error.code] ?? (/timeout/i.test(text) ? "no answer" : text.split("\n")[0]);
  return `cannot connect to ${where} (${why}): check the address in ${setting}, and that this server may reach it`;
}

/** Why the service cannot run on the database the settings name, or "". */
export async function startProblem(minVersion = MIN_VERSION) {
  const database = readDatabase();
  const { setting, name } = database;
  const client = new pg.Client({ connectionTimeoutMillis: CONNECT_MS, ...(await clientOptions(database)) });
  client.on("error", () => {}); // a connection that breaks also fails the call waiting for it
  let found;
  try {
    await client.connect();
    found = (await client.query(QUESTIONS)).rows[0];
  } catch (error) {
    return connectProblem(error, database);
  } finally {
    await client.end().catch(() => {});
  }
  const { version, encoding, read_only: readOnly, schema, may_create: mayCreate } = found;
  if (version < minVersion * 10000) return `the database runs Postgres ${Math.floor(version / 10000)}: version ${minVersion} or newer is needed`;
  if (encoding !== "UTF8") return `the database ${name} is encoded as ${encoding}, not UTF8: create one with CREATE DATABASE ... ENCODING 'UTF8' TEMPLATE template0 and use it in ${setting}`;
  if (readOnly) return `the database ${name} is read-only (a replica?): use the primary server in ${setting}`;
  if (!schema) return `the user in ${setting} has no schema to work in: none on its search_path exists or is open to it`;
  if (!mayCreate) return `the user in ${setting} may not create tables: run GRANT CREATE, USAGE ON SCHEMA <schema> TO <user>, or make it the owner of the database ${name}`;
  return "";
}
