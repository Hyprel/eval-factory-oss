// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { connect } from "node:net";
import pg from "pg";
import { readDatabase } from "./database-url.js";

const PROBE_MS = 10_000;

/** Does the server offer TLS? Asked as libpq does: its SSLRequest message, answered with one letter. Any trouble is a no:
 * the connection made next meets it too, and reports it. */
function offersTls({ host, port }) {
  return new Promise((done) => {
    const socket = host.startsWith("/") ? connect(`${host}/.s.PGSQL.${port}`) : connect(port, host);
    const answer = (yes) => {
      socket.destroy();
      done(yes);
    };
    socket.setTimeout(PROBE_MS, () => answer(false));
    socket.on("error", () => answer(false)).on("close", () => done(false));
    socket.once("connect", () => socket.write(Buffer.from([0, 0, 0, 8, 4, 210, 22, 47])));
    socket.once("data", (data) => answer(data[0] === 0x53)); // "S"
  });
}

/** node-postgres's options for the database the settings name. sslmode=prefer, which it does not have, is settled here. */
export async function clientOptions(database = readDatabase()) {
  const { host, client } = database;
  if (client.ssl !== undefined) return client;
  return { ...client, ssl: !host.startsWith("/") && (await offersTls(database)) ? { rejectUnauthorized: false } : false };
}

/** The app's Postgres database, as the backend's settings name it (database-url.js). */
export async function openDatabase(options = {}) {
  const pool = new pg.Pool({ ...(await clientOptions()), ...options });
  // One that breaks while in use: its query fails, and so does that request. Unhandled, it would end the process too.
  pool.on("connect", (client) => client.on("error", (error) => console.error(`voice-bench auth: a database connection was lost: ${error.message}`)));
  // An idle connection that breaks (the database restarted) is replaced on next use; unhandled, it would end the process.
  pool.on("error", (error) => console.error(`voice-bench auth: an idle database connection was lost: ${error.message}`));
  return pool;
}
