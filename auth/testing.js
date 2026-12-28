// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
/**
 * Runs the real server.js against a real Postgres for the tests. TEST_DATABASE_URL names the Postgres server (as for
 * the backend's tests); each caller gets a database of its own there, dropped at the end.
 * Without it these tests are skipped on a laptop, and fail in CI: there a skip would look like a pass.
 */
import { spawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import { mkdtempSync, rmSync } from "node:fs";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import pg from "pg";

const BASE_URL = (process.env.TEST_DATABASE_URL || "").replace(/^postgresql\+\w+:/, "postgresql:");
if (!BASE_URL && process.env.CI) throw new Error("TEST_DATABASE_URL is not set: these tests need a Postgres server");
/** Options for test(): a limit on a hanging one, or skipped, with the reason, when there is no Postgres. */
export const needsPostgres = BASE_URL ? { timeout: 60_000 } : { skip: "TEST_DATABASE_URL is not set (a Postgres server for tests)" };

export const secret = () => randomBytes(18).toString("base64url");

function databaseUrl(name) {
  const url = new URL(BASE_URL);
  url.pathname = `/${name}`;
  return url.href;
}

async function admin(sql) {
  const client = new pg.Client({ connectionString: databaseUrl("postgres") });
  await client.connect();
  try {
    await client.query(sql);
  } finally {
    await client.end();
  }
}

export const freePort = () =>
  new Promise((done, fail) => {
    const probe = createServer().on("error", fail);
    probe.listen(0, "127.0.0.1", () => {
      const { port } = probe.address();
      probe.close(() => done(port));
    });
  });

/** A fresh database; `t.after` drops it. Answers its url and a pool on it. */
export async function freshDatabase(t) {
  const name = `voicebench_auth_${randomBytes(5).toString("hex")}_test`;
  await admin(`CREATE DATABASE ${name}`);
  const pool = new pg.Pool({ connectionString: databaseUrl(name), max: 4, application_name: "test" });
  pool.on("error", () => {});
  const own = []; // clients a test holds on to, given back before the pool is closed
  const connect = async () => {
    const client = await pool.connect();
    own.push(client);
    return client;
  };
  t.after(async () => {
    for (const client of own) client.release(true);
    await pool.end();
    await admin(`DROP DATABASE IF EXISTS ${name} WITH (FORCE)`);
  });
  return { url: databaseUrl(name), pool, connect };
}

/** Starts server.js and waits until it answers; `t.after` stops it. */
export async function startServer(t, databaseUrlToUse, extra = {}) {
  const port = await freePort();
  const base = `http://localhost:${port}`;
  const data = mkdtempSync(join(tmpdir(), "voicebench-auth-"));
  const env = {
    PATH: process.env.PATH, ENV: "selfhost", APP_URL: base, CORS_ORIGINS: base, AUTH_HOST: "127.0.0.1", AUTH_PORT: String(port),
    DATA_DIR: data, DATABASE_URL: databaseUrlToUse, BETTER_AUTH_SECRET: secret() + secret(), ...extra,
  };
  const child = spawn(process.execPath, ["server.js"], { cwd: import.meta.dirname, env, stdio: ["ignore", "pipe", "pipe"] });
  let output = "";
  let exited = false;
  for (const stream of [child.stdout, child.stderr]) stream.on("data", (chunk) => (output += chunk));
  const gone = new Promise((done) => child.once("exit", () => done((exited = true))));
  const stop = async () => {
    if (!exited) child.kill("SIGKILL");
    await gone;
    rmSync(data, { recursive: true, force: true });
  };
  t.after(stop);
  for (let waited = 0; ; waited += 50) {
    if (exited || waited > 20_000) throw new Error(`the auth server did not start:\n${output}`);
    const up = await fetch(`http://127.0.0.1:${port}/healthz`).then((r) => r.ok, () => false);
    if (up) break;
    await new Promise((done) => setTimeout(done, 50));
  }
  return { base: env.APP_URL, data: env.DATA_DIR, url: `http://127.0.0.1:${port}`, port, stop, output: () => output };
}

/** A browser on `server` (several take turns when given more than one): call(path, body, headers) keeps its cookies. */
export function browser(...servers) {
  const cookies = new Map();
  let turn = 0;
  const call = async (path, body, headers = {}) => {
    const server = servers[turn++ % servers.length];
    const res = await fetch(`${server.url}/api/auth${path}`, {
      method: body ? "POST" : "GET",
      redirect: "manual",
      headers: {
        // a new address each time: the limits per client are not what is tested here
        "x-forwarded-for": [10, ...randomBytes(3)].join("."),
        origin: server.base,
        cookie: [...cookies].map(([k, v]) => `${k}=${v}`).join("; "),
        ...(body ? { "content-type": "application/json" } : {}),
        ...headers,
      },
      body: body && JSON.stringify(body),
    });
    for (const line of res.headers.getSetCookie()) {
      const pair = line.split(";")[0];
      cookies.set(pair.slice(0, pair.indexOf("=")), pair.slice(pair.indexOf("=") + 1));
    }
    const text = await res.text();
    let data = null;
    try {
      data = text ? JSON.parse(text) : null;
    } catch {
      data = text;
    }
    return { status: res.status, data, text, headers: res.headers };
  };
  call.cookies = cookies;
  return call;
}
