// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// The database and secret-file settings, on real Postgres servers of the test's own (one TLS only, one SQL_ASCII without
// TLS). The cases are shared with tests/test_database_settings.py, so that both services read the same settings the same
// way. Needs `initdb` (a Postgres server's programs) and `openssl`. Run: node --test (in auth/).
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, before, test } from "node:test";
import pg from "pg";
import { readConfig } from "./config.js";
import { connectProblem, startProblem } from "./database-check.js";
import { clientOptions, openDatabase } from "./database.js";
import { databaseProblem, readDatabase } from "./database-url.js";
import { LOCK_POOL } from "./lock.js";
import { browser, freePort, secret, startServer } from "./testing.js";

const FIXTURES = join(import.meta.dirname, "..", "tests", "fixtures");
const CASES = JSON.parse(readFileSync(join(FIXTURES, "database_settings.json"), "utf8"));
const NAMES = ["DATABASE_URL", "DATABASE_URL_FILE", "DATABASE_CA_FILE", "DATABASE_URL_SETTING", "DEFAULT_DATABASE_URL", "DEFAULT_DATABASE_PASSWORD"];
const SCRIPT = join(FIXTURES, "postgres_servers.sh");
const dir = mkdtempSync(join(tmpdir(), "voicebench-pg-"));
const ports = {};
let missing = "";

before(async () => {
  for (const name of ["tls", "ascii", "closed"]) ports[name] = await freePort();
  const made = spawnSync(SCRIPT, ["start", dir, String(ports.tls), String(ports.ascii)], { encoding: "utf8", timeout: 120_000 });
  if (made.status === 3 && !process.env.CI) return void (missing = made.stderr.trim()); // in CI a skip would look like a pass
  assert.equal(made.status, 0, made.stderr);
  writeFileSync(join(dir, "broken.pem"), "-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n");
  writeFileSync(join(dir, "url"), "postgresql://u:p@from-file/d\n");
  writeFileSync(join(dir, "empty"), "\n");
});
after(() => {
  spawnSync(SCRIPT, ["stop", dir], { timeout: 60_000 });
  rmSync(dir, { recursive: true, force: true });
});

function filled(sentence, known) {
  let out = sentence;
  for (const [name, value] of [...Object.entries(CASES.says), ...Object.entries(known)]) out = out.replaceAll(`{${name}}`, value);
  return out;
}

/** Puts exactly these database settings in this process's environment. */
function use(env) {
  for (const name of NAMES) delete process.env[name];
  Object.assign(process.env, env);
}

function address({ at, password = CASES.password, db = "ready", mode, ca }) {
  const [server, host] = at.split(" ");
  const url = `postgresql://app${password ? `:${password}` : ""}@${host}:${ports[server]}/${db}${mode ? `?sslmode=${mode}` : ""}`;
  return { env: { DATABASE_URL: url, DATABASE_CA_FILE: ca ? join(dir, ca) : "" }, at: `${host}:${ports[server]}` };
}

test("the settings are read as the shared cases say", (t) => {
  if (missing) return t.skip(missing);
  for (const { env: raw, problem, is } of CASES.read) {
    const env = Object.fromEntries(Object.entries(raw).map(([k, v]) => [k, v.replaceAll("{ca}", dir)]));
    const label = JSON.stringify(raw);
    if (problem) {
      const said = databaseProblem(env);
      assert.equal(said, filled(problem, { ca: dir }), label);
      assert.doesNotMatch(said, /hunter2|\n/);
      assert.ok(readConfig(env).problems.includes(said), label);
      continue;
    }
    assert.equal(databaseProblem(env), "", label);
    const db = readDatabase(env);
    const got = { host: db.host, port: db.port, name: db.name, mode: db.mode, setting: db.setting, user: db.client.user ?? null, password: db.client.password ?? null };
    assert.deepEqual({ ...got, ...is }, got, label);
  }
});

test("connecting answers as the shared cases say", async (t) => {
  if (missing) return t.skip(missing);
  for (const one of CASES.connect) {
    const { env, at } = address(one);
    use(env);
    const label = JSON.stringify(one);
    assert.equal(await startProblem(), filled(one.problem ?? "", { at }), label);
    if (one.problem) continue;
    const client = new pg.Client(await clientOptions());
    await client.connect();
    const { rows } = await client.query("SELECT ssl FROM pg_stat_ssl WHERE pid = pg_backend_pid()");
    await client.end();
    assert.equal(rows[0].ssl, one.tls, label);
  }
});

const UNTRUSTED = "SELF_SIGNED_CERT_IN_CHAIN|UNABLE_TO_VERIFY_LEAF_SIGNATURE|UNABLE_TO_GET_ISSUER_CERT_LOCALLY";

test("the pools the server uses check the certificate, not only the start check", async (t) => {
  if (missing) return t.skip(missing);
  const encrypted = async (options) => {
    const pool = await openDatabase(options);
    try {
      return (await pool.query("SELECT ssl FROM pg_stat_ssl WHERE pid = pg_backend_pid()")).rows[0].ssl;
    } finally {
      await pool.end();
    }
  };
  for (const options of [{}, LOCK_POOL]) {
    use(address({ at: "tls localhost", ca: "ca.pem" }).env);
    assert.equal(await encrypted(options), true);
    use(address({ at: "tls localhost", ca: "other-ca.pem" }).env);
    await assert.rejects(encrypted(options), (error) => new RegExp(UNTRUSTED).test(error.code));
    use(address({ at: "tls 127.0.0.1", ca: "ca.pem" }).env);
    await assert.rejects(encrypted(options), { code: "ERR_TLS_CERT_ALTNAME_INVALID" });
  }
});

test("NODE_EXTRA_CA_CERTS, meant for providers, is not trusted for the database", (t) => {
  if (missing) return t.skip(missing);
  const { env } = address({ at: "tls localhost", mode: "verify-full" });
  const script = `import { openDatabase } from "./database.js";
    import tls from "node:tls";
    // the control: the same authority is trusted by a plain TLS client of this process
    console.log(tls.getCACertificates("extra").length);
    const pool = await openDatabase();
    await pool.query("SELECT 1").then(() => console.log("connected"), (error) => console.log(error.code));
    await pool.end();`;
  const ran = spawnSync(process.execPath, ["--input-type=module", "-e", script], {
    cwd: import.meta.dirname, encoding: "utf8", timeout: 30_000, env: { PATH: process.env.PATH, NODE_EXTRA_CA_CERTS: join(dir, "ca.pem"), ...env },
  });
  assert.match(ran.stdout, new RegExp(`^1\\n(${UNTRUSTED})\\n$`), ran.stderr);
});

test("an older Postgres is refused, and a password in a driver's message is masked", async (t) => {
  if (missing) return t.skip(missing);
  use(address({ at: "ascii localhost" }).env);
  assert.match(await startProblem(99), /^the database runs Postgres \d\d: version 99 or newer is needed$/);
  const database = readDatabase();
  assert.ok(!connectProblem(new Error(`odd: ${database.password}`), database).includes(database.password));
});

test("the server starts over TLS as an ordinary user in a schema of its own, with its secrets in files", async (t) => {
  if (missing) return t.skip(missing);
  const { env } = address({ at: "tls localhost", ca: "ca.pem" });
  const file = (name, content) => {
    writeFileSync(join(dir, name), `${content}\n`);
    return join(dir, name);
  };
  const code = secret();
  const base = "http://bench.example.test:8080";
  const server = await startServer(t, "", {
    DATABASE_URL_FILE: file("auth-url", env.DATABASE_URL), DATABASE_CA_FILE: env.DATABASE_CA_FILE,
    BETTER_AUTH_SECRET: "", BETTER_AUTH_SECRET_FILE: file("auth-secret", secret() + secret()), SETUP_CODE_FILE: file("code", code),
    ALLOW_INSECURE_HTTP: "true", APP_URL: base, CORS_ORIGINS: base,
  });
  assert.ok(!server.output().includes(code));
  const account = { email: "a@example.com", password: secret(), name: "A" };
  assert.equal((await browser(server)("/sign-up/email", account)).status, 403);
  const made = await browser(server)("/sign-up/email", account, { "x-setup-code": code });
  assert.equal(made.status, 200, made.text);
  assert.throws(() => readFileSync(join(server.data, "auth.secret")), /ENOENT/, "nothing is generated beside a given secret");

  const admin = new pg.Client({ host: "127.0.0.1", port: ports.tls, user: "postgres", database: "ready" });
  await admin.connect();
  const { rows } = await admin.query("SELECT schemaname, count(*)::int AS n FROM pg_tables WHERE tablename IN ('member', 'user', 'session') GROUP BY 1 ORDER BY 1");
  await admin.end();
  assert.deepEqual(rows, [{ schemaname: "app", n: 3 }, { schemaname: "public", n: 1 }]);

  // reset-password.js reads the same settings
  const reset = spawnSync(process.execPath, ["reset-password.js", account.email], {
    cwd: import.meta.dirname, encoding: "utf8", env: { PATH: process.env.PATH, APP_URL: base, DATABASE_URL_FILE: join(dir, "auth-url"), DATABASE_CA_FILE: env.DATABASE_CA_FILE },
  });
  assert.equal(reset.status, 0, reset.stderr);
  assert.match(reset.stdout, /reset-password#token=/);
});

test("a running server refuses a database whose certificate is no longer trusted, on both its pools; so does reset-password.js", async (t) => {
  if (missing) return t.skip(missing);
  const { env } = address({ at: "tls localhost", ca: "ca.pem" });
  const admin = new pg.Client({ host: "127.0.0.1", port: ports.tls, user: "postgres", database: "ready" });
  await admin.connect();
  /** A new certificate for the server, for the connections made from now on. */
  const resign = async (ca) => {
    assert.equal(spawnSync(SCRIPT, ["resign", dir, ca], { timeout: 30_000 }).status, 0);
    await new Promise((done) => setTimeout(done, 500));
  };
  const closeAll = () => admin.query("SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE usename = 'app'");
  t.after(async () => {
    await resign("ca");
    await admin.end();
  });
  const server = await startServer(t, "", env);
  await admin.query('TRUNCATE app."user" CASCADE'); // the first sign-up is one that takes the lock
  const email = "b@example.com";
  const signUp = () => browser(server)("/sign-up/email", { email, password: secret(), name: "B" });
  const status = async () => (await browser(server)("/app-status")).status;
  const reset = () => spawnSync(process.execPath, ["reset-password.js", email], { cwd: import.meta.dirname, encoding: "utf8", env: { PATH: process.env.PATH, ...env } });
  assert.equal(await status(), 200);

  await resign("other-ca");
  // the main pool still has its connection; the lock's opens its first one now
  assert.equal((await signUp()).status, 503, "the lock's pool");
  assert.match(server.output(), /could not take the lock: [^\n]*certificate/);
  await closeAll();
  assert.equal(await status(), 500, "the main pool");
  const refused = reset();
  assert.equal(refused.status, 1);
  assert.match(refused.stderr, /^voice-bench auth: [^\n]*certificate[^\n]*$/m);
  assert.equal(refused.stdout, "");

  await resign("ca");
  assert.equal(await status(), 200);
});

test("a database it cannot use stops the start with one line", (t) => {
  if (missing) return t.skip(missing);
  const { env } = address({ at: "ascii localhost", db: "ascii" });
  const ran = spawnSync(process.execPath, ["server.js"], {
    cwd: import.meta.dirname, encoding: "utf8", timeout: 30_000,
    env: { PATH: process.env.PATH, ENV: "selfhost", APP_URL: "http://localhost:8080", CORS_ORIGINS: "http://localhost:8080", DATA_DIR: dir, ...env },
  });
  assert.equal(ran.status, 1);
  assert.match(ran.stderr, /^voice-bench auth: refusing to start with ENV=selfhost: the database ascii is encoded as SQL_ASCII, not UTF8[^\n]*\n$/);
  assert.ok(!ran.stderr.includes(CASES.password));
});

test("BETTER_AUTH_SECRET and SETUP_CODE from files: one of the two, readable and not empty", (t) => {
  if (missing) return t.skip(missing);
  const path = join(dir, "s");
  writeFileSync(path, " twelve-chars-and-more \n");
  const read = (env) => readConfig({ ENV: "production", APP_URL: "https://x.test", CORS_ORIGINS: "https://x.test", ...env });
  assert.deepEqual(read({ BETTER_AUTH_SECRET_FILE: path }).problems, []);
  assert.equal(read({ BETTER_AUTH_SECRET_FILE: path, BETTER_AUTH_SECRET: "  " }).secret, "twelve-chars-and-more");
  assert.equal(read({ BETTER_AUTH_SECRET: "x", SETUP_CODE_FILE: path }).setupCode, "twelve-chars-and-more");
  for (const name of ["BETTER_AUTH_SECRET", "SETUP_CODE"]) {
    const given = name === "SETUP_CODE" ? { BETTER_AUTH_SECRET: "x" } : {};
    assert.deepEqual(read({ ...given, [name]: "a-secret-value", [`${name}_FILE`]: path }).problems, [`${name} and ${name}_FILE are both set: keep one of them`]);
    assert.deepEqual(read({ ...given, [`${name}_FILE`]: "hunter2-hunter2=" }).problems, [`${name}_FILE must be a path to a file, such as /run/secrets/name`]);
    assert.deepEqual(read({ ...given, [`${name}_FILE`]: join(dir, "empty") }).problems, [`${name}_FILE: ${join(dir, "empty")} is empty`]);
  }
});
