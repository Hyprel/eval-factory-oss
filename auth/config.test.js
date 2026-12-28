// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// Which settings the sign-in service starts with. Run: node --test (in auth/).
import assert from "node:assert/strict";
import { test } from "node:test";
import { readConfig } from "./config.js";

const HTTP = "http://10.0.0.5:8080";
const read = (env) => readConfig({ ENV: "selfhost", APP_URL: "https://bench.example.test", CORS_ORIGINS: "https://bench.example.test", ...env });

test("plain http is for this machine only, unless ALLOW_INSECURE_HTTP is on", () => {
  assert.deepEqual(read({}).problems, []);
  for (const local of ["http://localhost:8080", "http://127.0.0.1:8080", "http://[::1]:8080"]) assert.deepEqual(read({ APP_URL: local, CORS_ORIGINS: local }).problems, []);
  for (const off of [undefined, "", "false", "0", "maybe"]) {
    const { problems, insecureHttp } = read({ APP_URL: HTTP, CORS_ORIGINS: HTTP, ALLOW_INSECURE_HTTP: off });
    assert.equal(insecureHttp, false);
    assert.equal(problems.length, 2);
    for (const problem of problems) assert.match(problem, /ALLOW_INSECURE_HTTP=true/);
  }
  for (const on of ["true", "TRUE", " true ", "1"]) assert.deepEqual(read({ APP_URL: HTTP, CORS_ORIGINS: HTTP, ALLOW_INSECURE_HTTP: on }).problems, []);
});

test("a restore that did not finish keeps the service from starting", () => {
  for (const none of [undefined, "", " "]) assert.deepEqual(read({ RESTORE_UNFINISHED: none }).problems, []);
  assert.match(read({ RESTORE_UNFINISHED: "bench-2/0a1b" }).problems.join(), /^the restore into bench-2 did not finish.*Run restore\.py again/);
});

test("ALLOW_INSECURE_HTTP allows http, not anything", () => {
  for (const bad of ["ftp://x", "bench.example.test", "http://"]) {
    const { problems } = read({ APP_URL: bad, CORS_ORIGINS: bad, ALLOW_INSECURE_HTTP: "true" });
    assert.equal(problems.length, 2, bad);
  }
  assert.match(read({ CORS_ORIGINS: "", ALLOW_INSECURE_HTTP: "true" }).problems.join(), /CORS_ORIGINS must/);
});

test("production never allows http, and is not told about the setting", () => {
  const { problems, insecureHttp } = read({ ENV: "production", BETTER_AUTH_SECRET: "x", APP_URL: HTTP, CORS_ORIGINS: HTTP, ALLOW_INSECURE_HTTP: "true" });
  assert.equal(insecureHttp, false);
  assert.equal(problems.length, 2);
  assert.doesNotMatch(problems.join(), /ALLOW_INSECURE_HTTP/);
});

test("COOKIE_PREFIX: letters, digits, - and _; anything else refuses to start, in every environment", () => {
  assert.equal(read({}).cookiePrefix, "better-auth");
  assert.equal(read({ COOKIE_PREFIX: "" }).cookiePrefix, "better-auth");
  assert.equal(read({ COOKIE_PREFIX: "bench_2-b" }).cookiePrefix, "bench_2-b");
  for (const bad of ["a b", "a.b", "a;b", "a=b", "é", " ", "a\n"]) {
    for (const ENV of ["selfhost", "production", ""]) assert.match(read({ ENV, COOKIE_PREFIX: bad }).problems.join(), /COOKIE_PREFIX/, JSON.stringify(bad));
  }
});

test("the setup code applies to a self-hosted server that is not on this machine only", () => {
  assert.equal(read({}).setupCodeApplies, true);
  assert.equal(read({ APP_URL: HTTP, ALLOW_INSECURE_HTTP: "true" }).setupCodeApplies, true);
  assert.equal(read({ APP_URL: "https://localhost.example.test" }).setupCodeApplies, true);
  for (const url of ["http://localhost:8080", "http://127.0.0.1", "https://localhost", "http://[::1]:8080"]) assert.equal(read({ APP_URL: url }).setupCodeApplies, false, url);
  assert.equal(read({ ENV: "production" }).setupCodeApplies, false);
  assert.equal(readConfig({ APP_URL: HTTP }).setupCodeApplies, false);
});

test("SETUP_CODE: at least 12 plain characters", () => {
  for (const bad of ["short", "elevenchars", "   padded   ", "longenoughbuté"]) assert.match(read({ SETUP_CODE: bad }).problems.join(), /SETUP_CODE must have at least 12/, bad);
  for (const good of ["", "twelve-chars", "with a space in it"]) assert.deepEqual(read({ SETUP_CODE: good }).problems, []);
});

test("older roles are moved unasked on a self-hosted server only", () => {
  for (const value of [undefined, "true", "false"]) assert.equal(read({ MIGRATE_ROLES: value }).migrateRoles, "viewer");
  for (const ENV of ["", "production", "e2e"]) {
    assert.equal(read({ ENV }).migrateRoles, "");
    assert.equal(read({ ENV, MIGRATE_ROLES: "true" }).migrateRoles, "viewer");
    assert.equal(read({ ENV, MIGRATE_ROLES: "false" }).migrateRoles, "");
    assert.equal(read({ ENV, MIGRATE_ROLES: " Everyone-Admin " }).migrateRoles, "admin");
  }
});

test("MIGRATE_ROLES: a value that is not known is refused, and everyone-admin on a self-hosted server", () => {
  const about = (env) => read(env).problems.filter((p) => p.includes("MIGRATE_ROLES")).join();
  for (const ENV of ["", "production", "selfhost"]) {
    for (const bad of ["everyone", "admin", "viewer", "everyone_admin", "ture"]) assert.match(about({ ENV, MIGRATE_ROLES: bad }), /MIGRATE_ROLES must be true/, `${ENV} ${bad}`);
    for (const good of [undefined, "", "true", "false", "0", "yes"]) assert.equal(about({ ENV, MIGRATE_ROLES: good }), "", `${ENV} ${good}`);
  }
  for (const ENV of ["", "production"]) assert.equal(about({ ENV, MIGRATE_ROLES: "everyone-admin" }), "");
  assert.match(about({ MIGRATE_ROLES: "everyone-admin" }), /is not for ENV=selfhost/);
  assert.equal(read({ MIGRATE_ROLES: "everyone-admin" }).migrateRoles, "viewer");
});

test("sign-up is closed by default on a self-hosted server only", () => {
  assert.equal(read({}).allowSignup, false);
  assert.equal(read({ ALLOW_SIGNUP: "true" }).allowSignup, true);
  assert.equal(readConfig({}).allowSignup, true);
  assert.deepEqual(readConfig({}).problems, []);
});
