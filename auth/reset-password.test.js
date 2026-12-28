// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// The password reset link, against Better Auth itself on an in-memory database. Run: node --test (in auth/).
import assert from "node:assert/strict";
import { test } from "node:test";
import { betterAuth } from "better-auth";
import { memoryAdapter } from "better-auth/adapters/memory";
import { VALID_MINUTES, resetLink } from "./reset-password.js";

const EMAIL = "asha@example.com";
const tokenOf = (link) => new URLSearchParams(new URL(link).hash.slice(1)).get("token");

async function setup() {
  const db = { user: [], session: [], account: [], verification: [] };
  const auth = betterAuth({
    baseURL: "http://localhost:8080",
    secret: "test-secret-test-secret-test-secret-0123",
    database: memoryAdapter(db),
    emailAndPassword: { enabled: true, minPasswordLength: 8, revokeSessionsOnPasswordReset: true },
  });
  await auth.api.signUpEmail({ body: { email: EMAIL, password: "old password", name: "Asha" } });
  return { db, auth, context: await auth.$context };
}
const signIn = (auth, password) => auth.api.signInEmail({ body: { email: EMAIL, password } });
const reset = (auth, token, newPassword = "new password") => auth.api.resetPassword({ body: { token, newPassword } });

test("the link sets a new password once and signs every session out", async () => {
  const { db, auth, context } = await setup();
  const link = await resetLink(context, " Asha@Example.com ", "http://localhost:8080/");
  assert.match(link, /^http:\/\/localhost:8080\/reset-password#token=[\w-]{32}$/);
  assert.ok(await signIn(auth, "old password"), "the old password works until the link is used");
  assert.ok(db.session.length > 0);

  await reset(auth, tokenOf(link));
  assert.equal(db.session.length, 0);
  await assert.rejects(signIn(auth, "old password"));
  assert.ok(await signIn(auth, "new password"));
  await assert.rejects(reset(auth, tokenOf(link), "third password"), /token/i);
});

test("a short password does not use the link up", async () => {
  const { auth, context } = await setup();
  const token = tokenOf(await resetLink(context, EMAIL, "http://localhost:8080"));
  await assert.rejects(reset(auth, token, "short"), /short/i);
  await reset(auth, token);
});

test("an expired or made-up link is refused", async () => {
  const { db, auth, context } = await setup();
  const token = tokenOf(await resetLink(context, EMAIL, "http://localhost:8080"));
  const left = db.verification[0].expiresAt - Date.now();
  assert.ok(left > (VALID_MINUTES - 1) * 60_000 && left <= VALID_MINUTES * 60_000);
  db.verification[0].expiresAt = new Date(Date.now() - 1000);
  await assert.rejects(reset(auth, token), /token/i);
  await assert.rejects(reset(auth, "made-up"), /token/i);
});

test("no account, no link", async () => {
  const { db, context } = await setup();
  assert.equal(await resetLink(context, "nobody@example.com", "http://localhost:8080"), null);
  assert.equal(db.verification.length, 0);
});
