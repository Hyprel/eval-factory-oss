// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// A first Google or Microsoft sign-in on a closed server, against Better Auth on an in-memory database with the
// provider's answer made up. Email sign-up and the races are in server.test.js. Run: node --test (in auth/).
import assert from "node:assert/strict";
import { test } from "node:test";
import { betterAuth, getCurrentAdapter } from "better-auth";
import { memoryAdapter } from "better-auth/adapters/memory";
import { organization } from "better-auth/plugins";
import { accessHooks } from "./access.js";
import { createLock } from "./lock.js";
import { organizationOptions } from "./organization.js";
import { checkSignup } from "./signup.js";

const BASE = "http://localhost:8080";
const DAY = 86_400_000;
const EMAIL = "asha@example.com";

function setup({ provider = "google", verified = true, invitation, users = 1, allowSignup = false, setup: setupCode = null } = {}) {
  const tables = { user: [], session: [], account: [], verification: [], organization: [], member: [], invitation: [] };
  for (let i = 0; i < users; i++) tables.user.push({ id: `u${i}`, email: `u${i}@example.com`, name: "U", emailVerified: false, createdAt: new Date(), updatedAt: new Date() });
  if (invitation) tables.invitation.push({ id: "inv", email: EMAIL, role: "viewer", organizationId: "o", inviterId: "u0", status: "pending", expiresAt: new Date(Date.now() + DAY), createdAt: new Date(), ...invitation });
  const lock = createLock({ connect: async () => ({ query: async () => {}, release: () => {}, on: () => {}, off: () => {} }) });
  const deps = { db: async () => getCurrentAdapter((await auth.$context).adapter), lock, allowSignup, setup: setupCode };
  const { hooks, beforeUserCreate } = accessHooks(deps);
  const auth = betterAuth({
    baseURL: BASE,
    secret: "test-secret-test-secret-test-secret-0123",
    database: memoryAdapter(tables),
    rateLimit: { enabled: false },
    socialProviders: {
      [provider]: {
        clientId: "id",
        clientSecret: "secret",
        verifyIdToken: async () => true,
        getUserInfo: async () => ({ user: { id: "p1", name: "Asha", email: EMAIL, emailVerified: verified }, data: { sub: "p1", oid: "p1", email: EMAIL, email_verified: verified } }),
      },
    },
    hooks,
    databaseHooks: { user: { create: { before: beforeUserCreate } } },
    plugins: [organization(organizationOptions(deps))],
  });
  const signIn = async (headers = {}) => {
    const request = new Request(`${BASE}/api/auth/sign-in/social`, {
      method: "POST",
      headers: { origin: BASE, "content-type": "application/json", ...headers },
      body: JSON.stringify({ provider, idToken: { token: "made-up" } }),
    });
    const res = await lock.run(() => auth.handler(request));
    return { status: res.status, text: await res.text(), created: tables.user.some((u) => u.email === EMAIL) };
  };
  return { signIn };
}

for (const provider of ["google", "microsoft"]) {
  test(`${provider}: a verified address with an open invitation gets an account`, async () => {
    const res = await setup({ provider, invitation: {} }).signIn();
    assert.equal(res.status, 200, res.text);
    assert.ok(res.created);
  });

  test(`${provider}: an unverified address does not, not even with the invitation's id`, async () => {
    const { signIn } = setup({ provider, verified: false, invitation: {} });
    for (const headers of [{}, { "x-invitation-id": "inv" }]) {
      const res = await signIn(headers);
      assert.notEqual(res.status, 200);
      assert.match(res.text, /signup_disabled/);
      assert.ok(!res.created);
    }
  });
}

test("no invitation, or one that is used, expired, someone else's or without a valid role: refused", async () => {
  const none = [undefined, { status: "accepted" }, { status: "canceled" }, { expiresAt: new Date(Date.now() - 1000) }, { email: "ravi@example.com" }, { role: "owner" }];
  for (const invitation of none) {
    const res = await setup({ invitation }).signIn();
    assert.ok(!res.created, JSON.stringify(invitation));
    assert.match(res.text, /signup_disabled/);
  }
});

test("the first account, and anyone on an open server, needs no invitation", async () => {
  assert.ok((await setup({ users: 0 }).signIn()).created);
  assert.ok((await setup({ allowSignup: true }).signIn()).created);
});

test("where the setup code applies, no provider sign-in makes the first account, on an open server either", async () => {
  const code = { code: () => "the-setup-code", matches: (given) => given === "the-setup-code" };
  for (const allowSignup of [false, true]) {
    const res = await setup({ users: 0, allowSignup, setup: code }).signIn({ "x-setup-code": "the-setup-code" });
    assert.ok(!res.created);
    assert.equal(res.status, 403);
    assert.match(res.text, /SETUP_CODE_REQUIRED/);
    assert.match(res.text, /with email and password/);
  }
  // the account hook alone refuses too, as on the way back from the provider
  const deps = { db: async () => ({ count: async () => 0 }), lock: { held: () => true }, allowSignup: true, setup: code };
  const ctx = { path: "/callback/:id", headers: new Headers({ "x-setup-code": "the-setup-code" }) };
  await assert.rejects(checkSignup(deps, { email: EMAIL, emailVerified: true }, ctx), (e) => e.body.code === "SETUP_CODE_REQUIRED");
  assert.ok((await setup({ allowSignup: true, setup: code }).signIn()).created, "later accounts need no code");
});
