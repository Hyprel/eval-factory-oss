// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// Deleting organizations, against Better Auth itself on an in-memory database. Run: node --test (in auth/).
import assert from "node:assert/strict";
import { test } from "node:test";
import { betterAuth } from "better-auth";
import { memoryAdapter } from "better-auth/adapters/memory";
import { organization } from "better-auth/plugins";
import { organizationOptions } from "./organization.js";

const BASE = "http://localhost:8080";
const PASSWORD = "test password";

async function setup() {
  const db = { user: [], session: [], account: [], verification: [], organization: [], member: [], invitation: [] };
  const auth = betterAuth({
    baseURL: BASE,
    secret: "test-secret-test-secret-test-secret-0123",
    database: memoryAdapter(db),
    emailAndPassword: { enabled: true },
    rateLimit: { enabled: false },
    plugins: [organization(organizationOptions({ db: async () => (await auth.$context).adapter, allowSignup: true }))],
  });

  /** Signs a person up and answers a function that calls the server as their browser does, over HTTP. */
  const person = async (name) => {
    const cookies = new Map();
    const call = async (path, body) => {
      const headers = { origin: BASE, cookie: [...cookies].map(([k, v]) => `${k}=${v}`).join("; ") };
      if (body) headers["content-type"] = "application/json";
      const res = await auth.handler(new Request(`${BASE}/api/auth${path}`, { method: body ? "POST" : "GET", headers, body: body && JSON.stringify(body) }));
      for (const line of res.headers.getSetCookie()) {
        const [pair] = line.split(";");
        cookies.set(pair.slice(0, pair.indexOf("=")), pair.slice(pair.indexOf("=") + 1));
      }
      const text = await res.text();
      return { status: res.status, data: text ? JSON.parse(text) : null };
    };
    const signedUp = await call("/sign-up/email", { email: `${name}@example.com`, password: PASSWORD, name });
    assert.equal(signedUp.status, 200);
    call.userId = signedUp.data.user.id;
    return call;
  };
  const create = async (call, slug, metadata) => {
    const made = await call("/organization/create", { name: slug, slug, metadata });
    assert.equal(made.status, 200);
    return made.data.id;
  };
  const exists = (id) => db.organization.some((o) => o.id === id);
  return { db, auth, person, create, exists };
}

test("a normal organization is never deleted, whatever its metadata looks like", async () => {
  const { person, create, exists } = await setup();
  const owner = await person("asha");
  const lookalikes = [undefined, {}, { demo: false }, { demo: "true" }, { demo: 1 }, { nested: { demo: true } }];
  for (const [i, metadata] of lookalikes.entries()) {
    const id = await create(owner, `normal-${i}`, metadata);
    const res = await owner("/organization/delete", { organizationId: id, metadata: { demo: true }, organization: { metadata: { demo: true } } });
    assert.equal(res.status, 403);
    assert.equal(res.data.code, "ORGANIZATION_DELETION_DISABLED");
    assert.ok(exists(id));
  }
});

test("its admin deletes a demo; the session then has no open organization and another can be opened", async () => {
  const { db, person, create, exists } = await setup();
  const owner = await person("asha");
  const own = await create(owner, "own");
  const demo = await create(owner, "demo-1", { demo: true });
  assert.equal((await owner("/get-session")).data.session.activeOrganizationId, demo);

  assert.equal((await owner("/organization/delete", { organizationId: demo })).status, 200);
  assert.ok(!exists(demo));
  assert.ok(!db.member.some((m) => m.organizationId === demo));
  const session = (await owner("/get-session")).data;
  assert.ok(session.user, "still signed in");
  assert.equal(session.session.activeOrganizationId, null);

  assert.deepEqual((await owner("/organization/list")).data.map((o) => o.id), [own]);
  assert.equal((await owner("/organization/set-active", { organizationId: own })).status, 200);
  assert.equal((await owner("/get-session")).data.session.activeOrganizationId, own);
});

test("a viewer and a stranger cannot delete a demo", async () => {
  const { auth, person, create, exists } = await setup();
  const owner = await person("asha");
  const demo = await create(owner, "demo-1", { demo: true });
  const viewer = await person("viewer");
  await auth.api.addMember({ body: { userId: viewer.userId, organizationId: demo, role: "viewer" } });
  assert.equal((await viewer("/organization/delete", { organizationId: demo })).status, 403);
  const stranger = await person("ravi");
  assert.equal((await stranger("/organization/delete", { organizationId: demo })).status, 400);
  assert.ok(exists(demo));
});

test("an update cannot add or remove the demo mark", async () => {
  const { person, create, exists } = await setup();
  const owner = await person("asha");
  const normal = await create(owner, "normal", { colour: "blue" });
  const demo = await create(owner, "demo-1", { demo: true });
  const update = (organizationId, data) => owner("/organization/update", { organizationId, data });

  // the demo is the open organization here: the check must read the one being updated
  assert.equal((await update(normal, { metadata: { demo: true } })).status, 403);
  assert.equal((await owner("/organization/delete", { organizationId: normal })).status, 403);
  assert.ok(exists(normal));
  assert.equal((await update(demo, { metadata: {} })).status, 403);

  // with no organization named, the open one is updated
  await owner("/organization/set-active", { organizationId: normal });
  assert.equal((await owner("/organization/update", { data: { metadata: { demo: true } } })).status, 403);

  // everything else can still change
  assert.equal((await update(normal, { name: "Renamed", metadata: { colour: "red" } })).status, 200);
  assert.equal((await update(demo, { name: "Our demo" })).status, 200);
  assert.equal((await owner("/organization/delete", { organizationId: demo })).status, 200);
});
