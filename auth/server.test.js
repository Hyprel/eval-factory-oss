// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// Roles, invitations and sign-up on the running server (server.js) with a real Postgres, as a browser sees them.
// Run: TEST_DATABASE_URL=postgresql://USER@HOST:PORT/ANY node --test (in auth/).
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { chmodSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join as joinPath } from "node:path";
import { test } from "node:test";
import { betterAuth } from "better-auth";
import { memoryAdapter } from "better-auth/adapters/memory";
import { organization } from "better-auth/plugins";
import { ORGANIZATION_ROUTES } from "./access.js";
import { organizationOptions } from "./organization.js";
import { migrateRoles } from "./roles.js";
import { browser, freshDatabase, needsPostgres, secret, startServer } from "./testing.js";

const PASSWORD = secret();
const VIEW_ONLY = "Viewers can only look. Ask an admin to make this change.";
let serial = 0;
const unique = (word) => `${word}-${++serial}`;

/** A self-hosted server that others can reach: its first account needs the setup code. */
const REACHABLE = { ALLOW_INSECURE_HTTP: "true", APP_URL: "http://bench.example.test:8080", CORS_ORIGINS: "http://bench.example.test:8080" };
const account = (email) => ({ email, password: PASSWORD, name: "A" });

/** A server and helpers on it. The first account (`admin`) has a project (`org`). */
async function setup(t, env) {
  const { url, pool, connect } = await freshDatabase(t);
  const server = await startServer(t, url, env);
  const sql = async (text, values) => (await pool.query(text, values)).rows;
  const signUp = async (email, headers, on = [server]) => {
    const call = browser(...on);
    const res = await call("/sign-up/email", { email, password: PASSWORD, name: email.split("@")[0] }, headers);
    call.email = email;
    call.userId = res.data?.user?.id;
    return { call, res };
  };
  const { call: admin, res } = await signUp("first@example.com");
  assert.equal(res.status, 200, res.text);
  const createProject = async (call, metadata) => {
    const slug = unique("p");
    const made = await call("/organization/create", { name: slug, slug, metadata });
    assert.equal(made.status, 200, made.text);
    return made.data.id;
  };
  const org = await createProject(admin);
  const invite = async (email, role, by = admin, organizationId = org) => {
    const made = await by("/organization/invite-member", { email, role, organizationId });
    assert.equal(made.status, 200, made.text);
    return made.data.id;
  };
  /** Invited, signed up through the invitation, accepted. */
  const join = async (role, organizationId = org) => {
    const email = `${unique(role)}@example.com`;
    const id = await invite(email, role, admin, organizationId);
    const { call, res: up } = await signUp(email, { "x-invitation-id": id });
    assert.equal(up.status, 200, up.text);
    const accepted = await call("/organization/accept-invitation", { invitationId: id });
    assert.equal(accepted.status, 200, accepted.text);
    call.memberId = accepted.data.member.id;
    return call;
  };
  const role = async (call) => (await call("/get-session")).data.role;
  return { server, url, pool, connect, sql, admin, org, signUp, createProject, invite, join, role };
}

test("roles are admin and viewer; a change or removal applies to the next request", needsPostgres, async (t) => {
  const { admin, org, join, role, sql, invite } = await setup(t);
  assert.equal(await role(admin), "admin");
  const viewer = await join("viewer");
  assert.equal(await role(viewer), "viewer");

  await t.test("no other role can be given, by invitation or change", async () => {
    for (const bad of ["owner", "member", "admin,viewer", "viewer,admin", ["admin", "viewer"], ["owner"], "Admin", "", "root"]) {
      const invited = await admin("/organization/invite-member", { email: `${unique("bad")}@example.com`, role: bad });
      assert.equal(invited.status, 400, `invite as ${bad}: ${invited.text}`);
      const changed = await admin("/organization/update-member-role", { memberId: viewer.memberId, role: bad });
      assert.equal(changed.status, 400, `change to ${bad}: ${changed.text}`);
    }
    assert.deepEqual(await sql(`SELECT DISTINCT role FROM "invitation"`), [{ role: "viewer" }]);
    assert.equal(await role(viewer), "viewer");
  });

  assert.equal((await admin("/organization/update-member-role", { memberId: viewer.memberId, role: "admin" })).status, 200);
  assert.equal(await role(viewer), "admin");
  assert.equal((await viewer("/organization/list-invitations")).status, 200);
  assert.equal((await admin("/organization/update-member-role", { memberId: viewer.memberId, role: "viewer" })).status, 200);
  assert.equal(await role(viewer), "viewer");
  assert.equal((await viewer("/organization/list-invitations")).status, 403);

  await t.test("an unknown role in the database is no role", async () => {
    await invite(`${unique("pending")}@example.com`, "viewer");
    for (const bad of ["owner", "member", "", "Admin", " admin", "admin,x", "viewer,x"]) {
      await sql(`UPDATE "member" SET role = $1 WHERE id = $2`, [bad, viewer.memberId]);
      const session = (await viewer("/get-session")).data;
      assert.equal(session.role, null, bad);
      assert.equal(session.organization, null);
      assert.deepEqual((await viewer("/organization/list")).data, []);
      for (const [name, kind] of Object.entries(ORGANIZATION_ROUTES)) {
        if (kind === "self" || name === "cancel-invitation") continue;
        const read = name.startsWith("get-") || name.startsWith("list-");
        const res = read ? await viewer(`/organization/${name}?organizationId=${org}`) : await viewer(`/organization/${name}`, { organizationId: org, data: {}, permissions: {} });
        assert.equal(res.status, 403, `${name} as '${bad}': ${res.text}`);
      }
      const made = await viewer("/organization/create", { name: "x", slug: unique("x") });
      assert.equal(made.status, 403);
    }
    await sql(`UPDATE "member" SET role = 'viewer' WHERE id = $1`, [viewer.memberId]);
    assert.equal((await viewer("/organization/list")).data.length, 1);
  });

  assert.equal((await admin("/organization/remove-member", { memberIdOrEmail: viewer.email })).status, 200);
  assert.equal(await role(viewer), null);
  assert.equal((await viewer("/organization/get-full-organization")).status, 403);
});

test("a viewer cannot change anything in the project, nor see an invitation", needsPostgres, async (t) => {
  const { admin, org, join, invite, sql, role } = await setup(t);
  const viewer = await join("viewer");
  const other = await join("viewer");
  const invited = `${unique("new")}@example.com`;
  const id = await invite(invited, "admin");
  const adminMember = (await admin("/organization/get-active-member")).data.id;
  const state = () => sql(`SELECT 'm' AS kind, id, role AS a, '' AS b FROM "member" UNION ALL SELECT 'i', id, role, status FROM "invitation"
    UNION ALL SELECT 'o', id, name, coalesce(metadata, '') FROM "organization" ORDER BY 1, 2`);
  const before = await state();

  const writes = {
    update: [{ data: { name: "Mine" } }, { data: { metadata: { demo: true } }, organizationId: org }],
    delete: [{ organizationId: org }],
    "invite-member": [{ email: "x@example.com", role: "viewer" }, { email: invited, role: "admin", resend: true, organizationId: org }],
    "cancel-invitation": [{ invitationId: id }],
    "remove-member": [{ memberIdOrEmail: other.memberId }, { memberIdOrEmail: "first@example.com" }, { memberIdOrEmail: viewer.memberId, organizationId: org }],
    "update-member-role": [{ memberId: viewer.memberId, role: "admin" }, { memberId: adminMember, role: "viewer", organizationId: org }],
  };
  const query = `?organizationId=made-up`; // the route reads the body: a project named elsewhere must not mislead the check
  for (const [name, bodies] of Object.entries(writes)) {
    for (const body of bodies) {
      for (const path of [name, name + query, `${name}/`, `/${name}`]) {
        const res = await viewer(`/organization/${path}`, body);
        if (path === name || path === name + query) assert.deepEqual([res.status, res.data.message], [403, VIEW_ONLY], path);
        else assert.ok([403, 404].includes(res.status), `${path}: ${res.status}`);
      }
    }
  }
  assert.equal((await viewer("/organization/create", { name: "x", slug: "x" })).data.message, "Only admins can create projects");
  assert.deepEqual(await state(), before);

  await t.test("no answer to a viewer holds the invitation's id", async () => {
    const own = [`organizationId=${org}`, ""];
    for (const name of Object.keys(ORGANIZATION_ROUTES)) {
      for (const q of own) {
        const res = await viewer(`/organization/${name}?${q}`);
        assert.ok(!res.text.includes(id), name);
      }
    }
    for (const field of ["id", "role", "status", "invitation.id"]) {
      const res = await viewer(`/organization/list-members?filterField=${field}&filterValue=${id}&sortBy=${field}`);
      assert.ok(!res.text.includes(id), field);
    }
    assert.equal((await viewer(`/organization/list-invitations`)).status, 403);
    assert.deepEqual((await viewer("/organization/get-full-organization")).data.invitations, []);
    assert.equal((await viewer(`/organization/get-invitation?id=${id}`)).status, 403);
    assert.ok(!(await viewer("/get-session")).text.includes(id));
    // the check itself: an admin does see it
    assert.ok((await admin("/organization/get-full-organization")).text.includes(id));
  });

  await t.test("server-only, team and dynamic-role routes are not there", async () => {
    for (const name of ["add-member", "create-team", "list-teams", "remove-team", "update-team", "set-active-team", "add-team-member", "create-role", "update-role", "delete-role", "list-roles", "get-role"]) {
      for (const body of [undefined, { organizationId: org, userId: viewer.userId, role: "admin", permission: {} }]) {
        assert.equal((await viewer(`/organization/${name}`, body)).status, 404, name);
      }
    }
  });

  await t.test("nor another way in: the session, the account", async () => {
    await viewer("/update-session", { role: "admin", activeOrganizationId: "made-up" });
    await viewer("/update-user", { role: "admin", emailVerified: true, email: invited });
    assert.equal(await role(viewer), "viewer");
    assert.notEqual((await viewer("/change-email", { newEmail: invited })).status, 200);
    assert.notEqual((await viewer("/delete-user", { password: PASSWORD })).status, 200);
    const [user] = await sql(`SELECT email, "emailVerified" FROM "user" WHERE id = $1`, [viewer.userId]);
    assert.deepEqual(user, { email: viewer.email, emailVerified: false });
  });

  await t.test("what a viewer may do", async () => {
    const second = (await admin("/organization/create", { name: "Second", slug: "second" })).data.id;
    const first = await invite(viewer.email, "viewer", admin, second);
    assert.equal((await viewer(`/organization/get-invitation?id=${first}`)).status, 200);
    assert.equal((await viewer("/organization/reject-invitation", { invitationId: first })).status, 200);
    const again = await invite(viewer.email, "viewer", admin, second);
    assert.equal((await viewer("/organization/accept-invitation", { invitationId: again })).status, 200);
    assert.equal((await viewer("/organization/set-active", { organizationId: org })).status, 200);
    assert.equal((await viewer("/get-session")).data.organization.id, org);
    assert.equal((await viewer("/organization/list-members")).status, 200);
    assert.equal((await viewer("/two-factor/enable", { password: PASSWORD })).status, 200);
    const next = secret();
    assert.equal((await viewer("/change-password", { currentPassword: PASSWORD, newPassword: next })).status, 200);
    assert.equal((await viewer("/organization/leave", { organizationId: org })).status, 200);
    assert.equal((await viewer("/sign-out", {})).status, 200);
    assert.equal((await viewer("/get-session")).data, null);
  });
});

test("every organization route the plugin has is listed, and no more", async () => {
  const auth = betterAuth({
    baseURL: "http://localhost", secret: secret() + secret(), database: memoryAdapter({}),
    plugins: [organization(organizationOptions({ db: async () => null, allowSignup: false }))],
  });
  const paths = Object.values(auth.api).map((e) => e.path).filter((p) => p?.startsWith("/organization/"));
  assert.deepEqual(paths.map((p) => p.slice("/organization/".length)).sort(), Object.keys(ORGANIZATION_ROUTES).sort());
});

test("a closed server: an account needs the invitation's id and its address", needsPostgres, async (t) => {
  const { signUp, invite, sql, admin, org } = await setup(t);
  const users = async () => (await sql(`SELECT count(*)::int AS n FROM "user"`))[0].n;
  const email = "asha@example.com";
  const id = await invite(email, "viewer");
  const start = await users();
  const refused = async (address, headers) => {
    const { res } = await signUp(address, headers);
    assert.deepEqual([res.status, res.data.code], [403, "signup_disabled"], JSON.stringify(headers));
  };
  await refused(email); // the address alone
  await refused(email, { "x-invitation-id": "made-up" });
  await refused("ravi@example.com", { "x-invitation-id": id }); // the id alone
  await refused("first@example.com"); // does not tell that this address has an account
  await refused("first@example.com", { "x-invitation-id": id });

  const set = (column, value) => sql(`UPDATE "invitation" SET "${column}" = $1 WHERE id = $2`, [value, id]);
  for (const [column, bad, good] of [["status", "canceled", "pending"], ["status", "accepted", "pending"], ["role", "owner", "viewer"], ["expiresAt", new Date(Date.now() - 1000), new Date(Date.now() + 60_000)]]) {
    await set(column, bad);
    await refused(email, { "x-invitation-id": id });
    await set(column, good);
  }
  assert.equal(await users(), start);

  const { call, res } = await signUp("Asha@Example.com", { "x-invitation-id": id });
  assert.equal(res.status, 200, res.text);
  assert.equal((await call("/get-session")).data.role, null, "an account alone gives no role");
  assert.equal((await call("/organization/create", { name: "x", slug: "x" })).status, 403, "invited people cannot create projects");
  await set("role", "owner");
  assert.equal((await call("/organization/accept-invitation", { invitationId: id })).status, 403);
  await set("role", "viewer");
  assert.equal((await call("/organization/accept-invitation", { invitationId: id })).status, 200);
  assert.equal((await call("/get-session")).data.role, "viewer");

  await t.test("a second membership of the same project is refused", async () => {
    await sql(`INSERT INTO "invitation" (id, email, role, "organizationId", "inviterId", status, "expiresAt", "createdAt") VALUES ('dup', $1, 'admin', $2, $3, 'pending', now() + interval '1 day', now())`, [email, org, admin.userId]);
    assert.equal((await call("/organization/accept-invitation", { invitationId: "dup" })).status, 400);
    assert.equal((await call("/get-session")).data.role, "viewer");
  });
});

test("an open server: anyone signs up and creates a first project; a viewer still cannot", needsPostgres, async (t) => {
  const { signUp, createProject, join, admin } = await setup(t, { ALLOW_SIGNUP: "true" });
  const { call, res } = await signUp("walk-in@example.com");
  assert.equal(res.status, 200);
  await createProject(call);
  await createProject(call); // now an admin
  const viewer = await join("viewer");
  assert.equal((await viewer("/organization/create", { name: "x", slug: "x" })).data.message, "Only admins can create projects");
  await createProject(admin);
});

test("a demo is deleted by its admin; the real project stays", needsPostgres, async (t) => {
  const { admin, org, createProject, join, sql } = await setup(t);
  const demo = await createProject(admin, { demo: true });
  const viewer = await join("viewer", demo);
  assert.equal((await viewer("/organization/delete", { organizationId: demo })).status, 403);
  assert.equal((await admin("/organization/delete", { organizationId: org })).status, 403);
  assert.equal((await admin("/organization/delete", { organizationId: demo })).status, 200);
  assert.deepEqual(await sql(`SELECT id FROM "organization"`), [{ id: org }]);
});

test("the last admin stays, however many requests arrive at once, on two servers", needsPostgres, async (t) => {
  const { server, url, admin, org, join, sql, role } = await setup(t, { BETTER_AUTH_SECRET: "s".repeat(20) + PASSWORD });
  const viewer = await join("viewer");
  const me = (await admin("/organization/get-active-member")).data.id;
  const alone = {
    leave: ["/organization/leave", { organizationId: org }],
    "remove by id": ["/organization/remove-member", { memberIdOrEmail: me }],
    "remove by email": ["/organization/remove-member", { memberIdOrEmail: "first@example.com" }],
    demote: ["/organization/update-member-role", { memberId: me, role: "viewer" }],
  };
  for (const [what, [path, body]] of Object.entries(alone)) {
    const res = await admin(path, body);
    assert.deepEqual([res.status, res.data.code], [400, "LAST_ADMIN"], what);
    assert.match(res.data.message, /at least one admin/);
  }
  assert.equal(await role(admin), "admin");
  assert.equal(await role(viewer), "viewer");

  // three admins, each doing something to themselves or another, every request on either server
  const twin = await startServer(t, url, { BETTER_AUTH_SECRET: "s".repeat(20) + PASSWORD, APP_URL: server.base, CORS_ORIGINS: server.base });
  const members = await Promise.all(["admin", "admin", "admin"].map((r) => join(r)));
  await sql(`DELETE FROM "member" WHERE id = $1`, [me]);
  const people = [];
  for (const [i, m] of members.entries()) {
    const call = i % 2 ? browser(twin, server) : browser(server, twin); // neighbours are never on the same server
    for (const [k, v] of m.cookies) call.cookies.set(k, v);
    people.push(Object.assign(call, { memberId: m.memberId, email: m.email, userId: m.userId }));
  }
  const reset = async () => {
    await sql(`DELETE FROM "member" WHERE role = 'admin' OR "userId" = ANY($1)`, [people.map((p) => p.userId)]);
    for (const p of people) await sql(`INSERT INTO "member" (id, "organizationId", "userId", role, "createdAt") VALUES ($1, $2, $3, 'admin', now())`, [p.memberId, org, p.userId]);
  };
  const leave = (p) => p("/organization/leave", { organizationId: org });
  const demote = (p, q) => p("/organization/update-member-role", { organizationId: org, memberId: q.memberId, role: "viewer" });
  const remove = (p, q) => p("/organization/remove-member", { organizationId: org, memberIdOrEmail: q.memberId });
  const [a, b, c] = people;
  const rounds = {
    "all leave": () => [leave(a), leave(b), leave(c)],
    "all step down": () => [demote(a, a), demote(b, b), demote(c, c)],
    "all remove themselves": () => [remove(a, a), remove(b, b), remove(c, c)],
    "each demotes the next": () => [demote(a, b), demote(b, c), demote(c, a)],
    "each removes the next": () => [remove(a, b), remove(b, c), remove(c, a)],
    mixed: () => [leave(a), demote(b, b), remove(c, b), demote(a, c), leave(c)],
  };
  for (const [what, start] of Object.entries(rounds)) {
    for (let i = 0; i < 40; i++) {
      await reset();
      const results = await Promise.all(start());
      const [{ n }] = await sql(`SELECT count(*)::int AS n FROM "member" WHERE role = 'admin' AND "organizationId" = $1`, [org]);
      assert.ok(n >= 1, `${what}, round ${i}: no admin left (${results.map((r) => r.status)})`);
      assert.ok(results.some((r) => r.status === 200), `${what}: ${results.map((r) => r.text)}`);
      assert.ok(results.every((r) => r.status < 500), `${what}: ${results.map((r) => r.text)}`);
    }
  }
});

test("of several people racing to be the first account, one wins", needsPostgres, async (t) => {
  const { server, url, signUp, sql } = await setup(t);
  const twin = await startServer(t, url, { APP_URL: server.base, CORS_ORIGINS: server.base });
  for (let i = 0; i < 30; i++) {
    await sql(`TRUNCATE "user" CASCADE`);
    const results = await Promise.all(Array.from({ length: 6 }, (_, n) => signUp(`racer${n}@example.com`, {}, [n % 2 ? twin : server])));
    assert.deepEqual(results.map(({ res }) => res.status).sort(), [200, 403, 403, 403, 403, 403], `round ${i}`);
    assert.equal((await sql(`SELECT count(*)::int AS n FROM "user"`))[0].n, 1);
  }
});

test("many membership changes at once do not run the server out of connections", needsPostgres, async (t) => {
  const { admin, org, role } = await setup(t);
  const results = await Promise.all(Array.from({ length: 60 }, () => admin("/organization/leave", { organizationId: org })));
  assert.deepEqual([...new Set(results.map((r) => r.data.code))], ["LAST_ADMIN"]);
  assert.equal(await role(admin), "admin");
});

const UNKNOWN = { "": "", root: "root", Owner: "Owner", "co-owner": "co-owner", administrator: "administrator" };
/** MIGRATE_ROLES=everyone-admin outside selfhost, `member` is what it becomes there. */
for (const [member, env] of [["viewer", {}], ["admin", { ENV: "production", APP_URL: "https://bench.example.test", CORS_ORIGINS: "https://bench.example.test", MIGRATE_ROLES: "everyone-admin" }]])
test(`at start, older roles become admin and viewer, once (member becomes ${member})`, needsPostgres, async (t) => {
  const { server, url, pool, sql, admin, org } = await setup(t);
  await server.stop();
  const listed = member === "admin" ? "admin" : "member,x"; // a comma list with member and no owner or admin
  const expected = {
    owner: "admin", admin: "admin", member, viewer: "viewer", "owner,member": "admin", "member, admin": "admin", "admin,owner": "admin", "x,owner": "admin",
    "member,x": listed, ...UNKNOWN,
  };
  await sql(`DELETE FROM "member"`);
  for (const [i, role] of Object.keys(expected).entries()) {
    await sql(`INSERT INTO "user" (id, name, email, "emailVerified", "createdAt", "updatedAt") VALUES ($1, 'x', $1, false, now(), now())`, [`old${i}`]);
    await sql(`INSERT INTO "member" (id, "organizationId", "userId", role, "createdAt") VALUES ($1, $2, $1, $3, now())`, [`old${i}`, org, role]);
    await sql(`INSERT INTO "invitation" (id, email, role, "organizationId", "inviterId", status, "expiresAt", "createdAt") VALUES ($1, $1, $2, $3, $4, 'pending', now(), now())`, [`old${i}`, role, org, admin.userId]);
  }
  const rows = async (table) => (await sql(`SELECT id, role FROM "${table}" WHERE id LIKE 'old%'`)).sort((a, b) => a.id.slice(3) - b.id.slice(3)).map((r) => r.role);

  await t.test("all or nothing", async () => {
    await sql(`ALTER TABLE "invitation" ADD CONSTRAINT no_viewer CHECK (role NOT IN ('viewer', 'admin')) NOT VALID`);
    await assert.rejects(migrateRoles(pool, member), /no_viewer/);
    assert.deepEqual(await rows("member"), Object.keys(expected));
    await sql(`ALTER TABLE "invitation" DROP CONSTRAINT no_viewer`);
  });

  const again = await startServer(t, url, env);
  assert.match(again.output(), new RegExp(`moved \\d+ members and invitations .*member to ${member}`));
  const unknown = Object.keys(expected).filter((role) => !["admin", "viewer"].includes(expected[role]));
  const [, told] = again.output().match(/neither admin nor viewer.*: (.*)/);
  assert.deepEqual(told.split(", ").sort(), unknown.map((role) => `${JSON.stringify(role)} (2)`).sort());
  for (const table of ["member", "invitation"]) assert.deepEqual(await rows(table), Object.values(expected));
  assert.equal(await migrateRoles(pool, member), 0);
  const kept = async () => (await sql(`SELECT table_name, row_id, old_role FROM role_migration_backup ORDER BY 1, 2`)).map((r) => Object.values(r).join("|"));
  const changed = Object.keys(expected).map((role, i) => [role, i]).filter(([role]) => expected[role] !== role);
  assert.deepEqual(await kept(), ["invitation", "member"].flatMap((table) => changed.map(([role, i]) => `${table}|old${i}|${role}`)).sort());

  await t.test("a kept role is never overwritten", async () => {
    const before = await kept();
    await sql(`UPDATE "member" SET role = 'member' WHERE id = 'old0'`); // was owner
    assert.equal(await migrateRoles(pool, member), 1);
    assert.deepEqual(await kept(), before);
    await sql(`UPDATE "member" SET role = 'admin' WHERE id = 'old0'`);
  });

  await t.test("the SQL in the documentation puts the old roles back", async () => {
    await again.stop();
    await sql(`INSERT INTO "invitation" (id, email, role, "organizationId", "inviterId", status, "expiresAt", "createdAt") VALUES ('since', 'x', 'viewer', $1, $2, 'pending', now(), now())`, [org, admin.userId]);
    const docs = readFileSync(joinPath(import.meta.dirname, "../docs/auth/server.md"), "utf8");
    await pool.query(docs.match(/```sql\n([^`]*role_migration_backup[^`]*)```/)[1]);
    for (const table of ["member", "invitation"]) assert.deepEqual(await rows(table), Object.keys(expected));
    // someone made a viewer since stays one: as `member`, everyone-admin would make them an admin the next time
    assert.deepEqual(await sql(`SELECT role FROM "invitation" WHERE id = 'since'`), [{ role: "viewer" }]);
    assert.deepEqual(await sql("SELECT to_regclass('role_migration_backup') AS t"), [{ t: null }]);
  });

  await t.test("and does so for a move made before new_role was kept, where member became viewer", async () => {
    await migrateRoles(pool, "viewer");
    await sql("ALTER TABLE role_migration_backup DROP COLUMN new_role");
    const docs = readFileSync(joinPath(import.meta.dirname, "../docs/auth/server.md"), "utf8");
    await pool.query(docs.match(/```sql\n([^`]*role_migration_backup[^`]*)```/)[1]);
    for (const table of ["member", "invitation"]) assert.deepEqual(await rows(table), Object.keys(expected));
  });
});

test("--check answers what a start would do, and changes nothing", needsPostgres, async (t) => {
  const { url, pool } = await freshDatabase(t);
  const production = { ENV: "production", APP_URL: "https://bench.example.test", CORS_ORIGINS: "https://bench.example.test" };
  const check = (env) => {
    const run = spawnSync(process.execPath, ["server.js", "--check"], {
      cwd: import.meta.dirname, encoding: "utf8", timeout: 30_000,
      env: { PATH: process.env.PATH, DATABASE_URL: url, BETTER_AUTH_SECRET: secret() + secret(), ...production, ...env },
    });
    return { status: run.status, text: run.stdout + run.stderr };
  };
  const tables = async () => (await pool.query("SELECT table_name FROM information_schema.tables WHERE table_schema = 'public' ORDER BY 1")).rows.map((r) => r.table_name);
  assert.equal(check({}).status, 0); // an empty database
  assert.deepEqual(await tables(), []);
  await (await startServer(t, url, production)).stop();
  await pool.query(`INSERT INTO "organization" (id, name, slug, "createdAt") VALUES ('o', 'o', 'o', now())`);
  await pool.query(`INSERT INTO "user" (id, name, email, "emailVerified", "createdAt", "updatedAt") VALUES ('u', 'x', 'u', false, now(), now())`);
  await pool.query(`INSERT INTO "member" (id, "organizationId", "userId", role, "createdAt") VALUES ('m', 'o', 'u', 'member', now())`);
  const before = await tables();
  const refused = check({});
  assert.equal(refused.status, 1);
  assert.match(refused.text, /refusing to start.*1 members and invitations.*everyone-admin/);
  const allowed = check({ MIGRATE_ROLES: "everyone-admin" });
  assert.equal(allowed.status, 0, allowed.text);
  assert.match(allowed.text, /can start; it will move 1 members .*member becomes admin/);
  assert.equal(check({ APP_URL: "http://x" }).status, 1);
  assert.deepEqual(await tables(), before);
  assert.deepEqual((await pool.query(`SELECT role FROM "member"`)).rows, [{ role: "member" }]);
});

test("outside selfhost, older roles stop the start and nothing changes, unless MIGRATE_ROLES=true", needsPostgres, async (t) => {
  const { url, pool } = await freshDatabase(t);
  const dump = async () => JSON.stringify([
    (await pool.query(`SELECT * FROM "member" ORDER BY id`)).rows, (await pool.query(`SELECT * FROM "invitation" ORDER BY id`)).rows,
    (await pool.query(`SELECT table_name, column_name FROM information_schema.columns WHERE table_schema = 'public' ORDER BY 1, 2`)).rows,
  ]);
  // a fresh database starts everywhere, and again once it has accounts with the new roles
  const dev = await startServer(t, url, { ENV: "" });
  const call = browser(dev);
  assert.equal((await call("/sign-up/email", account("dev@example.com"))).status, 200);
  assert.equal((await call("/organization/create", { name: "p", slug: "p" })).status, 200);
  await dev.stop();
  for (const ENV of ["", "e2e"]) await (await startServer(t, url, { ENV })).stop();
  const production = { ENV: "production", APP_URL: "https://bench.example.test", CORS_ORIGINS: "https://bench.example.test" };
  await (await startServer(t, url, production)).stop();
  assert.equal((await pool.query("SELECT to_regclass('role_migration_backup') AS t")).rows[0].t, null);

  await pool.query(`UPDATE "member" SET role = 'owner'`);
  await pool.query(`DROP TABLE "twoFactor"`); // would be made again: the refusal comes before any change
  const before = await dump();
  for (const env of [{ ENV: "" }, production, { ...production, MIGRATE_ROLES: "false" }]) {
    await assert.rejects(startServer(t, url, env), (error) => {
      const lines = error.message.trim().split("\n").slice(1);
      assert.equal(lines.length, 1, error.message);
      assert.match(lines[0], /^voice-bench auth: refusing to start.*1 members and invitations.*MIGRATE_ROLES=true/);
      return true;
    });
    assert.equal(await dump(), before);
  }
  const moved = await startServer(t, url, { ...production, MIGRATE_ROLES: "true" });
  assert.match(moved.output(), /moved 1 members/);
  assert.deepEqual((await pool.query(`SELECT role FROM "member"`)).rows, [{ role: "admin" }]);
});

test("the first account of a reachable server needs the setup code", needsPostgres, async (t) => {
  const { url, pool } = await freshDatabase(t);
  const users = async () => (await pool.query(`SELECT count(*)::int AS n FROM "user"`)).rows[0].n;
  const first = await startServer(t, url, REACHABLE);
  const file = joinPath(first.data, "setup.code");
  const code = readFileSync(file, "utf8");
  assert.ok(code.length >= 20);
  assert.equal(statSync(file).mode & 0o777, 0o600);
  assert.ok(first.output().includes(code), "the log shows it");

  const status = async (server, call = browser(server)) => (await call("/app-status")).data;
  assert.equal((await status(first)).setup_code_required, true);
  assert.ok(!JSON.stringify(await status(first)).includes(code));
  const attempt = (server, email, headers) => browser(server)("/sign-up/email", account(email), headers);
  const refused = async (server, headers) => {
    const res = await attempt(server, "thief@example.com", headers);
    assert.deepEqual([res.status, res.data.code], [403, "SETUP_CODE_REQUIRED"]);
    assert.match(res.data.message, /SETUP_CODE setting.*log/);
    assert.ok(!res.text.includes(code));
  };
  for (const headers of [{}, { "x-setup-code": "" }, { "x-setup-code": "wrong-code-123" }, { "x-setup-code": code.slice(1) }, { "x-setup-code": `${code}x` }]) await refused(first, headers);

  // guessing is limited per address, like signing in
  const guesses = [];
  for (let i = 0; i < 5; i++) guesses.push((await attempt(first, "thief@example.com", { "x-setup-code": `guess-number-${i}`, "x-forwarded-for": "203.0.113.9" })).status);
  assert.deepEqual(guesses, [403, 403, 403, 429, 429]);

  // a restart keeps the code; an open server asks for it too; SETUP_CODE takes its place
  const keep = { ...REACHABLE, DATA_DIR: first.data };
  const again = await startServer(t, url, { ...keep, ALLOW_SIGNUP: "true" });
  assert.ok(again.output().includes(code));
  assert.equal((await status(again)).setup_code_required, true);
  await refused(again, {});
  const own = "chosen by the owner";
  const chosen = await startServer(t, url, { ...keep, SETUP_CODE: own });
  assert.ok(!chosen.output().includes(own) && !chosen.output().includes(code));
  await refused(chosen, { "x-setup-code": code });
  assert.equal(await users(), 0);

  for (let round = 0; round < 5; round++) {
    await pool.query(`TRUNCATE "user" CASCADE`);
    const racers = await Promise.all(Array.from({ length: 20 }, (_, i) => attempt(i % 2 ? first : chosen, `racer${i}@example.com`, { "x-setup-code": i % 2 ? code : own })));
    const results = racers.map((r) => r.status).sort();
    assert.deepEqual(results, [200, ...Array(19).fill(403)], `round ${round}`);
    assert.equal(await users(), 1);
  }

  // useless from now on
  assert.equal((await status(first)).setup_code_required, false);
  const second = await attempt(first, "second@example.com", { "x-setup-code": code });
  assert.deepEqual([second.status, second.data.code], [403, "signup_disabled"]);
  assert.equal((await attempt(again, "walk-in@example.com")).status, 200, "an open server is open after the first account");
  const later = await startServer(t, url, keep);
  assert.ok(!later.output().includes(code), "no longer in the log");
});

test("a kept setup code: closed to other users of the machine again, and an emptied file lets nobody in", needsPostgres, async (t) => {
  const { url, pool } = await freshDatabase(t);
  const users = async () => (await pool.query(`SELECT count(*)::int AS n FROM "user"`)).rows[0].n;
  const first = await startServer(t, url, REACHABLE);
  const file = joinPath(first.data, "setup.code");
  const code = readFileSync(file, "utf8");
  const attempt = (headers) => browser(first)("/sign-up/email", account("thief@example.com"), headers);

  chmodSync(file, 0o644); // a restored backup, say
  assert.equal((await attempt({ "x-setup-code": "wrong-code-123" })).status, 403);
  assert.equal(statSync(file).mode & 0o777, 0o600);
  assert.equal(readFileSync(file, "utf8"), code);

  for (const emptied of ["", "\n", "short"]) {
    writeFileSync(file, emptied);
    for (const headers of [{ "x-setup-code": "" }, { "x-setup-code": emptied.trim() }, {}, { "x-setup-code": code }]) {
      const res = await attempt(headers);
      assert.notEqual(res.status, 200, JSON.stringify([emptied, headers]));
      assert.equal(await users(), 0);
    }
    await assert.rejects(startServer(t, url, { ...REACHABLE, DATA_DIR: first.data }), /holds no valid setup code: delete it and restart/);
  }

  writeFileSync(file, code);
  assert.equal((await attempt({ "x-setup-code": code })).status, 200, "the right code still works");
});

test("a project named by its slug is checked like one named by its id", needsPostgres, async (t) => {
  const { admin, org, createProject, join, sql } = await setup(t);
  const other = await createProject(admin); // the admin's session is on this one now
  const slugOf = async (id) => (await sql(`SELECT slug FROM "organization" WHERE id = $1`, [id]))[0].slug;
  const [here, there] = [await slugOf(org), await slugOf(other)];
  const viewer = await join("viewer");
  const reads = ["get-full-organization", "list-members", "get-active-member-role"];
  const status = async (query) => Object.fromEntries(await Promise.all(reads.map(async (name) => [name, await viewer(`/organization/${name}?${query}`)])));

  for (const [name, res] of Object.entries(await status(`organizationSlug=${here}`))) assert.equal(res.status, 200, `${name}: ${res.text}`);
  // another project's slug: not theirs, and nothing of it in the answer
  for (const query of [`organizationSlug=${there}`, `organizationId=${org}&organizationSlug=${there}`, "organizationSlug=no-such-project"]) {
    for (const [name, res] of Object.entries(await status(query))) {
      assert.ok([400, 403].includes(res.status), `${name}?${query}: ${res.status}`);
      assert.ok(!res.text.includes(other), name);
    }
  }
  // a member there with a role this version does not know, while the open project is a good one (the plugin closes it on
  // whoever asks for a project that is not theirs)
  assert.equal((await viewer("/organization/set-active", { organizationSlug: here })).status, 200);
  await sql(`INSERT INTO "member" (id, "organizationId", "userId", role, "createdAt") VALUES ('odd', $1, $2, 'superuser', now())`, [other, viewer.userId]);
  for (const query of [`organizationSlug=${there}`, `organizationId=${other}`, `organizationId=${org}&organizationSlug=${there}`]) {
    for (const [name, res] of Object.entries(await status(query))) assert.deepEqual([res.status, res.data.code], [403, "NO_ROLE"], `${name}?${query}: ${res.text}`);
  }
  const open = await viewer("/organization/set-active", { organizationSlug: there });
  assert.deepEqual([open.status, open.data.code], [403, "NO_ROLE"]);
  assert.equal((await viewer("/get-session")).data.organization.id, org);
});

test("app-status: may the caller create a project, and an answer whatever the cookie", needsPostgres, async (t) => {
  const { server, admin, join, sql } = await setup(t);
  const status = async (call, headers) => {
    const res = await call("/app-status", undefined, headers);
    assert.equal(res.status, 200);
    assert.deepEqual(Object.keys(res.data).sort(), ["allow_signup", "app_name", "has_users", "may_create_project", "providers", "setup_code_required"]);
    assert.equal(res.data.setup_code_required, false);
    return res.data.may_create_project;
  };
  const viewer = await join("viewer");
  assert.equal(await status(admin), true);
  assert.equal(await status(viewer), false);
  assert.equal(await status(browser(server)), null);
  for (const cookie of ["better-auth.session_token=made-up", "better-auth.session_token=%E0%A4%A", "better-auth.session_token=a.b; better-auth.session_data=%%%", ";;;=", "x"]) {
    assert.equal(await status(browser(server), { cookie }), null, cookie);
  }
  await sql(`UPDATE "session" SET "expiresAt" = now() - interval '1 day' WHERE "userId" = $1`, [admin.userId]);
  assert.equal(await status(admin), null);
});

test("a new password signs every other device out, whatever the client asks; this one goes on", needsPostgres, async (t) => {
  const { server, admin, createProject } = await setup(t);
  const second = await createProject(admin); // the open project now, and not the first one
  let current = PASSWORD;
  for (const ask of [{}, { revokeOtherSessions: false }, { revokeOtherSessions: true }]) {
    const other = browser(server);
    assert.equal((await other("/sign-in/email", { email: "first@example.com", password: current })).status, 200);
    const wrong = await admin("/change-password", { currentPassword: "not the password", newPassword: secret(), ...ask });
    assert.equal(wrong.status, 400);
    assert.ok((await other("/get-session")).data?.user, "a failed change signs nobody out");
    const next = secret();
    assert.equal((await admin("/change-password", { currentPassword: current, newPassword: next, ...ask })).status, 200);
    current = next;
    assert.equal((await other("/get-session")).data, null, JSON.stringify(ask));
    const session = (await admin("/get-session")).data;
    assert.equal(session.user.email, "first@example.com");
    assert.equal(session.organization.id, second);
  }
});

test("a lost database connection fails its request, not the server", needsPostgres, async (t) => {
  const { server, connect, sql, admin, org, invite, join, signUp } = await setup(t);
  const other = await join("admin");
  const client = await connect();
  const backends = `datname = current_database() AND pid <> pg_backend_pid() AND backend_type = 'client backend' AND application_name <> 'test'`;
  const lockHolder = `pid IN (SELECT pid FROM pg_locks WHERE locktype = 'advisory' AND granted)`;
  const waiting = `wait_event_type = 'Lock'`;
  const until = async (where) => {
    for (let i = 0; i < 200; i++) {
      if ((await sql(`SELECT 1 FROM pg_stat_activity WHERE ${backends} AND ${where}`)).length) return;
      await new Promise((done) => setTimeout(done, 10));
    }
    assert.fail(`nothing with ${where}`);
  };
  // asked on other connections than `client`, which sees one fixed picture of the server inside its transaction
  /** Stops `request` at its first use of `table`, kills the connections `which` names, and lets it go on. */
  const killDuring = async (table, which, request) => {
    await client.query(`BEGIN; LOCK TABLE "${table}" IN ACCESS EXCLUSIVE MODE`);
    const answer = request();
    try {
      await until(waiting);
      const killed = await sql(`SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE ${backends} AND ${which}`);
      assert.equal(killed.length, 1, which);
      await new Promise((done) => setTimeout(done, 100)); // the server hears of it
    } finally {
      await client.query("COMMIT");
    }
    return answer;
  };
  const alive = async () => assert.equal((await admin("/get-session")).data?.role, "admin", server.output());
  const demoteOther = () => admin("/organization/update-member-role", { memberId: other.memberId, role: "viewer" });
  const admins = async () => (await sql(`SELECT count(*)::int AS n FROM "member" WHERE role = 'admin' AND "organizationId" = $1`, [org]))[0].n;

  await t.test("idle", async () => {
    await alive();
    const { rowCount } = await client.query(`SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE ${backends} AND state = 'idle'`);
    assert.ok(rowCount > 0);
    await new Promise((done) => setTimeout(done, 100));
    assert.match(server.output(), /connection was lost/);
    await alive();
  });

  await t.test("in the middle of a query", async () => {
    const res = await killDuring("member", waiting, () => admin("/organization/list-members"));
    assert.equal(res.status, 500);
    await alive();
  });

  await t.test("in a transaction, between two queries", async () => {
    // a sign-up hashes the password inside its transaction: long enough to be caught there, within a few tries
    const between = `state = 'idle in transaction' AND NOT ${lockHolder}`;
    let killed = 0;
    for (let i = 0; i < 20 && !killed; i++) {
      const email = `${unique("cut")}@example.com`;
      const id = await invite(email, "viewer");
      const answer = signUp(email, { "x-invitation-id": id });
      for (let j = 0; j < 15 && !killed; j++) killed = (await sql(`SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE ${backends} AND ${between}`)).length;
      const { res } = await answer;
      if (killed) assert.ok(res.status >= 400, res.text);
    }
    assert.equal(killed, 1);
    await alive();
  });

  await t.test("the lock's, before a change is written", async () => {
    const res = await killDuring("member", lockHolder, demoteOther);
    assert.deepEqual([res.status, res.data.code], [503, "BUSY"]);
    assert.equal(await admins(), 2);
    await alive();
    assert.equal((await demoteOther()).status, 200, "and works again");
    assert.equal(await admins(), 1);
  });

  await t.test("the lock's, inside a transaction", async () => {
    await invite("pending@example.com", "viewer");
    await sql(`TRUNCATE "user" CASCADE`);
    const { res } = await killDuring("account", lockHolder, () => signUp("nobody@example.com"));
    assert.equal(res.status, 503);
    assert.deepEqual(await sql(`SELECT email FROM "user"`), []);
    assert.equal((await signUp("somebody@example.com")).res.status, 200);
  });
});

test("COOKIE_PREFIX names the cookies, over plain http on another host; answers are not cached", needsPostgres, async (t) => {
  const { url } = await freshDatabase(t);
  const server = await startServer(t, url, { COOKIE_PREFIX: "second_1", SETUP_CODE: "a-code-for-tests", ...REACHABLE });
  const call = browser(server);
  const res = await call("/sign-up/email", account("a@example.com"), { "x-setup-code": "a-code-for-tests" });
  assert.equal(res.status, 200, res.text);
  assert.ok(call.cookies.size > 0);
  for (const name of call.cookies.keys()) assert.ok(name.startsWith("second_1."), name);
  assert.ok(res.headers.getSetCookie().every((c) => !/;\s*secure/i.test(c)));
  for (const path of ["/get-session", "/app-status", "/organization/list"]) assert.match((await call(path)).headers.get("cache-control"), /no-store/);
  assert.equal((await call("/get-session")).data.user.email, "a@example.com");
});

test("the server refuses to start on bad settings with one line", () => {
  const start = (env) => spawnSync(process.execPath, ["server.js"], { cwd: import.meta.dirname, encoding: "utf8", timeout: 20_000, env: { PATH: process.env.PATH, DATABASE_URL: "postgresql://x:x@127.0.0.1:1/x", ...env } });
  const http = start({ ENV: "selfhost", APP_URL: "http://10.0.0.5", CORS_ORIGINS: "http://10.0.0.5" });
  assert.equal(http.status, 1);
  assert.match(http.stderr, /^voice-bench auth: refusing to start with ENV=selfhost: APP_URL .*ALLOW_INSECURE_HTTP=true.*\n$/);
  const prefix = start({ COOKIE_PREFIX: "a b" });
  assert.equal(prefix.status, 1);
  assert.match(prefix.stderr, /^voice-bench auth: refusing to start: COOKIE_PREFIX .*\n$/);
});
