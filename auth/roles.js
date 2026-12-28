// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
/**
 * The two roles, `admin` and `viewer`, as Better Auth's access control, and the move of older rows to them.
 *
 * Better Auth's own owner/admin/member stay valid names to its invite and role-change routes whatever `roles` it is
 * given (it merges its defaults in there), so every place that writes a role also checks `isRole` (organization.js).
 * They hold no rights: permission checks use the `roles` given here only.
 */
import { createAccessControl } from "better-auth/plugins/access";
import { LOCK_KEY } from "./lock.js";

export const ADMIN = "admin";
export const VIEWER = "viewer";

/** Exactly one of the two. Anything else (empty, legacy, padded, a comma list) is no role and grants nothing. */
export const isRole = (role) => role === ADMIN || role === VIEWER;

export const ac = createAccessControl({
  organization: ["update", "delete"],
  member: ["create", "update", "delete"],
  invitation: ["create", "cancel"],
});
export const roles = {
  // delete: only a demo project in fact (demo-organization.js)
  [ADMIN]: ac.newRole({ organization: ["update", "delete"], member: ["create", "update", "delete"], invitation: ["create", "cancel"] }),
  [VIEWER]: ac.newRole({ organization: [], member: [], invitation: [] }),
};

/** The rows the move changes, by what `member` becomes. VIEWER: `member`, and comma lists holding owner or admin. ADMIN:
 * `member` in a comma list counts too. Other values stay, granting nothing. */
const LISTED = `role <> 'admin' AND regexp_split_to_array(btrim(role), '\\s*,\\s*') &&`;
const LEGACY = {
  [VIEWER]: `role = 'member' OR (${LISTED} ARRAY['owner', 'admin'])`,
  [ADMIN]: `${LISTED} ARRAY['owner', 'admin', 'member']`,
};
const TABLES = ["member", "invitation"];

/** How many rows the move would change. 0 on a database that has no such tables yet. */
export async function countLegacyRoles(pool, memberBecomes = ADMIN) {
  let found = 0;
  for (const table of TABLES) {
    // in the schema this service creates its tables in: another application's "member" may be further along the search path
    const { rows } = await pool.query("SELECT to_regclass(format('%I.%I', current_schema(), $1::text)) IS NOT NULL AS there", [table]);
    if (rows[0].there) found += (await pool.query(`SELECT count(*)::int AS n FROM "${table}" WHERE ${LEGACY[memberBecomes]}`)).rows[0].n;
  }
  return found;
}

/** The roles that stay unknown after the move, for the log: `"" (2), "billing" (1)`; "" when there are none. */
export async function unknownRoles(pool) {
  const each = TABLES.map((table) => `SELECT coalesce(role, '') AS role FROM "${table}"`).join(" UNION ALL ");
  const { rows } = await pool.query(`SELECT role, count(*)::int AS n FROM (${each}) t WHERE role NOT IN ('admin', 'viewer') GROUP BY role ORDER BY role`);
  return rows.map(({ role, n }) => `${JSON.stringify(role)} (${n})`).join(", ");
}

/**
 * owner, admin and any comma list holding one of them become admin; member becomes `memberBecomes` (MIGRATE_ROLES,
 * config.js). In members and invitations, in one transaction, which first keeps each changed row's role in
 * role_migration_backup. Running it again changes nothing. Answers how many rows changed.
 */
export async function migrateRoles(pool, memberBecomes = VIEWER) {
  const client = await pool.connect();
  let changed = 0;
  try {
    await client.query("BEGIN");
    await client.query("SELECT pg_advisory_xact_lock($1)", [LOCK_KEY]); // two servers starting together take turns
    for (const table of TABLES) {
      const { rows } = await client.query(`SELECT id FROM "${table}" WHERE ${LEGACY[memberBecomes]} FOR UPDATE`);
      if (!rows.length) continue;
      const ids = rows.map((row) => row.id);
      await client.query(`CREATE TABLE IF NOT EXISTS role_migration_backup (
        table_name text NOT NULL, row_id text NOT NULL, old_role text NOT NULL, migrated_at timestamptz NOT NULL DEFAULT now(),
        PRIMARY KEY (table_name, row_id))`);
      await client.query("ALTER TABLE role_migration_backup ADD COLUMN IF NOT EXISTS new_role text"); // a table made before there was a choice lacks it
      const becomes = `CASE WHEN role = 'member' THEN '${memberBecomes}' ELSE 'admin' END`;
      await client.query(`INSERT INTO role_migration_backup (table_name, row_id, old_role, new_role) SELECT $1, id, role, ${becomes} FROM "${table}" WHERE id = ANY($2) ON CONFLICT DO NOTHING`, [table, ids]);
      const result = await client.query(`UPDATE "${table}" SET role = ${becomes} WHERE id = ANY($1)`, [ids]);
      changed += result.rowCount;
    }
    await client.query("COMMIT");
    client.release();
  } catch (error) {
    client.release(error); // closes the connection, which rolls back
    throw error;
  }
  return changed;
}
