// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
/**
 * Which organizations may be deleted: only a demo project, marked `metadata.demo: true` when it is created, and only
 * by its admin (roles.js). A project's data lives in the app's database, so deleting any other
 * organization would orphan it. The mark is fixed at creation: an update can neither add nor remove it.
 */
import { APIError } from "better-auth/api";

/** Is this organization row a demo? Better Auth stores metadata as JSON text. */
export function isDemo(org) {
  let metadata = org?.metadata;
  if (typeof metadata === "string") {
    try {
      metadata = JSON.parse(metadata);
    } catch {
      return false;
    }
  }
  return metadata?.demo === true;
}

/** Hooks for the organization plugin (organization.js). `db` gives the adapter of the running request. */
export function demoOnlyDeletion(db) {
  return {
    beforeDeleteOrganization: async ({ organization }) => {
      if (!isDemo(organization)) {
        throw new APIError("FORBIDDEN", { code: "ORGANIZATION_DELETION_DISABLED", message: "Only a demo project can be deleted" });
      }
    },
    beforeUpdateOrganization: async ({ organization: changes, member }) => {
      if (changes.metadata === undefined) return;
      const adapter = await db();
      const stored = await adapter.findOne({ model: "organization", where: [{ field: "id", value: member.organizationId }] });
      if (isDemo(changes) !== isDemo(stored)) {
        throw new APIError("FORBIDDEN", { code: "DEMO_MARK_FIXED", message: "A project cannot be turned into a demo, or a demo into a project" });
      }
    },
  };
}
