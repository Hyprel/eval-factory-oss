// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
/** Options for Better Auth's organization plugin (an organization is a project): the two roles and what they may do. */
import { APIError } from "better-auth/api";
import { demoOnlyDeletion } from "./demo-organization.js";
import { ADMIN, ac, isRole, roles } from "./roles.js";
import { mayCreateProject } from "./signup.js";

function requireRole(role) {
  if (!isRole(role)) throw new APIError("BAD_REQUEST", { code: "ROLE_NOT_FOUND", message: "The role must be admin or viewer" });
}

/** `deps`: `db` (the adapter of the running request) and `allowSignup`. */
export function organizationOptions(deps) {
  return {
    ac,
    roles,
    creatorRole: ADMIN,
    allowUserToCreateOrganization: async (user) => {
      if (await mayCreateProject(deps, user)) return true;
      throw new APIError("FORBIDDEN", { code: "ONLY_ADMINS_CREATE_PROJECTS", message: "Only admins can create projects" });
    },
    organizationHooks: {
      ...demoOnlyDeletion(deps.db),
      beforeAddMember: async ({ member }) => requireRole(member.role),
      beforeCreateInvitation: async ({ invitation }) => requireRole(invitation.role),
      beforeUpdateMemberRole: async ({ newRole }) => requireRole(newRole),
      beforeAcceptInvitation: async ({ invitation, user }) => {
        // a second membership row would give one person two roles
        const where = [{ field: "organizationId", value: invitation.organizationId }, { field: "userId", value: user.id }];
        if (await (await deps.db()).findOne({ model: "member", where })) {
          throw new APIError("BAD_REQUEST", { code: "USER_IS_ALREADY_A_MEMBER_OF_THIS_ORGANIZATION", message: "You are already a member of this project" });
        }
        // an old invitation whose role the start-up move left alone
        if (!isRole(invitation.role)) throw new APIError("FORBIDDEN", { code: "ROLE_NOT_FOUND", message: "This invitation is no longer valid. Ask an admin for a new one." });
      },
    },
  };
}
