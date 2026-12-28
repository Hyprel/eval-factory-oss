// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
/**
 * Prints a one-time link with which a user picks a new password. For whoever runs the server: there is no email
 * server to send it, so they pass the link on themselves.
 *
 *   docker compose exec auth node reset-password.js you@example.com
 *
 * The link works once, for an hour, on this server's own /api/auth/reset-password. The current password keeps working
 * until then. Two-step sign-in stays on.
 */
import { randomBytes } from "node:crypto";
import { pathToFileURL } from "node:url";
import { betterAuth } from "better-auth";
import { databaseProblem } from "./database-url.js";
import { openDatabase } from "./database.js";

export const VALID_MINUTES = 60;

/** The link for `email`'s account, or null when no account has that address. `context` is Better Auth's ($context). */
export async function resetLink(context, email, appUrl) {
  const found = await context.internalAdapter.findUserByEmail(email.trim().toLowerCase());
  if (!found) return null;
  const token = randomBytes(24).toString("base64url");
  // what Better Auth's own request-password-reset stores, and its reset-password checks and uses up
  await context.internalAdapter.createVerificationValue({
    identifier: `reset-password:${token}`,
    value: found.user.id,
    expiresAt: new Date(Date.now() + VALID_MINUTES * 60_000),
  });
  // after the #, so the token is never sent to a server or written to its access log when the page is opened
  return `${appUrl.replace(/\/+$/, "")}/reset-password#token=${token}`;
}

async function main() {
  const email = process.argv[2];
  if (process.argv.length !== 3 || !email.includes("@")) {
    console.error("Usage: node reset-password.js EMAIL");
    return 2;
  }
  const appUrl = process.env.APP_URL || "http://127.0.0.1:8765";
  const problem = databaseProblem();
  if (problem) {
    console.error(problem);
    return 1;
  }
  const database = await openDatabase();
  try {
    // only its database access is used: nothing here is signed, so the server's secret is not needed
    const auth = betterAuth({ baseURL: appUrl, secret: randomBytes(32).toString("base64url"), database, telemetry: { enabled: false } });
    const link = await resetLink(await auth.$context, email, appUrl);
    if (!link) {
      console.error(`No account uses ${email}.`);
      return 1;
    }
    console.log(`Open this link within ${VALID_MINUTES} minutes to set a new password for ${email}. It works once; anyone who has it can use it.\n\n${link}\n`);
    return 0;
  } catch (error) {
    console.error(`voice-bench auth: ${error.message}`);
    return 1;
  } finally {
    await database.end();
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) process.exitCode = await main();
