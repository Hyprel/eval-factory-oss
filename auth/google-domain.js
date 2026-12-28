// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
/**
 * Who may use Google sign-in: verified Google accounts, and with GOOGLE_HOSTED_DOMAIN set only verified Google
 * Workspace accounts of that one domain (no default: ENV=production refuses to start with Google on and no domain,
 * auth/server.js). Better Auth calls `user.validateUserInfo` before it creates a user from a Google identity, links a
 * Google identity to an existing user, and on every returning Google sign-in, with the fresh provider profile (the
 * claims of the id token Google returned to the server on the code exchange). So the check is server-side and does
 * not rely on the `hd` URL parameter, which the browser controls.
 *
 * Kept apart from server.js so it can be tested without a database: node --test (auth/google-domain.test.js).
 */

/** The allowed Workspace domain from the environment, lower-cased; "" when unset (any verified Google account). */
export function googleDomain(env = process.env) {
  return (env.GOOGLE_HOSTED_DOMAIN || "").trim().toLowerCase();
}

const truthy = (v) => v === true || v === "true";

/**
 * `validateUserInfo` for Better Auth: undefined lets the identity through, `{ error, errorDescription }` refuses it
 * (Better Auth sends the browser to the error page, here /login?error=...&error_description=...). Identities from
 * other methods (email and password, Microsoft) are not this check's business.
 */
export function checkGoogleIdentity({ user, source }, domain = googleDomain()) {
  if (source?.method !== "oauth" || source?.oauth?.providerId !== "google") return undefined;
  const profile = source.oauth.profile || {};
  const email = String(profile.email ?? user?.email ?? "").trim().toLowerCase();
  const verified = truthy(profile.email_verified ?? user?.emailVerified);
  const hostedDomain = String(profile.hd ?? "").trim().toLowerCase();
  const refuse = domain
    ? {
        error: "google_domain_not_allowed",
        errorDescription: `Only @${domain} Google accounts can sign in here. Choose your @${domain} account, or sign in with email and password.`,
      }
    : { error: "google_email_not_verified", errorDescription: "Google has not verified this account's email address. Use another account, or sign in with email and password." };
  if (!email || !verified) return refuse;
  // with a domain: the email's domain and the Workspace (hd) claim must agree with it as well
  if (domain && (!email.endsWith(`@${domain}`) || hostedDomain !== domain)) return refuse;
  // linking or signing in as an existing user: the Google email must be that user's own
  if (user?.email && String(user.email).trim().toLowerCase() !== email) return refuse;
  return undefined;
}
