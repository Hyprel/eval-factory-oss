// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// Google sign-in is limited to verified accounts of one Workspace domain. Run: node --test (in auth/).
import assert from "node:assert/strict";
import { test } from "node:test";
import { checkGoogleIdentity, googleDomain } from "./google-domain.js";

const google = (profile, action = "create-user", user = {}) => ({
  user: { email: profile.email, emailVerified: profile.email_verified, ...user },
  source: { method: "oauth", action, oauth: { providerId: "google", profile } },
});
const member = { email: "asha@example.com", email_verified: true, hd: "example.com", sub: "1" };

test("a verified example.com Workspace account passes, for new users, links and sign-ins", () => {
  for (const action of ["create-user", "link-account", "sign-in"]) {
    assert.equal(checkGoogleIdentity(google(member, action), "example.com"), undefined);
  }
  assert.equal(checkGoogleIdentity(google({ ...member, email: "Asha@Example.COM", hd: "EXAMPLE.COM" }), "example.com"), undefined);
  assert.equal(checkGoogleIdentity(google({ ...member, email_verified: "true" }), "example.com"), undefined);
});

test("every other Google account is refused with a message that names the domain", () => {
  const refused = [
    { email: "asha@gmail.com", email_verified: true },                              // personal account, no hd
    { email: "asha@other.com", email_verified: true, hd: "other.com" },             // another Workspace
    { ...member, email_verified: false },                                            // unverified email
    { ...member, hd: undefined },                                                    // not a Workspace account
    { ...member, hd: "other.com" },                                                  // hd and email disagree
    { email: "asha@notexample.com", email_verified: true, hd: "notexample.com" },        // suffix lookalike
    { email: "asha@example.com.evil.com", email_verified: true, hd: "example.com" },     // prefix lookalike
  ];
  for (const profile of refused) {
    const out = checkGoogleIdentity(google(profile), "example.com");
    assert.equal(out?.error, "google_domain_not_allowed", JSON.stringify(profile));
    assert.match(out.errorDescription, /Only @example\.com Google accounts/);
  }
});

test("a link or sign-in whose user email differs from the Google email is refused", () => {
  const out = checkGoogleIdentity(google(member, "link-account", { email: "someone@example.com" }), "example.com");
  assert.equal(out?.error, "google_domain_not_allowed");
});

test("email and password, and other providers, are not this check's business", () => {
  assert.equal(checkGoogleIdentity({ user: { email: "x@gmail.com" }, source: { method: "email-password", action: "create-user" } }, "example.com"), undefined);
  assert.equal(checkGoogleIdentity({ user: { email: "x@gmail.com" }, source: { method: "oauth", action: "create-user", oauth: { providerId: "microsoft" } } }, "example.com"), undefined);
});

test("the domain comes from GOOGLE_HOSTED_DOMAIN and has no default", () => {
  assert.equal(googleDomain({}), "");
  assert.equal(googleDomain({ GOOGLE_HOSTED_DOMAIN: " Example.COM " }), "example.com");
  assert.equal(googleDomain({ GOOGLE_HOSTED_DOMAIN: "  " }), "");
});

test("with no domain, any verified Google account passes and an unverified one is refused", () => {
  const anyone = { email: "sam@gmail.com", email_verified: true, sub: "2" };
  assert.equal(checkGoogleIdentity(google(anyone), ""), undefined);
  assert.equal(checkGoogleIdentity(google({ ...anyone, email_verified: false }), "")?.error, "google_email_not_verified");
  assert.equal(checkGoogleIdentity(google({ ...anyone, email: "" }), "")?.error, "google_email_not_verified");
  // linking still needs the same email
  assert.ok(checkGoogleIdentity(google(anyone, "link-account", { email: "other@gmail.com" }), "")?.error);
});
