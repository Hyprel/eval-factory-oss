// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
/**
 * The setup code: on a self-hosted server that others can reach, the first account (which becomes the first admin) is
 * for whoever runs the server, not for the first visitor. SETUP_CODE, or a random code kept in data/setup.code, which
 * only someone with access to the server can read.
 */
import { createHash, randomBytes, timingSafeEqual } from "node:crypto";
import { chmodSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

export const SETUP_HEADER = "x-setup-code";
export const MIN_LENGTH = 12;

const digest = (value) => createHash("sha256").update(value).digest();

/** `fromEnv`: SETUP_CODE, or "" for a generated one. Nothing is read or written until the code is needed. */
export function createSetupCode(fromEnv, dataDir) {
  const path = join(dataDir, "setup.code");

  function code() {
    if (fromEnv) return fromEnv;
    mkdirSync(dataDir, { recursive: true });
    try {
      writeFileSync(path, randomBytes(18).toString("base64url"), { mode: 0o600, flag: "wx" });
    } catch (error) {
      if (error.code !== "EEXIST") throw error;
      chmodSync(path, 0o600);
    }
    const kept = readFileSync(path, "utf8").trim();
    // an emptied file must not turn into a code anyone can guess
    if (kept.length < MIN_LENGTH) throw new Error(`${path} holds no valid setup code: delete it and restart`);
    return kept;
  }

  return {
    code,
    /** Compared as digests, so the time taken tells nothing about the code or its length. */
    matches: (given) => typeof given === "string" && timingSafeEqual(digest(given), digest(code())),
  };
}
