// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
/**
 * A secret given as itself (NAME) or as the path of a file that holds it (NAME_FILE), as Kubernetes and Compose mount
 * them. The same rules as backend/app/secret_files.py: blank is unset, both set is refused, spaces and line ends around
 * the file's content are dropped.
 */
import { existsSync, readFileSync, statSync } from "node:fs";
import { homedir } from "node:os";

const REASONS = { ENOENT: "no such file or directory", EACCES: "permission denied", EISDIR: "is a directory" };
export const reason = (error) => REASONS[error.code] ?? "error";
export const expandHome = (path) => path.replace(/^~(?=\/|$)/, homedir());
export const readText = (path) => new TextDecoder("utf-8", { fatal: true }).decode(readFileSync(expandHome(path)));

/** What is wrong with the path in the setting `name`. A secret pasted there by mistake must not reach the log, so what does
 * not look like a path is not repeated. */
export function unusable(name, path, why) {
  if (!/^[/~.]/.test(path) || /:\/\/|\n/.test(path)) return `${name} must be a path to a file, such as /run/secrets/name`;
  // a random secret can start like a path: only one whose folder is really there is repeated
  const file = expandHome(path);
  const folder = file.includes("/") ? file.slice(0, file.lastIndexOf("/")) : "";
  const known = existsSync(file) || (folder !== "" && statSync(folder, { throwIfNoEntry: false })?.isDirectory());
  return `${name}: ${why(known ? path : "the file it names")}`;
}

/** `{ value, problem }`: the value is "" and the problem names the fix when it cannot be used. `shown`: the setting's name in it. */
export function fromFile(name, env = process.env, shown = name) {
  const plain = (env[name] || "").trim() ? env[name] : "";
  const path = (env[`${name}_FILE`] || "").trim();
  const refuse = (problem) => ({ value: "", problem });
  if (!path) return { value: plain, problem: "" };
  if (plain) return refuse(`${shown} and ${shown}_FILE are both set: keep one of them`);
  let value;
  try {
    value = readText(path).trim();
  } catch (error) {
    return refuse(unusable(`${shown}_FILE`, path, (p) => (error instanceof TypeError ? `${p} is not a text file` : `cannot read ${p} (${reason(error)})`)));
  }
  return value ? { value, problem: "" } : refuse(unusable(`${shown}_FILE`, path, (p) => `${p} is empty`));
}
