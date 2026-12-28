// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// Which metrics could not be scored for the same cause: the same kind of failure and the same message, once what changes
// from one run to the next (waiting times, counts, request IDs, spacing) is left out. What names the cause stays.

/** A part of a name someone wrote (a model, a metric): a word, a version (`v2`, `qwen3`, `3.1`), a date (`20241022`, `0613`), a size
 * (`4o`, `70b`, `120B`, `8x7b`, `A22B`), a release (`001`, `v3p1`). A random request ID or UUID is not made of these. */
const NAME_PART = /^(?:[a-z]+|[a-z]+\d{1,2}|\d{1,2}|0\d\d|\d{4}|\d{8}|\d{1,3}[a-z]{1,2}|[a-z]\d{1,3}[a-z]|v\d{1,2}p\d{1,2}|\d{1,2}x\d{1,3}b)$/i;
const isName = (t: string) => t.split(/[-._]/).every((part) => NAME_PART.test(part));

/** A number that counts something, not one that names an error: "3 retries", "500 tokens". */
const COUNTED = /^\s+(?:tokens?|requests?|items?|metrics?|characters?|chars?|bytes?|times?|retries|attempts?|turns?|messages?|words?|calls?)\b/i;
const DURATION = /\b\d+(?:\.\d+)?\s*(?:ms|milliseconds?|s|secs?|seconds?|mins?|minutes?|h|hrs?|hours?)\b/gi;
const TOKEN = /[A-Za-z0-9_]+(?:[-.][A-Za-z0-9_]+)*/g;

/** The message of a result with its changing parts as "#": a wait, a count, a request ID (a long word that has a digit in
 * it). An HTTP status or error code (400, 429, 500) and a name someone wrote (`gpt-5`, `claude-sonnet-5`, `customer_satisfaction_v2`) are part of the cause. */
export function messageOf(text: string): string {
  return text
    .replace(DURATION, "#")
    .replace(TOKEN, (token, at: number, whole: string) => {
      if (!/\d/.test(token)) return token;
      if (/^\d+(?:\.\d+)*$/.test(token)) return /^[45]\d\d$/.test(token) && !COUNTED.test(whole.slice(at + token.length)) ? token : "#";
      return isName(token) || token.length < 8 ? token : "#";
    })
    .replace(/\s+/g, " ")
    .trim();
}

export const causeOf = (s: { error_kind?: string | null; explanation?: string | null }) => `${s.error_kind ?? "other"}|${messageOf(s.explanation ?? "")}`;
