// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// The chat target form, and what it sends. Every format keeps what was typed in it; only the chosen one's fields are sent.
import { pretty } from "../../lib/format";
import type { ChatTarget, TargetMethod, TargetMode } from "../../lib/testSuites";
import { ADAPTER_STARTER } from "./adapterStarter";

export const MODE_NAMES: Record<TargetMode, string> = { standard: "Standard", json_mapper: "JSON mapping", python_adapter: "Python adapter" };

export interface HeaderRow { name: string; value: string }

export interface Draft {
  mode: TargetMode;
  url: string;
  credentialId: number | null;
  header: string;
  method: TargetMethod;
  headers: HeaderRow[];
  template: string;
  replyPath: string;
  toolCallsPath: string;
  errorPath: string;
  code: string;
}

/** The standard request, so a bot that takes it needs no edit. */
const TEMPLATE = pretty({ session_id: "{{session_id}}", message: "{{message}}", variables: "{{variables}}" });

export function draftOf(t: ChatTarget | null): Draft {
  return {
    mode: t?.mode ?? "standard",
    url: t?.url ?? "",
    credentialId: t?.credential_id ?? null,
    header: t?.header_name ?? "Authorization",
    method: t?.method ?? "POST",
    headers: Object.entries(t?.headers ?? {}).map(([name, value]) => ({ name, value })),
    template: t?.request_template ? pretty(t.request_template) : TEMPLATE,
    replyPath: t?.reply_path ?? "content",
    toolCallsPath: t?.tool_calls_path ?? "",
    errorPath: t?.error_path ?? "",
    code: t?.code ?? ADAPTER_STARTER,
  };
}

export function templateProblem(text: string): string {
  try {
    const value: unknown = JSON.parse(text);
    return value !== null && typeof value === "object" ? "" : "The template must be a JSON object or list.";
  } catch (e) {
    return `Not valid JSON: ${(e as Error).message}`;
  }
}

const filled = (d: Draft) => d.headers.filter((h) => h.name.trim() || h.value);

export function headersProblem(d: Draft): string {
  const names = filled(d).map((h) => h.name.trim().toLowerCase());
  return new Set(names).size === names.length ? "" : "Two headers have the same name.";
}

/** Why this form cannot be sent, when the reason is one the server would never see. */
export const draftProblem = (d: Draft) => (d.mode === "standard" ? "" : headersProblem(d) || (d.mode === "json_mapper" ? templateProblem(d.template) : ""));

/** The `chat_target` to test and save: null without a URL, or when the form cannot be sent. */
export function targetOf(d: Draft, sessionField?: string | null): ChatTarget | null {
  const url = d.url.trim();
  if (!url || draftProblem(d)) return null;
  const common = { url, ...(d.credentialId ? { credential_id: d.credentialId } : {}), ...(d.header.trim() ? { header_name: d.header.trim() } : {}) };
  if (d.mode === "standard") return { ...common, ...(sessionField ? { session_field: sessionField } : {}) };
  const headers = Object.fromEntries(filled(d).map((h) => [h.name.trim(), h.value]));
  const own = { ...common, mode: d.mode, method: d.method, ...(Object.keys(headers).length ? { headers } : {}) };
  if (d.mode === "python_adapter") return { ...own, code: d.code };
  return {
    ...own,
    request_template: JSON.parse(d.template) as unknown,
    reply_path: d.replyPath.trim(),
    ...(d.toolCallsPath.trim() ? { tool_calls_path: d.toolCallsPath.trim() } : {}),
    ...(d.errorPath.trim() ? { error_path: d.errorPath.trim() } : {}),
  };
}
