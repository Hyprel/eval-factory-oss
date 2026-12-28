// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// Thin fetch wrapper around the Eval Factory API. All URLs are absolute (/api/v1/...).
// The session is the auth server's cookie, which the browser sends with every same-origin request.
import { dropSession, recheckRole, watchWrite } from "./auth";
import { PROJECT_CHANGED_TEXT, reportProjectConflict, shownProjectId } from "./projectTab";

const BASE = "/api/v1";

export class ApiError extends Error {
  status: number;
  /** The answer's `detail` as sent, for the few that carry more than a sentence. */
  detail: unknown;
  constructor(status: number, message: string, detail?: unknown) {
    super(message);
    this.status = status;
    this.detail = detail;
    this.name = "ApiError";
  }
}

/** The server is there, but what the page asks for cannot be read right now (503). It passes by itself. */
export const isAway = (err: unknown): boolean => err instanceof ApiError && err.status === 503;

function detailToText(detail: unknown, fallback: string): string {
  if (typeof detail === "string" && detail) return detail;
  if (Array.isArray(detail)) {
    const parts = detail.map((d) => {
      if (d && typeof d === "object") {
        const loc = Array.isArray((d as { loc?: unknown[] }).loc)
          ? (d as { loc: unknown[] }).loc.filter((x) => x !== "body").join(".")
          : "";
        const msg = String((d as { msg?: unknown }).msg ?? "");
        return loc ? `${loc}: ${msg}` : msg;
      }
      return String(d);
    });
    return parts.filter(Boolean).join("; ") || fallback;
  }
  if (detail && typeof detail === "object") return JSON.stringify(detail);
  return fallback;
}

export interface RequestOptions {
  method?: "GET" | "POST" | "PATCH" | "PUT" | "DELETE";
  body?: unknown;
  query?: Record<string, string | number | boolean | null | undefined>;
  signal?: AbortSignal;
}

function buildUrl(path: string, query?: RequestOptions["query"]): string {
  let url = BASE + path;
  if (query) {
    const qs = new URLSearchParams();
    for (const [k, v] of Object.entries(query)) {
      if (v !== undefined && v !== null && v !== "") qs.set(k, String(v));
    }
    const s = qs.toString();
    if (s) url += `?${s}`;
  }
  return url;
}

async function send(path: string, opts: RequestOptions): Promise<Response> {
  const headers: Record<string, string> = {};
  if (opts.body !== undefined) headers["Content-Type"] = "application/json";
  const project = shownProjectId();
  if (project && opts.method && opts.method !== "GET") headers["X-Project-Id"] = project; // the API refuses a stale tab's write
  const onForbidden = opts.method && opts.method !== "GET" ? watchWrite() : recheckRole;
  let resp: Response;
  try {
    resp = await fetch(buildUrl(path, opts.query), {
      method: opts.method ?? "GET",
      headers,
      body: opts.body !== undefined ? JSON.stringify(opts.body) : undefined,
      signal: opts.signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new ApiError(0, "Could not reach the Eval Factory server. Check that it is running.");
  }
  if (!resp.ok) {
    let detail: unknown;
    try {
      detail = (await resp.json())?.detail;
    } catch {
      detail = undefined;
    }
    const message = detailToText(detail, `Request failed (${resp.status} ${resp.statusText || "error"})`);
    // A 401 means the session ended: the app falls back to the sign-in page.
    if (resp.status === 401) dropSession();
    if (resp.status === 403) onForbidden();
    if (resp.status === 409 && message.startsWith(PROJECT_CHANGED_TEXT)) reportProjectConflict();
    throw new ApiError(resp.status, message, detail);
  }
  return resp;
}

export async function api<T = unknown>(path: string, opts: RequestOptions = {}): Promise<T> {
  const resp = await send(path, opts);
  if (resp.status === 204) return undefined as T;
  return (await resp.json()) as T;
}

export const get = <T,>(path: string, query?: RequestOptions["query"]) => api<T>(path, { query });
export const post = <T,>(path: string, body: unknown = {}, query?: RequestOptions["query"]) =>
  api<T>(path, { method: "POST", body, query });
export const put = <T,>(path: string, body: unknown) => api<T>(path, { method: "PUT", body });
export const patch = <T,>(path: string, body: unknown) => api<T>(path, { method: "PATCH", body });
export const del = <T = { ok: boolean }>(path: string) => api<T>(path, { method: "DELETE" });

/** Send fields and files as a multipart form (the browser sets the boundary). */
export async function upload<T>(path: string, fields: Record<string, string | Blob>): Promise<T> {
  const form = new FormData();
  for (const [k, v] of Object.entries(fields)) form.append(k, v);
  const onForbidden = watchWrite();
  let resp: Response;
  try {
    const project = shownProjectId();
    resp = await fetch(buildUrl(path), { method: "POST", body: form, headers: project ? { "X-Project-Id": project } : undefined });
  } catch {
    throw new ApiError(0, "Could not reach the Eval Factory server. Check that it is running.");
  }
  if (!resp.ok) {
    let detail: unknown;
    try {
      detail = (await resp.json())?.detail;
    } catch {
      detail = undefined;
    }
    if (resp.status === 401) dropSession();
    if (resp.status === 403) onForbidden();
    const message = detailToText(detail, `Upload failed (${resp.status})`);
    if (resp.status === 409 && message.startsWith(PROJECT_CHANGED_TEXT)) reportProjectConflict();
    throw new ApiError(resp.status, message);
  }
  return (await resp.json()) as T;
}

/** Fetch a binary resource with the session cookie (nothing secret goes into a URL). */
export function errorText(err: unknown): string {
  if (!err) return "";
  if (err instanceof Error) return err.message;
  return String(err);
}
