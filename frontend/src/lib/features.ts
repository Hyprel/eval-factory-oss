// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// The features this server offers (FEATURES, backend/app/features.py). A feature that is off has no nav entry, no
// route (its address shows the not-found page) and no links or panels on other pages.
import { useQuery } from "@tanstack/react-query";
import { get } from "./api";

export type Feature =
  | "overview"
  | "agents"
  | "metrics"
  | "conversations"
  | "online_evals"
  | "review"
  | "loop"
  | "insights"
  | "alerts"
  | "logs"
  | "traces"
  | "sync"
  | "webhooks"
  | "sources"
  | "simulations"
  | "test_suites";

/** GET /api/v1/features. app_name and default_timezone come from the server's APP_NAME and DEFAULT_TIMEZONE (older
 * servers send neither). */
export type ServerFeatures = { enabled: Feature[]; app_name?: string; default_timezone?: string; api_docs?: boolean; demo?: boolean; insecure_http?: boolean };

/** The product name when the server names none. */
export const DEFAULT_APP_NAME = "Eval Factory";

/** Read once per page load; the list only changes when the server restarts. Open without sign-in. */
export function useFeatures() {
  return useQuery({
    queryKey: ["features"],
    queryFn: () => get<ServerFeatures>("/features"),
    staleTime: Infinity,
    gcTime: Infinity,
    retry: 1,
  });
}

/** Whether `key` is on. Until the list arrives, or if it cannot be read, everything counts as on (the hosted default). */
export function useFeature(key: Feature): boolean {
  const { data } = useFeatures();
  return data ? data.enabled.includes(key) : true;
}

/** Whether this server has the API reference at /docs. A server that does not say counts as having it. */
export function useApiDocs(): boolean {
  const { data } = useFeatures();
  return data?.api_docs ?? true;
}

/** Whether this server offers the demo project. A server that does not say has none. */
export function useDemoOffered(): boolean {
  const { data } = useFeatures();
  return data?.demo === true;
}

/** Whether people reach this server over plain HTTP from other machines (a server that does not say: no). */
export function useInsecureHttp(): boolean {
  const { data } = useFeatures();
  return data?.insecure_http === true;
}

/** The name the app shows (header, sign-in page, browser tab): the server's APP_NAME, else "Eval Factory". */
export function useAppName(): string {
  const { data } = useFeatures();
  return data?.app_name?.trim() || DEFAULT_APP_NAME;
}

/** The browser's own IANA time zone, or "" when it does not say. */
export function browserTimezone(): string {
  try {
    return Intl.DateTimeFormat().resolvedOptions().timeZone ?? "";
  } catch {
    return "";
  }
}

/** The time zone of a project that has none stored: the server's DEFAULT_TIMEZONE, else the browser's, else UTC. */
export function useDefaultTimezone(): string {
  const { data } = useFeatures();
  return data?.default_timezone || browserTimezone() || "UTC";
}

/** `useFeature` for several keys at once: `on("loop")`. */
export function useFeatureCheck(): (key: Feature) => boolean {
  const { data } = useFeatures();
  return (key) => (data ? data.enabled.includes(key) : true);
}
