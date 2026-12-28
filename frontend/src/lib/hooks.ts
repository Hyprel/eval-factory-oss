// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useMutation, type UseMutationOptions, useQuery } from "@tanstack/react-query";
import { useRef } from "react";
import { ApiError, get, isAway } from "./api";
import { useFeature } from "./features";
import type { LoopIssueList, LoopSummary } from "./loopTypes";
import type { components } from "./api.gen";
import type { Agent, Alert, CallBrief, CallPage, LoopData, Metric, MetricLibrary, MetricReference, Project, SettingsResponse, User } from "./types";

/** GET /auth/me. `user` is a plain `{ id, email, name }` object on the server, read as `User` by the pages. */
type Me = Omit<components["schemas"]["Me"], "user" | "project"> & { user: User | null; project: Project };

/** A `refetchInterval` for a query, as `pollWhile` makes one. Left out, never `undefined`: that would switch off the app's own asking again when the server is away. */
type Poll<T> = (query: { state: { data: T | undefined; error: unknown } }) => number | false;

export const useAgents = (refetchInterval?: Poll<Agent[]>) => useQuery<Agent[]>({ queryKey: ["agents"], queryFn: () => get<Agent[]>("/agents"), ...(refetchInterval && { refetchInterval }) });
export const useAgent = (id: number | null | undefined) =>
  useQuery({ queryKey: agentKey(id), queryFn: () => get<Agent>(`/agents/${id}`), enabled: !!id });
export const useMetrics = () => useQuery({ queryKey: ["metrics"], queryFn: () => get<Metric[]>("/metrics") });
export const useMetricReference = () =>
  useQuery({ queryKey: ["metrics", "reference"], queryFn: () => get<MetricReference>("/metrics/reference"), staleTime: 600_000 });
export const useSettings = (refetchInterval?: Poll<SettingsResponse>) => useQuery<SettingsResponse>({ queryKey: ["settings"], queryFn: () => get<SettingsResponse>("/settings"), ...(refetchInterval && { refetchInterval }) });
export const useMe = () => useQuery({ queryKey: ["me"], queryFn: () => get<Me>("/auth/me"), staleTime: 60_000 });
export const useCalls = () => useQuery({ queryKey: ["calls"], queryFn: () => get<CallBrief[]>("/calls") });
export const useAlerts = () => {
  const on = useFeature("alerts");
  return useQuery({ queryKey: ["alerts"], queryFn: () => get<Alert[]>("/alerts"), retry: false, enabled: on });
};

/** The paged conversations endpoint; older servers answer with a plain list. */
export function asCallPage(data: CallPage | CallBrief[]): CallPage {
  return Array.isArray(data) ? { items: data, total: data.length } : data;
}

/** How often a page asks again while its data cannot be read (`isAway`). */
export const AWAY_MS = 5_000;

const busySince = new WeakMap<object, number>();

/** A `refetchInterval` while the server works on what the query shows: every `fast` ms for a minute, then every 5 s, after
 * 5 minutes every 15 s, as work can wait long in the queue. A refusal (4xx) ends it; a server that is away is asked again. */
export function pollWhile<T>(query: { state: { data: T | undefined; error: unknown } }, busy: (data: T) => boolean, fast: number): number | false {
  const { data, error } = query.state;
  if (isAway(error)) return AWAY_MS;
  if (data === undefined || !busy(data) || (error instanceof ApiError && error.status < 500)) {
    busySince.delete(query);
    return false;
  }
  const since = busySince.get(query) ?? Date.now();
  busySince.set(query, since);
  const waited = Date.now() - since;
  return waited < 60_000 ? fast : waited < 300_000 ? 5_000 : 15_000;
}

export const useMetricLibrary = () => useQuery({ queryKey: ["metrics", "library"], queryFn: () => get<MetricLibrary>("/metrics/library"), retry: false });

/**
 * While the project has no judge model key every LLM metric ends in an error ("No LLM key found").
 * That is a setup step, not breakage, so screens show it as "needs a judge model key".
 */
export function useJudgeKey(): { missing: boolean; waiting: (metricId: number | null | undefined) => boolean } {
  const settings = useSettings();
  const metrics = useMetrics();
  const missing = settings.data?.stack?.judge_llm?.ok === false;
  const llm = new Set((metrics.data ?? []).filter((m) => m.type !== "custom_code").map((m) => m.id));
  return { missing, waiting: (id) => missing && id !== null && id !== undefined && llm.has(id) };
}

/** Query keys shared by screens that refresh an agent or its improvement loop. */
export const agentKey = (agentId: number | null | undefined) => ["agents", agentId] as const;
export const loopKey = (agentId: number | null | undefined) => ["agents", agentId, "loop"] as const;

export const useLoop = (agentId: number | null | undefined) => {
  const on = useFeature("loop");
  return useQuery({ queryKey: loopKey(agentId), queryFn: () => get<LoopData>(`/agents/${agentId}/loop`), enabled: !!agentId && on });
};

/** The Loop page's headline and its issues; `scope` is `{}` or `{ agent_id }`. */
export const useLoopSummary = (scope: { agent_id?: number }, refetchInterval?: number) =>
  useQuery({ queryKey: ["loop", "summary", scope], queryFn: () => get<LoopSummary>("/loop/summary", scope), refetchInterval });
export const useLoopIssues = (filters: { agent_id?: number; status?: string; q?: string }, refetchInterval?: number) =>
  useQuery({
    queryKey: ["loop", "issues", filters],
    queryFn: () => get<LoopIssueList>("/loop/issues", filters),
    refetchInterval,
    placeholderData: (prev) => prev,
  });

/** `useMutation` that ignores a call while the one before is still in flight. `disabled={isPending}` arrives a render
 * late, so two quick clicks would otherwise create or launch twice. */
export function useMutationOnce<TData = unknown, TVariables = void>(options: UseMutationOptions<TData, Error, TVariables>) {
  const busy = useRef(false);
  const mutation = useMutation({
    ...options,
    onSettled: (...args) => {
      busy.current = false;
      return options.onSettled?.(...args);
    },
  });
  const mutate = (variables: TVariables) => {
    if (busy.current) return;
    busy.current = true;
    mutation.mutate(variables);
  };
  return { ...mutation, mutate };
}
