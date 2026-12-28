// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// Small persisted UI preferences. The colour theme belongs to the browser; the agent the lists are narrowed to belongs to
// the person signed in, and goes when they do (claimPrefs).
import { useSyncExternalStore } from "react";

export type Theme = "night" | "paper";

const THEME_KEY = "hyprel.theme.v2";
const AGENT_KEY = "hyprel.agent";
const OWNER_KEY = "hyprel.owner";

type Listener = () => void;
const listeners = new Set<Listener>();
const subscribe = (fn: Listener) => {
  listeners.add(fn);
  return () => listeners.delete(fn);
};
const emit = () => listeners.forEach((fn) => fn());

function read(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}
function write(key: string, value: string | null): void {
  try {
    if (value === null) localStorage.removeItem(key);
    else localStorage.setItem(key, value);
  } catch {
    /* storage unavailable: the choice lasts for this page only */
  }
}

let theme: Theme = read(THEME_KEY) === "night" ? "night" : "paper";
let agentScope: number | null = (() => {
  const n = Number(read(AGENT_KEY));
  return Number.isInteger(n) && n > 0 ? n : null;
})();

export function applyTheme(): void {
  document.documentElement.dataset.theme = theme;
}

export function setTheme(next: Theme): void {
  theme = next;
  write(THEME_KEY, next);
  applyTheme();
  emit();
}

export function useTheme(): Theme {
  return useSyncExternalStore(subscribe, () => theme, () => "paper" as Theme);
}

export function setAgentScope(id: number | null): void {
  agentScope = id;
  write(AGENT_KEY, id === null ? null : String(id));
  emit();
}

/** The agent picked on the Agents page; null means all agents. */
export function useAgentScope(): number | null {
  return useSyncExternalStore(subscribe, () => agentScope, () => null);
}

let owner: string | null = read(OWNER_KEY);

/** Whose preferences these are: a user id, or null when nobody is signed in. */
export const usePrefsOwner = (): string | null => useSyncExternalStore(subscribe, () => owner, () => null);

/** The preferences are `userId`'s from now on (null: nobody's). Anyone else's are dropped, except the theme. */
export function claimPrefs(userId: string | null): void {
  if (owner === userId) return;
  owner = userId;
  agentScope = null;
  write(AGENT_KEY, null);
  write(OWNER_KEY, userId);
  emit();
}
