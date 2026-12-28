// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useSyncExternalStore } from "react";

/**
 * Two facts about the open page: it holds typed work that is not saved (`dirty`), and the person agreed to lose it (`leaving`).
 * The project switcher, sign-out, the router guard and the tab-close warning ask only while there is work and no such answer.
 * `leaving` lasts until the move has finished (the page is gone, so `dirty` clears) or failed (`refuseLeave`).
 */
let dirty = false;
let leaving = false;
const listeners = new Set<() => void>();
const changed = () => listeners.forEach((l) => l());

export const hasUnsavedWork = () => dirty && !leaving;

export function setUnsavedWork(on: boolean) {
  if (dirty === on) return;
  dirty = on;
  if (!on) leaving = false;
  changed();
}

export function agreeToLeave() {
  leaving = true;
  changed();
}

export function refuseLeave() {
  leaving = false;
  changed();
}

export const useUnsavedWork = () =>
  useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    hasUnsavedWork,
  );
