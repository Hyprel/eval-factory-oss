// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { type ReactNode, useEffect, useRef } from "react";
import { useBlocker } from "react-router-dom";
import { hasUnsavedWork, setUnsavedWork } from "../../lib/unsavedWork";
import { UnsavedDialog } from "../UnsavedDialog";

/** While `dirty`, leaving the page (or the view its address names) asks first. `release()` before leaving after a save. */
export function useLeaveGuard(dirty: boolean, lost: string): { dialog: ReactNode; release: () => void } {
  const released = useRef(false);
  const blocker = useBlocker(
    ({ currentLocation, nextLocation }) => dirty && hasUnsavedWork() && !released.current && (currentLocation.pathname !== nextLocation.pathname || currentLocation.search !== nextLocation.search),
  );
  useEffect(() => setUnsavedWork(dirty), [dirty]);
  useEffect(() => () => setUnsavedWork(false), []);
  useEffect(() => {
    if (!dirty) return;
    const warn = (e: BeforeUnloadEvent) => {
      if (!hasUnsavedWork()) return;
      e.preventDefault();
      e.returnValue = "";
    };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);
  return {
    dialog: <UnsavedDialog open={blocker.state === "blocked"} description={lost} onStay={() => blocker.state === "blocked" && blocker.reset()} onLeave={() => blocker.state === "blocked" && blocker.proceed()} />,
    release: () => {
      released.current = true;
    },
  };
}
