// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { type ReactNode, useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { agreeToLeave, hasUnsavedWork, refuseLeave, useUnsavedWork } from "../lib/unsavedWork";

/** "You have unsaved changes": keep editing, or leave. Focus goes back to the link or button that was used. */
export function UnsavedDialog({
  open,
  onStay,
  onLeave,
  description = "If you leave this page now, the changes you made to this metric are lost.",
}: {
  open: boolean;
  onStay: () => void;
  onLeave: () => void;
  description?: string;
}) {
  const used = useRef<HTMLElement | null>(null);
  // before the dialog takes focus
  useLayoutEffect(() => {
    if (open && document.activeElement instanceof HTMLElement && document.activeElement !== document.body) used.current = document.activeElement;
  }, [open]);
  return (
    <Dialog open={open} onOpenChange={(o) => !o && onStay()}>
      <DialogContent
        data-testid="metric-leave-dialog"
        onCloseAutoFocus={(e) => {
          e.preventDefault();
          used.current?.focus();
        }}
      >
        <DialogHeader>
          <DialogTitle>You have unsaved changes</DialogTitle>
          <DialogDescription>{description}</DialogDescription>
        </DialogHeader>
        <DialogFooter>
          <Button variant="outline" data-testid="metric-leave-stay" onClick={onStay}>
            Keep editing
          </Button>
          <Button variant="destructive" data-testid="metric-leave-confirm" onClick={onLeave}>
            Leave
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

/**
 * `guarded(go)` runs `go` now, or, while a page holds unsaved work, asks first: "Keep editing" drops `go`, "Leave" runs it.
 * `go` returns a promise: if it fails (rejects, or resolves `false`) the person's "Leave" is taken back, and leaving asks again.
 * If the work is saved while the question is open, the question closes and `go` runs.
 */
export function useAskBeforeDiscarding(): { guarded: (go: () => Promise<unknown>) => void; dialog: ReactNode } {
  const unsaved = useUnsavedWork();
  const [ask, setAsk] = useState<(() => Promise<unknown>) | null>(null);
  const guarded = useCallback((go: () => Promise<unknown>) => (hasUnsavedWork() ? setAsk(() => go) : void attempt(go)), []);
  useEffect(() => {
    if (ask && !unsaved) {
      setAsk(null);
      void attempt(ask);
    }
  }, [ask, unsaved]);
  const dialog = (
    <UnsavedDialog
      open={!!ask}
      onStay={() => setAsk(null)}
      onLeave={() => {
        const go = ask;
        setAsk(null);
        agreeToLeave();
        if (go) void attempt(go);
      }}
    />
  );
  return { guarded, dialog };
}

async function attempt(go: () => Promise<unknown>) {
  try {
    if ((await go()) === false) refuseLeave();
  } catch {
    refuseLeave();
  }
}
