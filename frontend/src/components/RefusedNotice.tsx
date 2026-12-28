// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { CircleAlert, X } from "lucide-react";
import { useEffect } from "react";
import { clearRefusedWrite, isAdmin, useRefusedWrite, useSession } from "../lib/auth";
import { IconButton } from "./ui";

/**
 * Someone who was an admin when they pressed Save, and is not one any more: the form they were in is gone, so this says
 * what happened to the change. App renders it outside every screen, so it outlives the form, the page and the reset of
 * the cached answers, until it is dismissed, the person is an admin again, or another person or project is open.
 */
export function RefusedNotice() {
  const refused = useRefusedWrite();
  const { data, error, isRefetching } = useSession();
  const samePerson = !!data && data.user.id === refused?.userId;
  const org = data?.organization ?? null;
  const samePlace = samePerson && (org === null || org.id === refused?.orgId);
  // the session is read again before the refusal is recorded; a failed read says nothing about the role
  const settled = !isRefetching && !error;
  const over = refused !== null && settled && (!samePlace || isAdmin(data?.role));
  useEffect(() => {
    if (over) clearRefusedWrite();
  }, [over]);
  const show = refused !== null && samePlace && !isAdmin(data?.role);
  return (
    // the alert region itself is always there: a screen reader announces what appears in it
    <div role="alert" className="pointer-events-none fixed inset-x-0 bottom-5 z-[60] flex justify-center pl-[calc(56px+1rem)] pr-4 min-[900px]:pl-[calc(228px+1rem)]">
      {show && (
        <div data-testid="refused-notice" className="pointer-events-auto flex max-w-md items-start gap-2.5 rounded-lg border border-amber-200 bg-amber-50 py-2.5 pl-3.5 pr-2 text-[13px] leading-snug text-amber-900 shadow-xl">
          <CircleAlert className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
          <span className="min-w-0 py-px">{org ? "You are now a viewer." : "You no longer have access to this project."} Your last change was not saved.</span>
          <IconButton icon={X} label="Dismiss" data-testid="refused-notice-dismiss" className="-my-1 shrink-0 !text-amber-900" onClick={clearRefusedWrite} />
        </div>
      )}
    </div>
  );
}
