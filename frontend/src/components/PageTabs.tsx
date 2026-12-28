// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { type ReactNode, useEffect, useLayoutEffect, useRef } from "react";
import { useLocation, useNavigate, useSearchParams } from "react-router-dom";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";

export interface PageTab {
  id: string;
  label: string;
  /** A tab with an address of its own, instead of `?tab=`. */
  to?: string;
}

/** The open tab: the one at this address or named by `?tab=`, else the first. */
export function useTab(tabs: PageTab[]): string {
  const [params] = useSearchParams();
  const { pathname } = useLocation();
  const asked = params.get("tab");
  return (tabs.find((t) => (t.to ? t.to === pathname : t.id === asked)) ?? tabs[0]).id;
}

/** The strip a page has just been swapped under, whose focus the old strip had: it is a new element, so it takes the focus back. */
let refocus: string | null = null;

/** The strip under a page's title. The open tab is in the address (`?tab=`, none for the first), so a reload keeps it.
 * A tab starts with a clean address: the filters of the other tab mean nothing here. `testId` goes on the list, and each
 * tab gets `<testId>-<id>`. One tab alone has nothing to switch to: no strip. */
export function PageTabs({ tabs, testId }: { tabs: PageTab[]; testId: string }) {
  const [, setParams] = useSearchParams();
  const navigate = useNavigate();
  const value = useTab(tabs);
  const list = useRef<HTMLDivElement>(null);
  // Radix asks for a tab on press and again on focus, before the address has changed: one choice, one history entry
  const asked = useRef(value);
  const open = useRef(value);
  open.current = value;
  useEffect(() => {
    asked.current = value;
  }, [value]);
  // the page under the strip is another component, so the strip is new after each switch: the focus goes back to the open tab
  useLayoutEffect(() => {
    if (refocus !== testId) return;
    refocus = null;
    list.current?.querySelector<HTMLElement>('[data-state="active"]')?.focus();
  }, [testId]);
  if (tabs.length < 2) return null;
  const choose = (id: string) => {
    if (id === asked.current) return;
    asked.current = id;
    refocus = testId;
    const to = tabs.find((t) => t.id === id)?.to;
    if (!to) return setParams(id === tabs[0].id ? {} : { tab: id });
    navigate(to);
    // a page with unsaved work may refuse the move: the same tab can then be asked for again
    setTimeout(() => (asked.current = open.current));
  };
  return (
    <Tabs value={value} onValueChange={choose} className="mb-4">
      <TabsList ref={list} data-testid={testId} className="w-fit">
        {tabs.map((t) => (
          <TabsTrigger key={t.id} value={t.id} id={`${testId}-trigger-${t.id}`} aria-controls={`${testId}-panel`} data-testid={`${testId}-${t.id}`} className="flex-none px-4">
            {t.label}
          </TabsTrigger>
        ))}
      </TabsList>
    </Tabs>
  );
}

/** What the strip's tabs control: the page under the open tab. */
export function TabPanel({ tabs, testId, children }: { tabs: PageTab[]; testId: string; children: ReactNode }) {
  const value = useTab(tabs);
  if (tabs.length < 2) return <>{children}</>;
  return (
    <div role="tabpanel" id={`${testId}-panel`} aria-labelledby={`${testId}-trigger-${value}`}>
      {children}
    </div>
  );
}
