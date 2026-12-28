// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// What a viewer sees instead of the controls only an admin has. Every control that changes something goes through
// useCanEdit (lib/auth.ts), directly or through a component here. The server checks every request again.
import { Lock } from "lucide-react";
import type { ComponentProps, ReactNode } from "react";
import { useCanEdit } from "../lib/auth";
import { Button, Card, CodeBlock, ConfirmButton, EmptyState, IconButton, Page, PageHeader, Pill, Toggle } from "./ui";

/** Its children, for admins only. */
export function AdminOnly({ children, fallback = null }: { children: ReactNode; fallback?: ReactNode }) {
  return <>{useCanEdit() ? children : fallback}</>;
}

/** Button, ConfirmButton and IconButton for something that changes the project: a viewer does not see them. */
export function AdminButton(props: ComponentProps<typeof Button>) {
  return useCanEdit() ? <Button {...props} /> : null;
}
export function AdminConfirmButton(props: ComponentProps<typeof ConfirmButton>) {
  return useCanEdit() ? <ConfirmButton {...props} /> : null;
}
export function AdminIconButton(props: ComponentProps<typeof IconButton>) {
  return useCanEdit() ? <IconButton {...props} /> : null;
}

/** A switch for admins; for viewers, the setting it stands for in words. */
export function AdminToggle(props: ComponentProps<typeof Toggle>) {
  if (useCanEdit()) return <Toggle {...props} />;
  const { checked, label, hint, ariaLabel, testId } = props;
  const state = (
    <Pill size="sm" className="relative" tone={checked ? "green" : "grey"} testId={testId} attrs={{ "data-checked": checked ? "true" : "false" }}>
      {ariaLabel && label === undefined && <span className="sr-only">{ariaLabel}: </span>}
      {checked ? "On" : "Off"}
    </Pill>
  );
  if (label === undefined) return state;
  return (
    <div className="flex items-start gap-2.5">
      {state}
      <div className="min-w-0">
        <div className="text-[13px] text-ink">{label}</div>
        {hint && <div className="text-[12px] leading-snug text-zinc-500">{hint}</div>}
      </div>
    </div>
  );
}

/** Beside the project's name while the open project is read-only for this person. */
export function ViewOnlyLabel({ className }: { className?: string }) {
  if (useCanEdit()) return null;
  return (
    <Pill size="sm" className={className} title="You are a viewer in this project: you can look at everything, and an admin makes the changes" testId="view-only">
      View only
    </Pill>
  );
}

/** In place of a page or section a viewer has no access to. */
export function AdminOnlyNote({ children }: { children?: ReactNode }) {
  return (
    <Card>
      <EmptyState icon={Lock} title="Only admins can see this" testId="admin-only">
        {children ?? "You are a viewer in this project. Ask an admin if you need something here."}
      </EmptyState>
    </Card>
  );
}

/** A whole page only admins have (its address opened by a viewer). The page is not mounted, so it asks the server nothing. */
export function AdminPage({ title, kicker, back, children }: { title: string; kicker?: string; back?: { to: string; label: string }; children: ReactNode }) {
  if (useCanEdit()) return <>{children}</>;
  return (
    <Page>
      <PageHeader title={title} kicker={kicker} back={back} />
      <AdminOnlyNote />
    </Page>
  );
}

/** Settings as plain text, for someone who cannot change them. */
export function Facts({ items }: { items: { label: string; value: ReactNode; testId?: string }[] }) {
  return (
    <dl className="grid grid-cols-1 gap-x-6 gap-y-3.5 sm:grid-cols-2">
      {items.map((it) => (
        <div key={it.label} className="min-w-0">
          <dt className="text-[12px] font-medium text-zinc-500">{it.label}</dt>
          <dd data-testid={it.testId} className="mt-0.5 break-words text-[13px] leading-relaxed text-ink">
            {it.value || <span className="text-zinc-400">–</span>}
          </dd>
        </div>
      ))}
    </dl>
  );
}

/** A long text (a prompt, code) under its label, for reading. */
export function FactText({ label, text, code, testId, className }: { label: string; text: string; code?: boolean; testId?: string; className?: string }) {
  return (
    <div className={className}>
      <div className="mb-1 text-[12px] font-medium text-zinc-500">{label}</div>
      <CodeBlock wrap={!code} className="max-h-[60vh]" testId={testId}>
        {text || "(empty)"}
      </CodeBlock>
    </div>
  );
}
