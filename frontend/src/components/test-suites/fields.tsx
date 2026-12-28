// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// Labelled controls for the test suite forms: a visible label, a hint and an error that the control names.
import { type ComponentProps, type KeyboardEvent, type ReactNode, useId } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";

type Extra = { label: string; hint?: ReactNode; error?: ReactNode };

function Shell({ id, label, hint, error, children }: Extra & { id: string; children: ReactNode }) {
  return (
    <div className="min-w-0 space-y-1.5">
      <Label htmlFor={id}>{label}</Label>
      {children}
      {(error || hint) && (
        <p id={`${id}-note`} className={error ? "text-[12px] leading-snug text-destructive" : "text-[12px] leading-snug text-muted-foreground"}>
          {error || hint}
        </p>
      )}
    </div>
  );
}

export function TextField({ label, hint, error, ...props }: Extra & ComponentProps<"input">) {
  const id = useId();
  return (
    <Shell id={id} label={label} hint={hint} error={error}>
      <Input id={id} aria-invalid={error ? true : undefined} aria-describedby={error || hint ? `${id}-note` : undefined} {...props} />
    </Shell>
  );
}

export function AreaField({ label, hint, error, ...props }: Extra & ComponentProps<"textarea">) {
  const id = useId();
  return (
    <Shell id={id} label={label} hint={hint} error={error}>
      <Textarea id={id} aria-invalid={error ? true : undefined} aria-describedby={error || hint ? `${id}-note` : undefined} {...props} />
    </Shell>
  );
}

/** A list to pick one from. `none` is the choice that stands for null. */
export function Picker({ label, hint, value, options, none, onChange }: Extra & { value: number | string | null; options: { value: number | string; label: string }[]; none?: string; onChange: (v: string | null) => void }) {
  const id = useId();
  return (
    <Shell id={id} label={label} hint={hint}>
      <Select value={value === null ? (none ? "none" : "") : String(value)} onValueChange={(v) => onChange(v === "none" ? null : v)}>
        <SelectTrigger id={id} aria-describedby={hint ? `${id}-note` : undefined}>
          <SelectValue placeholder="Choose one" />
        </SelectTrigger>
        <SelectContent>
          {none && <SelectItem value="none">{none}</SelectItem>}
          {options.map((o) => (
            <SelectItem key={o.value} value={String(o.value)}>
              {o.label}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </Shell>
  );
}

/** The arrow keys of a radio group whose buttons are its only children: they move the choice and the focus. */
function arrowKeys<T>(options: { value: T }[], value: T, onChange: (v: T) => void) {
  return (e: KeyboardEvent<HTMLDivElement>) => {
    const step = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowUp" ? -1 : 0;
    if (!step) return;
    e.preventDefault();
    const next = (options.findIndex((o) => o.value === value) + step + options.length) % options.length;
    onChange(options[next].value);
    (e.currentTarget.children[next] as HTMLElement).focus();
  };
}

/** A radio group drawn as buttons: the arrow keys move the choice, Tab reaches it once. */
export function Choice<T extends string | number>({ label, value, options, onChange }: { label: string; value: T; options: { value: T; label: string }[]; onChange: (v: T) => void }) {
  const id = useId();
  return (
    <div className="space-y-1.5">
      <div id={id} className="text-[12.5px] font-medium leading-none">
        {label}
      </div>
      <div role="radiogroup" aria-labelledby={id} className="flex flex-wrap gap-1.5" onKeyDown={arrowKeys(options, value, onChange)}>
        {options.map((o) => (
          <Button key={o.value} role="radio" aria-checked={o.value === value} tabIndex={o.value === value ? 0 : -1} size="sm" variant={o.value === value ? "default" : "outline"} onClick={() => onChange(o.value)}>
            {o.label}
          </Button>
        ))}
      </div>
    </div>
  );
}

/** A radio group as one small segmented control, for a place that has no room for a visible label. */
export function Segments<T extends string>({ label, value, options, onChange, className }: { label: string; value: T; options: { value: T; label: string; title?: string }[]; onChange: (v: T) => void; className?: string }) {
  return (
    <div role="radiogroup" aria-label={label} className={cn("inline-flex shrink-0 gap-0.5 rounded-lg bg-muted p-0.5", className)} onKeyDown={arrowKeys(options, value, onChange)}>
      {options.map((o) => (
        <Button key={o.value} role="radio" aria-checked={o.value === value} tabIndex={o.value === value ? 0 : -1} title={o.title} size="sm" variant="ghost" className={cn("h-6 rounded-md px-2 text-[12px]", o.value === value && "bg-card font-semibold text-foreground shadow-sm hover:bg-card")} onClick={() => onChange(o.value)}>
          {o.label}
        </Button>
      ))}
    </div>
  );
}

/** A text field one line high that grows with what is in it, so a long line is read whole and a saved line break stays. */
export function GrowingArea({ className, ...props }: ComponentProps<typeof Textarea>) {
  return <Textarea rows={1} className={cn("field-sizing-content min-h-8 resize-y py-1.5 leading-5 supports-[field-sizing:content]:resize-none", className)} {...props} />;
}
