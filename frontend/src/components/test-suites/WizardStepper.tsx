// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// The steps of the case editor: any of them can be opened at any time.
import { Check } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

export interface StepInfo<T extends string> { id: T; title: string; subtitle: string; done: boolean }

export function WizardStepper<T extends string>({ steps, current, disabled, onGo }: { steps: StepInfo<T>[]; current: T; disabled: boolean; onGo: (id: T) => void }) {
  return (
    <nav aria-label="Steps" className="card grid gap-0.5 p-2 sm:grid-cols-2 lg:sticky lg:top-4 lg:w-64 lg:shrink-0 lg:grid-cols-1">
      {steps.map((s, i) => {
        const on = s.id === current;
        const done = !on && s.done;
        return (
          <Button key={s.id} variant="ghost" disabled={disabled} aria-current={on ? "step" : undefined} className={cn("h-auto justify-start gap-3 whitespace-normal px-2 py-2 text-left disabled:bg-transparent", on && "bg-zinc-100")} onClick={() => onGo(s.id)}>
            <span
              aria-hidden
              className={cn("tnum flex size-7 shrink-0 items-center justify-center rounded-full border text-[12px] font-semibold", on ? "border-primary bg-primary text-primary-foreground" : done ? "border-emerald-600 bg-emerald-600 text-on" : "border-line")}
            >
              {done ? <Check /> : i + 1}
            </span>
            <span className="min-w-0">
              <span className={cn("block text-[13px] font-semibold", !disabled && "text-ink")}>{s.title}</span>{" "}
              <span className="block text-[12px] font-normal">{s.subtitle}</span>
            </span>
            {done && <span className="sr-only"> (done)</span>}
          </Button>
        );
      })}
    </nav>
  );
}
