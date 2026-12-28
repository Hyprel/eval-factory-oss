// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import type { ReactNode } from "react";
import { Separator } from "@/components/ui/separator";

/** A titled part of the page, set off by a hairline instead of a box. */
export function Section({ title, description, action, children }: { title: string; description: ReactNode; action?: ReactNode; children: ReactNode }) {
  return (
    <section className="pt-2">
      <Separator className="mb-5" />
      <div className="mb-3 flex items-start justify-between gap-3">
        <div>
          <h3 className="font-display text-[14px] font-semibold leading-tight">{title}</h3>
          <p className="mt-1 text-[12.5px] text-muted-foreground">{description}</p>
        </div>
        {action}
      </div>
      {children}
    </section>
  );
}
