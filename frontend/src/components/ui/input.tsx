// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import type { ComponentProps } from "react";
import { cn } from "@/lib/utils";

function Input({ className, ...props }: ComponentProps<"input">) {
  return <input data-slot="input" className={cn("h-8 w-full rounded-lg border border-input bg-field px-2.5 text-[13px] text-foreground transition-colors placeholder:text-zinc-400 aria-invalid:border-destructive outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-not-allowed disabled:opacity-50", className)} {...props} />;
}

export { Input };
