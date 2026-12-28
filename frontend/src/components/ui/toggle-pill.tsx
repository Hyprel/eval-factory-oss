// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import type { ComponentProps } from "react";
import { cn } from "@/lib/utils";

/** An on/off choice drawn as a pill; a switch to assistive technology. */
function TogglePill({ checked, onCheckedChange, className, ...props }: Omit<ComponentProps<"button">, "onChange"> & { checked: boolean; onCheckedChange: (checked: boolean) => void }) {
  return (
    <button
      data-slot="toggle-pill"
      type="button"
      role="switch"
      aria-checked={checked}
      className={cn(
        "inline-flex h-7 select-none items-center gap-1.5 whitespace-nowrap rounded-full border px-2.5 text-[12.5px] font-medium outline-none transition-colors focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-not-allowed disabled:opacity-60 [&_svg]:size-3.5 [&_svg]:shrink-0",
        checked ? "border-sky-200 bg-sky-50 text-ink" : "border-line bg-transparent text-zinc-400 enabled:hover:text-zinc-600",
        className,
      )}
      {...props}
      onClick={() => onCheckedChange(!checked)}
    />
  );
}

export { TogglePill };
