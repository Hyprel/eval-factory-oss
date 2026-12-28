// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import * as LabelPrimitive from "@radix-ui/react-label";
import type { ComponentProps } from "react";
import { cn } from "@/lib/utils";

function Label({ className, ...props }: ComponentProps<typeof LabelPrimitive.Root>) {
  return <LabelPrimitive.Root data-slot="label" className={cn("text-[12.5px] font-medium leading-none peer-disabled:opacity-50", className)} {...props} />;
}

export { Label };
