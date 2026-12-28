// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// A list to switch any number of on, by name.
import { useId } from "react";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import { ErrorNote, Skeleton } from "../ui";

export function SwitchList({ legend, items, picked, onChange, note, error }: { legend: string; items: { id: number; name: string }[] | undefined; picked: number[]; onChange: (ids: number[]) => void; note?: string; error?: unknown }) {
  const id = useId();
  return (
    <fieldset className="min-w-0">
      <legend className="mb-1.5 text-[12.5px] font-medium">{legend}</legend>
      {error ? (
        <ErrorNote error={error} />
      ) : !items ? (
        <Skeleton className="h-16 w-full" />
      ) : items.length === 0 ? (
        <p className="rounded-lg border border-line p-2.5 text-[12.5px] text-muted-foreground">None yet.</p>
      ) : (
        <ul className="max-h-36 space-y-1.5 overflow-y-auto rounded-lg border border-line p-2.5">
          {items.map((x) => (
            <li key={x.id} className="flex items-start gap-2">
              <Switch id={`${id}-${x.id}`} checked={picked.includes(x.id)} onCheckedChange={(on) => onChange(on ? [...picked, x.id] : picked.filter((p) => p !== x.id))} />
              <Label htmlFor={`${id}-${x.id}`} className="min-w-0 break-words pt-0.5 leading-snug">
                {x.name}
              </Label>
            </li>
          ))}
        </ul>
      )}
      {note && <p className="mt-1 text-[12px] leading-snug text-muted-foreground">{note}</p>}
    </fieldset>
  );
}
