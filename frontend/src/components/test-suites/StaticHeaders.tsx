// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// Headers sent as they are with every request, beside the one that carries the key.
import { X } from "lucide-react";
import { useId } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import type { HeaderRow } from "./chatTargetDraft";

const MOST = 20;

export function StaticHeaders({ rows, error, onChange }: { rows: HeaderRow[]; error?: string; onChange: (rows: HeaderRow[]) => void }) {
  const id = useId();
  const set = (i: number, patch: Partial<HeaderRow>) => onChange(rows.map((r, j) => (j === i ? { ...r, ...patch } : r)));
  return (
    <div role="group" aria-labelledby={id} className="space-y-1.5">
      <div>
        <div id={id} className="text-[12.5px] font-medium">
          Static headers
        </div>
        <p className="text-[12px] leading-snug text-muted-foreground">Sent with every request. Not for secrets: save those as the key.</p>
      </div>
      {rows.length > 0 && (
        <div className="grid grid-cols-[1fr_1.4fr_auto] gap-1.5 text-[12px] font-medium text-muted-foreground" aria-hidden>
          <span>Name</span>
          <span>Value</span>
          <span className="w-7" />
        </div>
      )}
      {rows.map((r, i) => (
        <div key={i} className="grid grid-cols-[1fr_1.4fr_auto] items-center gap-1.5">
          <Input aria-label={`Static header ${i + 1}`} className="font-mono" value={r.name} onChange={(e) => set(i, { name: e.target.value })} />
          <Input aria-label={`Static header ${i + 1} value`} value={r.value} onChange={(e) => set(i, { value: e.target.value })} />
          <Button variant="ghost" size="icon" aria-label={`Remove header ${i + 1}`} onClick={() => onChange(rows.filter((_, j) => j !== i))}>
            <X aria-hidden />
          </Button>
        </div>
      ))}
      {error && <p className="text-[12px] text-destructive">{error}</p>}
      <Button variant="outline" size="sm" disabled={rows.length >= MOST} onClick={() => onChange([...rows, { name: "", value: "" }])}>
        Add header
      </Button>
      {rows.length >= MOST && <p className="text-[12px] text-muted-foreground">At most {MOST} headers.</p>}
    </div>
  );
}
