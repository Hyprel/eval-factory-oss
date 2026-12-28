// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// One key and value table of a test profile, with a read-only JSON view of what will be saved.
import { X } from "lucide-react";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { pretty } from "../../lib/format";
import type { Variables } from "../../lib/testSuites";
import { CodeBlock } from "../ui";

export interface Row { key: string; value: string }
export const rowsOf = (v: Variables | undefined): Row[] => Object.entries(v ?? {}).map(([key, value]) => ({ key, value }));
export const toVariables = (rows: Row[]): Variables => Object.fromEntries(rows.filter((r) => r.key || r.value).map((r) => [r.key, r.value]));

const NAME = /^[A-Za-z_][A-Za-z0-9_]*$/;
export function rowsProblem(rows: Row[]): string {
  const used = rows.filter((r) => r.key || r.value);
  if (used.some((r) => !NAME.test(r.key))) return "A variable name starts with a letter or _ and holds only letters, digits and _.";
  if (new Set(used.map((r) => r.key)).size !== used.length) return "Two variables in one table have the same name.";
  return "";
}

export function VariableTable({ title, hint, rows, onChange }: { title: string; hint: string; rows: Row[]; onChange: (rows: Row[]) => void }) {
  const [view, setView] = useState("table");
  const set = (i: number, patch: Partial<Row>) => onChange(rows.map((r, j) => (j === i ? { ...r, ...patch } : r)));
  return (
    <div role="group" aria-label={title} className="min-w-0">
      <Tabs value={view} onValueChange={setView} className="gap-2">
        <div className="flex flex-wrap items-end justify-between gap-2">
          <div className="min-w-0">
            <h3 className="text-[13px] font-semibold">{title}</h3>
            <p className="text-[12px] text-muted-foreground">{hint}</p>
          </div>
          <TabsList className="w-fit">
            <TabsTrigger value="table">Table</TabsTrigger>
            <TabsTrigger value="json">JSON</TabsTrigger>
          </TabsList>
        </div>
        <TabsContent value="table" className="space-y-1.5">
          {rows.length > 0 && (
            <div className="grid grid-cols-[1fr_1.4fr_auto] gap-1.5 text-[12px] font-medium text-muted-foreground" aria-hidden>
              <span>Variable</span>
              <span>Value</span>
              <span className="w-7" />
            </div>
          )}
          {rows.map((r, i) => (
            <div key={i} className="grid grid-cols-[1fr_1.4fr_auto] items-center gap-1.5">
              <Input aria-label={`Variable ${i + 1}`} className="font-mono" value={r.key} onChange={(e) => set(i, { key: e.target.value })} />
              <Input aria-label={`Value ${i + 1}`} value={r.value} onChange={(e) => set(i, { value: e.target.value })} />
              <Button variant="ghost" size="icon" aria-label={`Remove row ${i + 1}`} onClick={() => onChange(rows.filter((_, j) => j !== i))}>
                <X aria-hidden />
              </Button>
            </div>
          ))}
          <Button variant="outline" size="sm" onClick={() => onChange([...rows, { key: "", value: "" }])}>
            Add variable
          </Button>
        </TabsContent>
        <TabsContent value="json">
          <CodeBlock>{pretty(toVariables(rows))}</CodeBlock>
        </TabsContent>
      </Tabs>
    </div>
  );
}
