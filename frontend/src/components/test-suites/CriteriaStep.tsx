// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { Check, GripVertical, Plus, X } from "lucide-react";
import { type ReactNode, useId, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { TogglePill } from "@/components/ui/toggle-pill";
import { cn } from "@/lib/utils";
import { useMetrics } from "../../lib/hooks";
import { ErrorNote, Notice } from "../ui";
import { type CaseForm, newStatement, type Statement } from "./caseForm";
import { GrowingArea } from "./fields";
import { moved, useReorder } from "./reorder";
import type { Track } from "./variables";

/** More metrics than this get a search box. */
const SEARCH_FROM = 11;

export function CriteriaStep({ form, set, track, variables }: { form: CaseForm; set: (c: Partial<CaseForm>) => void; track: Track; variables: ReactNode }) {
  const statements = form.expected_outcome;
  const change = (expected_outcome: Statement[]) => set({ expected_outcome });
  const reorder = useReorder(statements.length, (from, to) => change(moved(statements, from, to)));
  const id = useId();
  const add = useRef<HTMLButtonElement>(null);
  const none = !statements.some((s) => s.text.trim()) && !form.metric_ids.length;
  return (
    <div className="space-y-5">
      <section className="space-y-2">
        <h3 className="text-[13px] font-semibold">Expected outcome</h3>
        <p className="text-[12px] text-muted-foreground">Each statement is graded on its own. Any one that fails, fails the conversation.</p>
        {statements.map((s, i) => (
          <div key={s.key} {...reorder.row(i)} className={cn("flex items-start gap-1 rounded-lg border border-transparent", reorder.over === i && "border-primary")}>
            <Label htmlFor={`${id}-${s.key}`} className="w-24 shrink-0 pt-2.5 text-muted-foreground">
              Statement {i + 1}
            </Label>
            <GrowingArea id={`${id}-${s.key}`} value={s.text} onChange={(e) => change(statements.map((x) => (x.key === s.key ? { ...x, text: e.target.value } : x)))} placeholder="For example: the agent states the late fee before cancelling" {...track} />
            <Button variant="ghost" size="icon" aria-label={`Move statement ${i + 1}`} title="Drag, or press the up and down arrow keys" className="mt-0.5 cursor-grab" {...reorder.handle(i)}>
              <GripVertical aria-hidden />
            </Button>
            <Button variant="ghost" size="icon" aria-label={`Remove statement ${i + 1}`} className="mt-0.5" onClick={() => {
                change(statements.filter((x) => x.key !== s.key));
                add.current?.focus({ preventScroll: true });
              }}>
              <X aria-hidden />
            </Button>
          </div>
        ))}
        <Button ref={add} variant="outline" size="sm" onClick={() => change([...statements, newStatement()])}>
          <Plus aria-hidden />
          Add statement
        </Button>
      </section>
      {variables}
      <Metrics chosen={form.metric_ids} onChange={(metric_ids) => set({ metric_ids })} />
      {none && <Notice tone="amber">With no statement and no metric, this case can only end as "No verdict".</Notice>}
    </div>
  );
}

function Metrics({ chosen, onChange }: { chosen: number[]; onChange: (ids: number[]) => void }) {
  const metrics = useMetrics();
  const [search, setSearch] = useState("");
  const all = metrics.data ?? [];
  const found = all.filter((m) => m.name.toLowerCase().includes(search.trim().toLowerCase()));
  return (
    <div role="group" aria-label="Metrics" className="space-y-2">
      <h3 className="text-[13px] font-semibold">Metrics</h3>
      <p className="text-[12px] text-muted-foreground">
        Optional. A metric you pick also scores this case's conversations.{chosen.length > 0 && ` ${chosen.length} picked.`}
      </p>
      <ErrorNote error={metrics.error} />
      {metrics.data?.length === 0 && <p className="text-[12.5px] text-muted-foreground">This project has no metrics yet.</p>}
      {all.length >= SEARCH_FROM && <Input type="search" aria-label="Find a metric" placeholder="Search by name" className="max-w-64" value={search} onChange={(e) => setSearch(e.target.value)} />}
      {all.length > 0 && !found.length && <p className="text-[12.5px] text-muted-foreground">No metric matches.</p>}
      <div className="flex flex-wrap gap-1.5">
        {found.map((m) => {
          const on = chosen.includes(m.id);
          return (
            <TogglePill key={m.id} checked={on} onCheckedChange={(next) => onChange(next ? [...chosen, m.id] : chosen.filter((x) => x !== m.id))} className="h-auto min-h-7 max-w-full whitespace-normal py-1 text-left [overflow-wrap:anywhere]">
              {on ? <Check aria-hidden /> : <Plus aria-hidden />}
              {m.name}
            </TogglePill>
          );
        })}
      </div>
    </div>
  );
}
