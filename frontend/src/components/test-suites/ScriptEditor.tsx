// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// One script, three views of it: the form edits it, the transcript and the JSON read it.
import { ChevronDown, GripVertical, Plus, X } from "lucide-react";
import { type ComponentProps, type ReactNode, useId, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { cn } from "@/lib/utils";
import { pretty } from "../../lib/format";
import { CodeBlock } from "../ui";
import { type FormLine, type FormScript, type FormTurn, newLine, newTurn, toScript } from "./caseForm";
import { GrowingArea, Segments } from "./fields";
import { moved, useReorder } from "./reorder";
import { ScriptPreview } from "./ScriptPreview";
import type { Track } from "./variables";

export function ScriptEditor({ script, onChange, track, variables }: { script: FormScript; onChange: (s: FormScript) => void; track: Track; variables: ReactNode }) {
  const [view, setView] = useState("form");
  // the collapsed cards: a condition by its key, 0 for the first message
  const [closed, setClosed] = useState<ReadonlySet<number>>(new Set());
  const toggle = (key: number) => setClosed((c) => new Set(c.has(key) ? [...c].filter((k) => k !== key) : [...c, key]));
  const turns = (next: FormTurn[]) => onChange({ ...script, turns: next });
  const setTurn = (key: number, change: Partial<FormTurn>) => turns(script.turns.map((t) => (t.key === key ? { ...t, ...change } : t)));
  const reorder = useReorder(script.turns.length, (from, to) => turns(moved(script.turns, from, to)));
  const id = useId();
  const add = useRef<HTMLButtonElement>(null);
  return (
    <div className="space-y-3">
      <Tabs value={view} onValueChange={setView} className="gap-0 rounded-lg border border-line">
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-t-[7px] border-b border-line bg-zinc-50 px-3 py-2">
          <h3 className="text-[13px] font-semibold">Conditions and replies</h3>
          <TabsList className="w-fit" aria-label="Script view">
            <TabsTrigger value="form" className="flex-none px-3">
              Form
            </TabsTrigger>
            <TabsTrigger value="transcript" className="flex-none px-3">
              Transcript
            </TabsTrigger>
            <TabsTrigger value="json" className="flex-none px-3">
              JSON
            </TabsTrigger>
          </TabsList>
        </div>
        <TabsContent value="form" className="space-y-3 p-3">
          <Row label="Role" htmlFor={`${id}-role`}>
            <GrowingArea id={`${id}-role`} value={script.role} onChange={(e) => onChange({ ...script, role: e.target.value })} placeholder="Who the customer is, for example: a patient who booked last week" {...track} />
          </Row>
          <Card title="First message" open={!closed.has(0)} onToggle={() => toggle(0)}>
            <Row label="Say" htmlFor={`${id}-first`}>
              <GrowingArea id={`${id}-first`} aria-label="First message" data-variables-default value={script.first_message} onChange={(e) => onChange({ ...script, first_message: e.target.value })} placeholder="Sent exactly as written, to open the conversation" {...track} />
            </Row>
          </Card>
          {script.turns.map((t, i) => (
            <Card
              key={t.key}
              role="group"
              aria-label={`Condition ${i + 1}`}
              title={`Condition ${i + 1}`}
              open={!closed.has(t.key)}
              onToggle={() => toggle(t.key)}
              {...reorder.row(i)}
              className={cn(reorder.over === i && "border-primary")}
              actions={
                <>
                  <Button variant="ghost" size="icon" aria-label={`Move condition ${i + 1}`} title="Drag, or press the up and down arrow keys" className="cursor-grab" {...reorder.handle(i)}>
                    <GripVertical aria-hidden />
                  </Button>
                  <Button variant="ghost" size="icon" aria-label={`Remove condition ${i + 1}`} onClick={() => {
                      turns(script.turns.filter((x) => x.key !== t.key));
                      add.current?.focus({ preventScroll: true });
                    }}>
                    <X aria-hidden />
                  </Button>
                </>
              }
            >
              <LineRows line={t} track={track} onChange={(c) => setTurn(t.key, c)} />
              {t.then.map((f, j) => (
                <div key={f.key} role="group" aria-label={`Follow-up ${j + 1}`} className="space-y-2 border-t border-dashed border-line pt-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[12.5px] font-semibold">Then</span>
                    <Button variant="ghost" size="icon" aria-label={`Remove follow-up ${j + 1}`} onClick={() => setTurn(t.key, { then: t.then.filter((x) => x.key !== f.key) })}>
                      <X aria-hidden />
                    </Button>
                  </div>
                  <LineRows line={f} track={track} onChange={(c) => setTurn(t.key, { then: t.then.map((x) => (x.key === f.key ? { ...x, ...c } : x)) })} />
                </div>
              ))}
              <Button variant="ghost" size="sm" className="ml-16" onClick={() => setTurn(t.key, { then: [...t.then, newLine()] })}>
                <Plus aria-hidden />
                Then say
              </Button>
            </Card>
          ))}
          <Button ref={add} variant="outline" size="sm" onClick={() => turns([...script.turns, newTurn()])}>
            <Plus aria-hidden />
            Add condition
          </Button>
          <p className="text-[12px] text-muted-foreground">A fixed reply is sent exactly as written. An intent reply is said in the customer's own words. An empty "When" matches any message.</p>
        </TabsContent>
        <TabsContent value="transcript" className="p-3">
          <ScriptPreview script={toScript(script)} />
        </TabsContent>
        <TabsContent value="json" className="p-3">
          <CodeBlock>{pretty(toScript(script))}</CodeBlock>
        </TabsContent>
      </Tabs>
      {view === "form" && variables}
    </div>
  );
}

function Row({ label, htmlFor, children }: { label: string; htmlFor: string; children: ReactNode }) {
  return (
    <div className="grid grid-cols-[3.5rem_minmax(0,1fr)] items-start gap-2">
      <Label htmlFor={htmlFor} className="pt-2.5 text-muted-foreground">
        {label}
      </Label>
      {children}
    </div>
  );
}

function Card({ title, open, onToggle, actions, children, className, ...props }: ComponentProps<"div"> & { title: string; open: boolean; onToggle: () => void; actions?: ReactNode }) {
  return (
    <div className={cn("rounded-lg border border-line", className)} {...props}>
      <div className={cn("flex items-center gap-1 rounded-t-[7px] bg-zinc-50 px-1.5 py-1", !open && "rounded-b-[7px]")}>
        <Button variant="ghost" size="sm" aria-expanded={open} className="font-semibold text-ink" onClick={onToggle}>
          <ChevronDown aria-hidden className={open ? "" : "-rotate-90"} />
          {title}
        </Button>
        <span className="flex-1" />
        {actions}
      </div>
      {open && <div className="space-y-2 border-t border-line p-3">{children}</div>}
    </div>
  );
}

/** What the agent has to say, and what the customer answers. */
function LineRows({ line, onChange, track }: { line: FormLine; onChange: (c: Partial<FormLine>) => void; track: Track }) {
  const id = useId();
  return (
    <>
      <Row label="When" htmlFor={`${id}-when`}>
        <GrowingArea id={`${id}-when`} value={line.when} onChange={(e) => onChange({ when: e.target.value })} placeholder="Leave empty to match any message" {...track} />
      </Row>
      <Row label="Say" htmlFor={`${id}-say`}>
        <div className="flex items-start gap-1 rounded-lg border border-input bg-field pr-[3px] focus-within:ring-2 focus-within:ring-ring">
          <GrowingArea id={`${id}-say`} className="min-h-[30px] flex-1 resize-none border-0 bg-transparent focus-visible:ring-0" value={line.say} onChange={(e) => onChange({ say: e.target.value })} placeholder="What the customer answers" {...track} />
          <Segments
            label="How to say it"
            className="mt-px"
            value={line.mode}
            options={[
              { value: "fixed", label: "Fixed", title: "Sent exactly as written" },
              { value: "intent", label: "Intent", title: "Said in the customer's own words" },
            ]}
            onChange={(mode) => onChange({ mode })}
          />
        </div>
      </Row>
    </>
  );
}
