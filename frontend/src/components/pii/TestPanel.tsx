// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useMutation } from "@tanstack/react-query";
import { AlertTriangle, Loader2, Play } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { errorText, post } from "../../lib/api";
import { cn } from "../../lib/utils";
import { exampleFor, rulesOf, toPolicy, type Draft, type Previewed, type View } from "./model";
import { Section } from "./Section";
import { groupTint, typeIcon, typeLabel } from "./types";

const TAG = /(\[[A-Z][A-Z0-9_]*_[0-9a-f]{6,}\])/;

const turns = (list: [string, string][]) => JSON.stringify(list.map(([role, content]) => ({ role, content })), null, 2);

const DEFAULT_SAMPLE =
  "My name is Rohan Mehta and my phone is 9876543210. You can email rohan.mehta@example.test or check PAN ABCPE1234F. I live in Pune.";

const BANKING = turns([
  ["agent", "Good morning, may I have your name, registered mobile number and PAN?"],
  ["caller", "I am Priya Sharma, my number is 9876543210, my PAN is ABCPE1234F and I live in Pune."],
]);
const OTP = turns([
  ["agent", "I have sent an OTP to your phone. Please read it out."],
  ["caller", "It is 482913."],
]);

function customSample(draft: Draft): string {
  const phrase = draft.rules[0];
  const format = draft.patterns[0];
  const parts: string[] = [];
  if (format) parts.push(`My ${format.name} is ${exampleFor(format.pattern)}.`);
  if (phrase) {
    const value = phrase.value_shape === "digits" ? "482913" : phrase.value_shape === "custom" ? exampleFor(phrase.pattern ?? "") : "QX7Z91K";
    parts.push(`My ${phrase.cues[0]} is ${value}.`);
  }
  if (draft.terms[0]) parts.push(`I am calling about ${draft.terms[0]}.`);
  return parts.join(" ") || "My loan is LN-482910 and my member code is QX7Z91K.";
}

const looksJson = (sample: string) => /^\s*[[{]/.test(sample);

function parsed(sample: string): unknown {
  if (!looksJson(sample)) return sample;
  try {
    return JSON.parse(sample);
  } catch {
    return sample;
  }
}

type Named = { label: (type: string) => string; group: (type: string) => string | undefined };

/** The text with each tag drawn as a chip naming what was there; the tag itself is in the tooltip. */
function Highlighted({ text, named }: { text: string; named: Named }) {
  return text.split(TAG).map((part, i) => {
    if (i % 2 === 0) return part;
    const type = part.slice(1, part.lastIndexOf("_"));
    const Icon = typeIcon(type);
    return (
      <Tooltip key={i}>
        <TooltipTrigger asChild>
          <Badge variant="outline" tabIndex={0} data-tag={part} className={cn("mx-0.5 align-middle font-sans text-ink", groupTint(named.group(type)))}>
            <Icon />
            {named.label(type)}
          </Badge>
        </TooltipTrigger>
        <TooltipContent className="font-mono">{part}</TooltipContent>
      </Tooltip>
    );
  });
}

type Turn = { role?: string; speaker?: string; content?: string; text?: string };
const isTurns = (v: unknown): v is Turn[] =>
  Array.isArray(v) && v.length > 0 && v.every((t) => t && typeof t === "object" && ("role" in t || "speaker" in t) && typeof (t.content ?? t.text) === "string");

function Masked({ result, view, draft }: { result: Previewed; view: View; draft: Draft }) {
  // a custom tag reads as the name its rule was given
  const named: Named = {
    label: (type) => rulesOf(draft).find((r) => r.rule.type === type)?.rule.name ?? typeLabel(type),
    group: (type) => view.types.find((t) => t.name === type)?.group,
  };
  if (result.quarantined) {
    return (
      <Alert variant="warning">
        <AlertTriangle />
        <AlertTitle>This sample would be blocked and not stored</AlertTitle>
        <AlertDescription>{result.reason}</AlertDescription>
      </Alert>
    );
  }
  const counts = new Map<string, number>();
  for (const e of result.entities) counts.set(e.type, (counts.get(e.type) ?? 0) + 1);
  const total = result.entities.length;
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="mr-1 text-[12.5px] font-semibold">
          {total} {total === 1 ? "item" : "items"} masked
        </span>
        {[...counts].map(([type, n]) => (
          <Badge key={type} variant="outline" className={cn("text-ink", groupTint(named.group(type)))}>
            {named.label(type)}
            {n > 1 && ` × ${n}`}
          </Badge>
        ))}
      </div>
      {isTurns(result.masked) ? (
        <ul className="space-y-2">
          {result.masked.map((turn, i) => {
            const who = turn.role ?? turn.speaker ?? "";
            const caller = !/agent|assistant|bot/i.test(who);
            return (
              <li key={i} className={caller ? "flex flex-col items-end" : "flex flex-col items-start"}>
                <span className="text-[11px] capitalize text-muted-foreground">{who}</span>
                <p className="max-w-[90%] break-words rounded-lg bg-bubble px-3 py-1.5 leading-relaxed">
                  <Highlighted text={turn.content ?? turn.text ?? ""} named={named} />
                </p>
              </li>
            );
          })}
        </ul>
      ) : (
        <div className={cn("whitespace-pre-wrap break-words text-[13px] leading-7", typeof result.masked === "string" ? "font-sans" : "font-mono")}>
          <Highlighted text={typeof result.masked === "string" ? result.masked : JSON.stringify(result.masked, null, 2)} named={named} />
        </div>
      )}
    </div>
  );
}

export function TestPanel({ view, draft, admin }: { view: View; draft: Draft; admin: boolean }) {
  const [sample, setSample] = useState(DEFAULT_SAMPLE);
  const preview = useMutation({ mutationFn: () => post<Previewed>("/pii-policy/preview", { policy: toPolicy(draft), sample: parsed(sample) }) });
  // show the result for the starting sample without a click; the preview saves nothing
  const autoRan = useRef(false);
  const { mutate } = preview;
  useEffect(() => {
    if (!admin || autoRan.current) return;
    autoRan.current = true;
    mutate();
  }, [admin, mutate]);
  const fill = (text: string) => {
    setSample(text);
    preview.reset();
  };
  return (
    <Section title="Test your rules" description="Try your current settings, saved or unsaved, on sample text. Nothing here is stored or logged.">
      <div className="space-y-3">
        <div className="flex flex-wrap gap-2">
          <Button variant="outline" size="sm" onClick={() => fill(BANKING)}>
            Banking call
          </Button>
          <Button variant="outline" size="sm" onClick={() => fill(OTP)}>
            OTP across turns
          </Button>
          <Button variant="outline" size="sm" onClick={() => fill(customSample(draft))}>
            With my custom rules
          </Button>
        </div>
        <div className="grid gap-3 lg:grid-cols-2">
          <div className="flex min-w-0 flex-col items-start gap-2">
            <Textarea
              aria-label="Sample text"
              data-testid="pii-sample"
              className={cn("min-h-56 flex-1", looksJson(sample) && "font-mono text-[12.5px]")}
              placeholder="Plain text, or a JSON list of turns. Up to 100 kB."
              value={sample}
              onChange={(e) => setSample(e.target.value)}
            />
            <Button data-testid="pii-preview-run" disabled={!admin || !sample.trim() || preview.isPending} onClick={() => preview.mutate()}>
              {preview.isPending ? <Loader2 className="animate-spin" /> : <Play />}
              Run test
            </Button>
          </div>
          <div data-testid="pii-preview-output" aria-live="polite" className="flex min-h-56 min-w-0 flex-col rounded-lg border border-border bg-muted/40 p-3">
            <h4 className="mb-2 text-[11.5px] font-semibold text-muted-foreground">Redacted preview</h4>
            {preview.error ? (
              <Alert variant="destructive" data-testid="error-note">
                <AlertDescription>{errorText(preview.error)}</AlertDescription>
              </Alert>
            ) : preview.data ? (
              <Masked result={preview.data} view={view} draft={draft} />
            ) : (
              <p className="grid flex-1 place-items-center text-center text-[12.5px] text-muted-foreground">Run a test to see exactly what gets masked.</p>
            )}
          </div>
        </div>
      </div>
    </Section>
  );
}
