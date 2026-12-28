// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { ChevronRight } from "lucide-react";
import { useState, type FormEvent, type ReactNode } from "react";
import { Button } from "@/components/ui/button";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Separator } from "@/components/ui/separator";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { addValues, ChipInput } from "./ChipInput";
import { tagFromName, TAG_PATTERN, type AnyRule, type PhraseRule } from "./model";

type Errors = Partial<Record<"name" | "tag" | "pattern" | "cues" | "gap", string>>;

function Field({ id, label, error, children }: { id: string; label: string; error?: string; children: ReactNode }) {
  return (
    <div className="space-y-1.5">
      <Label htmlFor={id}>{label}</Label>
      {children}
      {error && (
        <p role="alert" className="text-[12px] text-red-700">
          {error}
        </p>
      )}
    </div>
  );
}

/** Mounted only while open, so its state starts from `rule` each time. */
export function RuleDialog({ rule, onClose, onSave }: { rule: AnyRule | undefined; onClose: () => void; onSave: (next: AnyRule) => void }) {
  const phrase = rule?.kind === "phrase" ? rule.rule : undefined;
  const [kind, setKind] = useState<AnyRule["kind"]>(rule?.kind ?? "format");
  const [name, setName] = useState(rule?.rule.name ?? "");
  const [ownTag, setOwnTag] = useState<string | undefined>(rule && rule.rule.type !== tagFromName(rule.rule.name) ? rule.rule.type : undefined);
  const [pattern, setPattern] = useState(rule?.rule.pattern ?? "");
  const [cues, setCues] = useState<string[]>(phrase?.cues ?? []);
  const [cue, setCue] = useState("");
  const [shape, setShape] = useState<PhraseRule["value_shape"]>(phrase?.value_shape ?? "digits");
  const [gap, setGap] = useState(rule ? String(phrase?.max_gap_chars ?? "") : "80");
  const [advanced, setAdvanced] = useState(false);
  const [errors, setErrors] = useState<Errors>({});
  // a cleared tag field falls back to the name
  const tag = ownTag || tagFromName(name);
  const needsPattern = kind === "format" || shape === "custom";

  const submit = (event: FormEvent) => {
    event.preventDefault();
    const allCues = addValues(cues, [cue]);
    const found: Errors = {};
    if (!name.trim()) found.name = "Give the rule a name.";
    if ((ownTag || name.trim()) && !TAG_PATTERN.test(tag)) found.tag = "Use 2 to 32 capital letters, digits or underscores, starting with a letter.";
    if (needsPattern && !pattern.trim()) found.pattern = "Enter the pattern to match.";
    if (kind === "phrase" && allCues.length === 0) found.cues = "Add at least one trigger phrase.";
    if (kind === "phrase" && allCues.length > 50) found.cues = "Use 50 trigger phrases or fewer.";
    if (kind === "phrase" && gap !== "" && !(Number.isInteger(Number(gap)) && Number(gap) >= 0 && Number(gap) <= 1000)) {
      found.gap = "Enter a whole number from 0 to 1000.";
      setAdvanced(true);
    }
    setErrors(found);
    if (Object.keys(found).length) return;
    const confidence = rule?.rule.confidence;
    if (kind === "format") {
      onSave({ kind, rule: { ...(rule?.kind === "format" ? rule.rule : {}), name: name.trim(), type: tag, pattern, confidence } });
    } else {
      onSave({
        kind,
        rule: { ...phrase, name: name.trim(), type: tag, cues: allCues, value_shape: shape, pattern: shape === "custom" ? pattern : undefined, max_gap_chars: gap === "" ? undefined : Number(gap), confidence },
      });
    }
  };

  const nameAndTag = (placeholder: string) => (
    <>
      <Field id="rule-name" label="Rule name" error={errors.name}>
        <Input id="rule-name" maxLength={100} placeholder={placeholder} aria-invalid={!!errors.name} value={name} onChange={(e) => setName(e.target.value)} />
      </Field>
      <Field id="rule-tag" label="Replacement tag (optional)" error={errors.tag}>
        <Input id="rule-tag" className="font-mono" maxLength={32} placeholder="Auto-generated from name" aria-invalid={!!errors.tag} value={ownTag ?? tag} onChange={(e) => setOwnTag(e.target.value.toUpperCase())} />
        <p className="text-[12px] text-muted-foreground">
          Replaces match with <code className="rounded bg-muted px-1.5 py-0.5 text-foreground">[{tag || "TAG"}_…]</code>
        </p>
      </Field>
    </>
  );
  const patternField = (label: string) => (
    <Field id="rule-pattern" label={label} error={errors.pattern}>
      <Input id="rule-pattern" className="font-mono" maxLength={500} placeholder="e.g. LN-\d{6}" aria-invalid={!!errors.pattern} value={pattern} onChange={(e) => setPattern(e.target.value)} />
    </Field>
  );

  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>{rule ? "Edit rule" : "Add rule"}</DialogTitle>
          <DialogDescription>Nothing changes until you save the page.</DialogDescription>
        </DialogHeader>
        <form onSubmit={submit} noValidate className="space-y-4">
          <Tabs value={kind} onValueChange={(v) => setKind(v as AnyRule["kind"])}>
            {!rule && (
              <TabsList>
                <TabsTrigger value="format">Match a format</TabsTrigger>
                <TabsTrigger value="phrase">After a spoken phrase</TabsTrigger>
              </TabsList>
            )}
            <TabsContent value="format" className="space-y-4">
              {nameAndTag("e.g. Loan ID")}
              {patternField("Format pattern (regex)")}
            </TabsContent>
            <TabsContent value="phrase" className="space-y-4">
              {nameAndTag("e.g. Member code")}
              <Field id="rule-cues" label="Trigger phrases" error={errors.cues}>
                <ChipInput id="rule-cues" values={cues} onChange={setCues} pending={cue} onPending={setCue} placeholder="e.g. member code" empty="Type a phrase and press Enter." />
              </Field>
              <Field id="rule-shape" label="What to mask next">
                <Select value={shape} onValueChange={(v) => setShape(v as PhraseRule["value_shape"])}>
                  <SelectTrigger id="rule-shape">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="digits">Numbers only</SelectItem>
                    <SelectItem value="alphanumeric">Letters and numbers</SelectItem>
                    <SelectItem value="custom">Custom format (regex)</SelectItem>
                  </SelectContent>
                </Select>
              </Field>
              {shape === "custom" && patternField("Value pattern (regex)")}
              <Collapsible open={advanced} onOpenChange={setAdvanced}>
                <CollapsibleTrigger asChild>
                  <Button variant="ghost" size="sm" className="-ml-2 data-[state=open]:[&_svg]:rotate-90">
                    <ChevronRight />
                    Advanced
                  </Button>
                </CollapsibleTrigger>
                <CollapsibleContent className="pt-2">
                  <Field id="rule-gap" label="Maximum distance after phrase (characters)" error={errors.gap}>
                    <Input id="rule-gap" type="number" min={0} max={1000} placeholder="80" aria-invalid={!!errors.gap} value={gap} onChange={(e) => setGap(e.target.value)} />
                  </Field>
                </CollapsibleContent>
              </Collapsible>
            </TabsContent>
          </Tabs>
          <Separator />
          <DialogFooter>
            <Button variant="outline" onClick={onClose}>
              Cancel
            </Button>
            <Button type="submit" data-testid="pii-rule-submit">
              {rule ? "Update rule" : "Add rule"}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
