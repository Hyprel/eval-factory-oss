// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { AlertTriangle, Loader2, Pencil, Plus, Trash2 } from "lucide-react";
import { useId, useState } from "react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import { TogglePill } from "@/components/ui/toggle-pill";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { errorText, get, put } from "../lib/api";
import { useCanEdit } from "../lib/auth";
import { ChipInput } from "./pii/ChipInput";
import { changeRule, detectorLabel, isMasked, MAX_RULES, rulesOf, setMasked, toDraft, toPolicy, type AnyRule, type Draft, type View } from "./pii/model";
import { RuleDialog } from "./pii/RuleDialog";
import { Section } from "./pii/Section";
import { TestPanel } from "./pii/TestPanel";
import { typeIcon, typeLabel } from "./pii/types";
import { QueryState } from "./ui";

const SHAPE = { digits: "Numbers only", alphanumeric: "Letters and numbers", custom: "Custom format" } as const;

export default function PiiPolicyTab() {
  const query = useQuery({ queryKey: ["pii-policy"], queryFn: () => get<View>("/pii-policy") });
  // the editor remounts on every new version
  return <QueryState query={query}>{(view) => <Editor key={view.version} view={view} />}</QueryState>;
}

function Editor({ view }: { view: View }) {
  const qc = useQueryClient();
  const admin = useCanEdit();
  const [draft, setDraft] = useState<Draft>(() => toDraft(view));
  const dirty = JSON.stringify(toPolicy(draft)) !== JSON.stringify(toPolicy(toDraft(view)));
  const save = useMutation({
    mutationFn: () => put<View>("/pii-policy", toPolicy(draft)),
    onSuccess: (d) => qc.setQueryData<View>(["pii-policy"], d),
  });

  return (
    <div className="max-w-4xl space-y-4">
      <header className="space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-[18px] font-semibold leading-tight">PII Privacy</h2>
            <p className="text-[12.5px] text-muted-foreground">
              {detectorLabel(view.model)} · Policy version {view.version}
            </p>
          </div>
          <div className="flex items-center gap-2">
            {dirty ? <Badge variant="warning">Unsaved changes</Badge> : view.version > 0 && <Badge variant="success">Saved</Badge>}
            <Button data-testid="pii-save" disabled={!admin || !dirty || save.isPending} onClick={() => save.mutate()}>
              {save.isPending && <Loader2 className="animate-spin" />}
              Save changes
            </Button>
          </div>
        </div>
        {save.error && (
          <Alert variant="destructive" data-testid="error-note">
            <AlertDescription>{errorText(save.error)}</AlertDescription>
          </Alert>
        )}
      </header>

      <Alert variant="warning">
        <AlertTriangle />
        <AlertDescription>
          Text, transcripts, traces and raw payloads are masked before storage or AI evaluation. Raw audio recordings stay unmasked in this version,
          speech-to-text receives that audio, and conversations taken in before masking was on stay unmasked.
        </AlertDescription>
      </Alert>
      {!admin && (
        <Alert>
          <AlertDescription>Only project admins can change these settings.</AlertDescription>
        </Alert>
      )}

      <fieldset disabled={!admin} className="min-w-0 space-y-4">
        <Types view={view} draft={draft} setDraft={setDraft} admin={admin} />
        <Rules view={view} draft={draft} setDraft={setDraft} admin={admin} />
        <NeverMask draft={draft} setDraft={setDraft} admin={admin} />
        <TestPanel view={view} draft={draft} admin={admin} />
      </fieldset>
    </div>
  );
}

interface SectionProps {
  draft: Draft;
  setDraft: (draft: Draft) => void;
  admin: boolean;
}

function Types({ view, draft, setDraft, admin }: SectionProps & { view: View }) {
  const builtIn = view.types.filter((t) => t.group !== "Custom");
  const groups = [...new Set(builtIn.map((t) => t.group))];
  return (
    <Section title="What gets masked" description="All built-in detectors run automatically. Turn any item off if your team needs it kept readable for evaluation.">
      <div className="space-y-2.5">
        {groups.map((group) => (
          <div key={group} className="grid gap-1.5 sm:grid-cols-[7.5rem_1fr]">
            <h4 className="text-[11.5px] font-semibold text-muted-foreground sm:leading-7">{group}</h4>
            <div className="flex flex-wrap gap-1.5">
              {builtIn
                .filter((t) => t.group === group)
                .map((t) => {
                  const Icon = typeIcon(t.name);
                  return (
                    <Tooltip key={t.name}>
                      <TooltipTrigger asChild>
                        <TogglePill
                          data-testid={`pii-type-${t.name}`}
                          disabled={!admin}
                          checked={isMasked(view, draft, t.name)}
                          onCheckedChange={(on) => setDraft(setMasked(view, draft, t.name, on))}
                        >
                          <Icon />
                          {typeLabel(t.name)}
                        </TogglePill>
                      </TooltipTrigger>
                      <TooltipContent>{t.description}</TooltipContent>
                    </Tooltip>
                  );
                })}
            </div>
          </div>
        ))}
      </div>
    </Section>
  );
}

function summary({ kind, rule }: AnyRule) {
  if (kind === "format") {
    return (
      <>
        Matches <code>{rule.pattern}</code> → <code>[{rule.type}]</code>
      </>
    );
  }
  return (
    <>
      After {rule.cues.map((c) => `"${c}"`).join(", ")} → {SHAPE[rule.value_shape]} → <code>[{rule.type}]</code>
    </>
  );
}

function Rules({ view, draft, setDraft, admin }: SectionProps & { view: View }) {
  // `{}` is the dialog open on a new rule
  const [editing, setEditing] = useState<{ rule?: AnyRule }>();
  const rules = rulesOf(draft);
  const full = draft.patterns.length >= MAX_RULES || draft.rules.length >= MAX_RULES;
  return (
    <Section
      title="Custom masking rules"
      description={
        <>
          Mask company-specific IDs, either by a fixed format (like <code>LN-482910</code>) or whenever a code follows a spoken phrase.
        </>
      }
      action={
        <Button size="sm" data-testid="pii-rule-add" disabled={!admin || full} onClick={() => setEditing({})}>
          <Plus />
          Add rule
        </Button>
      }
    >
        {rules.length === 0 ? (
          <p className="rounded-lg border border-dashed border-border p-4 text-[12.5px] text-muted-foreground">
            No custom rules yet. Built-in detectors still apply.
          </p>
        ) : (
          <ul className="divide-y divide-border rounded-lg border border-border">
            {rules.map((r, i) => {
              const label = r.rule.name;
              return (
                <li key={i} data-testid="pii-rule-row" className="flex items-center gap-2 pr-2">
                  <Button variant="ghost" className="h-auto min-w-0 flex-1 shrink flex-col items-start gap-0.5 whitespace-normal rounded-none px-3 py-2.5 text-left" onClick={() => setEditing({ rule: r })}>
                    <span className="flex items-center gap-2 text-foreground">
                      {label}
                      <Badge variant="outline">{r.kind === "format" ? "Format" : "Spoken phrase"}</Badge>
                    </span>
                    <span className="break-all text-[12px] font-normal">{summary(r)}</span>
                  </Button>
                  <Switch
                    aria-label={`Mask ${label}`}
                    disabled={!admin}
                    checked={isMasked(view, draft, r.rule.type)}
                    onCheckedChange={(on) => setDraft(setMasked(view, draft, r.rule.type, on))}
                  />
                  <Button variant="ghost" size="icon" aria-label={`Edit ${label}`} onClick={() => setEditing({ rule: r })}>
                    <Pencil />
                  </Button>
                  <Button variant="ghost" size="icon" aria-label={`Delete ${label}`} onClick={() => setDraft(changeRule(view, draft, r, undefined))}>
                    <Trash2 />
                  </Button>
                </li>
              );
            })}
          </ul>
        )}
      {editing && (
        <RuleDialog
          rule={editing.rule}
          onClose={() => setEditing(undefined)}
          onSave={(next) => {
            setDraft(changeRule(view, draft, editing.rule, next));
            setEditing(undefined);
          }}
        />
      )}
    </Section>
  );
}

function NeverMask({ draft, setDraft, admin }: SectionProps) {
  const id = useId();
  return (
    <Section title="Never mask" description="Keep your company, product, and plan names readable in transcripts.">
      <div className="space-y-3">
        <Label htmlFor={`${id}-term`} className="sr-only">
          Term to keep readable
        </Label>
        <div className="max-w-xl">
          <ChipInput
            id={`${id}-term`}
            testId="pii-allowlist"
            placeholder="Add a company, product, or plan name (e.g. Example Shield Plus)..."
            empty="No terms added."
            values={draft.terms}
            onChange={(terms) => setDraft({ ...draft, terms: terms.slice(0, 1000) })}
          />
        </div>
        <p className="text-[12px] text-muted-foreground">
          Applies to brand/product names, people, locations, and custom rules. Built-in emails, phone numbers, and IDs always stay masked for safety.
        </p>
        <div className="flex items-center gap-3">
          <Label htmlFor={`${id}-orgs`}>Also keep well-known bank, insurer, and brand names readable</Label>
          <Switch id={`${id}-orgs`} disabled={!admin} checked={draft.useDefaultOrgs} onCheckedChange={(useDefaultOrgs) => setDraft({ ...draft, useDefaultOrgs })} />
        </div>
      </div>
    </Section>
  );
}
