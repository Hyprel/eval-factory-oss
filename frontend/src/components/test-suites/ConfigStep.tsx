// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { X } from "lucide-react";
import { type ClipboardEvent, type KeyboardEvent, useId } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import { type CaseForm, configProblem, MAX_TURNS, withPhrases } from "./caseForm";
import { TextField } from "./fields";
import { VoicePersonaControls } from "./VoicePersonaControls";

export function ConfigStep({ form, set }: { form: CaseForm; set: (c: Partial<CaseForm>) => void }) {
  const id = useId();
  const add = (typed: string[]) => set({ exit_phrases: withPhrases(form.exit_phrases, typed), exit_draft: "" });
  const onKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key !== "Enter" || e.nativeEvent.isComposing) return;
    e.preventDefault();
    add([form.exit_draft]);
  };
  // a one-line field would join pasted lines: each becomes its own phrase instead
  const onPaste = (e: ClipboardEvent<HTMLInputElement>) => {
    const pasted = e.clipboardData.getData("text");
    if (!/[\r\n]/.test(pasted)) return;
    e.preventDefault();
    const { value, selectionStart, selectionEnd } = e.currentTarget;
    add((value.slice(0, selectionStart ?? value.length) + pasted + value.slice(selectionEnd ?? value.length)).split(/[\r\n]+/));
  };
  return (
    <div className="space-y-5">
      <div className="flex items-center justify-between gap-4 rounded-lg border border-line p-3">
        <div className="min-w-0">
          <Label htmlFor={`${id}-transfer`}>Stop on transfer</Label>
          <p id={`${id}-transfer-note`} className="mt-1 text-[12px] leading-snug text-muted-foreground">
            The conversation ends when the agent transfers the customer to someone else.
          </p>
        </div>
        <Switch id={`${id}-transfer`} aria-describedby={`${id}-transfer-note`} checked={form.stop_on_transfer} onCheckedChange={(stop_on_transfer) => set({ stop_on_transfer })} />
      </div>
      <div className="space-y-1.5">
        <Label htmlFor={`${id}-exit`}>Exit phrases</Label>
        <Input
          id={`${id}-exit`}
          aria-describedby={`${id}-exit-note`}
          placeholder="Type a phrase, then press Enter"
          value={form.exit_draft}
          onChange={(e) => set({ exit_draft: e.target.value })}
          onKeyDown={onKeyDown}
          onPaste={onPaste}
          onBlur={() => form.exit_draft && add([form.exit_draft])}
        />
        <p id={`${id}-exit-note`} className="text-[12px] leading-snug text-muted-foreground">
          The conversation ends when the agent says one of them.
        </p>
        {/* its height is kept when empty, so the first chip does not move what is under it */}
        <ul className="flex min-h-6 flex-wrap gap-1.5">
          {form.exit_phrases.map((p) => (
            <li key={p} className="inline-flex min-h-6 max-w-full items-center gap-1 rounded-md border border-line bg-zinc-50 pl-2 text-[12px]">
              <span className="min-w-0 [overflow-wrap:anywhere]">{p}</span>
              <Button variant="ghost" size="icon" className="size-6" aria-label={`Remove exit phrase ${p}`} onClick={() => set({ exit_phrases: form.exit_phrases.filter((x) => x !== p) })}>
                <X aria-hidden />
              </Button>
            </li>
          ))}
        </ul>
      </div>
      <div className="max-w-40">
        <TextField label="Max turns" type="number" min={1} max={MAX_TURNS} hint={`1 to ${MAX_TURNS}`} error={configProblem(form) ? `1 to ${MAX_TURNS}, a whole number.` : undefined} value={form.max_turns} onChange={(e) => set({ max_turns: e.target.value })} />
      </div>
      <VoicePersonaControls triggers={form.voice_triggers} onTriggersChange={(voice_triggers) => set({ voice_triggers })} />
    </div>
  );
}
