// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// How a simulated caller sounds (a persona's voice_config) and, for one test case, what the caller does.
import { type ChangeEvent, useId } from "react";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import { cn } from "@/lib/utils";
import type { components } from "../../lib/api.gen";
import { Picker, TextField } from "./fields";

export type VoiceConfig = components["schemas"]["VoiceConfig"];
export type VoiceTriggers = components["schemas"]["VoiceTriggers"];

export const DEFAULT_VOICE_CONFIG: VoiceConfig = { provider: "cartesia", voice: "kavita", pace: 1, noise: "clean", phone_line_8khz: true };
export const DEFAULT_VOICE_TRIGGERS: VoiceTriggers = { barge_in: false, dtmf: "", silence_ms: null };

const PROVIDERS: { value: VoiceConfig["provider"]; label: string }[] = [
  { value: "cartesia", label: "Cartesia" },
  { value: "deepgram", label: "Deepgram" },
  { value: "local_indian", label: "Local Indian Voice" },
];
/** Each provider's voices, its first the one a change of provider picks. */
const VOICES: Record<VoiceConfig["provider"], { value: VoiceConfig["voice"]; label: string }[]> = {
  cartesia: [
    { value: "kavita", label: "Kavita — Indian English and Hindi, female" },
    { value: "vikas", label: "Vikas — Indian English and Hindi, male" },
  ],
  deepgram: [{ value: "thalia", label: "Thalia — English, no Indian accent" }],
  local_indian: [{ value: "local", label: "This machine's Indian voice" }],
};
const NOISES: { value: VoiceConfig["noise"]; label: string }[] = [
  { value: "clean", label: "Clean" },
  { value: "cafe_20db", label: "Cafe 20 dB" },
  { value: "mumbai_traffic_12db", label: "Mumbai Traffic 12 dB" },
];

export function voiceTriggerErrors(t: VoiceTriggers): { dtmf?: string; silence_ms?: string } {
  const errors: { dtmf?: string; silence_ms?: string } = {};
  if (!/^[0-9*#A-D]*$/.test(t.dtmf)) errors.dtmf = "Use only the keypad characters 0-9, *, # and A-D.";
  else if (t.dtmf.length > 64) errors.dtmf = "Use at most 64 keys.";
  const ms = t.silence_ms;
  if (ms !== null && !(Number.isInteger(ms) && ms >= 1 && ms <= 60000)) errors.silence_ms = "Enter a whole number from 1 to 60000, or leave it empty.";
  return errors;
}

function SwitchField({ label, hint, checked, onChange }: { label: string; hint: string; checked: boolean; onChange: (v: boolean) => void }) {
  const id = useId();
  return (
    <div className="flex items-start gap-2.5">
      <Switch id={id} checked={checked} onCheckedChange={onChange} aria-describedby={`${id}-note`} className="disabled:data-[state=checked]:bg-zinc-400" />
      <div className="min-w-0 space-y-1">
        <Label htmlFor={id} className="leading-5">
          {label}
        </Label>
        <p id={`${id}-note`} className="text-[12px] leading-snug text-muted-foreground">
          {hint}
        </p>
      </div>
    </div>
  );
}

/** The voice, the triggers or both: each shows when its value is given. */
export function VoicePersonaControls({ value, onChange, triggers, onTriggersChange, disabled }: {
  value?: VoiceConfig;
  onChange?: (v: VoiceConfig) => void;
  triggers?: VoiceTriggers;
  onTriggersChange?: (t: VoiceTriggers) => void;
  disabled?: boolean;
}) {
  const paceId = useId();
  const set = (change: Partial<VoiceConfig>) => onChange!({ ...value!, ...change });
  const errors = triggers ? voiceTriggerErrors(triggers) : {};

  const typeDigits = (e: ChangeEvent<HTMLInputElement>) => {
    const el = e.target;
    const { selectionStart, selectionEnd } = el;
    const dtmf = el.value.replace(/[a-z]/g, (c) => c.toUpperCase());
    el.value = dtmf;
    el.setSelectionRange(selectionStart, selectionEnd);
    onTriggersChange!({ ...triggers!, dtmf });
  };

  return (
    // a disabled fieldset disables every control inside, the shared pickers too; their faded look is undone to stay readable
    <fieldset data-testid={value ? "voice-persona-controls" : undefined} disabled={disabled} className="min-w-0 space-y-4 [&_:disabled]:opacity-100 [&_button[role=combobox]:disabled]:bg-secondary [&_input:disabled]:bg-secondary">
      {value && (
        <>
          <div className="grid gap-x-4 gap-y-3 sm:grid-cols-2">
            {/* a row each: a voice's name and accent do not fit half the dialog */}
            <div className="space-y-3 sm:col-span-2">
              <Picker label="Speech provider" hint="The service that speaks the caller's lines." value={value.provider} options={PROVIDERS} onChange={(v) => v && set({ provider: v as VoiceConfig["provider"], voice: VOICES[v as VoiceConfig["provider"]][0].value })} />
              <Picker label="Voice and accent" hint="The voice your agent hears." value={value.voice} options={VOICES[value.provider]} onChange={(v) => v && set({ voice: v as VoiceConfig["voice"] })} />
            </div>
            <div className="min-w-0 space-y-1.5">
              {/* no gap and a block around the label: the same height as a picker's label line beside it */}
              <div className="mb-0 flex items-baseline justify-between gap-2">
                <div>
                  <Label htmlFor={paceId}>Speaking pace</Label>
                </div>
                <output htmlFor={paceId} className="tnum text-[12.5px] font-medium">
                  {value.pace.toFixed(2)}×
                </output>
              </div>
              <Input
                id={paceId}
                type="range"
                min={0.7}
                max={1.3}
                step={0.05}
                value={value.pace}
                aria-valuetext={`${value.pace.toFixed(2)}×`}
                aria-describedby={`${paceId}-note`}
                onChange={(e) => set({ pace: Number(Number(e.target.value).toFixed(2)) })}
                className="border-0 bg-transparent px-0 accent-primary"
              />
              <p id={`${paceId}-note`} className="text-[12px] leading-snug text-muted-foreground">
                How fast the caller talks. 1.00× is normal.
              </p>
            </div>
            <Picker label="Background noise" hint="Mixed into the caller's audio." value={value.noise} options={NOISES} onChange={(v) => v && set({ noise: v as VoiceConfig["noise"] })} />
          </div>
          <SwitchField label="8 kHz phone line" hint="Sends the caller's audio at telephone quality." checked={value.phone_line_8khz} onChange={(phone_line_8khz) => set({ phone_line_8khz })} />
        </>
      )}
      {triggers && onTriggersChange && (
        <div data-testid="voice-triggers" className={cn("space-y-3", value && "border-t border-border pt-4")}>
          <div className="space-y-1">
            <h3 className="text-[13px] font-semibold">What the caller does in this test case</h3>
            {!value && <p className="text-[12px] leading-snug text-muted-foreground">These apply to voice runs only.</p>}
          </div>
          <SwitchField label="Caller interrupts the agent" hint="The caller starts talking while the agent is still speaking." checked={triggers.barge_in} onChange={(barge_in) => onTriggersChange({ ...triggers, barge_in })} />
          <div className="grid gap-x-4 gap-y-3 sm:grid-cols-2">
            <TextField label="Keypad digits (DTMF)" hint="Keys the caller presses: 0-9, *, # and A-D." error={errors.dtmf} value={triggers.dtmf} onChange={typeDigits} autoComplete="off" spellCheck={false} />
            <TextField
              label="Caller stays silent (ms)"
              hint="Extra silence before the caller's second turn. Skipped when the caller interrupts there."
              error={errors.silence_ms}
              type="number"
              min={1}
              max={60000}
              step={1}
              value={triggers.silence_ms === null || Number.isNaN(triggers.silence_ms) ? "" : triggers.silence_ms}
              // half-typed text such as "1e" reads as empty: keep it an error, not "no silence"
              onChange={(e) => onTriggersChange({ ...triggers, silence_ms: e.target.validity.badInput ? NaN : e.target.value === "" ? null : Number(e.target.value) })}
            />
          </div>
        </div>
      )}
    </fieldset>
  );
}
