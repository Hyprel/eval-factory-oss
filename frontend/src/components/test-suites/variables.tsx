// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// The test profile's variables: picking the profile, and putting {{name}} where the person last typed.
import { Plus } from "lucide-react";
import { type FocusEvent, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { pretty } from "../../lib/format";
import { useProfiles, variableNames } from "../../lib/testSuites";
import { ErrorNote } from "../ui";
import { Picker } from "./fields";

type Field = HTMLInputElement | HTMLTextAreaElement;
/** Spread on a field that can hold {{name}}. */
export type Track = { onFocus: (e: FocusEvent<Field>) => void; "data-variables": true };

export function useVariableInsert() {
  const last = useRef<Field | null>(null);
  const track: Track = { onFocus: (e) => (last.current = e.currentTarget), "data-variables": true };
  /** False when no field that can hold a variable is on screen. */
  const insert = (name: string) => {
    // the field used last, or the one the step is about, or the first on screen
    const find = (mark: string) => document.querySelector<Field>(`[data-testid='case-editor'] [${mark}]`);
    const el = last.current?.isConnected ? last.current : (find("data-variables-default") ?? find("data-variables"));
    if (!el) return false;
    const at = el === last.current ? (el.selectionStart ?? el.value.length) : el.value.length;
    const end = el === last.current ? (el.selectionEnd ?? at) : at;
    const token = `{{${name}}}`;
    // the element's own setter, so React hears the change and the field's onChange stores it
    const proto = el instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
    Object.getOwnPropertyDescriptor(proto, "value")!.set!.call(el, el.value.slice(0, at) + token + el.value.slice(end));
    el.dispatchEvent(new Event("input", { bubbles: true }));
    el.focus();
    el.setSelectionRange(at + token.length, at + token.length);
    return true;
  };
  return { track, insert };
}

const useProfileOptions = () => {
  const profiles = useProfiles();
  return { profiles, options: (profiles.data ?? []).map((p) => ({ value: p.id, label: p.name })) };
};

/** The case's test profile, with the way to make one. */
export function ProfilePicker({ value, onChange, onNewProfile }: { value: number | null; onChange: (id: number | null) => void; onNewProfile?: () => void }) {
  const { profiles, options } = useProfileOptions();
  return (
    <div className="space-y-1.5">
      <div className="flex flex-wrap items-end gap-2">
        <div className="min-w-0 flex-1 basis-56">
          <Picker label="Test profile" none="No test profile" value={value} options={options} onChange={(v) => onChange(v === null ? null : Number(v))} />
        </div>
        {onNewProfile && (
          <Button variant="outline" onClick={onNewProfile}>
            <Plus aria-hidden />
            Create test profile
          </Button>
        )}
      </div>
      <p className="text-[12px] leading-snug text-muted-foreground">The test account the customer speaks as. Its variables fill {"{{name}}"} in the case.</p>
      <ErrorNote error={profiles.error} />
    </div>
  );
}

const SHOWN = 5;

/** The chosen profile's variables, as buttons: the first few here, all of them behind "View all". */
export function VariableBar({ value, onChange, onInsert }: { value: number | null; onChange: (id: number | null) => void; onInsert: (name: string) => void }) {
  const { profiles, options } = useProfileOptions();
  const [all, setAll] = useState(false);
  const picked = useRef(false);
  const chosen = profiles.data?.find((p) => p.id === value);
  const names = chosen ? variableNames(chosen) : [];
  // the same precedence as a run: a testing variable overrides a main one of the same name
  const values = { ...chosen?.main_agent_variables, ...chosen?.testing_agent_variables };
  return (
    <div className="space-y-1.5">
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="mr-0.5 text-[12px] font-medium text-muted-foreground">Available variables</span>
        <Select value={value === null ? "none" : String(value)} onValueChange={(v) => onChange(v === "none" ? null : Number(v))}>
          <SelectTrigger aria-label="Test profile" className="h-7 w-auto min-w-36 max-w-56 text-[12.5px] [&>span]:truncate">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="none">No test profile</SelectItem>
            {options.map((o) => (
              <SelectItem key={o.value} value={String(o.value)}>
                {o.label}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        {names.slice(0, SHOWN).map((n) => (
          <Button key={n} variant="outline" size="sm" data-testid="variable-chip" className="min-w-0 max-w-full font-mono text-[12px]" title={`{{${n}}}`} onClick={() => onInsert(n)}>
            <span className="truncate">{`{{${n}}}`}</span>
          </Button>
        ))}
        {names.length > SHOWN && (
          <Popover open={all} onOpenChange={setAll}>
            <PopoverTrigger asChild>
              <Button variant="ghost" size="sm">
                <Plus aria-hidden />
                View all
              </Button>
            </PopoverTrigger>
            <PopoverContent
              aria-label="All variables"
              className="max-h-72 w-80 overflow-y-auto"
              onCloseAutoFocus={(e) => {
                // after an insert the focus stays in the field that got it
                if (picked.current) e.preventDefault();
                picked.current = false;
              }}
            >
              {names.map((n) => (
                <Button
                  key={n}
                  variant="ghost"
                  className="h-auto w-full flex-col items-start gap-0.5 whitespace-normal py-1.5 text-left"
                  onClick={() => {
                    picked.current = true;
                    setAll(false);
                    onInsert(n);
                  }}
                >
                  <span className="break-all font-mono text-[12px] text-foreground">{`{{${n}}}`}</span>
                  <span className="break-all text-[12px] font-normal">{typeof values[n] === "string" ? values[n] || "(empty)" : pretty(values[n])}</span>
                </Button>
              ))}
            </PopoverContent>
          </Popover>
        )}
      </div>
      {!names.length && <p className="text-[12px] text-muted-foreground">{chosen ? "This test profile has no variables." : "Pick a test profile to insert its variables."}</p>}
      <ErrorNote error={profiles.error} />
    </div>
  );
}
