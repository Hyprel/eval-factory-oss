// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useEffect, useRef } from "react";
import { type Profile, usePersonas } from "../../lib/testSuites";
import { ErrorNote } from "../ui";
import { type CaseForm, nameProblem } from "./caseForm";
import { Picker, TextField } from "./fields";
import { languageOptions } from "./languages";
import { ProfileEditor } from "./ProfileEditor";
import { ProfilePicker } from "./variables";

export function BasicsStep({ form, set, savedLanguage, newProfile, onNewProfile }: { form: CaseForm; savedLanguage: string; set: (c: Partial<CaseForm>) => void; newProfile: boolean; onNewProfile: (open: boolean) => void }) {
  const personas = usePersonas();
  const persona = personas.data?.find((p) => p.id === form.persona_id);
  return (
    <div className="space-y-5">
      <TextField label="Test case name" value={form.name} onChange={(e) => set({ name: e.target.value })} placeholder="For example: late cancellation fee" error={form.name.trim() ? nameProblem(form) : undefined} />
      <ErrorNote error={personas.error} />
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <Picker label="Persona" none="No persona" hint={persona?.behavior ?? "How the customer behaves."} value={form.persona_id} options={(personas.data ?? []).map((p) => ({ value: p.id, label: p.name }))} onChange={(v) => set({ persona_id: v === null ? null : Number(v) })} />
        <Picker label="Language" hint="The language the customer writes in." value={form.language} options={languageOptions(savedLanguage)} onChange={(v) => v && set({ language: v })} />
      </div>
      <ProfilePicker value={form.profile_id} onChange={(profile_id) => set({ profile_id })} onNewProfile={newProfile ? undefined : () => onNewProfile(true)} />
      {newProfile && (
        <NewProfile
          onDone={(saved) => {
            if (saved) set({ profile_id: saved.id });
            onNewProfile(false);
          }}
        />
      )}
    </div>
  );
}

function NewProfile({ onDone }: { onDone: (saved?: Profile) => void }) {
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => box.current?.querySelector("input")?.focus(), []);
  return (
    // no name of its own: it would answer to "Test profile", as the picker above does
    <div ref={box} className="space-y-3 rounded-lg border border-line p-4">
      <h3 className="text-[13px] font-semibold">New test profile</h3>
      <ProfileEditor guard={false} onDone={onDone} />
    </div>
  );
}
