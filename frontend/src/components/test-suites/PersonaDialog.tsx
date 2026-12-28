// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useQueryClient } from "@tanstack/react-query";
import { type FormEvent, useState } from "react";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import { patch, post } from "../../lib/api";
import { useMutationOnce } from "../../lib/hooks";
import type { Persona } from "../../lib/testSuites";
import { ErrorNote } from "../ui";
import { AreaField, TextField } from "./fields";
import { DEFAULT_VOICE_CONFIG, VoicePersonaControls } from "./VoicePersonaControls";

export function PersonaDialog({ persona, onClose }: { persona?: Persona; onClose: () => void }) {
  const qc = useQueryClient();
  const [name, setName] = useState(persona?.name ?? "");
  const [behavior, setBehavior] = useState(persona?.behavior ?? "");
  const [language, setLanguage] = useState(persona?.language ?? "en");
  const [voice, setVoice] = useState(persona?.voice_config ?? null);
  const body = { name: name.trim(), behavior, language: language.trim(), voice_config: voice };
  const save = useMutationOnce({
    mutationFn: () => (persona ? patch<Persona>(`/test-personas/${persona.id}`, body) : post<Persona>("/test-personas", body)),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["test-personas"] });
      onClose();
    },
  });
  const missing = !body.name ? "Give the persona a name." : !behavior.trim() ? "Describe how this customer behaves." : !body.language ? "Set a language." : "";
  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (!missing) save.mutate();
  };
  return (
    <Dialog open onOpenChange={(o) => !o && onClose()}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>{persona ? "Edit persona" : "New persona"}</DialogTitle>
          <DialogDescription>The simulated customer is told to behave this way.</DialogDescription>
        </DialogHeader>
        <form onSubmit={submit} className="space-y-3.5">
          <TextField label="Name" value={name} onChange={(e) => setName(e.target.value)} />
          <AreaField label="Behavior" rows={5} value={behavior} onChange={(e) => setBehavior(e.target.value)} placeholder="Answers in a few words and asks for things to be repeated." />
          <TextField label="Language" hint="A language code such as en or hi." value={language} onChange={(e) => setLanguage(e.target.value)} />
          <div className="flex items-start gap-2.5">
            <Switch id="persona-voice" checked={voice !== null} onCheckedChange={(on) => setVoice(on ? DEFAULT_VOICE_CONFIG : null)} aria-describedby="persona-voice-note" />
            <div className="min-w-0 space-y-1">
              <Label htmlFor="persona-voice" className="leading-5">
                Voice settings
              </Label>
              <p id="persona-voice-note" className="text-[12px] leading-snug text-muted-foreground">
                How this customer sounds on a voice run. Off, the default voice is used.
              </p>
            </div>
          </div>
          {voice && <VoicePersonaControls value={voice} onChange={setVoice} />}
          <ErrorNote error={save.error} />
          {missing && <p className="text-[12px] text-muted-foreground">{missing}</p>}
          <DialogFooter>
            <Button variant="outline" onClick={onClose}>
              Cancel
            </Button>
            <Button type="submit" disabled={!!missing || save.isPending}>
              Save
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
