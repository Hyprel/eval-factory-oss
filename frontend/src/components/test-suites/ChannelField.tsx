// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// How a run reaches the agent, as both run dialogs ask it: chat, or a simulated phone call.
import { useQuery } from "@tanstack/react-query";
import { useId, useState } from "react";
import { Link } from "react-router-dom";
import { Badge } from "@/components/ui/badge";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import { ApiError, get } from "../../lib/api";
import type { components } from "../../lib/api.gen";
import { useAgent } from "../../lib/hooks";
import { chatTargetOf, type SuiteDetail, type TestCase, usePersonas, VOICE_RUN_LABEL } from "../../lib/testSuites";
import { Notice } from "../ui";
import { Choice } from "./fields";
import { DEFAULT_VOICE_CONFIG } from "./VoicePersonaControls";

type Keys = components["schemas"]["VoiceKeys"];
const KEY_NAMES: Record<keyof Keys, string> = { cartesia: "Cartesia", deepgram: "Deepgram" };
/** What each provider's calls need: Cartesia speaks, and Deepgram writes down what it hears. */
const NEEDS: Record<components["schemas"]["VoiceConfig"]["provider"], (keyof Keys)[]> = { cartesia: ["cartesia", "deepgram"], deepgram: ["deepgram"], local_indian: [] };

/** The sentence of a launch refused for speech keys, or null for any other refusal. */
export function speechKeyRefusal(error: unknown): string | null {
  const detail = error instanceof ApiError ? (error.detail as { code?: string; message?: string } | undefined) : undefined;
  return detail?.code === "missing_speech_keys" ? (detail.message ?? null) : null;
}

/** The choice, what it adds to the launch's body, and whether Run must wait. A chat run's body says nothing of it. */
export function useChannel(suite: SuiteDetail) {
  const agent = useAgent(suite.agent_id);
  const [channel, setChannel] = useState<"chat" | "voice">("chat");
  const [offline, setOffline] = useState(false);
  const noTarget = channel === "voice" && !!agent.data && !chatTargetOf(agent.data);
  const body = channel === "voice" ? { channel, ...(offline ? { offline_voice: true } : {}) } : {};
  return { channel, setChannel, offline, setOffline, noTarget, body };
}

export function ChannelField({ state, cases, personaIds = [], onChange }: { state: ReturnType<typeof useChannel>; cases: TestCase[]; personaIds?: number[]; onChange?: () => void }) {
  const id = useId();
  const { channel, offline, noTarget } = state;
  const voice = channel === "voice";
  const personas = usePersonas();
  const keys = useQuery({ queryKey: ["test-voice-keys"], queryFn: () => get<Keys>("/test-voice-keys"), enabled: voice, staleTime: 0 });
  const needed = new Set(
    // the personas chosen for the run play every case; none chosen, each case's own does
    cases.flatMap((c) => (personaIds.length ? personaIds : [c.persona_id])).flatMap((id) => {
      const persona = personas.data?.find((p) => p.id === id);
      return NEEDS[(persona?.voice_config ?? DEFAULT_VOICE_CONFIG).provider];
    }),
  );
  const missing = voice && !offline && keys.data && personas.data ? [...needed].filter((k) => !keys.data[k]).sort() : [];
  return (
    <div className="space-y-2.5">
      <Choice
        label="Channel"
        value={channel}
        options={[{ value: "chat" as const, label: "Chat" }, { value: "voice" as const, label: "Voice" }]}
        onChange={(v) => {
          state.setChannel(v);
          onChange?.();
        }}
      />
      {voice && (
        <>
          <Badge variant="outline" data-testid="voice-mode-badge">
            {VOICE_RUN_LABEL}
          </Badge>
          <div className="flex items-start gap-2">
            <Switch
              id={id}
              checked={offline}
              onCheckedChange={(on) => {
                state.setOffline(on);
                onChange?.();
              }}
            />
            <Label htmlFor={id} className="min-w-0 pt-0.5 leading-snug">
              Offline voice (no keys, marker tones instead of speech)
            </Label>
          </div>
          {missing.length > 0 && (
            <div data-testid="voice-key-note" role="status">
              <Notice tone="amber">
                {missing.length === 1 ? "Missing key" : "Missing keys"}: {missing.map((k) => KEY_NAMES[k]).join(" and ")}.{" "}
                <Link to="/settings/credentials" className="font-medium underline">
                  Add it in Settings
                </Link>
                , or turn on offline voice.
              </Notice>
            </div>
          )}
          {noTarget && (
            <div data-testid="voice-target-note" role="status">
              <Notice tone="amber">A voice run needs a chat target, and this agent has none. Add one on the agent's Setup tab.</Notice>
            </div>
          )}
        </>
      )}
    </div>
  );
}
