// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { Button } from "@/components/ui/button";
import { MessagesSquare, Mic } from "lucide-react";
import type { KeyboardEvent } from "react";
import { providerLabel } from "../lib/format";
import type { Agent } from "../lib/types";
import { Field, Input, Select, Textarea } from "./ui";

const CHANNELS = [
  { value: "voice", label: "Voice", Icon: Mic },
  { value: "chat", label: "Chat", Icon: MessagesSquare },
] as const;

export const AGENT_PROVIDERS = ["vapi", "elevenlabs", "bolna", "koreai", "sarvam", "custom"] as const;

const PROVIDER_HELP: Record<string, string> = {
  vapi: "A Vapi assistant. Needs a Vapi key under Settings → Credentials.",
  elevenlabs: "An ElevenLabs Conversational AI agent. Needs an ElevenLabs key.",
  bolna: "A Bolna voice agent. Its finished calls are imported with transcript and recording, by sync or by webhook. Needs a Bolna key.",
  koreai: "A Kore.ai Agent Platform project. Its finished voice sessions are imported by sync, with the text transcript (no recording, no prompt sync). Needs a project-bound Kore.ai key.",
  sarvam: "A Sarvam Voice Agents agent. Its finished conversations are imported by sync (with transcript and recording) and, for inbound calls, by webhook. No prompt sync: Sarvam documents no endpoint that reads an agent's configuration. Needs a Sarvam workspace API key with its org and workspace ids.",
  custom: "An agent that runs in your own code. No provider key: it sends its conversations and traces here to be scored.",
  contact_center: "A queue of human reps. Their calls are uploaded or pulled from the contact center and scored for coaching.",
};

export interface AgentFormState {
  name: string;
  provider: string;
  description: string;
  assistant_id: string;
  agent_id: string;
  project_id: string;
  app_id: string;
  agent_name: string;
  channel: string;
}

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const PLAIN_ID = /^[A-Za-z0-9_-]{1,128}$/;
const ID_LABEL: Record<string, string> = { vapi: "Vapi assistant ID", elevenlabs: "ElevenLabs agent ID", bolna: "Bolna agent ID", koreai: "Kore.ai project ID", sarvam: "Sarvam agent ID" };

/** Why the platform id typed in is unusable, or "" when it is fine or empty: the server's own rules
 * (backend/app/platform_ids.py), checked as you type so Save and Create say why they are off. */
export function platformIdError(provider: string, value: string): string {
  const v = value.trim();
  const label = ID_LABEL[provider];
  if (!label || !v) return "";
  if (!PLAIN_ID.test(v)) return `The ${label} may only contain letters, digits, '-' and '_' (at most 128 characters).`;
  if (provider === "vapi" && !UUID.test(v)) return `The ${label} must be the assistant's UUID from the Vapi dashboard, like 00000000-0000-0000-0000-000000000000.`;
  return "";
}

/** The first thing wrong with the form that the server would refuse, or "". */
export function agentFormError(f: AgentFormState): string {
  return platformIdError(f.provider, platformId(f));
}

/** The platform's own id of a saved agent, with its label. */
export function platformIdOf(a: Agent): { label: string; value: string } {
  const f = agentToForm(a);
  return { label: ID_LABEL[f.provider] ?? "Platform ID", value: platformId(f) };
}

const platformId = (f: AgentFormState) => (f.provider === "vapi" ? f.assistant_id : f.provider === "koreai" ? f.project_id : f.provider === "sarvam" ? f.app_id : f.agent_id);

const str = (v: unknown) => (typeof v === "string" ? v : v === null || v === undefined ? "" : String(v));

export function agentToForm(a?: Agent | null): AgentFormState {
  const cfg = a?.provider_config ?? {};
  return {
    name: a?.name ?? "",
    provider: a?.provider ?? "vapi",
    description: a?.description ?? "",
    assistant_id: str(cfg.assistant_id),
    agent_id: str(cfg.agent_id),
    project_id: str(cfg.project_id),
    app_id: str(cfg.app_id),
    agent_name: str(cfg.agent_name),
    channel: a?.channel ?? "voice",
  };
}

/** Build the request body; keys in the existing provider_config that this form does not edit are kept. Language and
 * the git link have no input, so the body never names them: the server keeps what is stored (a new agent gets "en"). */
export function formToBody(f: AgentFormState, existing?: Agent | null) {
  const cfg: Record<string, unknown> = existing && existing.provider === f.provider ? { ...existing.provider_config } : {};
  const put = (k: string, v: string) => {
    if (v.trim()) cfg[k] = v.trim();
    else delete cfg[k];
  };
  if (f.provider === "vapi") put("assistant_id", f.assistant_id);
  if (f.provider === "elevenlabs" || f.provider === "bolna") put("agent_id", f.agent_id);
  if (f.provider === "sarvam") put("app_id", f.app_id);
  if (f.provider === "koreai") {
    put("project_id", f.project_id);
    put("agent_name", f.agent_name);
  }
  return {
    name: f.name.trim(),
    provider: f.provider,
    description: f.description,
    provider_config: cfg,
    ...(f.provider === "custom" ? { channel: f.channel } : {}),
  };
}

export function AgentFields({
  form,
  onChange,
  lockProvider,
  promptRows = 8,
}: {
  form: AgentFormState;
  onChange: (f: AgentFormState) => void;
  lockProvider?: boolean;
  promptRows?: number;
}) {
  const set = <K extends keyof AgentFormState>(k: K, v: AgentFormState[K]) => onChange({ ...form, [k]: v });
  /** The arrow keys pick the next or the previous choice and move focus to it, as a radio group does. */
  const moveChannel = (e: KeyboardEvent<HTMLDivElement>) => {
    const step = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowUp" ? -1 : 0;
    if (!step) return;
    e.preventDefault();
    const at = CHANNELS.findIndex((c) => c.value === form.channel);
    const next = CHANNELS[(at + step + CHANNELS.length) % CHANNELS.length];
    set("channel", next.value);
    e.currentTarget.querySelector<HTMLElement>(`[data-testid="agent-form-channel-${next.value}"]`)?.focus();
  };
  return (
    <div className="space-y-3.5">
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <Field label="Name" required>
          <Input data-testid="agent-form-name" value={form.name} onChange={(e) => set("name", e.target.value)} placeholder="Front desk agent" />
        </Field>
        <Field label="Platform" hint={lockProvider ? undefined : PROVIDER_HELP[form.provider]}>
          <Select data-testid="agent-form-provider" value={form.provider} onChange={(e) => set("provider", e.target.value)} disabled={lockProvider}>
            {/* a queue is made on the Contact center page, so it is only ever shown, never picked here */}
            {(form.provider === "contact_center" ? [form.provider] : AGENT_PROVIDERS).map((p) => (
              <option key={p} value={p}>
                {providerLabel(p)}
              </option>
            ))}
          </Select>
        </Field>
      </div>
      {lockProvider && <p className="-mt-2 text-[12px] leading-snug text-zinc-500">{PROVIDER_HELP[form.provider]}</p>}

      {form.provider === "vapi" && (
        <Field label="Vapi assistant ID" required hint="The assistant's UUID from the Vapi dashboard." error={platformIdError("vapi", form.assistant_id) || undefined}>
          <Input mono data-testid="agent-form-platform-id" value={form.assistant_id} onChange={(e) => set("assistant_id", e.target.value)} placeholder="00000000-0000-0000-0000-000000000000" />
        </Field>
      )}
      {form.provider === "elevenlabs" && (
        <Field label="ElevenLabs agent ID" required hint="Shown on the agent's page in ElevenLabs." error={platformIdError("elevenlabs", form.agent_id) || undefined}>
          <Input mono data-testid="agent-form-platform-id" value={form.agent_id} onChange={(e) => set("agent_id", e.target.value)} placeholder="agent_…" />
        </Field>
      )}
      {form.provider === "bolna" && (
        <Field label="Bolna agent ID" required hint="The agent's UUID from the Bolna dashboard." error={platformIdError("bolna", form.agent_id) || undefined}>
          <Input mono data-testid="agent-form-platform-id" value={form.agent_id} onChange={(e) => set("agent_id", e.target.value)} placeholder="00000000-0000-0000-0000-000000000000" />
        </Field>
      )}

      {form.provider === "sarvam" && (
        <>
          <Field label="Sarvam agent ID" required hint="The agent's id (app id): in Sarvam, open the agent's ··· menu and choose Copy agent ID." error={platformIdError("sarvam", form.app_id) || undefined}>
            <Input mono data-testid="agent-form-platform-id" value={form.app_id} onChange={(e) => set("app_id", e.target.value)} placeholder="agent id" />
          </Field>
          <p className="-mt-1 text-[12px] leading-snug text-zinc-500">Eval Factory reads this agent's conversations; it cannot read its prompt, so paste or describe it below for the judges.</p>
        </>
      )}

      {form.provider === "koreai" && (
        <>
          <Field label="Kore.ai project ID" required hint="The project the API key is bound to, as in the project's URL in Kore.ai." error={platformIdError("koreai", form.project_id) || undefined}>
            <Input mono data-testid="agent-form-platform-id" value={form.project_id} onChange={(e) => set("project_id", e.target.value)} placeholder="proj_…" />
          </Field>
          <Field label="Kore.ai agent name" hint="Optional. Only sessions where an agent with this name replied are imported; leave empty to import every voice session of the project.">
            <Input data-testid="agent-form-koreai-agent-name" value={form.agent_name} onChange={(e) => set("agent_name", e.target.value)} placeholder="Front desk" />
          </Field>
          <p className="-mt-1 text-[12px] leading-snug text-zinc-500">Conversation text is stored as Kore.ai returns it, so anything its PII policy masked stays masked.</p>
        </>
      )}

      {form.provider === "custom" && (
        <Field label="Channel" required>
          <div role="radiogroup" aria-label="Channel" data-testid="agent-form-channel" className="flex gap-2" onKeyDown={moveChannel}>
            {CHANNELS.map((c) => (
              <Button
                key={c.value}
                role="radio"
                aria-checked={form.channel === c.value}
                tabIndex={form.channel === c.value ? 0 : -1}
                data-testid={`agent-form-channel-${c.value}`}
                variant={form.channel === c.value ? "default" : "outline"}
                className="flex-1"
                onClick={() => set("channel", c.value)}
              >
                <c.Icon /> {c.label}
              </Button>
            ))}
          </div>
        </Field>
      )}

      <Field
        label={form.provider === "contact_center" ? "QA guidelines & coaching rubric" : "Prompt or description"}
        hint={form.provider === "contact_center"
          ? "What a good call sounds like on this queue. Judges read this to score each rep's call."
          : "Paste the agent's prompt, or describe what it is supposed to do. Judges read this to decide what the agent was supposed to do; it is never sent to the agent."}
      >
        <Textarea rows={promptRows} data-testid="agent-form-prompt" value={form.description} onChange={(e) => set("description", e.target.value)} placeholder={form.provider === "contact_center" ? "Greet the caller, confirm who they are, …" : "You are the phone receptionist for …"} />
      </Field>
    </div>
  );
}
