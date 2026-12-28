// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// Agent, Setup: where test conversations go. Saved in provider_config.chat_target; the secret is a stored key.
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { patch, post } from "../../lib/api";
import { useCanEdit } from "../../lib/auth";
import { agentKey, useMutationOnce } from "../../lib/hooks";
import { chatTargetOf, PROMPT_SIMULATION_NOTE, type ChatTargetCheck, type TargetMode, useProfiles } from "../../lib/testSuites";
import type { Agent, AgentUpdated } from "../../lib/types";
import { Facts } from "../Access";
import { ErrorNote } from "../ui";
import { AdapterCodeFields } from "./AdapterCodeFields";
import { type Draft, draftOf, MODE_NAMES, targetOf } from "./chatTargetDraft";
import { EndpointFormat } from "./EndpointFormat";
import { Choice, Picker, TextField } from "./fields";
import { JsonMapperFields } from "./JsonMapperFields";
import { SecretField, useSecrets } from "./SecretField";
import { TestTurnResult } from "./TestTurnResult";

const LIVE = "With a URL, test runs send each customer message to it as one request and read the reply. Point it at a staging bot: it receives the test profile's variables and may act on them.";
const WITHOUT = `Without a URL, test runs use prompt simulation. ${PROMPT_SIMULATION_NOTE}`;
const ABOUT = (
  <div className="space-y-1 text-[12.5px] text-muted-foreground">
    <p>{LIVE}</p>
    <p>{WITHOUT}</p>
    <p>If this bot sends its own conversations to Hyprel, switch that off in staging: those copies would count as production.</p>
  </div>
);
const FORMATS = (Object.keys(MODE_NAMES) as TargetMode[]).map((value) => ({ value, label: MODE_NAMES[value] }));

export function ChatTargetCard({ agent }: { agent: Agent }) {
  const canEdit = useCanEdit();
  const saved = chatTargetOf(agent);
  return (
    <section data-testid="chat-target-card" aria-labelledby="chat-target-title" className="card min-w-0">
      <header className="border-b border-line px-4 py-2.5">
        <h2 id="chat-target-title" className="text-[15px] font-semibold">
          Chat target
        </h2>
        <p className="text-[12.5px] text-muted-foreground">Where test suites send their customer's messages.</p>
      </header>
      <div className="space-y-3.5 p-4">
        {canEdit ? (
          <Form agent={agent} />
        ) : (
          <>
            <Facts
              items={[
                { label: "URL", value: saved ? <span className="break-all">{saved.url}</span> : "Not set" },
                ...(saved
                  ? [
                      { label: "Format", value: MODE_NAMES[saved.mode ?? "standard"] },
                      { label: "Header name", value: saved.header_name || "Authorization" },
                    ]
                  : []),
              ]}
            />
            {ABOUT}
            {(saved?.mode ?? "standard") === "standard" && <EndpointFormat sessionField={saved?.session_field} />}
          </>
        )}
      </div>
    </section>
  );
}

function Form({ agent }: { agent: Agent }) {
  const qc = useQueryClient();
  const saved = chatTargetOf(agent);
  const [draft, setDraft] = useState<Draft>(() => draftOf(saved));
  const [message, setMessage] = useState("");
  const [profileId, setProfileId] = useState<number | null>(null);
  const profiles = useProfiles();
  const secrets = useSecrets();
  const vertex = secrets.data?.some((c) => c.id === draft.credentialId && c.provider === "vertex_ai");

  const target = targetOf(draft, saved?.session_field);
  const blocked = !target && !!draft.url.trim();
  const dirty = blocked || JSON.stringify(target) !== JSON.stringify(targetOf(draftOf(saved), saved?.session_field));

  const variables = profiles.data?.find((p) => p.id === profileId)?.main_agent_variables;
  const test = useMutationOnce({
    mutationFn: () => post<ChatTargetCheck>(`/agents/${agent.id}/chat-target/test`, { ...target, message: message.trim() || "Hello", ...(variables ? { variables } : {}) }),
  });
  const save = useMutationOnce({
    mutationFn: () => patch<AgentUpdated>(`/agents/${agent.id}`, { provider_config: { ...agent.provider_config, chat_target: target } }),
    onSuccess: (a) => {
      qc.setQueryData<Agent>(agentKey(agent.id), (old) => old && { ...old, ...a });
      void qc.invalidateQueries({ queryKey: agentKey(agent.id), exact: true });
    },
  });
  // a result belongs to the form as it was sent
  const reset = () => {
    test.reset();
    save.reset();
  };
  const change = (patched: Partial<Draft>) => {
    setDraft((d) => ({ ...d, ...patched }));
    reset();
  };

  return (
    <>
      {ABOUT}
      <Choice label="Format" value={draft.mode} options={FORMATS} onChange={(mode) => change({ mode })} />
      <TextField label="URL" type="url" placeholder="https://staging.example.com/chat" hint={saved ? "Save with an empty URL to remove the target." : undefined} value={draft.url} onChange={(e) => change({ url: e.target.value })} />
      <SecretField suggested={agent.name} value={draft.credentialId} onChange={(credentialId) => change({ credentialId })} />
      <TextField
        label="Header name"
        hint={vertex ? "A Vertex AI key is sent as Authorization: Bearer with a short-lived Google access token. Leave this as Authorization." : "Authorization sends the secret as a Bearer token. Any other header gets the secret as it is."}
        value={draft.header}
        onChange={(e) => change({ header: e.target.value })}
      />
      {draft.mode === "json_mapper" && <JsonMapperFields draft={draft} onChange={change} />}
      {draft.mode === "python_adapter" && <AdapterCodeFields draft={draft} onChange={change} />}
      <div className="grid grid-cols-1 gap-3 border-t border-line pt-3.5 sm:grid-cols-2">
        <TextField
          label="Message"
          placeholder="Hello"
          hint="What the test sends."
          value={message}
          onChange={(e) => {
            setMessage(e.target.value);
            test.reset();
          }}
        />
        <Picker
          label="Test profile"
          none="No variables"
          hint="Its main agent variables go with the test."
          value={profileId}
          options={(profiles.data ?? []).map((p) => ({ value: p.id, label: p.name }))}
          onChange={(v) => {
            setProfileId(v === null ? null : Number(v));
            test.reset();
          }}
        />
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <Button variant="outline" disabled={!target || test.isPending} onClick={() => test.mutate()}>
          {draft.mode === "standard" ? "Test connection" : "Test turn"}
        </Button>
        <Button disabled={!dirty || blocked || save.isPending} onClick={() => save.mutate()}>
          Save target
        </Button>
        <span className="text-[12px] text-muted-foreground">{blocked ? "Fix the error above to test or save." : save.isSuccess && !dirty ? "Saved" : dirty ? "Unsaved changes" : ""}</span>
      </div>
      <ErrorNote error={save.error} />
      {(test.isPending || test.data || test.error) && (
        <div data-testid="chat-target-result" role="status" data-ok={test.data ? String(test.data.ok) : undefined} className="min-w-0">
          {test.isPending ? (
            <p className="text-[12.5px] text-muted-foreground">Sending a test message…</p>
          ) : test.data ? (
            <TestTurnResult
              check={test.data}
              {...(draft.mode === "json_mapper"
                ? {
                    replyPath: draft.replyPath,
                    // picked from this result, so the result stays
                    onReplyPath: (replyPath: string) => {
                      setDraft((d) => ({ ...d, replyPath }));
                      save.reset();
                    },
                  }
                : {})}
            />
          ) : (
            <ErrorNote error={test.error} />
          )}
        </div>
      )}
      {draft.mode === "standard" && <EndpointFormat sessionField={saved?.session_field} />}
    </>
  );
}
