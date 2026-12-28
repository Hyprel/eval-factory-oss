// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// The stored key a chat target is sent with, and saving a new one without leaving the card.
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { get, post } from "../../lib/api";
import { useMutationOnce } from "../../lib/hooks";
import type { Credential } from "../../lib/types";
import { ErrorNote, Skeleton } from "../ui";
import { Picker, TextField } from "./fields";

export const useSecrets = () => useQuery({ queryKey: ["credentials"], queryFn: () => get<Credential[]>("/credentials"), select: (all) => all.filter((c) => c.provider === "chat_target" || c.provider === "vertex_ai") });

const labelOf = (c: Credential) => `${`${c.name ?? "default"} ${c.hint ?? ""}`.trim()}${c.provider === "vertex_ai" ? " (Vertex AI)" : ""}`;

export function SecretField({ suggested, value, onChange }: { suggested: string; value: number | null; onChange: (id: number | null) => void }) {
  const [adding, setAdding] = useState(false);
  const secrets = useSecrets();
  return (
    <div className="space-y-1.5">
      {secrets.isPending ? (
        <Skeleton className="h-8 w-full" />
      ) : (
        <Picker label="Secret" none="No secret" hint="Sent with every request." value={value} options={(secrets.data ?? []).map((c) => ({ value: c.id, label: labelOf(c) }))} onChange={(v) => onChange(v === null ? null : Number(v))} />
      )}
      <ErrorNote error={secrets.error} />
      {adding ? (
        <NewKey
          suggested={suggested}
          onDone={(id) => {
            setAdding(false);
            if (id) onChange(id);
          }}
        />
      ) : (
        <Button variant="outline" size="sm" onClick={() => setAdding(true)}>
          + New key
        </Button>
      )}
    </div>
  );
}

/** A new secret for this target, saved as a key of the project. */
function NewKey({ suggested, onDone }: { suggested: string; onDone: (id?: number) => void }) {
  const qc = useQueryClient();
  const [name, setName] = useState(suggested);
  const [secret, setSecret] = useState("");
  const add = useMutationOnce({
    mutationFn: () => post<Credential>("/credentials", { provider: "chat_target", secret, name: name.trim() || "default", meta: {}, replace: false }),
    onSuccess: async (c) => {
      await qc.invalidateQueries({ queryKey: ["credentials"] });
      onDone(c.id);
    },
  });
  return (
    <div role="group" aria-label="New key" className="space-y-3 rounded-lg border border-line p-3">
      <TextField label="Key name" hint="Saving under a name that exists replaces that key." value={name} onChange={(e) => setName(e.target.value)} />
      <TextField label="Secret value" type="password" autoComplete="new-password" value={secret} onChange={(e) => setSecret(e.target.value)} />
      <ErrorNote error={add.error} />
      <div className="flex gap-2">
        <Button size="sm" disabled={!secret.trim() || add.isPending} onClick={() => add.mutate()}>
          Save key
        </Button>
        <Button variant="ghost" size="sm" onClick={() => onDone()}>
          Cancel
        </Button>
      </div>
    </div>
  );
}
