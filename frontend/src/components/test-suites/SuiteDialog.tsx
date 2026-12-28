// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useQueryClient } from "@tanstack/react-query";
import { type FormEvent, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { patch, post } from "../../lib/api";
import { useAgents, useMutationOnce } from "../../lib/hooks";
import type { Suite } from "../../lib/testSuites";
import { ErrorNote } from "../ui";
import { AreaField, Picker, TextField } from "./fields";

/** Create a suite, or edit one's name and description. */
export function SuiteDialog({ suite, onClose }: { suite?: Suite; onClose: () => void }) {
  const qc = useQueryClient();
  const navigate = useNavigate();
  const agents = useAgents();
  const [agentId, setAgentId] = useState<number | null>(suite?.agent_id ?? null);
  const [name, setName] = useState(suite?.name ?? "");
  const [description, setDescription] = useState(suite?.description ?? "");
  const save = useMutationOnce({
    mutationFn: () => (suite ? patch<Suite>(`/test-suites/${suite.id}`, { name: name.trim(), description }) : post<Suite>("/test-suites", { agent_id: agentId, name: name.trim(), description })),
    onSuccess: (saved) => {
      qc.invalidateQueries({ queryKey: ["test-suites"] });
      onClose();
      if (!suite) navigate(`/test-suites/${saved.id}`);
    },
  });
  const missing = !suite && agentId === null ? "Pick the agent to test." : !name.trim() ? "Give the suite a name." : "";
  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (!missing) save.mutate();
  };
  return (
    <Dialog open onOpenChange={(o) => !o && onClose()}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>{suite ? "Edit test suite" : "New test suite"}</DialogTitle>
          <DialogDescription>A suite tests one agent.</DialogDescription>
        </DialogHeader>
        <form onSubmit={submit} className="space-y-3.5">
          {!suite && (
            <>
              <Picker label="Agent" value={agentId} options={(agents.data ?? []).map((a) => ({ value: a.id, label: a.name }))} onChange={(v) => setAgentId(Number(v))} />
              {agents.data?.length === 0 && (
                <p className="text-[12.5px] text-muted-foreground">
                  This project has no agent yet.{" "}
                  <Link to="/agents" className="text-link underline">
                    Add an agent
                  </Link>
                </p>
              )}
              <ErrorNote error={agents.error} />
            </>
          )}
          <TextField label="Name" value={name} onChange={(e) => setName(e.target.value)} placeholder="Appointment changes" />
          <AreaField label="Description" hint="Optional. Shown in the list of suites." value={description} onChange={(e) => setDescription(e.target.value)} />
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
