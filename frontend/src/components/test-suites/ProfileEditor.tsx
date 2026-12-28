// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// The test profile form: the profiles tab and the case editor use the same one.
import { useQueryClient } from "@tanstack/react-query";
import { type FormEvent, useState } from "react";
import { Button } from "@/components/ui/button";
import { patch, post } from "../../lib/api";
import { useMutationOnce } from "../../lib/hooks";
import { type Profile, PROFILE_NOTE } from "../../lib/testSuites";
import { ErrorNote, Notice } from "../ui";
import { TextField } from "./fields";
import { useLeaveGuard } from "./useLeaveGuard";
import { type Row, rowsOf, rowsProblem, toVariables, VariableTable } from "./VariableTable";

/** `guard` is off inside another form that already asks before it is left. */
export function ProfileEditor({ profile, onDone, guard = true }: { profile?: Profile; onDone: (saved?: Profile) => void; guard?: boolean }) {
  const qc = useQueryClient();
  const [name, setName] = useState(profile?.name ?? "");
  const [main, setMain] = useState<Row[]>(() => rowsOf(profile?.main_agent_variables));
  const [testing, setTesting] = useState<Row[]>(() => rowsOf(profile?.testing_agent_variables));
  const [start] = useState(() => JSON.stringify([name, main, testing]));
  const dirty = JSON.stringify([name, main, testing]) !== start;
  const save = useMutationOnce({
    mutationFn: () => {
      const body = { name: name.trim(), main_agent_variables: toVariables(main), testing_agent_variables: toVariables(testing) };
      return profile ? patch<Profile>(`/test-profiles/${profile.id}`, body) : post<Profile>("/test-profiles", body);
    },
    onSuccess: async (saved) => {
      await qc.invalidateQueries({ queryKey: ["test-profiles"] });
      onDone(saved);
    },
  });
  const missing = !name.trim() ? "Give the profile a name." : rowsProblem(main) || rowsProblem(testing);
  const submit = (e: FormEvent) => {
    e.preventDefault();
    e.stopPropagation();
    if (!missing) save.mutate();
  };
  return (
    <form onSubmit={submit} data-testid="profile-editor" className="space-y-4">
      {guard && <Guard dirty={dirty && !save.isSuccess} />}
      <Notice tone="amber">{PROFILE_NOTE}</Notice>
      <TextField label="Name" value={name} onChange={(e) => setName(e.target.value)} placeholder="Test patient with a booking" />
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <VariableTable title="Main agent variables" hint="Sent to your agent with every message." rows={main} onChange={setMain} />
        <VariableTable title="Testing agent variables" hint="Facts the simulated customer knows about themself." rows={testing} onChange={setTesting} />
      </div>
      <ErrorNote error={save.error} />
      <div className="flex flex-wrap items-center gap-2">
        <Button type="submit" disabled={!!missing || save.isPending}>
          Save
        </Button>
        <Button variant="outline" onClick={() => onDone()}>
          Cancel
        </Button>
        {missing && <span className="text-[12px] text-muted-foreground">{missing}</span>}
      </div>
    </form>
  );
}

function Guard({ dirty }: { dirty: boolean }) {
  return <>{useLeaveGuard(dirty, "The changes to this test profile are not saved. If you leave now, they are lost.").dialog}</>;
}
