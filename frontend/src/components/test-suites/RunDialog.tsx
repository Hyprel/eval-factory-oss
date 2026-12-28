// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { post } from "../../lib/api";
import { plural } from "../../lib/format";
import { useAgent, useMutationOnce } from "../../lib/hooks";
import { chatTargetOf, MAX_CONVERSATIONS, MODE_LABEL, PROMPT_SIMULATION_NOTE, type Run, type SuiteDetail, usePersonas, useProfiles } from "../../lib/testSuites";
import { ErrorNote } from "../ui";
import { ChannelField, speechKeyRefusal, useChannel } from "./ChannelField";
import { Choice } from "./fields";
import { missingOf, MissingVariables } from "./MissingVariables";
import { SwitchList } from "./SwitchList";

/** The chosen ids in the order the list shows them: the run keeps that order. */
const chosen = (items: { id: number }[] | undefined, ids: number[]) => (items ?? []).filter((x) => ids.includes(x.id)).map((x) => x.id);

export function RunDialog({ suite, onClose }: { suite: SuiteDetail; onClose: () => void }) {
  const qc = useQueryClient();
  const navigate = useNavigate();
  const agent = useAgent(suite.agent_id);
  const personas = usePersonas();
  const profiles = useProfiles();
  const [picked, setPicked] = useState<number[]>(() => suite.cases.map((c) => c.id));
  // none chosen: each case's own persona or profile, which is one per case
  const [personaIds, setPersonaIds] = useState<number[]>([]);
  const [profileIds, setProfileIds] = useState<number[]>([]);
  const [repeats, setRepeats] = useState(1);
  const channel = useChannel(suite);
  const personaCount = Math.max(1, personaIds.length);
  const profileCount = Math.max(1, profileIds.length);
  const count = picked.length * personaCount * profileCount * repeats;
  const over = count > MAX_CONVERSATIONS;
  const run = useMutationOnce({
    mutationFn: () =>
      post<Run>(`/test-suites/${suite.id}/runs`, {
        ...(picked.length === suite.cases.length ? {} : { case_ids: picked }),
        ...(personaIds.length ? { persona_ids: chosen(personas.data, personaIds) } : {}),
        ...(profileIds.length ? { profile_ids: chosen(profiles.data, profileIds) } : {}),
        repeats,
        ...channel.body,
      }),
    onSuccess: (r) => {
      void qc.invalidateQueries({ queryKey: ["test-runs"] });
      void qc.invalidateQueries({ queryKey: ["test-suites"] });
      navigate(`/test-suites/runs/${r.id}`);
    },
  });
  const missing = missingOf(run.error);
  const change = <T,>(set: (v: T) => void) => (v: T) => {
    set(v);
    run.reset();
  };
  const mode = agent.data && (chatTargetOf(agent.data) ? "live_http" : "prompt_simulation");
  return (
    <Dialog open onOpenChange={(o) => !o && onClose()}>
      <DialogContent data-testid="run-dialog">
        <DialogHeader>
          <DialogTitle>Run suite</DialogTitle>
          <DialogDescription>
            {mode === "live_http"
              ? `${MODE_LABEL.live_http}: the customer talks to your agent's chat target.`
              : mode === "prompt_simulation"
                ? `${MODE_LABEL.prompt_simulation}: ${PROMPT_SIMULATION_NOTE}`
                : "The customer talks to the agent, one conversation per case, persona, test profile and repeat."}
          </DialogDescription>
        </DialogHeader>
        <SwitchList legend="Cases" items={suite.cases} picked={picked} onChange={change(setPicked)} />
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <SwitchList legend="Personas" items={personas.data} error={personas.error} picked={personaIds} onChange={change(setPersonaIds)} note={personaIds.length ? "Every case runs with each one." : "Each case's own."} />
          <SwitchList legend="Test profiles" items={profiles.data} error={profiles.error} picked={profileIds} onChange={change(setProfileIds)} note={profileIds.length ? "Every case runs with each one." : "Each case's own."} />
        </div>
        <ChannelField state={channel} cases={suite.cases.filter((c) => picked.includes(c.id))} personaIds={personaIds} onChange={() => run.reset()} />
        <Choice label="Repeats" value={repeats} options={[1, 2, 3, 4, 5].map((n) => ({ value: n, label: String(n) }))} onChange={change(setRepeats)} />
        {missing ? <MissingVariables rows={missing} /> : <ErrorNote error={speechKeyRefusal(run.error) ?? run.error} />}
        <div>
          <p data-testid="run-count" role="status" className={over ? "text-[13px] font-medium text-destructive" : "text-[13px] font-medium"}>
            {count === 0
              ? "Pick at least one case. 0 conversations will run."
              : over
                ? `${count} conversations is over the limit of ${MAX_CONVERSATIONS} for one run.`
                : `${plural(count, "conversation")} will run.`}
          </p>
          <p data-testid="run-formula" className="text-[12px] text-muted-foreground tnum">
            {[plural(picked.length, "case"), plural(personaCount, "persona"), plural(profileCount, "profile"), plural(repeats, "repeat")].join(" × ")}
          </p>
          {mode === "live_http" && (
            <p data-testid="run-pace" className="text-[12px] text-muted-foreground">
              Conversations with the same test profile run one at a time, so that they do not share your bot's session. A run stops after 3 hours.
            </p>
          )}
        </div>
        <DialogFooter>
          <Button variant="outline" onClick={onClose}>
            Cancel
          </Button>
          <Button disabled={count === 0 || over || channel.noTarget || run.isPending} onClick={() => run.mutate()}>
            Run
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
