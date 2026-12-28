// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// Run the cases named, once each, with their own persona and test profile.
import { useQueryClient } from "@tanstack/react-query";
import { useNavigate } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { post } from "../../lib/api";
import { useAgent, useMutationOnce } from "../../lib/hooks";
import { chatTargetOf, MODE_LABEL, PROMPT_SIMULATION_NOTE, type Run, type SuiteDetail, type TestCase } from "../../lib/testSuites";
import { ErrorNote } from "../ui";
import { ChannelField, speechKeyRefusal, useChannel } from "./ChannelField";
import { missingOf, MissingVariables } from "./MissingVariables";

export function RunCasesDialog({ suite, cases, onClose }: { suite: SuiteDetail; cases: TestCase[]; onClose: () => void }) {
  const qc = useQueryClient();
  const navigate = useNavigate();
  const agent = useAgent(suite.agent_id);
  const channel = useChannel(suite);
  const run = useMutationOnce({
    mutationFn: () => post<Run>(`/test-suites/${suite.id}/runs`, { case_ids: cases.map((c) => c.id), repeats: 1, ...channel.body }),
    onSuccess: (r) => {
      void qc.invalidateQueries({ queryKey: ["test-runs"] });
      void qc.invalidateQueries({ queryKey: ["test-suites"] });
      navigate(`/test-suites/runs/${r.id}`);
    },
  });
  const missing = missingOf(run.error);
  const mode = agent.data && (chatTargetOf(agent.data) ? "live_http" : "prompt_simulation");
  return (
    <Dialog open onOpenChange={(o) => !o && onClose()}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>{cases.length === 1 ? "Run test case" : `Run ${cases.length} test cases`}</DialogTitle>
          <DialogDescription>
            {mode === "live_http" ? `${MODE_LABEL.live_http}: the customer talks to your agent's chat target.` : mode === "prompt_simulation" ? `${MODE_LABEL.prompt_simulation}: ${PROMPT_SIMULATION_NOTE}` : "The customer talks to the agent, one conversation per case."}
          </DialogDescription>
        </DialogHeader>
        <ul className="max-h-48 divide-y divide-line overflow-y-auto rounded-lg border border-line text-[13px]">
          {cases.map((c) => (
            <li key={c.id} className="px-2.5 py-1.5 [overflow-wrap:anywhere]">
              {c.name}
            </li>
          ))}
        </ul>
        <ChannelField state={channel} cases={cases} onChange={() => run.reset()} />
        {missing ? <MissingVariables rows={missing} /> : <ErrorNote error={speechKeyRefusal(run.error) ?? run.error} />}
        <DialogFooter>
          <Button variant="outline" onClick={onClose}>
            Cancel
          </Button>
          <Button disabled={channel.noTarget || run.isPending} onClick={() => run.mutate()}>
            Run
          </Button>
        </DialogFooter>
        {run.isPending && (
          <p role="status" className="text-right text-[12px] text-muted-foreground">
            Starting the run…
          </p>
        )}
      </DialogContent>
    </Dialog>
  );
}
