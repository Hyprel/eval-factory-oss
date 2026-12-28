// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router-dom";
import { errorText, patch, post } from "../lib/api";
import { useCanEdit } from "../lib/auth";
import { useAgents } from "../lib/hooks";
import type { CallDetail } from "../lib/types";
import { refreshVerdicts } from "../lib/verdicts";
import { Button, Select } from "./ui";

type Unscored = CallDetail["unscored_metrics"][number];

/** Conversations the loop placed for an agent (UAT calls, simulated checks): they stay with that agent. */
const LOOP_ENVIRONMENTS = new Set(["uat", "simulation"]);

/**
 * The conversation's agent, with a control to link it, move it to another agent or unlink it. Lives in the
 * page header's subtitle, so everything here is inline (spans, no blocks).
 *
 * Moving it re-decides which results count and the verdict follows at once. Metrics of the new agent with no result
 * yet are listed with a button to score them: nothing is scored without that click.
 */
export function CallAgentPicker({ call }: { call: CallDetail }) {
  const qc = useQueryClient();
  const agents = useAgents();
  const canEdit = useCanEdit();
  const [editing, setEditing] = useState(false);
  const [choice, setChoice] = useState<string>(call.agent_id ? String(call.agent_id) : "");
  const [unscored, setUnscored] = useState<Unscored[]>([]);
  const agent = agents.data?.find((a) => a.id === call.agent_id);
  const locked = LOOP_ENVIRONMENTS.has(call.environment ?? "");

  const afterChange = (c: CallDetail) => {
    qc.setQueryData(["calls", call.id], c);
    refreshVerdicts(qc); // the verdict moved between agents: lists, stats, loop, overview
    for (const key of [["sme"], ["memories"], ["traces"]]) qc.invalidateQueries({ queryKey: key }); // notes and traces follow the agent
  };
  const save = useMutation({
    mutationFn: (agentId: number | null) => patch<CallDetail>(`/calls/${call.id}`, { agent_id: agentId }),
    onSuccess: (c) => {
      afterChange(c);
      setUnscored(c.unscored_metrics ?? []);
      setEditing(false);
    },
  });
  const score = useMutation({
    mutationFn: (ids: number[]) => post<CallDetail>(`/calls/${call.id}/evaluate`, { metric_ids: ids }),
    onSuccess: (c) => {
      afterChange(c);
      setUnscored([]);
    },
  });

  const current = call.agent_id ? (
    <Link to={`/agents/${call.agent_id}`} data-testid="call-agent" data-agent-id={call.agent_id} className="text-link hover:underline">
      {agent?.name ?? `Agent ${call.agent_id}`}
    </Link>
  ) : (
    <span data-testid="call-agent" data-agent-id="">
      Not linked to an agent
    </span>
  );

  if (!canEdit) return current;
  if (editing) {
    return (
      <span className="inline-flex flex-wrap items-center gap-1.5 align-middle">
        <Select data-testid="call-agent-select" className="!h-7 !w-auto !py-0 !text-[12.5px]" aria-label="Agent" value={choice} onChange={(e) => setChoice(e.target.value)} disabled={save.isPending}>
          <option value="">No agent</option>
          {(agents.data ?? []).map((a) => (
            <option key={a.id} value={a.id}>
              {a.name}
            </option>
          ))}
        </Select>
        <Button size="sm" variant="primary" data-testid="call-agent-save" busy={save.isPending} onClick={() => save.mutate(choice ? Number(choice) : null)}>
          Save
        </Button>
        <Button size="sm" variant="ghost" data-testid="call-agent-cancel" disabled={save.isPending} onClick={() => setEditing(false)}>
          Cancel
        </Button>
        {save.error && <InlineError error={save.error} />}
      </span>
    );
  }

  return (
    <>
      {current}
      {!locked && (
        <>
          {" "}
          <button
            type="button"
            data-testid="call-agent-change"
            className="text-[12px] text-zinc-500 underline decoration-dotted underline-offset-2 hover:text-ink"
            onClick={() => {
              setChoice(call.agent_id ? String(call.agent_id) : "");
              setEditing(true);
            }}
          >
            {call.agent_id ? "change" : "link to an agent"}
          </button>
        </>
      )}
      {unscored.length > 0 && (
        <span data-testid="call-unscored-metrics" data-count={unscored.length} className="mt-2 flex flex-wrap items-center gap-2 rounded-md border border-sky-200 bg-sky-50 px-2.5 py-1.5 text-[12.5px] text-sky-900">
          <span>
            {/* without an agent, the project-wide metrics apply */}
            {unscored.length} {call.agent_id ? "" : "project-wide "}
            {unscored.length === 1 ? "metric" : "metrics"} {call.agent_id ? "of this agent " : ""}
            {unscored.length === 1 ? "has" : "have"} no result on this conversation yet: {unscored.map((m) => m.name).join(", ")}. The verdict uses the
            results it has.
          </span>
          <Button size="xs" variant="primary" data-testid="call-unscored-score" busy={score.isPending} disabled={call.transcript.length === 0} onClick={() => score.mutate(unscored.map((m) => m.id))}>
            {score.isPending ? "Scoring" : `Score ${unscored.length === 1 ? "it" : `these ${unscored.length}`}`}
          </Button>
          <Button size="xs" variant="ghost" data-testid="call-unscored-dismiss" disabled={score.isPending} onClick={() => setUnscored([])}>
            Not now
          </Button>
          {score.error && <InlineError error={score.error} />}
        </span>
      )}
    </>
  );
}

/** ErrorNote is a block; the header subtitle is a paragraph, so errors here are inline. */
function InlineError({ error }: { error: unknown }) {
  return (
    <span role="alert" className="text-[12.5px] text-red-700">
      {errorText(error)}
    </span>
  );
}
