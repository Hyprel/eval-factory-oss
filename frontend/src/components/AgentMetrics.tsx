// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Library, Plus } from "lucide-react";
import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { api, get } from "../lib/api";
import { useCanEdit } from "../lib/auth";
import type { AgentMetricList, AgentMetricRow } from "../lib/types";
import { refreshVerdicts } from "../lib/verdicts";
import { AdminToggle } from "./Access";
import { Card, ErrorNote, LinkButton } from "./ui";

/** Which metrics score one agent's conversations: its own, plus the project-wide ones it has not switched off. */
export function AgentMetrics({ agentId }: { agentId: number }) {
  const qc = useQueryClient();
  const canEdit = useCanEdit();
  const key = ["agents", agentId, "metrics"];
  const list = useQuery({ queryKey: key, queryFn: () => get<AgentMetricList>(`/agents/${agentId}/metrics`) });
  const flip = useMutation({
    mutationFn: (v: { id: number; on: boolean }) => api<AgentMetricList>(`/agents/${agentId}/metrics/${v.id}`, { method: "PUT", body: { on: v.on } }),
    onSuccess: (data) => {
      qc.setQueryData(key, data);
      refreshVerdicts(qc); // the server recomputed this agent's verdicts: pass rate, monitor, loop
    },
  });

  const scope = useMutation({
    mutationFn: (ownOnly: boolean) => api<AgentMetricList>(`/agents/${agentId}/metrics-scope`, { method: "PUT", body: { own_only: ownOnly } }),
    onSuccess: (data) => {
      qc.setQueryData(key, data);
      refreshVerdicts(qc);
    },
  });
  const ownOnly = !!list.data?.own_only;

  const rows = list.data?.metrics ?? [];
  const own = rows.filter((m) => m.scope === "agent");
  const shared = rows.filter((m) => m.scope === "project");
  const running = rows.filter((m) => m.on).length;

  const group = (title: string, hint: string, items: AgentMetricRow[], control?: ReactNode, collapsed = false) =>
    items.length > 0 && (
      <div data-testid="agent-metrics-group" data-group={items[0]?.scope}>
        <div className="flex items-center gap-2 border-b border-line bg-zinc-50/70 px-3.5 py-1.5">
          <span className="text-[11px] font-semibold uppercase tracking-[0.08em] text-zinc-500">{title}</span>
          <span className="min-w-0 flex-1 truncate text-[12px] text-zinc-500">{hint}</span>
          {control}
        </div>
        {!collapsed && items.map((m) => (
          <div
            key={m.id}
            className="flex items-center gap-3 border-b border-line px-3.5 py-2 last:border-0"
            data-testid="agent-metric-row"
            data-metric-id={m.id}
            data-scope={m.scope}
            data-on={m.on ? "true" : "false"}
          >
            <div className="min-w-0 flex-1">
              <Link to={`/metrics/${m.id}`} className={`block truncate text-[13px] hover:underline ${m.on ? "text-ink" : "text-zinc-400"}`}>
                {m.name}
              </Link>
              {m.off_for_project && <div className="text-[11.5px] text-zinc-500">Switched off for the whole project on the Metrics page.</div>}
            </div>
            {m.category && <span className="hidden text-[12px] text-zinc-500 md:inline">{m.category}</span>}
            <span className="chip uppercase tracking-[0.08em]">{m.type === "custom_code" ? "Code" : "LLM"}</span>
            <span className="w-12 text-[12px] text-zinc-500">{m.eval_type}</span>
            <span title={m.on ? "Runs on this agent's conversations" : "Does not run on this agent's conversations"}>
              <AdminToggle
                testId="agent-metric-toggle"
                checked={m.on}
                ariaLabel={m.name}
                disabled={m.off_for_project}
                busy={flip.isPending && flip.variables?.id === m.id}
                onChange={(on) => flip.mutate({ id: m.id, on })}
              />
            </span>
          </div>
        ))}
      </div>
    );

  return (
    <Card
      title="Metrics"
      testId="agent-metrics"
      subtitle={
        rows.length > 0
          ? `${running} of ${rows.length} run on this agent's conversations.${canEdit ? " Switch one off to stop it for this agent only." : ""}`
          : canEdit ? "Choose what this agent is judged on." : undefined
      }
      actions={
        canEdit && (
          <div className="flex items-center gap-2">
            <LinkButton to={`/metrics/library?agent=${agentId}`} size="sm" icon={Library} testId="agent-metrics-library">
              Add from library
            </LinkButton>
            <LinkButton to={`/metrics/new?agent=${agentId}`} size="sm" icon={Plus} testId="agent-metrics-new">
              New metric
            </LinkButton>
          </div>
        )
      }
      pad={false}
    >
      {(flip.error || scope.error) && (
        <div className="px-3.5 pt-3">
          <ErrorNote error={flip.error ?? scope.error} />
        </div>
      )}
      {list.isLoading ? (
        <div className="px-3.5 py-4 text-[13px] text-zinc-500">Loading…</div>
      ) : rows.length === 0 ? (
        <div className="px-3.5 py-4 text-[13px] text-zinc-500">
          No metric runs on this agent yet.{canEdit && " Add ready-made ones from the library, or write a new one for this agent."}
        </div>
      ) : (
        <>
          {group("Only this agent", "Written or installed for this agent.", own)}
          {group(
            "Every agent in the project",
            ownOnly ? `${shared.length} shared metrics are not used on this agent.` : "Shared metrics. Off here means off for this agent only.",
            shared,
            <AdminToggle testId="agent-metrics-use-shared" checked={!ownOnly} busy={scope.isPending} onChange={(on) => scope.mutate(!on)} label="Use shared metrics" />,
            ownOnly,
          )}
        </>
      )}
    </Card>
  );
}
