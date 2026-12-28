// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Bell, Pencil, Plus, Trash2, Webhook } from "lucide-react";
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { AdminToggle } from "../components/Access";
import { AlertDialog } from "../components/alerts/AlertDialog";
import { DeliveryLine } from "../components/alerts/Delivery";
import { reasonFor, STATE, stateOf, windowLabel } from "../components/alerts/model";
import { RateBar } from "../components/alerts/RateBar";
import { EmptyState, ErrorNote, Page, PageHeader, QueryState, TableSkeleton } from "../components/ui";
import { del, get, patch } from "../lib/api";
import { useCanEdit } from "../lib/auth";
import { useAgents, useMetrics, pollWhile } from "../lib/hooks";
import type { Alert, SavedAlert } from "../lib/types";

export { windowLabel }; // Overview says an alert's window too

/** `https://hooks.example.com/T0/x` -> `hooks.example.com`: the rest of a chat tool's address is its secret. */
function host(url: string): string {
  try {
    return new URL(url).host;
  } catch {
    return url;
  }
}

/** Two clicks: the first arms it and says what goes, the second deletes. */
function DeleteButton({ onDelete, busy }: { onDelete: () => void; busy: boolean }) {
  const [armed, setArmed] = useState(false);
  useEffect(() => {
    if (!armed) return;
    const t = setTimeout(() => setArmed(false), 6000);
    return () => clearTimeout(t);
  }, [armed]);
  return (
    <Button
      variant={armed ? "destructive" : "ghost"}
      size={armed ? "sm" : "icon"}
      data-testid="alert-row-delete"
      aria-label="Delete alert"
      title="Delete this alert and its delivery history"
      disabled={busy}
      onClick={() => (armed ? onDelete() : setArmed(true))}
    >
      {armed ? "Delete?" : <Trash2 />}
    </Button>
  );
}

export default function Alerts() {
  const qc = useQueryClient();
  const canEdit = useCanEdit();
  // the same query as the sidebar's, asked again while a notice is on its way
  const alerts = useQuery({
    queryKey: ["alerts"],
    queryFn: () => get<Alert[]>("/alerts"),
    retry: false,
    refetchInterval: (query) => pollWhile(query, (list) => list.some((a) => a.deliveries?.[0]?.status === "retrying"), 2000),
  });
  const agents = useAgents();
  const metrics = useMetrics();
  const [dialog, setDialog] = useState<{ alert: Alert | null; opened: number } | null>(null);
  const open = (alert: Alert | null) => setDialog((d) => ({ alert, opened: (d?.opened ?? 0) + 1 }));
  const agentName = new Map((agents.data ?? []).map((a) => [a.id, a.name]));

  const toggle = useMutation({
    mutationFn: (a: Alert) => patch<SavedAlert>(`/alerts/${a.id}`, { enabled: !a.enabled }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["alerts"] }),
  });
  const remove = useMutation({
    mutationFn: (id: number) => del(`/alerts/${id}`),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["alerts"] }),
  });
  const alerting = (alerts.data ?? []).filter((a) => stateOf(a) === "breached").length;

  return (
    <Page>
      <PageHeader
        kicker="Production"
        title="Alerts"
        subtitle="Each alert watches one metric on real conversations and tells you when its pass rate drops."
        badge={
          alerting > 0 ? (
            <Badge variant="destructive" data-testid="alerts-breached" data-count={alerting}>
              {alerting} alerting
            </Badge>
          ) : undefined
        }
        actions={
          canEdit && (
            <Button data-testid="alerts-new-button" onClick={() => open(null)} disabled={(metrics.data ?? []).length === 0}>
              <Plus />
              New alert
            </Button>
          )
        }
      />
      <ErrorNote error={toggle.error ?? remove.error} className="mb-3" />
      <Card data-testid="alerts-list" className="block overflow-x-auto py-0">
        <QueryState query={alerts} skeleton={<TableSkeleton rows={4} columns={5} />}>
          {(list) =>
            list.length === 0 ? (
              <EmptyState
                testId="alerts-empty"
                icon={Bell}
                title="No alerts"
                accent="yet."
                action={
                  canEdit && (
                    <Button data-testid="alerts-empty-new-button" onClick={() => open(null)}>
                      <Plus />
                      New alert
                    </Button>
                  )
                }
              >
                {canEdit
                  ? "An alert watches one metric and the pass rate you will not go below. It shows here, with a red dot in the sidebar, and can send a message to your webhook."
                  : "Alerts show up here once an admin sets one."}
              </EmptyState>
            ) : (
              <table className="tbl">
                <thead>
                  <tr>
                    <th>Alert</th>
                    <th>Agent</th>
                    <th>Status</th>
                    <th>Pass rate now</th>
                    <th>Sends to</th>
                    <th className="w-px">On</th>
                    {canEdit && <th className="w-px" aria-label="Actions" />}
                  </tr>
                </thead>
                <tbody>
                  {list.map((a) => {
                    const state = stateOf(a);
                    const title = a.name || `${a.metric_name} alert`;
                    const off = state === "disabled" || state === "metric_off";
                    const reason = state === "metric_off" ? (a.reason ?? "The metric is switched off") : off ? null : reasonFor(a.health);
                    return (
                      <tr key={a.id} data-testid="alert-row" data-alert-id={a.id} data-metric-id={a.metric_id} data-status={a.status} data-enabled={a.enabled ? "true" : "false"}>
                        <td className="max-w-[280px]">
                          {canEdit ? (
                            <Button variant="link" data-testid="alert-row-name" className="block h-auto max-w-full truncate p-0 text-left text-foreground" onClick={() => open(a)}>
                              {title}
                            </Button>
                          ) : (
                            <span data-testid="alert-row-name" className="block truncate font-medium">
                              {title}
                            </span>
                          )}
                          <div className="truncate text-[12px] text-muted-foreground">
                            <Link to={`/metrics/${a.metric_id}`} className="hover:text-link">
                              {a.metric_name || `Metric ${a.metric_id}`}
                            </Link>
                            {` · ${windowLabel(a.window_hours)}`}
                          </div>
                        </td>
                        <td className="max-w-[180px] truncate">{a.agent_id ? (agentName.get(a.agent_id) ?? `Agent ${a.agent_id}`) : "All agents"}</td>
                        <td className="min-w-[130px] max-w-[220px]">
                          <Badge variant={STATE[state].badge} data-testid="alert-status" data-status={state}>
                            {STATE[state].word}
                          </Badge>
                          {reason && (
                            <div data-testid={a.health?.state === "cannot_measure" && state !== "metric_off" ? "alert-unjudged" : "alert-reason"} className="mt-0.5 text-[12px] leading-snug text-muted-foreground">
                              {reason}
                            </div>
                          )}
                        </td>
                        <td className="w-[200px] min-w-[180px]">
                          <RateBar state={state} rate={a.current?.pass_rate} threshold={a.threshold} />
                        </td>
                        <td className="min-w-[170px] max-w-[240px]">
                          {a.webhook_url ? (
                            <>
                              <div className="flex items-center gap-1.5">
                                <Webhook className="size-3.5 shrink-0 text-muted-foreground" aria-hidden="true" />
                                <span className="truncate">{host(a.webhook_url)}</span>
                              </div>
                              {a.deliveries[0] ? <DeliveryLine alertId={a.id} delivery={a.deliveries[0]} canEdit={canEdit} /> : <div className="text-[12px] text-muted-foreground">Nothing sent yet</div>}
                            </>
                          ) : (
                            <span className="text-muted-foreground">Only shown here</span>
                          )}
                        </td>
                        <td>
                          <AdminToggle testId="alert-row-enabled" checked={a.enabled} busy={toggle.isPending && toggle.variables?.id === a.id} onChange={() => toggle.mutate(a)} ariaLabel={`${title} enabled`} />
                        </td>
                        {canEdit && (
                          <td className="whitespace-nowrap text-right">
                            <span className="inline-flex items-center gap-1">
                              <Button variant="ghost" size="icon" data-testid="alert-row-edit" aria-label="Edit alert" title="Edit alert" onClick={() => open(a)}>
                                <Pencil />
                              </Button>
                              <DeleteButton busy={remove.isPending && remove.variables === a.id} onDelete={() => remove.mutate(a.id)} />
                            </span>
                          </td>
                        )}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            )
          }
        </QueryState>
      </Card>
      {canEdit && dialog && <AlertDialog key={dialog.opened} alert={dialog.alert} live={(alerts.data ?? []).find((a) => a.id === dialog.alert?.id) ?? null} onClose={() => setDialog(null)} />}
    </Page>
  );
}
