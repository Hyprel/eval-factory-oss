// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { patch, post } from "../../lib/api";
import { useAgents, useMetrics } from "../../lib/hooks";
import { useAgentScope } from "../../lib/prefs";
import type { Alert, SavedAlert } from "../../lib/types";
import { errorText } from "../../lib/api";
import { ErrorNote } from "../ui";
import { DeliveryLine } from "./Delivery";
import { WINDOWS } from "./model";
import { Preview } from "./Preview";

type Tested = { status: "sent" | "failed"; last_error: string };

function Field({ id, label, hint, error, children }: { id: string; label: string; hint?: string; error?: string; children: React.ReactNode }) {
  return (
    <div className="min-w-0 space-y-1.5">
      <Label htmlFor={id}>{label}</Label>
      {children}
      {error ? <p className="text-[12px] text-red-700">{error}</p> : hint ? <p className="text-[12px] leading-snug text-muted-foreground">{hint}</p> : null}
    </div>
  );
}

function Unit({ unit, children }: { unit: string; children: React.ReactNode }) {
  return (
    <div className="relative">
      {children}
      <span className="pointer-events-none absolute right-2.5 top-1/2 -translate-y-1/2 text-[12.5px] text-muted-foreground" aria-hidden="true">
        {unit}
      </span>
    </div>
  );
}

/** Sends one test message to the saved webhook; the answer is shown beside the button. */
function SendTest({ alert, webhook }: { alert: Alert; webhook: string }) {
  const qc = useQueryClient();
  const test = useMutation({
    mutationFn: () => post<Tested>(`/alerts/${alert.id}/test`),
    onSettled: () => qc.invalidateQueries({ queryKey: ["alerts"] }),
  });
  const why = !alert.webhook_url ? "Save a webhook first, then send a test." : webhook !== alert.webhook_url ? "Save the new address first, then send a test." : null;
  const result = test.data;
  return (
    <div className="flex flex-wrap items-center gap-2.5">
      <Button variant="outline" size="sm" data-testid="alert-test" disabled={!!why || test.isPending} onClick={() => test.mutate()}>
        {test.isPending ? "Sending…" : "Send a test"}
      </Button>
      <span data-testid="alert-test-result" role="status" className={`min-w-0 break-words text-[12.5px] ${result?.status === "failed" || test.error ? "text-red-700" : "text-muted-foreground"}`}>
        {why ?? (test.error ? errorText(test.error) : result ? (result.status === "sent" ? "Test sent." : `Not delivered: ${result.last_error}`) : "")}
      </span>
    </div>
  );
}

/** New (`alert` null) or edit. Mounted per opening, so its fields start from what is saved. `live` is the alert as the list
 * has it now, for its deliveries. */
export function AlertDialog({ alert, live, onClose }: { alert: Alert | null; live: Alert | null; onClose: () => void }) {
  const qc = useQueryClient();
  const scope = useAgentScope();
  const metrics = useMetrics();
  const agents = useAgents();
  const [metricId, setMetricId] = useState<number | null>(alert?.metric_id ?? null);
  const [agentId, setAgentId] = useState<number | null>(alert ? alert.agent_id : scope);
  const [hours, setHours] = useState(alert?.window_hours ?? 24);
  const [pct, setPct] = useState(alert ? String(Math.round(alert.threshold * 1000) / 10) : "90");
  const [min, setMin] = useState(alert ? String(alert.min_evaluations) : "20");
  const [enabled, setEnabled] = useState(alert?.enabled ?? true);
  const [webhook, setWebhook] = useState(alert?.webhook_url ?? "");
  const [typed, setTyped] = useState<string | null>(alert?.name || null); // null: the name follows the metric and agent

  const fields = JSON.stringify([metricId, agentId, hours, pct, min, enabled, webhook, typed]);
  const [opened] = useState(fields);
  // with unsaved edits, only Cancel and the close button leave the form
  const keep = (e: Event) => fields !== opened && e.preventDefault();

  const threshold = Number(pct);
  const minResults = Number(min);
  const thresholdOk = pct.trim() !== "" && threshold >= 0 && threshold <= 100;
  const minOk = Number.isInteger(minResults) && minResults >= 1 && minResults <= 100_000;
  const metric = (metrics.data ?? []).find((m) => m.id === metricId);
  const agentName = agentId === null ? "All agents" : ((agents.data ?? []).find((a) => a.id === agentId)?.name ?? `Agent ${agentId}`);
  const name = typed ?? (metric ? `${metric.name} below ${pct || "90"}% · ${agentName}` : "");
  const gradable = (metrics.data ?? []).filter((m) => ((m.pass_rule ?? "") !== "" && m.pass_rule !== "informational" && m.role !== "informational") || m.id === metricId);
  const windows = WINDOWS.some((w) => w.hours === hours) ? WINDOWS : [...WINDOWS, { hours, label: `Last ${hours} hours` }];
  const rule = metricId !== null && thresholdOk && minOk ? { metric_id: metricId, agent_id: agentId, window_hours: hours, threshold: Math.round(threshold * 10) / 1000, min_evaluations: minResults } : null;

  const save = useMutation({
    mutationFn: () => {
      const body = { ...rule, name: name.trim() || null, enabled, webhook_url: webhook.trim() };
      return alert ? patch<SavedAlert>(`/alerts/${alert.id}`, body) : post<SavedAlert>("/alerts", body);
    },
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["alerts"] });
      onClose();
    },
  });

  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent data-testid="alert-dialog" className="max-w-xl" onEscapeKeyDown={keep} onInteractOutside={keep}>
        <DialogHeader>
          <DialogTitle>{alert ? "Edit alert" : "New alert"}</DialogTitle>
          <DialogDescription>One metric, and the pass rate on real conversations you will not go below.</DialogDescription>
        </DialogHeader>
        <form
          id="alert-form"
          className="space-y-3.5"
          onSubmit={(e) => {
            e.preventDefault();
            if (rule) save.mutate();
          }}
        >
          <Field id="alert-name" label="Name">
            <Input id="alert-name" data-testid="alert-name" maxLength={200} value={name} onChange={(e) => setTyped(e.target.value)} />
          </Field>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <Field id="alert-agent" label="Agent">
              <Select value={agentId === null ? "all" : String(agentId)} onValueChange={(v) => setAgentId(v === "all" ? null : Number(v))}>
                <SelectTrigger id="alert-agent" data-testid="alert-agent">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="all">All agents</SelectItem>
                  {(agents.data ?? []).map((a) => (
                    <SelectItem key={a.id} value={String(a.id)}>
                      {a.name}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </Field>
            <Field id="alert-metric" label="Metric">
              <Select value={metricId === null ? "" : String(metricId)} onValueChange={(v) => setMetricId(Number(v))}>
                <SelectTrigger id="alert-metric" data-testid="alert-metric">
                  <SelectValue placeholder="Choose a metric" />
                </SelectTrigger>
                <SelectContent>
                  {gradable.map((m) => (
                    <SelectItem key={m.id} value={String(m.id)}>
                      {m.name}
                      {m.enabled ? "" : " (switched off)"}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </Field>
          </div>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            <Field id="alert-threshold" label="Alert below" error={pct && !thresholdOk ? "Between 0 and 100." : undefined}>
              <Unit unit="%">
                <Input id="alert-threshold" data-testid="alert-threshold" type="number" min={0} max={100} step="any" className="pr-8" aria-label="Alert below, percent" value={pct} onChange={(e) => setPct(e.target.value)} />
              </Unit>
            </Field>
            <Field id="alert-window" label="Measured over">
              <Select value={String(hours)} onValueChange={(v) => setHours(Number(v))}>
                <SelectTrigger id="alert-window" data-testid="alert-window">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {windows.map((w) => (
                    <SelectItem key={w.hours} value={String(w.hours)}>
                      {w.label}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </Field>
            <Field id="alert-min-evaluations" label="Only with at least" error={min && !minOk ? "A whole number, 1 or more." : undefined}>
              <Unit unit="results">
                <Input id="alert-min-evaluations" data-testid="alert-min-evaluations" type="number" min={1} className="pr-16" value={min} onChange={(e) => setMin(e.target.value)} />
              </Unit>
            </Field>
          </div>
          <Preview draft={rule} />
          <Field id="alert-webhook" label="Webhook URL" hint="One message when it drops, one when it is OK again. Left empty, the alert only shows here.">
            <Input id="alert-webhook" data-testid="alert-webhook" className="font-mono" maxLength={1000} value={webhook} onChange={(e) => setWebhook(e.target.value)} placeholder="https://hooks.example.com/voice-bench" />
          </Field>
          <div className="flex items-center gap-2.5">
            <Switch id="alert-enabled" data-testid="alert-enabled" checked={enabled} onCheckedChange={setEnabled} />
            <Label htmlFor="alert-enabled">On</Label>
          </div>
          {metric && !metric.enabled && <p className="text-[12.5px] text-amber-700">This metric is switched off, so the alert stays quiet until you switch the metric on.</p>}
          <ErrorNote error={save.error} />
        </form>
        {alert && (
          <section className="space-y-2.5 border-t border-border pt-3.5">
            <SendTest alert={live ?? alert} webhook={webhook.trim()} />
            <h3 className="text-[12.5px] font-medium">Last deliveries</h3>
            {(live ?? alert).deliveries.length === 0 ? (
              <p className="text-[12px] text-muted-foreground">Nothing sent yet.</p>
            ) : (
              <ul className="space-y-1.5">
                {(live ?? alert).deliveries.map((d) => (
                  <li key={d.id}>
                    <DeliveryLine alertId={alert.id} delivery={d} canEdit />
                  </li>
                ))}
              </ul>
            )}
          </section>
        )}
        <DialogFooter className="items-center">
          {metricId === null && <span className="mr-auto text-[12px] text-muted-foreground">Choose a metric to watch.</span>}
          <Button variant="outline" data-testid="alert-cancel" onClick={onClose}>
            Cancel
          </Button>
          <Button type="submit" form="alert-form" data-testid="alert-save" disabled={!rule || save.isPending}>
            {alert ? "Save alert" : "Create alert"}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
