// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// One kept notice of an alert, and "Send again" on a failed one.
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Button } from "@/components/ui/button";
import { post } from "../../lib/api";
import { fmtRelative } from "../../lib/format";
import type { Alert } from "../../lib/types";
import { ErrorNote } from "../ui";

export type Delivery = Alert["deliveries"][number];

const EVENT: Record<string, string> = { breached: "Alerting", recovered: "Recovered", cannot_measure: "Judge errors", no_data: "No data", test: "Test" };

export function DeliveryLine({ alertId, delivery: d, canEdit }: { alertId: number; delivery: Delivery; canEdit: boolean }) {
  const qc = useQueryClient();
  const retry = useMutation({
    mutationFn: () => post(`/alerts/${alertId}/deliveries/${d.id}/retry`),
    onSettled: () => qc.invalidateQueries({ queryKey: ["alerts"] }),
  });
  const failed = d.status === "failed";
  return (
    <div data-testid="alert-delivery" data-status={d.status} className="min-w-0 text-[12px] leading-snug text-muted-foreground">
      <span className={failed ? "font-medium text-red-700" : undefined}>{failed ? "Not delivered" : d.status === "retrying" ? "Trying again" : "Sent"}</span>
      {" · "}
      {EVENT[d.event] ?? d.event} · {fmtRelative(d.at)}
      {failed && canEdit && (
        <>
          {" · "}
          <Button variant="link" data-testid="alert-delivery-retry" className="h-auto p-0 text-[12px]" disabled={retry.isPending} onClick={() => retry.mutate()}>
            Send again
          </Button>
        </>
      )}
      {d.last_error && <div className="break-words">{d.last_error}</div>}
      <ErrorNote error={retry.error} className="mt-1" />
    </div>
  );
}
