// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useMutation, useQuery } from "@tanstack/react-query";
import { History, RotateCcw } from "lucide-react";
import { useState } from "react";
import { get, post } from "../../lib/api";
import { useCanEdit } from "../../lib/auth";
import { fmtDateTime, pretty } from "../../lib/format";
import type { Metric, MetricVersion } from "../../lib/types";
import { AdminConfirmButton } from "../Access";
import { editEffect } from "./form";
import { Button, Card, CodeBlock, EmptyState, ErrorNote, Pill, QueryState } from "../ui";

export function VersionsTab({ metric, onRestored }: { metric: Metric; onRestored?: (m: Metric) => void }) {
  const versions = useQuery({ queryKey: ["metrics", metric.id, "versions", metric.version], queryFn: () => get<MetricVersion[]>(`/metrics/${metric.id}/versions`) });
  const canEdit = useCanEdit();
  const [open, setOpen] = useState<number | null>(null);
  const [restoring, setRestoring] = useState<number | null>(null);
  const restore = useMutation({
    mutationFn: (version: number) => post<Metric>(`/metrics/${metric.id}/versions/${version}/restore`),
    onMutate: (v) => setRestoring(v),
    onSettled: () => setRestoring(null),
    onSuccess: onRestored,
  });

  return (
    <Card testId="metric-versions" title="Version history" subtitle="A new version is recorded whenever the definition changes: name, description, prompt, code, value type or labels, trigger, pass rule or judge model. A rename is a version too, so Restore brings an old name back. Switching the metric on or off, its category and “Applies to” are not versioned." pad={false}>
      <ErrorNote error={restore.error} className="m-3.5" />
      <QueryState query={versions}>
        {(list) =>
          list.length === 0 ? (
            <EmptyState icon={History} title="No versions recorded yet">
              The first change you save to this metric's definition starts its history.
            </EmptyState>
          ) : (
            <ul>
              {list.map((v) => {
                const snap = v.snapshot ?? {};
                const coded = snap.type === "custom_code" || snap.type === "extract_code";
                const body = String((coded ? snap.code : snap.prompt) ?? "");
                const { prompt: _p, code: _c, ...rest } = snap as Record<string, unknown>;
                void _p;
                void _c;
                return (
                  <li key={v.id} className="border-b border-zinc-100 last:border-b-0" data-testid="metric-version-row" data-version={v.version} data-current={v.version === metric.version ? "true" : "false"}>
                    <div className="flex items-center justify-between gap-3 px-3.5 py-2">
                      <div className="flex min-w-0 items-center gap-2.5">
                        <span className="num w-8 font-semibold text-ink">v{v.version}</span>
                        {v.version === metric.version && <Pill tone="accent" testId="metric-version-current">Current</Pill>}
                        <span className="min-w-0 truncate text-zinc-700" data-testid="metric-version-note-text">{v.note || <span className="text-zinc-400">No note</span>}</span>
                      </div>
                      <div className="flex shrink-0 items-center gap-2">
                        <span className="num text-zinc-500">{fmtDateTime(v.created_at)}</span>
                        <Button size="sm" data-testid="metric-version-view" onClick={() => setOpen(open === v.id ? null : v.id)}>
                          {open === v.id ? "Hide" : "View"}
                        </Button>
                        <AdminConfirmButton size="sm" variant="secondary" icon={RotateCcw} testId="metric-version-restore" busy={restoring === v.version} disabled={v.version === metric.version || restore.isPending} onConfirm={() => restore.mutate(v.version)} confirmLabel={`Restore v${v.version}?`} title={v.version === metric.version ? undefined : editEffect(metric, snap, "Restoring it")}>
                          Restore
                        </AdminConfirmButton>
                      </div>
                    </div>
                    {open === v.id && canEdit && v.version !== metric.version && (
                      <p className="border-t border-zinc-100 bg-zinc-50/60 px-3.5 pt-3 text-[12.5px] text-zinc-700" data-testid="metric-restore-effect">
                        {editEffect(metric, snap, "Restoring it")}
                      </p>
                    )}
                    {open === v.id && (
                      <div className="grid grid-cols-1 gap-3 border-t border-zinc-100 bg-zinc-50/60 p-3.5 lg:grid-cols-5">
                        <div className="lg:col-span-3">
                          <div className="mb-1 kicker">{coded ? "Code" : "Prompt"}</div>
                          <CodeBlock className="max-h-96 bg-panel" wrap={!coded}>
                            {body || "(empty)"}
                          </CodeBlock>
                        </div>
                        <div className="lg:col-span-2">
                          <div className="mb-1 kicker">Other settings</div>
                          <CodeBlock className="max-h-96 bg-panel">{pretty(rest)}</CodeBlock>
                        </div>
                      </div>
                    )}
                  </li>
                );
              })}
            </ul>
          )
        }
      </QueryState>
    </Card>
  );
}
