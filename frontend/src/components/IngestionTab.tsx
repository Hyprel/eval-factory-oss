// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// Settings → Ingestion (contract §7.6): pull sources, their Dry Run and run history. Admins only.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Fragment, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Switch } from "@/components/ui/switch";
import { ApiError, del, get, patch, post } from "../lib/api";
import { fmtDateTime } from "../lib/format";
import { ConnectData, DryRunResult, Failed, Rejections, humanize, useConnectorName, useReadNow, type Preview, type Run, type Source } from "./ConnectData";

function History({ sourceId }: { sourceId: number }) {
  const runs = useQuery({ queryKey: ["source-runs", sourceId], queryFn: () => get<Run[]>(`/sources/${sourceId}/runs`), refetchInterval: 5000 });
  if (runs.error) return <Failed error={runs.error} />;
  if (!runs.data) return <p className="text-[12.5px] text-muted-foreground">Loading…</p>;
  if (!runs.data.length) return <p className="text-[12.5px] text-muted-foreground">No runs yet.</p>;
  return (
    <div className="overflow-x-auto" data-testid="source-runs">
      <table className="tbl">
        <thead>
          <tr>
            <th>Window</th>
            <th>Status</th>
            <th>Accepted</th>
            <th>Updated</th>
            <th>Skipped</th>
            <th>Rejected</th>
            <th>Duration</th>
          </tr>
        </thead>
        <tbody>
          {runs.data.map((r) => {
            const hasDetails = Boolean(r.error || r.warnings.length || r.rejections.length);
            return (
              <Fragment key={r.id}>
                <tr data-testid="source-run-row" className={hasDetails ? "[&>td]:border-b-0" : undefined}>
                  <td>
                    {fmtDateTime(r.last_cutoff)} to {fmtDateTime(r.cutoff)}
                  </td>
                  <td>
                    <Badge variant={r.status === "done" ? "success" : "destructive"}>{humanize(r.status)}</Badge>
                  </td>
                  <td>{r.accepted}</td>
                  <td>{r.updated}</td>
                  <td>{r.skipped}</td>
                  <td>{r.rejected}</td>
                  <td>{(r.duration_ms / 1000).toFixed(1)} s</td>
                </tr>
                {hasDetails && (
                  <tr data-testid="source-run-details">
                    <td colSpan={7} className="pt-0">
                      <div className="min-w-0 space-y-1">
                        {r.error && <div className="whitespace-pre-wrap text-[12px] text-red-700 [overflow-wrap:anywhere]">{r.error}</div>}
                        {r.warnings.map((w) => (
                          <div key={w} className="whitespace-pre-wrap text-[12px] text-amber-800 [overflow-wrap:anywhere]">
                            {w}
                          </div>
                        ))}
                        <Rejections list={r.rejections} />
                      </div>
                    </td>
                  </tr>
                )}
              </Fragment>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function SourceCard({ source }: { source: Source }) {
  const qc = useQueryClient();
  const [open, setOpen] = useState(false);
  const [confirming, setConfirming] = useState(false);
  const connectorName = useConnectorName();
  const refresh = () => {
    qc.invalidateQueries({ queryKey: ["sources"] });
    qc.invalidateQueries({ queryKey: ["source-runs", source.id] });
  };
  const toggle = useMutation({ mutationFn: (enabled: boolean) => patch<Source>(`/sources/${source.id}`, { enabled }), onSuccess: refresh });
  const dry = useMutation({ mutationFn: () => post<Preview>(`/sources/${source.id}/dry-run`) });
  const run = useReadNow(source);
  const remove = useMutation({ mutationFn: () => del(`/sources/${source.id}`), onSuccess: refresh });
  const waiting = run.error instanceof ApiError && run.error.status === 409;
  const latest = source.latest_run;
  return (
    <Card className="min-w-0" data-testid="source-row" data-source-id={source.id}>
      <CardHeader>
        <CardTitle>{source.name}</CardTitle>
        <CardDescription>
          {connectorName(source.connector)}, every {source.poll_interval_minutes} minutes. Read up to {fmtDateTime(source.last_cutoff)}.{" "}
          {latest && <Badge variant={latest.status === "done" ? "success" : "destructive"}>Last run: {humanize(latest.status)}</Badge>}
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-3">
        <div className="flex flex-wrap items-center gap-2">
          <Switch aria-label={`Enable ${source.name}`} data-testid="source-enabled" checked={source.enabled} disabled={toggle.isPending} onCheckedChange={(v) => toggle.mutate(v)} />
          <span className="mr-2 text-[12.5px]">{source.enabled ? "On" : "Off"}</span>
          <Button size="sm" variant="outline" data-testid="source-dry-run" disabled={dry.isPending} onClick={() => dry.mutate()}>
            {dry.isPending ? "Running Dry Run…" : "Dry Run"}
          </Button>
          <Button size="sm" variant="outline" data-testid="source-run"
            disabled={run.reading}
            onClick={() => {
              setOpen(true);
              run.start();
            }}
          >
            {run.reading ? "Running…" : "Run now"}
          </Button>
          <Button size="sm" variant="ghost" data-testid="source-history" onClick={() => setOpen(!open)}>
            {open ? "Hide runs" : "Run history"}
          </Button>
          <Button size="sm" variant={confirming ? "destructive" : "ghost"} data-testid="source-delete" disabled={remove.isPending} onClick={() => (confirming ? remove.mutate() : setConfirming(true))} onBlur={() => setConfirming(false)}>
            {confirming ? "Delete source? Conversations stay" : "Delete"}
          </Button>
        </div>
        {run.late && <p className="text-[12.5px] text-muted-foreground">Still running. Check back in a few minutes.</p>}
        {waiting ? <p className="text-[12.5px] text-amber-800">A run is already waiting.</p> : <Failed error={run.error} />}
        <Failed error={toggle.error} />
        <Failed error={remove.error} />
        <Failed error={dry.error} />
        {dry.data && <DryRunResult preview={dry.data} />}
        {open && <History sourceId={source.id} />}
      </CardContent>
    </Card>
  );
}

export default function IngestionTab() {
  const [connecting, setConnecting] = useState(false);
  const sources = useQuery({ queryKey: ["sources"], queryFn: () => get<Source[]>("/sources") });
  return (
    <div className="grid grid-cols-1 items-start gap-4 xl:grid-cols-12" data-testid="settings-ingestion">
      <div className="min-w-0 space-y-4 xl:col-span-8">
        <Failed error={sources.error} />
        {sources.data?.length === 0 && (
          <Card>
            <CardContent className="text-[13px] text-muted-foreground">No sources yet. A source reads conversations from your database with a connector.</CardContent>
          </Card>
        )}
        {sources.data?.map((s) => <SourceCard key={s.id} source={s} />)}
      </div>
      <div className="min-w-0 xl:col-span-4">
        <Card data-testid="source-form">
          <CardHeader>
            <CardTitle>Connect data</CardTitle>
            <CardDescription>Read conversations from your database. A new source is saved off: test it, then turn it on.</CardDescription>
          </CardHeader>
          <CardContent>
            <Button data-testid="connect-data-open" onClick={() => setConnecting(true)}>
              Connect data
            </Button>
          </CardContent>
        </Card>
        <ConnectData open={connecting} onOpenChange={setConnecting} />
      </div>
    </div>
  );
}
