// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// Agent → Setup: where this agent's code is, for the root-cause analysis. Nothing reaches the judge model until the
// switch is on.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Loader2 } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import type { components } from "../lib/api.gen";
import { del, get, put } from "../lib/api";
import { useCanEdit } from "../lib/auth";
import { Problem, useIntegrations } from "./IntegrationsTab";

type Schemas = components["schemas"];
type Saved = Schemas["AgentRepositoryView"];
type Source = Saved["source"];

const WHOLE = "."; // an item of the shadcn select cannot have an empty value, and no folder is called "."

interface Option {
  value: string;
  label: string;
}

/** A labelled dropdown that keeps showing the chosen value while its list is loading, or when the list was cut short. */
function Pick({ id, label, value, options, onChange, placeholder, disabled }: {
  id: string; label: string; value: string; options: Option[]; onChange: (v: string) => void; placeholder: string; disabled?: boolean;
}) {
  const shown = !value || options.some((o) => o.value === value) ? options : [{ value, label: value }, ...options];
  return (
    <div className="space-y-1.5">
      <Label htmlFor={id}>{label}</Label>
      <Select value={value} onValueChange={onChange} disabled={disabled}>
        <SelectTrigger id={id} data-testid={id}>
          <SelectValue placeholder={placeholder} />
        </SelectTrigger>
        <SelectContent>
          {shown.map((o) => <SelectItem key={o.value} value={o.value}>{o.label}</SelectItem>)}
        </SelectContent>
      </Select>
    </div>
  );
}

const settingsLink = (
  <Link to="/settings/integrations" className="font-medium text-link hover:underline" data-testid="repository-connect">
    Connect GitHub in Settings → Integrations
  </Link>
);

function RepositoryForm({ agentId, saved, github, locals }: { agentId: number; saved: Saved; github: boolean; locals: string[] }) {
  const qc = useQueryClient();
  const key = ["agents", agentId, "repository"];
  const [source, setSource] = useState<Source>(saved.configured ? saved.source : github || !locals.length ? "github" : "local");
  const [repository, setRepository] = useState(saved.repository);
  const [branch, setBranch] = useState(saved.branch);
  const [path, setPath] = useState(saved.path);
  const [sendCode, setSendCode] = useState(saved.send_code);
  const [removing, setRemoving] = useState(false);

  const hub = source === "github";
  const repos = useQuery({
    queryKey: ["integrations", "github", "repos"],
    queryFn: () => get<Schemas["GitHubRepoList"]>("/integrations/github/repos"),
    enabled: hub && github,
  });
  const branches = useQuery({
    queryKey: ["integrations", "github", "branches", repository],
    queryFn: () => get<Schemas["GitHubBranchList"]>(`/integrations/github/repos/${repository.split("/").map(encodeURIComponent).join("/")}/branches`),
    enabled: hub && github && !!repository,
  });
  const folders = useQuery({
    queryKey: ["integrations", source, "folders", repository, hub ? branch : ""],
    queryFn: () =>
      hub
        ? get<Schemas["FolderList"]>(`/integrations/github/repos/${repository.split("/").map(encodeURIComponent).join("/")}/folders`, { branch })
        : get<Schemas["FolderList"]>(`/integrations/local/repos/${encodeURIComponent(repository)}/folders`),
    enabled: !!repository && (hub ? github && !!branch : locals.includes(repository)),
  });

  const save = useMutation({
    mutationFn: () => put<Saved>(`/agents/${agentId}/repository`, { source, repository, branch: hub ? branch : "", path, send_code: sendCode }),
    onSuccess: (data) => qc.setQueryData(key, data),
  });
  const remove = useMutation({
    mutationFn: () => del(`/agents/${agentId}/repository`),
    onSuccess: () => qc.invalidateQueries({ queryKey: key }),
  });

  const changed = !saved.configured || source !== saved.source || repository !== saved.repository || (hub && branch !== saved.branch) || path !== saved.path || sendCode !== saved.send_code;
  const missing = hub && !github ? "Connect GitHub first." : !repository ? "Choose a repository." : hub && !branch ? "Choose a branch." : !changed ? "Nothing changed." : "";

  return (
    <div className="space-y-3">
      <Pick
        id="repository-source"
        label="Source"
        value={source}
        placeholder="Choose a source"
        options={[{ value: "github", label: "GitHub" }, { value: "local", label: "Local" }]}
        onChange={(v) => {
          setSource(v as Source);
          // back to what is saved for its own source, empty for the other
          setRepository(v === saved.source ? saved.repository : "");
          setBranch(v === saved.source ? saved.branch : "");
          setPath(v === saved.source ? saved.path : "");
          save.reset();
        }}
      />
      {!github && <p className="text-[13px]" data-testid="repository-unconnected">{settingsLink}</p>}
      {!hub && !locals.length && (
        <p className="text-[12.5px] text-muted-foreground" data-testid="repository-no-local">
          This server has no local repository for this project. Whoever runs it sets RCA_LOCAL_REPOS_DIR and puts one there.
        </p>
      )}
      {(hub ? github : locals.length > 0) && (
        <>
          <Pick
            id="repository-name"
            label="Repository"
            value={repository}
            placeholder={repos.isLoading ? "Loading repositories" : "Choose a repository"}
            options={hub ? (repos.data?.items.map((r) => ({ value: r.name, label: r.name })) ?? []) : locals.map((n) => ({ value: n, label: n }))}
            onChange={(v) => {
              setRepository(v);
              setBranch(hub ? (repos.data?.items.find((r) => r.name === v)?.default_branch ?? "") : "");
              setPath("");
              save.reset();
            }}
          />
          {hub && repos.data?.truncated && <p className="text-[12px] text-muted-foreground">Only the first {repos.data.items.length} repositories the token can see are listed.</p>}
          {hub && (
            <Pick
              id="repository-branch"
              label="Branch"
              value={branch}
              disabled={!repository}
              placeholder={branches.isLoading ? "Loading branches" : repository ? "Choose a branch" : "Choose a repository first"}
              options={branches.data?.items.map((b) => ({ value: b.name, label: b.name })) ?? []}
              onChange={(v) => { setBranch(v); setPath(""); save.reset(); }}
            />
          )}
          <Pick
            id="repository-folder"
            label="Folder"
            value={path || WHOLE}
            disabled={!repository || (hub && !branch)}
            placeholder="Whole repository"
            options={[{ value: WHOLE, label: "Whole repository" }, ...(folders.data?.items.map((f) => ({ value: f, label: f })) ?? [])]}
            onChange={(v) => { setPath(v === WHOLE ? "" : v); save.reset(); }}
          />
          {folders.data?.truncated && <p className="text-[12px] text-muted-foreground">Not every folder is listed.</p>}
        </>
      )}
      <div className="flex items-start gap-2.5">
        <Switch id="repository-send-code" data-testid="repository-send-code" checked={sendCode} onCheckedChange={(v) => { setSendCode(v); save.reset(); }} />
        <div className="space-y-1">
          <Label htmlFor="repository-send-code">Send this code to the judge model</Label>
          <p className="text-[12px] leading-snug text-muted-foreground">Off by default. When on, the root-cause analysis sends files from this folder to your judge model.</p>
        </div>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <Button data-testid="repository-save" disabled={!!missing || save.isPending} onClick={() => save.mutate()}>
          {save.isPending && <Loader2 className="animate-spin" />}
          Save repository
        </Button>
        {saved.configured && <Button variant="ghost" data-testid="repository-remove" onClick={() => setRemoving(true)}>Remove repository</Button>}
        {missing && <span className="text-[12px] text-muted-foreground">{missing}</span>}
      </div>
      <Problem error={repos.error ?? branches.error ?? folders.error ?? save.error ?? remove.error} />
      <Dialog open={removing} onOpenChange={setRemoving}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Remove the repository?</DialogTitle>
            <DialogDescription>Root-cause analyses of this agent stop reading {saved.repository}. Earlier analyses keep what they found.</DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button variant="outline" onClick={() => setRemoving(false)}>Keep it</Button>
            <Button variant="destructive" data-testid="repository-remove-confirm" onClick={() => { remove.mutate(); setRemoving(false); }}>Remove repository</Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  );
}

/** For a viewer: what is set, without the lists only an admin may ask for. */
function RepositoryRead({ saved }: { saved: Saved }) {
  if (!saved.configured) return <p className="text-[13px] text-muted-foreground">No repository is set. An admin of this project can set one.</p>;
  return (
    <p className="break-words text-[13px]" data-testid="repository-read">
      <span className="font-medium">{saved.repository}</span>
      {saved.branch && <> on {saved.branch}</>}
      {saved.path && <>, folder {saved.path}</>}. Code {saved.send_code ? "is" : "is not"} sent to the judge model.
    </p>
  );
}

export default function AgentRepository({ agentId }: { agentId: number }) {
  const canEdit = useCanEdit();
  const saved = useQuery({ queryKey: ["agents", agentId, "repository"], queryFn: () => get<Saved>(`/agents/${agentId}/repository`) });
  const integrations = useIntegrations(canEdit);
  const locals = useQuery({
    queryKey: ["integrations", "local", "repos"],
    queryFn: () => get<Schemas["LocalRepoList"]>("/integrations/local/repos"),
    enabled: canEdit,
  });
  const error = saved.error ?? integrations.error ?? locals.error;
  const github = !!integrations.data?.github.connected;
  const ready = saved.data && (!canEdit || (integrations.data && locals.data));

  let body;
  if (!ready) {
    body = error ? (
      <div className="space-y-2">
        <Problem error={error} />
        <Button variant="outline" onClick={() => { void saved.refetch(); if (canEdit) { void integrations.refetch(); void locals.refetch(); } }}>Retry</Button>
      </div>
    ) : (
      <div className="h-24 animate-pulse rounded-lg bg-secondary" />
    );
  } else if (!canEdit) {
    body = <RepositoryRead saved={saved.data!} />;
  } else if (!github && !saved.data!.configured && !locals.data!.items.length) {
    body = <p className="text-[13px]" data-testid="repository-unconnected">{settingsLink}</p>;
  } else {
    body = <RepositoryForm key={JSON.stringify(saved.data)} agentId={agentId} saved={saved.data!} github={github} locals={locals.data!.items} />;
  }

  return (
    <Card data-testid="agent-repository" data-configured={saved.data?.configured ? "true" : "false"}>
      <CardHeader>
        <CardTitle>Repository</CardTitle>
        <CardDescription>The agent's code, so a root-cause analysis can point at the line.</CardDescription>
      </CardHeader>
      <CardContent>{body}</CardContent>
    </Card>
  );
}
