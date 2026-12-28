// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// Settings → Integrations: the GitHub token that reads an agent's code, and the Jira site an issue is filed in.
// A saved token is never sent back: the card shows its last characters and Replace asks for a new one.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { CircleAlert, CircleCheck, Loader2 } from "lucide-react";
import { type FormEvent, type ReactNode, useState } from "react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import type { components } from "../lib/api.gen";
import { del, errorText, get, post, put } from "../lib/api";

type Schemas = components["schemas"];
type Connections = Schemas["Connections"];
type Check = Schemas["ConnectionCheck"];

export const INTEGRATIONS_KEY = ["integrations"];
export const useIntegrations = (enabled = true) =>
  useQuery({ queryKey: INTEGRATIONS_KEY, queryFn: () => get<Connections>("/integrations"), enabled });

export function Problem({ error }: { error: unknown }) {
  const text = errorText(error);
  if (!text) return null;
  return (
    <Alert variant="destructive" data-testid="integration-error">
      <CircleAlert />
      <AlertDescription>{text}</AlertDescription>
    </Alert>
  );
}

function Busy({ on }: { on: boolean }) {
  return on ? <Loader2 className="animate-spin" /> : null;
}

function FieldRow({ id, label, hint, children }: { id: string; label: string; hint?: string; children: ReactNode }) {
  return (
    <div className="space-y-1.5">
      <Label htmlFor={id}>{label}</Label>
      {children}
      {hint && <p className="text-[12px] leading-snug text-muted-foreground">{hint}</p>}
    </div>
  );
}

function CheckResult({ check, passed }: { check: Check | undefined; passed?: string }) {
  if (!check) return null;
  return (
    <Alert variant={check.ok ? "default" : "destructive"} data-testid="integration-check" data-ok={check.ok ? "true" : "false"}>
      {check.ok ? <CircleCheck /> : <CircleAlert />}
      <AlertDescription>{check.ok ? (passed ?? `Connected as ${check.account}.`) : check.detail}</AlertDescription>
    </Alert>
  );
}

/** What the token can read: the names GitHub answered, with a filter once the list is long. */
function GitHubRepoAccessList({ items, truncated, note }: { items: Schemas["GitHubRepoRow"][]; truncated: boolean; note: string }) {
  const [filter, setFilter] = useState("");
  const searchable = items.length > 6;
  const wanted = searchable ? filter.trim().toLowerCase() : "";
  const shown = items.filter((r) => r.name.toLowerCase().includes(wanted));
  return (
    <div className="space-y-2" data-testid="github-accessible-repos">
      <div className="flex items-center gap-2">
        <p className="text-[12.5px] font-semibold">Repositories with read access</p>
        <Badge variant="secondary">{items.length}{truncated ? "+" : ""}</Badge>
      </div>
      {searchable && <Input type="search" aria-label="Filter repositories" placeholder="Filter repositories" value={filter} onChange={(e) => setFilter(e.target.value)} />}
      {shown.length > 0 ? (
        <ul className="scroll-thin max-h-48 divide-y divide-border overflow-y-auto rounded-md border border-border">
          {shown.map((r) => (
            <li key={r.name} className="flex items-center justify-between gap-2 px-2.5 py-1.5 text-[12.5px]">
              <span className="min-w-0 break-all">{r.name}</span>
              <Badge variant="outline">{r.private ? "Private" : "Public"}</Badge>
            </li>
          ))}
        </ul>
      ) : (
        <p className="text-[12px] text-muted-foreground">{items.length ? "No repository matches." : "No repositories."}</p>
      )}
      {truncated && <p className="text-[12px] text-muted-foreground">{note}</p>}
    </div>
  );
}

/** Disconnect asks first and says what is lost. */
function Disconnect({ name, lost, onConfirm, busy }: { name: string; lost: string; onConfirm: () => void; busy: boolean }) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <Button variant="ghost" data-testid="integration-disconnect" onClick={() => setOpen(true)}>Disconnect</Button>
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Disconnect {name}?</DialogTitle>
            <DialogDescription>{lost}</DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button variant="outline" onClick={() => setOpen(false)}>Keep it</Button>
            <Button variant="destructive" data-testid="integration-disconnect-confirm" disabled={busy} onClick={() => { onConfirm(); setOpen(false); }}>
              Disconnect {name}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </>
  );
}

function GitHubCard({ state }: { state: Connections["github"] }) {
  const qc = useQueryClient();
  const [token, setToken] = useState("");
  const [replacing, setReplacing] = useState(false);
  const stored = (data: Connections) => {
    test.reset();
    qc.setQueryData(INTEGRATIONS_KEY, data);
    qc.removeQueries({ queryKey: ["integrations", "github"] });
    setToken("");
    setReplacing(false);
  };
  // "" tests the saved token, and then the list below is read again
  const test = useMutation({
    mutationFn: (value: string) => post<Schemas["GitHubConnectionCheck"]>("/integrations/github/test", { token: value }),
    onSuccess: (_, value) => {
      if (!value) void qc.invalidateQueries({ queryKey: ["integrations", "github", "repos"] });
    },
  });
  const save = useMutation({ mutationFn: () => put<Connections>("/integrations/github", { token }), onSuccess: stored });
  const remove = useMutation({
    mutationFn: () => del("/integrations/github"),
    onSuccess: () => {
      test.reset();
      qc.removeQueries({ queryKey: ["integrations", "github"] });
      void qc.invalidateQueries({ queryKey: INTEGRATIONS_KEY });
    },
  });
  const form = !state.connected || replacing;
  const repos = useQuery({
    queryKey: ["integrations", "github", "repos"],
    queryFn: () => get<Schemas["GitHubRepoList"]>("/integrations/github/repos"),
    enabled: state.connected && !replacing,
  });
  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (token.trim()) save.mutate();
  };
  return (
    <Card data-testid="integration-github" data-connected={state.connected ? "true" : "false"}>
      <CardHeader>
        <div className="flex items-center gap-2">
          <CardTitle>GitHub</CardTitle>
          {state.connected && <Badge variant="success">Connected</Badge>}
        </div>
        <CardDescription>Lets the root-cause analysis read an agent's code. Any GitHub token with read access to your repositories works.</CardDescription>
      </CardHeader>
      <CardContent className="space-y-3">
        {form ? (
          <form className="space-y-3" onSubmit={submit}>
            <FieldRow id="github-token" label="Access token">
              <Input id="github-token" type="password" autoComplete="off" value={token} onChange={(e) => { setToken(e.target.value); test.reset(); save.reset(); }} />
            </FieldRow>
            <div className="flex flex-wrap items-center gap-2">
              <Button variant="outline" data-testid="github-test" type="button" disabled={!token.trim() || test.isPending} onClick={() => test.mutate(token)}>
                <Busy on={test.isPending} />Test connection
              </Button>
              <Button type="submit" data-testid="github-save" disabled={!token.trim() || save.isPending}>
                <Busy on={save.isPending} />Save token
              </Button>
              {replacing && <Button variant="ghost" onClick={() => { setReplacing(false); setToken(""); test.reset(); save.reset(); }}>Cancel</Button>}
              {!token.trim() && <span className="text-[12px] text-muted-foreground">Paste a token to test or save it.</span>}
            </div>
          </form>
        ) : (
          <div className="space-y-3">
            <p className="text-[13px]">
              Token <span className="font-mono" data-testid="github-hint">{state.hint}</span>
              {state.account && <> for <span className="font-medium">{state.account}</span></>}
              {state.repository && <>, repository <span className="font-medium">{state.repository}</span></>}
            </p>
            {state.detail && <p className="text-[12px] text-muted-foreground">{state.detail}</p>}
            {repos.data ? (
              <GitHubRepoAccessList items={repos.data.items} truncated={repos.data.truncated}
                note={`Only the first ${repos.data.items.length} repositories the token can see are listed.`} />
            ) : (
              repos.isLoading && <p className="flex items-center gap-2 text-[12px] text-muted-foreground"><Busy on />Loading repositories</p>
            )}
            <Problem error={repos.error} />
            <div className="flex flex-wrap gap-2">
              <Button variant="outline" data-testid="github-test-saved" disabled={test.isPending} onClick={() => test.mutate("")}>
                <Busy on={test.isPending} />Test connection
              </Button>
              <Button variant="outline" data-testid="github-replace" onClick={() => { setReplacing(true); test.reset(); }}>Replace token</Button>
              <Disconnect name="GitHub" busy={remove.isPending} lost="The saved token is deleted. Agents keep their repository setting, but their code can no longer be read." onConfirm={() => remove.mutate()} />
            </div>
          </div>
        )}
        <CheckResult check={test.data} passed={test.data?.detail} />
        {form && test.data?.ok && (
          <GitHubRepoAccessList items={test.data.repositories} truncated={test.data.truncated}
            note="Only the first page is shown. More repositories are available when you pick one on an agent." />
        )}
        <Problem error={test.error ?? save.error ?? remove.error} />
      </CardContent>
    </Card>
  );
}

const NONE = "none";

/** What a new ticket starts with. Saved with a blank token: the server keeps the stored one for the same address. */
function JiraDefaults({ state }: { state: Connections["jira"] }) {
  const qc = useQueryClient();
  const [project, setProject] = useState(state.default_project_key);
  const [issueType, setIssueType] = useState(state.default_issue_type_id);
  const [board, setBoard] = useState(state.default_board_id);
  const projects = useQuery({ queryKey: ["integrations", "jira", "projects"], queryFn: () => get<Schemas["JiraProjectList"]>("/integrations/jira/projects") });
  const base = `/integrations/jira/projects/${encodeURIComponent(project)}`;
  const types = useQuery({ queryKey: ["integrations", "jira", "types", project], queryFn: () => get<Schemas["JiraChoiceList"]>(`${base}/issue-types`), enabled: !!project });
  const boards = useQuery({ queryKey: ["integrations", "jira", "boards", project], queryFn: () => get<Schemas["JiraChoiceList"]>(`${base}/boards`), enabled: !!project });
  // a saved board that the project no longer has is shown as none, and saving clears it
  const chosenBoard = boards.data && !boards.data.items.some((b) => b.id === board) ? "" : board;
  const save = useMutation({
    mutationFn: () => put<Connections>("/integrations/jira", {
      mode: state.mode, base_url: state.base_url, email: state.email, token: "",
      default_project_key: project, default_issue_type_id: issueType, default_board_id: chosenBoard,
    }),
    onSuccess: (data) => qc.setQueryData(INTEGRATIONS_KEY, data),
  });
  const changed = project !== state.default_project_key || issueType !== state.default_issue_type_id || chosenBoard !== state.default_board_id;
  return (
    <div className="space-y-3 border-t border-border pt-3" data-testid="jira-defaults">
      <p className="text-[12.5px] font-semibold">New tickets start with</p>
      <FieldRow id="jira-default-project" label="Project">
        <Select value={project} onValueChange={(v) => { setProject(v); setIssueType(""); setBoard(""); save.reset(); }}>
          <SelectTrigger id="jira-default-project"><SelectValue placeholder={projects.isLoading ? "Loading projects" : "Choose a project"} /></SelectTrigger>
          <SelectContent>
            {projects.data?.items.map((p) => <SelectItem key={p.key} value={p.key}>{p.name} ({p.key})</SelectItem>)}
          </SelectContent>
        </Select>
      </FieldRow>
      <FieldRow id="jira-default-type" label="Issue type">
        <Select value={issueType} onValueChange={(v) => { setIssueType(v); save.reset(); }} disabled={!project}>
          <SelectTrigger id="jira-default-type"><SelectValue placeholder={project ? (types.isLoading ? "Loading issue types" : "Choose an issue type") : "Choose a project first"} /></SelectTrigger>
          <SelectContent>
            {types.data?.items.map((t) => <SelectItem key={t.id} value={t.id}>{t.name}</SelectItem>)}
          </SelectContent>
        </Select>
      </FieldRow>
      <FieldRow id="jira-default-board" label="Board (optional)">
        <Select value={project && boards.data ? chosenBoard || NONE : ""} onValueChange={(v) => { setBoard(v === NONE ? "" : v); save.reset(); }} disabled={!boards.data?.items.length}>
          <SelectTrigger id="jira-default-board"><SelectValue placeholder={project ? (boards.isLoading ? "Loading boards" : "No board") : "Choose a project first"} /></SelectTrigger>
          <SelectContent>
            <SelectItem value={NONE}>{boards.data?.items.length ? "No board" : "No boards in this project"}</SelectItem>
            {boards.data?.items.map((b) => <SelectItem key={b.id} value={b.id}>{b.name}</SelectItem>)}
          </SelectContent>
        </Select>
      </FieldRow>
      <div className="flex items-center gap-2">
        <Button variant="outline" data-testid="jira-save-defaults" disabled={!changed || boards.isLoading || save.isPending} onClick={() => save.mutate()}>
          <Busy on={save.isPending} />Save defaults
        </Button>
        {!changed && <span className="text-[12px] text-muted-foreground">Nothing changed.</span>}
      </div>
      <Problem error={projects.error ?? types.error ?? boards.error ?? save.error} />
    </div>
  );
}

type Mode = "cloud" | "datacenter";

function JiraCard({ state }: { state: Connections["jira"] }) {
  const qc = useQueryClient();
  const [replacing, setReplacing] = useState(false);
  const [mode, setMode] = useState<Mode>(state.mode === "datacenter" ? "datacenter" : "cloud");
  const [baseUrl, setBaseUrl] = useState(state.base_url);
  const [email, setEmail] = useState(state.email);
  const [token, setToken] = useState("");
  const body = () => ({ mode, base_url: baseUrl.trim(), email: mode === "cloud" ? email.trim() : "", token });
  const test = useMutation({ mutationFn: () => post<Check>("/integrations/jira/test", body()) });
  const save = useMutation({
    mutationFn: () => put<Connections>("/integrations/jira", body()),
    onSuccess: (data) => {
      qc.removeQueries({ queryKey: ["integrations", "jira"] });
      qc.setQueryData(INTEGRATIONS_KEY, data);
      setToken("");
      setReplacing(false);
    },
  });
  const remove = useMutation({
    mutationFn: () => del("/integrations/jira"),
    onSuccess: () => {
      test.reset();
      setBaseUrl("");
      setEmail("");
      qc.removeQueries({ queryKey: ["integrations", "jira"] });
      void qc.invalidateQueries({ queryKey: INTEGRATIONS_KEY });
    },
  });
  const form = !state.connected || replacing;
  const missing = !baseUrl.trim() ? "Enter your Jira address." : mode === "cloud" && !email.trim() ? "Enter your Atlassian account email." : !token.trim() ? "Paste a token to test or save it." : "";
  const edited = () => { test.reset(); save.reset(); };
  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (!missing) save.mutate();
  };
  return (
    <Card data-testid="integration-jira" data-connected={state.connected ? "true" : "false"}>
      <CardHeader>
        <div className="flex items-center gap-2">
          <CardTitle>Jira</CardTitle>
          {state.connected && <Badge variant="success">Connected</Badge>}
        </div>
        <CardDescription>Files a ticket from an issue: what fails, why, and the conversations that show it, with personal data masked as your privacy setting says.</CardDescription>
      </CardHeader>
      <CardContent className="space-y-3">
        {form ? (
          <form className="space-y-3" onSubmit={submit}>
            <FieldRow id="jira-mode" label="Jira type">
              <Select value={mode} onValueChange={(v) => { setMode(v as Mode); edited(); }}>
                <SelectTrigger id="jira-mode"><SelectValue /></SelectTrigger>
                <SelectContent>
                  <SelectItem value="cloud">Jira Cloud</SelectItem>
                  <SelectItem value="datacenter">Jira Data Center</SelectItem>
                </SelectContent>
              </Select>
            </FieldRow>
            <FieldRow id="jira-url" label="Jira address">
              <Input id="jira-url" type="url" placeholder={mode === "cloud" ? "https://your-site.atlassian.net" : "https://jira.your-company.com"} value={baseUrl} onChange={(e) => { setBaseUrl(e.target.value); edited(); }} />
            </FieldRow>
            {mode === "cloud" && (
              <FieldRow id="jira-email" label="Account email">
                <Input id="jira-email" type="email" autoComplete="off" value={email} onChange={(e) => { setEmail(e.target.value); edited(); }} />
              </FieldRow>
            )}
            <FieldRow id="jira-token" label={mode === "cloud" ? "API token" : "Personal access token"}>
              <Input id="jira-token" type="password" autoComplete="off" value={token} onChange={(e) => { setToken(e.target.value); edited(); }} />
            </FieldRow>
            <div className="flex flex-wrap items-center gap-2">
              <Button variant="outline" data-testid="jira-test" disabled={!!missing || test.isPending} onClick={() => test.mutate()}>
                <Busy on={test.isPending} />Test connection
              </Button>
              <Button type="submit" data-testid="jira-save" disabled={!!missing || save.isPending}>
                <Busy on={save.isPending} />Save connection
              </Button>
              {replacing && <Button variant="ghost" onClick={() => { setReplacing(false); setToken(""); setBaseUrl(state.base_url); setEmail(state.email); edited(); }}>Cancel</Button>}
              {missing && <span className="text-[12px] text-muted-foreground">{missing}</span>}
            </div>
          </form>
        ) : (
          <div className="space-y-3">
            <p className="break-words text-[13px]">
              <span className="font-medium">{state.base_url}</span>
              {state.account && <> as <span className="font-medium">{state.account}</span></>}
              , token <span className="font-mono" data-testid="jira-hint">{state.hint}</span>
            </p>
            <div className="flex flex-wrap gap-2">
              <Button variant="outline" data-testid="jira-replace" onClick={() => setReplacing(true)}>Replace connection</Button>
              <Disconnect name="Jira" busy={remove.isPending} lost="The saved address and token are deleted. Tickets already filed stay in Jira; new ones can only be exported as files." onConfirm={() => remove.mutate()} />
            </div>
          </div>
        )}
        <CheckResult check={test.data} />
        <Problem error={test.error ?? save.error ?? remove.error} />
        {!form && <JiraDefaults key={`${state.base_url}:${state.default_project_key}`} state={state} />}
      </CardContent>
    </Card>
  );
}

export default function IntegrationsTab() {
  const query = useIntegrations();
  if (query.isLoading) return <div className="h-40 animate-pulse rounded-xl bg-secondary" data-testid="integrations-loading" />;
  if (!query.data) {
    return (
      <div className="max-w-xl space-y-2">
        <Problem error={query.error} />
        <Button variant="outline" onClick={() => void query.refetch()}>Retry</Button>
      </div>
    );
  }
  return (
    <div className="grid grid-cols-1 items-start gap-4 lg:grid-cols-2" data-testid="settings-integrations">
      <GitHubCard state={query.data.github} />
      <JiraCard state={query.data.jira} />
    </div>
  );
}
