// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// An issue's ticket: file it in Jira, or download it as a file while Jira is not connected. The server decides when
// there is enough to say (a root-cause analysis) and masks the text.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Download, ExternalLink, Loader2 } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import type { components } from "../lib/api.gen";
import { get, post } from "../lib/api";
import { useCanEdit } from "../lib/auth";
import type { Issue } from "../lib/types";
import { Problem, useIntegrations } from "./IntegrationsTab";

type Schemas = components["schemas"];
type View = Schemas["TicketView"];
type Jira = Schemas["JiraConnection"];

const NONE = "none";

export interface FileTicketProps {
  agentId: number;
  issue: Issue;
  /** inline in a footer bar, with no heading of its own */
  compact?: boolean;
  /** the ticket is the next step for this issue, so filing or exporting it is the primary button */
  primary?: boolean;
}

function Choose({ id, label, value, onChange, placeholder, disabled, options }: {
  id: string; label: string; value: string; onChange: (v: string) => void; placeholder: string; disabled?: boolean; options: { value: string; label: string }[];
}) {
  return (
    <div className="space-y-1.5">
      <Label htmlFor={id}>{label}</Label>
      <Select value={value} onValueChange={onChange} disabled={disabled}>
        <SelectTrigger id={id} data-testid={id}>
          <SelectValue placeholder={placeholder} />
        </SelectTrigger>
        <SelectContent>
          {options.map((o) => <SelectItem key={o.value} value={o.value}>{o.label}</SelectItem>)}
        </SelectContent>
      </Select>
    </div>
  );
}

/** Where the ticket goes and what it will say. Mounted while the dialog is open, so it starts from the saved defaults. */
function TicketForm({ url, jira, onFiled, onCancel }: { url: string; jira: Jira; onFiled: (filed: Schemas["TicketFiled"]) => void; onCancel: () => void }) {
  const [project, setProject] = useState(jira.default_project_key);
  const [issueType, setIssueType] = useState(jira.default_issue_type_id);
  const [board, setBoard] = useState(jira.default_board_id);
  const preview = useQuery({ queryKey: ["ticket-preview", url], queryFn: () => get<View>(url), gcTime: 0 });
  const projects = useQuery({ queryKey: ["integrations", "jira", "projects"], queryFn: () => get<Schemas["JiraProjectList"]>("/integrations/jira/projects") });
  const base = `/integrations/jira/projects/${encodeURIComponent(project)}`;
  const types = useQuery({ queryKey: ["integrations", "jira", "types", project], queryFn: () => get<Schemas["JiraChoiceList"]>(`${base}/issue-types`), enabled: !!project });
  const boards = useQuery({ queryKey: ["integrations", "jira", "boards", project], queryFn: () => get<Schemas["JiraChoiceList"]>(`${base}/boards`), enabled: !!project });
  // a board is sent only once the project's list shows it has it, so a saved default that is gone never is
  const chosenBoard = boards.data?.items.some((b) => b.id === board) ? board : "";
  const file = useMutation({
    mutationFn: () => post<Schemas["TicketFiled"]>(url, { project_key: project, issue_type_id: issueType, board_id: chosenBoard || null }),
    onSuccess: onFiled,
  });
  const shown = preview.data?.preview;
  // a saved default that is no longer on offer is not sent
  const missing = !projects.data?.items.some((p) => p.key === project) ? "Choose a project."
    : !types.data?.items.some((t) => t.id === issueType) ? "Choose an issue type."
    : boards.isLoading ? "Loading boards."
    : !shown ? "The preview is not ready."
    : "";
  return (
    <div className="space-y-3">
      <Choose id="ticket-project" label="Project" value={project} placeholder={projects.isLoading ? "Loading projects" : "Choose a project"}
        options={projects.data?.items.map((p) => ({ value: p.key, label: `${p.name} (${p.key})` })) ?? []}
        onChange={(v) => { setProject(v); setIssueType(""); setBoard(""); file.reset(); }} />
      <Choose id="ticket-type" label="Issue type" value={issueType} disabled={!project}
        placeholder={project ? (types.isLoading ? "Loading issue types" : "Choose an issue type") : "Choose a project first"}
        options={types.data?.items.map((t) => ({ value: t.id, label: t.name })) ?? []}
        onChange={(v) => { setIssueType(v); file.reset(); }} />
      <Choose id="ticket-board" label="Board (optional)" disabled={!project || !boards.data?.items.length}
        value={project && boards.data ? chosenBoard || NONE : ""}
        placeholder={project ? (boards.isLoading ? "Loading boards" : "No board") : "Choose a project first"}
        options={[{ value: NONE, label: boards.data?.items.length ? "No board" : "No boards in this project" },
          ...(boards.data?.items.map((b) => ({ value: b.id, label: b.name })) ?? [])]}
        onChange={(v) => { setBoard(v === NONE ? "" : v); file.reset(); }} />
      <div className="space-y-1.5">
        <p className="text-[12.5px] font-medium">What the ticket will say</p>
        {shown ? (
          <div className="rounded-lg border border-border bg-field p-3" data-testid="ticket-preview">
            <p className="break-words text-[13px] font-semibold">{shown.title}</p>
            <pre className="mt-2 max-h-52 overflow-auto whitespace-pre-wrap break-words font-mono text-[12px] leading-relaxed">{shown.description}</pre>
          </div>
        ) : (
          preview.isLoading && <div className="h-24 animate-pulse rounded-lg bg-secondary" />
        )}
      </div>
      <Problem error={preview.error ?? projects.error ?? types.error ?? boards.error ?? file.error} />
      <DialogFooter className="items-center">
        {missing && <span className="text-[12px] text-muted-foreground">{missing}</span>}
        <Button variant="outline" onClick={onCancel}>Cancel</Button>
        <Button data-testid="ticket-submit" disabled={!!missing || file.isPending} onClick={() => file.mutate()}>
          {file.isPending && <Loader2 className="animate-spin" />}
          Create ticket
        </Button>
      </DialogFooter>
    </div>
  );
}

export function FileTicket({ agentId, issue, compact, primary }: FileTicketProps) {
  const qc = useQueryClient();
  const canEdit = useCanEdit();
  const [open, setOpen] = useState(false);
  const [warning, setWarning] = useState("");
  const url = `/agents/${agentId}/issues/${issue.id}/ticket`;
  // a new analysis changes whether a ticket can be made
  const key = ["agents", agentId, "issues", issue.id, "ticket", issue.root_cause?.analysed_at ?? ""];
  const view = useQuery({ queryKey: key, queryFn: () => get<View>(url, { preview: false }) });
  const integrations = useIntegrations(canEdit && !!view.data?.connected);

  const data = view.data;
  if (!data) return <Problem error={view.error} />;
  const link = data.ticket;
  const filed = link?.key ? link : null;
  // known from the issue itself, without waiting for the server to say it
  const blocked = issue.root_cause ? data.blocked : "Run the root-cause analysis first: a ticket says why it happens.";
  if (!canEdit && !filed && blocked) return null;
  // Jira can file it: a viewer has nothing to do here until it is filed
  if (!canEdit && !filed && data.connected) return null;

  const variant = primary ? "default" : "outline";
  let body;
  if (filed) {
    body = (
      <div className="flex flex-wrap items-center gap-2">
        <Badge variant="info" asChild>
          <a href={filed.url ?? undefined} target="_blank" rel="noreferrer" data-testid="ticket-key">
            {filed.key}
            <ExternalLink />
          </a>
        </Badge>
        {filed.created_by && <span className="text-[12px] text-muted-foreground">Filed by {filed.created_by}</span>}
      </div>
    );
  } else if (data.connected) {
    body = (
      <div className="flex flex-wrap items-center gap-2">
        <Button variant={variant} size="sm" data-testid="ticket-create" disabled={!!blocked} onClick={() => setOpen(true)}>
          Create Jira ticket
        </Button>
        {blocked && <span className="text-[12px] text-muted-foreground" data-testid="ticket-blocked">{blocked}</span>}
        {link && !blocked && <span className="text-[12px] text-muted-foreground">An earlier filing did not finish. Creating again checks Jira for an existing ticket before creating one.</span>}
      </div>
    );
  } else {
    body = (
      <div className="flex flex-wrap items-center gap-2">
        {blocked ? (
          <>
            <Button variant={variant} size="sm" data-testid="ticket-export" disabled><Download />Export ticket file</Button>
            <span className="text-[12px] text-muted-foreground" data-testid="ticket-blocked">{blocked}</span>
          </>
        ) : (
          <Button variant={variant} size="sm" asChild>
            <a href={`/api/v1${url}/export`} download data-testid="ticket-export"><Download />Export ticket file</a>
          </Button>
        )}
        {canEdit && (
          <Link to="/settings/integrations" className="text-[12px] font-medium text-link hover:underline">Connect Jira to file it from here</Link>
        )}
      </div>
    );
  }

  const jira = integrations.data?.jira;
  return (
    <div className={compact ? "flex min-w-0 flex-wrap items-center gap-2" : "mt-4 border-t border-line pt-3"} data-testid="issue-ticket" data-state={link?.state ?? "none"}>
      {!compact && <h3 className="kicker mb-2">Ticket</h3>}
      {body}
      {warning && <p className={compact ? "text-[12px] text-amber-700" : "mt-2 text-[12px] text-amber-700"} data-testid="ticket-warning">{warning}</p>}
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Create Jira ticket</DialogTitle>
            <DialogDescription>Personal data is masked as this project's privacy setting says.</DialogDescription>
          </DialogHeader>
          {jira ? (
            <TicketForm
              url={url}
              jira={jira}
              onCancel={() => setOpen(false)}
              onFiled={(done) => {
                qc.setQueryData(key, { ...data, ticket: done.ticket, preview: null });
                setWarning(done.warning);
                setOpen(false);
              }}
            />
          ) : (
            <Problem error={integrations.error} />
          )}
        </DialogContent>
      </Dialog>
    </div>
  );
}
