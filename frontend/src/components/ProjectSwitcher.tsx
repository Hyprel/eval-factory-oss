// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Check, ChevronsUpDown, FlaskConical, Plus } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import type { components } from "../lib/api.gen";
import { get } from "../lib/api";
import { authClient, must, slugFor, useCanEdit } from "../lib/auth";
import { createDemo, isDemoOrg } from "../lib/demo";
import { useDemoOffered } from "../lib/features";
import { setAgentScope } from "../lib/prefs";
import { announceSwitch, expectProject, setActiveProject, shownProjectId } from "../lib/projectTab";
import { ViewOnlyLabel } from "./Access";
import { useAskBeforeDiscarding } from "./UnsavedDialog";
import { ErrorNote, cx } from "./ui";

export type ProjectRow = components["schemas"]["ProjectListed"];

const TILE = ["bg-[#3b5bdb]", "bg-[#0b7a5e]", "bg-[#b4530a]", "bg-[#7a3fd1]", "bg-[#b3264a]", "bg-[#3d6b8f]"];

/** Two-letter tile for a project, coloured by its id so it stays the same everywhere. */
export function ProjectTile({ id, name, size = "md" }: { id: number; name: string; size?: "sm" | "md" }) {
  const words = name.trim().split(/\s+/).filter(Boolean);
  const initials = ((words[0]?.[0] ?? "?") + (words[1]?.[0] ?? "")).toUpperCase();
  return (
    <span className={cx("flex shrink-0 items-center justify-center rounded-md font-semibold text-white", TILE[id % TILE.length], size === "sm" ? "h-6 w-6 text-[10px]" : "h-7 w-7 text-[11px]")} aria-hidden="true">
      {initials}
    </span>
  );
}

/**
 * The top-left control. A project holds everything else (agents, metrics, conversations, keys),
 * so switching it reloads every list and drops the agent picked in the old project. Projects are Better Auth
 * organizations: opening one sets it active on the session, and creating one makes the caller its admin.
 * Only admins create projects, so a viewer gets the list alone.
 * `openNew`: each new value opens the menu on the new-project form.
 */
export function ProjectSwitcher({ current, openNew = 0 }: { current?: { id: number; name: string }; openNew?: number }) {
  const qc = useQueryClient();
  const navigate = useNavigate();
  const canEdit = useCanEdit();
  const [open, setOpen] = useState(false);
  const [adding, setAdding] = useState(false);
  // switching or creating a project drops what is typed on the page: ask before anything changes on the server
  const { guarded, dialog: unsavedDialog } = useAskBeforeDiscarding();
  const [name, setName] = useState("");
  const root = useRef<HTMLDivElement>(null);
  const projects = useQuery({ queryKey: ["projects"], queryFn: () => get<ProjectRow[]>("/projects"), enabled: open, staleTime: 10_000 });

  const orgs = authClient.useListOrganizations();
  const offerDemo = useDemoOffered() && canEdit && !!orgs.data && !orgs.data.some(isDemoOrg);
  useEffect(() => {
    if (!openNew) return;
    setOpen(true);
    setAdding(true);
  }, [openNew]);

  const entered = () => {
    setOpen(false);
    setAdding(false);
    setName("");
    setAgentScope(null);
    // reset, not clear: clear() orphans the queries the open pages hold, which then never show their data
    void qc.resetQueries();
    navigate("/");
  };
  // a failure is shown in the menu, which the leave question's click closed: open it again
  const openProject = useMutation({ mutationFn: (orgId: string) => setActiveProject(orgId), onSuccess: entered, onError: () => setOpen(true) });
  const create = useMutation({
    mutationFn: async () => {
      expectProject(true); // creating a project opens it on the session; this tab chose that, so it must not warn
      try {
        return await must(authClient.organization.create({ name: name.trim(), slug: slugFor(name) }));
      } catch (err) {
        expectProject(null);
        throw err;
      }
    },
    onSuccess: (org) => {
      if (org?.id) announceSwitch(org.id);
      entered();
    },
    onError: () => setOpen(true),
  });

  useEffect(() => {
    if (!open) return;
    const away = (e: MouseEvent) => {
      if (root.current && !root.current.contains(e.target as Node)) setOpen(false);
    };
    const esc = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    window.addEventListener("mousedown", away);
    window.addEventListener("keydown", esc);
    return () => {
      window.removeEventListener("mousedown", away);
      window.removeEventListener("keydown", esc);
    };
  }, [open]);

  return (
    <div ref={root} className="relative px-2.5 pb-2.5 max-[899px]:px-0">
      {unsavedDialog}
      <button
        type="button"
        data-testid="project-switcher"
        data-project-id={current?.id}
        aria-haspopup="listbox"
        aria-expanded={open}
        title={current ? `Project: ${current.name}${canEdit ? "" : " (view only)"}` : "Project"}
        onClick={() => setOpen(!open)}
        className={cx(
          "flex w-full items-center gap-2.5 rounded-lg border border-nav-line bg-nav-well px-2 py-1.5 text-left transition-colors hover:border-nav-faint focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-nav-ring max-[899px]:mx-auto max-[899px]:w-auto max-[899px]:border-0 max-[899px]:bg-transparent max-[899px]:p-0",
          open && "border-nav-faint",
        )}
      >
        <ProjectTile id={current?.id ?? 0} name={current?.name ?? "?"} />
        <span className="min-w-0 flex-1 max-[899px]:hidden">
          <span className="flex items-center gap-1.5">
            <span className="kicker !text-[9px] !text-nav-faint">Project</span>
            {current && <ViewOnlyLabel className="!h-4 !bg-nav-hover !px-1.5 !text-[10px] !text-nav-ink-2 !ring-nav-line" />}
          </span>
          <span className="block truncate text-[13px] font-medium leading-tight text-nav-ink">{current?.name ?? "…"}</span>
        </span>
        <ChevronsUpDown className="h-3.5 w-3.5 shrink-0 text-nav-faint max-[899px]:hidden" />
      </button>
      {/* the narrow sidebar shows only the tile: the label goes under it */}
      {current && !canEdit && <span className="mt-1 block text-center text-[9.5px] font-medium leading-none text-nav-faint min-[900px]:hidden">View only</span>}

      {open && (
        <div role="listbox" data-testid="project-switcher-menu" className="pop absolute left-2.5 top-full z-40 -mt-1.5 w-[276px] overflow-hidden max-[899px]:left-1">
          <div className="kicker px-3 pb-1 pt-2.5 !text-[10.5px]">Projects</div>
          <div className="scroll-thin max-h-[46vh] overflow-y-auto px-1.5 pb-1.5">
            {(projects.data ?? (current ? [{ ...current, org_id: "", settings: null, agents: 0, conversations: 0, current: true }] : [])).map((p) => (
              <button
                key={p.id}
                type="button"
                data-testid="project-option"
                data-project-id={p.id}
                data-current={p.current ? "true" : "false"}
                role="option"
                aria-selected={p.current}
                disabled={openProject.isPending}
                onClick={() => (p.current ? setOpen(false) : guarded(() => openProject.mutateAsync(p.org_id ?? "")))}
                className={cx("flex w-full items-center gap-2.5 rounded-md px-1.5 py-1.5 text-left transition-colors hover:bg-zinc-100", p.current && "bg-zinc-50")}
              >
                <ProjectTile id={p.id} name={p.name} size="sm" />
                <span className="min-w-0 flex-1">
                  <span className="block truncate text-[13px] font-medium text-ink">{p.name}</span>
                  {projects.data && (
                    <span className="block truncate text-[11.5px] text-zinc-500">
                      {p.agents} {p.agents === 1 ? "agent" : "agents"} · {p.conversations.toLocaleString()} conversations
                    </span>
                  )}
                </span>
                {p.current && <Check className="h-3.5 w-3.5 shrink-0 text-link" />}
              </button>
            ))}
          </div>
          <div className={cx("p-1.5", canEdit ? "border-t border-line" : "empty:hidden")}>
            {!canEdit ? null : adding ? (
              <form
                className="space-y-1.5 p-1"
                onSubmit={(e) => {
                  e.preventDefault();
                  if (name.trim()) guarded(() => create.mutateAsync());
                }}
              >
                <input autoFocus data-testid="project-new-name" className="ctl !h-8 !py-0 text-[12.5px]" placeholder="Project name, e.g. a client or a product line" value={name} onChange={(e) => setName(e.target.value)} maxLength={200} />
                <ErrorNote error={create.error} />
                <div className="flex justify-end gap-1.5">
                  <button type="button" className="h-7 rounded-md px-2 text-[12px] text-zinc-600 hover:bg-zinc-100" onClick={() => setAdding(false)}>
                    Cancel
                  </button>
                  <button type="submit" data-testid="project-new-submit" disabled={!name.trim() || create.isPending} className="h-7 rounded-md bg-accent-600 px-2.5 text-[12px] font-medium text-on disabled:bg-zinc-100 disabled:text-zinc-500">
                    {create.isPending ? "Creating" : "Create project"}
                  </button>
                </div>
              </form>
            ) : (
              <button type="button" data-testid="project-new" onClick={() => setAdding(true)} className="flex h-8 w-full items-center gap-2 rounded-md px-1.5 text-[12.5px] text-zinc-600 hover:bg-zinc-100 hover:text-ink">
                <span className="flex h-6 w-6 items-center justify-center rounded-md border border-dashed border-zinc-300">
                  <Plus className="h-3 w-3" />
                </span>
                New project
              </button>
            )}
            {offerDemo && !adding && (
              <button type="button" data-testid="switcher-demo" onClick={() => guarded(() => createDemo(shownProjectId()))} className="flex h-8 w-full items-center gap-2 rounded-md px-1.5 text-[12.5px] text-zinc-600 hover:bg-zinc-100 hover:text-ink">
                <span className="flex h-6 w-6 items-center justify-center rounded-md border border-dashed border-zinc-300">
                  <FlaskConical className="h-3 w-3" />
                </span>
                Explore a demo project
              </button>
            )}
            <ErrorNote error={openProject.error} className="mt-1" />
          </div>
        </div>
      )}
    </div>
  );
}
