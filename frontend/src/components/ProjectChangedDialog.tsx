// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { setAgentScope } from "../lib/prefs";
import { type TabProject, setActiveProject } from "../lib/projectTab";
import { ErrorNote } from "./ui";

/**
 * shown over the whole tab when the session's open project is no longer the one this tab shows. Everything the
 * tab would save now goes to the other project, so nothing behind the overlay can be used until the user picks.
 */
export function ProjectChangedDialog({ from, to }: { from: TabProject; to: TabProject }) {
  const qc = useQueryClient();
  const back = useMutation({
    mutationFn: () => setActiveProject(from.id),
    onSuccess: () => void qc.resetQueries(), // pages may already have refetched under the other project
  });
  const stay = () => {
    setAgentScope(null);
    window.location.assign("/"); // a fresh load of the open project: nothing of the old one stays on screen
  };
  return (
    <div className="fixed inset-0 z-[100] flex items-center justify-center bg-black/50 p-4" data-testid="project-changed-overlay">
      <div role="alertdialog" aria-modal="true" aria-labelledby="project-changed-title" aria-describedby="project-changed-body" className="pop w-full max-w-[440px] p-5">
        <h2 id="project-changed-title" className="text-[16px] font-semibold tracking-[-0.02em] text-ink">
          Your project was switched in another tab
        </h2>
        <p id="project-changed-body" className="mt-2 text-[13.5px] leading-relaxed text-zinc-600">
          This tab was showing <strong className="font-semibold text-ink">{from.name || "another project"}</strong>, but your project was switched to{" "}
          <strong className="font-semibold text-ink">{to.name || "another project"}</strong> in another tab. Changes here would go to{" "}
          <strong className="font-semibold text-ink">{to.name || "the new project"}</strong>.
        </p>
        <ErrorNote error={back.error} className="mt-2" />
        <div className="mt-4 flex flex-wrap justify-end gap-2">
          <button type="button" data-testid="project-changed-stay" disabled={back.isPending} onClick={stay} className="h-8 rounded-md border border-line px-3 text-[12.5px] font-medium text-ink hover:bg-zinc-100 disabled:text-zinc-500">
            Stay on {to.name || "the new project"}
          </button>
          <button type="button" autoFocus data-testid="project-changed-back" disabled={back.isPending} onClick={() => back.mutate()} className="h-8 rounded-md bg-accent-600 px-3 text-[12.5px] font-medium text-on disabled:bg-zinc-100 disabled:text-zinc-500">
            {back.isPending ? "Switching" : `Switch back to ${from.name || "the previous project"}`}
          </button>
        </div>
      </div>
    </div>
  );
}
