// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// The line above creating or editing a case: where this is, and the two ways to write one.
import { ChevronRight, ListChecks, Sparkles } from "lucide-react";
import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { cn } from "@/lib/utils";
import type { SuiteDetail } from "../../lib/testSuites";
import { useDocumentTitle } from "../ui";

const CRUMB = "rounded-sm text-muted-foreground hover:text-ink focus-visible:outline-2 focus-visible:outline-ring";

export function CreateHeader({ suite, title, mode, actions }: { suite: SuiteDetail; title: string; mode?: "ai" | "manual"; actions?: ReactNode }) {
  useDocumentTitle(title);
  const here = `/test-suites/${suite.id}`;
  return (
    <header className="mb-4 flex min-h-9 flex-wrap items-center justify-between gap-x-4 gap-y-2">
      <nav aria-label="Breadcrumb" className="flex min-w-0 flex-wrap items-center gap-x-1.5 text-[13px]">
        <Link to="/test-suites" className={CRUMB}>
          Test suites
        </Link>
        <ChevronRight aria-hidden className="size-3.5 text-muted-foreground" />
        <Link to={here} className={cn(CRUMB, "max-w-80 truncate")} title={suite.name}>
          {suite.name}
        </Link>
        <ChevronRight aria-hidden className="size-3.5 text-muted-foreground" />
        <h1 data-testid="page-title" className="text-[17px] font-semibold text-ink">
          {title}
        </h1>
      </nav>
      <div className="flex flex-wrap items-center gap-2">
        {mode && (
          <nav aria-label="Create mode" className="flex gap-0.5 rounded-xl border border-line bg-zinc-100 p-[3px]">
            <Mode to={`${here}?view=builder`} on={mode === "ai"}>
              <Sparkles aria-hidden className="size-3.5" />
              AI Mode
            </Mode>
            <Mode to={`${here}?case=new`} on={mode === "manual"}>
              <ListChecks aria-hidden className="size-3.5" />
              Manual Mode
            </Mode>
          </nav>
        )}
        {actions}
      </div>
    </header>
  );
}

function Mode({ to, on, children }: { to: string; on: boolean; children: ReactNode }) {
  return (
    <Link
      to={to}
      aria-current={on ? "page" : undefined}
      className={cn("inline-flex h-7 items-center gap-1.5 rounded-md px-3 text-[12.5px] font-medium focus-visible:outline-2 focus-visible:outline-ring", on ? "bg-card font-semibold text-accent-600 shadow-sm" : "text-muted-foreground hover:text-ink")}
    >
      {children}
    </Link>
  );
}
