// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Check, ChevronRight, Download, Library, Search } from "lucide-react";
import { useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { Button, Card, CodeBlock, EmptyState, ErrorNote, Notice, Page, PageHeader, Pill, QueryState, Segmented, Select, cx } from "../components/ui";
import { post } from "../lib/api";
import { useCanEdit } from "../lib/auth";
import { plural } from "../lib/format";
import { useAgents, useMetricLibrary } from "../lib/hooks";
import { useAgentScope } from "../lib/prefs";
import type { LibraryInstalled, LibraryItem } from "../lib/types";
import { CATEGORY_ORDER, KindChip, VALUE_TYPE_LABEL, groupByCategory, passRuleLabel } from "./Metrics";

const NEEDS: Record<string, { label: string; title: string }> = {
  llm_key: { label: "needs a judge model key", title: "An LLM judge reads the conversation. Add an OpenAI, Anthropic, OpenRouter or Groq key under Settings → Credentials." },
  timing: { label: "needs call timing", title: "Uses per-turn timestamps. Conversations without timing are scored as not applicable." },
  voice: { label: "voice only", title: "Measures speech, so it applies to voice conversations and recordings only." },
  tools: { label: "needs tool calls", title: "Looks at the agent's tool calls and their results in the transcript." },
};

/** "passes on Yes", "passes when it is Resolved or Handed off", "passes when at most 1". */
function passPhrase(rule: string): string {
  const label = passRuleLabel(rule);
  if (label === "Yes" || label === "No") return `passes on ${label}`;
  return label.startsWith("is ") ? `passes when it ${label}` : `passes when ${label}`;
}

function LibraryCard({ item, picked, onToggle }: { item: LibraryItem; picked: boolean; onToggle: (on: boolean) => void }) {
  const canEdit = useCanEdit();
  const [peek, setPeek] = useState(false);
  const installed = item.installed_metric_id !== null && item.installed_metric_id !== undefined;
  const isCode = item.type === "custom_code";
  const body = isCode ? item.code : item.prompt;
  return (
    <article className={cx("flex min-w-0 flex-col rounded-lg border bg-panel transition-colors", picked ? "border-accent-500" : "border-line")}>
      <div className="flex items-start gap-2.5 px-3.5 pt-3">
        {installed ? (
          <span className="mt-0.5 flex h-3.5 w-3.5 shrink-0 items-center justify-center rounded-[4px] bg-emerald-100 text-emerald-700" title="Already installed">
            <Check className="h-2.5 w-2.5" strokeWidth={3.5} />
          </span>
        ) : !canEdit ? null : (
          <input
            type="checkbox"
            aria-label={`Select ${item.name}`}
            className="mt-0.5 h-3.5 w-3.5 shrink-0 accent-[var(--color-accent-600)]"
            checked={picked}
            onChange={(e) => onToggle(e.target.checked)}
          />
        )}
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
            <h3 className="min-w-0 text-[13.5px] font-semibold leading-snug tracking-[-0.01em]">{item.name}</h3>
            <KindChip type={item.type} />
          </div>
          <p className="mt-1 text-[12.5px] leading-snug text-zinc-500">{item.description}</p>
        </div>
      </div>
      <div className="mt-2.5 flex flex-wrap items-center gap-1 px-3.5">
        <span className="chip">{VALUE_TYPE_LABEL[item.eval_type] ?? item.eval_type}</span>
        {item.eval_type === "enum" && item.enum_values.length > 0 && (
          <span className="chip max-w-full" title={item.enum_values.join(", ")}>
            <span className="truncate">{item.enum_values.length} labels</span>
          </span>
        )}
        {item.needs.map((n) => (
          <span key={n} className="chip !border-amber-200 !text-amber-700" title={NEEDS[n]?.title}>
            {NEEDS[n]?.label ?? `needs ${n}`}
          </span>
        ))}
      </div>
      <div className="mt-auto flex items-center justify-between gap-2 px-3.5 pb-2.5 pt-3">
        <button type="button" className="inline-flex items-center gap-1 text-[12px] text-zinc-500 hover:text-ink disabled:cursor-not-allowed" onClick={() => setPeek(!peek)} disabled={!body} aria-expanded={peek}>
          <ChevronRight className={cx("h-3 w-3 transition-transform", peek && "rotate-90")} />
          {isCode ? "Peek at the code" : "Peek at the prompt"}
        </button>
        {installed ? (
          <Link to={`/metrics/${item.installed_metric_id}`} className="inline-flex">
            <Pill tone="green" dot>Installed · open</Pill>
          </Link>
        ) : (
          <span className="truncate text-[11.5px] text-zinc-400">
            {item.pass_rule && item.pass_rule !== "informational" ? passPhrase(item.pass_rule) : ""}
          </span>
        )}
      </div>
      {peek && body && (
        <div className="border-t border-line p-2.5">
          <CodeBlock wrap={!isCode} className="max-h-72 !border-0 !bg-transparent !p-1 text-[11px]">
            {body}
          </CodeBlock>
          {item.trigger === "code" && item.trigger_code && (
            <>
              <div className="kicker mb-1 mt-2 px-1">Runs only when</div>
              <CodeBlock wrap={false} className="max-h-40 !border-0 !bg-transparent !p-1 text-[11px]">
                {item.trigger_code}
              </CodeBlock>
            </>
          )}
        </div>
      )}
    </article>
  );
}

export default function MetricLibrary() {
  const qc = useQueryClient();
  const canEdit = useCanEdit();
  const library = useMetricLibrary();
  const agents = useAgents();
  const scope = useAgentScope();
  const [search, setSearch] = useState("");
  const [kind, setKind] = useState<"all" | "custom_code" | "llm_judge">("all");
  const [category, setCategory] = useState("");
  const [picked, setPicked] = useState<Set<string>>(new Set());
  const [params] = useSearchParams();
  const asked = Number(params.get("agent")) || null; // opened from an agent's Metrics tab
  // all agents unless the library was opened from one agent's Metrics tab; the sidebar's agent filter is not a choice
  // of scope, so it is not used. The install bar shows the choice and the Install button repeats it
  const [agentId, setAgentId] = useState<number | "">(asked ?? "");
  const scopeName = agentId === "" ? "" : (agents.data ?? []).find((a) => a.id === agentId)?.name ?? `agent ${agentId}`;
  const sidebarAgent = scope && scope !== agentId ? (agents.data ?? []).find((a) => a.id === scope) : undefined;

  const install = useMutation({
    mutationFn: () => post<LibraryInstalled>("/metrics/library/install", { keys: Array.from(picked), agent_id: agentId === "" ? undefined : agentId }),
    onSuccess: () => {
      setPicked(new Set());
      qc.invalidateQueries({ queryKey: ["metrics"] });
      qc.invalidateQueries({ queryKey: ["overview"] });
    },
  });

  const items = library.data?.items ?? [];
  const order = library.data?.categories?.length ? library.data.categories : CATEGORY_ORDER;
  const q = search.trim().toLowerCase();
  const visible = useMemo(
    () =>
      items.filter(
        (it) =>
          (kind === "all" || (it.type === "custom_code") === (kind === "custom_code")) &&
          (!category || it.category === category) &&
          (!q || it.name.toLowerCase().includes(q) || it.description.toLowerCase().includes(q) || it.category.toLowerCase().includes(q)),
      ),
    [items, kind, category, q],
  );
  const installable = visible.filter((it) => !it.installed_metric_id);
  const countIn = (c: string) => items.filter((it) => (kind === "all" || (it.type === "custom_code") === (kind === "custom_code")) && (!c || it.category === c)).length;
  const toggle = (key: string, on: boolean) => {
    const next = new Set(picked);
    if (on) next.add(key);
    else next.delete(key);
    setPicked(next);
  };

  return (
    <Page width="wide">
      <PageHeader
        kicker="Metrics"
        back={{ to: "/metrics", label: "Metrics" }}
        title="Metric library"
        subtitle={`Each eval is code-based (a deterministic Python check, free to run) or LLM-based (a judge model reads the conversation).${canEdit ? " Installed evals are ordinary metrics: edit the prompt, the code or the pass rule afterwards." : " An admin installs the ones this project uses."}`}
      />
      <QueryState query={library}>
        {() =>
          items.length === 0 ? (
            <Card>
              <EmptyState icon={Library} title="The library is empty">
                This server does not offer any ready-made evals.{canEdit && " You can still write your own under Metrics → New metric."}
              </EmptyState>
            </Card>
          ) : (
            <>
              <div className="mb-3 flex flex-wrap items-center gap-2">
                <div className="relative">
                  <Search className="pointer-events-none absolute left-2 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-zinc-400" />
                  <input className="ctl !w-64 !pl-7" placeholder="Search evals" value={search} onChange={(e) => setSearch(e.target.value)} aria-label="Search the library" />
                </div>
                <Segmented
                  value={kind}
                  onChange={setKind}
                  options={[
                    { value: "all", label: "All" },
                    { value: "custom_code", label: "Code" },
                    { value: "llm_judge", label: "LLM" },
                  ]}
                />
                <span className="ml-auto text-[11.5px] font-medium text-zinc-400">
                  {items.filter((it) => it.installed_metric_id).length} of {items.length} installed
                </span>
              </div>
              <div className="mb-4 flex flex-wrap gap-1.5">
                {["", ...order.filter((c) => items.some((it) => it.category === c))].map((c) => (
                  <button
                    key={c || "all"}
                    type="button"
                    onClick={() => setCategory(c)}
                    className={cx(
                      "inline-flex h-7 shrink-0 items-center gap-1.5 rounded-full border px-3 text-[12.5px] transition-colors",
                      category === c ? "border-accent-200 bg-accent-50 font-medium text-link" : "border-zinc-200 text-zinc-600 hover:border-zinc-300 hover:text-ink",
                    )}
                  >
                    {c || "All categories"}
                    <span className="text-[11.5px] tabular-nums text-zinc-400">{countIn(c)}</span>
                  </button>
                ))}
              </div>

              {install.isSuccess && (
                <Notice tone="green" className="mb-3">
                  {install.data.installed.length > 0 ? (
                    <>
                      Installed {plural(install.data.installed.length, "metric")} {install.data.installed[0]?.agent_id ? `for ${(agents.data ?? []).find((a) => a.id === install.data.installed[0].agent_id)?.name ?? "one agent"} only` : "for all agents"}:{" "}
                      {install.data.installed.map((m, i) => (
                        <span key={m.id}>
                          {i > 0 && ", "}
                          <Link to={`/metrics/${m.id}`} className="font-medium underline">
                            {m.name}
                          </Link>
                        </span>
                      ))}
                      . New conversations are scored from now on; open a metric and use “Re-score recent conversations” to apply it to past traffic.
                    </>
                  ) : (
                    "Nothing new was installed."
                  )}
                  {install.data.skipped.length > 0 && ` Skipped, already installed: ${install.data.skipped.join(", ")}.`}
                </Notice>
              )}
              <ErrorNote error={install.error} className="mb-3" />

              {visible.length === 0 ? (
                <Card>
                  <EmptyState icon={Search} title="No evals match">
                    Clear the search, or switch the Code / LLM filter back to All.
                  </EmptyState>
                </Card>
              ) : (
                <div className="space-y-6 pb-16">
                  {groupByCategory(visible, order).map(([cat, group]) => (
                    <section key={cat}>
                      <div className="mb-2 flex items-baseline gap-2">
                        <h2 className="kicker">{cat}</h2>
                        <span className="text-[11.5px] tabular-nums text-zinc-400">{group.length}</span>
                        {canEdit && group.some((it) => !it.installed_metric_id) && (
                          <button
                            type="button"
                            className="ml-auto text-[12px] text-zinc-500 hover:text-ink"
                            onClick={() => {
                              const keys = group.filter((it) => !it.installed_metric_id).map((it) => it.key);
                              const all = keys.every((k) => picked.has(k));
                              const next = new Set(picked);
                              keys.forEach((k) => (all ? next.delete(k) : next.add(k)));
                              setPicked(next);
                            }}
                          >
                            {group.filter((it) => !it.installed_metric_id).every((it) => picked.has(it.key)) ? "Clear" : "Select all"}
                          </button>
                        )}
                      </div>
                      <div className="grid gap-3 md:grid-cols-2 2xl:grid-cols-3">
                        {group.map((it) => (
                          <LibraryCard key={it.key} item={it} picked={picked.has(it.key)} onToggle={(on) => toggle(it.key, on)} />
                        ))}
                      </div>
                    </section>
                  ))}
                </div>
              )}

              {canEdit && (
                <div className="pointer-events-none fixed inset-x-0 bottom-0 z-20 flex justify-center pb-4 pl-[56px] min-[900px]:pl-[228px]">
                  <div className="pointer-events-auto flex flex-wrap items-center gap-2.5 rounded-xl border border-line bg-raised px-3.5 py-2.5 shadow-2xl">
                    <span className="text-[12.5px] text-zinc-600">{picked.size ? `${plural(picked.size, "eval")} selected` : "Tick the evals you want"}</span>
                    <span className="text-[12.5px] font-medium text-zinc-700" aria-hidden="true">
                      Applies to
                    </span>
                    <Select className="!h-8 !w-48 !py-0 text-[12.5px]" value={agentId} onChange={(e) => setAgentId(e.target.value ? Number(e.target.value) : "")} aria-label="Applies to" title={sidebarAgent ? `Which agent the installed metrics apply to. The sidebar shows ${sidebarAgent.name}; pick it here to install for that agent only.` : "Which agent the installed metrics apply to"}>
                      <option value="">For all agents</option>
                      {(agents.data ?? []).map((a) => (
                        <option key={a.id} value={a.id}>
                          Only {a.name}
                        </option>
                      ))}
                    </Select>
                    {installable.length > 0 && picked.size === 0 && (
                      <Button size="md" onClick={() => setPicked(new Set(installable.map((it) => it.key)))}>
                        Select all {installable.length}
                      </Button>
                    )}
                    <Button variant="primary" icon={Download} busy={install.isPending} disabled={picked.size === 0} onClick={() => install.mutate()}>
                      Install {picked.size || ""} {agentId === "" ? "for all agents" : `for ${scopeName} only`}
                    </Button>
                  </div>
                </div>
              )}
            </>
          )
        }
      </QueryState>
    </Page>
  );
}
