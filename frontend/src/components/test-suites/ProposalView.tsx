// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { pretty } from "../../lib/format";
import { type Proposal, scriptOf, useProfiles, type Variables } from "../../lib/testSuites";
import { reusable } from "./addProposal";
import { ScriptPreview } from "./ScriptPreview";

export function ProposalView({ proposal }: { proposal: Proposal }) {
  const saved = useProfiles().data ?? [];
  return (
    <div className="space-y-4">
      {proposal.profiles.length > 0 && (
        <div className="space-y-2">
          <h2 className="text-[15px] font-semibold">Test profiles to add</h2>
          {proposal.profiles.map((p) => (
            <div key={p.name} className="rounded-lg border border-line p-3">
              <h3 className="break-words text-[13px] font-semibold">{p.name}</h3>
              <Values title="Main agent variables" variables={p.main_agent_variables} />
              <Values title="Testing agent variables" variables={p.testing_agent_variables} />
              {reusable(saved, p) ? (
                <p className="mt-1 text-[12px] text-muted-foreground">You already have this profile. Your saved values are used and these are not added.</p>
              ) : (
                saved.some((s) => s.name === p.name) && <p className="mt-1 text-[12px] text-muted-foreground">You have a profile with this name that lacks some of these variables, so this one is added with a number after its name.</p>
              )}
            </div>
          ))}
        </div>
      )}
      <div className="space-y-2">
        <h2 className="text-[15px] font-semibold">Cases to add</h2>
        {proposal.cases.map((c, i) => (
          <div key={i} className="space-y-1.5 rounded-lg border border-line p-3 text-[13px]">
            <h3 className="break-words text-[13px] font-semibold">{c.name}</h3>
            <p className="text-[12px] text-muted-foreground">
              {[c.mode === "goal" ? "Goal" : "Script", c.persona_name ?? "No persona", c.profile_name ?? "No test profile", `at most ${c.max_turns} turns`].join(" · ")}
            </p>
            {c.mode === "goal" ? <p className="whitespace-pre-wrap break-words">{c.goal}</p> : <ScriptPreview script={scriptOf(c.script)} />}
            {c.expected_outcome.length > 0 ? (
              <ul className="list-disc pl-4">
                {c.expected_outcome.map((s, j) => (
                  <li key={j} className="break-words">
                    {s}
                  </li>
                ))}
              </ul>
            ) : (
              <p className="text-muted-foreground">No pass criteria, so it can only end as No verdict.</p>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}

function Values({ title, variables }: { title: string; variables: Variables }) {
  const rows = Object.entries(variables ?? {});
  if (!rows.length) return null;
  return (
    <div className="mt-1.5">
      <h4 className="text-[12px] text-muted-foreground">{title}</h4>
      <dl>
        {rows.map(([k, v]) => (
          <div key={k} className="flex flex-wrap gap-x-2 text-[12.5px]">
            <dt className="font-mono text-[12px]">{k}</dt>
            <dd className="break-all">{typeof v === "string" ? v : pretty(v)}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}
