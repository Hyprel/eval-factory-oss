// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import type { ReactNode } from "react";
import type { CaseForm } from "./caseForm";
import { AreaField, Picker, TextField } from "./fields";
import { ScriptEditor } from "./ScriptEditor";
import type { Track } from "./variables";

export function ScenarioStep({ form, set, agentName, track, variables }: { form: CaseForm; set: (c: Partial<CaseForm>) => void; agentName: string; track: Track; variables: ReactNode }) {
  return (
    <div className="space-y-5">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <TextField label="Agent" readOnly value={agentName} title={agentName} className="truncate bg-zinc-50" />
        <Picker
          label="Input type"
          value={form.mode}
          options={[
            { value: "goal", label: "Goal (Instruction)" },
            { value: "script", label: "Structured Script" },
          ]}
          onChange={(mode) => set({ mode: mode === "script" ? "script" : "goal" })}
        />
      </div>
      {form.mode === "goal" ? (
        <div className="space-y-3">
          <AreaField
            label="Instructions"
            hint="The simulated customer works toward this in their own words."
            className="h-[260px]"
            value={form.goal}
            onChange={(e) => set({ goal: e.target.value })}
            placeholder="Say what the customer wants and how they behave. For example: cancel Friday's cleaning, and ask about any late fee."
            {...track}
          />
          {variables}
        </div>
      ) : (
        <ScriptEditor script={form.script} onChange={(script) => set({ script })} track={track} variables={variables} />
      )}
    </div>
  );
}
