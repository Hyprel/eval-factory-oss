// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// JSON mapping: the request the bot expects, and where its answer holds the reply.
import { type Draft, headersProblem, templateProblem } from "./chatTargetDraft";
import { AreaField, Choice, TextField } from "./fields";
import { StaticHeaders } from "./StaticHeaders";

export const METHODS = [{ value: "POST" as const, label: "POST" }, { value: "PUT" as const, label: "PUT" }];

export function JsonMapperFields({ draft, onChange }: { draft: Draft; onChange: (patch: Partial<Draft>) => void }) {
  return (
    <>
      <Choice label="Method" value={draft.method} options={METHODS} onChange={(method) => onChange({ method })} />
      {/* ui-ok(json-field): the request template is the JSON the bot expects, so it is typed as JSON */}
      <AreaField label="Request template" hint="Inside strings: {{session_id}}, {{message}}, {{history}}, {{variables}} or {{variables.name}}." error={templateProblem(draft.template)} className="min-h-36 font-mono text-[12px]" spellCheck={false} value={draft.template} onChange={(e) => onChange({ template: e.target.value })} />
      <TextField label="Reply path" hint="Where the answer holds the bot's text, for example choices.0.message.content." className="font-mono" value={draft.replyPath} onChange={(e) => onChange({ replyPath: e.target.value })} />
      <TextField label="Tool calls path" hint="Where the answer lists tool calls. Empty: none." placeholder="tool_calls" className="font-mono" value={draft.toolCallsPath} onChange={(e) => onChange({ toolCallsPath: e.target.value })} />
      <TextField label="Error path" hint="Anything found here makes the test inconclusive. Empty: not read." placeholder="error" className="font-mono" value={draft.errorPath} onChange={(e) => onChange({ errorPath: e.target.value })} />
      <StaticHeaders rows={draft.headers} error={headersProblem(draft)} onChange={(headers) => onChange({ headers })} />
    </>
  );
}
