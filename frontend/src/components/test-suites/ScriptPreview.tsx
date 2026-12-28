// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import type { Script, ScriptLine } from "../../lib/testSuites";

/** The script as the conversation it describes. Every row shows, one with an empty "when" too. */
export function ScriptPreview({ script }: { script: Script }) {
  if (!script.first_message && !script.turns.length) return <p className="text-[12.5px] text-muted-foreground">Nothing to preview yet. Add a first message or a condition.</p>;
  return (
    <ol className="space-y-2">
      {script.first_message && <Bubble who="Customer" text={script.first_message} />}
      {script.turns.map((t, i) => (
        <li key={i} className="space-y-2">
          <ol className="space-y-2">
            <Bubble who="Agent" text={t.when} />
            <Bubble who="Customer" text={t.say} mode={t.mode} />
          </ol>
          {t.then.length > 0 && (
            <ol className="ml-4 space-y-2 border-l border-line pl-3">
              {t.then.map((f, j) => (
                <li key={j}>
                  <ol className="space-y-2">
                    <Bubble who="Agent" text={f.when} />
                    <Bubble who="Customer" text={f.say} mode={f.mode} />
                  </ol>
                </li>
              ))}
            </ol>
          )}
        </li>
      ))}
    </ol>
  );
}

function Bubble({ who, text, mode }: { who: "Agent" | "Customer"; text: string; mode?: ScriptLine["mode"] }) {
  const customer = who === "Customer";
  return (
    <li className={customer ? "flex flex-col items-end" : "flex flex-col items-start"}>
      <span className="text-[11px] text-muted-foreground">
        {who}
        {mode === "intent" ? ", in their own words" : ""}
      </span>
      <span className={`max-w-[85%] whitespace-pre-wrap break-words rounded-xl border border-line px-3 py-1.5 text-[13px] ${customer ? "bg-secondary" : "bg-card"}`}>
        {text || <span className="text-muted-foreground">{customer ? "(no reply written)" : "(any message)"}</span>}
      </span>
    </li>
  );
}
