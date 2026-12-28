// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// Python adapter: two functions that build the bot's request and read its answer.
import { useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { CodeEditor } from "../CodeEditor";
import { ErrorNote } from "../ui";
import { type Draft, headersProblem } from "./chatTargetDraft";
import { Choice } from "./fields";
import { METHODS } from "./JsonMapperFields";
import { StaticHeaders } from "./StaticHeaders";

const MOST_BYTES = 64 * 1024;

export function AdapterCodeFields({ draft, onChange }: { draft: Draft; onChange: (patch: Partial<Draft>) => void }) {
  const file = useRef<HTMLInputElement>(null);
  const [refused, setRefused] = useState("");
  const upload = async (f: File) => {
    if (f.size > MOST_BYTES) return setRefused(`${f.name} is larger than 64 KB, the most adapter code can be. Nothing was changed.`);
    setRefused("");
    onChange({ code: await f.text() });
  };
  return (
    <>
      <Choice label="Method" value={draft.method} options={METHODS} onChange={(method) => onChange({ method })} />
      <StaticHeaders rows={draft.headers} error={headersProblem(draft)} onChange={(headers) => onChange({ headers })} />
      <div className="space-y-1.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="text-[12.5px] font-medium">Adapter code</div>
          <Button variant="outline" size="sm" onClick={() => file.current?.click()}>
            Upload .py
          </Button>
          <Input
            ref={file}
            type="file"
            accept=".py,text/x-python"
            aria-label="Python file"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void upload(f);
              e.target.value = "";
            }}
          />
        </div>
        <CodeEditor ariaLabel="Adapter code" rows={18} value={draft.code} onChange={(code) => onChange({ code })} />
        <p className="text-[12px] leading-snug text-muted-foreground">The server adds your key to each request: it must not be in the code. Shift+Tab leaves the editor.</p>
        <ErrorNote error={refused} />
      </div>
    </>
  );
}
