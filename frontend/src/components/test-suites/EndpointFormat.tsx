// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// What a chat target receives and must answer, as JSON to copy.
import { ChevronDown, ChevronRight } from "lucide-react";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { pretty } from "../../lib/format";
import { CodeBlock, CopyButton } from "../ui";

const REPLY = pretty({
  content: "A late fee of 20 applies if you cancel today. Shall I cancel the appointment?",
  tool_calls: [{ name: "find_appointment", arguments: { patient_id: "P-100" }, output: { date: "3 January", time: "10:00" } }],
  error: null,
});

export function EndpointFormat({ sessionField }: { sessionField?: string | null }) {
  const [open, setOpen] = useState(false);
  const request = pretty({
    [sessionField || "session_id"]: "test-session-1",
    message: "I need to cancel my cleaning appointment.",
    variables: { patient_id: "P-100" },
  });
  return (
    <Collapsible open={open} onOpenChange={setOpen}>
      <CollapsibleTrigger asChild>
        <Button variant="ghost" size="sm" className="-ml-2 text-foreground">
          {open ? <ChevronDown aria-hidden /> : <ChevronRight aria-hidden />}
          Endpoint format
        </Button>
      </CollapsibleTrigger>
      <CollapsibleContent className="space-y-3 pt-2">
        <Example title="Request" json={request} />
        <Example title="Reply" json={REPLY} />
        <p className="text-[12.5px] text-muted-foreground">
          Only <code className="font-mono">content</code> is required, and a non-empty <code className="font-mono">error</code> makes the test inconclusive.
        </p>
      </CollapsibleContent>
    </Collapsible>
  );
}

function Example({ title, json }: { title: string; json: string }) {
  return (
    <div role="group" aria-label={title} className="space-y-1.5">
      <div className="flex items-center justify-between gap-2">
        <h3 className="text-[12.5px] font-semibold">{title}</h3>
        <CopyButton text={json} />
      </div>
      <CodeBlock>{json}</CodeBlock>
    </div>
  );
}
