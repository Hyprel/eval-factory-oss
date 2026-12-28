// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// What one test turn did: what was sent, what came back and what was read from it.
import { Button } from "@/components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { fmtMs, pretty } from "../../lib/format";
import type { ChatTargetCheck } from "../../lib/testSuites";
import { CodeBlock, CopyButton, ErrorNote } from "../ui";

/** Every text in an answer with the path that leads to it. A name with a dot in it cannot be written as a path. */
function texts(value: unknown, path: string[] = []): { path: string; text: string }[] {
  if (typeof value === "string") return path.length ? [{ path: path.join("."), text: value }] : [];
  if (!value || typeof value !== "object") return [];
  return Object.entries(value).flatMap(([name, v]) => (name && !name.includes(".") ? texts(v, [...path, name]) : []));
}

// every panel stays in the page, so all of the result can be read by its test id
const PANEL = "space-y-2 data-[state=inactive]:hidden";

/** `replyPath` and `onReplyPath` are given in JSON mapping: each text of the answer can then be picked as the reply. */
export function TestTurnResult({ check, replyPath, onReplyPath }: { check: ChatTargetCheck; replyPath?: string; onReplyPath?: (path: string) => void }) {
  const found = onReplyPath ? texts(check.response_body) : [];
  const facts = [check.status != null ? `HTTP ${check.status}` : "", check.latency_ms != null ? fmtMs(check.latency_ms) : ""].filter(Boolean).join(", ");
  const response = check.response_body == null ? "" : typeof check.response_body === "string" ? check.response_body : pretty(check.response_body);
  const request = check.request ? pretty(check.request) : "";
  return (
    <div className="space-y-2">
      <div data-testid="test-status">
        {check.ok ? (
          <p className="rounded-md border border-emerald-200 bg-emerald-50 px-2.5 py-2 text-[12.5px] text-emerald-800">Connected. {facts}</p>
        ) : (
          <ErrorNote error={`Failed: ${check.error || "no reason given"}${facts ? ` (${facts})` : ""}`} />
        )}
      </div>
      <p data-testid="test-reply" className="whitespace-pre-wrap break-words text-[13px]">
        {check.reply || <span className="text-muted-foreground">No reply was read.</span>}
      </p>
      <div data-testid="test-tool-calls" className="text-[12.5px]">
        {check.tool_calls?.length ? (
          <ul className="space-y-1">
            {check.tool_calls.map((c, i) => (
              <li key={i} className="break-all font-mono text-[12px]">
                {c.name}({c.arguments === undefined ? "" : JSON.stringify(c.arguments)}){c.output === undefined || c.output === null ? "" : ` → ${JSON.stringify(c.output)}`}
              </li>
            ))}
          </ul>
        ) : (
          <span className="text-muted-foreground">No tool calls.</span>
        )}
      </div>
      <Tabs defaultValue="response" className="gap-2">
        <TabsList>
          <TabsTrigger value="response">Response</TabsTrigger>
          <TabsTrigger value="request">Request</TabsTrigger>
          {check.logs && <TabsTrigger value="logs">Logs</TabsTrigger>}
        </TabsList>
        <TabsContent forceMount value="request" className={PANEL}>
          {request && <CopyButton text={request} />}
          <div data-testid="test-request">{request ? <CodeBlock>{request}</CodeBlock> : <p className="text-[12.5px] text-muted-foreground">No request was built.</p>}</div>
        </TabsContent>
        <TabsContent forceMount value="response" className={PANEL} data-testid="test-response">
          {found.length > 0 && (
            <>
              <p className="text-[12.5px] text-muted-foreground">
                Reply path: <code className="break-all font-mono">{replyPath || "not set"}</code>. Test again after changing it.
              </p>
              <ul tabIndex={0} aria-label="Texts in the answer" className="max-h-48 divide-y divide-line overflow-y-auto rounded-lg border border-line outline-none focus-visible:ring-2 focus-visible:ring-ring">
                {found.map((f) => (
                  <li key={f.path} className="flex flex-wrap items-center justify-between gap-2 px-2.5 py-1.5">
                    <div className="min-w-0 flex-1 basis-40">
                      <code className="break-all font-mono text-[12px] font-semibold">{f.path}</code>
                      <div className="truncate text-[12px] text-muted-foreground">{f.text}</div>
                    </div>
                    <Button variant={f.path === replyPath ? "default" : "outline"} size="sm" aria-pressed={f.path === replyPath} onClick={() => onReplyPath?.(f.path)}>
                      Use as reply path
                    </Button>
                  </li>
                ))}
              </ul>
            </>
          )}
          {response && <CopyButton text={response} />}
          <div>{response ? <CodeBlock>{response}</CodeBlock> : <p className="text-[12.5px] text-muted-foreground">No response.</p>}</div>
        </TabsContent>
        {check.logs && (
          <TabsContent value="logs">
            <CodeBlock>{check.logs}</CodeBlock>
          </TabsContent>
        )}
      </Tabs>
    </div>
  );
}
