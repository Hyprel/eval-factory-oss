// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { Card, CopyButton } from "./ui";

/** The ways an agent that runs in the team's own code sends what it did, with this server's address and the agent's ID. */
export function QuickConnectSnippets({ agentId }: { agentId: number }) {
  const origin = window.location.origin;
  const snippets = [
    {
      id: "otlp",
      label: "OpenTelemetry traces",
      text: `export OTEL_EXPORTER_OTLP_ENDPOINT=${origin}
export OTEL_EXPORTER_OTLP_HEADERS="X-API-Key=<project API key>"
export OTEL_RESOURCE_ATTRIBUTES="hyprel.agent_id=${agentId}"`,
    },
    {
      id: "observe",
      label: "One finished conversation, as JSON",
      text: `curl -X POST ${origin}/observability/v1/observe/ \\
  -H "X-API-Key: <project API key>" -H "Content-Type: application/json" \\
  -d '{"agent_id": ${agentId}, "call_id": "call-1", "transcript_json": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]}\'`,
    },
    {
      id: "add",
      label: "A transcript or a recording",
      text: `curl -X POST ${origin}/api/v1/calls/add \\
  -H "X-API-Key: <project API key>" \\
  -F agent_id=${agentId} -F external_id=call-2 -F $\'transcript=user: Hi\\nagent: Hello\'`,
    },
  ];
  return (
    <div className="space-y-3">
      {snippets.map((s) => (
        <div key={s.id}>
          <div className="mb-1 flex items-center justify-between gap-2">
            <span className="text-[12px] font-medium text-zinc-700">{s.label}</span>
            <CopyButton text={s.text} label="Copy" testId={`agent-quick-connect-${s.id}-copy`} />
          </div>
          <pre data-testid={`agent-quick-connect-${s.id}`} className="scroll-thin overflow-x-auto whitespace-pre rounded-md bg-zinc-50 p-3 font-mono text-[12px] leading-relaxed text-zinc-700">{s.text}</pre>
        </div>
      ))}
    </div>
  );
}

/** How an agent that runs in the team's own code sends what it did: traces, or whole conversations. */
export function QuickConnect({ agentId }: { agentId: number }) {
  return (
    <Card title="Connect your agent" testId="agent-quick-connect">
      <QuickConnectSnippets agentId={agentId} />
    </Card>
  );
}
