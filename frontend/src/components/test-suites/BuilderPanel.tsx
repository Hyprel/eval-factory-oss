// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// AI mode: a short chat, a proposal to read, and one button that adds it to the suite.
import { useQueryClient } from "@tanstack/react-query";
import { ArrowUp, ArrowUpRight, Bot, FolderCheck } from "lucide-react";
import { type FormEvent, useRef, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { errorText, post } from "../../lib/api";
import { useMutationOnce } from "../../lib/hooks";
import { type BuilderAnswer, type Proposal, suiteKey, type SuiteDetail } from "../../lib/testSuites";
import { ErrorNote } from "../ui";
import { type Added, addProposal, newProgress } from "./addProposal";
import { CreateHeader } from "./CreateHeader";
import { ProposalView } from "./ProposalView";
import { useLeaveGuard } from "./useLeaveGuard";

type Message = { role: "user" | "assistant"; content: string };

// ways a conversation goes wrong: a press puts one in the box to be edited
const EXAMPLES = [
  { title: "A customer disputes a charge", text: "A customer disputes a charge they do not recognise and asks for a refund. The agent must check who they are before saying anything about the account." },
  { title: "A customer asks for a person", text: "A customer is frustrated and asks for a person. The agent must offer to hand the conversation over and must not argue." },
  { title: "A customer changes their mind", text: "A customer changes what they asked for twice in one conversation. The agent must confirm the final choice before acting on it." },
];

export function BuilderPanel({ suite, onClose }: { suite: SuiteDetail; onClose: () => void }) {
  const qc = useQueryClient();
  const [messages, setMessages] = useState<Message[]>([]);
  const [text, setText] = useState("");
  const [proposal, setProposal] = useState<Proposal | null>(null);
  const [outcome, setOutcome] = useState<Added | null>(null);
  // what earlier presses of "Add to suite" made, so that pressing again makes nothing twice
  const progress = useRef(newProgress());
  const box = useRef<HTMLTextAreaElement>(null);

  const ask = useMutationOnce({
    mutationFn: (history: Message[]) => post<BuilderAnswer>("/test-suites/builder/chat", { agent_id: suite.agent_id, suite_id: suite.id, messages: history }),
    onSuccess: (answer, history) => {
      setMessages([...history, { role: "assistant", content: answer.reply }]);
      setText("");
      if (answer.proposal) {
        setProposal(answer.proposal);
        setOutcome(null);
        progress.current = newProgress();
      }
    },
  });
  const add = useMutationOnce({
    mutationFn: (p: Proposal) => addProposal(suite.id, p, progress.current),
    onSuccess: async (result) => {
      await Promise.all([qc.invalidateQueries({ queryKey: suiteKey(suite.id) }), qc.invalidateQueries({ queryKey: ["test-profiles"] })]);
      void qc.invalidateQueries({ queryKey: ["test-suites"], exact: true });
      setOutcome(result);
    },
  });
  const done = !!outcome && outcome.failed.length === 0;
  const leave = useLeaveGuard(
    (!!proposal && !done) || !!text.trim(),
    proposal && !done ? "The proposed cases are not all in the suite. If you close this now, the proposal is lost." : "What you wrote has not been sent. If you leave now, it is lost.",
  );

  const send = (e?: FormEvent) => {
    e?.preventDefault();
    if (!text.trim() || ask.isPending) return;
    ask.mutate([...messages, { role: "user", content: text.trim() }]);
  };
  const shown = ask.isPending ? ask.variables : messages;

  return (
    <div data-testid="builder-panel" className="mx-auto max-w-[1080px]">
      {leave.dialog}
      <CreateHeader
        suite={suite}
        title="Create test case"
        mode="ai"
        actions={
          <Button variant="outline" onClick={onClose}>
            Close
          </Button>
        }
      />
      <div className="mx-auto max-w-3xl space-y-4">
        {shown.length === 0 && (
          <div className="space-y-5 pt-12">
            <div className="space-y-1.5 text-center">
              <h2 className="font-display text-[20px] font-semibold">What should this test case check?</h2>
              <p className="text-[13px] text-muted-foreground">Describe a situation, or a way it goes wrong. Nothing is saved until you press "Add to suite".</p>
            </div>
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
              {EXAMPLES.map((x) => (
                <Button
                  key={x.title}
                  variant="outline"
                  className="h-auto justify-between gap-2 whitespace-normal py-2.5 text-left"
                  onClick={() => {
                    // an example replaces nothing the person wrote
                    setText((t) => (!t.trim() || EXAMPLES.some((e) => e.text === t) ? x.text : `${t.trimEnd()}\n${x.text}`));
                    box.current?.focus();
                  }}
                >
                  {x.title}
                  <ArrowUpRight aria-hidden className="text-muted-foreground" />
                </Button>
              ))}
            </div>
          </div>
        )}
        {shown.length > 0 && (
          <ul aria-live="polite" className="space-y-2">
            {shown.map((m, i) => (
              <li key={i} className={m.role === "user" ? "flex flex-col items-end" : "flex flex-col items-start"}>
                <span className="text-[11px] text-muted-foreground">{m.role === "user" ? "You" : "Assistant"}</span>
                <span className={`max-w-[85%] whitespace-pre-wrap break-words rounded-xl border border-line px-3 py-1.5 text-[13px] ${m.role === "user" ? "bg-secondary" : "bg-card"}`}>{m.content}</span>
              </li>
            ))}
          </ul>
        )}
        {ask.isPending && (
          <p role="status" className="text-[12.5px] text-muted-foreground">
            Writing an answer…
          </p>
        )}
        {ask.isError && <ErrorNote error={`No answer: ${errorText(ask.error)} Your message is still in the box, so you can send it again.`} />}
        <form onSubmit={send} className="card focus-within:ring-2 focus-within:ring-ring">
          <div className="flex flex-wrap items-center gap-1.5 border-b border-line px-3 py-2">
            <Badge variant="outline" className="min-w-0 max-w-full shrink" title={suite.agent_name}>
              <Bot aria-hidden />
              <span className="truncate">Agent: {suite.agent_name}</span>
            </Badge>
            <Badge variant="outline" className="min-w-0 max-w-full shrink" title={suite.name}>
              <FolderCheck aria-hidden />
              <span className="truncate">Suite: {suite.name}</span>
            </Badge>
          </div>
          <Textarea
            ref={box}
            aria-label="What do you want to test?"
            rows={3}
            className="field-sizing-content max-h-60 resize-none border-0 bg-transparent px-3 focus-visible:ring-0"
            value={text}
            placeholder="Describe the situation and what the agent must get right"
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) send(e);
            }}
          />
          <div className="flex items-center justify-between gap-3 px-3 pb-3">
            <p className="text-[12px] text-muted-foreground">{ask.isPending ? "Waiting for the answer." : text.trim() ? "Enter sends. Shift and Enter start a new line." : "Write what to test, then send it."}</p>
            <Button type="submit" variant={proposal ? "outline" : "default"} disabled={!text.trim() || ask.isPending}>
              Send
              <ArrowUp aria-hidden />
            </Button>
          </div>
        </form>
      </div>
      {proposal && (
        <div data-testid="builder-proposal" className="card mx-auto mt-4 max-w-3xl p-4">
          <ProposalView proposal={proposal} />
          <ErrorNote error={add.error} className="mt-3" />
          {outcome && <Outcome outcome={outcome} />}
          <div className="mt-3 flex flex-wrap items-center gap-2">
            {done ? (
              <Button onClick={onClose}>See the cases</Button>
            ) : (
              <Button disabled={add.isPending || ask.isPending} onClick={() => add.mutate(proposal)}>
                Add to suite
              </Button>
            )}
            {!done && (add.isPending || ask.isPending) && <span className="text-[12px] text-muted-foreground">{add.isPending ? "Adding…" : "Wait for the answer first."}</span>}
          </div>
        </div>
      )}
    </div>
  );
}

function Outcome({ outcome }: { outcome: Added }) {
  return (
    <div role="status" className={`mt-3 rounded-md border px-3 py-2 text-[12.5px] ${outcome.failed.length ? "border-amber-200 bg-amber-50 text-amber-900" : "border-line"}`}>
      {outcome.failed.length > 0 && <p className="font-semibold">Not everything was added. Press "Add to suite" to try the rest again.</p>}
      <p className="break-words">{outcome.added.length ? `Added: ${outcome.added.join(", ")}.` : "Nothing was added."}</p>
      {outcome.failed.length > 0 && (
        <ul className="list-disc pl-4">
          {outcome.failed.map((f, i) => (
            <li key={i} className="break-words">
              Not added: {f}
            </li>
          ))}
        </ul>
      )}
      {outcome.notes.map((n, i) => (
        <p key={i} className="break-words">
          {n}
        </p>
      ))}
    </div>
  );
}
