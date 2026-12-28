// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { FileText, Trash2, Type, Upload } from "lucide-react";
import { useId, useRef, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardAction, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { del, get, post, upload } from "../lib/api";
import { useCanEdit } from "../lib/auth";
import type { Knowledge, KnowledgeDoc } from "../lib/types";
import { ConfirmButton, EmptyState, ErrorNote, QueryState } from "./ui";

const KINDS: Record<KnowledgeDoc["kind"], string> = { pdf: "PDF", docx: "Word", txt: "Text file", md: "Markdown", text: "Pasted text" };
const size = (bytes: number) => `${Math.ceil(bytes / 1024)} KB`;

/** A file that is being read, or that the server would not take: it stays here until it is added or dismissed. */
interface Sent {
  id: number;
  file: File;
  error?: unknown;
}

/** An agent's knowledge base: its documents, which of them judges read, and the space they take. */
export function KnowledgeBase({ agentId }: { agentId: number }) {
  const qc = useQueryClient();
  const canEdit = useCanEdit();
  const path = `/agents/${agentId}/knowledge`;
  const key = ["agents", agentId, "knowledge"];
  const list = useQuery({ queryKey: key, queryFn: () => get<Knowledge>(path) });
  const changed = () => qc.invalidateQueries({ queryKey: key });
  const picker = useRef<HTMLInputElement>(null);
  // one entry per file, so a second add never hides what happened to the first
  const [sent, setSent] = useState<Sent[]>([]);
  const lastId = useRef(0);
  const drop = (id: number) => setSent((all) => all.filter((s) => s.id !== id));
  const add = useMutation({
    mutationFn: ({ file }: Sent) => upload<KnowledgeDoc>(path, { file }),
    onSuccess: (_, { id }) => {
      drop(id);
      changed();
    },
    onError: (error, { id }) => setSent((all) => all.map((s) => (s.id === id ? { ...s, error } : s))),
  });
  const send = (file: File, id = ++lastId.current) => {
    // picking a refused file again answers its old error
    setSent((all) => [...all.filter((s) => s.id !== id && !(s.error && s.file.name === file.name)), { id, file }]);
    add.mutate({ id, file });
  };
  const remove = useMutation({ mutationFn: (id: number) => del(`${path}/${id}`), onSuccess: changed });
  const [pasting, setPasting] = useState(false);

  return (
    <Card data-testid="knowledge-base" className="min-w-0 gap-0 rounded-lg py-0">
      <CardHeader className="border-b border-border px-4 py-2.5">
        <CardTitle>Knowledge base</CardTitle>
        <CardDescription>
          Files and pasted text judges read to check the agent's answers. Only the text is kept, not the file. Conversations already scored keep the version they were judged with.
        </CardDescription>
        {canEdit && (
          <CardAction className="flex flex-wrap justify-end gap-1.5">
            <Input
              ref={picker}
              type="file"
              accept=".pdf,.docx,.txt,.md"
              className="hidden"
              data-testid="knowledge-file-input"
              onChange={(e) => {
                const chosen = e.target.files?.[0];
                e.target.value = ""; // the same file can be chosen again
                if (chosen) send(chosen);
              }}
            />
            <Button variant="outline" size="sm" data-testid="knowledge-add-file" onClick={() => picker.current?.click()}>
              <Upload aria-hidden /> Add file
            </Button>
            <Button variant="outline" size="sm" data-testid="knowledge-paste" onClick={() => setPasting(true)}>
              <Type aria-hidden /> Paste text
            </Button>
          </CardAction>
        )}
      </CardHeader>
      <CardContent className="p-4">
        {sent.map((s) =>
          s.error ? (
            <div key={s.id} className="mb-3" data-testid="knowledge-failed">
              <div className="mb-1 break-words text-[13px] text-foreground">{s.file.name} was not added.</div>
              <ErrorNote error={s.error} />
              <div className="mt-1.5 flex gap-1.5">
                <Button variant="outline" size="sm" data-testid="knowledge-retry" onClick={() => send(s.file, s.id)}>
                  Try again
                </Button>
                <Button variant="ghost" size="sm" data-testid="knowledge-dismiss" onClick={() => drop(s.id)}>
                  Dismiss
                </Button>
              </div>
            </div>
          ) : (
            <p key={s.id} role="status" className="mb-3 break-words text-[12.5px] text-muted-foreground">
              Reading {s.file.name}…
            </p>
          ),
        )}
        <ErrorNote error={remove.error} className="mb-3" />
        <QueryState query={list} label="Loading documents">
          {({ documents, used_bytes, limit_bytes }) =>
            documents.length === 0 ? (
              <EmptyState compact icon={FileText} title="No documents yet">
                {canEdit ? "Add a policy, a price list or an FAQ: a PDF, Word, text or Markdown file up to 10 MB, or paste the text." : "An admin can add the documents this agent answers from."}
              </EmptyState>
            ) : (
              <>
                <div className="mb-1 text-[12px] text-muted-foreground" data-testid="knowledge-used" data-used={used_bytes}>
                  {size(used_bytes)} of {size(limit_bytes)} of what judges can read
                </div>
                <div className="mb-2 h-1.5 overflow-hidden rounded-full bg-muted" aria-hidden>
                  <div className="h-full rounded-full bg-primary" style={{ width: `${Math.min(100, (used_bytes / limit_bytes) * 100)}%` }} />
                </div>
                <ul className="divide-y divide-border">
                  {documents.map((d) => (
                    <li key={d.id} className="flex flex-wrap items-start gap-x-3 gap-y-1.5 py-2.5 last:pb-0" data-testid="knowledge-doc" data-doc-id={d.id} data-status={d.status}>
                      <div className="min-w-0 flex-1 basis-48">
                        <div className="break-words text-[13px] text-foreground">{d.name}</div>
                        <div className="text-[12px] leading-snug text-muted-foreground">
                          {KINDS[d.kind]} · {size(d.bytes)}
                        </div>
                        {d.reason && <div className="text-[12px] leading-snug text-amber-800">{d.reason}</div>}
                      </div>
                      <Badge variant={d.status === "used" ? "success" : "warning"}>{d.status === "used" ? "Judges read this" : "Not used"}</Badge>
                      {canEdit && (
                        <ConfirmButton variant="ghost" size="xs" icon={Trash2} testId="knowledge-delete" busy={remove.isPending && remove.variables === d.id} confirmLabel="Delete? Judges stop reading it in new conversations" onConfirm={() => remove.mutate(d.id)}>
                          Delete
                        </ConfirmButton>
                      )}
                    </li>
                  ))}
                </ul>
              </>
            )
          }
        </QueryState>
      </CardContent>
      {canEdit && pasting && <PasteDialog path={path} onAdded={changed} onClose={() => setPasting(false)} />}
    </Card>
  );
}

function PasteDialog({ path, onAdded, onClose }: { path: string; onAdded: () => void; onClose: () => void }) {
  const [name, setName] = useState("");
  const [text, setText] = useState("");
  const id = useId();
  const save = useMutation({
    mutationFn: () => post<KnowledgeDoc>(path, { name: name.trim(), text }),
    onSuccess: () => {
      onAdded();
      onClose();
    },
  });
  // neither Escape nor a stray click beside the dialog may throw away what was typed
  const keep = (e: Event) => (name || text) && e.preventDefault();
  return (
    <Dialog open onOpenChange={(open) => !open && !save.isPending && onClose()}>
      <DialogContent data-testid="knowledge-paste-dialog" className="max-w-2xl" aria-describedby={`${id}-about`} onEscapeKeyDown={keep} onInteractOutside={keep}>
        <DialogHeader>
          <DialogTitle>Paste text</DialogTitle>
          <DialogDescription id={`${id}-about`}>Judges read it in conversations scored from now on.</DialogDescription>
        </DialogHeader>
        <div className="space-y-1.5">
          <Label htmlFor={`${id}-name`}>Name</Label>
          <Input id={`${id}-name`} data-testid="knowledge-name" value={name} onChange={(e) => setName(e.target.value)} placeholder="Opening hours" />
        </div>
        <div className="space-y-1.5">
          <Label htmlFor={`${id}-text`}>Text</Label>
          <Textarea id={`${id}-text`} rows={10} data-testid="knowledge-text" value={text} onChange={(e) => setText(e.target.value)} />
        </div>
        <ErrorNote error={save.error} />
        <DialogFooter>
          <Button variant="outline" onClick={onClose} disabled={save.isPending}>
            Cancel
          </Button>
          <Button data-testid="knowledge-save" disabled={save.isPending || !name.trim() || !text.trim()} onClick={() => save.mutate()}>
            {save.isPending ? "Adding…" : "Add document"}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
