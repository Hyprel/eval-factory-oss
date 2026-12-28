// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useQueryClient } from "@tanstack/react-query";
import { type ReactNode, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { post } from "../../lib/api";
import { useCanEdit } from "../../lib/auth";
import { useMutationOnce } from "../../lib/hooks";
import { type Persona, usePersonas } from "../../lib/testSuites";
import { EmptyState, ErrorNote, QueryState, Skeleton } from "../ui";
import { ConfirmDelete } from "./ConfirmDelete";
import { PersonaDialog } from "./PersonaDialog";
import { TabHeader } from "./TabHeader";

export function PersonasTab({ tabs }: { tabs: ReactNode }) {
  const qc = useQueryClient();
  const personas = usePersonas();
  const canEdit = useCanEdit();
  // the persona in the dialog; "new" for a blank one
  const [editing, setEditing] = useState<Persona | "new" | null>(null);
  const refresh = () => qc.invalidateQueries({ queryKey: ["test-personas"] });
  const fork = useMutationOnce({
    mutationFn: (id: number) => post<Persona>(`/test-personas/${id}/fork`),
    onSuccess: (copy) => {
      void refresh();
      setEditing(copy);
    },
  });
  const create = canEdit && <Button onClick={() => setEditing("new")}>New persona</Button>;
  return (
    <>
      <TabHeader tabs={tabs} about="How a simulated customer behaves, apart from what they want." actions={personas.data?.length ? create : undefined} />
      <ErrorNote error={fork.error} className="mb-3" />
      <QueryState query={personas} skeleton={<PersonaSkeleton />}>
        {(list) =>
          list.length === 0 ? (
            <div className="card">
              <EmptyState title="No personas" action={create}>
                A persona says how a simulated customer talks, for example terse or hesitant.
              </EmptyState>
            </div>
          ) : (
            <ul className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-3">
              {list.map((p) => (
                <li key={p.id} data-testid="persona-card" data-id={p.id} className="card flex min-w-0 flex-col gap-2 p-4">
                  <div className="flex items-start justify-between gap-2">
                    <h2 className="min-w-0 break-words text-[15px] font-semibold">{p.name}</h2>
                    <span className="flex shrink-0 gap-1">
                      {p.is_starter && <Badge variant="outline">Starter</Badge>}
                      <Badge variant="secondary">{p.language}</Badge>
                    </span>
                  </div>
                  <p className="flex-1 whitespace-pre-wrap break-words text-[13px] text-muted-foreground">{p.behavior}</p>
                  {canEdit && (
                    <div className="flex flex-wrap gap-1.5">
                      <Button variant="outline" size="sm" onClick={() => setEditing(p)}>
                        Edit
                      </Button>
                      <Button variant="outline" size="sm" disabled={fork.isPending} onClick={() => fork.mutate(p.id)}>
                        Fork
                      </Button>
                      <ConfirmDelete what="persona" name={p.name} path={`/test-personas/${p.id}`} lost="cases that use it run with no persona." onDeleted={refresh} />
                    </div>
                  )}
                </li>
              ))}
            </ul>
          )
        }
      </QueryState>
      {editing && <PersonaDialog persona={editing === "new" ? undefined : editing} onClose={() => setEditing(null)} />}
    </>
  );
}

function PersonaSkeleton() {
  return (
    <div role="status" aria-label="Loading" className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-3">
      {[0, 1, 2].map((i) => (
        <div key={i} className="card space-y-3 p-4">
          <Skeleton className="h-4 w-1/3" />
          <Skeleton className="w-full" />
          <Skeleton className="w-2/3" />
        </div>
      ))}
    </div>
  );
}
