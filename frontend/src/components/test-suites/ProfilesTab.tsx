// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useQueryClient } from "@tanstack/react-query";
import { ChevronDown, ChevronRight } from "lucide-react";
import { type ReactNode, useState } from "react";
import { Button } from "@/components/ui/button";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { useCanEdit } from "../../lib/auth";
import { plural } from "../../lib/format";
import { type Profile, PROFILE_NOTE, useProfiles, type Variables } from "../../lib/testSuites";
import { EmptyState, QueryState, TableSkeleton } from "../ui";
import { ConfirmDelete } from "./ConfirmDelete";
import { ProfileEditor } from "./ProfileEditor";
import { TabHeader } from "./TabHeader";

export function ProfilesTab({ tabs }: { tabs: ReactNode }) {
  const profiles = useProfiles();
  const canEdit = useCanEdit();
  const [editing, setEditing] = useState<Profile | "new" | null>(null);
  const create = canEdit && <Button onClick={() => setEditing("new")}>New test profile</Button>;
  return (
    <>
      <TabHeader tabs={tabs} about={`Values a case can use as {{name}}. ${PROFILE_NOTE}`} actions={profiles.data?.length && !editing ? create : undefined} />
      {editing ? (
        <div className="card p-4">
          <h2 className="mb-3 text-[15px] font-semibold">{editing === "new" ? "New test profile" : "Edit test profile"}</h2>
          <ProfileEditor profile={editing === "new" ? undefined : editing} onDone={() => setEditing(null)} />
        </div>
      ) : (
        <div className="card">
          <QueryState query={profiles} skeleton={<TableSkeleton rows={3} columns={3} />}>
            {(list) =>
              list.length === 0 ? (
                <EmptyState title="No test profiles yet" action={create}>
                  A profile holds the made-up details of a staging account, for example a test patient's name and date of birth.
                </EmptyState>
              ) : (
                <ul>
                  {list.map((p) => (
                    <ProfileRow key={p.id} profile={p} onEdit={() => setEditing(p)} canEdit={canEdit} />
                  ))}
                </ul>
              )
            }
          </QueryState>
        </div>
      )}
    </>
  );
}

function ProfileRow({ profile, canEdit, onEdit }: { profile: Profile; canEdit: boolean; onEdit: () => void }) {
  const qc = useQueryClient();
  const [open, setOpen] = useState(false);
  const count = Object.keys(profile.main_agent_variables).length + Object.keys(profile.testing_agent_variables).length;
  return (
    <li data-testid="profile-row" data-id={profile.id} className="border-b border-line last:border-b-0">
      <Collapsible open={open} onOpenChange={setOpen}>
        <div className="flex flex-wrap items-center gap-2 px-3.5 py-2">
          <CollapsibleTrigger asChild>
            <Button variant="ghost" className="h-auto min-w-0 flex-1 basis-52 justify-start whitespace-normal py-1 text-left text-foreground">
              {open ? <ChevronDown aria-hidden /> : <ChevronRight aria-hidden />}
              <span className="min-w-0 break-words">{profile.name}</span>
            </Button>
          </CollapsibleTrigger>
          <span className="text-[12px] text-muted-foreground">{plural(count, "variable")}</span>
          {canEdit && (
            <span className="flex gap-1">
              <Button variant="outline" size="sm" onClick={onEdit}>
                Edit
              </Button>
              <ConfirmDelete what="test profile" name={profile.name} path={`/test-profiles/${profile.id}`} lost="cases that use it run with no profile." onDeleted={() => qc.invalidateQueries({ queryKey: ["test-profiles"] })} />
            </span>
          )}
        </div>
        <CollapsibleContent>
          <div className="grid grid-cols-1 gap-4 px-4 pb-4 md:grid-cols-2">
            <ReadTable title="Main agent variables" variables={profile.main_agent_variables} />
            <ReadTable title="Testing agent variables" variables={profile.testing_agent_variables} />
          </div>
        </CollapsibleContent>
      </Collapsible>
    </li>
  );
}

function ReadTable({ title, variables }: { title: string; variables: Variables }) {
  const rows = Object.entries(variables);
  return (
    <div className="min-w-0">
      <h3 className="mb-1 text-[13px] font-semibold">{title}</h3>
      {rows.length === 0 ? (
        <p className="text-[12.5px] text-muted-foreground">None</p>
      ) : (
        <div className="tbl-scroll rounded-lg border border-line">
          <table className="tbl" aria-label={title}>
            <thead>
              <tr>
                <th>Variable</th>
                <th>Value</th>
              </tr>
            </thead>
            <tbody>
              {rows.map(([k, v]) => (
                <tr key={k}>
                  <td className="font-mono text-[12px]">{k}</td>
                  <td className="break-all">{v}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
