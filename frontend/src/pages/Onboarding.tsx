// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useMutation, useQuery } from "@tanstack/react-query";
import { type FormEvent, type ReactNode, useState } from "react";
import { Lockup, ThemeToggle } from "../components/Brand";
import { Button, ErrorNote, Field, Input, Loading } from "../components/ui";
import { appStatus, authClient, must, slugFor, useSession } from "../lib/auth";
import { createDemo, isDemoOrg } from "../lib/demo";
import { useDemoOffered } from "../lib/features";

/** The plain centred card the sign-in, project and invitation screens share. */
export function AuthCard({ kicker, title, children }: { kicker: string; title: ReactNode; children: ReactNode }) {
  return (
    <div className="relative flex min-h-screen items-center justify-center bg-canvas px-4 py-10">
      <ThemeToggle className="absolute right-4 top-4" />
      <div className="w-full max-w-[400px]">
        <div className="mb-7 flex justify-center">
          <Lockup size="lg" />
        </div>
        <div className="card space-y-3.5 p-6">
          <div>
            <div className="kicker mb-1.5">{kicker}</div>
            <h1 className="text-[20px] font-semibold leading-tight tracking-[-0.03em]">{title}</h1>
          </div>
          {children}
        </div>
        <p className="mt-4 text-center text-[12.5px] text-zinc-500">
          <button type="button" className="font-medium text-link hover:underline" onClick={() => authClient.signOut()}>
            Sign out
          </button>
        </p>
      </div>
    </div>
  );
}

/** Signed in, but no project is open: open one of yours, create one, or look around in a demo if the server has one.
 * Someone who may not create one gets the list alone or, in no project at all, is told whom to ask. */
export default function Onboarding() {
  const orgs = authClient.useListOrganizations();
  const [name, setName] = useState("");
  const open = useMutation({ mutationFn: (organizationId: string) => must(authClient.organization.setActive({ organizationId })) });
  const create = useMutation({ mutationFn: () => must(authClient.organization.create({ name: name.trim(), slug: slugFor(name) })) });
  const onSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (name.trim()) create.mutate();
  };
  const list = orgs.data ?? [];
  // its own key: the answer the sign-in page got was for nobody. Unknown counts as yes; the service decides on create
  const userId = useSession().data?.user.id;
  const status = useQuery({ queryKey: ["auth-status", userId], queryFn: appStatus, staleTime: 0 });
  const canCreate = status.data?.may_create_project !== false;
  const demoOffered = useDemoOffered();
  const offerDemo = demoOffered && !!orgs.data && canCreate && !list.some(isDemoOrg);
  const demoFirst = offerDemo && !list.length; // nothing of their own yet: the demo is the recommended start

  // which choices there are depends on the list: wait for it, so they do not move under the pointer
  if (orgs.isPending || status.isPending) return <Loading />;

  if (!canCreate && orgs.data && !list.length) {
    return (
      <AuthCard kicker="Projects" title="No project yet">
        <p data-testid="onboarding-no-project" className="text-[13px] leading-relaxed text-zinc-600">
          You are not in any project. Ask an admin to invite you.
        </p>
      </AuthCard>
    );
  }

  return (
    <AuthCard kicker="Projects" title={list.length ? "Open a project" : demoFirst ? "How do you want to start?" : "Name your first project"}>
      <p className="text-[12.5px] text-zinc-500">
        A project holds agents, metrics, conversations and keys. Its members see all of it. To join a teammate's project, open the invitation link they sent you.
      </p>
      {list.length > 0 && (
        <div className="space-y-1">
          {list.map((o) => (
            <Button key={o.id} className="w-full justify-start" busy={open.isPending && open.variables === o.id} onClick={() => open.mutate(o.id)}>
              {o.name}
            </Button>
          ))}
          <ErrorNote error={open.error} />
        </div>
      )}
      {offerDemo && (
        <div className={list.length ? "space-y-2 border-t border-line pt-3.5" : "space-y-2"}>
          <Button variant={demoFirst ? "primary" : "secondary"} className="w-full" data-testid="onboarding-demo" aria-describedby="onboarding-demo-about" disabled={create.isPending || open.isPending} onClick={() => createDemo(null)}>
            Explore a demo project
          </Button>
          <p id="onboarding-demo-about" className="text-[12px] leading-snug text-zinc-500">
            {demoFirst && "Recommended. "}About 90 scored calls, no AI key needed, separate from your own projects.
          </p>
        </div>
      )}
      {canCreate && (
        <form onSubmit={onSubmit} className="space-y-3 border-t border-line pt-3.5">
          <Field label={demoFirst ? "Or create your own project" : "New project"} hint="A client, a product line or a team. You become its admin.">
            <Input value={name} onChange={(e) => setName(e.target.value)} maxLength={200} placeholder="Project name" autoFocus={!list.length && !demoFirst} />
          </Field>
          <ErrorNote error={create.error} />
          <Button type="submit" variant={demoFirst ? "secondary" : "primary"} className="w-full" data-testid="onboarding-create" busy={create.isPending} disabled={!name.trim()}>
            Create project
          </Button>
        </form>
      )}
    </AuthCard>
  );
}
