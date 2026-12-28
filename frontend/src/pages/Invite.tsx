// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useNavigate, useParams } from "react-router-dom";
import { Button, ErrorNote, Loading } from "../components/ui";
import { ROLE_HELP, authClient, isAdmin, must, mustRead, roleLabel } from "../lib/auth";
import { setActiveProject } from "../lib/projectTab";
import { AuthCard } from "./Onboarding";

/** /invite/:id for a signed-in user: join the project, or turn the invitation down. */
export default function Invite() {
  const { id = "" } = useParams();
  const navigate = useNavigate();
  const qc = useQueryClient();
  const invitation = useQuery({ queryKey: ["invitation", id], queryFn: () => mustRead(authClient.organization.getInvitation({ query: { id } })), retry: false });
  const accept = useMutation({
    mutationFn: async () => {
      await must(authClient.organization.acceptInvitation({ invitationId: id }));
      const orgId = invitation.data?.organizationId;
      if (orgId) await setActiveProject(orgId);
    },
    onSuccess: () => {
      void qc.resetQueries();
      navigate("/", { replace: true });
    },
  });
  const decline = useMutation({
    mutationFn: () => must(authClient.organization.rejectInvitation({ invitationId: id })),
    onSuccess: () => navigate("/", { replace: true }),
  });
  const inv = invitation.data;

  return (
    <AuthCard kicker="Invitation" title={inv ? `Join ${inv.organizationName}` : "Invitation"}>
      {invitation.isLoading ? (
        <Loading label="Reading the invitation" />
      ) : invitation.isError || !inv ? (
        <>
          <ErrorNote error={invitation.error ?? "This invitation was not found."} />
          <p className="text-[12.5px] text-zinc-500">
            It may have expired or been withdrawn, or it was sent to another email address than the one you signed in with. Ask for a new link.
          </p>
          <Button onClick={() => navigate("/", { replace: true })}>Continue</Button>
        </>
      ) : (
        <>
          <p className="text-[12.5px] text-zinc-600">
            {inv.inviterEmail} invited <span className="font-medium text-ink">{inv.email}</span> to join as <span className="font-medium text-ink">{roleLabel(inv.role)}</span>.
          </p>
          <p className="text-[12px] text-zinc-500">{ROLE_HELP[isAdmin(inv.role) ? "admin" : "viewer"]}</p>
          <ErrorNote error={accept.error ?? decline.error} />
          <div className="flex gap-2">
            <Button variant="primary" className="flex-1" busy={accept.isPending} onClick={() => accept.mutate()}>
              Accept and open
            </Button>
            <Button busy={decline.isPending} onClick={() => decline.mutate()}>
              Decline
            </Button>
          </div>
        </>
      )}
    </AuthCard>
  );
}
