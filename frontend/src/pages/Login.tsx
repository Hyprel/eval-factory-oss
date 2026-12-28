// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useMutation, useQuery } from "@tanstack/react-query";
import { type FormEvent, useEffect, useRef, useState } from "react";
import { useLocation, useNavigate, useParams } from "react-router-dom";
import { Lockup, ThemeToggle } from "../components/Brand";
import { Button, ErrorNote, Field, Input, Loading } from "../components/ui";
import { AuthError, PROVIDER_LABEL, appStatus, authClient, must } from "../lib/auth";

/** What to say when a provider sign-in comes back with ?error=. */
function providerErrorText(error: string | null, description: string | null): string | null {
  if (!error) return null;
  if (error === "account_not_linked") return "An account with this email already exists. Sign in with its password, then connect this provider under Settings → Your account.";
  // refused by the server's Google check (auth/google-domain.js): its own message names the allowed domain
  if (error === "google_domain_not_allowed") return description || "Only Google accounts of this workspace's domain can sign in here.";
  if (error === "signup_disabled") return "There is no account for that email, and sign-up is turned off. Ask a project admin to invite that email address.";
  return `Sign-in with that account did not work (${error.replace(/_/g, " ")}). If sign-up is turned off, ask a project admin to invite that email address.`;
}

/** Sign in or sign up; a second step asks for the authenticator code when the account has two-factor sign-in on. */
export default function Login({ invite = false }: { invite?: boolean }) {
  const status = useQuery({ queryKey: ["auth-status"], queryFn: appStatus, staleTime: 0 });
  const navigate = useNavigate();
  const location = useLocation();
  const invitationId = useParams().id; // /invite/:id
  const [mode, setMode] = useState<"login" | "signup" | "code">("login");
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [code, setCode] = useState("");
  const [setupCode, setSetupCode] = useState("");
  const setupInput = useRef<HTMLInputElement>(null);
  const [backup, setBackup] = useState(false);
  const [trust, setTrust] = useState(true);

  const first = status.data ? !status.data.has_users : false;
  // A provider sign-in that failed comes back here with ?error= (and, for a refusal, ?error_description=)
  const search = new URLSearchParams(location.search);
  const providerError = providerErrorText(search.get("error"), search.get("error_description"));
  const social = useMutation({
    mutationFn: (provider: "google" | "microsoft") => {
      const back = invite ? window.location.href : `${window.location.origin}/`;
      return must(authClient.signIn.social({ provider, callbackURL: back, errorCallbackURL: `${window.location.origin}/login` }));
    },
  });
  const askSetupCode = first && status.data?.setup_code_required === true && mode === "signup";
  const canSignUp = first || invite || !!status.data?.allow_signup;
  useEffect(() => {
    if (first) setMode("signup");
  }, [first]);

  // An invitation link stays where it is: once signed in, the app shows the invitation.
  const done = () => {
    if (invite) return;
    const from = (location.state as { from?: string } | null)?.from;
    navigate(from && from !== "/login" ? from : "/", { replace: true });
  };

  const submit = useMutation({
    mutationFn: async () => {
      if (mode === "signup") {
        // where sign-up is closed, the link's own id (with the invited email) is what lets someone in
        const headers: Record<string, string> = {};
        if (invite && invitationId) headers["x-invitation-id"] = invitationId;
        if (askSetupCode) headers["x-setup-code"] = setupCode.trim();
        return must(authClient.signUp.email({ name: name.trim() || email, email, password }, { headers }));
      }
      if (mode === "code") {
        return backup
          ? must(authClient.twoFactor.verifyBackupCode({ code: code.trim(), trustDevice: trust }))
          : must(authClient.twoFactor.verifyTotp({ code: code.trim(), trustDevice: trust }));
      }
      return must(authClient.signIn.email({ email, password }));
    },
    onSuccess: (data) => {
      if (data && typeof data === "object" && "twoFactorRedirect" in data && data.twoFactorRedirect) {
        setMode("code");
        return;
      }
      done();
    },
    onError: (err) => {
      if (err instanceof AuthError && err.code === "SETUP_CODE_REQUIRED") setupInput.current?.focus();
    },
  });
  const setupError = askSetupCode && submit.error instanceof AuthError && submit.error.code === "SETUP_CODE_REQUIRED" ? submit.error.message : undefined;

  const onSubmit = (e: FormEvent) => {
    e.preventDefault();
    submit.mutate();
  };

  const switchMode = (m: "login" | "signup") => {
    setMode(m);
    submit.reset();
  };

  const heading =
    mode === "code" ? "Two-step sign-in" : first ? "Create the first account" : mode === "signup" ? "Create an account" : (
      <>
        Welcome <span className="font-normal text-zinc-400">back.</span>
      </>
    );
  const blurb =
    mode === "code"
      ? backup
        ? "Enter one of the backup codes you saved when you turned on two-step sign-in. Each code works once."
        : "Enter the 6-digit code from your authenticator app."
      : invite
        ? "Sign in, or create an account with the email address the invitation was sent to. Then accept the invitation."
        : first
          ? "No one has signed up on this server yet. After signing up you name your first project and become its admin."
          : mode === "signup"
            ? "After signing up, create a project or open an invitation link from a teammate."
            : "Use the email and password for this Eval Factory server.";

  return (
    <div className="relative flex min-h-screen items-center justify-center bg-canvas px-4 py-10">
      <ThemeToggle className="absolute right-4 top-4" />
      <div className="w-full max-w-[380px]">
        <div className="mb-7 flex justify-center">
          <Lockup size="lg" />
        </div>
        <div className="card p-6">
          {status.isLoading ? (
            <Loading label="Contacting the server" />
          ) : status.isError ? (
            <>
              <ErrorNote error={status.error} />
              <Button className="mt-3" onClick={() => status.refetch()}>
                Try again
              </Button>
            </>
          ) : (
            <form onSubmit={onSubmit} className="space-y-3.5" data-testid="login-form" data-mode={mode}>
              <div>
                <div className="kicker mb-1.5">{mode === "signup" ? "New account" : invite ? "Invitation" : "Sign in"}</div>
                <h1 className="text-[20px] font-semibold leading-tight tracking-[-0.03em]">{heading}</h1>
                <p className="mt-0.5 text-[12.5px] text-zinc-500">{blurb}</p>
              </div>
              {/* a provider sign-up cannot carry the setup code, so the service refuses it for the first account */}
              {mode !== "code" && !askSetupCode && (status.data?.providers ?? []).length > 0 && (
                <>
                  <div className="space-y-2">
                    {status.data!.providers.map((p) => (
                      <Button key={p} className="w-full" busy={social.isPending && social.variables === p} onClick={() => social.mutate(p)}>
                        Continue with {PROVIDER_LABEL[p]}
                      </Button>
                    ))}
                  </div>
                  <ErrorNote error={social.error ?? providerError} />
                  <div className="flex items-center gap-2 text-[11.5px] text-zinc-400">
                    <span className="h-px flex-1 bg-line" />
                    or with email
                    <span className="h-px flex-1 bg-line" />
                  </div>
                </>
              )}
              {mode === "code" ? (
                <>
                  <Field label={backup ? "Backup code" : "Code"} required>
                    <Input data-testid="login-code" value={code} onChange={(e) => setCode(e.target.value)} autoComplete="one-time-code" inputMode={backup ? "text" : "numeric"} required autoFocus />
                  </Field>
                  <label className="flex items-center gap-2 text-[12.5px] text-zinc-600">
                    <input type="checkbox" checked={trust} onChange={(e) => setTrust(e.target.checked)} />
                    Trust this browser for 30 days
                  </label>
                </>
              ) : (
                <>
                  {mode === "signup" && (
                    <Field label="Name">
                      <Input data-testid="login-name" value={name} onChange={(e) => setName(e.target.value)} autoComplete="name" placeholder="Your name" />
                    </Field>
                  )}
                  <Field label="Email" required>
                    <Input type="email" data-testid="login-email" value={email} onChange={(e) => setEmail(e.target.value)} autoComplete="email" required autoFocus placeholder="you@company.com" />
                  </Field>
                  <Field label="Password" required hint={mode === "signup" ? "At least 8 characters." : undefined}>
                    <Input
                      type="password"
                      data-testid="login-password"
                      value={password}
                      onChange={(e) => setPassword(e.target.value)}
                      autoComplete={mode === "signup" ? "new-password" : "current-password"}
                      required
                      minLength={mode === "signup" ? 8 : undefined}
                    />
                  </Field>
                </>
              )}
              {askSetupCode && (
                <Field label="Setup code" required hint="Printed in the sign-in service's log when the server starts." error={setupError}>
                  <Input
                    ref={setupInput}
                    data-testid="login-setup-code"
                    value={setupCode}
                    onChange={(e) => {
                      setSetupCode(e.target.value);
                      if (setupError) submit.reset();
                    }}
                    autoComplete="off"
                    spellCheck={false}
                    aria-invalid={!!setupError || undefined}
                    required
                  />
                </Field>
              )}
              <ErrorNote error={setupError ? null : submit.error} />
              <Button type="submit" variant="primary" className="w-full" data-testid="login-submit" busy={submit.isPending}>
                {mode === "signup" ? "Create account" : mode === "code" ? "Verify" : "Sign in"}
              </Button>
              {mode === "code" && (
                <p className="text-center text-[12.5px] text-zinc-500">
                  <button type="button" className="font-medium text-link hover:underline" onClick={() => (setBackup(!backup), setCode(""), submit.reset())}>
                    {backup ? "Use the authenticator app" : "Lost your device? Use a backup code"}
                  </button>
                </p>
              )}
              {mode !== "code" && !first && canSignUp && (
                <p className="text-center text-[12.5px] text-zinc-500">
                  {mode === "login" ? (
                    <>
                      No account yet?{" "}
                      <button type="button" data-testid="login-switch-signup" className="font-medium text-link hover:underline" onClick={() => switchMode("signup")}>
                        Sign up
                      </button>
                    </>
                  ) : (
                    <>
                      Already have an account?{" "}
                      <button type="button" data-testid="login-switch-login" className="font-medium text-link hover:underline" onClick={() => switchMode("login")}>
                        Sign in
                      </button>
                    </>
                  )}
                </p>
              )}
              {mode === "login" && (
                <details className="text-[12.5px] text-zinc-500" data-testid="login-forgot">
                  <summary className="cursor-pointer text-center font-medium text-link">Forgot your password?</summary>
                  <p className="mt-2">
                    Ask whoever runs this server for a reset link. They get one by running, in the folder with <code className="font-mono text-[11.5px]">compose.yaml</code>:
                  </p>
                  <code className="mt-1.5 block break-all rounded bg-zinc-100 px-2 py-1.5 font-mono text-[11.5px] text-zinc-700">
                    docker compose exec auth node reset-password.js {email.includes("@") ? email.trim() : "you@example.com"}
                  </code>
                </details>
              )}
              {mode === "login" && !canSignUp && (
                <p className="text-center text-[12px] text-zinc-500">Sign-up is turned off on this server. Ask a project admin to invite you.</p>
              )}
            </form>
          )}
        </div>
        <p className="mt-4 text-center text-[12px] text-zinc-400">Generate evals, run them against your agent, and watch production conversations.</p>
      </div>
    </div>
  );
}
