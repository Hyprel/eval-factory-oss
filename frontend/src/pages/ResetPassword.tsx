// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { useMutation } from "@tanstack/react-query";
import { type FormEvent, useState } from "react";
import { useLocation } from "react-router-dom";
import { Lockup, ThemeToggle } from "../components/Brand";
import { Button, ErrorNote, Field, Input } from "../components/ui";
import { authClient, must } from "../lib/auth";

/** Where a link from auth/reset-password.js lands: pick a new password. The token is in the #fragment. */
export default function ResetPassword() {
  const token = new URLSearchParams(useLocation().hash.slice(1)).get("token") ?? "";
  const [password, setPassword] = useState("");
  const [again, setAgain] = useState("");
  const differ = again !== "" && password !== again;
  const save = useMutation({ mutationFn: () => must(authClient.resetPassword({ newPassword: password, token })) });
  const onSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (password === again) save.mutate();
  };
  // a full load, not a route change: resetting ends every session, this browser's too if it had one
  const toSignIn = (
    <Button variant="primary" className="w-full" data-testid="reset-to-login" onClick={() => window.location.assign("/login")}>
      Go to sign-in
    </Button>
  );

  return (
    <div className="relative flex min-h-screen items-center justify-center bg-canvas px-4 py-10">
      <ThemeToggle className="absolute right-4 top-4" />
      <div className="w-full max-w-[380px]">
        <div className="mb-7 flex justify-center">
          <Lockup size="lg" />
        </div>
        <div className="card p-6">
          {save.isSuccess ? (
            <div className="space-y-3.5">
              <h1 className="text-[20px] font-semibold leading-tight tracking-[-0.03em]">Password changed</h1>
              <p className="text-[12.5px] text-zinc-500">You are signed out everywhere. Sign in with the new password.</p>
              {toSignIn}
            </div>
          ) : !token ? (
            <div className="space-y-3.5">
              <h1 className="text-[20px] font-semibold leading-tight tracking-[-0.03em]">This link is incomplete</h1>
              <p className="text-[12.5px] text-zinc-500">Open the whole link you were given, or ask whoever runs this server for a new one.</p>
              {toSignIn}
            </div>
          ) : (
            <form onSubmit={onSubmit} className="space-y-3.5" data-testid="reset-form">
              <div>
                <h1 className="text-[20px] font-semibold leading-tight tracking-[-0.03em]">Set a new password</h1>
                <p className="mt-0.5 text-[12.5px] text-zinc-500">This signs you out on every device.</p>
              </div>
              <Field label="New password" required hint="At least 8 characters.">
                <Input type="password" data-testid="reset-password" value={password} onChange={(e) => setPassword(e.target.value)} autoComplete="new-password" minLength={8} required autoFocus />
              </Field>
              <Field label="New password again" required>
                <Input type="password" data-testid="reset-password-again" value={again} onChange={(e) => setAgain(e.target.value)} autoComplete="new-password" required />
              </Field>
              {differ && <p className="text-[12.5px] text-red-600">The two passwords are not the same.</p>}
              <ErrorNote error={save.error ? resetError(save.error) : null} />
              <Button type="submit" variant="primary" className="w-full" data-testid="reset-submit" disabled={differ} busy={save.isPending}>
                Change password
              </Button>
            </form>
          )}
        </div>
      </div>
    </div>
  );
}

function resetError(error: Error): Error {
  return /token/i.test(error.message) ? new Error("This link has expired or was already used. Ask whoever runs this server for a new one.") : error;
}
