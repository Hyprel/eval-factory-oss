// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { Moon, Sun } from "lucide-react";
import { useId } from "react";
import { DEFAULT_APP_NAME, useAppName } from "../lib/features";
import { setTheme, useTheme } from "../lib/prefs";
import { cn } from "@/lib/utils";
import { cx } from "./ui";

/** The logo mark. Each instance gets its own gradient id. */
export function LogoMark({ width = 30, className }: { width?: number; className?: string }) {
  const id = `hy-g-${useId().replace(/[^a-zA-Z0-9]/g, "")}`;
  return (
    <svg viewBox="0 0 46 32" width={width} height={(width * 32) / 46} className={className} aria-hidden="true">
      <defs>
        <linearGradient id={id} x1="0" y1="0" x2="46" y2="0" gradientUnits="userSpaceOnUse">
          <stop offset="0" stopColor="#3b5bdb" />
          <stop offset="1" stopColor="#6c8cff" />
        </linearGradient>
      </defs>
      <path
        d="M3 16 C 6 2, 10 2, 12.5 16 S 18.5 27, 21 16 S 25.5 10.5, 28 16 C 29.5 18.4, 31 16.4, 33 16 L 36 16"
        fill="none"
        stroke={`url(#${id})`}
        strokeWidth="3.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx="41.5" cy="16" r="3.6" fill="#3b5bdb" />
    </svg>
  );
}

/** The app name as wordmark and kicker: "Acme Eval Factory" shows "Acme" over a "Eval Factory" kicker; any other name
 * (the default "Eval Factory" included) is the wordmark alone. */
export function splitAppName(name: string): { wordmark: string; kicker: string | null } {
  const suffix = ` ${DEFAULT_APP_NAME}`;
  return name.endsWith(suffix) && name.length > suffix.length
    ? { wordmark: name.slice(0, -suffix.length), kicker: DEFAULT_APP_NAME }
    : { wordmark: name, kicker: null };
}

/** Mark + the app name (APP_NAME on the server). */
export function Lockup({ size = "md", compact }: { size?: "md" | "lg"; compact?: boolean }) {
  const lg = size === "lg";
  const name = useAppName();
  const { wordmark, kicker } = splitAppName(name);
  return (
    <div className="flex items-center gap-2.5" aria-label={name}>
      <LogoMark width={lg ? 40 : 30} className="shrink-0" />
      {!compact && (
        <div className="min-w-0 leading-none">
          <div className={cx("font-display font-bold text-ink", lg ? "text-[27px]" : "text-[20px]")}>{wordmark}</div>
          {kicker && <div className={cx("kicker", lg ? "mt-1.5" : "mt-1 !text-[9px]")}>{kicker}</div>}
        </div>
      )}
    </div>
  );
}

export function ThemeToggle({ className }: { className?: string }) {
  const theme = useTheme();
  const next = theme === "night" ? "paper" : "night";
  const label = theme === "night" ? "Switch to the light paper theme" : "Switch to the dark night theme";
  return (
    <button
      type="button"
      title={label}
      aria-label={label}
      onClick={() => setTheme(next)}
      className={cn("inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-md text-zinc-500 transition-colors hover:bg-zinc-100 hover:text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-500", className)}
    >
      {theme === "night" ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
    </button>
  );
}
