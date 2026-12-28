// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import type { UseQueryResult } from "@tanstack/react-query";
import { AlertTriangle, Check, ChevronLeft, Copy, Loader2, Search, X } from "lucide-react";
import {
  type ButtonHTMLAttributes,
  type ComponentType,
  type CSSProperties,
  type InputHTMLAttributes,
  type ReactNode,
  type Ref,
  type SelectHTMLAttributes,
  type TextareaHTMLAttributes,
  createContext,
  useContext,
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import { createPortal } from "react-dom";
import { Link, useLocation } from "react-router-dom";
import { ApiError, errorText, isAway } from "../../lib/api";
import { copyText } from "../../lib/clipboard";
import { useAppName } from "../../lib/features";

/** Extra `data-*` attributes for a component's root, e.g. `{ "data-verdict": "passed" }`, for end-to-end tests. */
export type DataAttrs = { [key: `data-${string}`]: string | number | undefined };

export function cx(...parts: (string | false | null | undefined)[]): string {
  return parts.filter(Boolean).join(" ");
}

type IconType = ComponentType<{ className?: string; size?: number | string; strokeWidth?: number | string }>;

export function Spinner({ className }: { className?: string }) {
  return <Loader2 className={cx("animate-spin", className ?? "h-3.5 w-3.5")} />;
}

const BTN_BASE =
  "inline-flex items-center justify-center gap-1.5 rounded-lg font-medium whitespace-nowrap transition-[color,background-color,border-color] select-none disabled:cursor-not-allowed disabled:shadow-none focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent-500";
const BTN_VARIANT = {
  primary: "bg-accent-600 text-on shadow-[var(--shadow-card)] not-disabled:hover:bg-accent-700 disabled:bg-zinc-100 disabled:text-zinc-500",
  secondary: "bg-panel text-ink border border-control shadow-[var(--shadow-card)] not-disabled:hover:bg-zinc-50 disabled:border-zinc-200 disabled:bg-zinc-50 disabled:text-zinc-500",
  ghost: "text-zinc-600 not-disabled:hover:bg-zinc-100 not-disabled:hover:text-ink disabled:text-zinc-500",
  danger: "bg-panel text-red-700 border border-red-200 shadow-[var(--shadow-card)] not-disabled:hover:bg-red-50 disabled:border-zinc-200 disabled:bg-zinc-50 disabled:text-zinc-500",
} as const;
const BTN_SIZE = {
  xs: "h-6 px-2 text-[12px]",
  sm: "h-7 px-2.5 text-[12.5px]",
  md: "h-8 px-3 text-[13px]",
} as const;

export type ButtonVariant = keyof typeof BTN_VARIANT;
export type ButtonSize = keyof typeof BTN_SIZE;

export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant;
  size?: ButtonSize;
  busy?: boolean;
  icon?: IconType;
}

export function Button({ variant = "secondary", size = "md", busy, icon: Icon, children, className, disabled, type, ...rest }: ButtonProps) {
  return (
    <button
      type={type ?? "button"}
      className={cx(BTN_BASE, BTN_VARIANT[variant], BTN_SIZE[size], className)}
      disabled={disabled || busy}
      aria-busy={busy || undefined}
      {...rest}
    >
      {busy ? <Spinner /> : Icon ? <Icon className="h-3.5 w-3.5 shrink-0" /> : null}
      {children}
    </button>
  );
}

export function LinkButton({
  to,
  variant = "secondary",
  size = "md",
  icon: Icon,
  children,
  className,
  testId,
}: {
  to: string;
  variant?: ButtonVariant;
  size?: ButtonSize;
  icon?: IconType;
  children: ReactNode;
  className?: string;
  testId?: string;
}) {
  return (
    <Link to={to} data-testid={testId} className={cx(BTN_BASE, BTN_VARIANT[variant], BTN_SIZE[size], className)}>
      {Icon ? <Icon className="h-3.5 w-3.5 shrink-0" /> : null}
      {children}
    </Link>
  );
}

export function IconButton({
  icon: Icon,
  label,
  className,
  ...rest
}: { icon: IconType; label: string } & ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <button
      type="button"
      title={label}
      aria-label={label}
      className={cx(
        "inline-flex h-7 w-7 items-center justify-center rounded-md text-zinc-500 transition-colors hover:bg-zinc-100 hover:text-ink disabled:opacity-40 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-500",
        className,
      )}
      {...rest}
    >
      <Icon className="h-3.5 w-3.5" />
    </button>
  );
}

/** Ties a Field's label and hint to the Input / Textarea / Select inside it, so the control has an accessible name
 *. A control given its own aria-label or aria-labelledby keeps it. */
const FieldContext = createContext<{ labelId?: string; describedBy?: string } | null>(null);

function useFieldA11y(own: { "aria-label"?: string; "aria-labelledby"?: string; "aria-describedby"?: string }) {
  const field = useContext(FieldContext);
  if (!field) return {};
  return {
    "aria-labelledby": own["aria-label"] || own["aria-labelledby"] ? undefined : field.labelId,
    "aria-describedby": own["aria-describedby"] ?? field.describedBy,
  };
}

export function Field({
  label,
  hint,
  error,
  children,
  className,
  required,
  aside,
}: {
  label?: ReactNode;
  hint?: ReactNode;
  error?: ReactNode;
  children: ReactNode;
  className?: string;
  required?: boolean;
  aside?: ReactNode;
}) {
  const id = useId();
  const labelId = label !== undefined ? `${id}-label` : undefined;
  const noteId = error ? `${id}-error` : hint ? `${id}-hint` : undefined;
  return (
    <FieldContext.Provider value={{ labelId, describedBy: noteId }}>
      <div className={cx("block", className)}>
        {label !== undefined && (
          <div className="mb-1 flex items-baseline justify-between gap-2">
            <span id={labelId} className="text-[12px] font-medium text-zinc-700">
              {label}
              {required && <span className="ml-0.5 text-red-700">*</span>}
            </span>
            {aside}
          </div>
        )}
        {children}
        {hint && !error && (
          <p id={noteId} className="mt-1 text-[12px] leading-snug text-zinc-500">
            {hint}
          </p>
        )}
        {error && (
          <p id={noteId} className="mt-1 text-[12px] leading-snug text-red-600">
            {error}
          </p>
        )}
      </div>
    </FieldContext.Provider>
  );
}

export function Input({ className, mono, ...rest }: InputHTMLAttributes<HTMLInputElement> & { mono?: boolean; ref?: Ref<HTMLInputElement> }) {
  const a11y = useFieldA11y(rest);
  return <input {...a11y} className={cx("ctl", mono && "ctl-mono", className)} {...rest} />;
}

export function Textarea({
  className,
  mono,
  ref,
  ...rest
}: TextareaHTMLAttributes<HTMLTextAreaElement> & { mono?: boolean; ref?: Ref<HTMLTextAreaElement> }) {
  const a11y = useFieldA11y(rest);
  return <textarea {...a11y} ref={ref} className={cx("ctl resize-y", mono && "ctl-mono", className)} spellCheck={mono ? false : undefined} {...rest} />;
}

export function Select({ className, children, ...rest }: SelectHTMLAttributes<HTMLSelectElement>) {
  const a11y = useFieldA11y(rest);
  return (
    <select {...a11y} className={cx("ctl pr-7", className)} {...rest}>
      {children}
    </select>
  );
}

export function Toggle({
  checked,
  onChange,
  label,
  hint,
  disabled,
  busy,
  ariaLabel,
  testId,
}: {
  checked: boolean;
  onChange: (v: boolean) => void;
  label?: ReactNode;
  hint?: ReactNode;
  disabled?: boolean;
  /** While a change is saving: the switch ignores clicks but stays focusable, so keyboard focus is not lost. */
  busy?: boolean;
  /** The switch's accessible name when it has no visible label (with a label, the label names it). */
  ariaLabel?: string;
  testId?: string;
}) {
  const id = useId();
  const named = label !== undefined;
  const control = (
    <button
      type="button"
      role="switch"
      data-testid={testId}
      aria-checked={checked}
      aria-label={named ? undefined : ariaLabel}
      aria-labelledby={named ? `${id}-label` : undefined}
      aria-describedby={named && hint ? `${id}-hint` : undefined}
      disabled={disabled}
      aria-disabled={busy || undefined}
      aria-busy={busy || undefined}
      onClick={(e) => {
        e.stopPropagation();
        if (busy) return;
        onChange(!checked);
      }}
      className={cx(
        "relative inline-flex h-[18px] w-8 shrink-0 items-center rounded-full transition-colors disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-500 focus-visible:ring-offset-1",
        // an invisible 40×28 hit area around the 32×18 switch: the 24×24 target size, with the same look
        "before:absolute before:-inset-x-1 before:-inset-y-[5px] before:content-['']",
        busy && "cursor-progress opacity-50",
        checked ? "bg-accent-600" : "bg-control",
      )}
    >
      <span className={cx("inline-block h-3.5 w-3.5 rounded-full bg-white shadow transition-transform", checked ? "translate-x-4" : "translate-x-0.5")} />
    </button>
  );
  if (label === undefined) return control;
  return (
    <div className="flex items-start gap-2.5">
      <div className="pt-0.5">{control}</div>
      <div className="min-w-0">
        <div id={`${id}-label`} className="text-[13px] text-ink">
          {label}
        </div>
        {hint && (
          <div id={`${id}-hint`} className="text-[12px] leading-snug text-zinc-500">
            {hint}
          </div>
        )}
      </div>
    </div>
  );
}

export interface SegOption<T extends string> {
  value: T;
  label: ReactNode;
  disabled?: boolean;
  title?: string;
}

export function Segmented<T extends string>({
  value,
  onChange,
  options,
  size = "md",
  testId,
}: {
  value: T;
  onChange: (v: T) => void;
  options: SegOption<T>[];
  size?: "sm" | "md";
  /** `data-testid` on the group; each option gets `<testId>-<value>`. */
  testId?: string;
}) {
  const field = useContext(FieldContext);
  return (
    <div role="group" data-testid={testId} aria-labelledby={field?.labelId} className="inline-flex max-w-full flex-wrap gap-0.5 rounded-xl border border-zinc-200 bg-zinc-100 p-[3px]">
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          data-testid={testId ? `${testId}-${o.value}` : undefined}
          disabled={o.disabled}
          title={o.title}
          aria-pressed={value === o.value}
          onClick={() => onChange(o.value)}
          className={cx(
            "rounded-md px-2.5 font-medium transition-colors disabled:cursor-not-allowed disabled:text-zinc-500 disabled:line-through focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-500",
            size === "sm" ? "h-[calc(1.75rem-6px)] text-[12px]" : "h-[calc(2rem-6px)] text-[12.5px]",
            // at least a 24 px target on a phone (WCAG 2.5.8; the rem sizes are 19-23 px there)
            "max-sm:min-h-[24px]",
            value === o.value ? "bg-panel font-semibold text-accent-600 shadow-sm" : "text-zinc-600 hover:text-ink",
          )}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

/** The app's sections by first URL segment, as the sidebar names them: for the browser tab title and "back" links. */
const SECTIONS: Record<string, string> = {
  "": "Overview",
  agents: "Agents",
  "contact-center": "Contact center",
  metrics: "Metrics",
  calls: "Conversations",
  monitor: "Trends",
  sme: "Expert review",
  loop: "Production loop",
  insights: "Insights",
  alerts: "Alerts",
  observability: "Logs",
  traces: "Traces",
  settings: "Settings",
  "test-suites": "Test suites",
  "system-of-record": "System of Record",
};

export function sectionOf(pathname: string): { path: string; label: string } | null {
  const seg = pathname.split("/")[1] ?? "";
  const label = SECTIONS[seg];
  return label ? { path: `/${seg}`, label } : null;
}

function titleFor(pathname: string, appName: string, title?: string | null): string {
  const section = sectionOf(pathname)?.label;
  return [title && title !== section ? title : null, section, appName].filter(Boolean).join(" · ");
}

/** Names the browser tab after the page, e.g. "Asha – Card Services · Agents · Eval Factory". PageHeader calls it
 * with its title; a page without a string title can call it itself. */
export function useDocumentTitle(title?: string | null) {
  const { pathname } = useLocation();
  const appName = useAppName();
  useEffect(() => {
    document.title = titleFor(pathname, appName, title);
  }, [pathname, appName, title]);
}

/** The section-only title, set by the app shell on every route change. A layout effect runs before every page's
 * useDocumentTitle in the same commit, so the page's own, more specific title wins. */
export function useSectionTitle() {
  const { pathname } = useLocation();
  const appName = useAppName();
  useLayoutEffect(() => {
    document.title = titleFor(pathname, appName);
  }, [pathname, appName]);
}

export function Card({
  title,
  actions,
  children,
  className,
  pad = true,
  subtitle,
  testId,
  attrs,
}: {
  title?: ReactNode;
  subtitle?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
  pad?: boolean;
  /** `data-testid` on the card, and extra `data-*` attributes, for end-to-end tests. */
  testId?: string;
  attrs?: DataAttrs;
}) {
  return (
    <section data-testid={testId} {...attrs} className={cx("card min-w-0", className)}>
      {(title || actions) && (
        <header className="flex min-h-12 flex-wrap items-center justify-between gap-x-4 gap-y-2 border-b border-line px-4 py-2.5 lg:flex-nowrap">
          {/* basis: below ~16rem the title wraps above the actions instead of being squeezed to one word a line (QA of #47) */}
          <div className="min-w-0 flex-1 basis-64">
            <h2 className="truncate text-[15px] font-semibold text-ink">{title}</h2>
            {subtitle && <p className="mt-px text-[12.5px] leading-snug text-zinc-500">{subtitle}</p>}
          </div>
          {actions && <div className="flex min-w-0 max-w-full shrink-0 flex-wrap items-center justify-end gap-1.5">{actions}</div>}
        </header>
      )}
      <div className={pad ? "p-4" : cx("tbl-scroll", !(title || actions) && "rounded-[inherit]")}>{children}</div>
    </section>
  );
}

export function Page({ children, width = "default" }: { children: ReactNode; width?: "default" | "wide" | "narrow" }) {
  const max = width === "wide" ? "max-w-[1560px]" : width === "narrow" ? "max-w-[860px]" : "max-w-[1240px]";
  return <div className={cx("mx-auto w-full px-4 pb-20 pt-7 md:px-8", max)}>{children}</div>;
}

export function PageHeader({
  kicker,
  title,
  accent,
  subtitle,
  back,
  actions,
  badge,
  docTitle,
}: {
  /** Mono section label above the title, e.g. "Test suite". */
  kicker?: ReactNode;
  title: ReactNode;
  /** A closing phrase set lighter than the title, e.g. "under test." */
  accent?: ReactNode;
  subtitle?: ReactNode;
  back?: { to: string; label: string };
  actions?: ReactNode;
  badge?: ReactNode;
  /** The browser tab title when `title` is not plain text. */
  docTitle?: string;
}) {
  useDocumentTitle(docTitle ?? (typeof title === "string" ? title : undefined));
  return (
    <div className="mb-6">
      {back && (
        <Link to={back.to} data-testid="page-back" className="mb-2 inline-flex items-center gap-0.5 text-[12px] text-zinc-500 hover:text-ink">
          <ChevronLeft className="h-3.5 w-3.5" />
          {back.label}
        </Link>
      )}
      <div className="flex flex-wrap items-end justify-between gap-x-4 gap-y-3">
        <div className="min-w-0">
          {kicker && <div className="eyebrow mb-1">{kicker}</div>}
          <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1">
            <h1 data-testid="page-title" className="min-w-0 text-[26px] font-semibold leading-[1.2] text-ink">
              {title}
              {accent && <span className="ml-[0.35em] font-normal text-zinc-400">{accent}</span>}
            </h1>
            {badge}
          </div>
          {subtitle && <p className="mt-1 max-w-3xl text-[13px] leading-relaxed text-zinc-500">{subtitle}</p>}
        </div>
        {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
      </div>
    </div>
  );
}

export type Tone = "green" | "red" | "amber" | "grey" | "blue" | "accent";

const PILL_TONE: Record<Tone, string> = {
  green: "bg-emerald-50 text-emerald-700 ring-emerald-200",
  red: "bg-red-50 text-red-700 ring-red-200",
  amber: "bg-amber-50 text-amber-800 ring-amber-200",
  grey: "bg-zinc-100 text-zinc-600 ring-zinc-200",
  blue: "bg-sky-50 text-sky-700 ring-sky-200",
  accent: "bg-accent-50 text-link ring-accent-200",
};
const DOT_TONE: Record<Tone, string> = {
  green: "bg-emerald-500",
  red: "bg-red-500",
  amber: "bg-amber-500",
  grey: "bg-zinc-400",
  blue: "bg-sky-500",
  accent: "bg-accent-500",
};

export function Pill({
  tone = "grey",
  pulse,
  dot,
  children,
  title,
  className,
  size = "md",
  testId,
  attrs,
}: {
  tone?: Tone;
  pulse?: boolean;
  dot?: boolean;
  children: ReactNode;
  title?: string;
  className?: string;
  /** sm sits inside a dense table row beside other text. */
  size?: "sm" | "md";
  /** `data-testid`, and extra `data-*` attributes (e.g. the value the pill shows), for end-to-end tests. */
  testId?: string;
  attrs?: DataAttrs;
}) {
  return (
    <span
      data-testid={testId}
      {...attrs}
      title={title}
      className={cx(
        "inline-flex shrink-0 items-center whitespace-nowrap rounded-full font-medium leading-none ring-1 ring-inset",
        size === "sm" ? "h-5 gap-1 px-1.5 text-[11px]" : "h-[22px] gap-1.5 px-2 text-[11.5px]",
        PILL_TONE[tone],
        className,
      )}
    >
      {(dot || pulse) && <span className={cx("h-1.5 w-1.5 rounded-full", DOT_TONE[tone], pulse && "dot-pulse")} />}
      {children}
    </span>
  );
}

const ACTIVE = new Set(["transcribing", "evaluating", "running", "received"]);
export const isActiveStatus = (s: string | undefined | null) => !!s && ACTIVE.has(s);

const STATUS_LABEL: Record<string, string> = {
  transcribing: "Transcribing",
  evaluating: "Scoring",
  running: "Running",
  completed: "Completed",
  failed: "Processing error",
  received: "Waiting", // to be scored
  stored: "Not scored", // kept without scoring (evaluate=false, or nothing to score): done
};

export function StatusPill({ status, testId = "status-pill" }: { status: string; testId?: string }) {
  const label = STATUS_LABEL[status] ?? status;
  const t = { testId, attrs: { "data-status": status } };
  if (status === "failed") return <Pill tone="grey" dot {...t}>{label}</Pill>; // neutral: not a verdict
  if (status === "completed") return <Pill tone="grey" {...t}>{label}</Pill>;
  if (isActiveStatus(status)) return <Pill tone="blue" pulse {...t}>{label}</Pill>;
  return <Pill tone="grey" {...t}>{label}</Pill>;
}

export const unscoredText = (n: number) => `${n} ${n === 1 ? "metric" : "metrics"} could not be scored`;

/** Call-level verdict: passed / failed / incomplete (a metric with a pass rule errored, none failed) / not scored;
 * a call whose processing crashed shows as "Processing error", like StatusPill. */
/** `notScored`: the list's metrics_not_scored; a pass with metrics not scored yet reads "Passed · partial". It gives no
 * "X of Y passed": metrics_scored also counts Observational metrics that failed. */
/** `data-verdict` on the pill (testId, default `verdict-pill`): passed, failed, incomplete, not_scored,
 * processing_error, or pending (still scoring, shown as a dash); a partial pass adds `data-partial="true"`. */
/** `pending`: the call is being scored or waits for it (Calls.callIsScoring). */
export function VerdictPill({
  success,
  status,
  pending,
  unscored,
  notScored,
  testId = "verdict-pill",
}: {
  success: boolean | null | undefined;
  status?: string;
  pending?: boolean;
  unscored?: number | null;
  notScored?: number;
  testId?: string;
}) {
  const t = (verdict: string, partial?: boolean) => ({ testId, attrs: { "data-verdict": verdict, "data-partial": partial ? "true" : undefined } });
  if (status === "failed") return <Pill tone="grey" dot {...t("processing_error")}>Processing error</Pill>; // neutral: not a verdict
  if (pending && (success === null || success === undefined))
    return (
      <span data-testid={testId} data-verdict="pending" className="text-zinc-400">
        –
      </span>
    );
  if (success === true && notScored) {
    const of = `${notScored} ${notScored === 1 ? "metric" : "metrics"} not scored yet`;
    return (
      <Pill tone="green" dot title={of} className="relative" {...t("passed", true)}>
        Passed · partial<span className="sr-only">: {of}</span>
      </Pill>
    );
  }
  if (success === true) return <Pill tone="green" dot {...t("passed")}>Passed</Pill>;
  if (success === false) return <Pill tone="red" dot {...t("failed")}>Failed</Pill>;
  if (unscored) return <Pill tone="amber" title={`${unscoredText(unscored)}: neither passed nor failed`} {...t("incomplete")}>Incomplete</Pill>;
  return <Pill tone="grey" {...t("not_scored")}>Not scored</Pill>;
}

/** `data-result` on the pill (testId, default `score-pill`): pass, fail, error, not_applicable or info. */
export function ScorePill({ status, passed, testId = "score-pill" }: { status: string; passed: boolean | null | undefined; testId?: string }) {
  const t = (result: string) => ({ testId, attrs: { "data-result": result } });
  if (status === "error") return <Pill tone="amber" dot {...t("error")}>Error</Pill>;
  if (status === "not_applicable") return <Pill tone="grey" {...t("not_applicable")}>N/A</Pill>;
  if (passed === true) return <Pill tone="green" dot {...t("pass")}>Pass</Pill>;
  if (passed === false) return <Pill tone="red" dot {...t("fail")}>Fail</Pill>;
  return <Pill tone="grey" title="Informational: this metric has no pass rule" {...t("info")}>Info</Pill>;
}

export function ErrorNote({ error, className }: { error: unknown; className?: string }) {
  if (!error) return null;
  const text = typeof error === "string" ? error : errorText(error);
  if (!text) return null;
  return (
    <div role="alert" data-testid="error-note" className={cx("flex items-start gap-2 rounded-md border border-red-200 bg-red-50 px-2.5 py-2 text-[12.5px] leading-snug text-red-800", className)}>
      <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
      <span className="min-w-0 whitespace-pre-wrap break-words">{text}</span>
    </div>
  );
}

export function Notice({
  tone = "grey",
  children,
  className,
  icon: Icon,
  testId,
}: {
  tone?: "grey" | "amber" | "green" | "blue";
  children: ReactNode;
  className?: string;
  icon?: IconType;
  testId?: string;
}) {
  const tones = {
    grey: "border-zinc-200 bg-zinc-50 text-zinc-700",
    amber: "border-amber-200 bg-amber-50 text-amber-900",
    green: "border-emerald-200 bg-emerald-50 text-emerald-800",
    blue: "border-sky-200 bg-sky-50 text-sky-900",
  };
  return (
    <div data-testid={testId} className={cx("flex items-start gap-2 rounded-md border px-2.5 py-2 text-[12.5px] leading-snug", tones[tone], className)}>
      {Icon && <Icon className="mt-0.5 h-3.5 w-3.5 shrink-0" />}
      <div className="min-w-0">{children}</div>
    </div>
  );
}

export function EmptyState({
  icon: Icon,
  title,
  accent,
  children,
  action,
  compact,
  testId = "empty-state",
}: {
  icon?: IconType;
  title: string;
  accent?: string;
  children?: ReactNode;
  action?: ReactNode;
  /** Less padding and a smaller title, for an empty list inside a card. */
  compact?: boolean;
  testId?: string;
}) {
  return (
    <div data-testid={testId} className={cx("flex flex-col items-center px-6 text-center", compact ? "py-7" : "py-12")}>
      {Icon && (
        <div className="mb-3 flex h-9 w-9 items-center justify-center rounded-lg border border-line bg-zinc-50 text-zinc-500">
          <Icon className="h-4 w-4" />
        </div>
      )}
      <div className={cx("font-semibold tracking-[-0.02em] text-ink", compact ? "text-[14px]" : "text-[16px]")}>
        {title}
        {/* a real space, so a screen reader does not run the two together */}
        {accent && (
          <>
            {" "}
            <span className="font-normal text-zinc-500">{accent}</span>
          </>
        )}
      </div>
      {children && <div className="mt-1 max-w-md text-[13px] leading-relaxed text-zinc-500">{children}</div>}
      {action && <div className="mt-4 flex items-center gap-2">{action}</div>}
    </div>
  );
}

export function Loading({ label = "Loading" }: { label?: string }) {
  return (
    <div role="status" className="flex items-center justify-center gap-2 py-14 text-[12.5px] text-zinc-400">
      <Spinner className="h-3.5 w-3.5 text-zinc-400" /> {label}…
    </div>
  );
}

export function Skeleton({ className, style }: { className?: string; style?: CSSProperties }) {
  return <span aria-hidden className={cx("skeleton h-3", className)} style={style} />;
}

/** Placeholder rows for a table or list while it loads. Fills the same space the rows will. */
export function TableSkeleton({ rows = 6, columns = 5, className }: { rows?: number; columns?: number; className?: string }) {
  const widths = ["68%", "42%", "55%", "34%", "48%", "60%", "38%"];
  return (
    <div role="status" aria-label="Loading" className={cx("w-full", className)}>
      <div className="flex h-9 items-center gap-6 border-b border-line bg-zinc-50 px-3.5">
        {Array.from({ length: columns }).map((_, c) => (
          <Skeleton key={c} className="h-2.5 flex-1 opacity-70" style={{ maxWidth: c === 0 ? 120 : 80 }} />
        ))}
      </div>
      {Array.from({ length: rows }).map((_, r) => (
        <div key={r} className="flex h-11 items-center gap-6 border-b border-zinc-100 px-3.5 last:border-b-0">
          {Array.from({ length: columns }).map((_, c) => (
            <span key={c} className="flex-1">
              <Skeleton style={{ width: widths[(r + c * 3) % widths.length], animationDelay: `${r * 60}ms` }} />
            </span>
          ))}
        </div>
      ))}
    </div>
  );
}

/** A route id from the URL as a positive whole number, or null for anything else ("0", "abc", "1.5", "-3"). A page
 * shows <NotFoundState> for null instead of asking the server, which would leave it loading or show a raw error. */
export function parseRouteId(raw: string | undefined | null): number | null {
  if (!raw || !/^[1-9][0-9]{0,14}$/.test(raw)) return null;
  return Number(raw);
}

/** The id in the URL names nothing: say so plainly and link back to the section's list. No retry, it cannot help.
 * `compact` is for a part of a page (a card): no page heading and the tab title is left alone. */
export function NotFoundState({
  what,
  message,
  back,
  compact,
}: {
  what?: string;
  message?: ReactNode;
  back?: { to: string; label: string };
  compact?: boolean;
}) {
  const { pathname } = useLocation();
  const section = sectionOf(pathname);
  const link = back ?? (section && section.path !== pathname ? { to: section.path, label: `Back to ${section.label}` } : { to: "/", label: "Go to the overview" });
  const heading = what ? `${what} not found` : "Not found";
  const appName = useAppName();
  useEffect(() => {
    if (!compact) document.title = titleFor(pathname, appName, heading);
  }, [compact, pathname, appName, heading]);
  const Heading = compact ? "div" : "h1";
  return (
    <div role="status" data-testid="not-found" className={cx("px-6 text-center", compact ? "py-8" : "py-20")}>
      {!compact && <div className="kicker mb-2">404</div>}
      <Heading className={cx("font-semibold tracking-[-0.03em] text-ink", compact ? "text-[15px]" : "text-[20px]")}>{heading}</Heading>
      <p className="mx-auto mt-1.5 max-w-md text-zinc-500">
        {message ?? `There is no ${what ? what.toLowerCase() : "page"} at this address. It may have been deleted, or it belongs to another project.`}
      </p>
      <Link to={link.to} className="mt-3 inline-flex items-center gap-0.5 text-link hover:underline">
        <ChevronLeft className="h-3.5 w-3.5" />
        {link.label}
      </Link>
    </div>
  );
}

export const isNotFound = (error: unknown) => error instanceof ApiError && error.status === 404;

/** Renders loading and error states for a query, then the data. Pass `skeleton` to show it instead of the spinner while loading.
 * A 404 shows `notFound` (default: a generic <NotFoundState>) and no "Try again". */
/** The results cannot be read right now: said calmly, as the page asks again by itself. `shownFrom`: when the data that is
 * still on the page was read. */
function AwayNote({ error, shownFrom }: { error: unknown; shownFrom?: number }) {
  const said = errorText(error).replace(/\s*Try again in a moment\.$/, "");
  return (
    <div className="p-2" role="status">
      <Notice tone="amber" testId="results-away">
        {said} {shownFrom ? `What you see is from ${new Date(shownFrom).toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" })}. ` : ""}This page tries again by itself.
      </Notice>
    </div>
  );
}

export function QueryState<T>({
  query,
  children,
  label,
  skeleton,
  notFound,
}: {
  query: UseQueryResult<T>;
  children: (data: T) => ReactNode;
  label?: string;
  skeleton?: ReactNode;
  notFound?: ReactNode;
}) {
  // while it is asked again the query has no error: the last one is kept, or the note would flicker
  const away = useRef<unknown>(null);
  if (query.isError) away.current = isAway(query.error) ? query.error : null;
  else if (query.isSuccess && !query.isPlaceholderData) away.current = null;
  if (query.data !== undefined && !(away.current && query.isPlaceholderData)) {
    return (
      <>
        {query.isError && !!away.current && <AwayNote error={away.current} shownFrom={query.dataUpdatedAt} />}
        {children(query.data)}
      </>
    );
  }
  if (away.current) return <AwayNote error={away.current} />;
  if (query.isError && isNotFound(query.error)) {
    return <>{notFound ?? <NotFoundState compact message={`${errorText(query.error).replace(/\.$/, "")}. It may have been deleted, or it belongs to another project.`} />}</>;
  }
  if (query.isError) {
    return (
      <div className="p-3.5">
        <ErrorNote error={query.error} />
        <Button size="sm" className="mt-2" data-testid="query-retry" onClick={() => query.refetch()}>
          Try again
        </Button>
      </div>
    );
  }
  return skeleton ? <>{skeleton}</> : <Loading label={label} />;
}

const FOCUSABLE = 'a[href], button:not([disabled]), input:not([disabled]):not([type="hidden"]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"]), [contenteditable="true"]';

function focusablesIn(node: HTMLElement): HTMLElement[] {
  return Array.from(node.querySelectorAll<HTMLElement>(FOCUSABLE)).filter((el) => el.getClientRects().length > 0);
}

/** Open dialogs, innermost last: only the top one handles Escape and keeps focus. */
const openDialogs: HTMLElement[] = [];

/**
 * A dialog over a scrim. Focus moves inside on open (an autofocused control, else the first form field, else the
 * dialog itself), Tab and Shift+Tab cycle inside it, Escape closes it, and focus returns to what had it before.
 */
export function Modal({
  open,
  onClose,
  title,
  subtitle,
  children,
  footer,
  width = "max-w-lg",
  testId,
}: {
  open: boolean;
  onClose: () => void;
  title: ReactNode;
  subtitle?: ReactNode;
  children: ReactNode;
  footer?: ReactNode;
  width?: string;
  /** `data-testid` on the dialog; its close button gets `<testId>-close`. */
  testId?: string;
}) {
  const id = useId();
  const panel = useRef<HTMLDivElement>(null);
  // Callers pass a new onClose each render; a ref keeps the effect (and its focus handling) to open and close only.
  const closeRef = useRef(onClose);
  closeRef.current = onClose;
  useEffect(() => {
    const node = panel.current;
    if (!open || !node) return;
    const before = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    openDialogs.push(node);
    if (!node.contains(document.activeElement)) {
      const body = node.querySelector<HTMLElement>("[data-modal-body]");
      const auto = node.querySelector<HTMLElement>("[autofocus], [data-autofocus]");
      const field = body ? focusablesIn(body).find((el) => el.matches("input, select, textarea")) : undefined;
      (auto ?? field ?? node).focus();
    }
    const onKey = (e: KeyboardEvent) => {
      if (openDialogs[openDialogs.length - 1] !== node) return;
      if (e.key === "Escape") {
        e.stopPropagation();
        closeRef.current();
        return;
      }
      if (e.key !== "Tab") return;
      const items = focusablesIn(node);
      if (items.length === 0) {
        e.preventDefault();
        node.focus();
        return;
      }
      const first = items[0];
      const last = items[items.length - 1];
      const at = document.activeElement;
      if (e.shiftKey && (at === first || at === node || !node.contains(at))) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && (at === last || !node.contains(at))) {
        e.preventDefault();
        first.focus();
      }
    };
    // Focus that lands outside (a click on the page behind is caught by the scrim, but scripts can move it) comes back.
    const onFocusIn = (e: FocusEvent) => {
      if (openDialogs[openDialogs.length - 1] === node && e.target instanceof Node && !node.contains(e.target)) node.focus();
    };
    document.addEventListener("keydown", onKey);
    document.addEventListener("focusin", onFocusIn);
    const prev = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      document.removeEventListener("keydown", onKey);
      document.removeEventListener("focusin", onFocusIn);
      document.body.style.overflow = prev;
      const at = openDialogs.indexOf(node);
      if (at >= 0) openDialogs.splice(at, 1);
      if (before && before.isConnected) before.focus();
    };
  }, [open]);
  if (!open) return null;
  return (
    <div className="fixed inset-0 z-50 flex items-start justify-center overflow-y-auto bg-scrim px-4 py-[8vh]" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div
        ref={panel}
        role="dialog"
        data-testid={testId}
        aria-modal="true"
        aria-labelledby={`${id}-title`}
        aria-describedby={subtitle ? `${id}-subtitle` : undefined}
        tabIndex={-1}
        className={cx("pop w-full !rounded-2xl outline-none", width)}
      >
        <header className="flex items-start justify-between gap-3 border-b border-line px-4 py-3">
          <div className="min-w-0">
            <h2 id={`${id}-title`} className="text-[14px] font-semibold text-ink">
              {title}
            </h2>
            {subtitle && (
              <p id={`${id}-subtitle`} className="mt-0.5 text-[12.5px] text-zinc-500">
                {subtitle}
              </p>
            )}
          </div>
          <IconButton icon={X} label="Close" onClick={onClose} data-testid={testId ? `${testId}-close` : undefined} />
        </header>
        <div data-modal-body className="px-4 py-3.5">
          {children}
        </div>
        {footer && <footer className="flex items-center justify-end gap-2 rounded-b-xl border-t border-line bg-zinc-50 px-4 py-2.5">{footer}</footer>}
      </div>
    </div>
  );
}

export interface TabDef<T extends string> {
  id: T;
  label: ReactNode;
  count?: number | null;
}

/** `testId` goes on the tab list; each tab gets `<testId>-<id>`. */
export function Tabs<T extends string>({ tabs, value, onChange, className, testId }: { tabs: TabDef<T>[]; value: T; onChange: (id: T) => void; className?: string; testId?: string }) {
  return (
    <div className={cx("flex w-fit max-w-full flex-wrap items-center gap-0.5 rounded-xl border border-line bg-zinc-100 p-[3px]", className)} role="tablist" data-testid={testId}>
      {tabs.map((t) => (
        <button
          key={t.id}
          role="tab"
          data-testid={testId ? `${testId}-${t.id}` : undefined}
          type="button"
          aria-selected={value === t.id}
          onClick={() => onChange(t.id)}
          className={cx(
            "inline-flex h-7 items-center gap-1.5 rounded-md px-3 text-[13px] font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-500",
            value === t.id ? "bg-panel font-semibold text-accent-600 shadow-sm" : "text-zinc-600 hover:text-ink",
          )}
        >
          {t.label}
          {t.count !== undefined && t.count !== null && <span className={cx("rounded-full px-1.5 text-[11.5px] tabular-nums", value === t.id ? "bg-accent-50 text-link" : "bg-zinc-200 text-zinc-600")}>{t.count}</span>}
        </button>
      ))}
    </div>
  );
}

/** The text a browser would not copy (a plain HTTP page has no clipboard), selected and ready to copy by hand. */
function ManualCopy({ text, onClose }: { text: string; onClose: () => void }) {
  const rows = text.split("\n").reduce((n, line) => n + Math.max(1, Math.ceil(line.length / 52)), 0); // wrapped lines too
  // in the body: a table or a sticky panel around the button would clip it. The dialog focuses the text itself (no
  // autoFocus, which would run first and make the dialog return focus to the text instead of to the button)
  return createPortal(
    <Modal open onClose={onClose} testId="manual-copy" title="Copy this by hand" subtitle="This browser did not allow copying. The text below is selected: press Ctrl+C, or ⌘C on a Mac.">
      <textarea
        readOnly
        data-testid="manual-copy-text"
        aria-label="Text to copy"
        value={text}
        rows={Math.min(12, Math.max(2, rows))}
        onFocus={(e) => e.currentTarget.select()}
        className="ctl ctl-mono scroll-thin resize-y break-all"
      />
    </Modal>,
    document.body,
  );
}

/** Copying for a button: `copied` holds for a moment after it worked; render `manual` beside the button, which shows
 * the text to select when the browser refused. */
export function useCopy(): { copied: boolean; copy: (text: string, button: HTMLElement) => Promise<void>; manual: ReactNode } {
  const [copied, setCopied] = useState(false);
  const [refused, setRefused] = useState<string | null>(null);
  const timer = useRef<number | undefined>(undefined);
  useEffect(() => () => window.clearTimeout(timer.current), []);
  const copy = async (text: string, button: HTMLElement) => {
    if (!(await copyText(text))) {
      button.focus(); // Safari does not focus a clicked button; the dialog returns focus to what had it
      setRefused(text);
      return;
    }
    setCopied(true);
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => setCopied(false), 1800);
  };
  return { copied, copy, manual: refused !== null && <ManualCopy text={refused} onClose={() => setRefused(null)} /> };
}

export function CopyButton({ text, label = "Copy", size = "sm", testId }: { text: string; label?: string; size?: ButtonSize; testId?: string }) {
  const { copied, copy, manual } = useCopy();
  return (
    <>
      <Button size={size} icon={copied ? Check : Copy} data-testid={testId} onClick={(e) => copy(text, e.currentTarget)}>
        {copied ? "Copied" : label}
      </Button>
      {manual}
    </>
  );
}

/** Two-step destructive button: the first click arms it, the second confirms. */
export function ConfirmButton({
  onConfirm,
  children,
  confirmLabel = "Click again to confirm",
  busy,
  variant = "danger",
  size = "md",
  icon,
  disabled,
  title,
  stableWidth,
  armedMs = 6000,
  testId,
}: {
  onConfirm: () => void;
  children: ReactNode;
  confirmLabel?: string;
  busy?: boolean;
  variant?: ButtonVariant;
  size?: ButtonSize;
  icon?: IconType;
  disabled?: boolean;
  /** Hover text, e.g. why the button is disabled. */
  title?: string;
  /** Keep one width, armed or not (the wider label's), so neighbouring buttons never move under the cursor. */
  stableWidth?: boolean;
  /** How long the armed state lasts before it disarms, in ms. */
  armedMs?: number;
  /** `data-testid` on the button, which also carries `data-armed`. */
  testId?: string;
}) {
  const [armed, setArmed] = useState(false);
  useEffect(() => {
    if (!armed) return;
    const t = window.setTimeout(() => setArmed(false), armedMs); // time to read the question and move to it
    return () => window.clearTimeout(t);
  }, [armed, armedMs]);
  return (
    <Button
      variant={variant}
      size={size}
      icon={icon}
      busy={busy}
      disabled={disabled}
      title={title}
      data-testid={testId}
      data-armed={armed ? "true" : "false"}
      className={armed ? "!border-red-500 !bg-red-500 !text-canvas" : undefined}
      onClick={(e) => {
        e.stopPropagation();
        if (armed) {
          setArmed(false);
          onConfirm();
        } else setArmed(true);
      }}
    >
      {stableWidth ? (
        // both labels in one grid cell: the button is as wide as the wider one, armed or not; the hidden one is not read
        <span className="inline-grid text-center">
          <span className={cx("col-start-1 row-start-1", armed && "invisible")} aria-hidden={armed || undefined}>
            {children}
          </span>
          <span className={cx("col-start-1 row-start-1", !armed && "invisible")} aria-hidden={!armed || undefined}>
            {confirmLabel}
          </span>
        </span>
      ) : armed ? (
        confirmLabel
      ) : (
        children
      )}
    </Button>
  );
}

export function CodeBlock({ children, className, wrap = true, testId }: { children: ReactNode; className?: string; wrap?: boolean; testId?: string }) {
  return (
    <pre data-testid={testId} className={cx("scroll-thin overflow-auto rounded-md border border-line bg-zinc-50 p-2.5 font-mono text-[12px] leading-relaxed text-zinc-800", wrap && "whitespace-pre-wrap break-words", className)}>
      {children}
    </pre>
  );
}

export function Stat({ label, value, sub }: { label: string; value: ReactNode; sub?: ReactNode }) {
  return (
    <div className="min-w-0">
      <div className="kicker">{label}</div>
      <div className="mt-1 truncate text-[14px] font-medium tabular-nums text-ink">{value}</div>
      {sub && <div className="text-[12px] text-zinc-500">{sub}</div>}
    </div>
  );
}

export interface StatItem {
  label: string;
  value: ReactNode;
  caption?: ReactNode;
  /** Colour the value only when it carries a verdict. */
  tone?: "good" | "bad" | "warn";
  to?: string;
  /** A second link on part of the caption (e.g. "2 incomplete" under Scored); the rest of the tile opens `to`. */
  captionLink?: { to: string; text: ReactNode; title?: string };
  testId?: string;
}

export function StatGroup({ items, className }: { items: StatItem[]; className?: string }) {
  return (
    <div
      className={cx(
        "stat-bar grid",
        // Even rows at every width: four tiles go 2 + 2 before they go 4 across, so no cell is left empty.
        items.length === 4 ? "grid-cols-2 xl:grid-cols-4" : items.length === 3 ? "grid-cols-1 sm:grid-cols-3" : items.length === 2 ? "grid-cols-2" : undefined,
        className,
      )}
      style={items.length > 4 || items.length === 1 ? { gridTemplateColumns: "repeat(auto-fit, minmax(160px, 1fr))" } : undefined}
    >
      {items.map((it) => {
        const body = (
          <>
            <div className="kicker">{it.label}</div>
            <div
              className={cx(
                "font-display mt-2 truncate text-[30px] font-semibold leading-none tracking-[-0.03em] tabular-nums",
                it.tone === "good" ? "text-emerald-600" : it.tone === "bad" ? "text-red-600" : it.tone === "warn" ? "text-amber-700" : "text-ink",
              )}
            >
              {it.value}
            </div>
            {(it.caption || it.captionLink) && (
              // on a phone the caption wraps instead of being cut off; wider, a plain caption stays on one line
              <div className={cx("mt-1.5 text-[12px] text-zinc-500", it.captionLink ? "leading-snug" : "leading-snug sm:truncate")}>
                {it.caption}
                {it.captionLink && (
                  <>
                    {it.caption ? " · " : ""}
                    <Link to={it.captionLink.to} title={it.captionLink.title} className="relative z-10 font-medium text-link hover:underline">
                      {it.captionLink.text}
                    </Link>
                  </>
                )}
              </div>
            )}
          </>
        );
        // two links in one tile cannot nest: the tile's own link covers it and the caption's sits above it
        if (it.captionLink) {
          return (
            <div key={it.label} data-testid={it.testId} className="relative min-w-0 px-4 py-3.5 transition-colors hover:bg-zinc-50">
              {it.to && <Link to={it.to} className="absolute inset-0 focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-accent-500" aria-label={typeof it.value === "string" ? `${it.label}: ${it.value}` : it.label} />}
              {body}
            </div>
          );
        }
        return it.to ? (
          // an inset focus ring: the group's overflow-hidden would clip an outline drawn outside the tile
          <Link key={it.label} to={it.to} data-testid={it.testId} className="min-w-0 px-4 py-3.5 transition-colors hover:bg-zinc-50 focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-accent-500">
            {body}
          </Link>
        ) : (
          <div key={it.label} data-testid={it.testId} className="min-w-0 px-4 py-3.5">
            {body}
          </div>
        );
      })}
    </div>
  );
}

/** Long ids cut in the middle, so the distinctive end stays visible; the full text is the tooltip. */
export function MidTruncate({ text, tail = 6, className, title }: { text: string; tail?: number; className?: string; title?: string }) {
  const cut = text.length > tail + 4;
  return (
    <span className={cx("flex min-w-0 max-w-full", className)} title={title ?? text}>
      <span className="min-w-0 truncate">{cut ? text.slice(0, -tail) : text}</span>
      {cut && <span className="shrink-0">{text.slice(-tail)}</span>}
    </span>
  );
}

/** A search box with a leading icon, the same height as the other controls. */
export function SearchInput({ className, ...rest }: InputHTMLAttributes<HTMLInputElement>) {
  return (
    <div className={cx("relative", className)}>
      <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-zinc-400" />
      <input type="search" className="ctl !pl-8" {...rest} />
    </div>
  );
}
