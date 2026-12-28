// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
import { type KeyboardEvent, useMemo, useRef } from "react";
import { cx } from "./ui";

/** A monospace textarea with line numbers and Tab indentation; Shift+Tab moves to the control before it. */
export function CodeEditor({
  value,
  onChange,
  rows = 16,
  placeholder,
  className,
  ariaLabel,
  testId,
}: {
  value: string;
  onChange: (v: string) => void;
  rows?: number;
  placeholder?: string;
  className?: string;
  ariaLabel?: string;
  testId?: string;
}) {
  const ref = useRef<HTMLTextAreaElement | null>(null);
  const gutter = useRef<HTMLDivElement | null>(null);
  const lines = useMemo(() => Math.max(value.split("\n").length, rows), [value, rows]);

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    // Shift+Tab is left alone: without it a keyboard user could not get out of the editor
    if (e.key !== "Tab" || e.shiftKey || e.metaKey || e.ctrlKey || e.altKey) return;
    e.preventDefault();
    const el = e.currentTarget;
    const { selectionStart: s, selectionEnd: en } = el;
    const next = value.slice(0, s) + "    " + value.slice(en);
    onChange(next);
    requestAnimationFrame(() => {
      el.selectionStart = el.selectionEnd = s + 4;
    });
  };

  return (
    <div className={cx("flex overflow-hidden rounded-md border border-zinc-300 bg-panel focus-within:border-accent-500 focus-within:ring-2 focus-within:ring-accent-100", className)}>
      <div ref={gutter} aria-hidden className="select-none overflow-hidden border-r border-zinc-200 bg-zinc-50 py-2 pl-2 pr-1.5 text-right font-mono text-[12px] leading-[1.6] text-zinc-400" style={{ height: `calc(${rows} * 1.6 * 12px + 16px)` }}>
        {Array.from({ length: lines }, (_, i) => (
          <div key={i}>{i + 1}</div>
        ))}
      </div>
      <textarea
        ref={ref}
        data-testid={testId}
        aria-label={ariaLabel}
        value={value}
        placeholder={placeholder}
        spellCheck={false}
        autoCapitalize="off"
        autoCorrect="off"
        wrap="off"
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={onKeyDown}
        onScroll={(e) => {
          if (gutter.current) gutter.current.scrollTop = e.currentTarget.scrollTop;
        }}
        className="scroll-thin min-w-0 flex-1 resize-none overflow-auto whitespace-pre bg-panel px-2.5 py-2 font-mono text-[12px] leading-[1.6] text-ink outline-none placeholder:text-zinc-400"
        style={{ height: `calc(${rows} * 1.6 * 12px + 16px)` }}
      />
    </div>
  );
}
