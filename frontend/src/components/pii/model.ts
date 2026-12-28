// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// The PII settings draft: how a saved policy becomes what the page edits, and back.
import type { components } from "../../lib/api.gen";

export type View = components["schemas"]["PiiPolicyView"];
export type Policy = components["schemas"]["PiiPolicyIn"];
export type Previewed = components["schemas"]["PiiPreviewed"];
export type Pattern = components["schemas"]["PiiCustomPattern"];
export type PhraseRule = components["schemas"]["PiiContextRule"];
export type AnyRule = { kind: "format"; rule: Pattern } | { kind: "phrase"; rule: PhraseRule };
type TypeValue = NonNullable<Policy["types"]>[string];

export const MAX_RULES = 50;

export interface Draft {
  types: Record<string, TypeValue>;
  patterns: Pattern[];
  rules: PhraseRule[];
  terms: string[];
  useDefaultOrgs: boolean;
  hints: Record<string, string>;
}

/** The page has no presets: a saved preset's choices become the project's own, so saving changes nothing. */
export function toDraft(view: View): Draft {
  const p = view.policy as Policy;
  const preset = view.presets.find((x) => x.id === p.preset)?.types ?? {};
  return {
    types: { ...(preset as Record<string, TypeValue>), ...p.types },
    patterns: p.custom_patterns ?? [],
    rules: p.context_rules ?? [],
    terms: p.allowlist?.terms ?? [],
    useDefaultOrgs: p.allowlist?.use_default_orgs ?? true,
    hints: p.key_hints ?? {},
  };
}

export function toPolicy(d: Draft): Policy {
  return {
    preset: "default",
    types: d.types,
    custom_patterns: d.patterns,
    context_rules: d.rules,
    allowlist: { terms: d.terms, use_default_orgs: d.useDefaultOrgs },
    key_hints: d.hints,
  };
}

export function isMasked(view: View, draft: Draft, name: string): boolean {
  const own = draft.types[name];
  if (own) return (typeof own === "string" ? own : own.action) === "mask";
  return view.types.find((t) => t.name === name)?.action !== "keep";
}

export function setMasked(view: View, draft: Draft, name: string, mask: boolean): Draft {
  const action = mask ? "mask" : "keep";
  const types = { ...draft.types };
  const old = types[name];
  const untouched = !(name in toDraft(view).types) && action === (view.types.find((t) => t.name === name)?.action ?? "mask");
  if (old && typeof old !== "string") types[name] = { ...old, action };
  else if (untouched) delete types[name];
  else types[name] = action;
  return { ...draft, types };
}

export const rulesOf = (d: Draft): AnyRule[] => [
  ...d.patterns.map((rule): AnyRule => ({ kind: "format", rule })),
  ...d.rules.map((rule): AnyRule => ({ kind: "phrase", rule })),
];

const isBuiltIn = (view: View, tag: string) => view.types.some((t) => t.name === tag && t.group !== "Custom");

/** Drops the on/off choice of a custom tag that no rule or field hint uses any more. */
function prune(view: View, d: Draft, tag: string): Draft {
  const used = rulesOf(d).some((r) => r.rule.type === tag) || Object.values(d.hints).includes(tag);
  if (used || isBuiltIn(view, tag)) return d;
  const types = { ...d.types };
  delete types[tag];
  return { ...d, types };
}

/** Adds (`previous` undefined), replaces, or removes (`next` undefined) one rule. */
export function changeRule(view: View, d: Draft, previous: AnyRule | undefined, next: AnyRule | undefined): Draft {
  const swap = <T,>(list: T[], kind: AnyRule["kind"]): T[] => {
    const added = next?.kind === kind ? [next.rule as T] : [];
    const at = previous?.kind === kind ? list.indexOf(previous.rule as T) : -1;
    if (at < 0) return [...list, ...added];
    return [...list.slice(0, at), ...added, ...list.slice(at + 1)];
  };
  let out: Draft = { ...d, patterns: swap(d.patterns, "format"), rules: swap(d.rules, "phrase") };
  // a renamed custom tag keeps its on/off choice, which must never switch off a built-in detector
  if (previous && next && previous.rule.type !== next.rule.type && d.types[previous.rule.type] && !isBuiltIn(view, next.rule.type)) {
    out = setMasked(view, out, next.rule.type, isMasked(view, d, previous.rule.type));
  }
  return previous ? prune(view, out, previous.rule.type) : out;
}

export function tagFromName(name: string): string {
  return name.toUpperCase().replace(/[^A-Z0-9]+/g, "_").replace(/^[^A-Z]+/, "").slice(0, 32).replace(/_+$/, "");
}

export const TAG_PATTERN = /^[A-Z][A-Z0-9_]{1,31}$/;

export function detectorLabel(model: string): string {
  if (model === "rules") return "Rules only (dev)";
  if (/chitragupta/i.test(model)) return "Banking default (Chitragupta)";
  return model === "unavailable" ? "Unavailable" : model;
}

/** A value the expression accepts, for the simple expressions people write for IDs; otherwise a made-up loan ID. */
export function exampleFor(pattern: string): string {
  const fill = (chars: string, count: string | undefined) => chars.repeat(3).slice(0, Number(count ?? 1));
  const guess = pattern
    .replace(/\\b|\^|\$/g, "")
    .replace(/\\d(?:\{(\d+)(?:,\d*)?\}|\+)?/g, (m, n) => fill("482910", m.endsWith("+") ? "6" : n))
    .replace(/\[A-Z\](?:\{(\d+)(?:,\d*)?\}|\+)?/g, (_, n) => fill("QXZTKM", n))
    .replace(/\\([-./])/g, "$1");
  try {
    return new RegExp(`^(?:${pattern})$`).test(guess) ? guess : "LN-482910";
  } catch {
    return "LN-482910";
  }
}
