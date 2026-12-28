// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
export function mmss(seconds: number | null | undefined): string {
  const s = Math.max(0, Math.floor(Number(seconds) || 0));
  const m = Math.floor(s / 60);
  return `${String(m).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

/** "01:23" or "1:23" -> seconds; null when it is not a timestamp. */
export function parseTimestamp(ts: string | null | undefined): number | null {
  if (!ts) return null;
  const m = /^\s*\[?(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)\]?\s*$/.exec(ts);
  if (!m) return null;
  return (Number(m[1] || 0) * 60 + Number(m[2])) * 60 + Number(m[3]);
}

export function fmtDuration(seconds: number | null | undefined): string {
  const s = Number(seconds) || 0;
  if (s <= 0) return "–";
  if (s < 60) return `${s.toFixed(s < 10 ? 1 : 0)}s`;
  const m = Math.floor(s / 60);
  return `${m}m ${String(Math.round(s % 60)).padStart(2, "0")}s`;
}

export function fmtMs(ms: number | null | undefined): string {
  if (ms === null || ms === undefined || Number.isNaN(Number(ms))) return "–";
  const n = Number(ms);
  if (n >= 10_000) return `${(n / 1000).toFixed(1)} s`;
  return `${Math.round(n).toLocaleString()} ms`;
}

/** A reply time as people say it: "850 ms", "1.8 s". */
export function fmtReply(ms: number): string {
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`;
}

export function fmtPct(fraction: number | null | undefined, digits = 0): string {
  if (fraction === null || fraction === undefined) return "–";
  return `${(fraction * 100).toFixed(digits)}%`;
}

export function fmtNumber(n: number | null | undefined, digits = 2): string {
  if (n === null || n === undefined || Number.isNaN(Number(n))) return "–";
  const v = Number(n);
  if (Number.isInteger(v)) return v.toLocaleString();
  return v.toLocaleString(undefined, { maximumFractionDigits: digits });
}

/** "Dec 9 12:10", in the browser's time zone or in `timeZone` (an IANA name) when one is given; a name the browser does
 * not know is read as no name, as the date filter (`dayBoundsIn`) reads it. */
export function fmtDateTime(iso: string | null | undefined, timeZone?: string): string {
  if (!iso) return "–";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "–";
  const write = (zone?: string) => {
    const year = (x: Date) => Number(x.toLocaleDateString("en-US", { year: "numeric", timeZone: zone }));
    const date = d.toLocaleDateString(undefined, { month: "short", day: "numeric", year: year(d) === year(new Date()) ? undefined : "numeric", timeZone: zone });
    const time = d.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit", hour12: false, timeZone: zone });
    return `${date} ${time}`;
  };
  try {
    return write(timeZone);
  } catch {
    return write();
  }
}

const dayFormats = new Map<string, Intl.DateTimeFormat>();

/** The date (YYYY-MM-DD) the clock in `timeZone` shows at instant `ms`. */
function dayAt(ms: number, timeZone: string): string {
  let f = dayFormats.get(timeZone);
  if (!f) dayFormats.set(timeZone, (f = new Intl.DateTimeFormat("en-CA", { timeZone, year: "numeric", month: "2-digit", day: "2-digit" })));
  return f.format(new Date(ms));
}

/** The first instant on which the clock in `timeZone` shows day y-m-d. Where the clocks jump forward at midnight
 * (Santiago: 23:59 is followed by 01:00) there is no 00:00, and the day starts at the jump, not before it. */
const startOfDay = (y: number, m: number, d: number, timeZone: string): number => {
  const day = new Date(Date.UTC(y, m - 1, d)).toISOString().slice(0, 10);
  const wall = Date.UTC(y, m - 1, d);
  // the day starts within a day of its wall-clock midnight read as UTC: the first instant that shows it is a binary search
  let lo = wall - 36 * 3_600_000; // before it (zones reach UTC+14 and UTC-12)
  let hi = wall + 36 * 3_600_000; // within it
  while (hi - lo > 1) {
    const mid = Math.floor((lo + hi) / 2);
    if (dayAt(mid, timeZone) < day) lo = mid;
    else hi = mid;
  }
  return hi;
};

/** The first and last instants (ISO) of calendar day `day` (YYYY-MM-DD) as the clock in `timeZone` (an IANA name, else the browser's)
 * shows it: a day when the clocks change is 23 or 25 hours long. */
export function dayBoundsIn(day: string, timeZone?: string): { start: string; end: string } {
  const [y, m, d] = day.split("-").map(Number);
  const zone = timeZone || Intl.DateTimeFormat().resolvedOptions().timeZone;
  let from: number, next: number;
  try {
    from = startOfDay(y, m, d, zone);
    next = startOfDay(y, m, d + 1, zone);
  } catch {  // a zone this browser does not know
    from = new Date(y, m - 1, d).getTime();
    next = new Date(y, m - 1, d + 1).getTime();
  }
  return { start: new Date(from).toISOString(), end: new Date(next - 1).toISOString() };
}

export function fmtRelative(iso: string | null | undefined, timeZone?: string): string {
  if (!iso) return "–";
  const d = new Date(iso).getTime();
  if (Number.isNaN(d)) return "–";
  const diff = (Date.now() - d) / 1000;
  if (diff < 45) return "just now";
  if (diff < 3600) return `${Math.round(diff / 60)} min ago`;
  if (diff < 86_400) return `${Math.round(diff / 3600)} h ago`;
  if (diff < 86_400 * 14) return `${Math.round(diff / 86_400)} d ago`;
  return fmtDateTime(iso, timeZone);
}

export function fmtValue(evalType: string, value: unknown): string {
  if (value === null || value === undefined) return "–";
  if (evalType === "binary") {
    if (value === true) return "Yes";
    if (value === false) return "No";
  }
  if (evalType === "score" && typeof value === "number") return `${fmtNumber(value, 1)} / 5`;
  if (typeof value === "number") return fmtNumber(value);
  if (typeof value === "boolean") return value ? "Yes" : "No";
  if (typeof value === "string") return value;
  return JSON.stringify(value);
}

export const PROVIDER_LABELS: Record<string, string> = {
  vapi: "Vapi",
  elevenlabs: "ElevenLabs",
  bolna: "Bolna",
  koreai: "Kore.ai",
  sarvam: "Sarvam",
  custom: "Custom / In-house Agent",
  contact_center: "Contact center queue",
  sarvam_agents: "Sarvam Voice Agents",
  local: "On this machine",
  phone: "Phone / SIP",
  openai_chat: "Prompt agent (text)",
  websocket: "Custom agent (WebSocket)",
  mock: "Mock",
  openai: "OpenAI",
  anthropic: "Anthropic",
  openrouter: "OpenRouter",
  groq: "Groq",
  custom_openai: "OpenAI-compatible",
  vertex_ai: "Google Vertex AI",
  deepgram: "Deepgram",
  cartesia: "Cartesia",
  twilio: "Twilio",
  api: "API",
  connector: "Connector",
  chat_target: "Chat target",
};

export function providerLabel(p: string | null | undefined): string {
  if (!p) return "–";
  return PROVIDER_LABELS[p] ?? p;
}

/** What a project cannot do without each required key (Settings → missing_credentials). */
const MISSING_KEY_EFFECT: Record<string, string> = {
  elevenlabs: "uploaded recordings are not transcribed (ElevenLabs Scribe), so they stay unscored",
};

/** "an ElevenLabs key" for one, "ElevenLabs, OpenAI keys" for several (no article on a list), and what goes
 * wrong without them, naming only the providers that are missing (QA-SET-1). `modelKeys`: no judge can run, so a model
 * key is missing too; it is named first, with the providers that can be one. */
export function missingKeysText(missing: string[], modelKeys?: string[]): { keys: string; effect: string } {
  const names = missing.map(providerLabel).join(", ");
  const others = missing.length === 1 ? `${/^[aeiou]/i.test(names) ? "an" : "a"} ${names} key` : `${names} keys`;
  const model = modelKeys ? `a model key (${modelKeys.map(providerLabel).join(", ")})` : "";
  const keys = model && missing.length ? `${model} and ${others}` : model || others;
  const effects = [...(model ? ["conversations are not scored"] : []), ...missing.map((p) => MISSING_KEY_EFFECT[p] ?? `${providerLabel(p)} features do not run`)];
  const effect = `Without ${(model ? 1 : 0) + missing.length === 1 ? "it" : "them"}, ${effects.join("; ")}.`;
  return { keys, effect };
}

export function humanize(s: string | null | undefined): string {
  if (!s) return "";
  const t = s.replace(/[_-]+/g, " ").trim();
  return t.charAt(0).toUpperCase() + t.slice(1);
}

export function plural(n: number, word: string, pluralWord?: string): string {
  return `${n} ${n === 1 ? word : pluralWord ?? `${word}s`}`;
}

export function pretty(value: unknown): string {
  try {
    return JSON.stringify(value, null, 2);
  } catch {
    return String(value);
  }
}


/** A root cause's title; blank once its only conversation was deleted, so it reads as its number. */
export function rootCauseTitle(id: number, title: string | null | undefined): string {
  return title?.trim() || `Root cause #${id}`;
}

/** A result's name as a person reads it: an expert's own verdict is stored as "SME review". */
export const resultName = (name: string): string => (name === "SME review" ? "Expert review" : name);
