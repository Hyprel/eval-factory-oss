// Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
// Finding the words a judge quoted in a conversation's turns. No imports: the tests load this file on its own.

/** What `fold` drops: quotation marks of every kind (a judge copies “this” as "this"), so they never decide a match. */
const QUOTE_MARKS = /[“”„‟"«»‹›‘’‚‛'`´ʼ「」『』＂＇]/gu;
const DASHES = /[‐‑‒–—―−]/gu;
const CLUSTER = /\P{M}\p{M}*|\p{M}+/gu;

/** Words as the judge would read them: one case, one Unicode form (an accent typed as two characters is one), no quotation
 * marks, one kind of dash, one space between words. `from`/`to`: where each character of `text` is in the original, so a found
 * quote can be marked in the words as they were said. */
interface Folded {
  text: string;
  from: number[];
  to: number[];
}

function fold(s: string): Folded {
  let text = "";
  const from: number[] = [];
  const to: number[] = [];
  let gap = false;
  for (const m of s.matchAll(CLUSTER)) {
    const at = m.index ?? 0;
    if (/^\s/.test(m[0])) {
      gap = true;
      continue;
    }
    const norm = m[0].normalize("NFKC").toLowerCase().replace(QUOTE_MARKS, "").replace(DASHES, "-");
    if (!norm) continue;
    if (gap && text) {
      text += " ";
      from.push(at);
      to.push(at);
    }
    gap = false;
    for (let k = 0; k < norm.length; k++) {
      text += norm[k];
      from.push(at);
      to.push(at + m[0].length);
    }
  }
  return { text, from, to };
}

const WORD = /[\p{L}\p{M}\p{N}]/u;
/** Scripts that do not put spaces between words: a short quote there needs no word boundary. */
const UNSPACED = /[\p{scx=Han}\p{scx=Hiragana}\p{scx=Katakana}\p{scx=Thai}\p{scx=Lao}\p{scx=Khmer}\p{scx=Myanmar}]/u;
const runsOn = (a: string | undefined, b: string | undefined) => !!a && !!b && WORD.test(a) && WORD.test(b) && !UNSPACED.test(a) && !UNSPACED.test(b);

/** Where `quote` is in `text` at or after `from`, as whole words (a long quote may also be cut inside a word), or -1. */
function indexOfQuote(text: string, quote: string, from = 0): number {
  for (let at = text.indexOf(quote, from); at >= 0; at = text.indexOf(quote, at + 1)) {
    if (quote.length >= 12 || !(runsOn(text[at - 1], quote[0]) || runsOn(text[at + quote.length], quote[quote.length - 1]))) return at;
  }
  return -1;
}

/** A time ("[00:12]") and a speaker name ("Agent:", "Human agent:"), in either order and with or without quotation marks round them, that the judge copied in front of a quote. */
const LABELS = /^[\s"“„«‹‘‚'「『]*(?:(?:\[[\d:.]+\]|(?:agent|caller|customer|user|assistant|human[ _-]?agent)\s*[:：])[\s"“„«‹‘‚'「『]*)+/i;
/** The same time with no brackets. People say times too ("10:30 works for me"), so it is dropped only when the quote is not found with it. */
const BARE_TIME = /^\s*\d{1,2}(?::\d{2}){1,2}(?:\.\d+)?\s+(?=\S)/;
/** A quote's words, and whether it ended with a full stop: that is the judge's, not the speaker's, so it is not looked for. */
const stopped = (s: string) => ({ words: s.replace(/([^.…])[.。]$/u, "$1").trim(), stop: /[^.…][.。]$/u.test(s) });

/** Where a judge left words out: "…", "...", and both in brackets. */
const CUT = /[[(]\s*(?:…|\.{3})\s*[\])]|…|\.{3}/;

/** The words of a quote to look for: all of it, and the pieces between its cuts, for when no turn holds all of it. */
function quoteParts(quote: string) {
  const raw = quote.replace(LABELS, "");
  return { whole: stopped(fold(raw).text), pieces: raw.split(CUT).map((p) => stopped(fold(p).text)).filter((p) => p.words) };
}

/** What a turn has to offer: its words. */
export interface Spoken {
  content?: string | null;
}
const contentOf = (e: Spoken) => {
  const words = e.content;
  return typeof words === "string" ? words : "";
};

export interface QuoteHit {
  turn: number;
  /** Where the quote starts and ends in the turn's words (the first piece's start to the last piece's end). */
  start: number;
  end: number;
  /** The stretches of the words that are the quote: one, or one per piece of a quote cut with "...". */
  ranges: [number, number][];
}

/** A conversation's turns folded once, and what each distinct quote found in them. Clicks and renders ask again and again. */
const searched = new WeakMap<Spoken[], { turns: Folded[]; hits: Map<string, QuoteHit[]> }>();

function searchOf(entries: Spoken[]) {
  let found = searched.get(entries);
  if (!found) searched.set(entries, (found = { turns: entries.map((e) => fold(contentOf(e))), hits: new Map() }));
  return found;
}

/** Whether a quote says anything: "." and "..." are not words to look for. */
export const hasWords = (quote: string | null | undefined) => /[\p{L}\p{N}]/u.test(quote ?? "");

/** Every turn whose words contain a quote, with where. The words only: a turn that happens to be at the
 * quote's time is not where the quote is said. A quote is looked for whole first; only when no turn holds it is its "..."
 * a cut, and then a turn holds it when it says every piece, in order. None when no turn does, or there is no quote. */
export function findQuote(entries: Spoken[], key: string): QuoteHit[] {
  if (!hasWords(key)) return [];
  const { turns, hits } = searchOf(entries);
  const known = hits.get(key);
  if (known) return known;
  const { whole, pieces } = quoteParts(key);
  /** The turn's own full stop after the quote is marked with it. */
  const reach = (i: number, to: number, stop: boolean) => (stop && /[.。]/.test(turns[i].text[to] ?? "") ? to + 1 : to);
  const at = (i: number, spans: [number, number][], stop: boolean): QuoteHit => {
    const last = spans.length - 1;
    const ranges = spans.map(([a, b], k) => [turns[i].from[a], turns[i].to[reach(i, b, stop && k === last) - 1]] as [number, number]);
    return { turn: i, start: ranges[0][0], end: ranges[last][1], ranges };
  };
  let out: QuoteHit[] = [];
  if (whole.words) {
    out = turns.flatMap((t, i) => {
      const from = indexOfQuote(t.text, whole.words);
      return from < 0 ? [] : [at(i, [[from, from + whole.words.length]], whole.stop)];
    });
  }
  if (out.length === 0 && pieces.length > 0 && !(pieces.length === 1 && pieces[0].words === whole.words)) {
    out = turns.flatMap((t, i) => {
      const spans: [number, number][] = [];
      let next = 0;
      for (const piece of pieces) {
        const from = indexOfQuote(t.text, piece.words, next);
        if (from < 0) return [];
        spans.push([from, from + piece.words.length]);
        next = from + piece.words.length;
      }
      return [at(i, spans, pieces[pieces.length - 1].stop)];
    });
  }
  if (out.length === 0 && BARE_TIME.test(key)) out = findQuote(entries, key.replace(BARE_TIME, ""));
  hits.set(key, out);
  return out;
}

