"""Decode spoken or noisy sequences of digits and letters from transcripts.

Transcripts rarely contain ``9876543210``. They contain "nine eight seven six
double five ...", "A as in apple B as in boy", "4567 8901 2345" and
corrections. This module turns such sequences into *runs*: ordered atoms with
the character they stand for and their offsets in the original text, so
structured-ID detectors can work on the decoded string and still point back to
the exact original characters.
"""
from __future__ import annotations

import re
from contextvars import ContextVar
from dataclasses import dataclass, field

from .lang import DEVANAGARI_DIGITS, HI_MULT, HINGLISH_DIGITS, norm_digits

TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[\u0900-\u0963\u0966-\u097F]+|\d+|\n|\S")

DIGIT_WORDS = {
    "zero": "0", "oh": "0", "nil": "0", "one": "1", "two": "2", "three": "3",
    "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    # whole numbers people really say inside IDs ("M H twelve A B ..."); twenty-and-up are left alone (twenty one is 21, not 201)
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14", "fifteen": "15",
    "sixteen": "16", "seventeen": "17", "eighteen": "18", "nineteen": "19",
}
MULT = {"double": 2, "triple": 3, "treble": 3}


def vocabulary(hinglish: bool = True, hindi: bool = True) -> tuple[dict[str, str], dict[str, int]]:
    """(digit words, multipliers) for the chosen spoken languages (English is always on)."""
    digits, mult = dict(DIGIT_WORDS), dict(MULT)
    if hinglish:
        digits.update(HINGLISH_DIGITS)
        mult.update({k: v for k, v in HI_MULT.items() if k.isascii()})
    if hindi:
        digits.update(DEVANAGARI_DIGITS)
        mult.update({k: v for k, v in HI_MULT.items() if not k.isascii()})
    return digits, mult


# Which vocabulary ``find_runs`` reads in the current thread or task. A ``Masker`` sets it around its own calls only.
VOCAB: ContextVar[tuple[dict[str, str], dict[str, int]]] = ContextVar("piimask_vocabulary", default=vocabulary())


FILLERS = {"uh", "um", "er", "erm", "hmm", "ah"}
PHONETIC_LINK = {"as", "for", "like"}


@dataclass(slots=True)
class Atom:
    kind: str          # "digit" | "letter" | "upper"
    chars: str
    start: int
    end: int


@dataclass
class Run:
    atoms: list[Atom] = field(default_factory=list)

    @property
    def start(self) -> int:
        return self.atoms[0].start

    @property
    def end(self) -> int:
        return self.atoms[-1].end

    @property
    def decoded(self) -> str:
        return "".join(a.chars for a in self.atoms)

    def offsets(self) -> list[tuple[int, int]]:
        """Decoded-string [start, end) offset of every atom."""
        out, pos = [], 0
        for a in self.atoms:
            out.append((pos, pos + len(a.chars)))
            pos += len(a.chars)
        return out

    def digit_segments(self) -> list["Run"]:
        """Maximal sub-runs made only of digit atoms."""
        segs, cur = [], []
        for a in self.atoms:
            if a.kind == "digit":
                cur.append(a)
            elif cur:
                segs.append(Run(cur))
                cur = []
        if cur:
            segs.append(Run(cur))
        return segs

    def slice_by_decoded(self, d_start: int, d_end: int) -> "Run | None":
        """Sub-run whose atoms exactly cover decoded[d_start:d_end], else None."""
        offs = self.offsets()
        first = next((i for i, (s, _) in enumerate(offs) if s == d_start), None)
        last = next((i for i, (_, e) in enumerate(offs) if e == d_end), None)
        if first is None or last is None or last < first:
            return None
        return Run(self.atoms[first:last + 1])


class _Tok:
    __slots__ = ("text", "start", "end", "kind")

    def __init__(self, m: re.Match):
        self.text, self.start, self.end = m.group(), m.start(), m.end()
        t = self.text
        if t == "\n":
            self.kind = "nl"
        elif t.isdigit():
            self.kind = "num"
        elif t[0].isalpha():
            self.kind = "word"
        else:
            self.kind = "punct"


def find_runs(text: str) -> list[Run]:
    toks = [_Tok(m) for m in TOKEN_RE.finditer(text)]
    runs: list[Run] = []
    cur: list[Atom] = []
    pending_sep = False  # a joiner (space-comma, hyphen, filler) seen since last atom

    def flush():
        nonlocal cur, pending_sep
        if cur:
            runs.append(Run(cur))
        cur, pending_sep = [], False

    letter_ok = _letter_chains(toks)
    i, n = 0, len(toks)
    while i < n:
        t = toks[i]
        atom, consumed = _atom_at(toks, i, text, letter_ok)
        if atom is not None:
            cur.append(atom)
            pending_sep = False
            i += consumed
            continue
        if cur:
            low = t.text.lower()
            if t.kind == "punct" and t.text == "-":
                pending_sep = True
                i += 1
                continue
            if t.kind == "punct" and t.text == ",":
                nxt = text[t.end:t.end + 1]
                if nxt in (" ", "\t"):
                    pending_sep = True
                    i += 1
                    continue
            if t.kind == "word" and low in FILLERS:
                pending_sep = True
                i += 1
                continue
        flush()
        i += 1
    flush()
    return [r for r in runs if r.atoms]


def _phonetic_len(toks: list[_Tok], i: int) -> int:
    """Tokens consumed by "b as in boy" / "b for boy" starting at the letter token i, else 0."""
    t = toks[i]
    if not (t.kind == "word" and len(t.text) == 1 and t.text.isalpha()):
        return 0
    j = i + 1
    if j < len(toks) and toks[j].kind == "word" and toks[j].text.lower() in PHONETIC_LINK:
        k = j + 1
        while k < len(toks) and toks[k].kind == "word" and toks[k].text.lower() in FILLERS | {"in"}:
            k += 1
        if k < len(toks) and toks[k].kind == "word" and toks[k].text[0].lower() == t.text.lower():
            return k - i + 1
    return 0


def _letter_chains(toks: list[_Tok]) -> set[int]:
    """Indices of bare single letters that are spelled out ("e h b p zero five ..."), found as
    chains of >=3 single letters mixed with digit words/numbers/fillers. Lowercase ASR has no
    other signal, and a lone "a" or "i" in prose never forms such a chain."""
    digit_words, mult = VOCAB.get()
    ok: set[int] = set()
    n, i = len(toks), 0
    while i < n:
        chain, letters, digits = [], 0, 0
        j = i
        while j < n:
            t = toks[j]
            low = t.text.lower()
            pl = _phonetic_len(toks, j)
            if pl:
                chain.append(j); letters += 1; j += pl
                continue
            if t.kind == "word" and len(t.text) == 1 and t.text.isalpha():
                chain.append(j); letters += 1
            elif t.kind == "num" or (t.kind == "word" and (low in digit_words or low in mult or low in FILLERS)):
                digits += t.kind == "num" or low in digit_words
            elif t.kind == "punct" and t.text == "," and j > i:
                pass
            else:
                break
            j += 1
        plain = [c for c in chain if toks[c].text.lower() not in ("a", "i")]
        if letters >= 3 or (letters >= 2 and digits >= 4 and len(plain) == letters):
            ok.update(chain)
        i = max(j, i + 1)
    return ok


def _atom_at(toks: list[_Tok], i: int, text: str, letter_ok: frozenset | set = frozenset()):
    t = toks[i]
    if t.kind == "num":
        return Atom("digit", norm_digits(t.text), t.start, t.end), 1
    if t.kind != "word":
        return None, 0
    low = t.text.lower()
    digit_words, mult = VOCAB.get()
    if low in mult and i + 1 < len(toks):
        nxt = toks[i + 1]
        d = None
        if nxt.kind == "word" and nxt.text.lower() in digit_words:
            d = digit_words[nxt.text.lower()]
        elif nxt.kind == "num" and len(nxt.text) == 1:
            d = nxt.text
        if d is not None:
            return Atom("digit", d * mult[low], t.start, nxt.end), 2
    if low in digit_words:
        return Atom("digit", digit_words[low], t.start, t.end), 1
    if len(t.text) == 1 and t.text.isupper():
        # "A as in apple" / "A for apple"
        j, end = i + 1, t.end
        if j < len(toks) and toks[j].kind == "word" and toks[j].text.lower() in PHONETIC_LINK:
            k = j + 1
            if k < len(toks) and toks[k].kind == "word" and toks[k].text.lower() == "in":
                k += 1
            if k < len(toks) and toks[k].kind == "word" and toks[k].text[0].lower() == t.text.lower():
                return Atom("letter", t.text, t.start, toks[k].end), k - i + 1
        return Atom("letter", t.text, t.start, end), 1
    if i in letter_ok and len(t.text) == 1:
        pl = _phonetic_len(toks, i)
        return Atom("letter", t.text.upper(), t.start, toks[i + pl - 1].end if pl else t.end), (pl or 1)
    adj_prev = i > 0 and toks[i - 1].kind == "num" and toks[i - 1].end == t.start
    adj_next = i + 1 < len(toks) and toks[i + 1].kind == "num" and toks[i + 1].start == t.end
    if len(t.text) == 1 and (adj_prev or adj_next):
        return Atom("letter", t.text.upper(), t.start, t.end), 1
    if (2 <= len(t.text) <= 6 and t.text.isupper()) or (2 <= len(t.text) <= 20 and (adj_prev or adj_next)):
        return Atom("upper", t.text.upper(), t.start, t.end), 1
    # id prefix glued to digits by a hyphen: "CLM-2026-123456", "clm-2026-..."
    if 2 <= len(t.text) <= 5 and t.text.isalpha() and text[t.end:t.end + 1] == "-" and text[t.end + 1:t.end + 2].isdigit():
        return Atom("upper", t.text.upper(), t.start, t.end), 1
    return None, 0


# --- context helpers --------------------------------------------------------
_WORD = re.compile(r"[a-z]+")


def line_bounds(text: str, pos: int) -> tuple[int, int]:
    s = text.rfind("\n", 0, pos) + 1
    e = text.find("\n", pos)
    return s, (len(text) if e == -1 else e)


def context_words(text: str, start: int, end: int, before: int = 8, after: int = 4):
    ls, le = line_bounds(text, start)
    b = _WORD.findall(text[ls:start].lower())[-before:]
    a = _WORD.findall(text[end:le].lower())[:after]
    return b, a
