"""Language support: Hindi (Devanagari), Hinglish (romanised Hindi) and English.

Three things live here, shared by every detector:
  * script helpers (Devanagari ranges, boundaries that work with combining vowel signs)
  * the common-word guard: Hindi/Hinglish words that are never proper nouns. Learned models and
    capitalisation heuristics mislabel them ("meko policy kharidni hai" -> PERSON "kharidni hai");
    ``trim_common`` removes them from any name/place span, whatever detector produced it
  * spoken digit vocabulary for Hindi and Hinglish
"""
from __future__ import annotations

import re
import unicodedata
from contextvars import ContextVar

from functools import lru_cache
from importlib import resources


@lru_cache(maxsize=None)
def load_list(name: str) -> tuple[str, ...]:
    txt = resources.files("piimask.data").joinpath(name).read_text(encoding="utf-8")
    return tuple(dict.fromkeys(l.strip().lower() for l in txt.splitlines() if l.strip() and not l.startswith("#")))

def _ranges(*categories: str) -> str:
    """Regex character-class body for the BMP code points in the given Unicode categories (``re`` has no \\p{..})."""
    out: list[list[int]] = []
    for cp in range(0x80 if "Lu" not in categories else 0x41, 0x10000):
        if unicodedata.category(chr(cp)) in categories:
            if out and out[-1][1] == cp - 1:
                out[-1][1] = cp
            else:
                out.append([cp, cp])
    return "".join(f"\\u{a:04x}-\\u{b:04x}" for a, b in out)


MARKS = _ranges("Mn", "Mc", "Me")      # vowel signs and accents: part of a word, but not \w
UPPER = _ranges("Lu", "Lt")
LETTER = rf"(?:[^\W\d_]|[{MARKS}])"     # any letter or combining mark; no digits, punctuation or danda

DEVA = "\u0900-\u0963\u0966-\u097F"  # Devanagari letters, signs, digits; excludes the danda U+0964-0965
# \b misbehaves on Devanagari (vowel signs are not \w), so word edges are spelled out
B_BEFORE = rf"(?<![\w{DEVA}{MARKS}])"
B_AFTER = rf"(?![\w{DEVA}{MARKS}])"
# ’ joins only between letters, so a closing quote is not part of the word
WORD_RE = re.compile(rf"[^\W\d_](?:[^\W\d_]|[{MARKS}'\u200c\u200d\-]|’(?=[^\W\d_]))*")
DEVA_RE = re.compile(f"[{DEVA}]")


def has_devanagari(s: str) -> bool:
    return bool(DEVA_RE.search(s))


def is_caseless(s: str) -> bool:
    """A word in a script without capitals (Gujarati, Tamil, Bengali...)."""
    return not any(c.islower() or c.isupper() for c in s)


def wrap_word_boundaries(pattern: str) -> str:
    """Turn a leading/trailing \\b into Unicode-safe lookarounds."""
    if pattern.startswith(r"\b"):
        pattern = B_BEFORE + pattern[2:]
    if pattern.endswith(r"\b"):
        pattern = pattern[:-2] + B_AFTER
    return pattern


def norm_digits(s: str) -> str:
    """Devanagari/other Unicode decimal digits to ASCII."""
    if s.isascii():
        return s
    return "".join(str(unicodedata.digit(c)) if c.isdigit() else c for c in s)


_COMMON: set[str] | None = None


def common_words() -> set[str]:
    global _COMMON
    if _COMMON is None:
        _COMMON = {w for w in load_list("hinglish_common.txt") if " " not in w} | {w for w in load_list("hindi_common.txt") if " " not in w}
    return _COMMON


# A client's extra words (config.common_words). A ``Masker`` sets this around its own calls only.
EXTRA_COMMON: ContextVar[frozenset[str]] = ContextVar("piimask_extra_common", default=frozenset())


def extra_common(words) -> frozenset[str]:
    return frozenset(w.strip().lower() for w in words if w and w.strip() and " " not in w.strip())


def is_common(tok: str) -> bool:
    word = tok.lower().strip(".,;:!?'\"()-")
    return word in common_words() or word in EXTRA_COMMON.get()


def trim_common(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Shrink [start, end) so it begins and ends on a token that is not a common Hindi/Hinglish word.
    Returns None when nothing is left. Interior common words are kept ("Ram Prasad ka Beta" is not a case
    we handle; the point is that a span made only of function words and verbs is not a name)."""
    toks = list(WORD_RE.finditer(text, start, end))
    if not toks:
        return None
    i, j = 0, len(toks) - 1
    while i <= j and is_common(toks[i].group()):
        i += 1
    while j >= i and is_common(toks[j].group()):
        j -= 1
    if i > j:
        return None
    return toks[i].start(), toks[j].end()


# Words that name a kind of business. ORG_NOUNS after a word mark it as an organisation; none of BUSINESS_WORDS is
# a mention of a person or a business by itself ("Meridian Bank" does not make every later "bank" private).
ORG_NOUNS = ("Health", "Life", "Insurance", "Assurance", "लाइफ", "हेल्थ", "इंश्योरेंस")
BUSINESS_WORDS = frozenset(w.lower() for w in ORG_NOUNS) | frozenset(
    "bank clinic dental hospital pharmacy hotel store shop school salon restaurant company services support group "
    "office center centre".split())


# --- spoken digits --------------------------------------------------------------
HINGLISH_DIGITS = {
    "ek": "1", "do": "2", "teen": "3", "char": "4", "chaar": "4", "chār": "4", "panch": "5", "paanch": "5", "paach": "5",
    "chhe": "6", "chhah": "6", "chah": "6", "che": "6", "chheh": "6", "saat": "7", "sat": "7", "aath": "8", "ath": "8",
    "aat": "8", "nau": "9", "shunya": "0", "sifar": "0", "sunya": "0",
}
DEVANAGARI_DIGITS = {
    "शून्य": "0", "सिफर": "0", "एक": "1", "दो": "2", "तीन": "3", "चार": "4", "पांच": "5", "पाँच": "5", "छह": "6", "छः": "6",
    "छे": "6", "छै": "6", "सात": "7", "आठ": "8", "नौ": "9",
}
HI_MULT = {"dabal": 2, "tripal": 3, "डबल": 2, "ट्रिपल": 3}
