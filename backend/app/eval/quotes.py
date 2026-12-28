# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Whether a quote a judge gave is really in what it read (contract §9.4).

`exact`: the characters are there. `normalized`: they are there once case, runs of spaces, the Unicode form, the kind
of quote mark and dash, the script of a digit and the commas that group a number's digits are set aside. Nothing else
is: a changed digit, a missing "not" or a paraphrase is `none`. Either way the quote must start and end where a word
or number does."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal, Optional

Match = Literal["exact", "normalized", "none"]
NORMALIZED_MIN = 8   # shorter than this, a match that needs normalizing proves nothing

_QUOTE_MARKS = "\"'`´“”„‟«»‹›‘’‚‛′″＂＇"
_DASHES = "‐‑‒–—―−﹘﹣－"
_INVISIBLE = "\u00ad\u200b\u200c\u200d\u200e\u200f\u2060\ufeff"
_TRANSLATE = str.maketrans({**{c: "'" for c in _QUOTE_MARKS}, **{c: "-" for c in _DASHES}, **{c: None for c in _INVISIBLE}})
_GROUPING = re.compile(r"(?<=\d),(?=(?:\d\d,)*\d{3}(?!\d))")  # 1,500 and the Indian 1,00,000
_SPACE_BEFORE_MARK = re.compile(r" (?=[.,;:!?।](?: |$))")
_EDGES = " \"'`´“”„‟«»‹›‘’‚‛′″＂＇"
_TRAILING = " .,;:!?…।"
_ELIDED = re.compile(r"^(?:\.{3}|…)\s*")
# scripts written without spaces between words: any character may start or end a quote
_UNSPACED = ("CJK", "HIRAGANA", "KATAKANA", "THAI", "LAO", "KHMER", "MYANMAR", "TIBETAN")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    # compatibility forms (full width, ligatures) become the plain ones, but a superscript or a fraction stays itself
    text = "".join(c if unicodedata.category(c) == "No" else unicodedata.normalize("NFKC", c) for c in text)
    text = unicodedata.normalize("NFC", text).casefold()
    text = "".join(str(unicodedata.digit(c)) if unicodedata.category(c) == "Nd" else c for c in text)
    text = " ".join(text.translate(_TRANSLATE).split())
    return _SPACE_BEFORE_MARK.sub("", _GROUPING.sub("", text))


def _word(c: str) -> bool:
    return unicodedata.category(c)[0] in "LMN" and not unicodedata.name(c, "").startswith(_UNSPACED)


def _splits(text: str, i: int) -> bool:
    """Whether a cut between text[i-1] and text[i] would fall inside a word or a number."""
    if i <= 0 or i >= len(text):
        return False
    a, b = text[i - 1], text[i]
    if _word(a) and _word(b):
        return True
    joiners = "'’-"
    if _word(a) and b in joiners and i + 1 < len(text) and _word(text[i + 1]):
        return True
    if a in joiners and _word(b) and i >= 2 and _word(text[i - 2]):
        return True
    if a.isdigit() and b in ".," and i + 1 < len(text) and text[i + 1].isdigit():
        return True
    if b.isdigit() and a in ".," and i >= 2 and text[i - 2].isdigit():
        return True
    # a quoted number must not lose its minus sign
    return b.isdigit() and a in "-−" and (i < 2 or not _word(text[i - 2]))


def _contains(text: str, quote: str) -> bool:
    at = text.find(quote)
    while at >= 0:
        if not _splits(text, at) and not _splits(text, at + len(quote)):
            return True
        at = text.find(quote, at + 1)
    return False


def match(quote: str, text: str) -> Match:
    quote = quote.strip()
    if not any(c.isalnum() for c in quote):
        return "none"
    if _contains(text, quote):
        return "exact"
    wanted = normalize(_ELIDED.sub("", quote.strip(_EDGES).rstrip(_TRAILING))).strip(_EDGES)
    if len(wanted) >= NORMALIZED_MIN and _contains(normalize(text), wanted):
        return "normalized"
    return "none"


@dataclass(frozen=True)
class Source:
    """One place a quote may come from. `source` is "step", "prompt" or "knowledge:<doc_id>"."""

    source: str
    text: str
    step_idx: Optional[int] = None
    speaker: str = ""


_LABEL = re.compile(r"^\s*(?:\[\d+\]\s*)?(?:\d{1,3}:\d\d\s+)?(Agent|Caller|Human agent|System)\s*(?:\([^)]*\))?\s*:\s*")


def find(quote: str, claimed_source: str, claimed_step: Optional[int], sources: list[Source]) -> tuple[Match, Optional[Source]]:
    """Where the quote really is: at the place the judge named if it is there, else wherever else it is."""
    claimed = [s for s in sources if s.source == claimed_source and (claimed_source != "step" or s.step_idx == claimed_step)]
    others = [s for s in sources if s not in claimed]
    label = _LABEL.match(quote)
    for places in (claimed, others):
        for wanted in ("exact", "normalized"):
            for s in places:
                if match(quote, s.text) == wanted:
                    return wanted, s
                # the line's own "Caller:" copied with the words is not part of them
                if label and s.speaker == label.group(1) and match(quote[label.end():], s.text) == wanted:
                    return wanted, s
    return "none", None
