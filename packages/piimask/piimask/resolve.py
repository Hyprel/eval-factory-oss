"""Turn raw detector output into a clean, non-overlapping span list."""
from __future__ import annotations

import re

from .config import Config
from .detectors.cues import is_name_stop, listed_form, load_list
from .lang import ORG_NOUNS, has_devanagari, trim_common
from .types import KEEP, MASK, Span

CUSTOM_SOURCES = {"custom-pattern", "context-rule"}
CARVE_TYPES = {"ADDRESS"}  # when a stronger span cuts through these, keep the remainder
REFERENCE_TYPES = {"CLAIM_NO", "POLICY_NO", "CUSTOMER_ID", "AGENT_ID", "BANK_ACCOUNT", "CKYC"}


class Allowlist:
    def __init__(self, terms: list[str], use_default: bool = True):
        items = {t.strip().lower() for t in terms if t.strip()}
        if use_default:
            items |= set(load_list("allowlist_orgs.txt"))
        self.items = items
        self.rx = (re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(re.escape(t).replace(r"\ ", r"\s+")
                   for t in sorted(items, key=len, reverse=True)) + r")(?![A-Za-z0-9])", re.I) if items else None)

    def matches(self, text: str):
        return [(m.start(), m.end()) for m in self.rx.finditer(text)] if self.rx else []


def _trim(text: str, s: Span) -> Span | None:
    a, b = s.start, s.end
    while a < b and (text[a].isspace() or text[a] in ",;:"):
        a += 1
    while b > a and (text[b - 1].isspace() or text[b - 1] in ",;:."):
        b -= 1
    if b - a <= 0:
        return None
    s.start, s.end = a, b
    return s


def _merge_same_type(text: str, spans: list[Span]) -> list[Span]:
    spans = sorted(spans, key=lambda s: (s.type, s.start, -s.end))
    out: list[Span] = []
    for s in spans:
        if out and out[-1].type == s.type and (s.start < out[-1].end or
                                               (s.start - out[-1].end <= 1 and not text[out[-1].end:s.start].strip()
                                                and s.type in {"ADDRESS"})):
            p = out[-1]
            srcs = set(p.source.split("+")) | set(s.source.split("+"))
            p.end = max(p.end, s.end)
            p.priority = max(p.priority, s.priority)
            p.score = min(0.99, max(p.score, s.score) + (0.04 if len(srcs) > len(p.source.split("+")) else 0))
            p.source = "+".join(sorted(srcs))
        else:
            out.append(Span(s.start, s.end, s.type, s.score, s.source, s.priority, dict(s.meta)))
    return out


GUARDED_TYPES = {"PERSON", "LOCATION"}
_LEARNED = ("hf", "spacy", "gliner")
# "<X> Health", "<X> Life", "the <X> <Y> plan", "Bank of <X>" name organisations and products, not people or places.
# Structural, so no insurer or bank names have to ship with the package (put those in ``allowlist.terms``).
_ORG_NOUN = "(?:" + "|".join(ORG_NOUNS) + ")"
_ORG_NEXT = re.compile(r" " + _ORG_NOUN + r"(?![A-Za-z])")


def _guard_common(text: str, spans: list[Span]) -> list[Span]:
    """Hindi/Hinglish function words and verbs are never names or places ("meko policy kharidni hai").
    Trim them off the edges of any PERSON/LOCATION span, and drop spans that were only such words.
    Learned detectors also lose confidence on all-lowercase Latin spans they cannot back with a name list."""
    out = []
    known = None
    for s in spans:
        if s.type in GUARDED_TYPES:
            se = trim_common(text, s.start, s.end)
            if se is None:
                continue
            s.start, s.end = se
            if s.type == "PERSON" and s.source.startswith(_LEARNED):
                seg = text[s.start:s.end]
                if seg.islower() and not has_devanagari(seg):
                    known = known or set(load_list("first_names.txt")) | set(load_list("surnames.txt"))
                    if not any(listed_form(w) in known for w in seg.split()):
                        s.score *= 0.7
                        s.meta = {**s.meta, "note": "lowercase, not a known name"}
        out.append(s)
    return out


def _org_like(text: str, s: Span) -> bool:
    if "record-known" in s.source:
        return False
    before, after = text[:s.start], text[s.end:]
    if s.type == "PERSON":
        # only a repeat of an earlier word can be part of a product name; a span any other detector also found stays
        if not (s.meta.get("note") == "propagated" and s.source == "cue-names"):
            return False
        if after.startswith(" plan") and re.search(r"\bthe [A-Z][a-z]+ $", before):
            return True
        word = listed_form(text[s.start:s.end])
        listed = word in load_list("first_names.txt") or word in load_list("surnames.txt")
        return bool(_ORG_NEXT.match(after)) and not listed
    return s.type == "LOCATION" and before.endswith("Bank of ")


def _settle_custom(spans: list[Span], cfg: Config) -> list[Span]:
    """Masked spans that overlap a customer rule, directly or through other masked spans, become one union span, so
    no rival is left to drop part of it. A rule inside a longer built-in value does not name the union. KEEP spans
    pass through: ``resolve`` never lets one beat a masked span."""
    sources = lambda s: set(s.source.split("+"))
    masks = [s for s in spans if cfg.action(s.type) == MASK]
    built_in = [o for o in masks if not sources(o) <= CUSTOM_SOURCES]
    inside = {id(s) for s in masks if sources(s) <= CUSTOM_SOURCES and any(
        o.start <= s.start and s.end <= o.end and len(o) > len(s) for o in built_in)}

    groups: list[list[Span]] = []                     # connected components of overlapping spans
    end = 0
    for s in sorted(masks, key=lambda s: s.start):
        if groups and s.start < end:
            groups[-1].append(s)
        else:
            groups.append([s])
        end = max(end, s.end)

    out = [s for s in spans if cfg.action(s.type) != MASK]
    for group in groups:
        if len(group) == 1 or not any(sources(s) & CUSTOM_SOURCES for s in group):
            out += group
            continue
        a, b = group[0].start, max(s.end for s in group)
        candidates = [s for s in group if id(s) not in inside] or group
        whole = [s for s in candidates if sources(s) & CUSTOM_SOURCES and (s.start, s.end) == (a, b)]
        winner = max(whole or candidates, key=lambda s: (s.priority, s.score, len(s)))
        winner.start, winner.end = a, b
        out.append(winner)
    return out


def resolve(text: str, spans: list[Span], cfg: Config, allow: Allowlist) -> list[Span]:
    spans = [t for t in (_trim(text, Span(s.start, s.end, s.type, s.score, s.source, s.priority, dict(s.meta))) for s in spans) if t]
    spans = _guard_common(text, spans)
    spans = _merge_same_type(text, spans)

    # allowlist: drop spans that sit inside, or equal, an allowlisted term
    allowed = allow.matches(text)
    keep = []
    for s in spans:
        custom = bool(set(s.source.split("+")) & CUSTOM_SOURCES)
        if custom and any(a < s.end and s.start < b and (min(s.end, b) - max(s.start, a)) / (s.end - s.start) > 0.5 for a, b in allowed):
            continue
        if s.type in REFERENCE_TYPES and any(a <= s.start and s.end <= b for a, b in allowed):
            continue
        if s.type in {"PERSON", "LOCATION", "PROVIDER", "ADDRESS", "HEALTH"}:
            low = text[s.start:s.end].strip().lower()
            if s.type == "PERSON" and s.meta.get("note") != "relation-reverse" and (is_name_stop(low) or low in allow.items):
                continue
            if any(a <= s.start and s.end <= b for a, b in allowed):
                continue
            ov = sum(max(0, min(s.end, b) - max(s.start, a)) for a, b in allowed)
            if ov and ov / (s.end - s.start) > 0.5:
                continue
        keep.append(s)
    spans = [s for s in keep if s.score >= cfg.min_conf(s.type) and not _org_like(text, s)]
    spans = _settle_custom(spans, cfg)

    # cross-type conflicts: masked beats kept, then strongest wins; ADDRESS-like spans keep their remainder
    spans.sort(key=lambda s: (cfg.action(s.type) != MASK, -s.priority, -s.score, -(s.end - s.start), s.start))
    accepted: list[Span] = []
    for s in spans:
        pieces = [(s.start, s.end)]
        for a in accepted:
            nxt = []
            for p0, p1 in pieces:
                if p0 < a.end and a.start < p1:
                    if s.type in CARVE_TYPES:
                        if p0 < a.start:
                            nxt.append((p0, a.start))
                        if a.end < p1:
                            nxt.append((a.end, p1))
                else:
                    nxt.append((p0, p1))
            pieces = nxt
            if not pieces:
                break
        if not pieces:
            continue
        if len(pieces) == 1 and pieces[0] == (s.start, s.end):
            accepted.append(s)
        elif s.type in CARVE_TYPES:
            for p0, p1 in pieces:
                if p1 - p0 >= 4:
                    t = _trim(text, Span(p0, p1, s.type, s.score, s.source, s.priority, dict(s.meta)))
                    if t:
                        accepted.append(t)
    accepted.sort(key=lambda s: s.start)
    return accepted
