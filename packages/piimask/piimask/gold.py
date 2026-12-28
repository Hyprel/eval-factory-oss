"""Gold-set authoring format.

Cases are written as readable text with inline markup, so nobody ever counts
character offsets by hand:

    [[PERSON#a|Rohan Mehta]]      a PII span of type PERSON; '#a' links mentions of one entity
    {{keep|Prudential Health India}}   text that must NOT be masked (explicit trap)

Everything else is plain text. Unmarked text is assumed non-PII, so a masker that
masks it is penalised as an over-mask.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .types import TYPES

_MARK = re.compile(r"\[\[(?P<type>[A-Z_]+)(?:#(?P<eid>\w+))?\|(?P<pii>.*?)\]\]|\{\{keep\|(?P<keep>.*?)\}\}", re.S)


@dataclass
class GoldSpan:
    start: int
    end: int
    type: str
    eid: str | None = None


@dataclass
class GoldCase:
    id: str
    text: str
    spans: list[GoldSpan]
    keep: list[tuple[int, int]]
    lang: str = "en"
    phase: int = 1
    tags: list[str] = field(default_factory=list)
    why: str = ""


def compile_markup(marked: str) -> tuple[str, list[GoldSpan], list[tuple[int, int]]]:
    out, spans, keep, pos, plain_len = [], [], [], 0, 0
    for m in _MARK.finditer(marked):
        chunk = marked[pos:m.start()]
        out.append(chunk)
        plain_len += len(chunk)
        inner = m.group("pii") if m.group("type") else m.group("keep")
        if m.group("type"):
            t = m.group("type")
            if t not in TYPES:
                raise ValueError(f"unknown type {t!r} in {m.group(0)!r}")
            spans.append(GoldSpan(plain_len, plain_len + len(inner), t, m.group("eid")))
        else:
            keep.append((plain_len, plain_len + len(inner)))
        out.append(inner)
        plain_len += len(inner)
        pos = m.end()
    out.append(marked[pos:])
    text = "".join(out)
    for s in spans:
        assert text[s.start:s.end], "empty span"
    return text, spans, keep


def load_gold(path: str | Path) -> list[GoldCase]:
    items = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cases = []
    for it in items:
        text, spans, keep = compile_markup(it["text"].rstrip("\n"))
        cases.append(GoldCase(it["id"], text, spans, keep, it.get("lang", "en"), it.get("phase", 1),
                              it.get("tags", []), it.get("why", "")))
    return cases


def export_jsonl(cases: list[GoldCase], path: str | Path):
    with open(path, "w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps({
                "id": c.id, "text": c.text, "lang": c.lang, "phase": c.phase, "tags": c.tags,
                "entities": [{"start": s.start, "end": s.end, "type": s.type, "eid": s.eid} for s in c.spans],
                "keep": [{"start": a, "end": b} for a, b in c.keep],
            }, ensure_ascii=False) + "\n")
