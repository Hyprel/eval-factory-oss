# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Checks what a model cites, and turns a cause into a category.

The model says which text it quotes; the server looks the quote up in exactly that text and works out the lines itself,
so a line number or a snippet is never the model's word. A verdict about the code or the knowledge base stands only on a
quote that was found there.
"""
from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..enums import Cause
from ..models import KnowledgeText
from .redact import CARD, EMAIL, PHONE, SECRET, SSN
from .types import Category, Citation, RepoFile

MIN_QUOTE = 6  # characters, spaces aside: less than this is found in almost any text
MAX_QUOTE = 600
MAX_SNIPPET = 2000
MAX_CITATIONS = 6
# a knowledge base is often kept as documents beside the code
_DOCUMENTS = (".md", ".mdx", ".txt", ".rst", ".csv")
# what redaction leaves behind says nothing about which words were there
_MARKERS = re.compile("|".join(map(re.escape, (SECRET, EMAIL, PHONE, SSN, CARD))))

CATEGORY: dict[Cause, Category] = {
    Cause.TOOL: Category.TOOL_CALL,
    Cause.CODE: Category.CODEBASE,
    Cause.INSTRUCTION_MISSING: Category.PROMPT,
    Cause.INSTRUCTION_WRONG: Category.PROMPT,
    Cause.NOT_FOLLOWED: Category.PROMPT,
    Cause.KNOWLEDGE: Category.KNOWLEDGE_BASE,
}
# a cause that needs a verified quote from there, and what to call it
NEEDS: dict[Cause, tuple[str, str]] = {
    Cause.CODE: ("code", "the agent's code"),
    Cause.KNOWLEDGE: ("knowledge", "the knowledge base"),
}


@dataclass(frozen=True)
class Sources:
    """The texts one conversation's analysis may quote, as the model was shown them."""

    call_id: int
    prompt: str
    knowledge: Sequence[KnowledgeText]
    record: str
    files: Sequence[RepoFile] = ()


def locate(quote: str, text: str) -> tuple[int, int] | None:
    """The first and last line (from 1) of `quote` in `text`: word for word, or else with runs of spaces and line breaks
    read as one space. None when it is in more than one place, since which one was meant is not known; the search stops
    at the second."""
    quote = quote.strip()
    if len("".join(_MARKERS.sub("", quote).split())) < MIN_QUOTE:
        return None
    at = text.find(quote)
    if at >= 0:
        # another match on the same line is the same place, so look from the next line on
        line_end = text.find("\n", at)
        if line_end >= 0 and text.find(quote, line_end + 1) >= 0:
            return None
        start = text.count("\n", 0, at) + 1
        return start, start + quote.count("\n")
    starts, lines, words = [], [], []
    length, line, seen = 0, 1, 0
    for m in re.finditer(r"\S+", text):
        line += text.count("\n", seen, m.start())
        seen = m.start()
        starts.append(length)
        lines.append(line)
        words.append(m.group())
        length += len(words[-1]) + 1
    joined, wanted = " ".join(words), " ".join(quote.split())
    found = None
    at = joined.find(wanted)
    while at >= 0:
        here = lines[bisect_right(starts, at) - 1], lines[bisect_right(starts, at + len(wanted) - 1) - 1]
        if found not in (None, here):
            return None
        found = here
        at = joined.find(wanted, at + 1)
    return found


def _named(source: str, ref: str, sources: Sources) -> tuple[str, str | None]:
    """(the ref as stored, the text it names, or None when there is no such text)."""
    ref = ref.strip()
    if source == "prompt":
        return "prompt", sources.prompt
    if source == "transcript":
        return str(sources.call_id), sources.record
    files = {f.path: f.content for f in sources.files}
    path = ref.removeprefix("./")
    if source == "code":
        return (path, files[path]) if path in files else (ref, None)
    if source == "knowledge":
        for doc in sources.knowledge:
            if ref in (doc["name"], str(doc["doc_id"])):
                return doc["name"], doc["text"]
        if path in files and path.lower().endswith(_DOCUMENTS):
            return path, files[path]
    return ref, None


def cite(claims: Sequence[Mapping[str, str]], sources: Sources) -> list[Citation]:
    """The model's `{source, ref, quote}` claims, each looked up; one that is not found is kept and marked unverified."""
    out: dict[tuple[str, str, str], Citation] = {}
    for claim in claims:
        source, quote = str(claim.get("source") or ""), str(claim.get("quote") or "").strip()
        if not quote:
            continue
        ref, text = _named(source, str(claim.get("ref") or ""), sources)
        lines = locate(quote, text) if text is not None else None
        snippet = "\n".join(text.split("\n")[lines[0] - 1:lines[1]])[:MAX_SNIPPET] if text is not None and lines else None
        out.setdefault((source, ref, quote), {"source": source, "ref": ref[:300], "quote": quote[:MAX_QUOTE], "start_line": lines[0] if lines else None,
                                              "end_line": lines[1] if lines else None, "snippet": snippet, "verified": lines is not None})
    return sorted(out.values(), key=lambda c: not c["verified"])[:MAX_CITATIONS]


def unsupported(cause: Cause, citations: Sequence[Citation], sources: Sources) -> str:
    """Why `cause` may not be given as the verdict, or "" when it may."""
    if cause not in NEEDS:
        return ""
    source, what = NEEDS[cause]
    if cause == Cause.CODE and not sources.files:
        return f"Not enough evidence: the model blamed {what}, but none of it was read."
    if not any(c["verified"] and c["source"] == source for c in citations):
        return f"Not enough evidence: the model blamed {what}, but no line it quoted was found in one exact place."
    return ""
