# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Which of a repository's files a model reads: those that say the most about the conversations, up to a size limit."""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from ..eval.context import tool_calls
from .types import RepoFile

MAX_BYTES = 120_000  # of file contents in one analysis
MAX_HINTS = 60
_CODE = (".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".rb", ".java", ".kt", ".rs", ".php", ".cs", ".swift", ".scala", ".sql", ".sh")
_NOISE = re.compile(r"(^|/)(tests?|__tests__|fixtures|vendor|dist|build)/|\.(min\.js|lock|map|snap)$|(^|/)(package-lock\.json|pnpm-lock\.yaml)$")
# a name that looks like code: snake_case, camelCase or dotted
_SYMBOL = re.compile(r"\b(?:[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+|[a-z][a-z0-9]*(?:[A-Z][a-z0-9]+)+)\b")


def _keys(value: Any) -> Iterable[str]:
    if isinstance(value, Mapping):
        for key, inner in value.items():
            yield str(key)
            yield from _keys(inner)
    elif isinstance(value, list):
        for inner in value:
            yield from _keys(inner)


def hints_from(transcripts: Sequence[Sequence[Mapping[str, Any]]], extra: Sequence[str] = ()) -> tuple[str, ...]:
    """Words to prefer files by: the tools that were called first, then their arguments' names and other names that look
    like code, then `extra`."""
    tools: list[str] = []
    symbols: list[str] = []
    for turns in transcripts:
        for call in tool_calls(turns):
            tools.append(str(call.get("name") or ""))
            symbols += [*_keys(call.get("arguments")), *_keys(call.get("result"))]
        for turn in turns:
            symbols += _SYMBOL.findall(str(turn.get("content") or ""))
    words = [w for w in (*tools, *symbols, *(s for text in extra for s in _SYMBOL.findall(text))) if len(w) >= 3]
    return tuple(dict.fromkeys(words))[:MAX_HINTS]


def _plain(word: str) -> str:
    """`getClinicHours`, `get_clinic_hours` and `get-clinic-hours` are the same word."""
    return re.sub(r"[^a-z0-9]", "", word.lower())


def _score(file: RepoFile, hints: Sequence[str]) -> int:
    path, text = _plain(file.path), _plain(file.content)
    score = 0
    for place, hint in enumerate(hints):
        word = _plain(hint)
        if not word:
            continue
        weight = 1 + max(0, 5 - place)  # the first hints are the tools that were called
        if word in path:
            score += 20 * weight
        if word in text:
            score += 5 * weight
            if re.search(rf"\b(?:def|function|class|const|func|fn)\s+{re.escape(hint)}\b", file.content):
                score += 20 * weight
    return score


def select(files: Sequence[RepoFile], hints: Sequence[str] = (), max_bytes: int = MAX_BYTES) -> tuple[tuple[RepoFile, ...], bool]:
    """The files to read, the most telling first, and whether any was left out. A file goes in whole or not at all; a
    later, smaller one may still fit."""
    def rank(file: RepoFile) -> tuple[bool, int, bool, str]:
        return bool(_NOISE.search(file.path)), -_score(file, hints), not file.path.endswith(_CODE), file.path

    free, chosen = max_bytes, []
    for file in sorted(files, key=rank):
        size = len(file.content.encode())
        if size <= free:
            chosen.append(file)
            free -= size
    return tuple(chosen), len(chosen) < len(files)
