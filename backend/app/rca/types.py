# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""What a root-cause analysis that reads an agent's code shares: its categories, its citations and the repository
snapshot it reads. Only the types: the readers are rca/local_source.py and github_sync/source.py."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, TypedDict

from ..enums import RepoSourceKind


class Category(StrEnum):
    """Where the fault is."""

    TOOL_CALL = "tool_call"
    CODEBASE = "codebase"
    PROMPT = "prompt"
    KNOWLEDGE_BASE = "knowledge_base"


class Citation(TypedDict):
    """A quote that backs an analysis, stored in `issues.root_cause`."""

    source: str  # what kind of thing is quoted
    ref: str  # which one: a path, a conversation or a document
    quote: str
    start_line: int | None
    end_line: int | None
    snippet: str | None
    verified: bool  # the quote is in what `ref` names, word for word


@dataclass(frozen=True)
class RepoFile:
    path: str
    content: str
    sha: str


@dataclass(frozen=True)
class RepoSnapshot:
    """The files of one repository at one commit."""

    commit_sha: str
    files: tuple[RepoFile, ...]
    truncated: bool  # the repository has more than `files`
    source: RepoSourceKind
    repository: str
    branch: str
    subpath: str


class RepoSource(Protocol):
    """Somewhere an agent's code can be read from."""

    def snapshot(self, hints: Sequence[str] = ()) -> RepoSnapshot:
        """The files worth reading; `hints` are words to prefer them by."""
        ...
