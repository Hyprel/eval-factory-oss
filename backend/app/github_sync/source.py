# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A repository on GitHub as a RepoSource: the files of a branch, all read at the one commit the branch points to (never
through GitHub's code search, which only knows the default branch). Folders of dependencies and builds, files that hold
keys and secrets, and binary files are never read. What fits in MAX_BYTES is kept, files that match the hints first."""
from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import PurePosixPath

from ..enums import RepoSourceKind
from ..rca.redact import secret_file
from ..rca.types import RepoFile, RepoSnapshot
from .client import GitHubClient, GitHubError, TreeEntry

MAX_BYTES = 120_000  # of all files together
MAX_FILE_BYTES = 60_000
MAX_FILES = 80  # one request each

SKIPPED_DIRS = frozenset({".git", "node_modules", ".venv", "venv", "vendor", "dist", "build", "target", "__pycache__", ".next",
                          "coverage", "site-packages", ".aws", ".ssh"})
_BINARY_OR_GENERATED = (
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".svg", ".pdf", ".zip", ".gz", ".tar", ".bz2", ".7z", ".rar", ".jar", ".class",
    ".so", ".dylib", ".dll", ".exe", ".bin", ".pyc", ".mp3", ".wav", ".ogg", ".mp4", ".mov", ".woff", ".woff2", ".ttf", ".otf", ".eot",
    ".parquet", ".sqlite", ".db", ".onnx", ".pt", ".safetensors", ".npy", ".npz", ".lock", ".min.js", ".min.css", ".map",
    "package-lock.json", "pnpm-lock.yaml",
)
_CODE = (".py", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".go", ".rs", ".java", ".kt", ".rb", ".php", ".cs", ".swift", ".scala", ".c", ".cc", ".cpp", ".h")


def skipped_dir(path: str) -> bool:
    """Whether a folder, or one above it, is never read."""
    return any(part in SKIPPED_DIRS for part in PurePosixPath(path).parts)


def readable(path: str) -> bool:
    """Whether a file at this path may be read: not under a skipped folder, not a secret, not binary or generated."""
    pure = PurePosixPath(path)
    name = pure.name.casefold()
    return not (skipped_dir(str(pure.parent)) or secret_file(name) or name.endswith(_BINARY_OR_GENERATED))


def _ranked(entries: list[TreeEntry], hints: Sequence[str]) -> list[TreeEntry]:
    """Files whose path holds more of the hints first, then code before the rest, then the ones nearer the top."""
    wanted = {h.casefold() for h in hints if len(h) > 2}

    def rank(entry: TreeEntry) -> tuple[int, bool, int, str]:
        path = entry.path.casefold()
        return -sum(h in path for h in wanted), not path.endswith(_CODE), path.count("/"), path

    return sorted(entries, key=rank)


class EmptyFolder(GitHubError):
    """The configured folder held nothing to read at `commit`."""

    def __init__(self, message: str, commit: str) -> None:
        super().__init__("not_found", message)
        self.commit = commit


class GitHubRepoSource:
    def __init__(self, client: GitHubClient, repository: str, branch: str, subpath: str = "") -> None:
        self.client, self.repository, self.branch, self.subpath = client, repository, branch, subpath.strip("/")

    def snapshot(self, hints: Sequence[str] = ()) -> RepoSnapshot:
        """Not to be called on a running event loop: give it a thread."""
        return asyncio.run(self._snapshot(hints))

    async def _snapshot(self, hints: Sequence[str]) -> RepoSnapshot:
        commit = await self.client.resolve_commit(self.repository, f"heads/{self.branch}")
        tree = await self.client.tree(self.repository, commit)
        under = f"{self.subpath}/" if self.subpath else ""
        found = [e for e in tree.entries if e.kind == "blob" and e.path.startswith(under) and readable(e.path)]
        files: list[RepoFile] = []
        left, truncated = MAX_BYTES, tree.truncated
        for entry in _ranked(found, hints):
            if entry.size > min(left, MAX_FILE_BYTES) or len(files) == MAX_FILES:
                truncated = True
                continue
            content = await self.client.blob(self.repository, entry.sha)
            if content is None:
                continue
            size = len(content.encode())
            if size > left:
                truncated = True
                continue
            left -= size
            files.append(RepoFile(path=entry.path, content=content, sha=entry.sha))
        if self.subpath and not files:
            raise EmptyFolder(f"No readable files were found under '{self.subpath}' on branch '{self.branch}'.", commit)
        return RepoSnapshot(commit_sha=commit, files=tuple(files), truncated=truncated, source=RepoSourceKind.GITHUB,
                            repository=self.repository, branch=self.branch, subpath=self.subpath)
