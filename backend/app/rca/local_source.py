# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A directory on this server as a RepoSource: `<RCA_LOCAL_REPOS_DIR>/<project_id>/<repo_name>`, one directory per
project, so no project can name another's code. Reading local code is off while the setting is empty.

Nothing outside that directory is read: `..` and absolute paths are refused, and so is a symlink on the way to the repository
or to the folder read in it. A symlink inside that folder is skipped, never followed.
"""
from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Iterator, Sequence
from pathlib import Path, PurePosixPath

from ..config import settings
from ..enums import RepoSourceKind
from .redact import secret_file
from .select import MAX_BYTES, select
from .types import RepoFile, RepoSnapshot

SKIP_DIRS = frozenset({".git", "node_modules", ".venv", "venv", "__pycache__"})
MAX_FILE_BYTES = 1_000_000  # a larger one is data, not code
MAX_FILES = 5_000
MAX_READ_BYTES = 20_000_000  # of a repository's text, all of which is hashed and ranked


class RepoUnavailable(Exception):
    """The repository cannot be read. The message is for a person and holds no path of this server."""


def _relative(value: str, what: str) -> tuple[str, ...]:
    """The parts of a relative path that stays where it starts."""
    parts = PurePosixPath(value).parts
    if value.startswith("/") or "\\" in value or "\0" in value or ".." in parts:
        raise RepoUnavailable(f"The {what} must be a relative path without '..'.")
    return parts


class LocalRepoSource:
    def __init__(self, project_id: int, repository: str, *, branch: str = "", subpath: str = "", max_bytes: int = MAX_BYTES) -> None:
        self.project_id = project_id
        self.repository = repository
        self.branch = branch
        self.subpath = subpath
        self.max_bytes = max_bytes

    def _top(self) -> Path:
        """The directory to read, with no symlink on the way down from the configured one."""
        root = settings.rca_local_repos_dir.strip()
        if not root:
            raise RepoUnavailable("Reading local code is off on this server (RCA_LOCAL_REPOS_DIR is not set).")
        name = _relative(self.repository, "repository name")
        if len(name) != 1:
            raise RepoUnavailable("The repository name must be one directory name.")
        here = Path(root).expanduser()
        for part in (str(int(self.project_id)), name[0], *_relative(self.subpath.strip(), "path in the repository")):
            here = here / part
            try:
                mode = os.lstat(here).st_mode
            except OSError:
                raise RepoUnavailable(f"There is no local repository '{self.repository}' with that path.") from None
            if stat.S_ISLNK(mode):
                raise RepoUnavailable("The repository holds a symbolic link, which is not followed.")
            if not stat.S_ISDIR(mode):
                raise RepoUnavailable("The repository path is not a directory.")
        return here

    def _paths(self, top: Path) -> Iterator[tuple[str, str]]:
        """(path in the directory, path on disk) of every file that may be read, in no particular order."""
        todo, seen = [("", str(top))], 0
        while todo:
            prefix, directory = todo.pop()
            try:
                with os.scandir(directory) as entries:
                    found = sorted(entries, key=lambda e: e.name)
            except OSError:
                raise RepoUnavailable("The repository could not be read.") from None
            for entry in found:
                if entry.name in SKIP_DIRS:
                    continue
                if entry.is_symlink():
                    continue
                if entry.is_dir(follow_symlinks=False):
                    todo.append((f"{prefix}{entry.name}/", entry.path))
                elif entry.is_file(follow_symlinks=False) and not secret_file(entry.name):  # no pipes or devices
                    seen += 1
                    if seen > MAX_FILES:
                        raise RepoUnavailable(f"The repository has more than {MAX_FILES} files. Point the agent at a part of it.")
                    yield f"{prefix}{entry.name}", entry.path

    def _read(self, path: str) -> bytes | None:
        """The file, or None when it is too large."""
        try:
            handle = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(handle, "rb") as f:
                data = f.read(MAX_FILE_BYTES + 1)
        except OSError:
            raise RepoUnavailable("The repository could not be read.") from None
        return data if len(data) <= MAX_FILE_BYTES else None

    def snapshot(self, hints: Sequence[str] = ()) -> RepoSnapshot:
        """The text files worth reading. `commit_sha` is a hash of all of them, chosen or not, so it changes when the code
        does and not with the hints."""
        files: list[RepoFile] = []
        too_large, total = False, 0
        for path, on_disk in sorted(self._paths(self._top())):
            data = self._read(on_disk)
            if data is None:
                too_large = True
                continue
            if b"\0" in data:
                continue  # binary
            try:
                content = data.decode()
            except UnicodeDecodeError:
                continue
            total += len(data)
            if total > MAX_READ_BYTES:
                raise RepoUnavailable("The repository holds too much text. Point the agent at a part of it.")
            files.append(RepoFile(path=path, content=content, sha=hashlib.sha256(data).hexdigest()))
        digest = hashlib.sha256("".join(f"{f.path}\0{f.sha}\n" for f in files).encode(errors="surrogateescape")).hexdigest()
        chosen, left_out = select(files, hints, self.max_bytes)
        return RepoSnapshot(commit_sha=digest, files=chosen, truncated=left_out or too_large, source=RepoSourceKind.LOCAL,
                            repository=self.repository, branch=self.branch, subpath=self.subpath)
