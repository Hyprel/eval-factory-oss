# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A secret given as itself (NAME) or as the path of a file that holds it (NAME_FILE), as Kubernetes and Compose mount
them. The same rules as auth/secret-files.js: blank is unset, both set is refused, spaces and line ends around the file's
content are dropped."""
import os
from pathlib import Path


def at(path: str) -> Path:
    """Only a leading ~/ is the home folder: `~name` would fail for a name this machine does not know."""
    return Path(path).expanduser() if path.startswith("~/") else Path(path)


def unusable(name: str, path: str, why: str) -> str:
    """What is wrong with the path in the setting `name`. A secret pasted there by mistake must not reach the log, so what
    does not look like a path is not repeated."""
    if not path.startswith(("/", "~", ".")) or "://" in path or "\n" in path:
        return f"{name} must be a path to a file, such as /run/secrets/name"
    # a random secret can start like a path: only one whose folder is really there is repeated
    folder = os.path.dirname(at(path))
    known = os.path.exists(at(path)) or (folder not in ("", "/") and os.path.isdir(folder))
    return f"{name}: {why.format(path if known else 'the file it names')}"


def from_file(name: str, plain: str, path: str) -> tuple[str, str]:
    """(value, problem) of the setting `name`. The value is "" and the problem names the fix when it cannot be used."""
    path = path.strip()
    if not path:
        return plain, ""
    if plain.strip():
        return "", f"{name} and {name}_FILE are both set: keep one of them"
    try:
        value = at(path).read_text(encoding="utf-8").strip()
    except OSError as exc:
        return "", unusable(f"{name}_FILE", path, f"cannot read {{}} ({(exc.strerror or 'error').lower()})")
    except ValueError:
        return "", unusable(f"{name}_FILE", path, "{} is not a text file")
    return (value, "") if value else ("", unusable(f"{name}_FILE", path, "{} is empty"))
