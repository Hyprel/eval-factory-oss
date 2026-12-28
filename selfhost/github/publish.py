#!/usr/bin/env python3
# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The two steps of release.yml that must never overwrite a published version.

    publish.py check REPO VERSION          # before anything is built: is VERSION free for all four images?
    publish.py tag REPO VERSION FOLDER     # give the tested digests in FOLDER/digests-<arch>.txt their one version tag

REPO is ghcr.io/<owner>/<name>. A tag counts as free only when the registry says "not found"; any other answer stops the
release. `tag` looks at all four images before it writes the first tag. It may run again after stopping halfway: a tag
that already holds exactly these digests is left as it is, one that holds anything else stops it. It writes
FOLDER/images.sha256 (digest, image), the list the attestation is made for.
Needs GH_TOKEN and GITHUB_ACTOR, and for `tag` a `docker login`. Standard library only.
"""
from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from hashlib import sha256
from pathlib import Path
from typing import Any, Optional

NAMES = ("backend", "auth", "web", "sandbox")
ARCHES = ("amd64", "arm64")
REGISTRY = os.environ.get("REGISTRY_URL", "https://ghcr.io")
API = os.environ.get("GITHUB_API_URL", "https://api.github.com")
ACCEPT = "application/vnd.oci.image.index.v1+json,application/vnd.docker.distribution.manifest.list.v2+json,application/vnd.oci.image.manifest.v1+json,application/vnd.docker.distribution.manifest.v2+json"


class Stop(Exception):
    """Why the release must not go on."""


def ask(url: str, headers: dict[str, str]) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as answer:
            return answer.status, answer.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()
    except OSError as exc:
        raise Stop(f"{url.split('?')[0]} does not answer ({exc}): cannot tell what is published") from exc


def package_missing(path: str) -> bool:
    """GitHub says the package does not exist at all, as before a first release. The registry itself answers "denied" then."""
    owner, name = path.split("/", 1)
    status, _ = ask(f"{API}/orgs/{owner}/packages/container/{urllib.parse.quote(name, safe='')}",
                    {"Authorization": f"Bearer {os.environ['GH_TOKEN']}", "Accept": "application/vnd.github+json"})
    return status == 404


def manifest(repo: str, name: str, reference: str) -> Optional[tuple[str, dict[str, Any]]]:
    """(digest, manifest) of repo/name at a tag or digest; None when the registry says there is none."""
    path = f"{repo.split('/', 1)[1]}/{name}"
    basic = base64.b64encode(f"{os.environ['GITHUB_ACTOR']}:{os.environ['GH_TOKEN']}".encode()).decode()
    status, body = ask(f"{REGISTRY}/token?service=ghcr.io&scope=repository:{path}:pull", {"Authorization": f"Basic {basic}"})
    if status != 200:
        raise Stop(f"the registry gives no access to {repo}/{name} ({status}): cannot tell what is published")
    status, body = ask(f"{REGISTRY}/v2/{path}/manifests/{reference}", {"Authorization": f"Bearer {json.loads(body)['token']}", "Accept": ACCEPT})
    if status == 200:
        return f"sha256:{sha256(body).hexdigest()}", json.loads(body)
    if status == 404 and any(e.get("code") in ("MANIFEST_UNKNOWN", "NAME_UNKNOWN") for e in json.loads(body or b"{}").get("errors", [])):
        return None
    raise Stop(f"the registry answered {status} for {repo}/{name}:{reference}: cannot tell what is published")


def check(repo: str, version: str) -> None:
    for name in NAMES:
        if package_missing(f"{repo.split('/', 1)[1]}/{name}"):
            print(f"{name}: no such package yet")
        elif manifest(repo, name, version):
            raise Stop(f"{repo}/{name}:{version} is already published. A published version never changes: release a new one")
        else:
            print(f"{name}: {version} is free")


def parts(index: dict[str, Any]) -> set[str]:
    return {m["digest"] for m in index.get("manifests", [])}


def tag(repo: str, version: str, folder: Path) -> None:
    sources: dict[str, list[str]] = {name: [] for name in NAMES}
    for arch in ARCHES:
        listed = dict(line.split() for line in (folder / f"digests-{arch}.txt").read_text().splitlines())
        if set(listed) != set(NAMES) or not all(re.fullmatch(r"sha256:[0-9a-f]{64}", d) for d in listed.values()):
            raise Stop(f"digests-{arch}.txt does not name one digest for each of {', '.join(NAMES)}")
        for name, digest in listed.items():
            sources[name].append(digest)
    wanted, missing = {}, []
    for name in NAMES:  # look at everything first
        wanted[name] = set()
        for digest in sources[name]:
            found = manifest(repo, name, digest)
            if not found or not parts(found[1]):
                raise Stop(f"{repo}/{name}@{digest} is not in the registry")
            wanted[name] |= parts(found[1])
        there = manifest(repo, name, version)
        if not there:
            missing.append(name)
        elif parts(there[1]) != wanted[name]:
            raise Stop(f"{repo}/{name}:{version} is already published with other contents. A published version never changes: release a new one")
    for name in missing:
        subprocess.run(["docker", "buildx", "imagetools", "create", "-t", f"{repo}/{name}:{version}", *(f"{repo}/{name}@{d}" for d in sources[name])], check=True)
    lines = []
    for name in NAMES:
        final = manifest(repo, name, version)
        if not final or parts(final[1]) != wanted[name]:
            raise Stop(f"{repo}/{name}:{version} does not hold what was tested")
        lines.append(f"{final[0].removeprefix('sha256:')}  {repo}/{name}\n")
        print(f"{repo}/{name}:{version}  {final[0]}")
    (folder / "images.sha256").write_text("".join(lines))


def main() -> int:
    try:
        match sys.argv[1:]:
            case ["check", repo, version]:
                check(repo, version)
            case ["tag", repo, version, folder]:
                tag(repo, version, Path(folder))
            case _:
                print(__doc__, file=sys.stderr)
                return 2
    except Stop as exc:
        print(f"::error::{exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
