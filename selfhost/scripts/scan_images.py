#!/usr/bin/env python3
# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Look for known vulnerabilities in our images, with Grype in a container.

    python3 selfhost/scripts/scan_images.py [IMAGE ...]      # default: the four compose.yaml names, without Postgres and ClickHouse

Reports all; fails (exit 1) only on critical ones that have a fix: refresh the base images or upgrade the package.
Exit 2: the scan itself did not work, for whatever reason. Needs Docker and the network (Grype's database, about 100 MB).
GRYPE_DB_CACHE_DIR, when set, keeps that database between runs; otherwise each scan downloads it again.
"""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

from install_test import images

GRYPE = "anchore/grype:v0.124.0@sha256:4a04a5aa499cf7b31034a7a64adc098d642ab35b76535db878503dfacf8e9a77"
LEVELS = ("Critical", "High", "Medium", "Low", "Negligible", "Unknown")


def db_cache() -> Path:
    """The directory Grype keeps its vulnerability database in. Shared across images and CI runs when configured."""
    raw = os.environ.get("GRYPE_DB_CACHE_DIR", "").strip()
    path = Path(raw).expanduser() if raw else Path(tempfile.mkdtemp(prefix="vb-grype-db-"))
    path.mkdir(parents=True, exist_ok=True)
    return path.resolve()


def docker_down(text: str) -> bool:
    return "docker.sock" in text or "Cannot connect to the Docker daemon" in text or "Is the docker daemon running" in text


def scan(image: str, folder: Path, db: Path) -> list[dict[str, Any]]:
    """Grype gets a file, not Docker's socket, and runs as us: what it writes into `folder` stays ours to remove."""
    (folder / "tmp").mkdir(exist_ok=True)
    print(f"Scanning {image}", flush=True)
    last = ""
    for attempt in range(1, 6):
        saved = subprocess.run(["docker", "save", "-o", str(folder / "image.tar"), image], capture_output=True, text=True)
        if saved.returncode != 0:
            last = (saved.stderr or saved.stdout or f"docker save exited {saved.returncode}").strip()
            if docker_down(last) and attempt < 5:
                time.sleep(2 * attempt)
                continue
            raise RuntimeError(f"docker save {image}: {last[-2000:]}")
        done = subprocess.run(["docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}",
                               "-v", f"{folder}:/scan", "-v", f"{db}:/db",
                               "-e", "HOME=/scan/tmp", "-e", "TMPDIR=/scan/tmp",
                               "-e", "GRYPE_DB_CACHE_DIR=/db", "-e", "GRYPE_CHECK_FOR_APP_UPDATE=false",
                               GRYPE, "docker-archive:/scan/image.tar", "-o", "json", "--quiet"], capture_output=True, text=True)
        if done.returncode == 0:
            return json.loads(done.stdout)["matches"]
        last = (done.stderr or done.stdout or f"grype exited {done.returncode}").strip()
        if docker_down(last) and attempt < 5:
            time.sleep(2 * attempt)
            continue
        raise RuntimeError(f"grype {image} exited {done.returncode}: {last[-2000:]}")
    raise RuntimeError(f"scan {image}: {last[-2000:]}")


def report(found_in: dict[str, list[dict[str, Any]]]) -> int:
    """Print what was found; 1 when a critical one has a fix."""
    lines = ["| Image | " + " | ".join(LEVELS) + " |", "|---" * (len(LEVELS) + 1) + "|"]
    fixable: dict[str, set[tuple[str, ...]]] = {"Critical": set(), "High": set()}
    unfixed = set()  # named too, so that a person can judge them: a bare count hides what it is about
    for image, matches in found_in.items():
        found = set()
        for m in matches:
            weakness, package = m["vulnerability"], m["artifact"]
            fix = weakness.get("fix") or {}
            fixed_in = (", ".join(fix.get("versions") or []) or "a newer version") if fix.get("state") == "fixed" else ""
            found.add((weakness["severity"], weakness["id"], package["name"], package["version"], fixed_in))
            if fixed_in and weakness["severity"] in fixable:
                fixable[weakness["severity"]].add((image, weakness["id"], package["name"], package["version"], fixed_in))
            if not fixed_in and weakness["severity"] == "Critical":
                unfixed.add((image, weakness["id"], package["name"], package["version"]))
        count = Counter(severity for severity, *_ in found)
        lines.append(f"| {image} | " + " | ".join(str(count[level]) for level in LEVELS) + " |")
    lines.append("")
    for severity, rows in fixable.items():
        lines += [f"- {severity}: {cve} in {package} {version} of {image}, fixed in {fixed_in}" for image, cve, package, version, fixed_in in sorted(rows)]
    lines += [f"- Critical, no fix yet: {cve} in {package} {version} of {image}" for image, cve, package, version in sorted(unfixed)]
    print("\n".join(lines), flush=True)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as f:
            f.write("### Known vulnerabilities in the images\n\n" + "\n".join(lines) + "\n")
    if urgent := len(fixable["Critical"]):
        print(f"::error::{urgent} critical vulnerabilities have a fix. Refresh the base images' digests, or upgrade the package that is named.", flush=True)
        return 1
    print("No critical vulnerability with a fix.", flush=True)
    return 0


def main() -> int:
    folder = None
    try:
        chosen = sys.argv[1:] or [image for name, image in images().items() if name not in ("postgres", "clickhouse")]
        folder = Path(tempfile.mkdtemp(prefix="vb-scan-")).resolve()
        db = db_cache()
        lock_dir = db.parent / "locks" if os.environ.get("GRYPE_DB_CACHE_DIR", "").strip() else db
        lock_dir.mkdir(parents=True, exist_ok=True)
        lock_path = lock_dir / "grype.lock"
        with open(lock_path, "a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)  # one writer: two CI jobs must not refresh the database together
            return report({image: scan(image, folder, db) for image in chosen})
    except Exception as exc:  # a scan that broke is neither a pass nor a finding
        print(f"::error::The scan did not work: {type(exc).__name__}: {exc}", flush=True)
        return 2
    finally:
        if folder:
            shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
