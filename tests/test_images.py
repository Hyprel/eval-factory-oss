# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The self-hosted images and what installs them, as far as it can be checked without Docker: one version everywhere, the web
server's settings (selfhost/web/start.sh), and packing for a machine without internet. selfhost/scripts/install_test.py
does the rest with real containers."""
import importlib.util
import io
import json
import os
import re
import subprocess
import tarfile
import threading
import time
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "selfhost" / "scripts"


def first(*paths: str) -> Path:
    """A file at its place here, or at its place in the public repository."""
    return next(p for p in map(ROOT.joinpath, paths) if p.is_file())


COMPOSE = first("selfhost/compose.yaml", "compose.yaml")
BUILD = ROOT / "selfhost" / "compose.build.yaml"


def services(path: Path) -> dict:
    return yaml.safe_load(path.read_text())["services"]


def test_one_version_and_one_registry_everywhere():
    version = (ROOT / "selfhost" / "VERSION").read_text().strip()
    assert re.fullmatch(r"\d+\.\d+\.\d+(-[\w.]+)?", version)
    ours = {n: s["image"] for n, s in services(COMPOSE).items() if n not in ("postgres", "clickhouse")}
    registries = set()
    for name, image in ours.items():
        m = re.fullmatch(r"\$\{VOICE_BENCH_IMAGE_REPO:-(\S+?)\}/([a-z]+):\$\{VOICE_BENCH_VERSION:-(\S+?)\}", image)
        assert m and m[2] == ("backend" if name.startswith("worker-") else name.replace("-token", "")) and m[3] == version, image
        registries.add(m[1])
    assert len(registries) == 1
    assert services(COMPOSE)["postgres"]["image"] == "${VOICE_BENCH_POSTGRES_IMAGE:-postgres:18}"


def test_the_ready_made_install_builds_nothing_and_the_build_file_builds_every_image_of_ours():
    ready, build = services(COMPOSE), services(BUILD)
    assert not [n for n, s in ready.items() if "build" in s]
    assert set(build) == set(ready) - {"postgres", "clickhouse"}
    for service in build.values():
        assert service["image"].startswith("${VOICE_BENCH_IMAGE_REPO:-voice-bench}/")  # never under the published name by default
        assert {f"org.opencontainers.image.{k}" for k in ("title", "version", "revision", "source", "licenses")} <= set(service["build"]["labels"])


def test_an_older_install_keeps_its_data():
    """Compose finds volumes by project name and volume name: these are what installs already have."""
    compose = yaml.safe_load(COMPOSE.read_text())
    assert compose["name"] == "voice-bench"
    assert {"pgdata": {}, "authdata": {}, "appdata": {}, "sandbox-token": {}}.items() <= compose["volumes"].items()
    mounts = {n: {v.split(":")[0]: v.split(":")[1] for v in s.get("volumes", []) if not v.startswith("$")} for n, s in compose["services"].items()}
    assert mounts["postgres"] == {"pgdata": "/var/lib/postgresql"} and mounts["auth"] == {"authdata": "/app/data"}
    assert mounts["backend"] == {"appdata": "/app/data", "sandbox-token": "/run/sandbox-token"}


def test_the_image_and_proxy_settings_are_passed_on_and_explained():
    example, readme = (first(f"selfhost/{n}", n).read_text() for n in (".env.example", "README.md"))
    readme += "".join(p.read_text() for p in sorted((ROOT / "docs" / "self-hosting").glob("*.md")))
    assert services(COMPOSE)["web"]["environment"]["TRUSTED_PROXIES"] == "${TRUSTED_PROXIES:-}"
    for name in ("TRUSTED_PROXIES", "VOICE_BENCH_IMAGE_REPO", "VOICE_BENCH_VERSION", "VOICE_BENCH_POSTGRES_IMAGE"):
        assert f"\n{name}=\n" in example and name in readme, name


def test_base_images_are_pinned():
    for path in ("Dockerfile", "auth/Dockerfile", "sandbox/Dockerfile"):
        text = (ROOT / path).read_text()
        stages = set(re.findall(r"^FROM .* AS (\S+)$", text, re.M)) | {"scratch", "harvester-${INCLUDE_HARVESTER}"}
        for image in re.findall(r"^FROM (?:--\S+ )?(\S+)", text, re.M) + re.findall(r"^COPY --from=(\S+)", text, re.M):
            assert image in stages or re.search(r":[\w.-]+@sha256:[0-9a-f]{64}$", image), f"{path}: {image}"


def test_only_the_public_repository_can_publish():
    release = first("selfhost/github/release.yml", ".github/workflows/release.yml")
    jobs = yaml.safe_load(release.read_text())["jobs"]
    assert {n for n, j in jobs.items() if j["permissions"].get("packages") == "write"} == {"build", "publish"}
    if release.parent.name == "github":  # the source repository: nothing under .github/ may push an image to the registry
        for workflow in (ROOT / ".github" / "workflows").glob("*.yml"):
            assert "packages: write" not in workflow.read_text(), workflow.name
    for use in re.findall(r"uses: (\S+)", release.read_text()):
        assert re.search(r"@[0-9a-f]{40}$", use), use


def test_only_an_approved_commit_of_main_is_released(tmp_path):
    release = yaml.safe_load(first("selfhost/github/release.yml", ".github/workflows/release.yml").read_text())
    assert release[True] == {"push": {"tags": ["v[0-9]*"]}}  # YAML reads the key `on` as true
    jobs = release["jobs"]
    # GitHub starts `publish` only after the environment's reviewers approve, and only when both other jobs passed
    assert jobs["publish"]["environment"] == "release"
    assert set(jobs["publish"]["needs"]) == {"check", "build"} and jobs["build"]["needs"] == "check"
    for job in jobs.values():
        assert "if" not in job and "continue-on-error" not in job
    checkout, on_main = jobs["check"]["steps"][:2]
    assert checkout["uses"].startswith("actions/checkout@") and checkout["with"]["fetch-depth"] == 0  # without main's history there is nothing to compare with
    assert set(on_main) == {"name", "run"}

    def git(*args: str) -> None:
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.test", "-c", "commit.gpgsign=false", *args], cwd=tmp_path, check=True, capture_output=True)

    def allowed() -> bool:
        ran = subprocess.run(["bash", "-e", "-c", on_main["run"]], cwd=tmp_path, env={"PATH": os.environ["PATH"], "GITHUB_REF_NAME": "v1.2.3"}, capture_output=True, text=True)
        assert ran.returncode == 0 or "v1.2.3 is not on a commit of main" in ran.stdout, ran.stderr
        return ran.returncode == 0

    git("init", "-q", "-b", "main")
    for message in ("released", "later"):
        git("commit", "-q", "--allow-empty", "-m", message)
    git("update-ref", "refs/remotes/origin/main", "HEAD")
    assert allowed()
    git("checkout", "-q", "--detach", "HEAD~1")
    assert allowed()  # an older commit of main
    git("commit", "-q", "--allow-empty", "-m", "never merged")
    assert not allowed()


IMAGES_WORKFLOW = ROOT / ".github" / "workflows" / "images.yml"


@pytest.mark.skipif(not IMAGES_WORKFLOW.is_file(), reason="images.yml is not in the public repository")
def test_the_images_are_built_again_when_what_is_in_them_changes():
    patterns = yaml.safe_load(IMAGES_WORKFLOW.read_text())[True]["pull_request"]["paths"]

    def starts(path: str) -> bool:
        """GitHub's rule: ** is any path, * any name without a slash."""
        return any(re.fullmatch("[^/]*".join(".*".join(map(re.escape, part.split("**"))) for part in re.split(r"(?<!\*)\*(?!\*)", p)), path) for p in patterns)

    for path in ("backend/app/eval/sandbox_runner.py", "backend/app/recording_store.py", "backend/app/private_hosts.py", "backend/app/vault_check.py", "backend/app/db.py",
                 "backend/app/migrations/versions/x.py", "frontend/package.json", "frontend/pnpm-lock.yaml", "frontend/vite.config.ts", "auth/server.js", "sandbox/server.py",
                 "selfhost/web/nginx.conf", "Dockerfile", ".python-version", "uv.lock", "packages/piimask/pyproject.toml", "scripts/ci-buildx.sh",
                 "deploy/pii-profiles/banking-default.yaml", "docs/network.md", "docs/backend/app/doctor.md",
                 "backend/app/services/deletion.py"):
        assert (ROOT / path).exists() or path.endswith("x.py"), path
        assert starts(path), path
    for path in ("README.md", "tests/test_api.py", "docs/deploy.md", "e2e/README.md", "backend/app/routers/loop.py",
                 "frontend/src/App.tsx", "frontend/src/pages/Login.tsx"):  # ci.yml covers the rest of the app and UI-only page edits
        assert not starts(path), path
    triggers = yaml.safe_load(IMAGES_WORKFLOW.read_text())[True]
    assert triggers["push"] == {"branches": ["main"]}
    assert "paths" not in triggers["push"] and "paths-ignore" not in triggers["push"]
    assert triggers["workflow_dispatch"] is None


# the web server's settings


def start_web(tmp_path: Path, **env: str) -> tuple[subprocess.CompletedProcess, Path]:
    """start.sh with a fake nginx, writing below tmp_path instead of /tmp/voice-bench."""
    conf, bin_ = tmp_path / "conf", tmp_path / "bin"
    bin_.mkdir(exist_ok=True)
    (bin_ / "nginx").write_text('#!/bin/sh\necho "nginx $*"\n')
    (bin_ / "nginx").chmod(0o755)
    script = (ROOT / "selfhost" / "web" / "start.sh").read_text()
    assert script.count("conf=/tmp/voice-bench\n") == 1
    done = subprocess.run(["sh", "-c", script.replace("conf=/tmp/voice-bench\n", f"conf='{conf}'\n")], env={"PATH": f"{bin_}:{os.environ['PATH']}", **env}, capture_output=True, text=True)
    return done, conf


def test_the_web_server_trusts_nobody_by_default(tmp_path):
    done, conf = start_web(tmp_path)
    assert done.returncode == 0 and done.stdout == "nginx -g daemon off;\n", done.stderr
    assert (conf / "proxies.conf").read_text() == ""
    assert (conf / "backend.conf").read_text() == "proxy_pass http://backend:8765;\n"
    site = (ROOT / "selfhost" / "web" / "nginx.conf").read_text()
    assert site.count("include /tmp/voice-bench/proxies.conf;") == 1
    assert site.count("include /tmp/voice-bench/backend.conf;") == 2  # everything for the backend, and the webhooks inside it
    assert "X-Real-IP $remote_addr;" in site and "X-Forwarded-For $remote_addr;" in site


def test_the_web_server_takes_a_backend_and_trusted_proxies(tmp_path):
    done, conf = start_web(tmp_path, BACKEND_URL="http://[fd00::1]:9000/", TRUSTED_PROXIES="10.0.0.7, 10.0.0.0/8,\n2001:db8::/32,fd00::7,")
    assert done.returncode == 0, done.stderr
    assert (conf / "backend.conf").read_text() == "proxy_pass http://[fd00::1]:9000;\n"
    assert (conf / "proxies.conf").read_text().splitlines() == [
        "set_real_ip_from 10.0.0.7;", "set_real_ip_from 10.0.0.0/8;", "set_real_ip_from 2001:db8::/32;", "set_real_ip_from fd00::7;", "real_ip_header X-Forwarded-For;", "real_ip_recursive on;"]


@pytest.mark.parametrize(("name", "value"), [
    ("BACKEND_URL", "backend:8765"), ("BACKEND_URL", "https://backend"), ("BACKEND_URL", "http://backend/api"), ("BACKEND_URL", "http://a;evil on;"), ("BACKEND_URL", "http://a\nhttp://b"),
    ("TRUSTED_PROXIES", "0.0.0.0/0"), ("TRUSTED_PROXIES", "10.0.0.1,::/0"), ("TRUSTED_PROXIES", "::/00"), ("TRUSTED_PROXIES", "0.0.0.0/1,128.0.0.0/1"), ("TRUSTED_PROXIES", "10.0.0.0/07"), ("TRUSTED_PROXIES", "2000::/3"), ("TRUSTED_PROXIES", "2001:db8::/31"), ("TRUSTED_PROXIES", "proxy.corp"), ("TRUSTED_PROXIES", "10.0.0.1;"), ("TRUSTED_PROXIES", "*"),
])
def test_the_web_server_refuses_a_bad_setting(tmp_path, name, value):
    done, _ = start_web(tmp_path, **{name: value})
    assert done.returncode == 1 and done.stdout == "" and f"refusing to start: {name}" in done.stderr


# installs without internet

FAKE_DOCKER = r"""#!/usr/bin/env bash
# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
echo "$*" >>"$FAKE/calls"
now=old; ! grep -q "^load" "$FAKE/calls" || now=new
case "$1 $2" in
  "version -f") case "$3" in *APIVersion*) echo "${FAKE_API:-1.55}" ;; *) echo "${FAKE_PLATFORM:-linux/amd64}" ;; esac ;;
  "compose config" | "compose --project-directory") printf '%s\n' ${FAKE_IMAGES:-reg/x/web:1.2.3 reg/x/backend:1.2.3 postgres:18} ;;
  "image inspect")
    case "$4 $5" in
      *Architecture*) echo linux/amd64 ;;
      *postgres*) echo "sha256:$now" ;;                       # on the machine before
      *) [ "$now" = new ] && echo sha256:new || exit 1 ;;
    esac ;;
  "save "*) cat "$FAKE/images.tar" ;;
  "load "*) cat "$FAKE/loaded" ;;
  *) echo "unexpected: $*" >&2; exit 9 ;;
esac
"""


IMAGES = ["postgres:18", "reg/x/backend:1.2.3", "reg/x/web:1.2.3"]


def docker_archive(manifest: object, index: object = None, more: tuple[str, ...] = ()) -> bytes:
    """What `docker save` writes, as far as names go."""
    files = {"manifest.json": manifest if isinstance(manifest, str) else json.dumps(manifest), **{n: "[]" for n in more}}
    if index is not None:
        files["index.json"] = json.dumps(index)
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w") as tar:
        for name, text in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(text)
            tar.addfile(info, io.BytesIO(text.encode()))
    return out.getvalue()


def entries(*names: str) -> list[dict]:
    return [{"Config": f"blobs/{i}", "RepoTags": [n], "Layers": []} for i, n in enumerate(names)]


def containerd(*names: str) -> dict:
    return {"schemaVersion": 2, "manifests": [{"digest": "sha256:1", "annotations": {"io.containerd.image.name": n, "org.opencontainers.image.ref.name": "1"}} for n in names]}


@pytest.fixture
def docker(tmp_path):
    (tmp_path / "images.tar").write_bytes(docker_archive(entries(*IMAGES), containerd("docker.io/library/postgres:18", *IMAGES[1:])))
    (tmp_path / "loaded").write_text("".join(f"Loaded image: {n}\n" for n in IMAGES))
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "docker").write_text(FAKE_DOCKER)
    (tmp_path / "bin" / "docker").chmod(0o755)

    def script(path: Path, *args: str, **env: str) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(path), *args], capture_output=True, text=True,
                              env={"PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "FAKE": str(tmp_path), **env})
    return script


def test_what_is_packed_can_be_loaded(tmp_path, docker):
    out = tmp_path / "out"
    done = docker(SCRIPTS / "save-images.sh", str(out))
    assert done.returncode == 0, done.stderr
    assert "save --platform linux/amd64 postgres:18 reg/x/backend:1.2.3 reg/x/web:1.2.3" in (tmp_path / "calls").read_text()
    name = "voice-bench-1.2.3-linux-amd64"
    assert sorted(p.name for p in out.iterdir()) == [f"{name}.tar", f"{name}.tar.sha256"]
    subprocess.run(["tar", "xf", str(out / f"{name}.tar"), "-C", str(tmp_path)], check=True)
    folder = tmp_path / name
    for file in ("compose.yaml", ".env.example", "README.md", "LICENSE", "selfhost/compose.external-db.yaml", "selfhost/load_examples.py", "selfhost/clickhouse/config.xml", "selfhost/clickhouse/users.xml", "selfhost/connectors/turn_pairs.py", "selfhost/scripts/backup.py", "selfhost/scripts/restore.py", "docs/network.md", "docs/self-hosting/install.md", "images/images.tar.gz"):
        assert (folder / file).is_file(), file

    load = folder / "selfhost" / "scripts" / "load-images.sh"
    done = docker(load)
    assert done.returncode == 0, done.stderr
    for image in IMAGES:
        assert f"  {image}" in done.stdout and f"Loaded image: {image}\n" in done.stdout
    assert "WARNING: postgres:18 was already on this machine" in done.stderr and "backend" not in done.stderr
    other = docker(load, FAKE_PLATFORM="linux/arm64")
    assert other.returncode == 1 and "get the archive for linux/arm64" in other.stderr
    asked = docker(load, FAKE_IMAGES="other/web:1")
    assert asked.returncode == 1 and "VOICE_BENCH_IMAGE_REPO" in asked.stderr
    (folder / "images" / "images.tar.gz").write_bytes(b"changed")
    damaged = docker(load)
    assert damaged.returncode == 1 and "damaged" in damaged.stderr


@pytest.mark.parametrize("archive", [
    docker_archive(entries(*IMAGES, "nginx:latest")),
    docker_archive([*entries(*IMAGES), {"Config": "x", "RepoTags": None}]),
    docker_archive([*entries(*IMAGES), {"Config": "x", "RepoTags": []}]),
    docker_archive([*entries(*IMAGES), {"config": "x", "repotags": ["nginx:latest"]}]),
    docker_archive([{**e, "RepoTags": [*e["RepoTags"], "nginx:latest"]} for e in entries(*IMAGES)]),
    docker_archive(json.dumps(entries(*IMAGES, "nginx:latest")).replace("nginx", "\\u006eginx")),
    docker_archive(entries(*IMAGES[1:])),
    docker_archive(entries(*IMAGES), containerd(*IMAGES, "docker.io/library/nginx:latest")),
    docker_archive(entries(*IMAGES), more=("./manifest.json",)),
    docker_archive(entries(*IMAGES), more=("x/../index.json",)),
], ids=["another", "no-name", "empty-name", "other-case", "second-name", "escaped", "missing", "index", "second-manifest", "hidden-index"])
def test_an_archive_with_other_images_than_it_lists_is_not_loaded(tmp_path, docker, archive):
    (tmp_path / "images.tar").write_bytes(archive)
    assert docker(SCRIPTS / "save-images.sh", str(tmp_path)).returncode == 0
    subprocess.run(["tar", "xf", str(tmp_path / "voice-bench-1.2.3-linux-amd64.tar"), "-C", str(tmp_path)], check=True)
    done = docker(tmp_path / "voice-bench-1.2.3-linux-amd64" / "selfhost" / "scripts" / "load-images.sh")
    assert done.returncode == 1 and "does not hold exactly the images it lists" in done.stderr
    assert "\nload " not in (tmp_path / "calls").read_text()


@pytest.mark.parametrize(("line", "said"), [("Loaded image: nginx:latest", "not listed: nginx:latest"), ("Loaded image ID: sha256:abc", "not listed: one without a name")])
def test_an_image_docker_loaded_beside_the_listed_ones_is_reported(tmp_path, docker, line, said):
    """The lists inside the archive looked right, and Docker still loaded something else."""
    assert docker(SCRIPTS / "save-images.sh", str(tmp_path)).returncode == 0
    subprocess.run(["tar", "xf", str(tmp_path / "voice-bench-1.2.3-linux-amd64.tar"), "-C", str(tmp_path)], check=True)
    with (tmp_path / "loaded").open("a") as loaded:
        loaded.write(f"{line}\n")
    done = docker(tmp_path / "voice-bench-1.2.3-linux-amd64" / "selfhost" / "scripts" / "load-images.sh")
    assert "\nload " in (tmp_path / "calls").read_text()
    assert done.returncode == 1 and said in done.stderr and "done: go on" not in done.stdout


def test_packing_refuses_images_of_another_architecture(tmp_path, docker):
    done = docker(SCRIPTS / "save-images.sh", "--platform", "linux/arm64", str(tmp_path / "out"))
    assert done.returncode == 1 and "not linux/arm64" in done.stderr
    assert not list((tmp_path / "out").iterdir())


def test_packing_works_with_an_older_docker(tmp_path, docker):
    assert docker(SCRIPTS / "save-images.sh", str(tmp_path / "out"), FAKE_API="1.47").returncode == 0
    assert "save postgres:18 " in (tmp_path / "calls").read_text()


# publishing (selfhost/github/publish.py)

REPO = "ghcr.io/acme/bench"


class Registry(BaseHTTPRequestHandler):
    tags: dict[str, bytes]  # "name:reference" -> manifest
    packages: set[str]
    broken: int

    def do_GET(self):
        if self.path.startswith("/orgs/"):
            status, body = (200 if self.path.rsplit("%2F", 1)[1] in self.packages else 404), b"{}"
        elif self.path.startswith("/token"):
            status, body = 200, b'{"token": "t"}'
        else:
            name, _, reference = self.path.removeprefix("/v2/acme/bench/").partition("/manifests/")
            body = self.tags.get(f"{name}:{reference}", b'{"errors": [{"code": "MANIFEST_UNKNOWN"}]}')
            status = self.broken or (200 if f"{name}:{reference}" in self.tags else 404)
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def registry(tmp_path, monkeypatch):
    """publish.py against a registry of its own, where `docker buildx imagetools create` really makes the tag."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), Registry)
    Registry.tags, Registry.packages, Registry.broken = {}, {"backend", "auth", "web", "sandbox"}, 0
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("GH_TOKEN", "t")
    monkeypatch.setenv("GITHUB_ACTOR", "a")
    spec = importlib.util.spec_from_file_location("publish", ROOT / "selfhost" / "github" / "publish.py")
    assert spec and spec.loader
    publish = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(publish)
    publish.REGISTRY = publish.API = f"http://127.0.0.1:{server.server_port}"

    def create(cmd, check):
        assert cmd[:5] == ["docker", "buildx", "imagetools", "create", "-t"] and check
        name = cmd[5].removeprefix(f"{REPO}/")
        found = [m for source in cmd[6:] for m in json.loads(Registry.tags[source.removeprefix(f"{REPO}/").replace("@", ":")])["manifests"]]
        Registry.tags[name] = json.dumps({"manifests": found}).encode()
        create.made.append(name)

    create.made = []
    monkeypatch.setattr(publish.subprocess, "run", create)

    def build(run: str) -> None:
        for arch in publish.ARCHES:
            lines = []
            for name in publish.NAMES:
                body = json.dumps({"manifests": [{"digest": "sha256:" + sha256(f"{run}{arch}{name}{part}".encode()).hexdigest()} for part in ("image", "sbom")]}).encode()
                digest = "sha256:" + sha256(body).hexdigest()
                Registry.tags[f"{name}:{digest}"] = body
                lines.append(f"{name} {digest}\n")
            (tmp_path / f"digests-{arch}.txt").write_text("".join(lines))

    publish.build, publish.made = build, create.made
    yield publish
    server.shutdown()


def test_a_version_is_free_only_when_the_registry_says_so_for_every_image(registry):
    registry.check(REPO, "1.0.0")
    Registry.packages = set()  # before the first release
    registry.check(REPO, "1.0.0")
    Registry.packages = {"sandbox"}
    Registry.tags["sandbox:1.0.0"] = b'{"manifests": []}'
    with pytest.raises(registry.Stop, match="sandbox:1.0.0 is already published"):
        registry.check(REPO, "1.0.0")
    for Registry.broken in (401, 403, 429, 500):
        with pytest.raises(registry.Stop, match="cannot tell what is published"):
            registry.check(REPO, "1.0.0")
    registry.REGISTRY = registry.API = "http://127.0.0.1:1"
    with pytest.raises(registry.Stop, match="cannot tell what is published"):
        registry.check(REPO, "1.0.0")


def test_a_published_version_is_never_given_other_contents(registry, tmp_path):
    registry.build("first")
    registry.tag(REPO, "1.0.0", tmp_path)
    assert registry.made == ["backend:1.0.0", "auth:1.0.0", "web:1.0.0", "sandbox:1.0.0"]
    listed = (tmp_path / "images.sha256").read_text().splitlines()
    assert listed == [f"{sha256(Registry.tags[n]).hexdigest()}  {REPO}/{n.split(':')[0]}" for n in registry.made]
    registry.tag(REPO, "1.0.0", tmp_path)  # the job re-run
    assert len(registry.made) == 4
    published = dict(Registry.tags)
    del Registry.tags["auth:1.0.0"]  # stopped halfway
    registry.build("second")
    with pytest.raises(registry.Stop, match="backend:1.0.0 is already published with other contents"):
        registry.tag(REPO, "1.0.0", tmp_path)
    assert len(registry.made) == 4 and Registry.tags["web:1.0.0"] == published["web:1.0.0"]


@pytest.mark.parametrize("name", ["backend", "sandbox"])
@pytest.mark.parametrize("holds", ["other", "less", "nothing"])
def test_a_tag_that_does_not_hold_what_was_tested_stops_the_release(registry, tmp_path, monkeypatch, name, holds):
    """Docker said it made the tag, and the registry then answers something else for it: nothing may be signed."""
    registry.build("tested")
    make = registry.subprocess.run

    def made_wrong(cmd, check):
        make(cmd, check)
        if cmd[5] == f"{REPO}/{name}:1.0.0":
            held = json.loads(Registry.tags[f"{name}:1.0.0"])["manifests"]
            other = {"other": [*held[1:], {"digest": "sha256:" + "0" * 64}], "less": held[1:]}
            if holds == "nothing":
                del Registry.tags[f"{name}:1.0.0"]
            else:
                Registry.tags[f"{name}:1.0.0"] = json.dumps({"manifests": other[holds]}).encode()

    monkeypatch.setattr(registry.subprocess, "run", made_wrong)
    with pytest.raises(registry.Stop, match=f"{name}:1.0.0 does not hold what was tested"):
        registry.tag(REPO, "1.0.0", tmp_path)
    assert not (tmp_path / "images.sha256").exists()


# the vulnerability scan


def finding(severity: str, fixed: bool) -> dict:
    return {"vulnerability": {"severity": severity, "id": "CVE-1", "fix": {"state": "fixed", "versions": ["2"]} if fixed else {"state": "not-fixed", "versions": []}},
            "artifact": {"name": "lib", "version": "1"}}


@pytest.mark.parametrize(("found", "code"), [
    ([], 0), ([finding("High", True), finding("Critical", False)], 0), ([finding("Critical", True)], 1), (RuntimeError("no database"), 2), ([{"odd": 1}], 2)])
def test_the_scan_fails_only_for_a_critical_finding_with_a_fix(monkeypatch, capsys, found, code):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    import scan_images

    def scan(image, folder, db=None):
        if isinstance(found, Exception):
            raise found
        return found

    monkeypatch.setattr(scan_images, "scan", scan)
    monkeypatch.setattr(scan_images.sys, "argv", ["scan_images.py", "reg/x/web:1"])
    assert scan_images.main() == code
    out = capsys.readouterr().out
    assert ("The scan did not work" if code == 2 else "| reg/x/web:1 |") in out
    if isinstance(found, list) and finding("Critical", False) in found:
        assert "Critical, no fix yet: CVE-1 in lib 1 of reg/x/web:1" in out


def test_the_scan_and_the_content_check_leave_the_upstream_images_alone(monkeypatch, tmp_path):
    """Postgres and ClickHouse are not built here: they carry none of our labels, and their findings are not ours to fix."""
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import install_test
    import scan_images

    named = {n: f"reg/{n}:1" for n in ("backend", "auth", "web", "sandbox", "postgres", "clickhouse")}
    ours = [f"reg/{n}:1" for n in ("backend", "auth", "web", "sandbox")]
    scanned, saved = [], []

    def run(cmd, **more):
        labels = {f"org.opencontainers.image.{k}": "x" for k in ("title", "version", "licenses")}
        return subprocess.CompletedProcess(cmd, 0, json.dumps([{"Config": {"Labels": labels}}]) if "inspect" in cmd else "", "")

    def save(cmd, **more):
        saved.extend(cmd[2:])
        raise InterruptedError  # as far as this goes without Docker

    monkeypatch.setattr(install_test, "images", lambda: named)
    monkeypatch.setattr(install_test, "run", run)
    monkeypatch.setattr(install_test.subprocess, "Popen", save)
    with pytest.raises(InterruptedError):
        install_test.inside_images("canary")
    monkeypatch.setattr(scan_images, "images", lambda: named)
    monkeypatch.setattr(scan_images, "scan", lambda image, folder, db: scanned.append(image) or [])
    monkeypatch.setattr(scan_images.sys, "argv", ["scan_images.py"])
    monkeypatch.setenv("GRYPE_DB_CACHE_DIR", str(tmp_path / "db"))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    assert scan_images.main() == 0
    assert saved == scanned == ours


@pytest.fixture
def fake_installs(monkeypatch):
    """install_test.main() with installs that only keep count: which run, the most that ran at once, and what was done."""
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import install_test

    running, seen, lock = set(), {"most": 0, "logs": {}, "apart": []}, threading.Lock()

    def up(i):
        with lock:
            running.add(i.project)
            seen["most"] = max(seen["most"], len(running))
        time.sleep(0.02)  # long enough for the scenarios to overlap

    def down(i, volumes=True):
        with lock:
            running.discard(i.project)

    def run(cmd, **more):
        with lock:
            if cmd[:2] == ["docker", "ps"]:
                return subprocess.CompletedProcess(cmd, 0, "\n".join(p for p in running if cmd[-1].endswith("=" + p)), "")
            if cmd[:2] == ["docker", "stop"]:
                running.difference_update(cmd[4:])  # the fake's container ids are the project names
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def install(name, work, others=()):
        i = install_test.Install(name, work)
        i.others += [install_test.Install(n, work) for n in others]
        return i

    def database(i):
        up(i)
        copy, second = i.others
        up(copy)
        down(copy)
        up(second)

    def backup(i):
        for k in (i, *i.others):
            up(k)

    def apart(a, b):
        seen["apart"].append(b.project in running)

    monkeypatch.setattr(install_test, "run", run)
    monkeypatch.setattr(install_test, "images", lambda: {"postgres": "p"})
    monkeypatch.setattr(install_test, "inside_images", lambda canary: None)
    monkeypatch.setattr(install_test, "apart", apart)
    monkeypatch.setattr(install_test.Install, "up", up)
    monkeypatch.setattr(install_test.Install, "down", down)
    monkeypatch.setattr(install_test.Install, "logs", lambda i: seen["logs"].setdefault(i.name, i.project in running) and "")
    monkeypatch.setattr(install_test, "make_database_install", lambda work: install("database", work, ("database-copy", "database-second")))
    monkeypatch.setattr(install_test, "make_backup_installs", lambda work: install("backup", work, ("restored", "restored-again")))
    for name, job in (("default", up), ("http", up), ("database", database), ("backup", backup)):
        monkeypatch.setattr(install_test, f"start_{name}", job)

    def main(*args):
        monkeypatch.setattr(install_test.sys, "argv", ["install_test.py", *args])
        done = []
        thread = threading.Thread(target=lambda: done.append(install_test.main()), daemon=True)
        thread.start()
        thread.join(30)
        assert done, "the install test waits forever"
        return done[0]

    return install_test, main, seen


def test_at_once_limits_the_installs_that_run_and_the_one_signed_in_to_is_started_again(fake_installs):
    _, main, seen = fake_installs
    for _ in range(5):  # the scenarios get their places in another order each time
        seen["most"] = 0
        assert main("--at-once", "3") == 0
        assert seen["most"] <= 3
    assert seen["apart"] == [True] * 5  # `http` was stopped when its scenario ended


def test_without_at_once_installs_run_until_the_end(fake_installs):
    _, main, seen = fake_installs
    assert main() == 0
    assert seen["most"] == 7  # all but the copy that the database scenario removes itself


def test_a_failed_install_gives_its_logs_before_it_is_stopped(fake_installs, monkeypatch):
    install_test, main, seen = fake_installs

    def fails(i):
        i.up()
        raise install_test.Failed("made to fail")

    monkeypatch.setattr(install_test, "start_http", fails)
    assert main("--at-once", "1", "--only", "default,http") == 1
    assert seen["logs"] == {"http": True} and seen["most"] == 1


def test_at_once_below_what_a_scenario_needs_is_refused(fake_installs, monkeypatch, capsys):
    install_test, _, _ = fake_installs
    monkeypatch.setattr(install_test.sys, "argv", ["install_test.py", "--at-once", "2"])
    with pytest.raises(SystemExit):
        install_test.main()
    assert "--at-once 2 is too few: backup needs 3 running at once" in capsys.readouterr().err
