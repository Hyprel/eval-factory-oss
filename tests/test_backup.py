# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""selfhost/scripts/backup.py and restore.py without Docker: what an archive may hold, and, with a stand-in for the `docker`
command (fake_docker.py), what is left when either is stopped at any of its steps. selfhost/scripts/install_test.py backs up
and restores real installs."""
import contextlib
import fcntl
import hashlib
import io
import json
import os
import py_compile
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fake_docker
import pytest
from process_groups import kill_group

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "selfhost" / "scripts"))
import backup  # noqa: E402
import restore  # noqa: E402

GOOD = {"database/000000": b"dump" * 5000, "appdata/vault.key": b"key", "appdata/piimask.key": b"tag key", "authdata/auth.secret": b"secret", "settings/env": b"A=1\n", "appdata/recordings/call-1-ab.wav": b"RIFF" * 9000,
        "appdata/raw/p1/vapi/ab.gz": b"original"}


def manifest(files: dict[str, bytes], dropped: tuple = (), **change) -> dict:
    made = {"kind": backup.KIND, "format": 1, "version": "0.1.0", "created": "2026-12-23T00:00:00Z", "project": "p", "database": {"schema": "public", "revision": "abc", "server": 180000, "bytes": 1},
            "bucket": False, "vault_key": "", "auth_secret": "", "tag_key": "", "masking": True, "missing": [],
            "files": {n: {"size": len(c), "sha256": hashlib.sha256(c).hexdigest()} for n, c in files.items()}, **change}
    return {n: v for n, v in made.items() if n not in dropped}


def archive(path: Path, files: dict[str, bytes] = GOOD, more=(), after=(), **change) -> Path:
    """`more`: members before the manifest that it does not name; `after`: behind it."""
    def add(tar, member, content=b""):
        if isinstance(member, str):
            member = tarfile.TarInfo(member)
            member.size = len(content)
        tar.addfile(member, io.BytesIO(content))

    with tarfile.open(path, "w") as tar:
        for name, content in files.items():
            add(tar, name, content)
        for one in more:
            add(tar, *one)
        add(tar, "manifest.json", json.dumps(manifest(files, **change)).encode())
        for one in after:
            add(tar, *one)
    return path


def link(kind: bytes, name: str = "appdata/recordings/x", target: str = "/etc/passwd") -> tarfile.TarInfo:
    member = tarfile.TarInfo(name)
    member.type, member.linkname = kind, target
    return member


def test_a_good_archive_is_read_to_the_last_byte(tmp_path):
    seen = {}
    found = backup.Archive(archive(tmp_path / "a.tar"), None).walk(lambda m, f: seen.__setitem__(m.name, f.read()))
    assert seen == GOOD and found["version"] == "0.1.0"


@pytest.mark.parametrize("more", [
    [("connectors/../evil.py", b"x")], [("connectors/sub/a.py", b"x")], [("connectors/a.sh", b"x")], [("connectors/a\nb.py", b"x")],
    [("appdata/recordings/../../evil", b"x")], [("/etc/evil", b"x")], [("appdata/recordings//evil", b"x")], [("appdata/raw/../vault.key", b"x")], [("appdata/evil", b"x")], [("compose.override.yaml", b"x")],
    [("settings/secrets/..", b"x")], [("settings/secrets/a\\b", b"x")], [("appdata/recordings/a\nb", b"x")], [("appdata/vault.key", b"another")],
    [(link(tarfile.SYMTYPE),)], [(link(tarfile.LNKTYPE),)], [(link(tarfile.DIRTYPE),)], [(link(tarfile.CHRTYPE),)], [(link(tarfile.FIFOTYPE),)],
], ids=["connector-climbs", "connector-folder", "connector-other", "connector-newline", "climbs", "absolute", "empty-part", "out-of-raw", "unknown", "compose", "dots", "backslash", "newline", "twice", "symlink", "hardlink", "folder", "device", "pipe"])
def test_an_archive_with_anything_else_in_it_is_refused(tmp_path, more):
    with pytest.raises(backup.Stop, match="not part of a backup"):
        backup.Archive(archive(tmp_path / "a.tar", more=more), None).walk()


def test_an_archive_that_disagrees_with_its_manifest_is_refused(tmp_path):
    for n, options in enumerate((
            {"more": [("appdata/recordings/unnamed", b"x")]}, {"files": {n: c for n, c in GOOD.items() if n != "database/000000"}}, {"kind": "other"}, {"version": "../1"}, {"version": 1},
            {"database": {}}, {"bucket": 1}, {"tag_key": 1}, {"dropped": ("vault_key",)}, {"dropped": ("auth_secret",)}, {"masking": "yes"}, {"database": {"schema": "public", "revision": "abc", "server": 1, "bytes": -1}}, {"project": "a\x1b[2J"}, {"format": "1"}, {"missing": [1]}, {"files": {**GOOD, "database/000002": b"x"}}, {"files": {"database/000001": b"x", **GOOD}})):
        with pytest.raises(backup.Stop, match="damaged, changed or not complete"):
            backup.Archive(archive(tmp_path / f"{n}.tar", **options), None).walk()
    with pytest.raises(backup.Stop, match="newer Eval Factory"):
        backup.Archive(archive(tmp_path / "format.tar", format=2), None).walk()
    with pytest.raises(backup.Stop, match="goes on after its end"):
        backup.Archive(archive(tmp_path / "after.tar", after=[("settings/secrets/late", b"x")]), None).walk()


def test_every_damage_is_found(tmp_path):
    whole = archive(tmp_path / "a.tar").read_bytes()
    end = whole.index(b'"files"') + 200  # behind the content there is only padding
    for at in range(0, end, 1301):
        (tmp_path / "bad.tar").write_bytes(whole[:at])
        with pytest.raises(backup.Stop):
            backup.Archive(tmp_path / "bad.tar", None).walk()
    start = whole.index(b"dumpdump")
    for at in (start, start + 19_999, whole.index(b"RIFF") + 20_000):
        (tmp_path / "bad.tar").write_bytes(whole[:at] + bytes([whole[at] ^ 1]) + whole[at + 1:])
        with pytest.raises(backup.Stop, match="damaged"):
            backup.Archive(tmp_path / "bad.tar", None).walk()


def sealed(source: Path, target: Path, phrase: Path) -> Path:
    with open(source, "rb") as f, open(target, "w+b") as out:
        with backup.openssl(["-e", "-salt"], phrase, stdin=f, stdout=out) as proc:
            assert proc.wait() == 0
        length, salt = out.seek(0, os.SEEK_END), b"s" * 16
        out.write(backup.MARK + salt + backup.sealed_with(out, length, salt, phrase))
    return target


def passphrase(path: Path, text: str = "correct horse battery\n") -> Path:
    path.write_text(text)
    path.chmod(0o600)
    return path


@pytest.mark.parametrize("program", sorted({p for p in (shutil.which("openssl"), "/usr/bin/openssl") if p and os.path.exists(p)}))
def test_an_encrypted_archive_opens_only_with_its_passphrase(tmp_path, monkeypatch, program):
    """macOS has LibreSSL in /usr/bin: a file made with one opens with the other."""
    phrase, wrong = passphrase(tmp_path / "phrase"), passphrase(tmp_path / "wrong", "another long phrase\n")
    file = sealed(archive(tmp_path / "a.tar"), tmp_path / "a.tar.enc", phrase)
    assert b"vault.key" not in file.read_bytes()
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "openssl").symlink_to(program)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:{os.environ['PATH']}")
    assert backup.Archive(file, phrase).walk()["project"] == "p"
    with pytest.raises(backup.Stop, match="passphrase is wrong"):
        backup.Archive(file, wrong)
    with pytest.raises(backup.Stop, match="is encrypted"):
        backup.Archive(file, None)
    with pytest.raises(backup.Stop, match="is not encrypted"):
        backup.Archive(tmp_path / "a.tar", phrase)


def test_an_encrypted_backup_opens_without_the_script(tmp_path):
    """The command in README.md, for the day the script is lost."""
    phrase = passphrase(tmp_path / "phrase")
    made = sealed(archive(tmp_path / "a.tar"), tmp_path / "a.tar.enc", phrase).read_bytes()
    done = subprocess.run(["openssl", "enc", "-d", "-aes-256-cbc", "-md", "sha256", "-pbkdf2", "-iter", "600000", "-pass", f"file:{phrase}"], input=made[:-56], capture_output=True)
    assert done.stdout == (tmp_path / "a.tar").read_bytes()


def test_a_key_or_setting_is_never_large(tmp_path):
    with pytest.raises(backup.Stop, match="too large"):
        backup.Archive(archive(tmp_path / "a.tar", {**GOOD, "settings/secrets/big": b"x" * (backup.SMALL + 1)}), None).walk()


def test_a_changed_encrypted_archive_is_refused_before_it_is_decrypted(tmp_path, monkeypatch):
    phrase = passphrase(tmp_path / "phrase")
    whole = sealed(archive(tmp_path / "a.tar"), tmp_path / "a.tar.enc", phrase).read_bytes()

    def never(*args, **kwargs):
        raise AssertionError("it was decrypted")

    monkeypatch.setattr(backup, "openssl", never)
    for bad in (whole[:-1], whole[:-backup.SEAL], whole[:100], whole + b"x", *(whole[:at] + bytes([whole[at] ^ 1]) + whole[at + 1:] for at in (9, 5000, len(whole) - 60, len(whole) - 40, len(whole) - 1))):
        (tmp_path / "bad").write_bytes(bad)
        with pytest.raises(backup.Stop, match="damaged, changed"):
            backup.Archive(tmp_path / "bad", phrase)


def test_a_passphrase_that_is_short_or_that_others_can_read_is_refused(tmp_path):
    with pytest.raises(backup.Stop, match="12 characters"):
        backup.usable_passphrase(str(passphrase(tmp_path / "short", "\nsecond line is long enough")))
    open_to_all = passphrase(tmp_path / "open")
    for mode in (0o640, 0o604):
        open_to_all.chmod(mode)
        with pytest.raises(backup.Stop, match="others on this machine can read"):
            backup.usable_passphrase(str(open_to_all))
    open_to_all.chmod(0o600)
    assert backup.usable_passphrase(str(open_to_all)) == open_to_all


def test_versions_are_compared_as_numbers():
    order = ["0.1.0-rc.1", "0.1.0-rc.2", "0.1.0-rc.10", "0.1.0", "0.2.0", "0.10.0", "1.0.0"]
    assert sorted(reversed(order), key=backup.version_key) == order
    backup.version_key(backup.installed_version())



def files(tmp_path: Path, command: str, data: bytes = b"", *more: str) -> subprocess.CompletedProcess:
    """The program that runs in a container, here on folders."""
    return subprocess.run([sys.executable, "-I", "-c", backup.FILES, command, *(str(tmp_path / n) for n in ("app", "auth", "secrets")), *more], input=data, capture_output=True)


def sent(content: dict[str, bytes], end: bool = True) -> bytes:
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w|") as tar:
        for name, data in {**content, **({"end": b""} if end else {})}.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))
    return out.getvalue()


def tree(folder: Path) -> dict[str, bytes]:
    return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


BACKED_UP = {n: c for n, c in GOOD.items() if n.startswith(("appdata/", "authdata/"))}


@pytest.fixture
def volumes(tmp_path) -> Path:
    for name in ("app", "auth", "secrets", "pg"):
        (tmp_path / name).mkdir()
    return tmp_path


def test_the_files_arrive_as_they_were_and_private(volumes):
    done = files(volumes, "write", sent(BACKED_UP))
    assert done.returncode == 0, done.stderr
    assert {**{f"appdata/{n}": c for n, c in tree(volumes / "app").items()}, **{f"authdata/{n}": c for n, c in tree(volumes / "auth").items()}} == BACKED_UP
    modes = {str(p.relative_to(volumes)): p.stat().st_mode & 0o777 for p in volumes.rglob("*") if p.parent != volumes}
    assert modes == {"app/vault.key": 0o600, "app/piimask.key": 0o600, "auth/auth.secret": 0o600, "app/recordings": 0o750, "app/recordings/call-1-ab.wav": 0o640, "app/raw": 0o750, "app/raw/p1": 0o750, "app/raw/p1/vapi": 0o750,
                     "app/raw/p1/vapi/ab.gz": 0o640}


def test_files_that_do_not_arrive_completely_are_no_success_and_none_is_replaced(volumes):
    assert files(volumes, "write", sent(BACKED_UP, end=False)).returncode != 0
    before = tree(volumes)
    assert before and files(volumes, "write", sent({n: b"other" for n in BACKED_UP})).returncode != 0 and tree(volumes) == before


@pytest.mark.parametrize("at", ["app/recordings/a.wav", "auth/auth.secret", "pg/18/docker/PG_VERSION", "app/logs/x"])
def test_a_file_in_a_new_volume_is_seen(volumes, at):
    (volumes / "app" / "lost+found").mkdir()
    assert files(volumes, "inside").stdout.strip() == b""
    (volumes / at).parent.mkdir(parents=True, exist_ok=True)
    (volumes / at).symlink_to("/nowhere") if at.endswith("x") else (volumes / at).write_text("x")
    assert files(volumes, "inside").stdout.decode().strip() == str(volumes / at)


def test_reading_says_what_it_left_out(volumes):
    assert files(volumes, "write", sent(BACKED_UP)).returncode == 0
    (volumes / "app" / "logs").mkdir()
    (volumes / "app" / "logs" / "app.log").write_text("log")
    (volumes / "secrets" / "db-ca.pem").write_text("ca")
    (volumes / "secrets" / "linked").symlink_to("/etc/passwd")
    done = files(volumes, "read", b"", *(key.made for key in backup.KEYS.values()))
    assert done.returncode == 0, done.stderr
    with tarfile.open(fileobj=io.BytesIO(done.stdout)) as tar:
        found = {m.name: tar.extractfile(m).read() for m in tar}
    assert json.loads(found.pop("report.json")) == {"left_out": ["settings/secrets/linked"]}
    assert found == {**BACKED_UP, "settings/secrets/db-ca.pem": b"ca"} and all(backup.allowed(n) for n in found)




NEW_DB = {"revision": "r1", "tables": 30, "key": "new-key", "calls": {"1": "/app/data/recordings/call-1-new.wav"}, "originals": {"1": "/app/data/raw/p1/vapi/new.gz"}, "whose": "new", "waiting": 3}
NEW_FILES = {"database/000000": b"PLAIN-", "database/000001": b"DUMP" + json.dumps(NEW_DB).encode(), "settings/env": b"OPENAI_API_KEY=sk-made-up\nVOICE_BENCH_IMAGE_REPO: evil\nSECRETS_DIR: /etc\n",
             "appdata/vault.key": b"new-key", "authdata/auth.secret": b"new-secret", "appdata/piimask.key": b"new-tag-key", "appdata/recordings/call-1-new.wav": b"new sound 1", "appdata/raw/p1/vapi/new.gz": b"new original 1"}
FINE = {"vault_key": backup.fingerprint(b"new-key"), "auth_secret": backup.fingerprint(b"new-secret"), "tag_key": backup.fingerprint(b"new-tag-key"), "database": {"schema": "public", "revision": "r1", "server": 180000, "bytes": 1000}}
ENV = "OPENAI_API_KEY=mine\n# a comment\n"
BESIDE = ("--as", "second", "--port", "1")  # nothing listens on port 1
EMPTY = {"revision": "", "calls": {}, "tables": 0}
OWN = "OPENAI_API_KEY=mine\nCOMPOSE_PROJECT_NAME=second\nVOICE_BENCH_DATABASE_URL=postgresql://u:p@db/x\n"
MARK = f"{restore.UNFINISHED}="


class Machine:
    """An install on the stand-in for Docker (fake_docker.py): a folder and a project."""

    def __init__(self, home: Path, folder: Path, project: str = "voice-bench") -> None:
        self.home, self.folder, self.project = home, folder, project

    @property
    def state(self) -> dict:
        return json.loads((self.home / "state.json").read_text())

    def set(self, **more) -> None:
        (self.home / "state.json").write_text(json.dumps({**self.state, **more}))

    def run(self, name: str, *args, **env) -> subprocess.CompletedProcess:
        orders = {n: env.pop(n) for n in ("KILL", "FAIL") if n in env}  # for fake_docker.py, which does not get what the shell exports
        (self.home / "orders").write_text(json.dumps(orders))
        try:
            return subprocess.run(self.command(name, *args), env=self.env(**env), cwd=self.folder, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=300)
        finally:
            (self.home / "orders").unlink()

    def command(self, name: str, *args) -> list[str]:
        return [sys.executable, "-S", str(self.folder / "selfhost" / "scripts" / name), *map(str, args)]

    def env(self, **more) -> dict[str, str]:
        return {"PATH": f"{self.home / 'bin'}:{os.environ['PATH']}", "HOME": str(self.home), **more}

    def shell(self, command: str) -> int:
        """What a person types in the install's folder."""
        return subprocess.run(["sh", "-c", command], env=self.env(), cwd=self.folder, capture_output=True, timeout=60).returncode

    def restore(self, *args, code: int = 0, **env) -> str:
        (self.home / "log").write_text("")
        done = self.run("restore.py", *args, **env)
        said = done.stdout + done.stderr
        assert done.returncode == code and "Traceback" not in said, said
        return said

    @property
    def log(self) -> list[str]:
        return (self.home / "log").read_text().splitlines()

    def volume(self, name: str) -> Path:
        return self.home / "vol" / f"{self.project}_{name}"

    def runs(self) -> bool:
        return self.state["app"].get(self.project, False)

    def starts(self) -> bool:
        """Somebody types `docker compose up -d`."""
        return self.shell("docker compose up -d") == 0

    def whose(self) -> str:
        """Whose data the app runs on: old, new, or empty. Never a mixture."""
        state, env = self.state, fake_docker.env_file(self.folder / ".env")
        db = state["own"][env["VOICE_BENCH_DATABASE_URL"].rsplit("/", 1)[1]] if env.get("VOICE_BENCH_DATABASE_URL") else state["dbs"][self.project]["voicebench"]
        if "whose" not in db:
            return "empty"
        whose = db["whose"]
        key = env.get("VAULT_KEY") or (self.volume("appdata") / "vault.key").read_text()
        assert key == f"{whose}-key" and (self.volume("authdata") / "auth.secret").read_text() == f"{whose}-secret"
        assert (env.get("PIIMASK_TAG_KEY") or (self.volume("appdata") / "piimask.key").read_text()) == f"{whose}-tag-key"
        for n, path in db["calls"].items():
            assert (self.volume("appdata") / "recordings" / Path(path).name).read_text() == f"{whose} sound {n}"
        for n, path in db["originals"].items():
            assert (self.volume("appdata") / path.removeprefix(backup.DATA)).read_text() == f"{whose} original {n}"
        return whose

    def everything(self) -> tuple:
        """Every file of the install's folder and volumes with its time and rights, its database, containers and whether it runs."""
        folders = [self.folder, *(self.volume(v) for v in ("pgdata", "appdata", "authdata"))]
        found = [(str(p.relative_to(f)), p.lstat().st_mtime_ns, p.lstat().st_mode, p.read_bytes() if p.is_file() else b"") for f in folders for p in sorted(f.rglob("*"))]
        state = self.state
        return found, [state[k].get(self.project) for k in ("dbs", "containers", "app", "roles")], sorted(v for v, owner in state["volumes"].items() if owner == self.project)

    def made(self) -> bool:
        """Something of this project is on the machine."""
        state = self.state
        return self.project in state["containers"] or self.project in state["volumes"].values()


@pytest.fixture(scope="session")
def fake(tmp_path_factory) -> Path:
    """fake_docker.py where this test run alone imports it from, compiled once: a `docker` call then loads the bytecode."""
    folder = tmp_path_factory.mktemp("fake")
    shutil.copy(ROOT / "tests" / "fake_docker.py", folder)
    assert Path(py_compile.compile(str(folder / "fake_docker.py"), doraise=True)).is_file()
    return folder


@pytest.fixture
def machine(tmp_path, fake) -> Machine:
    """A machine with an install that runs, `voice-bench`."""
    folder = unpacked(tmp_path / "install")
    (folder / ".env").write_text(ENV)
    home = tmp_path / "home"
    home.mkdir()
    fake_docker.new_machine(home, folder)
    (home / "bin").mkdir()
    run = f'import sys; sys.path.insert(0, "{fake}"); import fake_docker; fake_docker.main()'  # imported, so not compiled again each time
    (home / "bin" / "docker").write_text(f"#!/bin/sh\nFAKE='{home}' exec {sys.executable} -S -P -c '{run}' \"$@\"\n")
    (home / "bin" / "docker").chmod(0o755)
    return Machine(home, folder)


@pytest.fixture
def second(machine) -> Machine:
    """A new folder on that machine, for a second install."""
    return Machine(machine.home, unpacked(machine.folder.parent / "new-folder"), "second")


@pytest.fixture
def bare(machine) -> Machine:
    """A machine without an install."""
    machine.set(volumes={}, containers={}, app={}, dbs={}, roles={})
    shutil.rmtree(machine.home / "vol")
    return Machine(machine.home, unpacked(machine.folder.parent / "new-folder"))


def unpacked(folder: Path) -> Path:
    (folder / "selfhost" / "scripts").mkdir(parents=True)
    (folder / "selfhost" / "secrets").mkdir()
    (folder / "compose.yaml").write_text("services: {}  # ${VOICE_BENCH_PORT} ${VOICE_BENCH_DATABASE_URL}\n")
    for name in ("backup.py", "restore.py"):
        shutil.copy(ROOT / "selfhost" / "scripts" / name, folder / "selfhost" / "scripts")
    shutil.copy(ROOT / "selfhost" / "VERSION", folder / "selfhost")
    return folder


def twins(one: Machine, two: Machine, to: Path) -> tuple[Machine, Machine]:
    """The same machine with both installs once more, to try something else on it."""
    to.mkdir()
    home = fake_docker.copy_machine(one.home, to / "home")
    (home / "bin" / "docker").write_text((home / "bin" / "docker").read_text().replace(str(one.home), str(home)))
    return Machine(home, Path(shutil.copytree(one.folder, to / "install")), one.project), Machine(home, Path(shutil.copytree(two.folder, to / "new-folder")), two.project)


@pytest.fixture
def new(tmp_path) -> Path:
    return archive(tmp_path / "new.tar", NEW_FILES, **FINE)


def removal(said: str) -> str:
    """The command that restore.py printed."""
    return next(line.strip() for line in said.splitlines() if line.strip().startswith("docker ") and line.endswith(" down -v"))


def test_a_restore_on_a_new_machine(bare, new):
    said = bare.restore(new, VOICE_BENCH_IMAGE_REPO="mine")
    assert "restored. voice-bench runs" in said and "1 accounts, 1 conversations and 1 recordings and 1 original messages" in said
    assert backup.NOT_COPIED in said
    assert bare.runs() and bare.whose() == "new" and bare.state["roles"] == {"voice-bench": []} and sorted(bare.state["dbs"]["voice-bench"]) == ["postgres", "voicebench"]
    found = fake_docker.env_file(bare.folder / ".env")
    assert len(found.pop("POSTGRES_PASSWORD")) == 48
    assert found == {"VOICE_BENCH_IMAGE_REPO": "mine", "OPENAI_API_KEY": "sk-made-up", "COMPOSE_PROJECT_NAME": "voice-bench"}  # and nothing else from the backup
    assert "not in this one: SECRETS_DIR. " in said and "evil" not in said
    assert (bare.folder / ".env").stat().st_mode & 0o777 == 0o600 and not list(bare.folder.glob(".env.*"))
    assert all("-U voicebench_restore " in c for c in bare.log if "pg_restore" in c)


def test_a_restore_beside_an_install_does_not_touch_it(machine, second, new):
    before = machine.everything()
    second.restore(*BESIDE, new)
    assert machine.everything() == before and machine.runs() and machine.whose() == "old"
    assert second.runs() and second.whose() == "new"
    found = fake_docker.env_file(second.folder / ".env")
    assert (found["COMPOSE_PROJECT_NAME"], found["COOKIE_PREFIX"], found["VOICE_BENCH_PORT"]) == ("second", "second", "1") and restore.UNFINISHED not in found


@pytest.mark.parametrize("own", [False, True], ids=["bundled", "own database"])
def test_jobs_that_waited_in_the_backup_do_not_run_in_the_copy(second, new, tmp_path, own):
    if own:
        own_database(second)
    options = () if own else BESIDE
    said = second.restore(*options, new)
    assert "3 background jobs waited or ran" in said and second.whose() == "new" and "ran" not in second.state
    second.shell(f"docker compose -p {second.project} down -v")
    if own:
        second.set(own={"x": EMPTY})
    (second.folder / ".env").write_text(OWN) if own else (second.folder / ".env").unlink()
    old = {**NEW_DB}
    del old["waiting"]  # from before there was a queue
    said = second.restore(*options, archive(tmp_path / "old.tar", {**NEW_FILES, "database/000001": b"DUMP" + json.dumps(old).encode()}, **FINE))
    assert "background jobs" not in said and second.whose() == "new"


def test_a_missing_clickhouse_image_stops_a_restore_before_anything_is_made(bare, new):
    bare.set(override={"services": {"clickhouse": {"image": "clickhouse:1", "volumes": []}}}, missing_image=True)
    assert "fetching clickhouse:1" in bare.restore(new, code=1)
    assert not bare.made()


def only_volumes(m: Machine) -> None:
    m.set(containers={}, app={})


def only_containers(m: Machine) -> None:
    m.set(volumes={})


def one_volume(m: Machine) -> None:
    """Known by its name alone: Docker made it, not Compose."""
    m.set(containers={}, app={}, volumes={"voice-bench_authdata": ""})


@pytest.mark.parametrize("left", [lambda m: None, only_volumes, only_containers, one_volume], ids=["running", "after `down`", "containers only", "one volume without a label"])
def test_a_project_that_is_there_is_refused_whatever_is_left_of_it(machine, second, new, left):
    left(machine)
    before, folder, state = machine.everything(), tree(second.folder), machine.state
    for where in (machine, second):  # in its own folder, and in another one without --as
        assert "a restore only fills a new install" in where.restore(new, code=1)
    assert "a restore only fills a new install" in second.restore("--as", "voice-bench", "--port", "1", new, code=1)
    assert machine.everything() == before and tree(second.folder) == folder and machine.state == state


def test_there_is_no_option_around_it(machine, new):
    before = machine.everything()
    for option in ("--yes", "--force", "--undo", "--finish"):
        assert "unrecognized arguments" in machine.restore(option, new, code=2)
    assert machine.everything() == before


def own_database(second: Machine) -> None:
    second.set(own={"x": EMPTY, "other": {**NEW_DB, "whose": "somebody"}})
    (second.folder / ".env").write_text(OWN)


@pytest.mark.parametrize("own", [False, True], ids=["bundled", "own database"])
def test_a_restore_killed_at_any_step(machine, second, new, tmp_path, own):
    """Before and after each command that changes something in Docker: the old install is untouched, and the new one starts with all
    the data or not at all. The printed command removes it and nothing else, and then the restore works."""
    if own:
        own_database(second)
    options = () if own else BESIDE
    _, whole = twins(machine, second, tmp_path / "whole")
    whole.restore(*options, new)
    steps = sorted({int(n) for n in (whole.home / "changes").read_text().split()})
    assert len(steps) >= (4 if own else 7) and whole.whose() == "new"

    def one(step: tuple[int, str]) -> tuple[bool, bool]:
        old, m = twins(machine, second, tmp_path / f"{step[0]}-{step[1]}")
        before = old.everything()
        done = m.run("restore.py", *options, new, KILL=f"{step[0]}:{step[1]}")
        assert done.returncode == -signal.SIGKILL and old.everything() == before, (step, done.stdout + done.stderr)
        _, tried = twins(old, m, tmp_path / f"{step[0]}-{step[1]}-tried")
        started = tried.starts()
        if started:
            assert tried.whose() == "new", step
        said = m.run("restore.py", *options, new)
        refused = said.returncode != 0
        if refused:
            assert ("on this machine already" if started else "did not finish") in said.stderr, (step, said.stderr)
            assert m.shell(removal(done.stdout if started else said.stderr)) == 0 and not m.made(), step
            if own:
                m.set(own={**m.state["own"], "x": EMPTY})
            m.restore(*options, new)
        assert m.runs() and m.whose() == "new" and old.everything() == before, step
        assert not own or m.state["own"]["other"]["whose"] == "somebody"
        return started, refused

    with ThreadPoolExecutor(4) as pool:  # beside the other test workers, each of these is several processes
        found = list(pool.map(one, [(n, when) for n in steps for when in ("before", "after")]))
    assert found[0] == (False, False) and found[-1] == (True, True) and (False, True) in found


FAILS = ("create --no-build", " PROGRAM inside", " PROGRAM write", "--wait postgres", "pg_restore", "up -d --no-build", "doctor --json")


@pytest.mark.parametrize("own", [False, True], ids=["bundled", "own database"])
def test_when_a_step_fails(machine, second, new, tmp_path, own):
    if own:
        own_database(second)
    options = () if own else BESIDE

    def one(n: int, text: str) -> None:
        if own and text in ("--wait postgres", "pg_restore"):  # there is no such step; the older way of loading is a `bash`
            return
        old, m = twins(machine, second, tmp_path / str(n))
        before = old.everything()
        said = m.restore(*options, new, code=1, FAIL=text)
        assert ("made to fail" in said or "doctor gave no answer" in said) and "THE RESTORE IS NOT COMPLETE" in said, said
        assert ("make a new, empty one" in said) is own
        assert not m.runs() and not m.starts() and old.everything() == before, text
        assert "did not finish" in m.restore(*options, new, code=1), text
        assert m.shell(removal(said)) == 0 and not m.made() and old.everything() == before
        if own:
            m.set(own={"x": EMPTY})
        m.restore(*options, new)
        assert m.whose() == "new" and MARK not in (m.folder / ".env").read_text()

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, range(len(FAILS)), FAILS))


def test_the_removal_names_the_project_because_without_env_compose_takes_the_default_one(machine, second, new):
    before = machine.everything()
    command = removal(second.restore(*BESIDE, new, code=1, FAIL="pg_restore"))
    (second.folder / ".env").unlink()
    assert second.shell(command) == 0 and not second.made() and machine.everything() == before


def test_an_app_that_does_not_start_or_runs_on_nothing_is_no_success(machine, second, new, tmp_path):
    for n, (trouble, said) in enumerate((("broken", "starting the app failed"), ("wiped", "does not see the restored accounts"))):
        old, m = twins(machine, second, tmp_path / str(n))
        m.set(**{trouble: True})
        assert said in m.restore(*BESIDE, new, code=1)
        m.set(broken=False)
        assert not m.runs() and not m.starts() and old.whose() == "old"


def test_a_key_that_does_not_open_the_data_is_found_by_doctor(second, tmp_path):
    other = archive(tmp_path / "other.tar", {**NEW_FILES, "appdata/vault.key": b"unrelated"}, **{**FINE, "vault_key": backup.fingerprint(b"unrelated")})
    assert "vault key: 1 of 1" in second.restore(*BESIDE, other, code=1)
    assert not second.runs() and not second.starts()


def test_a_volume_that_is_on_the_folder_of_another_install_is_not_filled(machine, second, new):
    """compose.override.yaml, copied from the old folder, can put the new project's volumes where the old one's are."""
    (second.home / "vol" / "second_appdata").symlink_to(machine.volume("appdata"))
    before = machine.everything()
    assert "a new volume of second is not empty" in second.restore(*BESIDE, new, code=1)
    assert machine.everything() == before and "second" not in second.state["dbs"]


def test_data_that_is_not_in_a_volume_is_refused(machine, second, new, tmp_path):
    machine.set(mounts={"backend": {"type": "bind", "source": "/srv/data", "target": "/app/data"}})
    before = machine.everything()
    assert "appdata is not a Docker volume here, but the folder /srv/data" in second.restore(*BESIDE, new, code=1)
    assert "is not a Docker volume here" in back_up(machine, tmp_path / "a.tar", code=1)
    machine.set(mounts={"postgres": {"type": "bind", "source": "/srv/pg", "target": "/var/lib/postgresql"}})
    assert "pgdata is not a Docker volume here" in second.restore(*BESIDE, new, code=1)
    back_up(machine, tmp_path / "a.tar")  # Postgres itself makes the dump, wherever it keeps its files
    machine.set(mounts={})
    assert machine.everything() == before and not second.made()


def test_the_backups_keys_are_set_in_env_and_nothing_else(second, tmp_path):
    env = b"VAULT_KEY: \"new-key\"\nVOICE_BENCH_IMAGE_REPO: evil\nBETTER_AUTH_SECRET_FILE=/run/voice-bench/auth\n"
    files = {n: c for n, c in NEW_FILES.items() if n not in ("appdata/vault.key", "authdata/auth.secret")} | {"settings/env": env, "settings/secrets/auth": b"new-secret\n"}
    mine = ENV + "COMPOSE_PROJECT_NAME=second"  # without a line end
    (second.folder / ".env").write_text(mine)
    second.restore(archive(tmp_path / "set.tar", files, **FINE))
    assert (second.folder / ".env").read_text().startswith(mine + "\n")
    found = fake_docker.env_file(second.folder / ".env")
    assert found == {"OPENAI_API_KEY": "mine", "COMPOSE_PROJECT_NAME": "second", "VAULT_KEY": "new-key", "VAULT_KEY_FILE": "", "BETTER_AUTH_SECRET": "new-secret", "BETTER_AUTH_SECRET_FILE": ""}
    assert not list((second.folder / "selfhost" / "secrets").iterdir())


def without(*names: str) -> dict[str, bytes]:
    return {n: c for n, c in NEW_FILES.items() if n not in names}


@pytest.mark.parametrize(("settings", "secret"), [(b"PIIMASK_TAG_KEY='new-tag-key'\n", {}), (b"PIIMASK_TAG_KEY_FILE=/run/voice-bench/tags\n", {"settings/secrets/tags": b"new-tag-key\n"})], ids=["setting", "file"])
@pytest.mark.parametrize("mine", ["", "PIIMASK_TAG_KEY=another\n"], ids=["", "with another one here"])
def test_the_key_of_the_masking_tags_is_taken_over(second, tmp_path, settings, secret, mine):
    """With another one the same phone number gets another tag, and nothing says so."""
    (second.folder / ".env").write_text("COMPOSE_PROJECT_NAME=second\n" + mine)
    said = second.restore(archive(tmp_path / "a.tar", without("appdata/piimask.key") | {"settings/env": settings} | secret, **FINE))
    found = fake_docker.env_file(second.folder / ".env")
    assert (found["PIIMASK_TAG_KEY"], found["PIIMASK_TAG_KEY_FILE"]) == ("new-tag-key", "") and "new-tag-key" not in said


def test_without_the_key_of_the_masking_tags_in_it_a_backup_is_refused(second, tmp_path):
    lost = archive(tmp_path / "lost.tar", without("appdata/piimask.key"), **FINE)
    assert "does not hold the PIIMASK_TAG_KEY" in second.restore(*BESIDE, lost, code=1) and not second.made()
    (second.folder / ".env").write_text("COMPOSE_PROJECT_NAME=second\nPIIMASK_TAG_KEY=new-tag-key\n")  # as the message says
    second.restore(lost)


def test_an_install_that_has_not_made_a_tag_key_yet(machine, second, tmp_path):
    """Masking off, or an app from before there was any: complete, and the restored install makes its own."""
    (machine.volume("appdata") / "piimask.key").unlink()
    assert "tag_key: there is none" in back_up(machine, tmp_path / "lost.tar", code=3)  # the app makes one at its start: it was deleted
    dbs = machine.state["dbs"]
    dbs["voice-bench"]["voicebench"]["masks"] = False
    machine.set(dbs=dbs)
    back_up(machine, tmp_path / "older.tar")
    (machine.folder / ".env").write_text(ENV + "PII_MASKING=false\n")
    dbs["voice-bench"]["voicebench"]["masks"] = True
    machine.set(dbs=dbs)
    back_up(machine, tmp_path / "off.tar")
    found = backup.Archive(tmp_path / "off.tar", None).walk()
    assert found["tag_key"] == "" and found["masking"] is False
    said = second.restore(*BESIDE, tmp_path / "off.tar")
    assert "PIIMASK_TAG_KEY" not in said + (second.folder / ".env").read_text() and not (second.volume("appdata") / "piimask.key").exists()


@pytest.mark.parametrize("masks", [True, False], ids=["with masking", "before masking"])
def test_a_backup_from_before_the_tag_key_was_kept(second, tmp_path, masks):
    files = without("appdata/piimask.key") | {"database/000001": b"DUMP" + json.dumps({**NEW_DB, "masks": masks}).encode(), "settings/env": b"PIIMASK_TAG_KEY=known\n"}
    old = archive(tmp_path / "old.tar", files, **{n: v for n, v in FINE.items() if n != "tag_key"}, dropped=("tag_key", "masking"))
    said = second.restore(*BESIDE, old)
    assert said.count("made before backup.py kept the key of the masking tags") == masks
    assert "not in this one: PIIMASK_TAG_KEY. " in said and "known" not in said and "masking" not in said.replace("masking tags", "")


@pytest.mark.parametrize(("there", "here", "said"), [(True, "false", "was on in the backup's install and is off here"), (False, "", "was off in the backup's install and is on here"), (True, "true", ""), (False, "off", "")])
def test_masking_that_is_on_in_one_and_off_in_the_other_is_said(second, tmp_path, there, here, said):
    (second.folder / ".env").write_text(f"COMPOSE_PROJECT_NAME=second\nPII_MASKING={here}\n")
    found = second.restore(archive(tmp_path / "a.tar", NEW_FILES, **FINE, masking=there))
    assert (said in found) if said else ("the backup's install and is" not in found)
    assert (second.volume("appdata") / "piimask.key").read_text() == "new-tag-key"


def test_which_detectors_the_backup_had_is_said(second, tmp_path):
    env = b"PIIMASK_CONFIG=deploy/pii-profiles/banking-default.yaml\nPII_MASKING=true\n"
    said = second.restore(*BESIDE, archive(tmp_path / "a.tar", {**NEW_FILES, "settings/env": env}, **FINE))
    assert "not in this one: PIIMASK_CONFIG, PII_MASKING. " in said and "PII" not in (second.folder / ".env").read_text()


def test_a_key_the_backup_does_not_hold_stops_the_restore(second, new, tmp_path):
    lost = archive(tmp_path / "lost.tar", NEW_FILES, **{**FINE, "vault_key": backup.fingerprint(b"exported in a shell")})
    before = tree(second.folder)
    assert "does not hold the VAULT_KEY" in second.restore(*BESIDE, lost, code=1)
    assert "your shell exports VAULT_KEY" in second.restore(*BESIDE, new, code=1, VAULT_KEY="from the shell")
    assert not second.made() and tree(second.folder) == before


STRANGE_SHELLS = {
    "no .env": {"COMPOSE_DISABLE_ENV_FILE": "1"}, "other .env": {"COMPOSE_ENV_FILES": "{old}/.env,b.env"}, "project": {"COMPOSE_PROJECT_NAME": "voice-bench"}, "compose file": {"COMPOSE_FILE": "{old}/compose.yaml"},
    "separator": {"COMPOSE_PATH_SEPARATOR": ";"}, "profiles": {"COMPOSE_PROFILES": "more"}, "database": {"VOICE_BENCH_DATABASE_URL": "postgresql://u:p@db/other"}, "port": {"VOICE_BENCH_PORT": "9"},
    "key": {"VAULT_KEY": "from the shell"}, "sign-in": {"BETTER_AUTH_SECRET_FILE": "/x"}, "tags": {"PIIMASK_TAG_KEY": "from the shell"}, "tags file": {"PIIMASK_TAG_KEY_FILE": "/x"},
}


@pytest.mark.parametrize("guard", [True, False], ids=["", "without the first check"])
@pytest.mark.parametrize("shell", STRANGE_SHELLS)
def test_what_a_shell_exports_never_leads_to_another_install(machine, second, new, shell, guard):
    """It is refused; and if it were not, every single call would still name this project, this Docker and this .env."""
    second.set(own={"other": {**NEW_DB, "whose": "somebody"}})
    exported = {n: v.format(old=machine.folder) for n, v in STRANGE_SHELLS[shell].items()}
    before, folder, own = machine.everything(), tree(second.folder), second.state["own"]
    if guard:
        said = second.restore(*BESIDE, new, code=1, **exported)
        assert "your shell exports " + next(iter(exported)) in said and tree(second.folder) == folder and not second.made()
        assert "your shell exports " in back_up(machine, second.folder / "a.tar", code=1, **{**exported, "COMPOSE_PROJECT_NAME": "second"})
        assert not (second.folder / "a.tar").exists()
    else:
        script = second.folder / "selfhost" / "scripts" / "restore.py"
        script.write_text(script.read_text().replace("            install.shell_agrees()\n", ""))
        (second.home / "calls").unlink(missing_ok=True)
        second.restore(*BESIDE, new, **exported)
        assert second.whose() == "new"
        calls = [json.loads(line) for line in (second.home / "calls").read_text().splitlines()]
        assert {c["project"] for c in calls} <= {"", "reader", "second"} and {tuple(c["docker"]) for c in calls} == {("--context", "here")}
        assert not {n for c in calls for n in c["env"] if n.startswith(("COMPOSE_", "VOICE_BENCH_", "VAULT", "BETTER", "DOCKER_CONTEXT"))}
        assert all("--env-file" in c["text"] and " -f " in c["text"] for c in calls if c["project"])
    assert machine.everything() == before and second.state["own"] == own


@pytest.mark.parametrize(("exported", "docker"), [({}, ["--context", "here"]), ({"DOCKER_CONTEXT": "there"}, ["--context", "there"]), ({"DOCKER_HOST": "ssh://there"}, ["-H", "ssh://there"])])
def test_all_goes_to_the_docker_that_was_chosen_and_the_removal_says_which(second, new, exported, docker):
    (second.home / "calls").unlink(missing_ok=True)
    said = second.restore(*BESIDE, new, **exported)
    assert {tuple(json.loads(line)["docker"]) for line in (second.home / "calls").read_text().splitlines()} == {tuple(docker)}
    assert removal(said).startswith(f"docker {' '.join(docker)} compose ") and " -p second down -v" in removal(said)


def test_other_exported_settings_are_named_and_not_used(second, new):
    (second.folder / "compose.yaml").write_text("# ${OPENAI_API_KEY:-} $${ESCAPED}\n")
    said = second.restore(*BESIDE, new, OPENAI_API_KEY="of-the-shell", ESCAPED="1", SOMETHING="1")
    assert "NOTE: your shell exports OPENAI_API_KEY. That is not used here" in said
    assert fake_docker.env_file(second.folder / ".env")["OPENAI_API_KEY"] == "sk-made-up"


def test_env_always_names_the_project(bare, new):
    """Or `docker compose up -d` in another shell or a renamed folder would mean another one."""
    (bare.folder / ".env").write_text("OPENAI_API_KEY=mine")
    bare.restore(new)
    assert (bare.folder / ".env").read_text() == "OPENAI_API_KEY=mine\nCOMPOSE_PROJECT_NAME='voice-bench'\n"


def test_of_two_restores_into_one_project_at_once_the_second_stops(machine, second, new):
    """From another folder, after both saw that the project is free. Docker makes a volume once: whose number it has goes on."""
    folder = tree(second.folder)
    for rival, left in (("second_appdata", {"second_appdata"}), ("second_authdata", {"second_authdata"})):
        second.set(rival=rival)
        said = second.restore(*BESIDE, new, code=1)
        assert f"somebody else made the volume {rival} a moment ago" in said and " down -v" not in said
        state = second.state
        assert {v for v, owner in state["volumes"].items() if owner == "second"} == left and "second" not in state["containers"]
        assert tree(second.folder) == folder and not [c for c in second.log if c.endswith(" stop")]
        del state["volumes"][rival], state["labels"][rival]
        shutil.rmtree(second.home / "vol" / rival)
        second.set(**state)


def test_containers_that_somebody_else_makes_meanwhile_are_not_stopped(second, new):
    second.set(intruder=["/another/folder"])
    said = second.restore(*BESIDE, new, code=1)
    assert "somebody else uses the project second" in said and "nothing else was touched" in said
    after = said[said.index("somebody else uses"):]
    assert " down -v" not in after and not [c for c in second.log if c.endswith(" stop")] and MARK in (second.folder / ".env").read_text()
    again = second.restore(*BESIDE, new, code=1)
    assert " down -v" not in again and "second-backend-2 is on this machine already" in again


def test_an_env_that_names_another_install_since_stops_the_restore(machine, second, new):
    second.set(edits="COMPOSE_PROJECT_NAME=voice-bench\n")
    before = machine.everything()
    said = second.restore(*BESIDE, new, code=1)
    assert "names the project voice-bench now, and not second" in said and " -p second down -v" in removal(said)
    assert machine.everything() == before and not second.runs()


def test_an_old_mark_in_env_does_not_pass_for_a_live_install(second, new):
    """The project was restored again since, from this folder even: its number is another one."""
    second.restore(*BESIDE, new)
    env = second.folder / ".env"
    env.write_text(env.read_text() + f"{MARK}second/0123456789abcdef\n")
    assert " down -v" not in second.restore(*BESIDE, new, code=1)


@pytest.mark.parametrize("volume", [{"name": "voice-bench_appdata"}, {"name": "certificates", "external": True}], ids=["the old one's by name", "external"])
def test_every_volume_of_the_configuration_is_looked_at(machine, second, new, volume):
    second.set(override={"services": {"extra": {"image": "x", "environment": {}, "volumes": [{"type": "volume", "source": "more", "target": "/x"}]}}, "volumes": {"more": volume}})
    before = machine.everything()
    assert volume["name"] in second.restore(*BESIDE, new, code=1) and not second.made() and machine.everything() == before


@pytest.mark.parametrize("name", ["compose.override.yml", "compose.override.yaml", "docker-compose.override.yml", "docker-compose.override.yaml"])
def test_the_override_that_compose_reads_is_read_here_too(machine, second, new, name):
    """Otherwise `docker compose up -d` would later add what no restore or backup has looked at."""
    (second.folder / name).write_text("services: {}\n")
    second.restore(*BESIDE, new)
    calls = [json.loads(line) for line in (second.home / "calls").read_text().splitlines()]
    ours = [c["text"] for c in calls if c["project"] == "second"]
    assert ours and all(f" -f {second.folder / name}" in text for text in ours)


def test_two_overrides_are_refused(second, new):
    for name in ("compose.override.yaml", "docker-compose.override.yml"):
        (second.folder / name).write_text("services: {}\n")
    said = second.restore(*BESIDE, new, code=1)
    assert "compose.override.yaml and docker-compose.override.yml" in said and not second.made()


def test_an_env_that_names_another_install_is_not_used(second, new):
    (second.folder / ".env").write_text("COMPOSE_PROJECT_NAME=second\nVOICE_BENCH_PORT=2\n")
    assert "names another project or port" in second.restore(*BESIDE, new, code=1) and not second.made()
    second.restore("--as", "second", "--port", "2", new)
    assert second.whose() == "new"


def test_too_little_room_a_used_port_and_unknown_builds_are_refused(second, new, tmp_path):
    before = tree(second.folder)
    need = 2200 + sum(len(c) for n, c in NEW_FILES.items() if n.startswith(("appdata/", "authdata/"))) + restore.RESERVE  # the database with a tenth more, and the same for Postgres' log
    second.set(free=need - 1)
    assert "Docker's disk has" in second.restore(*BESIDE, new, code=1)
    second.set(free=need)
    newer = archive(tmp_path / "newer.tar", NEW_FILES, **{**FINE, "database": {**FINE["database"], "revision": "r2"}})
    assert "newer build" in second.restore(*BESIDE, newer, code=1)
    assert "upgrade this one first" in second.restore(*BESIDE, archive(tmp_path / "version.tar", NEW_FILES, **FINE, version="99.0.0"), code=1)
    second.set(missing_image=True)
    assert "Load or build the images first" in second.restore(*BESIDE, new, code=1)
    second.set(missing_image=False)
    with socket.create_server(("127.0.0.1", 0)) as used:
        port = used.getsockname()[1]
        assert f"port {port} of this machine is in use" in second.restore("--as", "second", "--port", port, new, code=1)
    assert not second.made() and tree(second.folder) == before
    second.restore(*BESIDE, new)


@pytest.mark.parametrize(("change", "said"), [
    ({"strange": ["a trigger\t1", "the function pg_read_file\t2"]}, "holds a trigger, the function pg_read_file, which"), ({"left_settings": ["a changed database\t1"]}, "holds a changed database, which"),
    ({"revision": "r0"}, "did not arrive as it was"),
], ids=["code", "database attribute", "another revision"])
def test_a_dump_with_more_than_tables_in_it_is_refused(machine, second, tmp_path, change, said):
    files = {**NEW_FILES, "database/000001": b"DUMP" + json.dumps({**NEW_DB, **change}).encode()}
    assert said in second.restore(*BESIDE, archive(tmp_path / "bad.tar", files, **FINE), code=1)
    assert "voicebench" not in second.state["dbs"]["second"] and not second.starts() and machine.whose() == "old"
    (second.folder / ".env").write_text("COMPOSE_PROJECT_NAME=second\n")  # somebody puts another .env there
    assert not second.starts()


def test_a_dump_that_writes_without_end_is_stopped(second, new):
    for much in ({"used": 10**8}, {"used": None, "free_there": restore.RESERVE // 2 // 1024 - 1}):  # KB
        second.set(**{k: v for k, v in much.items() if v})
        if not much["used"]:
            state = second.state
            del state["used"]
            (second.home / "state.json").write_text(json.dumps(state))
        said = second.restore(*BESIDE, new, code=1)
        assert "took far more of the disk" in said and (second.home / "killed").exists()
        assert second.shell(removal(said)) == 0
        (second.home / "killed").unlink()


def test_a_clients_database_with_data_or_a_strong_user_is_refused(second, new):
    own_database(second)
    before = tree(second.folder)
    for set_, said in (({"own": {"x": {**EMPTY, "tables": 1}}}, "is not empty"), ({"own": {"x": EMPTY}, "strong": True}, "is a superuser")):
        second.set(**set_)
        state = second.state
        assert said in second.restore(new, code=1)
        assert second.state == state and tree(second.folder) == before


@pytest.mark.parametrize("change", [{"strange": ["pg_proc\t16401", "pg_extension\t16400"]}, {"left_settings": ["a setting\tsearch_path=evil"]}])
def test_a_dump_with_more_than_tables_is_refused_in_a_clients_database_too(second, tmp_path, change):
    own_database(second)
    files = {**NEW_FILES, "database/000001": b"DUMP" + json.dumps({**NEW_DB, **change}).encode()}
    said = second.restore(archive(tmp_path / "bad.tar", files, **FINE), code=1)
    assert ("holds pg_proc, which" if "strange" in change else "holds a setting, which") in said and "with a new user" in said
    assert not second.runs() and not second.starts()


def test_a_clients_database_with_another_schema_is_refused(second, new):
    own_database(second)
    second.set(schema="other")
    assert "they must have the same name" in second.restore(new, code=1) and not second.made()


@pytest.mark.parametrize("check", ["vault key", "pii masking"])
def test_a_check_that_doctor_did_not_make_is_no_success(second, new, check):
    second.set(unchecked=check)
    assert f"{check}: it was not checked" in second.restore(*BESIDE, new, code=1) and not second.runs()


def test_env_keeps_its_rights_and_the_password_is_another_one_each_time(second, new, tmp_path):
    env, found = second.folder / ".env", []
    for _ in range(2):
        assert second.shell(removal(second.restore(*BESIDE, new))) == 0
        assert env.stat().st_mode & 0o777 == 0o600
        found.append(fake_docker.env_file(env)["POSTGRES_PASSWORD"])
        env.unlink()
    assert found[0] != found[1]
    env.write_text("COMPOSE_PROJECT_NAME=second\n")
    env.chmod(0o640)
    second.restore(new)
    assert env.stat().st_mode & 0o777 == 0o640


def test_programs_that_see_keys_have_no_network_and_no_log(machine, second, tmp_path):
    back_up(machine, tmp_path / "a.tar")
    second.restore(*BESIDE, tmp_path / "a.tar")
    ran = [json.loads(line)["text"] for line in (second.home / "calls").read_text().splitlines()]
    ran = [text for text in ran if text.startswith("run ") and "--entrypoint python " in text]
    assert len(ran) >= 5 and all("--network none" in text and "--log-driver none" in text and "--pull never" in text for text in ran)
    assert all("--single-transaction" in c and "--exit-on-error" in c for c in second.log if " pg_restore " in c)


def test_the_env_of_a_backup_is_never_on_the_disk(second, new, tmp_path):
    """Compose reads it from a pipe, so that kill -9 leaves nothing."""
    seen = tmp_path / "seen"
    docker = second.home / "bin" / "docker"
    docker.write_text(docker.read_text().replace("#!/bin/sh\n", f"#!/bin/sh\nfor a; do case $a in */env) test -p \"$a\" && echo pipe >>'{seen}' || echo file >>'{seen}';; esac; done\n"))
    second.restore(*BESIDE, new)
    assert set(seen.read_text().split()) == {"pipe"}


def test_a_clients_older_postgres_is_filled_as_well(second, new):
    own_database(second)
    second.set(server=150000)
    second.restore(new)
    assert second.whose() == "new" and second.state["own"]["other"]["whose"] == "somebody"


def test_two_restores_do_not_run_at_once(second, new):
    with open(second.folder / "selfhost" / "VERSION", "rb") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        assert "another restore is running" in second.restore(*BESIDE, new, code=1) and not second.made()


def test_the_settings_are_shown_in_a_private_folder(machine, new, tmp_path):
    folder, before = tmp_path / "shown", machine.everything()
    machine.restore("--settings", folder, new)
    assert (folder / "env").read_bytes() == NEW_FILES["settings/env"] and folder.stat().st_mode & 0o777 == 0o700 and (folder / "env").stat().st_mode & 0o777 == 0o600
    assert "cannot make the folder" in machine.restore("--settings", folder, new, code=1) and machine.everything() == before


def back_up(m: Machine, *args, code: int = 0, **env) -> str:
    done = m.run("backup.py", *args, **env)
    said = done.stdout + done.stderr
    assert done.returncode == code and "Traceback" not in said, said
    return said


def test_what_is_backed_up_comes_back(machine, second, tmp_path):
    phrase, out = passphrase(tmp_path / "phrase"), tmp_path / "out"
    out.mkdir()
    back_up(machine, "--passphrase-file", phrase, out)
    [made] = out.iterdir()
    assert made.name.endswith(".tar.enc") and made.stat().st_mode & 0o777 == 0o600 and b"PLAIN-DUMP" not in made.read_bytes()
    assert "is there already" in back_up(machine, made, code=1)
    second.restore(*BESIDE, "--passphrase-file", phrase, made)
    assert second.whose() == "old" and second.runs()


def test_a_backup_that_misses_something_is_kept_but_is_no_success(machine, tmp_path):
    sound = machine.volume("appdata") / "recordings" / "call-2-old.wav"
    sound.unlink()
    said = back_up(machine, tmp_path / "a.tar", code=3)
    assert "NOT COMPLETE" in said and "1 recordings and 0 original messages that the database names, of 3 files" in said and "call-2-old.wav" in said
    assert backup.NOT_COPIED in said
    assert "missing since it was made" in machine.restore("--check", tmp_path / "a.tar")
    sound.symlink_to("/etc/passwd")
    assert "is a link" in back_up(machine, tmp_path / "b.tar", code=3)
    sound.unlink()
    sound.write_text("old sound 2")
    (machine.volume("appdata") / "vault.key").unlink()
    assert "vault_key: there is none" in back_up(machine, tmp_path / "c.tar", code=3)
    (machine.volume("appdata") / "vault.key").write_text("old-key")
    (machine.volume("appdata") / "raw" / "p1" / "vapi" / "old.gz").unlink()
    assert "0 recordings and 1 original messages that the database names, of 3 files" in back_up(machine, tmp_path / "d.tar", code=3)


def test_a_database_from_before_original_messages_were_kept(machine, second, tmp_path):
    dbs = machine.state["dbs"]
    del dbs["voice-bench"]["voicebench"]["originals"]
    machine.set(dbs=dbs)
    shutil.rmtree(machine.volume("appdata") / "raw")
    assert "2 recordings and 0 original messages" in back_up(machine, tmp_path / "a.tar")
    second.restore(*BESIDE, tmp_path / "a.tar")


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads everything")
def test_a_folder_that_cannot_be_read_is_reported(volumes):
    (volumes / "secrets" / "closed").mkdir()
    (volumes / "secrets" / "closed").chmod(0)
    try:
        assert b'"left_out": ["settings/secrets/closed"]' in files(volumes, "read").stdout
    finally:
        (volumes / "secrets" / "closed").chmod(0o700)


def test_a_path_with_a_line_break_is_missing_and_not_a_crash(machine, tmp_path):
    dbs = machine.state["dbs"]
    dbs["voice-bench"]["voicebench"]["calls"]["3"] = "/app/data/recordings/a\nb"
    machine.set(dbs=dbs)
    assert "1 recordings and 0 original messages that the database names, of 4 files" in back_up(machine, tmp_path / "a.tar", code=3)


def test_a_key_with_a_dollar_sign_is_known_again(machine, tmp_path):
    (machine.folder / ".env").write_text(ENV + "VAULT_KEY='it is $mine'\n")
    back_up(machine, tmp_path / "a.tar")
    assert backup.Archive(tmp_path / "a.tar", None).walk()["vault_key"] == backup.fingerprint(b"it is $mine")


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads everything")
@pytest.mark.parametrize("what", ["recordings", "recordings/call-1-old.wav", "raw/p1/vapi/old.gz", "vault.key", "piimask.key"])
def test_what_cannot_be_read_is_counted(machine, tmp_path, what):
    path = machine.volume("appdata") / what
    path.chmod(0)
    try:
        assert "NOT COMPLETE" in back_up(machine, tmp_path / "a.tar", code=3)
    finally:
        path.chmod(0o700)


def test_a_recording_replaced_during_the_backup_is_counted_and_a_deleted_conversation_is_not(machine, tmp_path):
    gone = str(machine.volume("appdata") / "recordings" / "call-1-old.wav")
    machine.set(during_dump=[gone], calls_after_dump={"1": "/app/data/recordings/call-1-replaced.wav"})
    assert "1 recordings and 0 original messages that the database names, of 3 files" in back_up(machine, tmp_path / "a.tar", code=3)
    Path(gone).write_text("old sound 1")
    dbs = machine.state["dbs"]
    dbs["voice-bench"]["voicebench"]["calls"]["1"] = "/app/data/recordings/call-1-old.wav"
    machine.set(dbs=dbs, during_dump=[str(machine.volume("appdata") / "recordings" / "call-2-old.wav")], deleted_after_dump=["2"])
    back_up(machine, tmp_path / "b.tar")


@pytest.mark.parametrize("stop", [signal.SIGHUP, signal.SIGTERM, signal.SIGKILL])
def test_a_stopped_backup_leaves_nothing_readable(machine, tmp_path, stop):
    phrase, out = passphrase(tmp_path / "phrase"), tmp_path / "out"
    out.mkdir()
    machine.set(dump_waits=True)
    proc = subprocess.Popen(machine.command("backup.py", "--passphrase-file", phrase, out), env=machine.env(), cwd=machine.folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True,
                            preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_DFL))  # ignored when the tests run under nohup
    try:
        for _ in range(500):
            if (machine.home / "dumping").exists():
                break
            time.sleep(0.02)
        [left] = out.iterdir()
        assert b"PLAIN" not in left.read_bytes() and left.stat().st_mode & 0o777 == 0o600
        during = back_up(machine, tmp_path / "out" / "other.tar")  # a second one does not take the first one's file for a leftover
        assert "had left" not in during and left.exists()
        proc.send_signal(stop)
        assert proc.wait(20) != 0
    finally:
        kill_group(proc)
        proc.stdout.close()
    assert left.exists() is (stop == signal.SIGKILL)
    assert ("had left" in back_up(machine, tmp_path / "out" / "last.tar")) is (stop == signal.SIGKILL)
    assert not left.exists()


def test_an_install_without_all_its_data_is_not_backed_up(machine, second, new, tmp_path):
    second.restore(*BESIDE, new, code=1, FAIL="pg_restore")
    assert "does not exist" in back_up(second, tmp_path / "a.tar", code=1)
    dbs = machine.state["dbs"]
    machine.set(dbs={**dbs, "voice-bench": {"postgres": {}, "voicebench": EMPTY}})
    assert "nothing to back up" in back_up(machine, tmp_path / "a.tar", code=1)
    assert not (tmp_path / "a.tar").exists()


def test_a_backup_is_refused_when_the_database_was_upgraded_meanwhile(monkeypatch, tmp_path):
    class Changing(backup.Database):
        seen = 0

        def look(self, database=""):
            Changing.seen += 1
            return {"oid": "1", "revision": f"r{Changing.seen}", "schema": "public", "server": 1, "bytes": 1}

        def named(self, database=""):
            return {}

        def dump(self, schema):
            return iter([b"dump"])

    install = type("I", (), {"database": lambda self: Changing(), "project": "p", "env_file": tmp_path / "none", "connectors": None, "connectors_in_volume": False, "info": lambda self: {"fingerprints": {}}})()
    monkeypatch.setattr(backup, "copy_files", lambda install, archive: [])
    with pytest.raises(backup.Stop, match="upgraded or replaced meanwhile"):
        backup.write(install, io.BytesIO())


def test_a_backup_reads_its_file_again(machine, tmp_path):
    """openssl that writes other bytes than it should: nothing with the final name is left."""
    broken = machine.home / "bin" / "openssl"
    broken.write_text("#!/bin/sh\ncat >/dev/null\nprintf Salted__garbage\n")
    broken.chmod(0o755)
    assert "damaged" in back_up(machine, "--passphrase-file", passphrase(tmp_path / "phrase"), tmp_path / "a.enc", code=1)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["home", "install", "phrase"]


def test_no_password_is_on_a_command_line(machine, tmp_path):
    (machine.folder / ".env").write_text(ENV + "VOICE_BENCH_DATABASE_URL=postgresql://u:from-the-url@db/x\n")
    machine.set(own={"x": machine.state["dbs"]["voice-bench"]["voicebench"]})
    back_up(machine, tmp_path / "a.tar")
    assert any("--entrypoint pg_dump" in c for c in machine.log) and not any("from-the-url" in c for c in machine.log)


def test_both_say_so_when_docker_does_not_answer(machine, second, new, tmp_path):
    (machine.home / "bin" / "docker").write_text("#!/bin/sh\necho 'Cannot connect to the Docker daemon' >&2\nexit 1\n")
    before = tree(machine.folder), tree(second.folder)
    assert "Cannot connect to the Docker daemon" in back_up(machine, tmp_path / "a.tar", code=1)
    assert "Cannot connect to the Docker daemon" in second.restore(*BESIDE, new, code=1)
    assert (tree(machine.folder), tree(second.folder)) == before and not (tmp_path / "a.tar").exists()


# The customer's connector files.


def connectors(m: Machine, folder: str = "selfhost/connectors", **files: str) -> Path:
    made = m.folder / folder
    made.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (made / f"{name}.py").write_text(content)
    return made


@pytest.mark.parametrize("folder", ["selfhost/connectors", "my-conn", "absolute"])
def test_connector_files_come_back(machine, second, tmp_path, folder):
    if folder == "absolute":
        folder = str(tmp_path / "elsewhere")
    if folder != "selfhost/connectors":
        (machine.folder / ".env").write_text(ENV + f"CONNECTORS_DIR={folder}\n")
        connectors(machine, ignored="not the folder that CONNECTORS_DIR names")
    made = connectors(machine, folder, patient_bigquery="PATIENT", _shared="SHARED")
    (made / "notes.txt").write_text("x")
    (made / "below").mkdir()
    (made / "below" / "deeper.py").write_text("x")
    (made / "folder.py").mkdir()
    back_up(machine, tmp_path / "a.tar")
    seen = {}
    backup.Archive(tmp_path / "a.tar", None).walk(lambda member, f: seen.__setitem__(member.name, f.read()))
    assert {n: c for n, c in seen.items() if n.startswith("connectors/")} == {"connectors/_shared.py": b"SHARED", "connectors/patient_bigquery.py": b"PATIENT"}
    said = second.restore(*BESIDE, tmp_path / "a.tar")
    there = second.folder / "selfhost" / "connectors"  # the new .env names no folder: nothing that decides one is taken from a backup
    assert tree(there) == {"_shared.py": b"SHARED", "patient_bigquery.py": b"PATIENT"} and "it is kept" not in said
    assert there.stat().st_mode & 0o777 == 0o755 and (there / "_shared.py").stat().st_mode & 0o777 == 0o644


def test_a_restore_puts_them_where_env_says_and_keeps_a_different_file_there(machine, second, tmp_path):
    connectors(machine, changed="FROM THE BACKUP", same="SAME", gone="GONE", linked="LINKED")
    back_up(machine, tmp_path / "a.tar")
    (second.folder / ".env").write_text("COMPOSE_PROJECT_NAME=second\nCONNECTORS_DIR=./my-conn\n")
    there = connectors(second, "my-conn", changed="MINE", same="SAME")
    (there / "linked.py").symlink_to(tmp_path / "nowhere.py")
    before = (there / "same.py").stat().st_mtime_ns
    said = second.restore(tmp_path / "a.tar")
    assert (there / "changed.py").read_text() == "MINE" and (there / "gone.py").read_text() == "GONE"
    assert (there / "linked.py").is_symlink() and not (tmp_path / "nowhere.py").exists()
    assert (there / "same.py").stat().st_mtime_ns == before
    kept = [line for line in said.splitlines() if "it is kept" in line]
    assert len(kept) == 2 and str(there / "changed.py") in kept[0] and str(there / "linked.py") in kept[1] and "same.py" not in said
    assert sorted(p.name for p in there.iterdir()) == ["changed.py", "gone.py", "linked.py", "same.py"]  # nothing half-written is left
    assert not (second.folder / "selfhost" / "connectors").exists()


def test_a_changed_copy_of_a_shipped_connector_is_kept_and_the_message_says_how_to_get_the_backed_up_one(machine, second, tmp_path):
    connectors(machine, turn_pairs="MY EDITS")
    back_up(machine, tmp_path / "a.tar")
    there = connectors(second, turn_pairs="AS SHIPPED")
    said = second.restore(*BESIDE, tmp_path / "a.tar")
    assert (there / "turn_pairs.py").read_text() == "AS SHIPPED"
    [line] = [line for line in said.splitlines() if "turn_pairs.py" in line]
    assert "the backup's turn_pairs.py was not restored" in line and "restore.py --settings NEW_FOLDER BACKUP" in line and "NEW_FOLDER/connectors/turn_pairs.py" in line
    second.restore("--settings", tmp_path / "shown", tmp_path / "a.tar")  # as the message says
    assert (tmp_path / "shown" / "connectors" / "turn_pairs.py").read_text() == "MY EDITS"


def test_the_folders_a_restore_makes_are_readable_whatever_the_umask(machine, second, tmp_path):
    connectors(machine, patient_bigquery="PATIENT")
    back_up(machine, tmp_path / "a.tar")
    (second.folder / ".env").write_text("COMPOSE_PROJECT_NAME=second\nCONNECTORS_DIR=./mine/connectors\n")
    before = os.umask(0o077)
    try:
        second.restore(tmp_path / "a.tar")
    finally:
        os.umask(before)
    there = second.folder / "mine" / "connectors"
    assert [p.stat().st_mode & 0o777 for p in (there.parent, there, there / "patient_bigquery.py")] == [0o755, 0o755, 0o644]


def test_a_linked_connector_is_named_and_the_backup_is_not_complete(machine, tmp_path):
    made = connectors(machine, good="y")
    (made / "linked.py").symlink_to(machine.folder / ".env")
    said = back_up(machine, tmp_path / "a.tar", code=3)
    assert "NOT COMPLETE" in said and "connector file 'linked.py': it is a link" in said
    seen = []
    backup.Archive(tmp_path / "a.tar", None).walk(lambda member, f: seen.append(member.name))
    assert [n for n in seen if n.startswith("connectors/")] == ["connectors/good.py"]


def test_a_connector_folder_that_cannot_be_written_fails_the_restore(machine, second, tmp_path):
    connectors(machine, patient_bigquery="PATIENT")
    back_up(machine, tmp_path / "a.tar")
    (second.folder / "selfhost" / "connectors").write_text("a file where the folder should be")
    said = second.restore(*BESIDE, tmp_path / "a.tar", code=1)
    assert "THE RESTORE IS NOT COMPLETE" in said and "connectors" in said and not second.runs()


def test_a_connector_file_is_added_without_hard_links_and_never_replaced(tmp_path, monkeypatch):
    def no_links(*args):
        raise OSError("this file system has no hard links")

    monkeypatch.setattr(os, "link", no_links)
    restore.add_file(tmp_path / "a.py", b"A")
    assert tree(tmp_path) == {"a.py": b"A"}
    with pytest.raises(FileExistsError):
        restore.add_file(tmp_path / "a.py", b"B")
    assert tree(tmp_path) == {"a.py": b"A"}


@pytest.mark.parametrize("state", ["missing", "empty"])
def test_without_connector_files_nothing_is_missing(machine, second, tmp_path, state):
    if state == "empty":
        connectors(machine)
    back_up(machine, tmp_path / "a.tar")
    second.restore(*BESIDE, tmp_path / "a.tar")
    assert not (second.folder / "selfhost" / "connectors").exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads everything")
def test_a_connector_that_cannot_be_copied_is_named(machine, tmp_path):
    made = connectors(machine, closed="x", good="y", large="x" * (backup.SMALL + 1))
    (made / "back\\slash.py").write_text("x")
    (made / "closed.py").chmod(0)
    said = back_up(machine, tmp_path / "a.tar", code=3)
    for name in ("closed.py", "large.py", "slash.py"):
        assert name in said
    seen = []
    backup.Archive(tmp_path / "a.tar", None).walk(lambda member, f: seen.append(member.name))
    assert [n for n in seen if n.startswith("connectors/")] == ["connectors/good.py"]
    made.chmod(0)
    try:
        assert "NOT COMPLETE" in (said := back_up(machine, tmp_path / "b.tar", code=3)) and str(made) in said
    finally:
        made.chmod(0o700)


def test_a_shell_that_names_another_connector_folder_stops_the_backup(machine, tmp_path):
    assert "your shell exports CONNECTORS_DIR" in back_up(machine, tmp_path / "a.tar", code=1, CONNECTORS_DIR="/elsewhere")


def test_a_named_connector_folder_that_is_not_there_is_not_a_complete_backup(machine, tmp_path):
    (machine.folder / ".env").write_text(ENV + "CONNECTORS_DIR=./moved-away\n")
    said = back_up(machine, tmp_path / "a.tar", code=3)
    assert "NOT COMPLETE" in said and str(machine.folder / "moved-away") in said


def test_the_folder_that_compose_mounts_is_backed_up(machine, tmp_path):
    connectors(machine, unused="NOT MOUNTED")
    made = connectors(machine, "from-the-override", patient_bigquery="PATIENT")
    machine.set(mounts={"connectors": {"type": "bind", "source": str(made), "target": "/app/connectors"}})
    back_up(machine, tmp_path / "a.tar")
    seen = []
    backup.Archive(tmp_path / "a.tar", None).walk(lambda member, f: seen.append(member.name))
    assert [n for n in seen if n.startswith("connectors/")] == ["connectors/patient_bigquery.py"]
    machine.set(mounts={"connectors": {"type": "volume", "source": "appdata", "target": "/app/connectors"}})
    assert "not a folder of this machine" in back_up(machine, tmp_path / "b.tar", code=3)


@pytest.mark.parametrize("own", [False, True], ids=["bundled", "own database"])
def test_a_restored_install_reads_no_data_source_until_somebody_switches_one_on(second, tmp_path, own):
    if own:
        own_database(second)
    options = () if own else BESIDE
    made = archive(tmp_path / "a.tar", {**NEW_FILES, "database/000001": b"DUMP" + json.dumps({**NEW_DB, "sources": [True, False, True]}).encode()}, **FINE)
    said = second.restore(*options, made)
    state = second.state
    db = state["own"]["x"] if own else state["dbs"]["second"]["voicebench"]
    assert db["sources"] == [False, False, False] and "read" not in state  # no service started while one was on
    assert "NOTE: 2 of the data sources were switched on in the backup. All are switched off here" in said and "Settings > Ingestion" in said


def test_nothing_is_said_about_data_sources_when_none_was_on(second, tmp_path):
    made = archive(tmp_path / "a.tar", {**NEW_FILES, "database/000001": b"DUMP" + json.dumps({**NEW_DB, "sources": [False]}).encode()}, **FINE)
    assert "data sources" not in second.restore(*BESIDE, made)


@pytest.mark.parametrize("own", [False, True], ids=["bundled", "own database"])
def test_a_restored_install_sends_no_alert_until_somebody_switches_one_on(second, tmp_path, own):
    if own:
        own_database(second)
    options = () if own else BESIDE
    made = archive(tmp_path / "a.tar", {**NEW_FILES, "database/000001": b"DUMP" + json.dumps({**NEW_DB, "alert_rules": [True, False, True]}).encode()}, **FINE)
    said = second.restore(*options, made)
    state = second.state
    db = state["own"]["x"] if own else state["dbs"]["second"]["voicebench"]
    assert db["alert_rules"] == [False, False, False] and "read" not in state  # no service started while one was on
    assert "NOTE: 2 of the alerts were switched on in the backup. All are switched off here" in said and "under Alerts" in said
    assert "data sources" not in said  # this backup is from before there were any


def test_nothing_is_said_about_alerts_when_none_was_on_or_there_were_none_yet(second, tmp_path):
    for n, db in enumerate(({**NEW_DB, "alert_rules": [False]}, NEW_DB)):  # the second is from before there were alerts
        made = archive(tmp_path / f"{n}.tar", {**NEW_FILES, "database/000001": b"DUMP" + json.dumps(db).encode()}, **FINE)
        said = second.restore(*BESIDE, made)
        assert "of the alerts" not in said and second.whose() == "new"
        assert second.shell(removal(said)) == 0
        (second.folder / ".env").unlink()


def with_folder_named(path: Path, *names: str) -> Path:
    """A backup of an install whose .env had CONNECTORS_DIR, with these connector files."""
    files = {**NEW_FILES, "settings/env": b"CONNECTORS_DIR=./my-conn\n", **{f"connectors/{n}": b"CODE" for n in names}}
    return archive(path, files, **FINE, connectors=True)


@pytest.mark.parametrize("names", [("patient_bigquery.py",), ()], ids=["with files", "without"])
def test_the_note_about_connectors_dir_is_safe_to_follow(second, tmp_path, names):
    said = second.restore(*BESIDE, with_folder_named(tmp_path / "a.tar", *names))
    there = second.folder / "selfhost" / "connectors"
    [note] = [line for line in said.splitlines() if "CONNECTORS_DIR" in line]
    assert str(there) in note and "already works" in note and "Do not copy CONNECTORS_DIR" in note
    assert "these settings are in the backup's .env" not in said  # it was the only one
    assert (tree(there) if names else {}) == {n: b"CODE" for n in names}


def test_the_connector_files_that_are_put_in_place_are_named_as_code(second, tmp_path):
    connectors(second, there_already="CODE")
    said = second.restore(*BESIDE, with_folder_named(tmp_path / "a.tar", "_shared.py", "patient_bigquery.py", "there_already.py"))  # sorted, as backup.py adds them
    lines = [line for line in said.splitlines() if "runs as code in Eval Factory" in line]
    assert len(lines) == 2 and "_shared.py" in lines[0] and "patient_bigquery.py" in lines[1] and "there_already" not in said


def test_a_backup_from_before_connector_files_were_kept_says_so(second, new, tmp_path):
    said = second.restore(*BESIDE, new)
    [note] = [line for line in said.splitlines() if "before backup.py kept connector files" in line]
    assert "by hand" in note and str(second.folder / "selfhost" / "connectors") in note


def test_a_backup_without_any_connector_file_is_not_taken_for_an_older_one(machine, second, tmp_path):
    back_up(machine, tmp_path / "a.tar")
    assert "connector" not in second.restore(*BESIDE, tmp_path / "a.tar")


def test_a_restore_stopped_while_writing_a_connector_leaves_no_partial_file(tmp_path, monkeypatch):
    """On a disk without hard links. From the moment the link fails, whatever is written is cut off half-way."""
    def no_links(*args):
        def cut_off(*opened, **how):
            f = open(*opened, **how)

            class Half:
                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    f.close()

                def write(self, data):
                    f.write(data[:len(data) // 2])
                    raise KeyboardInterrupt

            return Half()

        monkeypatch.setattr(restore, "open", cut_off, raising=False)
        raise OSError("this file system has no hard links")

    monkeypatch.setattr(os, "link", no_links)
    with contextlib.suppress(KeyboardInterrupt):
        restore.add_file(tmp_path / "a.py", b"A" * 100)
    assert tree(tmp_path) in ({}, {"a.py": b"A" * 100})


# What a dump may leave behind, asked of a real Postgres.

import psycopg  # noqa: E402
from sqlalchemy.engine import make_url  # noqa: E402

ROLE = f"vb_test_loads_a_dump_{os.getpid()}"


def lines(conn, question: str) -> set[str]:
    """What restore.py asks, without psql: \\gexec runs each row of the answer as a statement."""
    catalogs, gexec, rest = question.rpartition(r"\gexec")
    path, first = catalogs.split(";", 1) if gexec else ("", "")
    statements = []
    if gexec:
        conn.execute(path)
        statements = [row[0] for row in conn.execute(first).fetchall()]
        assert len(statements) > 30  # every catalog with numbered objects
    return {row[0] for part in statements + [p for p in rest.split(";") if p.strip()] for row in (conn.execute(part).fetchall() if "SELECT" in part else conn.execute(part) and [])}


def left_by(conn, schema: str = "public", before: frozenset = frozenset()) -> set[str]:
    return {line.split("\t")[0] for line in lines(conn, restore.strange(ROLE, schema)) - (before or BEFORE)}


BEFORE: set[str] = set()  # of the empty database, as Watch sees it before a dump is loaded


@pytest.fixture(scope="module")
def loaded():
    """The schema as the migrations make it, in a database of its own and owned by a role without rights, as after pg_restore."""
    url = make_url(os.environ.get("RESTORE_TEST_DATABASE_URL") or os.environ["DATABASE_URL"]).set(drivername="postgresql")
    name = f"{url.database.removesuffix('_test')}_dump_test"
    with psycopg.connect(url.set(database="postgres").render_as_string(hide_password=False), autocommit=True) as admin:
        admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
        admin.execute(f"CREATE ROLE {ROLE}")
        admin.execute(f'CREATE DATABASE "{name}" OWNER {ROLE} TEMPLATE template0')
        target = url.set(database=name).render_as_string(hide_password=False)
        with psycopg.connect(target) as conn:
            BEFORE.update(lines(conn, restore.strange(ROLE, "public")))
        from app.migrate import migrate
        from sqlalchemy import create_engine
        engine = create_engine(url.set(database=name, drivername="postgresql+psycopg"), connect_args={"options": f"-c role={ROLE}"})
        migrate(engine)
        engine.dispose()
        yield target
        admin.execute(f'DROP DATABASE "{name}" WITH (FORCE)')
        admin.execute(f"DROP ROLE {ROLE}")


@pytest.fixture
def dump(loaded):
    """A superuser's connection. All is rolled back."""
    with psycopg.connect(loaded) as conn:
        conn.execute("SELECT 1")  # opens the transaction: `with conn.transaction()` is then a part of it, and commits nothing
        yield conn
        conn.rollback()


def test_our_own_schema_leaves_nothing_strange(dump):
    assert left_by(dump) == set()


@pytest.mark.parametrize("sql", [
    "CREATE OR REPLACE FUNCTION procrastinate_unregister_worker_v1(worker_id bigint) RETURNS void LANGUAGE plpgsql AS 'BEGIN PERFORM 1; END'",
    "ALTER FUNCTION procrastinate_unregister_worker_v1(bigint) SECURITY DEFINER",
    "ALTER FUNCTION procrastinate_unregister_worker_v1(bigint) SET search_path = evil",
    "CREATE TRIGGER t BEFORE INSERT ON call_logs FOR EACH ROW EXECUTE FUNCTION procrastinate_trigger_function_scheduled_events_v1()",
    "ALTER TABLE procrastinate_jobs DISABLE TRIGGER procrastinate_jobs_notify_queue_job_inserted_v1",
    "CREATE OR REPLACE FUNCTION sor_audit_events_immutable() RETURNS trigger LANGUAGE plpgsql AS 'BEGIN RETURN NEW; END'",
    "ALTER TABLE sor_audit_events DISABLE TRIGGER sor_audit_events_immutable",
])
def test_a_changed_function_or_trigger_of_ours_is_found(dump, sql):
    dump.execute(sql)
    assert left_by(dump) & {"pg_proc", "pg_trigger"}


@pytest.mark.parametrize(("sql", "found"), [
    ("CREATE STATISTICS st ON (lo_export(1, '/tmp/x')), id FROM call_logs", "pg_statistic_ext"),
    ("CREATE FUNCTION f() RETURNS int LANGUAGE sql AS 'SELECT 1'", "pg_proc"),
    ("CREATE FUNCTION f() RETURNS trigger LANGUAGE plpgsql AS 'BEGIN RETURN NEW; END'; CREATE TRIGGER t BEFORE INSERT ON call_logs FOR EACH ROW EXECUTE FUNCTION f()", "pg_trigger"),
    ("CREATE TRIGGER t BEFORE UPDATE ON call_logs FOR EACH ROW EXECUTE FUNCTION suppress_redundant_updates_trigger()", "pg_trigger"),
    ("CREATE VIEW v AS SELECT 1 AS a", "pg_class"),
    ("CREATE MATERIALIZED VIEW v AS SELECT 1 AS a", "pg_rewrite"),
    ("CREATE RULE r AS ON INSERT TO call_logs DO ALSO SELECT 1", "pg_rewrite"),
    ("CREATE POLICY p ON call_logs USING (true)", "pg_policy"),
    ("ALTER TABLE call_logs ENABLE ROW LEVEL SECURITY", "pg_class"),
    ("CREATE DOMAIN d AS text CHECK (value <> '')", "pg_type"),
    ("CREATE TYPE e AS ENUM ('a')", "pg_enum"),
    ("CREATE TYPE r AS RANGE (subtype = int4)", "pg_type"),
    ("CREATE TYPE c AS (a int)", "pg_class"),
    ("CREATE CAST (text AS int) WITH INOUT", "pg_cast"),
    ("CREATE OPERATOR ### (leftarg = int, rightarg = int, function = int4pl)", "pg_operator"),
    ("CREATE COLLATION c (provider = libc, locale = 'C')", "pg_collation"),
    ("CREATE CONVERSION c FOR 'UTF8' TO 'LATIN1' FROM utf8_to_iso8859_1", "pg_conversion"),
    ("CREATE TEXT SEARCH CONFIGURATION c (COPY = simple)", "pg_ts_config"),
    ("CREATE TEXT SEARCH DICTIONARY d (TEMPLATE = simple)", "pg_ts_dict"),
    ("CREATE OPERATOR FAMILY f USING btree", "pg_opfamily"),
    ("CREATE FUNCTION f() RETURNS event_trigger LANGUAGE plpgsql AS 'BEGIN END'; CREATE EVENT TRIGGER e ON ddl_command_end EXECUTE FUNCTION f()", "pg_event_trigger"),
    # as if made by CREATE EXTENSION: which extensions there are depends on the server
    ("SET LOCAL allow_system_table_mods = on; INSERT INTO pg_extension (oid, extname, extowner, extnamespace, extrelocatable, extversion) VALUES (99999, 'x', 10, 11, false, '1')", "pg_extension"),
    ("CREATE FOREIGN DATA WRAPPER w", "pg_foreign_data_wrapper"),
    ("CREATE PUBLICATION p FOR TABLE call_logs", "pg_publication"),
    ("CREATE SCHEMA other", "pg_namespace"),
    ("CREATE TEMPORARY TABLE x (a int)", "pg_class"),
    ("CREATE UNLOGGED TABLE x (a int)", "pg_class"),
    ("CREATE TABLE x (a int) PARTITION BY LIST (a)", "pg_class"),
    ("CREATE TABLE x () INHERITS (call_logs)", "an inherited table"),
    ("CREATE TABLE x (a int); ALTER TABLE x OWNER TO pg_database_owner", "pg_class"),  # nobody would take it over
    ("ALTER TABLE call_logs ADD EXCLUDE USING btree (id WITH =)", "pg_constraint"),
    ("ALTER DEFAULT PRIVILEGES GRANT SELECT ON TABLES TO PUBLIC", "pg_default_acl"),
    ("GRANT SELECT ON call_logs TO PUBLIC", "pg_class"),
    ("GRANT SELECT (id) ON call_logs TO PUBLIC", "a right to a column"),
    ("SELECT lo_create(5)", "a large object"),
    ("SELECT lo_create(0)", "a large object"),
    ("ALTER TABLE call_logs ADD x text DEFAULT pg_read_file('/etc/passwd', 0, 1)", "the function pg_read_file"),
    ("ALTER TABLE call_logs ADD CHECK (length(query_to_xml('SELECT 1', true, true, '')::text) > 0) NOT VALID", "the function query_to_xml"),
    ("ALTER TABLE call_logs ADD x int GENERATED ALWAYS AS (abs(id)) STORED", "the function abs"),
    ("CREATE INDEX ON call_logs (abs(id))", "the function abs"),
    ("CREATE INDEX ON call_logs (id) WHERE abs(id) > 1", "the function abs"),
])
def test_anything_else_in_a_dump_is_found(dump, sql, found):
    try:  # as the role that loads a dump, so that it is not its owner by which it is found
        with dump.transaction():
            dump.execute(f"SET LOCAL ROLE {ROLE}")
            dump.execute(sql)
            dump.execute("RESET ROLE")
    except psycopg.errors.InsufficientPrivilege:  # refused already; and if it were not?
        dump.execute(sql)
    assert found in left_by(dump)


class Asked(backup.Database):
    """A Database on a connection that is open."""

    def __init__(self, conn) -> None:
        self.conn = conn

    def sql(self, text: str, database: str = "", one_transaction: bool = False) -> str:
        return "\n".join("ft"[row[0]] if isinstance(row[0], bool) else str(row[0]) for row in self.conn.execute(text).fetchall())


def test_no_job_of_a_backup_waits_or_runs_after_a_restore(dump):
    """On the queue that the migrations make, with its triggers."""
    from procrastinate.jobs import Status

    names = [s.value for s in Status]
    for n, status in enumerate(names):
        dump.execute("INSERT INTO procrastinate_jobs (queue_name, task_name, lock, queueing_lock, status) VALUES ('fast', %s, %s, %s, %s)", (status, f"l{n}", f"q{n}", status))
    left = [s for s in names if s not in ("succeeded", "failed", "cancelled", "aborted")]
    assert {"todo", "doing"} <= set(left)
    assert restore.empty_queue(Asked(dump), "") == len(left)
    ended = dict(dump.execute("SELECT task_name, status::text FROM procrastinate_jobs").fetchall())
    assert ended == {s: "cancelled" if s == "todo" else "failed" if s in left else s for s in names}
    assert restore.empty_queue(Asked(dump), "") == 0
    dump.execute("DROP TABLE procrastinate_jobs CASCADE")
    assert restore.empty_queue(Asked(dump), "") == 0  # a backup from before there was a queue


def test_every_data_source_is_switched_off_in_the_real_schema(dump):
    dump.execute("SET LOCAL session_replication_role = replica")  # no project is needed for this
    for name, on in (("a", True), ("b", False)):
        dump.execute("INSERT INTO sources (project_id, name, connector, config, cursor, enabled) VALUES (1, %s, 'turn_pairs', '{\"table\": \"t\"}', '{\"last_cutoff\": \"x\"}', %s)", (name, on))
    assert restore.switch_off(Asked(dump), "", "sources") == 1
    assert dump.execute("SELECT name, enabled, config::text, cursor->>'last_cutoff' FROM sources ORDER BY name").fetchall() == [(n, False, '{"table": "t"}', "x") for n in "ab"]
    assert restore.switch_off(Asked(dump), "", "sources") == 0
    dump.execute("DROP TABLE sources CASCADE")
    assert restore.switch_off(Asked(dump), "", "sources") == 0  # a backup from before there were sources


def test_every_alert_is_switched_off_in_the_real_schema(dump):
    dump.execute("SET LOCAL session_replication_role = replica")  # no project or metric is needed for this
    for name, on in (("a", True), ("b", False)):
        dump.execute("INSERT INTO alert_rules (project_id, name, metric_id, window_hours, threshold, min_evaluations, enabled, webhook_url, last_status, last_error, created_at) "
                     "VALUES (1, %s, 1, 24, 0.9, 10, %s, 'https://hooks.example/x', 'ok', '', now())", (name, on))
    assert restore.switch_off(Asked(dump), "", "alert_rules") == 1
    assert dump.execute("SELECT name, enabled, threshold, webhook_url FROM alert_rules ORDER BY name").fetchall() == [(n, False, 0.9, "https://hooks.example/x") for n in "ab"]
    assert restore.switch_off(Asked(dump), "", "alert_rules") == 0
    dump.execute("DROP TABLE alert_rules CASCADE")
    assert restore.switch_off(Asked(dump), "", "alert_rules") == 0  # a backup from before there were alerts


def test_a_dump_with_a_schema_of_its_own_is_fine(dump):
    dump.execute(f"CREATE SCHEMA \"it's\" AUTHORIZATION {ROLE}")
    assert left_by(dump, "it's") == set()
    assert left_by(dump) == {"pg_namespace"}


@pytest.mark.parametrize(("sql", "found"), [
    ("", set()), ("ALTER DATABASE {db} IS_TEMPLATE true", {"a changed database"}), ("ALTER DATABASE {db} CONNECTION LIMIT 0", {"a changed database"}), ("GRANT CONNECT ON DATABASE {db} TO PUBLIC", {"a changed database"}),
    ("ALTER DATABASE {db} SET search_path = evil", {"a setting"}), ("ALTER ROLE {role} SET search_path = evil", {"a setting"}), ("ALTER ROLE {role} IN DATABASE {db} SET role = evil", {"a setting"}),
])
def test_what_a_dump_changes_beside_its_tables_is_found(loaded, sql, found):
    """As the role that loads it, which owns the database. All these may run in the transaction of a dump."""
    with psycopg.connect(loaded) as conn:
        name = conn.info.dbname
        before = lines(conn, restore.shared(ROLE, name))
        if sql:
            conn.execute(f"SET ROLE {ROLE}; {sql.format(db=f'"{name}"', role=ROLE)}; RESET ROLE")
        after = lines(conn, restore.shared(ROLE, name))
        conn.rollback()
    assert {line.split("\t")[0] for line in after - before} == found


def test_a_schema_that_a_dump_opens_to_others_is_found(dump):
    dump.execute("GRANT CREATE ON SCHEMA public TO PUBLIC")
    assert left_by(dump) == {"a changed schema"}


@pytest.mark.parametrize(("rights", "strong"), [
    ("", False), ("CREATEDB", False), ("SUPERUSER", True), ("CREATEROLE", True), ("IN ROLE pg_execute_server_program", True), ("IN ROLE pg_write_server_files", True), ("IN ROLE pg_read_server_files", True),
    ("IN ROLE {above}", True),
])
def test_a_user_of_a_client_that_can_do_too_much_is_known(dump, rights, strong):
    user, above = f"{ROLE}_user", f"{ROLE}_above"
    dump.execute(f"CREATE ROLE {above} SUPERUSER; CREATE ROLE {user} {rights.format(above=above)}; SET LOCAL ROLE {user}")
    assert dump.execute(restore.TOO_STRONG).fetchone()[0] is strong


class Server(backup.Database):
    """The local Postgres in place of the bundled one, through psycopg."""

    def __init__(self, name: str) -> None:
        self.name, self.user = name, make_url(os.environ["DATABASE_URL"]).username

    def connect(self, database: str, role: str = ""):
        url = make_url(os.environ["DATABASE_URL"]).set(drivername="postgresql", database=database)
        return psycopg.connect(url.render_as_string(hide_password=False), autocommit=True, options=f"-c role={role}" if role else "")

    def sql(self, text: str, database: str = "", one_transaction: bool = False) -> str:
        with self.connect(database or self.name) as conn:
            if r"\gexec" in text or "setconfig" in text:
                return "\n".join(lines(conn, text))
            out = [conn.execute(part) for part in text.split(";") if part.strip()][-1]
            return "\n".join(str(row[0]) for row in out.fetchall()) if out.description else ""


@pytest.fixture
def server():
    made = Server(f"{make_url(os.environ['DATABASE_URL']).database.removesuffix('_test')}_new_test")
    new = restore.NewDatabase(made)
    def clean():
        for name in (made.name, new.name):
            made.sql(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)', "postgres")
        made.sql(f'DROP ROLE IF EXISTS "{new.role}"', "postgres")
    clean()
    made.sql(f'CREATE DATABASE "{made.name}"', "postgres")
    yield made, new
    clean()


def test_the_role_that_loads_a_dump_has_no_rights_and_is_gone_afterwards(server):
    made, new = server
    new.make("theirs")
    watch = restore.Watch(made, new.name, new.role, "theirs")
    [rights] = made.connect("postgres").execute("SELECT rolsuper, rolcreatedb, rolcreaterole, rolreplication, rolbypassrls, rolcanlogin, (SELECT count(*) FROM pg_auth_members WHERE member = r.oid) FROM pg_roles r "
                                                "WHERE rolname = %s", [new.role]).fetchall()
    assert rights == (False, False, False, False, False, True, 0)
    url = make_url(os.environ["DATABASE_URL"]).set(drivername="postgresql", database=new.name)
    with made.connect(new.name) as admin:
        admin.execute(f"CREATE TABLE theirs.t (id int PRIMARY KEY); ALTER TABLE theirs.t OWNER TO \"{new.role}\"; ALTER ROLE \"{new.role}\" PASSWORD 'x'")
    with psycopg.connect(url.set(username=new.role, password="x").render_as_string(hide_password=False), autocommit=True) as theirs:
        assert theirs.execute("SELECT count(*) FROM theirs.t").fetchone() == (0,)
        new.close()  # a session of the dump's that would go on, and change things after they were looked at
        with pytest.raises(psycopg.OperationalError):
            theirs.execute("SELECT 1")
    assert made.sql(f"SELECT rolcanlogin FROM pg_roles WHERE rolname = '{new.role}'", "postgres") == "False"
    watch.refuse()
    new.adopt("theirs")
    assert made.sql("SELECT tableowner || schemaname FROM pg_tables WHERE tablename = 't'", new.name) == f"{made.user}public"
    assert made.sql(f"SELECT count(*) FROM pg_roles WHERE rolname = '{new.role}'", "postgres") == "0"
    new.take_the_name()
    assert made.sql("SELECT count(*) FROM t") == "0"


@pytest.mark.parametrize("server_version", [150000, 180000])
def test_a_dump_that_ends_early_is_not_kept(monkeypatch, tmp_path, server_version):
    """The real command lines with programs that note what they get: pg_restore fails after its first line."""
    for name, does in (("pg_restore", 'echo "$@" >args; cat >/dev/null; echo "CREATE TABLE t ();"; exit 1'), ("psql", "cat >sql")):
        (tmp_path / name).write_text(f"#!/bin/sh\n{does}\n")
        (tmp_path / name).chmod(0o755)
    own = object.__new__(backup.OwnDatabase)
    own.name = "x"
    monkeypatch.setattr(own, "look", lambda: {"server": server_version}, raising=False)
    monkeypatch.setattr(own, "tool", lambda tool, *args, **more: ([tool, *args], {"PATH": f"{tmp_path}:{os.environ['PATH']}"}), raising=False)
    monkeypatch.setattr(backup, "ROOT", tmp_path)
    with pytest.raises(backup.Stop, match="pg_restore failed"), own.load("public") as feed:
        feed.write(b"dump")
    args = (tmp_path / "args").read_text()
    if server_version < 170000:
        assert (tmp_path / "sql").read_text().startswith("BEGIN;\nCREATE TABLE t ();") and "COMMIT" not in (tmp_path / "sql").read_text()
    else:
        assert "--single-transaction" in args and "--exit-on-error" in args
