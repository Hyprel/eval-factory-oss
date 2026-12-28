# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Contract tests for track 11 (Data Sources on by default for self-hosted installs), written from the contract alone.

1. With FEATURES empty a self-hosted server offers agents, conversations, metrics, overview, online_evals, sources
   (and, since test suites V1, test_suites)
   (`RELEASED` and selfhost/compose.yaml agree). An .env with its own list is unchanged; FEATURES unset is everything.
2. The docs no longer say sources are off by default.
3. The offline upgrade steps bring selfhost/connectors/ along without overwriting the customer's files.
4. backup.py takes the connector files (CONNECTORS_DIR, else selfhost/connectors/): regular *.py directly in the folder,
   no link followed. restore.py puts them where the restored .env says and never overwrites a different file. Older
   backups still restore. A missing or empty folder is fine; an unreadable file is named and gives exit status 3.
5. A display_name or secret label that shows nothing counts as blank; it is trimmed before the one-line check; a half
   surrogate pair is that one connector's error.
7. restore.py leaves every data source switched off before any service of the new install starts, changes nothing else
   about it, and says how many were on. 8. Its advice about CONNECTORS_DIR is safe to follow. 9. It names the connector
   files it puts in place and says they run as code. 10. backup.py takes the folder Compose reports as mounted at
   /app/connectors. 11. A linked *.py, or a CONNECTORS_DIR that is not there, gives exit status 3. 12. A backup from
   before connector files were kept says so. 13. A restore stopped while writing a connector file leaves nothing that
   the next run would keep. 14. restore.py switches every alert off as it does the sources, changes nothing else about
   it, and says how many were on.

Points 7 and 14 run whatever SQL restore.py issues about `sources` and `alert_rules` with the real psql, on a throwaway database of the test
server that holds the tables as the app's models make them. It appears when pg_restore has run, and the stand-in notes how
many sources and alerts are on at every start of a service.

Backup and restore run the real scripts on the suite's stand-in for Docker (tests/fake_docker.py), in throwaway folders.
Nothing here names a member of the archive: a connector file is found in it by its content.

Assumptions where the contract is silent: restore takes no folder from the backup's .env (as for every other folder), so
"where the restored .env says" is the CONNECTORS_DIR of the .env in the folder that is restored into; a link in the
connectors folder may be passed over (exit 0) or reported (exit 3)."""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import psycopg
import pytest
import yaml
from app import features
from app.config import settings
from app.main import app
from app.models import AlertRule, Credential, Source, SourceRun
from conftest import TEST_DB, sign_in
from fastapi.testclient import TestClient
from sqlalchemy.dialects import postgresql
from sqlalchemy.engine import make_url
from sqlalchemy.schema import CreateTable
from test_backup import BESIDE, EMPTY, FINE, NEW_FILES, OWN, ROOT, Machine, archive, backup, fake_docker, removal, unpacked

SHIPPED_FEATURES = {"agents", "conversations", "metrics", "overview", "online_evals", "test_suites", "sources"}
FIVE = "agents,conversations,metrics,overview,online_evals"
COMPOSE = ROOT / "selfhost" / "compose.yaml"
README = ROOT / "selfhost" / "README.md"
SHIPPED = (ROOT / "selfhost" / "connectors" / "turn_pairs.py").read_bytes()


def compose_gives(env: dict[str, str]) -> str:
    """The FEATURES that selfhost/compose.yaml hands the backend when .env holds `env`."""
    given = yaml.safe_load(COMPOSE.read_text())["services"]["backend"]["environment"]["FEATURES"]
    m = re.fullmatch(r"\$\{FEATURES(:?)-([^}]*)\}", given)
    assert m, f"compose.yaml: expected FEATURES to be ${{FEATURES:-default}}, got {given!r}"
    there = env.get("FEATURES")
    return m[2] if there is None or (m[1] and not there) else there


def server(value: str | None) -> tuple[set[str], int]:
    """A fresh server with this FEATURES: what it says it offers, and the status of GET /connectors without sign-in."""
    env = {n: v for n, v in os.environ.items() if n != "FEATURES"}
    if value is not None:
        env["FEATURES"] = value
    code = (f"import json, sys; sys.path.insert(0, {str(ROOT / 'backend')!r}); from fastapi.testclient import TestClient; from app.main import app; "
            "c = TestClient(app); print('RESULT', json.dumps([c.get('/api/v1/features').json()['enabled'], c.get('/api/v1/connectors').status_code]))")
    done = subprocess.run([sys.executable, "-I", "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=180)
    assert done.returncode == 0, done.stderr[-2000:]
    on, status = json.loads(done.stdout.rsplit("RESULT ", 1)[1])
    return set(on), status


@pytest.mark.parametrize("env", [{}, {"FEATURES": ""}], ids=["no-line", "empty-line"])
def test_a_self_hosted_server_with_an_empty_features_offers_the_release(env):
    on, connectors = server(compose_gives(env))
    assert on == SHIPPED_FEATURES
    assert connectors != 404, "GET /api/v1/connectors answers 404: sources are off"


def test_released_and_compose_name_the_same_features():
    assert set(features.RELEASED) == SHIPPED_FEATURES
    assert set(compose_gives({}).split(",")) == SHIPPED_FEATURES


@pytest.mark.parametrize("own", [FIVE, "agents,conversations,metrics", "agents"], ids=["the-old-default", "three", "one"])
def test_an_env_with_its_own_list_does_not_change(own):
    given = compose_gives({"FEATURES": own})
    assert given == own
    on, connectors = server(given)
    assert on == set(own.split(",")) and connectors == 404


def test_features_unset_outside_compose_is_still_everything():
    on, connectors = server(None)
    assert on == set(features.FEATURES) and connectors != 404


def section(text: str, heading: str) -> str:
    """One section of a markdown file, its subsections included. A `#` line inside a code block is no heading."""
    lines, level, fence, out = text.splitlines(), 0, False, []
    for line in lines:
        if line.startswith("```"):
            fence = not fence
        m = None if fence else re.match(r"(#+) (.*)", line)
        if m and level and len(m[1]) <= level:
            break
        if m and not level and m[2].strip() == heading:
            level = len(m[1])
        if level:
            out.append(line)
    assert out, f"there is no section {heading!r}"
    return "\n".join(out)


OFF_BY_DEFAULT = re.compile(r"default[^.\n]{0,40}(leaves?( it| sources)? out|does not (have|include|turn))|sources[^.\n]{0,60}off by default|five defaults plus", re.I)


@pytest.mark.parametrize("where", ["readme-features", "readme-connectors", "features.py"])
def test_no_text_says_that_sources_are_off_by_default(where):
    text = {"readme-features": lambda: section(README.read_text(), "Features"), "readme-connectors": lambda: section(README.read_text(), "Your own connectors"),
            "features.py": lambda: features.__doc__ or ""}[where]()
    assert not (found := OFF_BY_DEFAULT.search(text)), f"still says: {found[0]!r}"
    if where == "readme-features":
        previews = next((p for p in text.split("\n\n") if "FEATURES=all" in p), "")
        assert "`sources`" not in previews and re.search(r"\bsources\b", text, re.I), "the Features section does not name sources among what is on"
    if where == "features.py":
        first = next(p for p in text.split("\n- ") if p.startswith("First release"))
        assert re.search(r"sources|ingestion", first, re.I), f"the first release does not name sources: {first!r}"


def test_the_readme_tells_an_install_with_its_own_list_to_add_sources():
    text = section(README.read_text(), "Features") + "\n" + section(README.read_text(), "Your own connectors")
    told = [s for s in re.split(r"(?<=\.)\s+|\n\n", text) if "`sources`" in s and re.search(r"\badd", s, re.I) and re.search(r"own|list|FEATURES", s)]
    assert told, "no sentence says that an install with its own FEATURES list adds `sources` to it"


def test_the_readme_shows_the_example_of_another_folder():
    assert "CONNECTORS_DIR=./my-conn" in README.read_text()


def test_the_offline_upgrade_steps_bring_the_connectors_along_and_keep_the_customers_files():
    text = section(README.read_text(), "Install without internet")
    at = text.find("To upgrade")
    assert at >= 0, "the offline section has no 'To upgrade' steps"
    steps = text[at:]
    assert "selfhost/connectors" in steps, "the upgrade steps do not bring selfhost/connectors/ along"
    assert re.search(r"overwrit|replac|keep|\bcp\b[^\n`]* -\w*n\b|--no-clobber|--ignore-existing", steps, re.I), "the steps do not say that the customer's files are not overwritten"
    for command in re.findall(r"\bcp\b[^\n`]*connectors[^\n`]*", steps):
        assert re.search(r" -\w*[ni]\w*\b|--no-clobber|--interactive", command), f"this command overwrites files that are there: {command!r}"


# backup and restore

MINE = b'# Meridian Bank\nQUERY = "SELECT * FROM chats"\n'
HELPER = b"# shared by the connectors of Patient BigQuery\nPAGE = 500\n"
ACCENT = "# données\nNAME = 'Données'\n".encode()
OUTSIDE = b"OUTSIDE-THE-FOLDER-7f3a\n"

SHIM = """import json, os, re, signal, subprocess, sys
from pathlib import Path
sys.path.insert(0, {tests!r})
args = sys.argv[1:]
home = Path(os.environ["FAKE"])
real = [sys.executable, "-S", {fake!r}, *args]
pg = json.loads((home / "pg.json").read_text()) if (home / "pg.json").exists() else None

def psql(sql, *more):
    return subprocess.run([pg["psql"], "-X", "-q", "-A", "-t", "-v", "ON_ERROR_STOP=1", *more, "-d", pg["url"], "-f", "-"], input=sql.encode(), capture_output=True)

def starts_a_service():
    if "compose" not in args:
        return False
    for at, word in enumerate(args):
        if word in ("up", "start", "restart", "run"):
            services = [a for a in args[at + 1:] if not a.startswith("-") and not a.isdigit()]
            return not services or bool(set(services) - {{"postgres", "clickhouse"}})
    return False

def switched_on(table):
    for schema in ("public", "vb_data"):
        done = psql("SELECT count(*) FROM " + schema + "." + table + " WHERE enabled;")
        if not done.returncode:
            return int(done.stdout)
    return None

if starts_a_service():
    with open(home / "starts", "a") as f:
        f.write(json.dumps({{"args": args[args.index("compose"):][-6:], "on": switched_on("sources") if pg else None, "alerts": switched_on("alert_rules") if pg else None}}) + chr(10))
    if (home / "kill-at-start").exists():
        (home / "kill-at-start").unlink()
        os.kill(os.getppid(), signal.SIGKILL)
        sys.exit(1)

if pg and ("pg_restore" in args or "bash" in args):
    done = subprocess.run(real)
    if not done.returncode:
        seeded = psql(pg["seed"])
        if seeded.returncode:
            sys.exit("seeding the test database failed: " + seeded.stderr.decode())
    sys.exit(done.returncode)

if pg and "psql" in args:
    text = sys.stdin.read()
    flags = args[args.index("-X"):]
    if "-c" in flags:
        text = flags[flags.index("-c") + 1]
    if re.search(r"\\b(sources|alert_rules)\\b", text, re.I):
        target = flags[flags.index("-d") + 1] if "-d" in flags else os.environ.get("PGDATABASE", "")
        if target == "postgres":
            sys.exit("ERROR: the relation does not exist")
        refuse = home / "fail-switch-off"
        if refuse.exists() and re.search(refuse.read_text(), text, re.I) and re.search("update|alter|truncate|delete", text, re.I):
            (home / "switch-off-failed").touch()
            sys.exit("ERROR: could not write to the table")
        done = psql(text, *(["-1"] if "-1" in flags else []))
        sys.stdout.buffer.write(done.stdout)
        sys.stderr.buffer.write(done.stderr)
        sys.exit(done.returncode)
    if text.lstrip().startswith("CREATE SCHEMA"):
        sys.exit(0)
    if "ALTER SCHEMA" in text:
        moved = psql("DROP SCHEMA public CASCADE; " + re.search('ALTER SCHEMA [^;]+;', text)[0])
        if moved.returncode:
            sys.exit(moved.stderr.decode())
    sys.exit(subprocess.run(real, input=text.encode()).returncode)

if "config" not in args or "reader" in args:
    os.execv(sys.executable, real)
done = subprocess.run(real, stdout=subprocess.PIPE)
if done.returncode:
    sys.exit(done.returncode)
import fake_docker
found = json.loads(done.stdout)
option = lambda name: args[args.index(name) + 1]
folder = fake_docker.env_file(option("--env-file")).get("CONNECTORS_DIR") or "./selfhost/connectors"
for at, word in enumerate(args):
    if word == "-f" and "override" in args[at + 1]:
        for source in re.findall(r"(?m)^\\s*-\\s*(.+?):/app/connectors(?::ro)?\\s*$", Path(args[at + 1]).read_text()):
            folder = source
volumes = [v for v in found["services"]["backend"]["volumes"] if v.get("target") != "/app/connectors"]
volumes.append({{"type": "bind", "source": os.path.normpath(os.path.join(option("--project-directory"), folder)), "target": "/app/connectors", "read_only": True}})
found["services"]["backend"]["volumes"] = volumes
print(json.dumps(found))
"""


def shipped(folder: Path) -> Path:
    """What unpacking or cloning brings: the connectors folder with turn_pairs.py."""
    (folder / "selfhost" / "connectors").mkdir(exist_ok=True)
    (folder / "selfhost" / "connectors" / "turn_pairs.py").write_bytes(SHIPPED)
    return folder


@pytest.fixture
def machine(tmp_path) -> Machine:
    """An install that runs. Its Docker also says, as `docker compose config` does, which folder is mounted at /app/connectors."""
    folder = shipped(unpacked(tmp_path / "install"))
    (folder / ".env").write_text("OPENAI_API_KEY=mine\n")
    home = tmp_path / "home"
    (home / "bin").mkdir(parents=True)
    fake_docker.new_machine(home, folder)
    (home / "shim.py").write_text(SHIM.format(tests=str(ROOT / "tests"), fake=str(ROOT / "tests" / "fake_docker.py")))
    (home / "bin" / "docker").write_text(f"#!/bin/sh\nFAKE='{home}' exec {sys.executable} -S {home / 'shim.py'} \"$@\"\n")
    (home / "bin" / "docker").chmod(0o755)
    return Machine(home, folder)


def new_machine_without_install(machine: Machine) -> Machine:
    machine.set(volumes={}, containers={}, app={}, dbs={}, roles={})
    shutil.rmtree(machine.home / "vol")
    return Machine(machine.home, shipped(unpacked(machine.folder.parent / "new-folder")))


def connectors(of: Machine) -> Path:
    return of.folder / "selfhost" / "connectors"


def put_all(folder: Path, files: dict[str, bytes]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (folder / name).write_bytes(content)
        (folder / name).chmod(0o644)


def use(of: Machine, folder: str) -> None:
    with open(of.folder / ".env", "a") as f:
        f.write(f"CONNECTORS_DIR={folder}\n")


def take(of: Machine, code: int | tuple[int, ...] = 0) -> tuple[Path, str]:
    target = of.folder.parent / f"backup-{secrets.token_hex(3)}.tar"
    done = of.run("backup.py", target)
    said = done.stdout + done.stderr
    assert done.returncode in (code if isinstance(code, tuple) else (code,)) and "Traceback" not in said, said
    assert target.is_file(), said
    return target, said


def members(tar_path: Path) -> list[tuple[tarfile.TarInfo, bytes]]:
    with tarfile.open(tar_path) as tar:
        return [(m, tar.extractfile(m).read() if m.isfile() else b"") for m in tar.getmembers()]


def holds(tar_path: Path, content: bytes) -> list[str]:
    return [m.name for m, data in members(tar_path) if data == content]


def restore_into(of: Machine, file: Path, *args: str) -> str:
    """A restore that succeeds: the data is in and the app runs."""
    said = of.restore(*args, file)
    assert "restored" in said and of.runs(), said
    return said


def files_in(folder: Path) -> dict[str, bytes]:
    return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def everywhere(top: Path, content: bytes) -> list[Path]:
    """Every file under `top` with this content. The backup files themselves hold it inside a tar, so they never match."""
    return [p for p in top.rglob("*") if p.is_file() and not p.is_symlink() and p.read_bytes() == content]


CUSTOMER = {"meridian_bank.py": MINE, "_shared.py": HELPER, "données bank.py": ACCENT}


def test_the_connector_files_come_back_on_a_new_machine(machine):
    put_all(connectors(machine), CUSTOMER)
    file, _ = take(machine)
    for name, content in CUSTOMER.items():
        assert holds(file, content), f"{name} is not in the backup"
    new = new_machine_without_install(machine)
    restore_into(new, file)
    assert files_in(connectors(new)) == {**CUSTOMER, "turn_pairs.py": SHIPPED}


def test_a_restored_connector_can_be_read_by_the_containers(machine):
    """They run as another user than the person who restores: a file readable by its owner alone never shows in the app."""
    put_all(connectors(machine), {"meridian_bank.py": MINE})
    file, _ = take(machine)
    new = new_machine_without_install(machine)
    use(machine, "")
    (new.folder / ".env").write_text("CONNECTORS_DIR=./my-conn\n")
    restore_into(new, file)
    restored = new.folder / "my-conn" / "meridian_bank.py"
    assert restored.read_bytes() == MINE
    assert restored.stat().st_mode & 0o044 == 0o044, f"mode {restored.stat().st_mode & 0o777:o}"
    assert restored.parent.stat().st_mode & 0o055 == 0o055, f"folder mode {restored.parent.stat().st_mode & 0o777:o}"


@pytest.mark.parametrize("absolute", [False, True], ids=["relative", "absolute"])
def test_the_folder_of_connectors_dir_is_the_one_backed_up_and_filled(machine, absolute):
    folder = machine.folder.parent / "elsewhere" if absolute else machine.folder / "my-conn"
    use(machine, str(folder) if absolute else "./my-conn")
    put_all(folder, {"meridian_bank.py": MINE})
    put_all(connectors(machine), {"not_in_use.py": HELPER})
    file, _ = take(machine)
    assert holds(file, MINE), "the file of CONNECTORS_DIR is not in the backup"
    assert not holds(file, HELPER), "selfhost/connectors/ was backed up although CONNECTORS_DIR names another folder"
    new = new_machine_without_install(machine)
    target = machine.folder.parent / "new-elsewhere" if absolute else new.folder / "my-conn"
    (new.folder / ".env").write_text(f"CONNECTORS_DIR={target if absolute else './my-conn'}\n")
    restore_into(new, file)
    assert files_in(target)["meridian_bank.py"] == MINE
    assert "meridian_bank.py" not in files_in(connectors(new))


def test_a_folder_named_in_the_backups_env_is_not_written_by_a_restore(machine):
    folder = machine.folder.parent / "named-by-the-backup"
    use(machine, str(folder))
    put_all(folder, {"meridian_bank.py": MINE})
    file, _ = take(machine)
    shutil.rmtree(folder)
    new = new_machine_without_install(machine)
    restore_into(new, file)
    assert not folder.exists(), "the restore wrote to a folder that only the backup's .env names"
    assert files_in(connectors(new))["meridian_bank.py"] == MINE


def test_a_restore_keeps_a_different_file_that_is_there_and_names_it(machine):
    theirs, newer, edited = MINE, b"# written on the new machine, keep me\n", SHIPPED + b"# our own change\n"
    put_all(connectors(machine), {"meridian_bank.py": theirs, "patient_bigquery.py": HELPER, "turn_pairs.py": edited})
    file, _ = take(machine)
    new = new_machine_without_install(machine)
    put_all(connectors(new), {"meridian_bank.py": newer, "only_here.py": ACCENT})
    said = restore_into(new, file)
    assert files_in(connectors(new)) == {"meridian_bank.py": newer, "only_here.py": ACCENT, "patient_bigquery.py": HELPER, "turn_pairs.py": SHIPPED}
    assert "meridian_bank.py" in said and "turn_pairs.py" in said, f"the kept files are not named:\n{said}"
    assert "patient_bigquery.py" not in [w for line in said.splitlines() if "meridian_bank.py" in line for w in re.split(r"[\s,:'\"]+", line)]


def test_a_restore_beside_an_install_leaves_the_old_folder_alone(machine):
    put_all(connectors(machine), {"meridian_bank.py": MINE})
    file, _ = take(machine)
    second = Machine(machine.home, shipped(unpacked(machine.folder.parent / "beside")), "second")
    before = files_in(connectors(machine))
    restore_into(second, file, *BESIDE)
    assert files_in(connectors(machine)) == before
    assert files_in(connectors(second))["meridian_bank.py"] == MINE


@pytest.mark.parametrize("exists", [True, False], ids=["to-a-file", "to-nothing"])
def test_a_restore_does_not_write_through_a_link_in_the_folder(machine, exists):
    put_all(connectors(machine), {"meridian_bank.py": MINE})
    file, _ = take(machine)
    assert holds(file, MINE), "the connector file is not in the backup"
    new = new_machine_without_install(machine)
    outside = machine.folder.parent / "outside.py"
    if exists:
        outside.write_bytes(OUTSIDE)
    (connectors(new) / "meridian_bank.py").symlink_to(outside)
    said = restore_into(new, file)
    assert (outside.read_bytes() == OUTSIDE) if exists else not outside.exists(), "the restore wrote outside the folder, through a link"
    assert (connectors(new) / "meridian_bank.py").is_symlink(), "what was on disk was replaced"
    assert "meridian_bank.py" in said


def test_the_backup_takes_only_py_files_that_lie_in_the_folder_itself(machine):
    folder = connectors(machine)
    put_all(folder, {"meridian_bank.py": MINE})
    others = {"notes.txt": b"note-1\n", "key.json": b'{"k":"note-2"}\n', "meridian_bank.py.bak": b"note-3\n", "old.pyc": b"note-4\n"}
    put_all(folder, others)
    put_all(folder / "sub", {"deeper.py": b"# note-5\n"})
    put_all(folder / "folder.py", {"inside.py": b"# note-6\n"})
    file, _ = take(machine)
    assert holds(file, MINE), "the connector file is not in the backup"
    for content in [*others.values(), b"# note-5\n", b"# note-6\n"]:
        assert not holds(file, content), f"{content!r} is in the backup as {holds(file, content)}"


def test_the_backup_follows_no_link(machine):
    folder = connectors(machine)
    put_all(folder, {"meridian_bank.py": MINE})
    outside = machine.folder.parent / "outside"
    put_all(outside, {"private.py": OUTSIDE})
    (folder / "leak.py").symlink_to(outside / "private.py")
    (folder / "linked_folder.py").symlink_to(outside)
    (folder / "dangling.py").symlink_to(outside / "not-there")
    file, said = take(machine, code=3)
    assert all(n in said for n in ("leak.py", "linked_folder.py", "dangling.py")), f"not every link is named:\n{said}"
    assert holds(file, MINE), "the connector file is not in the backup"
    assert not holds(file, OUTSIDE), "the backup followed a link to a file outside the folder"
    assert all(m.isfile() for m, _ in members(file)), "the backup holds a link, which restore.py refuses"


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads every file")
def test_an_unreadable_connector_file_is_named_and_gives_status_3(machine):
    folder = connectors(machine)
    put_all(folder, {"meridian_bank.py": MINE, "locked_feed.py": HELPER})
    (folder / "locked_feed.py").chmod(0)
    try:
        file, said = take(machine, code=3)
    finally:
        (folder / "locked_feed.py").chmod(0o644)
    assert "locked_feed.py" in said and "NOT COMPLETE" in said
    assert holds(file, MINE), "the files that can be read are not in the backup"
    new = new_machine_without_install(machine)
    assert "locked_feed.py" in restore_into(new, file), "the restore does not repeat what is missing"
    assert files_in(connectors(new))["meridian_bank.py"] == MINE


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads every folder")
def test_an_unreadable_connectors_folder_is_not_a_complete_backup(machine):
    folder = connectors(machine)
    put_all(folder, {"meridian_bank.py": MINE})
    folder.chmod(0)
    try:
        _, said = take(machine, code=3)
    finally:
        folder.chmod(0o755)
    assert "connector" in said.lower()


@pytest.mark.parametrize("state", ["missing", "empty"])
def test_a_missing_or_empty_default_folder_is_no_error(machine, state):
    shutil.rmtree(connectors(machine))
    if state == "empty":
        connectors(machine).mkdir()
    file, said = take(machine)
    assert "NOT COMPLETE" not in said
    restore_into(new_machine_without_install(machine), file)


def test_a_large_connector_file_never_costs_the_backup(machine):
    big = b"# rows\n" + b"#" * (2 * backup.SMALL) + b"\n"
    put_all(connectors(machine), {"big_lookup.py": big})
    file, said = take(machine, code=(0, 3))
    new = new_machine_without_install(machine)
    restore_into(new, file)
    assert files_in(connectors(new)).get("big_lookup.py") == big or "big_lookup.py" in said, "the file is neither in the backup nor named"


def test_a_backup_made_before_this_change_still_restores(machine):
    new = new_machine_without_install(machine)
    put_all(connectors(new), {"meridian_bank.py": MINE})
    restore_into(new, archive(new.folder.parent / "old.tar", NEW_FILES, **FINE))
    assert new.whose() == "new"
    assert files_in(connectors(new)) == {"meridian_bank.py": MINE, "turn_pairs.py": SHIPPED}


def rewritten(source: Path, target: Path, old: str, new: tarfile.TarInfo | str, content: bytes) -> Path:
    """The backup with the member `old` under another name (or as another kind), and a manifest that agrees."""
    found = members(source)
    manifest = json.loads(next(data for m, data in found if m.name == backup.MANIFEST))
    with tarfile.open(target, "w", format=tarfile.GNU_FORMAT) as tar:
        for m, data in found:
            if m.name == backup.MANIFEST:
                continue
            if m.name == old:
                del manifest["files"][old]
                if isinstance(new, str):
                    m.name, data = new, content
                    manifest["files"][new] = {"size": len(content), "sha256": hashlib.sha256(content).hexdigest()}
                else:
                    m, data = new, b""
            m.size = len(data)
            tar.addfile(m, io.BytesIO(data))
        text = json.dumps(manifest).encode()
        last = tarfile.TarInfo(backup.MANIFEST)
        last.size = len(text)
        tar.addfile(last, io.BytesIO(text))
    return target


@pytest.mark.parametrize("bad", ["../escaped.py", "../../escaped.py", "sub/escaped.py", "..\\escaped.py", "escaped.sh", "/abs", "symlink"])
def test_a_changed_backup_cannot_write_outside_the_folder(machine, bad):
    put_all(connectors(machine), {"meridian_bank.py": MINE})
    file, _ = take(machine)
    names = holds(file, MINE)
    assert len(names) == 1, f"the connector file is not in the backup once: {names}"
    name = names[0]
    assert name.endswith("meridian_bank.py"), name
    prefix = name.removesuffix("meridian_bank.py")
    escaped = machine.folder.parent / "escaped.py"
    if bad == "symlink":
        member = tarfile.TarInfo(name)
        member.type, member.linkname = tarfile.SYMTYPE, str(escaped)
        changed: tarfile.TarInfo | str = member
    else:
        changed = str(escaped) if bad == "/abs" else prefix + bad
    crafted = rewritten(file, file.parent / "crafted.tar", name, changed, OUTSIDE)
    new = new_machine_without_install(machine)
    new.run("restore.py", crafted)
    assert not everywhere(machine.folder.parent, OUTSIDE), f"written to {everywhere(machine.folder.parent, OUTSIDE)}"
    assert not escaped.exists() and not escaped.is_symlink()
    assert not [p for p in connectors(new).rglob("*") if p.is_symlink() or p.is_dir() or p.suffix != ".py"]


# names that show nothing

ENTRY_KEYS = {"name", "description", "file", "config_schema", "secret_names", "error", "display_name", "custom", "secret_labels"}


@pytest.fixture()
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "connectors_path", tmp_path)
    return tmp_path


@pytest.fixture()
def client():
    with TestClient(app) as c:
        sign_in(c, f"Sources default {secrets.token_hex(4)}")
        yield c


def connector(folder: Path, file: str, *, name: str | None = None, description: str = "A connector for a test", secret_names: tuple[str, ...] = ("key",), **attrs: object) -> None:
    lines = "".join(f"    {key} = {value!r}\n" for key, value in attrs.items())
    (folder / f"{file}.py").write_text(f'''from pydantic import BaseModel
from hyprel_ingest import PullConnector


class Config(BaseModel):
    pass


class Mine(PullConnector[Config]):
    name = {file if name is None else name!r}
    description = {description!r}
    Config = Config
    secret_names = {secret_names!r}
{lines}
    def fetch(self, config, secrets, cursor, cutoff):
        yield from ()

    def build(self, rows, config):
        yield from ()
''', encoding="utf-8")


def rows(client) -> dict[str, dict]:
    answer = client.get("/api/v1/connectors")
    assert answer.status_code == 200, f"GET /connectors: {answer.status_code} {answer.text[:300]}"
    found = {r["file"]: r for r in answer.json()}
    assert all(set(r) == ENTRY_KEYS for r in found.values())
    return found


INVISIBLE = {"zero-width-space": "\u200b", "several": "\u200b\u200c\u200d\u2060\ufeff", "soft-hyphen": "\u00ad", "spaces-and-invisible": " \u00a0\u200b\u3000 ", "direction-marks": "\u200e\u200f\u202a\u202c",
             "no-break-spaces": "\u00a0\u202f", "control": "\x00\x07"}


@pytest.mark.parametrize("value", INVISIBLE.values(), ids=INVISIBLE)
def test_a_name_that_shows_nothing_is_made_from_the_code_name(client, folder, value):
    connector(folder, "patient_bigquery", display_name=value, secret_names=("api_key",), secret_labels={"api_key": value})
    row = rows(client)["patient_bigquery.py"]
    assert (row["error"], row["display_name"], row["secret_labels"]) == ("", "Patient bigquery", {"api_key": "Api key"})


@pytest.mark.parametrize("value", ["👩\u200d👩\u200d👧 Meridian", "क्\u200dष", "می\u200cخواهم"], ids=["emoji", "devanagari", "persian"])
def test_a_visible_name_with_a_joiner_inside_is_kept_as_it_is(client, folder, value):
    connector(folder, "meridian_bank", display_name=value, secret_labels={"key": value})
    row = rows(client)["meridian_bank.py"]
    assert (row["error"], row["display_name"], row["secret_labels"]) == ("", value, {"key": value})


@pytest.mark.parametrize("value", ["Name\n", "\nName", " Name \r\n", "Name\n\n", "Name\u2028", "a" * 60 + "\n"], ids=["after", "before", "crlf", "two", "line-separator", "sixty"])
def test_a_name_is_trimmed_before_the_one_line_check(client, folder, value):
    connector(folder, "meridian_bank", display_name=value, secret_labels={"key": value})
    row = rows(client)["meridian_bank.py"]
    assert (row["error"], row["display_name"], row["secret_labels"]) == ("", value.strip(), {"key": value.strip()})


@pytest.mark.parametrize("attribute", ["display_name", "secret_labels"])
@pytest.mark.parametrize("value", ["Na\nme", "Na\r\nme\n", "Na\u2028me"], ids=["lf", "crlf", "line-separator"])
def test_a_name_on_two_lines_is_still_refused(client, folder, attribute, value):
    connector(folder, "meridian_bank", **{attribute: value if attribute == "display_name" else {"key": value}})
    row = rows(client)["meridian_bank.py"]
    assert attribute in row["error"], row
    assert "Na" not in row["error"]


@pytest.mark.parametrize("bad", [{"display_name": "\ud83d"}, {"display_name": "Patient \udc00 BigQuery"}, {"secret_labels": {"key": "\ud83d"}}, {"name": "\ud83d"}, {"description": "rows \ud83d"}],
                         ids=["display-name", "inside-a-name", "secret-label", "name", "description"])
def test_half_a_surrogate_pair_breaks_only_its_own_connector(client, folder, bad):
    connector(folder, "broken_feed", **bad)
    connector(folder, "meridian_bank", display_name="Meridian Bank 👩")
    found = rows(client)
    assert set(found) == {"broken_feed.py", "meridian_bank.py"}
    assert found["broken_feed.py"]["error"], "the connector with half a surrogate pair shows no error"
    assert found["broken_feed.py"]["display_name"].strip()
    assert (found["meridian_bank.py"]["error"], found["meridian_bank.py"]["display_name"]) == ("", "Meridian Bank 👩")


# 7: a restored install reads nothing by itself

READ_TO = '{"last_cutoff": "2026-12-20T10:00:00+00:00", "after": "row-4711"}'
CONFIG = '{"table": "chats", "project": "meridian-bank", "limit": 500}'
SOURCE_COLUMNS = "id, project_id, agent_id, name, connector, config, credential_id, poll_interval_minutes, quiet_window_minutes, cursor, evaluate, created_at"


WEBHOOK = "https://hooks.meridian.example/T1/alerts"


def tables(enabled: list[bool], schema: str, alerts: list[bool] | None = None) -> str:
    """The tables a dump of an install with these sources and alerts brings, as the app's models make them (without foreign keys)."""
    make = "".join(str(CreateTable(m.__table__, include_foreign_key_constraints=[]).compile(dialect=postgresql.dialect())) + ";\n" for m in (Source, Credential, SourceRun, AlertRule))
    rows = "".join(f"INSERT INTO sources (id, project_id, agent_id, name, connector, config, credential_id, poll_interval_minutes, quiet_window_minutes, cursor, enabled, evaluate, created_at) "
                   f"OVERRIDING SYSTEM VALUE VALUES ({n}, {1 + n % 2}, NULL, 'feed {n}', 'turn_pairs', '{CONFIG}', 1, 45, 15, '{READ_TO}', {on}, true, '2026-11-01T00:00:00Z');\n"
                   for n, on in enumerate(enabled, 1))
    rows += "".join("INSERT INTO alert_rules (id, project_id, name, metric_id, agent_id, window_hours, threshold, min_evaluations, enabled, webhook_url, last_status, last_fired_at, last_error, created_at) "
                    f"OVERRIDING SYSTEM VALUE VALUES ({n}, {1 + n % 2}, 'alert {n}', {10 + n}, NULL, 6, 0.85, 25, {on}, '{WEBHOOK}', 'firing', '2026-12-19T08:00:00Z', 'the webhook answered 500', '2026-11-02T00:00:00Z');\n"
                    for n, on in enumerate(alerts or [], 1))
    empty = "" if schema == "public" else "CREATE SCHEMA public;\n"  # a new database has one
    return (f"SET client_min_messages = warning;\nDROP SCHEMA IF EXISTS public CASCADE;\nDROP SCHEMA IF EXISTS vb_data CASCADE;\nCREATE SCHEMA {schema};\n{empty}SET search_path = {schema};\n{make}{rows}"
            "INSERT INTO credentials (project_id, provider, name, secret_enc, hint, meta, source, created_at) VALUES (1, 'connector', 'bank', 'sealed-secret-9d1', '9d1', '{}', 'ui', '2026-11-01T00:00:00Z');\n")


class Sources:
    """The `sources`, `alert_rules` and `credentials` of the database that a restore fills, in a real throwaway database."""

    def __init__(self, machine: Machine, url: str) -> None:
        self.machine, self.url = machine, url

    def hold(self, enabled: list[bool], schema: str = "public", alerts: list[bool] | None = None) -> None:
        given = {"psql": shutil.which("psql"), "url": self.url, "seed": tables(enabled, schema, alerts)}
        assert given["psql"], "these tests need psql on the PATH"
        (self.machine.home / "pg.json").write_text(json.dumps(given))

    def query(self, sql: str) -> list[tuple]:
        with psycopg.connect(self.url) as conn:
            return conn.execute(sql).fetchall()

    def state(self) -> list[tuple]:
        return self.query(f"SELECT {SOURCE_COLUMNS.replace('config', 'config::text')} FROM public.sources ORDER BY id") + self.query("SELECT provider, name, secret_enc, hint, meta::text FROM public.credentials")

    def on(self) -> list[bool]:
        return [row[0] for row in self.query("SELECT enabled FROM public.sources ORDER BY id")]

    @property
    def starts(self) -> list[dict]:
        log = self.machine.home / "starts"
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    def forget_starts(self) -> None:
        (self.machine.home / "starts").unlink(missing_ok=True)

    def assert_off_at_every_start(self) -> None:
        assert self.starts, "no service of the new install was started"
        assert all(s["on"] == 0 for s in self.starts), f"a service started while sources were on: {self.starts}"


@pytest.fixture
def sources(machine):
    url = make_url(TEST_DB).set(drivername="postgresql")
    name = f"vb_sources_{secrets.token_hex(5)}_test"
    admin = url.set(database="postgres").render_as_string(hide_password=False)
    with psycopg.connect(admin, autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE "{name}"')
    yield Sources(machine, url.set(database=name).render_as_string(hide_password=False))
    with psycopg.connect(admin, autocommit=True) as conn:
        conn.execute(f'DROP DATABASE "{name}" WITH (FORCE)')


NINE = [True, True, False, True, True, True, False, True, True]  # seven are on


def target_of(machine: Machine, way: str, file: Path) -> tuple[Machine, tuple[str, ...]]:
    """A new machine, a second install beside the running one, or one into the person's own Postgres."""
    if way == "new-machine":
        return new_machine_without_install(machine), ()
    second = Machine(machine.home, shipped(unpacked(machine.folder.parent / "beside")), "second")
    if way == "beside":
        return second, BESIDE
    (second.folder / ".env").write_text(OWN)
    machine.set(own={"x": EMPTY})
    return second, ()


@pytest.mark.parametrize("way", ["new-machine", "beside", "own-database"])
def test_every_source_is_off_before_any_service_starts_and_nothing_else_changes(machine, sources, way):
    file, _ = take(machine)
    sources.hold(NINE)
    with psycopg.connect(sources.url) as conn:  # what the backup holds, to compare with
        conn.execute(tables(NINE, "public"))
    before = sources.state()
    sources.forget_starts()
    new, args = target_of(machine, way, file)
    said = restore_into(new, file, *args)
    sources.assert_off_at_every_start()
    assert sources.on() == [False] * 9
    assert sources.state() == before, "something else about a source or its secret changed"
    note = [line for line in said.splitlines() if re.search(r"\bsources?\b", line, re.I) and re.search(r"\b7\b", line)]
    assert note and note[0].startswith("NOTE"), f"no NOTE says how many sources were on:\n{said}"
    told = said[said.index(note[0]):]
    assert "Settings" in told and re.search(r"(switch|turn)\w*[^.]{0,40}\bon\b", told, re.I), f"it does not say where they are switched on again:\n{told}"


def test_a_backup_with_its_own_schema_has_its_sources_switched_off_too(machine, sources):
    """From a person's own Postgres, where the tables are not in `public`."""
    sources.hold([True, True], "vb_data")
    new = new_machine_without_install(machine)
    old = archive(new.folder.parent / "own-schema.tar", NEW_FILES, **{**FINE, "database": {**FINE["database"], "schema": "vb_data"}})
    restore_into(new, old)
    sources.assert_off_at_every_start()
    assert sources.on() == [False, False]


def test_sources_stay_off_when_the_restore_is_cut_off_as_the_app_starts(machine, sources):
    """README: when it was cut off while the app started, all data is there and `docker compose up -d` is typed."""
    file, _ = take(machine)
    sources.hold(NINE)
    sources.forget_starts()
    new = new_machine_without_install(machine)
    (machine.home / "kill-at-start").touch()
    done = new.run("restore.py", file)
    assert done.returncode == -9, done.stdout + done.stderr
    new.starts()
    sources.assert_off_at_every_start()
    assert sources.on() == [False] * 9


def test_when_sources_cannot_be_switched_off_the_app_does_not_start(machine, sources):
    file, _ = take(machine)
    sources.hold(NINE)
    sources.forget_starts()
    new = new_machine_without_install(machine)
    (machine.home / "fail-switch-off").touch()
    done = new.run("restore.py", file)
    said = done.stdout + done.stderr
    assert (machine.home / "switch-off-failed").exists(), f"restore.py never tried to switch the sources off:\n{said}"
    assert done.returncode != 0 and "Traceback" not in said, said
    assert not new.starts() and not new.runs(), "the app starts with sources that are still on"
    assert all(s["on"] in (0, None) for s in sources.starts if new.runs()), sources.starts


@pytest.mark.parametrize("held", [[False, False], []], ids=["all-off", "no-sources"])
def test_nothing_is_said_about_switching_on_when_no_source_was_on(machine, sources, held):
    file, _ = take(machine)
    sources.hold(held)
    said = restore_into(new_machine_without_install(machine), file)
    assert not [line for line in said.splitlines() if re.search(r"\bsources?\b", line, re.I) and re.search(r"(switch|turn)", line, re.I)], said


def test_a_database_from_before_there_were_sources_still_restores(machine, sources):
    file, _ = take(machine)
    sources.hold([])
    given = json.loads((machine.home / "pg.json").read_text())
    (machine.home / "pg.json").write_text(json.dumps({**given, "seed": "DROP SCHEMA public CASCADE; CREATE SCHEMA public;"}))
    restore_into(new_machine_without_install(machine), file)


@pytest.mark.parametrize("heading", ["Test your backups", "Switch to the restored install"])
def test_the_readme_says_that_a_restored_install_has_its_sources_off(heading):
    text = section(README.read_text(), heading)
    assert re.search(r"\bsources?\b", text, re.I) and re.search(r"\boff\b|(switch|turn)\w*[^.]{0,40}\bon\b", text, re.I), f"{heading!r} does not say that data sources are switched off"


# 8: the advice about CONNECTORS_DIR


def backup_naming_a_folder(machine: Machine, folder: str, *, more: str = "APP_URL=https://bank.example\n") -> Path:
    with open(machine.folder / ".env", "a") as f:
        f.write(more)
    use(machine, folder)
    put_all(machine.folder / folder, {"meridian_bank.py": MINE})
    return take(machine)[0]


def mounted(of: Machine) -> Path:
    """Where the app looks, with the .env that is there now."""
    return of.folder / (fake_docker.env_file(of.folder / ".env").get("CONNECTORS_DIR") or "selfhost/connectors")


def assert_says_the_folder_works(said: str, folder: Path) -> None:
    about = " ".join(line for line in said.splitlines() if "CONNECTORS_DIR" in line)
    assert about, f"nothing is said about CONNECTORS_DIR:\n{said}"
    assert str(folder) in said or "selfhost/connectors" in said, f"it does not say where the connector files were put:\n{said}"
    assert re.search(r"works|already|need not|not needed|no need|nothing to|leave", about, re.I), f"it does not say that this folder already works: {about}"


@pytest.mark.parametrize("absolute", [False, True], ids=["relative", "absolute"])
def test_following_the_note_about_settings_leaves_the_connectors_where_the_app_looks(machine, absolute):
    old = str(machine.folder.parent / "old-connectors") if absolute else "./my-conn"
    file = backup_naming_a_folder(machine, old)
    if absolute:
        shutil.rmtree(old)  # a new machine does not have it
    new = new_machine_without_install(machine)
    said = restore_into(new, file)
    new.restore("--settings", new.folder / "old-settings", file)
    old_env = fake_docker.env_file(new.folder / "old-settings" / "env")
    asked = [name for sentence in re.split(r"(?<=\.)\s+|\n", said) if "APP_URL" in sentence for name in old_env if re.search(rf"\b{name}\b", sentence)]
    assert "APP_URL" in asked, f"the note does not name the other setting that is missing:\n{said}"
    with open(new.folder / ".env", "a") as f:
        f.writelines(f"{name}={old_env[name]}\n" for name in asked)
    assert (mounted(new) / "meridian_bank.py").is_file(), f"after copying {asked} as the note says, the app looks in {mounted(new)}, which has no connector"
    assert_says_the_folder_works(said, connectors(new))


def test_the_folder_is_explained_when_it_is_the_only_setting_that_is_missing(machine):
    file = backup_naming_a_folder(machine, "./my-conn", more="")
    new = new_machine_without_install(machine)
    said = restore_into(new, file)
    assert_says_the_folder_works(said, connectors(new))


def test_the_readmes_switch_step_4_agrees_about_the_connectors_folder():
    step = re.search(r"(?m)^4\. .*$", section(README.read_text(), "Switch to the restored install"))
    assert step and "CONNECTORS_DIR" in step[0], "step 4 says nothing about CONNECTORS_DIR"


# 9: code in a backup is named


def test_a_restore_names_each_connector_file_and_says_it_is_code(machine):
    put_all(connectors(machine), CUSTOMER)
    file, _ = take(machine)
    new = new_machine_without_install(machine)
    (connectors(new) / "turn_pairs.py").unlink()
    said = restore_into(new, file)
    assert not [n for n in [*CUSTOMER, "turn_pairs.py"] if n not in said], f"not every file that was put in place is named:\n{said}"
    assert re.search(r"\bcode\b", said, re.I) and re.search(r"\brun", said, re.I), f"it does not say that these files run as code:\n{said}"


def test_nothing_is_said_about_code_when_the_backup_has_no_connector(machine):
    (connectors(machine) / "turn_pairs.py").unlink()
    file, _ = take(machine)
    said = restore_into(new_machine_without_install(machine), file)
    assert not re.search(r"\bcode\b", said, re.I), said


def test_the_readme_says_that_connector_files_in_a_backup_are_code():
    text = section(README.read_text(), "Back up and restore")
    warning = [p for p in text.split("\n\n") if re.search(r"restore only", p, re.I)]
    assert any(re.search(r"connector", p, re.I) and re.search(r"\bcode\b", p, re.I) and re.search(r"trust", p, re.I) for p in warning), "no 'restore only a backup you trust' paragraph names the connector files as code"


# 10: the folder the app really uses


@pytest.mark.parametrize("way", ["relative", "absolute", "over-connectors-dir"])
def test_the_backup_takes_the_folder_that_a_compose_override_mounts(machine, way):
    folder = machine.folder.parent / "bank-connectors" if way == "absolute" else machine.folder / "bank-connectors"
    source = str(folder) if way == "absolute" else "./bank-connectors"
    (machine.folder / "compose.override.yaml").write_text(f"services:\n  backend:\n    volumes:\n      - {source}:/app/connectors:ro\n")
    put_all(folder, {"meridian_bank.py": MINE})
    put_all(connectors(machine), {"not_in_use.py": HELPER})
    if way == "over-connectors-dir":
        use(machine, "./from-env")
        put_all(machine.folder / "from-env", {"also_not_in_use.py": ACCENT})
    file, _ = take(machine)
    assert holds(file, MINE), "the file of the mounted folder is not in the backup"
    assert not holds(file, HELPER) and not holds(file, ACCENT), "a folder that is not mounted was backed up"


# 11: nothing is left out in silence


@pytest.mark.parametrize("kind", ["to-a-file", "to-a-folder", "to-nothing"])
def test_each_kind_of_linked_py_entry_gives_status_3_and_is_named(machine, kind):
    outside = machine.folder.parent / "outside"
    put_all(outside, {"private.py": OUTSIDE})
    put_all(connectors(machine), {"meridian_bank.py": MINE})
    (connectors(machine) / "linked_feed.py").symlink_to({"to-a-file": outside / "private.py", "to-a-folder": outside, "to-nothing": outside / "gone"}[kind])
    file, said = take(machine, code=3)
    assert "linked_feed.py" in said and "NOT COMPLETE" in said, said
    assert holds(file, MINE) and not holds(file, OUTSIDE)


def test_a_link_that_is_no_py_entry_is_no_problem(machine):
    (connectors(machine) / "notes.txt").symlink_to(machine.folder.parent / "nowhere")
    take(machine)


@pytest.mark.parametrize("absolute", [False, True], ids=["relative", "absolute"])
def test_a_named_folder_that_is_not_there_gives_status_3_and_is_named(machine, absolute):
    folder = str(machine.folder.parent / "gone-connectors") if absolute else "./gone-connectors"
    use(machine, folder)
    file, said = take(machine, code=3)
    assert "gone-connectors" in said and "NOT COMPLETE" in said, said
    restore_into(new_machine_without_install(machine), file)


# 12: older backups say so


def notes_about_connectors(said: str) -> list[str]:
    return [line for line in said.splitlines() if line.startswith("NOTE") and re.search(r"connector", line, re.I)]


def test_a_backup_from_before_connectors_were_kept_says_they_are_copied_by_hand(machine):
    new = new_machine_without_install(machine)
    said = restore_into(new, archive(new.folder.parent / "old.tar", NEW_FILES, **FINE))
    notes = notes_about_connectors(said)
    assert len(notes) == 1, f"expected one NOTE about the connector files, got {notes}:\n{said}"
    assert re.search(r"\bnot\b", notes[0]) and re.search(r"by hand|yourself|\bcopy\b", notes[0], re.I), notes[0]


def test_a_new_backup_without_a_connector_is_not_taken_for_an_old_one(machine):
    shutil.rmtree(connectors(machine))
    file, _ = take(machine)
    said = restore_into(new_machine_without_install(machine), file)
    assert not notes_about_connectors(said), said


# 13: no half-written connector

# Runs restore.py with a limit on the size of a file, so that writing the connector stops in the middle: from the start, or
# from the moment the file is opened under its own name. `links` off is a disk without hard links.
STOPPED = """import errno, os, resource, runpy, signal, sys
script, backup_file, named, when, links, end = sys.argv[1:]

def limit():
    signal.signal(signal.SIGXFSZ, signal.SIG_DFL if end == "killed" else signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (500_000, resource.getrlimit(resource.RLIMIT_FSIZE)[1]))

def opened(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)) and args[2] & (os.O_WRONLY | os.O_RDWR) and os.path.realpath(os.fsdecode(args[0])) == named:
        limit()

def no_link(*args, **kwargs):
    raise OSError(errno.EPERM, "Operation not permitted")

if links == "no-links":
    os.link = no_link
if when == "as-named":
    sys.addaudithook(opened)
sys.path.insert(0, os.path.dirname(script))
sys.argv = [script, backup_file]
if when == "from-the-start":
    limit()
runpy.run_path(script, run_name="__main__")
"""


@pytest.mark.parametrize("end", ["killed", "disk-full"])
@pytest.mark.parametrize("links", ["links", "no-links"])
@pytest.mark.parametrize("when", ["from-the-start", "as-named"])
def test_a_restore_stopped_while_writing_a_connector_leaves_no_half_file_behind(machine, when, links, end):
    big = b"# rows\n" + b"#" * 900_000 + b"\n"
    put_all(connectors(machine), {"big_lookup.py": big})
    file, _ = take(machine)
    new = new_machine_without_install(machine)
    named = connectors(new) / "big_lookup.py"
    done = subprocess.run([sys.executable, "-S", "-c", STOPPED, str(new.folder / "selfhost" / "scripts" / "restore.py"), str(file), os.path.realpath(named), when, links, end],
                          env=new.env(), cwd=new.folder, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=300)
    said = done.stdout + done.stderr
    if done.returncode:  # as restore.py and the README say: remove what it made, and run it again
        if any(line.strip().endswith(" down -v") for line in said.splitlines()):
            assert new.shell(removal(said)) == 0
        restore_into(new, file)
    else:
        assert "restored" in said, said
    assert named.read_bytes() == big, f"a half-written connector of {named.stat().st_size} bytes was kept as the customer's own"
    assert sorted(p.name for p in connectors(new).glob("*.py")) == ["big_lookup.py", "turn_pairs.py"]


# 14: a restored install sends no alert by itself

SIX_ALERTS = [True, True, False, True, True, True]  # five are on
ALERT_COLUMNS = "id, project_id, name, metric_id, agent_id, window_hours, threshold, min_evaluations, webhook_url, last_status, last_fired_at, last_error, created_at"


def alerts_on(of: Sources) -> list[bool]:
    return [row[0] for row in of.query("SELECT enabled FROM public.alert_rules ORDER BY id")]


def assert_alerts_off_at_every_start(of: Sources) -> None:
    assert of.starts, "no service of the new install was started"
    assert all(s["alerts"] == 0 for s in of.starts), f"a service started while alerts were on: {[s['alerts'] for s in of.starts]}"


@pytest.mark.parametrize("way", ["new-machine", "beside", "own-database"])
def test_every_alert_is_off_before_any_service_starts_and_nothing_else_changes(machine, sources, way):
    file, _ = take(machine)
    sources.hold(NINE, alerts=SIX_ALERTS)
    with psycopg.connect(sources.url) as conn:  # what the backup holds, to compare with
        conn.execute(tables(NINE, "public", SIX_ALERTS))
    before = sources.query(f"SELECT {ALERT_COLUMNS} FROM public.alert_rules ORDER BY id")
    sources.forget_starts()
    new, args = target_of(machine, way, file)
    said = restore_into(new, file, *args)
    assert_alerts_off_at_every_start(sources)
    assert alerts_on(sources) == [False] * 6
    assert sources.query(f"SELECT {ALERT_COLUMNS} FROM public.alert_rules ORDER BY id") == before, "something else about an alert changed"
    note = [line for line in said.splitlines() if line.startswith("NOTE") and re.search(r"\balerts?\b", line, re.I) and re.search(r"\b5\b", line)]
    assert note, f"no NOTE says how many alerts were on:\n{said}"
    told = said[said.index(note[0]):]
    assert re.search(r"\bAlerts\b", told) and re.search(r"(switch|turn)\w*[^.]{0,40}\bon\b", told, re.I), f"it does not say where they are switched on again:\n{told}"


def test_alerts_of_a_backup_with_its_own_schema_are_switched_off_too(machine, sources):
    sources.hold([], "vb_data", alerts=[True, True])
    new = new_machine_without_install(machine)
    old = archive(new.folder.parent / "own-schema.tar", NEW_FILES, **{**FINE, "database": {**FINE["database"], "schema": "vb_data"}})
    restore_into(new, old)
    assert_alerts_off_at_every_start(sources)
    assert alerts_on(sources) == [False, False]


def test_alerts_stay_off_when_the_restore_is_cut_off_as_the_app_starts(machine, sources):
    file, _ = take(machine)
    sources.hold([], alerts=SIX_ALERTS)
    sources.forget_starts()
    new = new_machine_without_install(machine)
    (machine.home / "kill-at-start").touch()
    done = new.run("restore.py", file)
    assert done.returncode == -9, done.stdout + done.stderr
    new.starts()
    assert_alerts_off_at_every_start(sources)
    assert alerts_on(sources) == [False] * 6


def test_when_alerts_cannot_be_switched_off_the_app_does_not_start(machine, sources):
    file, _ = take(machine)
    sources.hold([True], alerts=SIX_ALERTS)
    new = new_machine_without_install(machine)
    (machine.home / "fail-switch-off").write_text("alert_rules")
    done = new.run("restore.py", file)
    said = done.stdout + done.stderr
    assert (machine.home / "switch-off-failed").exists(), f"restore.py never tried to switch the alerts off:\n{said}"
    assert done.returncode != 0 and "Traceback" not in said, said
    assert not new.starts() and not new.runs(), "the app starts with alerts that are still on"


@pytest.mark.parametrize("held", [[False, False], []], ids=["all-off", "no-alerts"])
def test_nothing_is_said_about_switching_alerts_on_when_none_was_on(machine, sources, held):
    file, _ = take(machine)
    sources.hold([], alerts=held)
    said = restore_into(new_machine_without_install(machine), file)
    assert not [line for line in said.splitlines() if re.search(r"\balerts?\b", line, re.I) and re.search(r"(switch|turn)", line, re.I)], said


@pytest.mark.parametrize("held", [[True, True], []], ids=["with-sources", "without-sources"])
def test_a_backup_from_before_there_were_alerts_still_restores(machine, sources, held):
    file, _ = take(machine)
    sources.hold(held)
    given = json.loads((machine.home / "pg.json").read_text())
    (machine.home / "pg.json").write_text(json.dumps({**given, "seed": given["seed"] + "DROP TABLE alert_rules;"}))
    restore_into(new_machine_without_install(machine), file)
    assert sources.on() == [False] * len(held)


@pytest.mark.parametrize("heading", ["Test your backups", "Switch to the restored install"])
def test_the_readme_names_alerts_beside_the_data_sources(heading):
    beside = [line for line in section(README.read_text(), heading).splitlines() if re.search(r"\bsources?\b", line, re.I) and re.search(r"\balerts?\b", line, re.I)]
    assert any(re.search(r"\boff\b|(switch|turn)\w*[^.]{0,40}\bon\b", line, re.I) for line in beside), f"{heading!r}: no line says that data sources and alerts are switched off"


def test_a_pipe_named_like_a_connector_never_stops_the_backup(machine):
    put_all(connectors(machine), {"meridian_bank.py": MINE})
    os.mkfifo(connectors(machine) / "pipe.py")
    file, said = take(machine, code=3)
    assert "pipe.py" in said
    assert holds(file, MINE), "the connector file is not in the backup"
    assert all(m.isfile() for m, _ in members(file)), "the backup holds a pipe, which restore.py refuses"
