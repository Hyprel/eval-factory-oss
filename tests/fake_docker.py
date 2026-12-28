# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Stands in for the `docker` command in test_backup.py: one machine, kept in the folder $FAKE. Volumes are real folders, and the
program for them (FILES in backup.py) really runs. A database is a JSON object; the few statements the scripts use are known.

state.json, by project where it says so: volumes {name: project}, containers {project: folders}, labels {volume: number of the restore}, app {project: runs or not}, dbs
{project: {name: database}}, roles {project: [name]}, own (the client's Postgres) {name: database}, and what a test sets: broken
(the app cannot start), wiped, free, used, strong (the client's user), missing_image, during_dump.
orders: KILL=N:before|after kills the caller at its N-th command, FAIL=TEXT fails the first command that holds TEXT."""
import json
import os
import re
import signal
import sys
import time
from pathlib import Path

HOME, ARGS = Path(os.environ.get("FAKE", "/nonexistent")), sys.argv[1:]  # test_backup.py imports this file too
DOCKER = [ARGS.pop(0), ARGS.pop(0)] if ARGS[:1] and ARGS[0] in ("-H", "--context") else []
STATE = HOME / "state.json"
state = json.loads(STATE.read_text()) if STATE.exists() else {}
IMAGE_VERSIONS = "/app/backend/app/migrations/versions"


FOUND = json.dumps(state)


def save():
    if json.dumps(state) != FOUND:  # two commands run at once: one that changed nothing must not undo what the other did
        (HOME / f"state.{os.getpid()}").write_text(json.dumps(state))
        os.replace(HOME / f"state.{os.getpid()}", STATE)


def fail(text):
    print(text, file=sys.stderr)
    save()
    sys.exit(1)


def env_file(path):
    """Enough of Compose's reading: NAME=value and NAME: value, quotes, the last one counts, # comments."""
    out = {}
    for line in Path(path).read_text().splitlines() if Path(path).exists() else []:
        if m := re.match(r"\s*(?:export\s+)?(\w+)\s*[=:]\s*(.*?)\s*$", line):
            out[m[1]] = m[2][1:-1] if m[2][:1] in "'\"" and m[2] else m[2]
    return out


def project():
    """As Compose decides it: options first, then what is exported, then the .env files."""
    if "--env-file" in ARGS:
        files = [ARGS[ARGS.index("--env-file") + 1]]
    elif os.environ.get("COMPOSE_DISABLE_ENV_FILE"):
        files = []
    else:
        files = os.environ.get("COMPOSE_ENV_FILES", ".env").split(",")
    env = {k: v for file in files for k, v in env_file(file).items()}
    env |= {k: v for k, v in os.environ.items() if k.startswith(("VOICE_", "COMPOSE_PROJECT", "VAULT", "BETTER", "PII", "OPENAI"))}
    return ARGS[ARGS.index("-p") + 1] if "-p" in ARGS else env.get("COMPOSE_PROJECT_NAME") or "voice-bench", env


def config(name, env):
    own = {n: env.get(n, "") for n in ("VAULT_KEY", "VAULT_KEY_FILE", "BETTER_AUTH_SECRET", "BETTER_AUTH_SECRET_FILE", "PIIMASK_TAG_KEY", "PIIMASK_TAG_KEY_FILE", "RECORDINGS_BUCKET", "DATABASE_CA_FILE")}
    own |= {"PII_MASKING": env.get("PII_MASKING") or "true"}
    own |= {"DATABASE_URL": env.get("VOICE_BENCH_DATABASE_URL", ""), "DATABASE_URL_FILE": "", "APP_URL": f"http://localhost:{env.get('VOICE_BENCH_PORT', 8080)}"}
    own = {k: v.replace("$", "$$") for k, v in own.items()}
    repo = env.get("VOICE_BENCH_IMAGE_REPO") or "published"
    services = {n: {"image": f"{repo}/{n}:1", "environment": own, "volumes": []} for n in ("backend", "auth", "web", "sandbox")}
    for n, at, volume in (("backend", "/app/data", "appdata"), ("auth", "/app/data", "authdata")):
        services[n]["volumes"] = [state.get("mounts", {}).get(n) or {"type": "volume", "source": volume, "target": at}]
    services["web"]["ports"] = [{"published": str(env.get("VOICE_BENCH_PORT", 1)), "target": 8080}]
    services["backend"]["volumes"] += [{"type": "bind", "source": str(Path.cwd() / "selfhost" / "secrets"), "target": "/run/voice-bench"},
                                       state.get("mounts", {}).get("connectors") or {"type": "bind", "source": str(Path.cwd() / (env.get("CONNECTORS_DIR") or "selfhost/connectors")), "target": "/app/connectors"}]
    services["postgres"] = {"image": "postgres:18", "environment": {"POSTGRES_USER": "voicebench", "POSTGRES_DB": "voicebench", "POSTGRES_PASSWORD": "x"}, "volumes": [{"type": "volume", "source": "pgdata", "target": "/var/lib/postgresql"}]}
    if mount := state.get("mounts", {}).get("postgres"):
        services["postgres"]["volumes"] = [mount]
    more = state.get("override", {})  # a compose.override.yaml
    services |= more.get("services", {})
    return {"name": name, "services": services, "volumes": {**{v: {"name": f"{name}_{v}"} for v in ("pgdata", "appdata", "authdata")}, **more.get("volumes", {})}, "networks": {"default": {"name": f"{name}_default"}}}


def make_volumes(name):
    for v in ("pgdata", "appdata", "authdata"):
        if f"{name}_{v}" not in state["volumes"]:
            state["volumes"][f"{name}_{v}"] = name
            (HOME / "vol" / f"{name}_{v}").mkdir(parents=True, exist_ok=True)
    folders = state["containers"].setdefault(name, [])
    if os.getcwd() not in folders:
        folders.append(os.getcwd())


def start_postgres(name):
    state["dbs"].setdefault(name, {"postgres": {}, "voicebench": {"revision": "", "calls": {}, "tables": 0}})
    state["roles"].setdefault(name, [])


def in_use(name, env):
    return state["own"].get(env["VOICE_BENCH_DATABASE_URL"].rsplit("/", 1)[1]) if env.get("VOICE_BENCH_DATABASE_URL") else state["dbs"][name].get("voicebench")


def key(env, name):
    file = HOME / "vol" / f"{name}_appdata" / "vault.key"
    return env.get("VAULT_KEY") or (file.read_text() if file.exists() else "")


def start(name, env):
    make_volumes(name)
    start_postgres(name)
    db = in_use(name, env)
    if db and db.get("waiting"):
        state["ran"] = name  # its workers would do what waits in the backup
    if db and any([*db.get("sources", []), *db.get("alert_rules", [])]):
        state["read"] = name  # they would read the customer's systems, or post to their webhooks
    if db is None or env.get("VOICE_BENCH_RESTORE_UNFINISHED") or state.get("broken"):
        state["app"][name] = False
        fail("dependency failed to start: container auth is unhealthy")
    if state.pop("wiped", None):  # Postgres came back with an empty volume
        db.update(revision="")
    if not db["revision"]:  # the first start
        db.update(revision="r1", tables=30, key="", calls={}, accounts=0)
    state["app"][name] = True


def doctor(name, env):
    if not state["app"].get(name):
        fail("service backend is not running")
    checks = [{"check": n, "status": "OK", "found": "", "fix": ""} for n in ("settings", "database", "migrations", "vault key", "sign-in", "storage", "pii masking")]
    checks = [c for c in checks if c["check"] != state.get("unchecked")]
    if in_use(name, env)["key"] and in_use(name, env)["key"] != key(env, name):
        next(c for c in checks if c["check"] == "vault key").update({"status": "FAIL", "found": "1 of 1 stored credentials cannot be read", "fix": "Put the key back"})
    print(json.dumps({"ok": True, "checks": checks}))


def sql(dbs, database, text, roles):
    with open(HOME / "sql", "a") as f:
        f.write(text + "\n")
    if m := re.search(r'ALTER DATABASE "(\w+)" RENAME TO "(\w+)"', text):
        if m[1] not in dbs or m[2] in dbs:
            fail(f"cannot rename {m[1]} to {m[2]}")
        dbs[m[2]] = dbs.pop(m[1])
    elif m := re.search(r'DROP DATABASE "(\w+)";\nCREATE ROLE "(\w+)" LOGIN NOSUPERUSER.*CREATE DATABASE "(\w+)" OWNER "\2"', text, re.S):
        if m[2] in roles or m[3] in dbs or dbs[m[1]]["tables"]:
            fail("it exists")
        del dbs[m[1]]
        roles.append(m[2])
        dbs[m[3]] = {"revision": "", "calls": {}, "tables": 0, "owner": m[2]}
    elif "NOLOGIN;" in text:
        print("one" if state.get("lingers") else "")
    elif "pg_db_role_setting" in text:
        name = re.search(r"datname = '(\w+)'", text)[1]
        print("\n".join(["a setting\tthat was there", *dbs[name].get("left_settings", [])]))
    elif text == "SELECT current_user;":
        print("plain")
    elif "pg_has_role(current_user" in text:
        print("t" if state.get("strong") else "f")
    elif database not in dbs:
        fail(f'database "{database}" does not exist')
    elif "REASSIGN OWNED BY" in text:
        roles.remove(dbs[database].pop("owner"))
    elif "pg_largeobject_metadata" in text:
        print("\n".join(["pg_extension\t16400", *dbs[database].get("strange", [])]))
    elif "json_build_object('oid'" in text:
        db = dbs[database]
        print(json.dumps({"oid": db.get("id", database), "schema": state.get("schema", "public"), "server": state.get("server", 180000), "bytes": 1000, "versioned": bool(db["revision"]), "masks": db.get("masks", True), "tables": db["tables"]}))
    elif "to_regclass('procrastinate_jobs')" in text:
        print("t" if "waiting" in dbs[database] else "f")
    elif "UPDATE procrastinate_jobs" in text:
        if dbs[database].get("owner"):
            fail("the dump was not looked at yet")
        print(dbs[database]["waiting"])
        dbs[database]["waiting"] = 0
    elif m := re.search(r"to_regclass\('(sources|alert_rules)'\)", text):
        print("t" if m[1] in dbs[database] else "f")
    elif m := re.search(r"UPDATE (sources|alert_rules)", text):
        if dbs[database].get("owner"):
            fail("the dump was not looked at yet")
        print(sum(dbs[database][m[1]]))  # one boolean for each: whether it is switched on
        dbs[database][m[1]] = [False] * len(dbs[database][m[1]])
    elif "string_agg(version_num" in text:
        print(dbs[database]["revision"])
    elif "recording_path) FROM call_logs" in text:
        print("\n".join(json.dumps([f"c{n}", path]) for n, path in dbs[database]["calls"].items()))
    elif "to_regclass('raw_payloads')" in text:
        print("t" if "originals" in dbs[database] else "f")
    elif "uri) FROM raw_payloads" in text:
        print("\n".join(json.dumps([f"o{n}", path]) for n, path in dbs[database]["originals"].items()))
    elif 'SELECT count(*) FROM "user"' in text:
        print(dbs[database].get("accounts", 1), len(dbs[database]["calls"]), sep="\n")
    else:
        fail(f"unknown statement: {text}")


def postgres(tool, args, dbs, database, roles):
    if tool == "psql":
        sql(dbs, database, sys.stdin.read(), roles)
    elif tool == "pg_dump":
        sys.stdout.write("PLAIN-DUMP" + json.dumps(dbs[database]))
        sys.stdout.flush()
        for path in state.pop("during_dump", []):  # what people do meanwhile
            Path(path).unlink()
        dbs[database]["calls"].update(state.pop("calls_after_dump", {}))
        for n in state.pop("deleted_after_dump", []):
            del dbs[database]["calls"][n]
        if state.pop("dump_waits", None):
            save()
            (HOME / "dumping").touch()
            signal.pause()
    elif tool == "pg_restore" and state.get("server", 180000) < 170000:
        fail('ERROR: unrecognized configuration parameter "transaction_timeout"')
    elif tool in ("pg_restore", "bash"):
        target = args[args.index("-d") + 1] if "-d" in args else database
        user = args[args.index("-U") + 1] if "-U" in args else ""
        with open(".env", "a") as f:  # somebody edits it meanwhile
            f.write(state.get("edits", ""))
        data = sys.stdin.read()
        if dbs[target].get("owner", user) != user:
            fail("permission denied")
        for _ in range(400 if (state.get("used") or state.get("free_there")) else 0):  # it writes and writes
            if (HOME / "killed").exists():
                break
            time.sleep(0.05)
        if state.get("used") or state.get("free_there"):
            fail("server closed the connection unexpectedly")
        if not data.startswith("PLAIN-DUMP"):
            fail("input file does not appear to be a valid archive")
        dbs[target] = {**({"owner": user} if user else {}), **json.loads(data[len("PLAIN-DUMP"):])}


def in_container():
    """docker run"""
    import subprocess  # here and `shutil` below: most calls need neither, and each call is a process

    tool = ARGS[ARGS.index("--entrypoint") + 1]
    before = ARGS[:ARGS.index("--entrypoint")]
    mounts = dict((v.split(":")[1], v.split(":")[0]) for a, v in zip(before, before[1:]) if a == "-v")
    if tool != "python":
        postgres(tool, ARGS, state["own"], os.environ["PGDATABASE"], [])
        return
    program, args = ARGS[ARGS.index("-c") + 1], ARGS[ARGS.index("-c") + 2:]
    if "read_database" in program:
        print(json.dumps({"host": "db", "dbname": os.environ["DATABASE_URL"].rsplit("/", 1)[1], "password": "from-the-url"}))
        return
    for at, volume in mounts.items():
        folder = volume if volume.startswith("/") else str(HOME / "vol" / volume)
        if not volume.startswith("/") and volume not in state["volumes"]:
            fail(f"a volume nobody made: {volume}")
        args = [folder + a[len(at):] if a == at or a.startswith(at + "/") else a for a in args]
    args = [str(HOME / "versions") if a == IMAGE_VERSIONS else a for a in args]
    done = subprocess.run([sys.executable, "-I", "-S", "-c", program, *args], stdout=subprocess.PIPE if args[0] == "info" else None)
    if args[0] == "info":
        found = json.loads(done.stdout)
        names = {folder: at for at, folder in ((at, v if v.startswith("/") else str(HOME / "vol" / v)) for at, v in mounts.items())}
        found["fingerprints"] = {next((at + p[len(f):] for f, at in names.items() if p.startswith(f)), p): v for p, v in found["fingerprints"].items()}
        found["free"] = state.get("free") or found["free"]
        print(json.dumps(found))
    if done.returncode:
        save()
        sys.exit(done.returncode)


def compose():
    if "reader" in ARGS:
        env = {**env_file(ARGS[ARGS.index("--env-file") + 1]), "COMPOSE_PROJECT_NAME": "reader"}
        wanted = json.loads(Path(ARGS[ARGS.index("-f") + 1]).read_text())["services"]["reader"]["environment"]
        found = {n: env.get(n, "").replace("$", "$$") for n in wanted}
        print(json.dumps({"services": {"reader": {"environment": found} if found else {}}}))
        return
    name, env = project()
    if "config" in ARGS:
        print(json.dumps(config(name, env)))
    elif "create" in ARGS:
        make_volumes(name)
        state["containers"][name] += state.pop("intruder", [])
    elif "stop" in ARGS:
        state["app"][name] = False
    elif "kill" in ARGS:
        (HOME / "killed").touch()
    elif "down" in ARGS:
        volumes = [v for v, owner in state["volumes"].items() if owner == name] if "-v" in ARGS else []
        for v in volumes:
            import shutil

            del state["volumes"][v]
            shutil.rmtree(HOME / "vol" / v)
            state["labels"].pop(v, None)
        if volumes:
            state["dbs"].pop(name, None)
            state["roles"].pop(name, None)
        state["containers"].pop(name, None)
        state["app"].pop(name, None)
    elif "up" in ARGS and ARGS[-1] == "postgres":
        make_volumes(name)
        start_postgres(name)
    elif "up" in ARGS:
        start(name, env)
    elif "exec" in ARGS and "doctor" in ARGS:
        doctor(name, env)
    elif "exec" in ARGS and "du -sk" in ARGS[-1]:
        print(state.get("used", 50_000), state.get("free_there", 900_000_000), sep="\n")
    elif "exec" in ARGS:
        rest = ARGS[ARGS.index("postgres") + 1:]
        postgres(rest[0], rest, state["dbs"][name], rest[rest.index("-d") + 1], state["roles"][name])
    elif "pull" in ARGS:
        fail("no route to the registry")
    else:
        fail(f"unknown: {ARGS}")


def main():
    log = HOME / "log"
    text = " ".join(a if len(a) < 300 else "PROGRAM" for a in ARGS)
    if ARGS[:1] != ["context"]:
        with open(HOME / "calls", "a") as f:  # what each call meant, for the test with strange shells
            f.write(json.dumps({"docker": DOCKER, "project": project()[0] if ARGS[0] == "compose" else "", "text": text, "env": sorted(os.environ)}) + "\n")
    if "du -sk" in text:  # asked every second beside the others: not one of the steps
        return compose()
    with open(log, "a") as f:
        f.write(text + "\n")
    number = len(log.read_text().splitlines()) - 1
    orders = json.loads((HOME / "orders").read_text()) if (HOME / "orders").exists() else {}
    at, _, when = orders.get("KILL", "").partition(":")
    if at and int(at) == number and when == "before":
        os.kill(os.getppid(), signal.SIGKILL)
        return
    if orders.get("FAIL") and orders["FAIL"] in text and not (HOME / "failed").exists():
        (HOME / "failed").touch()
        fail("made to fail")
    if ARGS[0] == "compose":
        compose()
    elif ARGS[0] == "run":
        in_container()
    elif ARGS[0] == "version":
        pass
    elif ARGS[:2] == ["context", "show"]:
        print("default" if os.environ.get("DOCKER_HOST") else os.environ.get("DOCKER_CONTEXT") or "here")
    elif ARGS[:2] == ["volume", "ls"]:
        labels = "\t" in ARGS[ARGS.index("--format") + 1]
        print("\n".join(v + (f"\t{state['labels'].get(v, '')}" if labels else "") for v, owner in state["volumes"].items() if "--filter" not in ARGS or ARGS[-1] == f"label=com.docker.compose.project={owner}"))
    elif ARGS[:2] == ["volume", "create"]:
        labels = dict(a.split("=", 1) for flag, a in zip(ARGS, ARGS[1:]) if flag == "--label")
        if ARGS[-1] == state.get("rival"):  # another restore was a moment faster
            labels["com.hyprel.voice-bench.restore"] = "of-another"
        if ARGS[-1] not in state["volumes"]:
            state["volumes"][ARGS[-1]] = labels["com.docker.compose.project"]
            state["labels"][ARGS[-1]] = labels["com.hyprel.voice-bench.restore"]
            (HOME / "vol" / ARGS[-1]).mkdir(parents=True, exist_ok=True)
    elif ARGS[:2] == ["volume", "inspect"]:
        print(state["labels"].get(ARGS[-1], ""))
    elif ARGS[:2] == ["volume", "rm"]:
        import shutil

        for v in ARGS[2:]:
            del state["volumes"][v], state["labels"][v]
            shutil.rmtree(HOME / "vol" / v)
    elif ARGS[:2] == ["image", "ls"]:
        print("" if state.get("missing_image") else "sha256:1")
    elif ARGS[:2] == ["network", "ls"]:
        print("")
    elif ARGS[0] == "ps":
        print("\n".join(f"{name}-backend-{n}\t{folder}" for name, folders in state["containers"].items() for n, folder in enumerate(folders, 1) if ARGS[-1] == f"label=com.docker.compose.project={name}"))
    else:
        fail(f"unknown: {ARGS}")
    if json.dumps(state) != FOUND or re.search(" PROGRAM write", text):
        with open(HOME / "changes", "a") as f:  # the commands that changed something, for test_backup.py to stop at
            f.write(f"{number}\n")
    save()
    sys.stdout.flush()
    if at and int(at) == number:
        os.kill(os.getppid(), signal.SIGKILL)


def new_machine(home: Path, folder: Path) -> None:
    """An install in `folder` with an account's data: one saved AI key, two recordings, an original message."""
    app, auth = home / "vol" / "voice-bench_appdata", home / "vol" / "voice-bench_authdata"
    (app / "recordings").mkdir(parents=True)
    (app / "raw" / "p1" / "vapi").mkdir(parents=True)
    auth.mkdir()
    (home / "vol" / "voice-bench_pgdata").mkdir()
    (home / "versions").mkdir()
    (home / "versions" / "a.py").write_text('revision = "r1"\n')
    (app / "vault.key").write_text("old-key")
    (app / "piimask.key").write_text("old-tag-key")
    (auth / "auth.secret").write_text("old-secret")
    calls = {}
    for n in ("1", "2"):
        calls[n] = f"/app/data/recordings/call-{n}-old.wav"
        (app / "recordings" / f"call-{n}-old.wav").write_text(f"old sound {n}")
    (app / "raw" / "p1" / "vapi" / "old.gz").write_text("old original 1")
    db = {"revision": "r1", "tables": 30, "key": "old-key", "calls": calls, "originals": {"1": "/app/data/raw/p1/vapi/old.gz"}, "whose": "old"}
    (home / "state.json").write_text(json.dumps({
        "volumes": {f"voice-bench_{v}": "voice-bench" for v in ("pgdata", "appdata", "authdata")}, "containers": {"voice-bench": [str(folder)]}, "app": {"voice-bench": True},
        "dbs": {"voice-bench": {"postgres": {}, "voicebench": db}}, "own": {}, "labels": {}, "roles": {"voice-bench": []}}))


def copy_machine(home: Path, to: Path) -> Path:
    import shutil

    shutil.copytree(home, to)
    (to / "log").write_text("")
    (to / "changes").unlink(missing_ok=True)
    return to


if __name__ == "__main__":
    main()
