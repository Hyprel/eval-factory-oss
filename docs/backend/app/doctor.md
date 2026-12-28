# The install check (`doctor.py`)

One command says whether an install is healthy and what to do about each problem. It works when the app cannot start, and is
safe beside a running one.

```sh
docker compose exec backend doctor                  # while it runs
docker compose run --rm backend doctor              # when the backend cannot start
docker compose run --rm --no-deps backend doctor    # when the database, sign-in or sandbox cannot start either
```

`doctor` is a command of the backend image. From source: `cd backend && uv run python -m app.doctor`.

| Option | |
| --- | --- |
| `--llm` | Also sends every configured model key one minimal request, as the Test button under Settings does. It costs a fraction of a cent |
| `--json` | `{"ok": true, "checks": [{"check", "status", "found", "fix"}]}` instead of lines |

Exit status: 0 good (warnings allowed), 1 at least one FAIL, 2 wrong usage. A run takes a few seconds, and under a minute when
everything hangs: each check has its own time limit, and one that fails does not stop the others.

## The checks

| Check | FAIL | WARN |
| --- | --- | --- |
| `settings` | A setting the app would refuse at start, or a restore that did not finish. All of them at once, one line each | |
| `database` | Not reachable, login or certificate refused, older than Postgres 15, not UTF8, read-only, may not create tables | The connection to your own database is not encrypted, or a pooler's connection behind it is not |
| `migrations` | This release cannot run on the schema | Some are pending (the next start runs them), or a newer release changed the schema |
| `clickhouse` | No http(s) address, not reachable, older than 26.3, one of its three tables missing, or a change that keeps failing | |
| `clock` | | More than 5 seconds from the database's |
| `workers` | No worker runs for the `fast` or the `slow` lane | A job has waited longer than 15 minutes |
| `vault key` | Not valid, or it cannot read stored credentials, or it is missing while credentials are stored | Not compared, because the database cannot be used |
| `pii masking` | It cannot mask (a broken `PIIMASK_CONFIG`, a missing or unreadable tag key), or leaves a made-up contact readable | Masking is off |
| `sign-in` | The sign-in service does not answer | |
| `app address` | `APP_URL` is refused, or the sign-in service was started with another one | Plain HTTP from other machines |
| `storage` | Cannot write, read, read a part of, or delete one small test object; under 100 MB free on a local disk | Under 2 GB free |
| `sandbox` | Not reachable, wrong token, gives a wrong result, or code inside it reached something it tried | `SANDBOX_URL` is not set on a hosted server (then no code metric runs), busy, accepts any token, or the network test proves nothing because no other service answers |
| `outbound` | The company proxy does not answer | |
| `llm key` | A model address is public and `http://`. With `--llm`: the provider refuses a key | No key is configured |

It checks what the backend can see. Settings that only the sign-in service reads (`SETUP_CODE`, `BETTER_AUTH_SECRET`, Google and
Microsoft) are checked by that service at its start: `docker compose logs auth`.

What some answers do not say:

- `outbound` connects to the proxy but does not try its password or an outside address. `--llm` does both.
- `sandbox` cannot test the network around the sandbox service: a rule there opens no socket (its seccomp filter), so `doctor` says
  the network was not tested. To test it, try a connection from a process of the container itself, which must fail
  (`docker compose exec sandbox python -c 'import socket; socket.create_connection(("1.1.1.1", 443), 3)'`). Where code can open a
  socket, the local process of a developer machine, it names what the code tried, and claims nothing more: TCP connections to the sign-in service, the database and the
  company proxy (those that answer the backend), one public IPv4 and one IPv6 address and the cloud metadata server; looking up
  `example.com`; and the same question to `8.8.8.8` over UDP. Other addresses, ports and protocols are not tried. Nor is the backend: it
  shares a network with the sandbox by design.
- `database` looks at its own connection. Behind a pooler it also says whether the connection that reaches Postgres is encrypted. It
  notices a pooler by its process number or by a difference in encryption, so one that passes both on goes unnoticed.
- `app address` does not open the address: from inside a container `localhost` is another machine.

## What it changes

Nothing, except one object named `voice-bench-doctor-<random>.txt` in the recordings store. It is always removed, also when the check is stopped or
runs out of time. If the store refuses to delete it, the answer names it. A bucket that keeps versions keeps a deleted version of it.

- Its database sessions are read only, so Postgres itself refuses a write. It runs no migration.
- It makes no vault key, no PII tag key, no data folder and no certificate bundle where a start would.
- It imports the app's modules but never `app.main`, so no background work starts.

## No secrets in the output

Every line passes through `Secrets.clean`, whichever library wrote the message: the values of settings and environment variables named
like a secret, passwords in addresses, and the stored keys it opened are replaced by `***`. Of an unexpected error only its type is
shown. Hosts, buckets and folders are shown.

## For developers

- Each check calls the code the app uses (`database_check.problem`, `migrate.state`, `vault_check.look`, `recording_store.check_startup`,
  `eval/sandbox.py`, `routers.auth.try_key`), so doctor and the app cannot disagree. Add a check the same way.
- `config.py` ends the process on a wrong setting. `doctor` sets `startup.report` before importing it, and config then collects the
  problems there. What a module cannot be imported with is replaced in memory first (`_make_importable`).
- `tests/test_doctor.py` runs it against real local servers. The sandbox there is a stand-in; `tests/test_sandbox_escape.py` runs the
  same network test in the real service.
