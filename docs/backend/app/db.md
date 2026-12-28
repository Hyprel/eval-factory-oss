# Database (Postgres)

A walkthrough of `backend/app/db.py`, `models.py`, `insights_models.py`, `migrate.py` and `seed.py`. The database is Postgres 18
in podman; there is no other.

## 1. Where it is

- `DATABASE_URL`, or `DATABASE_URL_FILE`, a file that holds it. With neither: `DEFAULT_DATABASE_URL`, which the self-host
  compose file sets to its bundled Postgres (with the password beside it in `DEFAULT_DATABASE_PASSWORD`, as it is), else `voicebench` on 127.0.0.1:5432, the container `scripts/postgres.sh` starts.
- The self-host bundle calls the two `VOICE_BENCH_DATABASE_URL` and `..._FILE`, because Compose prefers a `DATABASE_URL` exported
  in the shell over `.env`; `DATABASE_URL_SETTING` tells the services which name to use in messages.
- `database_url.py` reads them, with `DATABASE_CA_FILE` and `sslmode`, and `auth/database-url.js` does the same for the
  sign-in service. libpq and node-postgres give `sslmode` different meanings (to node-postgres `require` is `verify-full`),
  so neither driver interprets it: change both files together. `tests/fixtures/database_settings.json` holds the cases both
  are tested with, on real servers (`tests/fixtures/postgres_servers.sh`). The table is in `database_url.py`.
- `database_check.py` (and `auth/database-check.js`) asks at start whether the app can run there: reachable, right password,
  TLS as asked, Postgres 15 or newer, UTF8, not read-only, may create tables. If not, one line and exit: when `app.main` is
  imported with `ENV=production` or `selfhost`, and in `python -m app.migrate`.
- `vault_check.py`, at the end of `init_db`, logs `WRONG VAULT KEY` when stored credentials cannot be decrypted.
- The auth server (`auth/server.js`) uses the same database for Better Auth's tables.
- Tests use `TEST_DATABASE_URL` (default database `voicebench_test`), dropped and recreated at the start of every
  run; a name that does not end in `_test` is refused.

## 2. Engine and connections (`db.py`)

`engine = create_engine(url, connect_args=tls, pool_pre_ping=True, max_overflow=40, hide_parameters=True)`, one per process: up to 45
connections, one for each of the 40 request threads and a few to spare. Saving provider payloads has its own engine, up to 10 more (`raw_payloads.py`). Production's Postgres allows 100.
`hide_parameters` stops SQLAlchemy adding a failed statement's values (a webhook token, a key) to its error message, which
lands in the trace of the request and in the log. Postgres's own message can still quote part of a row.

Each new connection is set to UTC and to one schema, the first on the user's search path that exists. Tables of another
application in a shared database, further along that path, are therefore never taken for ours.

## 3. Sessions: two ways in

| Helper | Used by | Commit |
| --- | --- | --- |
| `get_db()` | request handlers (`Depends(get_db)`) | the handler calls `db.commit()` itself |
| `session_scope()` | background `asyncio` tasks: scoring, transcription, simulations, harvester, Insights | commits on exit, rolls back on error |

`SessionLocal` uses `expire_on_commit=False` (rows stay readable after commit) and `autoflush=False`.

Background tasks open a short session, read what they need, close it, do the slow work (LLM call,
download), then open another session to write. No session is held across an `await` on the network.

## 4. Schema and migrations (`migrate.py`, `migrations/`, `seed.init_db`)

`init_db()` runs at every start, in this order:

1. `migrate()` (`backend/app/migrate.py`) brings the database up to date with Alembic. A database that has none of the
   tables is built; one that is already complete is left exactly as it is (the first revision, the baseline,
   only creates what is missing and runs no DDL on an up-to-date database). The step is one transaction under a
   Postgres advisory lock and a `lock_timeout` of 5 s: two starts at once cannot race, a failure changes nothing, and
   it gives up rather than queue every request behind a lock. With nothing to do it costs one read of `alembic_version`.
   `python -m app.migrate` (run from `backend/`) is this step alone; production runs it that way before it replaces the
   running containers.
2. Backfills `spans.agent_id` from the span's conversation where they differ.
3. Upgrades stored metrics (`starter_upgrade.py`): a "deepeval" metric becomes an LLM judge; "No Made-Up Information" and
   "Follows Its Instructions" whose judge definition (type, eval type, pass rule, trigger, prompt) is still as shipped now read
   the knowledge base, as a new version "Restore" undoes. A copy that was edited, or had it on before, is left alone.
4. Creates the "Default project" on first run, seeds starter metrics, imports provider keys from `.env` into
   the vault, and adds agents named in `.env`.

`scripts/demo_snapshot.py` and `scripts/insights_backfill.py` call `migrate()` too.

## 5. Tables

Every row carries `project_id`; `deps.owned()` checks it on each fetch by id. Columns, keys and indexes are in
`backend/app/models.py` and `insights_models.py`, with the JSON shapes next to each column. A column with a fixed set of values is an enum in `backend/app/enums.py`
(section 10).

```
projects
├─ org_id → auth server organization  (members, roles, sessions live there)
├─ api_keys
├─ credentials                        secret_enc = Fernet(secret)
├─ raw_payloads                       status, refs; the body is a file (section 6); agent_id has no foreign key
├─ agents
│   ├─ agent_versions                 CASCADE
│   ├─ issues                         CASCADE
│   ├─ sim_runs                       CASCADE
│   ├─ memories                       CASCADE
│   └─ agent_metric_off               CASCADE
├─ metrics ── metric_versions         CASCADE
├─ alert_rules                        CASCADE on metric / agent
├─ call_logs                          agent_id SET NULL on agent delete
│   ├─ scores                         CASCADE (metric_id SET NULL)
│   ├─ human_labels                   SET NULL (CASCADE on metric); one active label per person, metric version and conversation
│   ├─ feedback                       CASCADE; copy of the newest active label, for the pages that still read it
│   ├─ issue_conversations            CASCADE on conversation and issue; the evidence of issues, written with `issues.evidence`
│   ├─ spans                          CASCADE
│   ├─ sme_notes                      CASCADE
│   └─ insight_items                  CASCADE
├─ insight_facets ── insight_maps     CASCADE
└─ harvester_runs
```

Column types worth knowing:

- `JSON` columns (transcript, metadata, evidence, settings ...) are plain `json`. Filters cast them to text
  (`cast(column, String)`, `column[key].as_string()`); a JSON true/false reads back as `true`/`false`.
- Three expression indexes find a webhook's owner from the token in its address: `ix_agents_bolna_webhook_token` on
  `provider_config ->> 'webhook_token'` where `provider = 'bolna'`, and `ix_credentials_elevenlabs_webhook_token` and
  `ix_credentials_sarvam_webhook_token` on `meta ->> 'token'` where `provider` is `'elevenlabs_webhook'` or
  `'sarvam_webhook'`. They are not unique. Postgres uses one only when the query repeats the expression and the provider
  as literals, so the routes build theirs from `models.BOLNA_HOOK_TOKEN` and `IS_BOLNA`, or `CREDENTIAL_HOOK_TOKEN` and
  `IS_ELEVENLABS_HOOK` / `IS_SARVAM_HOOK`, never from `column["key"].as_string()`, which binds the key as a parameter.
  `json`, unlike `jsonb`, can hold a `\u0000` escape or half of an emoji, which `->>` then
  cannot read, so saving a Bolna agent whose `provider_config` has one is refused (`platform_ids.index_error`).
- `LargeBinary` (`bytea`) holds Insights vectors (float32) and map arrays (numpy `.npz`).
- Times are `timestamptz` and come back with their zone; the code makes every time with `models.utcnow()`.
- `String(n)` lengths are enforced.

## 6. Data beside the database

| File | Linked from |
| --- | --- |
| `gs://<RECORDINGS_BUCKET>/<prefix>/p<project>/call-<id>-<uuid8>.<ext>`, or `data/recordings/call-<id>-<uuid8>.<ext>` without a bucket | `call_logs.recording_path` |
| `gs://<RECORDINGS_BUCKET>/<RAW_PAYLOADS_PREFIX>/p<project>/<source>/<name>.gz`, or `data/raw/p<project>/<source>/<name>.gz` without a bucket | `raw_payloads.uri` |
| `data/vault.key`, or `VAULT_KEY` when set | decrypts `credentials.secret_enc` |
| `data/models/` | Insights embedding model cache |

A recording is not part of any transaction. A new one is written before its row is committed and a replaced one
deleted after; `DELETE /calls/{id}` commits the row's deletion, then removes the recording (see
`recording_store.py`).
A saved payload's object is written after its row and removed before its row, which is marked deleted or has grown old
first (see [raw_payloads.md](raw_payloads.md)).

## 7. Size today (2026-12-10)

Largest tables: `scores` 32 713 rows (8.7 MB of the 16 MB database), `insight_items` 1 097, `call_logs` 1 050, plus
46 MB of recordings. About 31 scores per call, so `scores` grows ~30x faster than calls.

## 8. Limits

- **Migrations only add.** A release must run on the database a newer one migrated (a rollback), so a column is
  dropped, renamed or changed in type only in two steps, across two releases (below).
- **Backups**: `scripts/demo_snapshot.py load --replace` writes the replaced rows to `data/backups/*.json.gz`;
  for a full copy use `pg_dump` (`scripts/postgres.sh psql` for a shell).

## 9. Changing the schema

Change `models.py`, then write the revision that makes the same change to a database that already has data:

```bash
cd backend && uv run python -m app.migrate        # your development database must be at the current head first
cd .. && uv run alembic revision --autogenerate -m "add projects.region"
```

That writes `backend/app/migrations/versions/<date>_<id>_add_projects_region.py`. Read it before committing: it is
what production will run. The revision's `upgrade()` is plain Alembic (`op.add_column`, `op.create_index`, ...); there
is no `downgrade()`, because a rollback of the code does not roll back the database.

`tests/test_migrations.py` fails when:

- the models and the migrations disagree (a table, column, index, type, nullability or server default that no revision
  makes): you changed `models.py` and did not write the revision. An expression index is compared by its name, its
  expression and whether it is unique; its `WHERE` clause is not compared;
- there are two heads (two branches each added a revision: set the later one's `down_revision` to the other's id. A
  development database where the later one already ran must then be rebuilt: the start stops and says so, because the
  other one can no longer run there. When both already ran in databases worth keeping, join them instead: a revision with both
  as `down_revision`, as `5b8e3d7f1a26` does);
- a revision drops, renames or retypes anything, sets NOT NULL, drops NOT NULL or a default, adds a NOT NULL column that
  has no database default, adds a constraint (check, unique, foreign key) or a unique index to a table that already existed,
  or updates or deletes rows, and does not say why that is safe. A check or unique constraint only on new nullable columns is
  fine: the previous release leaves them NULL. The previous release is still running while this one migrates, and again after a
  rollback, so it must keep working on the new schema. A revision that really is safe (the column has been unused for
  a whole release) sets a module-level `SAFE_WITH_PREVIOUS_RELEASE = "why"`. Tables the same revision creates are
  exempt. Everything but the changed rows is found by comparing the database before and after the revision, so it does
  not matter how the revision wrote it. Not found, so look for them in review: a trigger, row level security, a changed
  default value, and an index on a long text column (Postgres refuses a row whose indexed value is over about 2,700 bytes).

CI also fails when a pull request edits, renames or deletes a revision that is on `main`: a database that already ran it
never runs it again.

The rule is add first, remove later. To rename a column: release 1 adds the new column and the code writes both and
reads the new one; release 2 drops the old one (with `SAFE_WITH_PREVIOUS_RELEASE`). A new NOT NULL column needs a
server default (`op.add_column(..., server_default=...)`), or the previous release cannot insert rows.

The baseline, `20261221_ababfabf3a95_baseline.py`, is frozen: it holds its own copy of every table as it was when
migrations began, so editing `models.py` never changes it. Do not edit it.

**One development database, several branches.** Your local Postgres keeps the revision it was last migrated to. A
branch with a new revision moves it forward; switching back to a branch without that revision logs "the database is at
revision X, which this release does not know" and runs on it as it is, which works because releases only add. If that
other branch lacks the revision *and* has one of its own that never ran, that one cannot run: the start stops and names it
(the table `migrations_run` lists every revision that ran on the database). The same stops a release after a revert that took a migration file with it, so revert the code and keep the
file. The Better Auth tables (`user`, `session`, `account`, `verification`, `organization`, `member`, `invitation`, `twoFactor`)
belong to the auth server; migrations and the check ignore them.

## 10. A column with a fixed set of values (`enums.py`)

A conversation's status, an issue's state, a score's result: a value that comes from a list we own is a `StrEnum` in
`backend/app/enums.py`, the column is `EnumString(TheEnum, length)`, and the database holds a `CHECK` constraint named
`ck_<table>_<column>` with the same members. A member is a `str`: `IssueStatus.OPEN == "open"`, and JSON, f-strings, sorting and
dict keys see `open`, so nothing that reads a status changes.

What each layer does with a value:

- **Writing** a value outside the set raises before the statement is sent (`'opne' is not a valid IssueStatus`). If it got
  to the database anyway (raw SQL), the `CHECK` refuses it.
- **Reading** a value outside the set never raises. It comes back as plain text and a warning is logged once. This is on
  purpose: after a rollback, the previous release meets rows the newer one wrote.
- **Filtering** with a value outside the set (`?status=anything`) matches nothing, as before.

A set that customers, providers or models can extend is not an enum: span kinds from a customer's traces, provider
names, model names, languages. Those stay `String`, and `NOT_AN_ENUM` in `enums.py` says which column is that and why.

**Adding a value** (say `IssueStatus.PARKED`):

1. Add the member to the enum.
2. Write a revision (section 9) that drops the column's `ck_` constraint and adds it again with the new list. Copy the
   list into the revision; it is frozen, so a later edit of the enum never changes it. The revision sets
   `SAFE_WITH_PREVIOUS_RELEASE` (a wider set refuses nothing the previous release writes).
3. Ship the frontend first, or in the same release: it must show a value it has never seen. The frontend types for these
   columns end in `| string` for this reason; keep them.

The new value can go out in one release, with no second step: after a rollback the previous release shows it as plain
text and can save it again. Removing a value is the two-step change of section 9.

`tests/test_enums.py` fails when:

- a `String` column is neither an `EnumString` nor listed in `NOT_AN_ENUM`;
- a `CHECK` in a migrated database differs from its enum's members (Alembic does not compare `CHECK`s), which is what
  you see after adding a member without the revision;
- code compares, assigns or passes a raw string for an enum column (`issue.status == "open"`): it names the member to use;
- a library or starter metric names a type, eval type or trigger that is not declared.

basedpyright (`reportUnnecessaryComparison`, `reportUnnecessaryContains`) catches the rest where it knows the type: a
typo in `issue.status == "opne"`, and a plain `str` given to an enum-typed attribute or parameter. Neither check follows a
value through a variable or a dict (`row["status"] == "ok"`), through raw SQL, or into JSON. For a write the `CHECK` still
catches it. For a comparison nothing does: write the member there, so a typo is an `AttributeError`.

The revision that adds the constraints counts the rows outside each set first. If there are any it stops, changes
nothing, and names the table, column, value and number of rows; the running release keeps serving. Fix those rows, then
migrate again.
