# Pull runs (`services/pull.py`)

A source (`sources` row) is a connector, its settings, a credential and a cursor. Writing a connector:
docs/backend/hyprel_ingest.md.

## The connector's process

`fetch` runs in `python -m hyprel_ingest.cli pull`, a process and a session of its own, with the environment Dry Run's has (no
key, no database address of ours). The request, secrets included, is one line on its stdin; what `fetch` yields comes back one
line at a time, so a slow store slows the connector and nothing unmasked touches a disk. The worker keeps the lock, the gate,
masking, storing, the cursor and the `source_runs` row.

The small environment is not a wall. A connector runs as the same user as the worker, so it can read the worker's keys and
database addresses from `/proc/<pid>/environ`. Run only connectors you trust as much as the app itself.

- The last line says how the reading ended. A process that ends without it failed, whatever its exit code.
- What a connector prints or writes to file descriptor 1 goes nowhere, and so does its stderr and its own logging: they may
  quote rows. To debug a connector, run it with `hyprel-connector check`, or call `fetch` yourself.
- At the job's limit (60 minutes), or as soon as the worker gets SIGTERM, the whole process group is killed. So it is when
  the connector's process ends by itself: nothing it started stays behind.
- When the worker is gone, a forked watcher beside the connector sees its stdin end and kills the group. It is a process of
  its own, so it does that also while the connector holds Python's lock.
- A process that leaves the group, with a session of its own, is not killed. The pull does not wait for it: the reading ends
  with the connector's process.
- Only the process the worker started can send: what a copy made with `os.fork()` yields is dropped.
- Loading the folder and checking `config` still happen in the worker: a connector that hangs when its file is imported is
  not killed by this.

`source_runs.error`, besides an exception's class and line: `Stopped: the connector did not finish within 60 minutes`,
`Interrupted: the worker was stopped before the connector finished`, `The connector process ran out of memory` (a SIGKILL
that was not ours), or `The connector process ended with code <n>`.

## A run (`pull_source`)

A source polls every 120 minutes with a quiet window of 20. Its `last_cutoff` is 08:40. The 11:00 run takes
`cutoff = 10:40` and the conversations whose last event is in `(08:40, 10:40]`, each with all its turns. One whose last
event is 10:47 waits for the next run.

1. Each conversation goes through the gate, then `raw_payloads.keep` (format `canonical`, which masks it), the
   `canonical` parser and `ingest_canonical(via="pull")`. `OtlpTraces` go the way `POST /v1/traces` goes.
2. Conversations are read from the connector 50 at a time (fewer when less is left of the run's limit), then stored and
   committed, without the cursor. The last batch waits for the last transaction.
3. The last transaction holds the last batch, the `source_runs` row and the new `last_cutoff` in `cursor`. It locks the
   source and fails if another run moved `last_cutoff`.

### The limit of one run

`cursor` also holds `max_conversations_per_run` (1 to 2000; 500 when not set). It is not in `config`, which goes to the
connector. Writing one key keeps the other: the run and `PATCH /sources/{id}` both lock the row and merge. A new limit
applies from the next run.

Only new conversations (`accepted`) count (a trace session stored before is not new, whatever its trace ids now);
updated, skipped and rejected ones do not, so updates may come on top of the
limit. Were updates counted, a source whose conversations change on every read, or a trace source with scoring off (its
re-read conversations come back as `updated`), would spend the limit on the same ones every run. With 1,200 new conversations and a limit of 500,
the first run stores 500, stops the connector and is `done` with a warning saying so (beside any others), and `last_cutoff` stays: a connector gives
no order. The second run reads the window again, skips those 500 and stores 500 more; the third stores the last 200 and
moves `last_cutoff`. A run is capped only when the connector has one more item after the limit. One `OtlpTraces` item may
hold several conversations and is stored whole, so it can go over the limit. A dry run has no such limit.

- Any failure writes a `failed` row and leaves the cursor, so the window is read again; what is already stored is
  `skipped`. A killed process leaves no row. The job then raises `PullFailed`, which carries only that class and line, so
  it is tried again (3 times) without the failure's message reaching a log.
- A run that stores nothing and refuses something (other than `deleted`) is `failed`.
- `source_runs.error` is the exception's class and the connector's file and line, never its message.
- One run of a source at a time (a Postgres advisory lock); a second one returns at once.
- `pull_source` is a job of the `long` lane.
- A scheduled run does nothing for a disabled source, or within `poll_interval_minutes` of a `done` run.
  `poll_sources` queues a `pull_source` job for each enabled source with no run started in that time.
- Pulled conversations are scored on the `slow` queue, so live ones are not held up.
- `pull_source` runs its own event loop; do not call it on an event loop's thread.

## Dry Run (`dry_run_source`)

`fetch` for the next window in a subprocess (`python -m hyprel_ingest.cli dry-run`): secrets on stdin, at most 50
conversations and 60 s. The web process lists connectors and checks a config the same way (`list`, `config`), so it
never imports connector code. The subprocess gets only `PATH`, `HOME`, locale, time zone, certificate, temp, proxy and
Python path variables. It answers with the report
and up to 5 conversations, masked. It writes nothing.
