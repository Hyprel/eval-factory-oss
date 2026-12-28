# Writing a pull connector (`backend/hyprel_ingest/`)

A connector is one Python file that reads your database or warehouse and yields conversations. Eval Factory does the rest:
the window, validation, PII masking, dedupe, scoring and the run history (docs/backend/app/pull.md).

Sources are set up under Settings → Ingestion (feature `sources`). The `hyprel-connector` launcher is not in this build yet.

## Write one

Copy `selfhost/connectors/turn_pairs.py` (a Postgres table with one row per user message and bot reply) into your
connectors folder (`CONNECTORS_PATH`, default `/app/connectors`). Every `*.py` whose name does not start with `_` is
loaded.

On a self-hosted install that folder is `selfhost/connectors/` (or `CONNECTORS_DIR` in `.env`), which `selfhost/compose.yaml`
mounts read-only in `backend`, `worker-slow` and `worker-long`. Files are read when those start: after adding or changing
one, run `docker compose restart backend worker-slow worker-long`.
The `sources` feature is on by default on a self-hosted install. A `.env` that names its own `FEATURES` list adds `sources` to it
(docs/self-hosting/configuration.md, "Your own connectors").

| Part | Rule |
| --- | --- |
| `name` | `^[a-z][a-z0-9_]{0,29}$`, used once, not a built-in source (`api`, `vapi`, `otel`, ...). It becomes the conversations' source |
| `display_name` | optional, what a person picks: one line, at most 60 characters. Blank, or nothing but spaces and invisible characters: made from `name` (`patient_bigquery` is "Patient bigquery") |
| `Config` | a pydantic model with `extra="forbid"`; it holds no secret |
| `secret_names` | keys the source's `connector` credential must hold |
| `secret_labels` | optional, `{secret name: label}` for the form, each one line of at most 60 characters. A secret without one is labelled like a blank `display_name`. A key that is not in `secret_names` is an error |
| `sample_rows` | made-up rows for at least one conversation |
| `fetch(self, config, secrets, cursor, cutoff)` | every conversation whose last event is after `cursor.last_cutoff` and up to `cutoff`, with all its turns. Ends in `yield from self.build(...)` |
| `build(self, rows, config)` | pure: rows in, `Conversation` or `OtlpTraces` out |

A `display_name` or label that is not text, has more than one line or is too long lists the connector with an `error` that
names the attribute, as a bad `name` does, and stops no other. Connectors that set neither keep working. The listing
(`GET /api/v1/connectors`) also says `custom`: false for what we ship (`turn_pairs`, `genesys_cloud`), true for every other, a copy of it under
another name included. Sources keep pointing at `name`; changing a `display_name` changes nothing stored.

`fetch` yields raw text. It does no masking, dedupe, retry or storage, writes no file and logs no row or secret. Set
`external_id`, `started_at` and `ended_at` on each conversation, and `environment` when you know it.

## Helpers

- `parse_timestamp(value, tz="UTC")`: aware UTC from a `datetime`, ISO text or Unix seconds; `tz` only for a time with no offset.
- `group_rows(rows, key)`: rows ordered by `key`, grouped; `ValueError` if a key comes back after another.
- `window_params(cursor, cutoff)`: `{"last_cutoff", "cutoff"}` for the query.
- `turns_from_pairs(rows, started_at=..., columns=PairColumns(...))`:

| Row | Turns |
| --- | --- |
| user text and bot text | `user`, `assistant` |
| bot text `A\n\nB` | `assistant` A, `assistant` B |
| empty bot text | `user` only |
| user text is `(bot-initiated)` | no user turn |
| a bot part starts with `(live agent)` | it and the later parts of the row are `human_agent` |
| user text is exactly `(live agent)` | no user turn; every part is `human_agent` |

## What is refused

`validate()` is the gate of `check`, Dry Run and real runs. A rejection names the field and the rule, never the value.

| Broken rule | Reason code |
| --- | --- |
| wrong type, unknown field, no turn (unless there are no steps and a `recording_url`: the server transcribes it), empty turn text, a time without a zone, `ended_at` before `started_at`, negative or over-a-year `start_ms`/`end_ms`, a NUL character, `NaN` or `Infinity` | `invalid_conversation` |
| unknown role | `unknown_role` |
| empty external id | `missing_external_id` |
| `ended_at` missing, or outside `(last_cutoff, cutoff]` | `outside_window` |
| over 5 MB as JSON | `too_large` |

## Check it on your laptop

From `backend/`:

```bash
python -m hyprel_ingest.cli check ../selfhost/connectors/turn_pairs.py [--rows rows.json] [--config config.json]
```

It prints `Checking <display_name> (<name>)` to stderr, loads the file, checks its signature, runs `build` twice on the sample rows with no network or database, and puts the
result through the gate. An `IntakeReport` goes to stdout. Exit 0: nothing refused. 1: something refused, or the two runs
differ. 2: the file or a signature is wrong.
