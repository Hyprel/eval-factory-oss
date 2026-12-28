# Saved provider payloads (`raw_payloads.py`, `connectors/`, `unread_fields.py`, `reparse.py`)

A payload our parser reads wrongly, or cannot read, is never lost: each route saves the original (PII masked, secrets removed) before it
parses it, keeps it 30 days, and `reparse` parses it again after a parser fix. Storage knows no platform: everything that is
specific to one is a plugin in `connectors/registry.py`.

## Saving

```python
async with raw_payloads.keep(project_id, source, "bolna_execution", raw_body, agent_id=agent.id, db=db) as original:
    ...                      # parse original.body (masked), never raw_body, and store
    original.stored()        # or original.not_stored("why"); neither: not_stored with no note
```

`format` is a plain string, an open set (no CHECK): the key of a plugin in `PLUGINS`, or any name for a platform with none.
A format with no plugin is saved, redacted, pruned and deleted with its conversation (the route gives its ids with
`original.add_ref`); only the unread-field check and re-parse need a plugin. `keep` writes a `raw_payloads` row (`received`), then the gzip body, in a thread with its own short session, so the route's
session and transaction are untouched. On exit it writes the outcome: `stored`, `not_stored` (read correctly, nothing to
keep), or `failed` with the exception's text (the exception goes on unchanged). Any failure to save leaves the answer of the
route exactly as it was. A new intake path must open `keep` or take the `original` of one that did
(`tests/test_raw_payloads_unit.py` checks every caller of `calls.ingest`, `elevenlabs_import.store_synced` and `otel._store`).

On the intake API (`observe`, the Vapi webhook, traces) also pass `by=p`: `sent_with` then records whether an Ingest key or an
admin sent it, and a re-parse stores it with that right only. A payload refused with 409 (an Ingest key, a conversation that is not
its kind) therefore stays refused. No route returns a saved payload, to any key or person: only `app.reparse` reads them.

| Route | Format | Source | Kept |
| --- | --- | --- | --- |
| Bolna, ElevenLabs, Sarvam webhooks | `bolna_execution`, `elevenlabs_event`, `sarvam_event` | bolna, elevenlabs, sarvam | every delivery past the token, signature and size checks, even a body that is not JSON; not ElevenLabs `post_call_audio` |
| Vapi webhook | `vapi_report` | vapi | end-of-call reports only |
| `/observability/v1/observe` | `observe` | what `ingest` gets | the parsed body as JSON |
| Sync | `vapi_call`, `elevenlabs_conversation`, `bolna_execution`, `koreai_session`, `sarvam_interaction` | the agent's provider | each finished call not stored yet, with or without a transcript |
| `/v1/traces` | `otlp_traces_json`, `otlp_traces_protobuf` | otel | the decompressed body |

The same bytes again (same project, source and format) reuse the row. `refs` holds the ids it is about (the conversation's
external id, or the trace ids), from the plugin's `refs` and any `add_ref`; the row is found by them when the conversation is deleted.
Sync saves each platform object first, then parses it and stores the conversation inside `keep`: a parse error is
recorded as `failed` on that row and the request answers 424 with its text; the objects before it stay stored.

## Redaction

Before the first write, `redact(body, format)` replaces strings with `[removed]` (numbers, booleans and null stay). The rules are
the same for every format:

- under a key that, lower case and without punctuation, ends in `authorization`, `apikey`, `password`, `passwd`, `secret`,
  `cookie`, `privatekey`, `accesskey`, `credentials`, `signature` or `token`, or that starts with `secret_` or `secret-`: every string inside it;
- under a key ending in `headers`, or a key containing `.request.header.` or `.response.header.`: every string inside; a
  `{"key": ..., "value": ...}` or `{"name": ..., "value": ...}` pair with such a key loses the strings of its value;
- in any string: `Bearer <16+ characters>`, `sk-` or `sk_` plus 16+ key characters, `/hooks/<provider>/<token>`, `?api_key=<key>`, and
  `"secret key": "value"` pairs in JSON held as text (tool arguments).

Signed recording links stay: a re-parse needs them. Text that is not JSON gets the text rules only. A format whose plugin has a
protobuf `message` class is decoded with it and walked by reflection (a message with a string `key` and a `value` is a key and
its value, as above), then written back. Bytes that are not UTF-8 and have no decoder are not saved (`uri` "").

## Where it lives

`<RAW_PAYLOADS_PREFIX>/p<project>/<source>/<name>.gz` in the `RECORDINGS_BUCKET` (Google Cloud Storage or S3), or under `data/raw/` without a bucket. The
row is written before the object, so a crash leaves a row that points at nothing, never an object nobody knows. The name is
made from the row (id and `sha256`), so an upload that timed out here but finished in the bucket is still deleted with its row. A bucket write
has a 5 s timeout and no retry; after a failure no upload is tried for 30 s (rows are still written, with `uri` ""). A body
that cannot be saved is a `log.error` and one row in the project's system log (written here when the request is not tied to a
project, as webhooks are not).

Saving has its own 10 threads and connections (5 + 5), and the outcome its own 4 threads. Every route hands `keep` its session as `db`, so the route's connection
goes back to the main pool while it waits. A payload that waited 5 s for a thread is not uploaded (alerted as above), so a slow
bucket cannot build up a queue.

## Fields the parser does not read

`unread_fields.warn` parses a copy of the payload whose dicts and lists record which keys are read. A key nobody read, whose
value does not reach the parser's output, is a new field: one `log.warning` per format names the paths
(`transcript[].interrupted`, list items as `[]`), never values, once per process per path. A value stored whole counts as read.
There is no list to maintain, and a failure in this check is logged and changes nothing. It runs the plugin's `inspect`;
a format whose plugin returns None is not checked.

## Deleting and pruning

`DELETE /calls/{id}` marks as `deleted`, in the same transaction, each of its platforms' originals whose `refs` hold its external id, and those of its traces; after the commit their objects and rows are removed, by the request and again by the `purge_conversation` job ([deletion.md](deletion.md)). The nightly `retention` job runs
`raw_payloads.prune(RAW_PAYLOAD_DAYS)`: rows older than that and every `deleted` row, each only after its object is gone, so a
failed delete is tried again the next day. A row whose object this machine cannot reach (an address in another bucket,
another machine's path) stays. Deleting a demo project removes its bodies too (`bodies`, `discard`), best effort. The bucket keeps a deleted object 7 more days (its soft delete), out of the app's reach.

## Re-parse

```
cd backend && uv run python -m app.reparse [--source NAME] [--project 3] [--status failed] [--since 2026-12-20] [--score] [--apply]
```

Oldest first, default statuses `failed`, `received`, `not_stored`, `stored`. Without `--apply` it writes nothing and prints what
it would do. A payload that fails again is marked `failed`, counted, and the rest go on. Nothing is scored and no model is
called without `--score`; with it, changed conversations are scored and awaited, and a conversation whose platform gives no turn times is timed again from its audio first (a paid call). A recording is never fetched.
A format with no plugin is counted `unavailable` and its row is left as it is.

A payload that could not be stored because ClickHouse does not answer, or because the conversation is being written, is counted
`failed` but left `received`, for the worker's replay, however long ago it arrived. The replay scores what it then stores only if
that run had `--score`. A payload that was already `received` is left as it is, so a delivery still waiting is scored as usual.

With `PII_MASKING` on, the stored fields of a conversation are masked together before the payload is merged over them, and a
`[removed]` from the payload stays `[removed]`: it is not restored from an earlier row, which may be unmasked. A conversation
stored under an unmasked id is found by the payload's `refs` and takes the masked id. If it is also stored under its masked
id, the unmasked copy is masked in place and takes an id of its own.

Masking also replaces a span or trace id that looks typed around a number. The re-parse of a trace export then removes what is
stored under the ids that export had before (`spans`, ClickHouse and `refs`; other exports' spans of the trace stay), and a
conversation filed under such a trace id follows it. The old rows leave ClickHouse before the commit: when it does not answer,
nothing is stored. When the trace is in two conversations, one stays, the session's if there is one, and the notes, results,
labels and issue links of the other move to it (the later of two results or labels wins). Nothing is stored of a conversation
a person deleted under the old id.

Masking can also replace a session id (a phone number as `session.id`). A live export (which compares `original.sent`, the
body as given, for ids alone), a scheduled pull of traces and a re-parse of a payload saved unmasked then file the trace conversation of the old id under
the new one, or move its notes, results, labels and issue links to the one already there. Platforms' conversations stay, and an
Ingest key's export does this only to conversations it may send again. A session deleted under its old id stays deleted
unless there is a living conversation the trace would join under the id it would be filed under, a platform's too. A
re-parse that loses to a live merge tries once more. A delivery that cannot get a lock in time (503) stays
`received` for the worker. A payload saved with masking already on no longer
names the old id: when it is stored late, what moves a trace hands over, but a new trace of the session starts a
conversation of its own until an export brings the old id again.

A stored conversation never gets worse: the agent it has now stays; with `PII_MASKING` off a `[removed]` value never replaces a real one; when the
words are the same the times and latency measured from audio stay (the conversation has `metadata.timings`) (when they changed `metadata.timings` is dropped so
it can be timed again); a payload is skipped when a newer one of the same conversation is stored. A deleted conversation is not
brought back. A reader that stores itself (traces) goes through the code the route uses, so a span is replaced by the saved one.

## Adding a platform

1. In the route, open `async with raw_payloads.keep(project_id, "<source>", "<format>", body)` before parsing, and call
   `original.add_ref(<external id>)`. This alone saves, redacts, deletes and prunes its payloads.
2. For live intake and re-parse, add one `ConnectorPlugin` (`connectors/base.py`) and list it in
   `connectors/registry.PLUGINS`: `name` (the format), `source`, `declares`, `refs` (where the ids are) and `parse`, which is
   pure: no database, network, clock, environment variable or web app. Optionally `inspect` (the unread-field check), `message`
   for a protobuf body, and `enriches_existing` for one that only adds to conversations other sources wrote. What needs the
   database stays in `registry.py`. Nothing in `raw_payloads.py`, `unread_fields.py`, `reparse.py` or the migration names a
   platform (`tests/test_raw_payloads_unit.py` checks).

## Refused and unstored payloads

A payload `parse` or `ingest_canonical` refuses (unknown speaker, no external id, an invalid conversation, steps that cannot
be merged) is kept `failed`, with the note `<reason_code>: <field path and rule>`, never conversation text. `/calls/add` and
`observe` answer 422 with the `Rejection`; the Bolna, ElevenLabs and Sarvam webhooks answer 200 `stored: false`.

**Audio sent with a payload.** From the moment the file is stored until a conversation names it, the payload's note ends with `[audio: <address>]`. When a
server stops in between, or a backup is made in between, the replay (or a re-parse) gives the conversation that audio. A bucket that does not answer makes
it wait for the next replay. A payload that ends as `failed` or `not_stored` keeps the address, and the audio goes together with the payload. When the
same payload comes again with its own audio, the earlier file goes in the first nightly run an hour or more later.

A row with `source = 'recording'` is no payload: it says that a recording has to be removed ([deletion.md](deletion.md)).

When the analytics store is down an intake route answers 503 with `Retry-After: 5` and the row stays `received`.
`services.ingest.replay_unstored(db)` parses rows still `received` after 5 minutes again, and marks `failed` those that arrived
24 hours ago; one a re-parse put back (the note says when), 24 hours after that, however old it is. The scoring of each
conversation it stores is queued in the same commit, unless a re-parse without `--score` put the payload back. Where the format
gives no turn times, that job takes them from the audio first (a paid call, given up after 60 s).
