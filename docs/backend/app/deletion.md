# Deleting conversations

`services/deletion.py` is the one deleter, `services/retention.py` does what happens by the clock, `routers/retention.py` holds
the setting. Contract §8.5 and §8.6.

## One conversation

`DELETE /api/v1/calls/{id}` (admins and Admin keys):

1. **One Postgres transaction** locks the conversation, writes its marks, removes its rows and the copies below, marks its saved
   originals as deleted, writes down where its recording is (below) and queues `purge_conversation` and `erase_deleted`. A rollback takes all of it back.
2. **ClickHouse hides** its rows before the request answers. When ClickHouse is down the answer is still 200, and the job does it.
3. **`purge_conversation`** (up to 10 tries): hides once more, removes its recording, any other file named `call-<id>-…`, and saved
   originals, and takes out of issues what a running loop may have written back. Then `files_removed_at` is set.
4. **`erase_deleted`**, ten minutes later or with one that already waits, rewrites the months without the hidden rows (`APPLY DELETED MASK`), one statement per table and
   month for every deletion that waits. Then `purged_at` is set. ClickHouse drops the old files 10 to 15 minutes after that.

**Where the recording is** stays on record until the file is gone, as a row of `raw_payloads` with `source = 'recording'` and `status = 'deleted'`:
its `uri` is the address, its `refs` the conversation's number. The name of the file is not enough: `/calls/add` stores audio before the
conversation has a number, as `call-0-…`. The request, `purge_conversation`, `purge_left` and the nightly `prune` of saved originals all work on these rows,
and a row goes only after its file, so `files_removed_at` waits for it. When an admin uploads the conversation again its marks go, and the row stays.
`purge_conversation` then removes the old files by these rows and by the conversation's old number, also when the marks go while it runs.
A file that a living conversation names, or that a payload waits to be stored with ([raw_payloads.md](raw_payloads.md)), is not removed. A recording that is
replaced or discarded is let go in the same way.

The nightly `retention` job finishes what has no job any more (tries used up, a killed worker, a restored backup, whose queue is
emptied). Files that cannot be removed are tried every night and hold up the erase for one day at most; `files_removed_at` then stays empty.

| Copy | What happens |
| --- | --- |
| What it was judged against (`context_snapshots`) | Removed when no other conversation points at it ([knowledge.md](knowledge.md)) |
| Labels | Archived; text, values and comment blanked. Verdict and reviewer stay |
| Issues: evidence, root cause | This conversation's entries go; the summary too when it says what the entry said. An issue left citing no other conversation loses its title |
| Checks written from an expert's note | Archived, and every text of every version blanked, the name included. Other conversations keep the result, which no longer counts |
| Rules learned from notes | Switched off and blanked when no other note backs them |
| Test calls written from it | Brief, script, variables and log blanked. One that still waits is failed instead of placed |
| Topics on the Insights page | Its entry goes, and examples and keywords no other conversation has |

**What stays, for a time:** the Logs page and traces of our own AI work across several conversations (`LOG_RETENTION_DAYS`), backups and
disk snapshots until they expire. Restoring a backup brings back what was deleted after it was made.

**Two conversations becoming one** (PII masking changed a session or trace id): the recording of the one that goes moves to the one that
stays. When both have one, the one that stays keeps its own, except that a person's upload wins over a platform's copy; the other is written
down and removed like a replaced one.

**What stays:** the audio a person attached to a trace's own conversation whose spans a later export then moved to another one, ids unchanged by masking (nothing names it any more); prompts drafted by the loop and their test runs (`agent_versions`); words of a labelled conversation that "Improve" put into a metric's
prompt and a person saved; a rule that other notes back too; the name of a check in lists of results, while another check has the same name; a metric
somebody duplicated from an expert's check; test calls and replays that were made from the conversation, which are conversations of their own;
recordings in a bucket or on a machine this server is not set up for; in a pull run's list of refused items, the id of a conversation that was refused in part while it existed.

**Slow with very many topics:** the request itself cleans the examples and keywords of the Insights page. With 50,000 entries and 240 keywords nobody uses any
more that took 3.6 s. It belongs in the job; not done yet.

**One saved original can hold several conversations** (a trace export). It goes when one of them is deleted. The others stay as
they are, but cannot be read again from it.

**A trace that moves.** A trace without a session id gets a conversation of its own; when the id arrives, its spans move and the empty conversation is
removed (reason `merged`). What was said lives on: no mark, no job, and labels, rules, checks and test calls stay as they are. They do not
move along yet: the label keeps its text but belongs to no conversation, so deleting the real conversation later does not blank it.
A re-parse that replaced ids does move them (`deletion.hand_over`), with the notes, results and issue links. Results of every
run move, each in its run, and the conversation left counts them on its own channel; it takes the other's context snapshot when
it has none.

## It stays deleted

`deleted_conversations` holds a mark per platform that sent the conversation and per trace, with a SHA-256 of the id. Webhooks, syncs, pulls,
traces and re-parses are refused by it. A trace that another conversation shares is not marked. Only an admin who uploads the
conversation again (`POST /calls/add`) brings it back, under a new number.

The hash has no key: whoever can read the database can test a guess, such as a phone number used as an id. A key was left out because marks
have to work with masking switched off, and changing or losing the key would let every deleted conversation come back. **So external ids must not be phone
numbers while masking is off.** With masking on, a phone number or an e-mail address is replaced by a tag made with a secret key before it is hashed.

**Work in flight.** Whoever reads a conversation, is busy (a model is asked, a call is on the phone) and saves something about it then, asks
`evidence.still_there(db, ids)` in the transaction that saves, before its first write, and leaves out what is gone. It holds the conversations' rows
(`FOR KEY SHARE`), so a deletion waits and finds what was saved. **A new writer of this kind has to do the same.**

- Locks come in the deletion's order: metrics, issues, conversations. Never `await` between `still_there` and the commit.
- Issues: `evidence._write_rows` looks once more whenever a list of evidence is saved. Traces of our own work about a deleted conversation are not stored.
- A deletion looks for checks made from notes before it locks the conversation and once more after. When one appeared it begins again.
- A test call that is on the phone goes on, and is stored as a conversation of its own, with its brief in the metadata. The log of the test call stays blank.

Results cannot arrive late: whoever writes one holds the conversation's row (`FOR KEY SHARE`), which a deletion waits for. A
restatement checks afterwards and removes what a deletion crossed.

A folder or bucket prefix for recordings belongs to one database: files are found by the conversation's number.

## Conversations that go by themselves

Off by default. `PATCH /api/v1/projects/{id}/retention`, signed-in admins only:

```json
{"retention_days": 90, "retention_includes_labelled": false, "confirm_delete": 1234}
```

- A conversation goes in the first nightly run (02:00 UTC) more than `retention_days` after its first start (`started_at`; a corrected start does
  not count). `null` keeps everything.
- One with an active label or an expert's note is kept (`SPARED` in `services/retention.py`), unless `retention_includes_labelled` is on (in
  `projects.settings`). Then the verdict and the reviewer of a label stay, without text, and the check made from a note is archived, also one that a person has rewritten.
- When the new values would delete conversations that are there now, the answer is 409 with their number, until `confirm_delete` names at least as many,
  and at most twice as many and 100. `GET` on the same path, with `?days=` and `?includes_labelled=`, shows the numbers first and changes nothing: what goes,
  what is spared for a label or a note, and how many checks would be archived.
- A label, a note or a change of the setting counts up to the moment a conversation is locked. A change of the setting waits for the batch that runs, and
  then nothing more goes. It waits at most 5 s and then answers 503; a count that takes longer than 20 s is stopped, as on other pages.
- Conversations and results that are still being copied to ClickHouse go like all others, and nothing of them comes back. A label that the previous
  release gave last, which is only in `feedback` until then, spares its conversation too.
- **An old conversation that is uploaded after the limit was set goes the next night.** Nothing says so at the upload.

## The nightly run

`purge_left`, `purge_deleted` and `erase_hidden` finish the day before; `delete_expired` (500 at a time; one that is being worked on, or whose issue
or check is, waits for the next run) and `sweep_superseded` hide more, which `erase_deleted` takes ten minutes later, or the next night's run. Each commits as it goes, so a
killed run is simply run again. Each works five minutes at most; when conversations are left the run queues itself again, behind the other jobs of the slow lane.

A month that cannot be erased does not hold up the others; the job then ends as failed and is tried again.

`sweep_superseded` hides versions that `call_logs.content_version` does not point to and rows of conversations that do not exist, both older than an hour. When the two
databases do not belong together it removes nothing, and the log says so: when Postgres is empty, lacks more than half of the conversations (and more than
20), or never gave out the highest number ClickHouse has. Deletions on record are not counted. A conversation whose visible version is missing keeps every version.

## After a restore

`restore.py` makes a new install with an empty ClickHouse, so nothing of the old one can get in the way. Who restores an older Postgres backup **beside a ClickHouse
that stays** has to set the numbers ahead before the app starts. Otherwise a new conversation gets the number of one that is only in ClickHouse, and shows its results:

```sql
-- ClickHouse: the highest number
SELECT max(n) FROM (SELECT max(conversation_id) AS n FROM conversations UNION ALL SELECT max(conversation_id) FROM conversation_steps UNION ALL SELECT max(conversation_id) FROM eval_scores);
-- Postgres
SELECT setval('call_logs_id_seq', greatest(<that number>, (SELECT last_value FROM call_logs_id_seq)));
```

The nightly sweep then removes from ClickHouse the conversations that the backup does not have.
