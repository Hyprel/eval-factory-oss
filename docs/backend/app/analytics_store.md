# Conversations and results in ClickHouse

This page is what an operator or a developer needs day to day.

- Postgres holds what changes; ClickHouse holds what was said and scored (`conversations`, `conversation_steps`, `eval_scores`).
- A conversation is one per project, source and external id: two platforms sending one id are two conversations. OpenTelemetry attaches to one only when there is no doubt.
- `call_logs.content_version` says which version of the steps readers see; 0 means not copied yet. Steps are written first, and the Postgres commit then points at them. ClickHouse down: intake answers 503 with `Retry-After: 5` and stores nothing.
- Only `analytics_store.py` imports `clickhouse_connect`. `call_logs.transcript`, the `scores` table, `issues.evidence` and OTLP span rows are used only in `services/`, `models.py` and `migrations/` (tests/contract).
- `services/ingest.py` is the one writer of a conversation, `services/deletion.py` the one deleter ([deletion.md](deletion.md)).

- Every row of `eval_scores` says which run made it (`run_kind`, `run_id`) and in which role the metric was then. Live and
  re-score rows count and have `run_scope_id = 0`; calibration, draft and replay rows live beside them, scoped to their run, and no
  page, alert or outcome reads them. Every read asks for `run_scope_id = 0`. A re-score gives each conversation to a
  `score_conversation` job under that conversation's lock.
- `channel` is `chat` or `voice`, by `conversations.channel_of`: the column, or a text value in the metadata. Pages show `chat` as `text`.
  The column is settled as a conversation is stored (`conversations.settle_channel`): one whose metadata names no channel
  takes its agent's, the first time it has an agent, whether that is in the first delivery, a later one, or a link by hand.
  A later change of the agent's channel moves no stored conversation. The upgrade corrects older rows the same way, in
  ClickHouse only while `eval_scores` is still the old table.

## Which pages read what

- Online evals and the Overview tiles (`/monitor`): Postgres counts conversations by day, agent, verdict and metadata, ClickHouse counts results. Both are asked at the same time. A conversation counts on the day of its first start (`started_at`); a corrected start is only shown.
- `/scores/slice`: ClickHouse only.
- `/traces`: customers' traces from ClickHouse, the platform's own from Postgres (`services/traces.py`). The error text of a failed step and the total tokens a sender gave have no column in ClickHouse and still come from the `spans` table.
- Conversations that are not copied yet, or whose older results are not, are not counted (`services/copied.py`); `backfill_pending` says how many there are, and "Score the others" waits.
- Conversations and Metrics pages: the list and its filters by Postgres, texts and results from ClickHouse. A conversation shows each metric's newest result up to its live version.
- ClickHouse down or too slow: these pages answer 503, never zeros. At most 8 such requests wait at once (`analytics_store.page`), so the rest of the app keeps answering. Of their counting queries 2 run at a time (`COUNTS_AT_ONCE`): with 300,000 conversations three large ones use up ClickHouse's 2 GB. Jobs of the workers are not counted in this. Postgres stops a statement of such a page after 20 s (`db.page_queries`).

## Settings

`CLICKHOUSE_URL` or `CLICKHOUSE_URL_FILE` (required), `CLICKHOUSE_TIMEOUT_S` (default 10). The app does not start without ClickHouse.

## Commands

- `python -m app.migrate`: Postgres migrations, then the ClickHouse tables. An `eval_scores` from before run kinds is moved to the new one inside ClickHouse (`INSERT ... SELECT` per range of the sorting key, about 1 GiB of rows each, then `EXCHANGE TABLES`), waiting after each for the merges of the new table (15 minutes at most); it may be stopped at any point, the next start finishes it. It needs free disk for a second copy of the table.
- `python -m app.backfill_analytics [--project N] [--batch 500]`: copies conversations and results stored before ClickHouse, which the job `copy_results` does by itself. Both write in batches of up to 100 conversations, 8 MB of text and 20,000 steps, one insert per table (`analytics_store.together`). A conversation that raised three times is given up: the copy finishes, `remaining` and the pages still count it, and the command lists it and tries it again. Safe to stop and run again.
- `python -m app.doctor`: the `clickhouse` check.

## Upgrading an install

1. Back up Postgres.
2. Start ClickHouse (it is part of the Compose files).
3. Run `python -m app.migrate` (the backend does it when it starts). It also decides which version of each metric the older results count as; the start of the app decides it once more for what the previous release edited in between.
4. Nothing to run: the slow worker copies the older conversations and results, a project at a time and a minute per job.
