# Contributing

Thanks for helping. For a bug, open an issue with what you did, what you expected and what happened. Include the output of `docker compose logs backend` around that time, without keys or real conversations. Security problems go through [SECURITY.md](SECURITY.md) instead.

## How changes land

This repository is published from the maintainers' own copy, one commit per release. A pull request that is accepted is applied there and arrives here with the next release, so it is closed rather than merged. For anything larger than a small fix, open an issue first.

## Running the tests

You need [uv](https://docs.astral.sh/uv/), [pnpm](https://pnpm.io), Node 22 and a Postgres you can reach. The tests drop and recreate the database `TEST_DATABASE_URL` names, which must end in `_test`. The tests of the database settings start two Postgres servers of their own, so they also need `initdb` (part of a Postgres server install) and `openssl` on this machine; without `initdb` they are skipped.

```sh
uv sync
export TEST_DATABASE_URL=postgresql+psycopg://voicebench:voicebench@127.0.0.1:5432/voicebench_test
uv run pytest -q
uv run ruff check .

pnpm -C frontend install && pnpm -C frontend build
pnpm -C auth install && pnpm -C auth test
```

`test_a_crowd_of_signed_in_requests_does_not_freeze_the_app` opens many connections at once and can fail on a Mac; it passes on Linux.

Changing the database schema: [docs/backend/app/db.md](docs/backend/app/db.md). Adding an API route: [docs/backend/app/declared.md](docs/backend/app/declared.md).

By contributing you agree that your work is released under the [MIT licence](LICENSE).
