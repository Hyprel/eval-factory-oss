# Eval Factory OSS

Eval Factory is a quality bench for voice AI agents. It collects your agents' conversations (uploaded or sent over an API), scores every conversation against metrics you choose or write, and shows where agents fail. This repository runs the whole thing on your own machine or server with Docker Compose.

## Requirements

- Docker with the Compose plugin (`docker compose`, not the old `docker-compose`). Tested with Docker 29 and Compose 5.8.
- 8 GB of memory, and 10 GB of disk for the images. All containers together used up to 2 GB with 300 conversations at once. ClickHouse, the three workers and the sandbox may take 6.5 GB together before Docker stops them.
- An API key for one LLM provider (OpenAI, Anthropic, OpenRouter, Groq or any OpenAI-compatible endpoint). The judge that scores conversations uses it.

## Install

```sh
git clone <this repository> voice-bench && cd voice-bench
cp .env.example .env        # then set one LLM key in .env, for example OPENAI_API_KEY=...
docker compose up -d
```

> **Before the first release:** the ready-made images are published with version 0.1.0. Until then this command has nothing to fetch, so [build from source](#build-from-source) instead.

This fetches ready-made images for Intel and ARM; nothing is built. When `docker compose ps` shows every service as healthy, open http://localhost:8080.

### Build from source

To build the images from this repository instead, for example after changing the code, put this in `.env`:

```sh
COMPOSE_FILE=compose.yaml:selfhost/compose.build.yaml
```

then build the four images and start:

```sh
docker compose build backend auth web sandbox
docker compose up -d
```

This needs Docker's `buildx` plugin (`docker buildx version`); Docker Desktop includes it. The first build takes a few minutes. Name the four images as above: several services share one image, and building all of them at once can fail with "already exists". Run both commands again after every change and every upgrade.

### Versions and a registry of your own

`compose.yaml` names the version it belongs to, so the files and the images always match. Two settings in `.env` change where the images come from:

| Setting | Default |
|---|---|
| `VOICE_BENCH_IMAGE_REPO` | `ghcr.io/hyprel/eval-factory-oss`. The images are `<repo>/backend`, `auth`, `web` and `sandbox` |
| `VOICE_BENCH_VERSION` | The version in `compose.yaml`. Leave it, unless your registry uses other tags |

To use a private registry, copy the four images there under the same names and tags and set `VOICE_BENCH_IMAGE_REPO=registry.corp.example/voice-bench`. Postgres comes from Docker Hub; `VOICE_BENCH_POSTGRES_IMAGE=registry.corp.example/postgres:18` takes it from yours, and `VOICE_BENCH_CLICKHOUSE_IMAGE` does the same for ClickHouse.

### Install without internet

Each release on GitHub has one archive per architecture with all images, Postgres included, and the files you need: `voice-bench-<version>-linux-amd64.tar` (or `-arm64`).

**1. Make sure the archive is ours, before you unpack it.** Do this on a machine with internet and the [GitHub CLI](https://cli.github.com) (signed in with `gh auth login`):

```sh
gh attestation verify voice-bench-<version>-linux-amd64.tar --repo Hyprel/eval-factory-oss \
  --signer-workflow Hyprel/eval-factory-oss/.github/workflows/release.yml --source-ref refs/tags/v<version>
sha256sum voice-bench-<version>-linux-amd64.tar      # note this number (macOS: shasum -a 256)
```

The first command must say that the verification succeeded. It checks a signature that only our release workflow can make, for that version. The `.sha256` file next to the archive is no replacement: it finds a damaged copy, but whoever swaps the archive can swap it too. The checks inside the archive have the same limit.

**2. Carry the archive to the server** and compare: `sha256sum` there must print the number you noted. Take the number across by another way than the archive, on paper for example.

**3. Load and start:**

```sh
tar xf voice-bench-<version>-linux-amd64.tar && cd voice-bench-<version>-linux-amd64
selfhost/scripts/load-images.sh     # checks the files, lists the images and loads them into Docker
cp .env.example .env                # then edit it
docker compose up -d
```

The archive brings its own `postgres:18`. If the server already has an image of that name, the name means the archive's one from then on, for other projects too; the loader says so. Containers that run are not touched.

The ready-made images are signed the same way: `gh attestation verify oci://ghcr.io/hyprel/eval-factory-oss/backend:<version> --repo Hyprel/eval-factory-oss`, and the same for `auth`, `web` and `sandbox`. This needs a `docker login ghcr.io` first.

The scoring model must be one the server can reach: see [Your network](#your-network). To make such an archive yourself, run `selfhost/scripts/save-images.sh --pull` on a machine with internet. To upgrade, unpack the new archive, load it, copy your `.env`, `selfhost/secrets/` and your [connector files](#your-own-connectors) into the new folder and start it there. The data is in Docker's volumes, not in the folder. For the connector files, in the new folder:

```sh
cp -n ../voice-bench-<old version>-linux-amd64/selfhost/connectors/*.py selfhost/connectors/
```

`-n` never overwrites a file that is in the new folder already. On some systems `cp` then ends with exit status 1 because it left one out; the other files are copied all the same. That includes `turn_pairs.py`, which the archive brings: if you changed the old one, copy it over by hand. A folder of your own that `CONNECTORS_DIR` names relative to the install, such as `./my-conn`, is in the old folder too: copy it across the same way. One with a full path stays where it is.

## First sign-up

The first person to sign up becomes the admin. When `APP_URL` is not `localhost`, that first sign-up asks for a **setup code**, so that a stranger who finds the server first cannot take it. Eval Factory makes one at the first start and prints it in the log of the sign-in service:

```sh
docker compose logs auth
```

To choose the code yourself, set `SETUP_CODE` in `.env` before the first start. It is needed once, for the first account only.

After signing up you are asked to name your first project. Sign-up then closes: invite other people from **Settings → Members**. To let anyone who can reach the server sign up, set `ALLOW_SIGNUP=true` in `.env`.

Sign-in only works from the address in `APP_URL` (default `http://localhost:8080`). If you open Eval Factory from another address, such as a server's name or IP, set `APP_URL` to that address.

By default the port is bound to `127.0.0.1`, so only this machine can reach it. To serve other machines, set `BIND_ADDRESS=0.0.0.0` and, if it faces the internet, put a reverse proxy with TLS in front (Caddy, nginx, a Cloudflare tunnel). Sign up as the admin before you open it up.

### Plain HTTP on a private network

Eval Factory refuses to start with an `http://` address in `APP_URL`, except on `localhost`. HTTPS with your own certificate is the better choice. Where a private network has none, set both:

```sh
APP_URL=http://10.20.0.5:8080
ALLOW_INSECURE_HTTP=true
```

Anyone on that network path can then read what is sent, passwords and conversations included. Admins see a warning in the app while it is on. Do not use it on the internet.

### Two installs on one host

Give the second install three settings of its own in its `.env`, before its first start:

```sh
COMPOSE_PROJECT_NAME=voice-bench-2   # otherwise it takes over the first one's containers and data
VOICE_BENCH_PORT=8081                # otherwise the port is taken
COOKIE_PREFIX=bench2                 # otherwise signing in to one signs you out of the other
```

Browsers share cookies between ports of the same host, which is why the last one matters. Two installs [built from source](#build-from-source) share image names, so start both with `docker compose up -d --build`: without `--build` one may start with the other's version.

### Only publish the `web` port

`web` (nginx) is the only service with a published port. Never add `ports:` to `backend` or `auth`. Sign-in attempts are limited per caller address, and the backend takes that address from headers nginx sets. Anyone who reaches the backend directly can write those headers and guess passwords without limit.

### Behind your own proxy

With a reverse proxy or load balancer in front, everyone seems to come from the proxy's address, so the limit on sign-in attempts counts all people together. Name the proxy in `.env` and `web` takes each caller's address from the `X-Forwarded-For` header the proxy sends:

```sh
TRUSTED_PROXIES=10.20.0.7        # addresses or ranges, separated by commas
```

- List only your proxies' own addresses, not a whole network: whoever connects from a listed address can claim to be anyone. By default nobody is trusted. A range wider than `/8` (IPv6: `/32`) is refused.
- **List every proxy on the way**, for example the load balancer and the ingress behind it. The caller is the last address in the header that is not on the list, so with one hop missing that hop counts as the caller, and everyone shares one sign-in limit again.
- The proxy must add the caller's address to `X-Forwarded-For` or set the header itself. nginx: `proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;`. Caddy does it by default.
- To see which address your proxy has here, open the app through it and look at the start of the lines in `docker compose logs web`. A proxy on the same machine shows as the gateway of Docker's network. Trust that one only while `BIND_ADDRESS` is `127.0.0.1`.

### Admins and viewers

Each person in a project has one of two roles. **Admins** can do everything, including inviting people and managing keys. **Viewers** can open every page except logs, keys, credentials and webhooks, and can change nothing, in the app or through the API. The person who creates a project is its admin.

### Forgotten password

No email server is needed. In the folder with `compose.yaml`, run:

```sh
docker compose exec auth node reset-password.js you@example.com
```

It prints a link that sets a new password. The link works once, for an hour, so pass it on privately. Using it signs that person out everywhere. Two-step sign-in stays on.

## Look around in the demo project

After signing up, choose **Explore a demo project**. It opens 94 synthetic calls of seven agents (a clinic, food delivery, a utility, software support and a bank in English, Hindi and Hinglish) with their results, so every page has something to show. The results were made in advance: opening the demo needs no AI key and costs nothing. Scoring a call again, or adding your own, uses your key.

The demo is a project of its own. **Delete demo** in the bar at the top removes it and nothing else; **Explore a demo project** in the project menu brings it back.

## Load the example calls

To see your own model score calls, load 20 of them into a project of yours. This makes about 40 requests to your LLM provider.


`selfhost/examples/calls/` has 20 synthetic conversations (clinic booking, food delivery support, utility billing and SaaS support). Some are good calls; others show typical failures such as wrong information, poor interruption handling, failed transfers and compliance misses. Each file says what it shows in `description` and `expected_issues`. `selfhost/examples/agents/` has the instructions of the four agents that took the calls; loading creates those agents, so the judge knows what each one was told to do.

1. In the app, create an API key of type **Admin** under **Settings → API keys**. An Ingest key is not enough here, because the script also creates the agents.
2. Run:

   ```sh
   python3 selfhost/load_examples.py --api-key <your key>
   ```

   Add `--url` if Eval Factory is not at `http://localhost:8080`.

The calls appear under **Conversations** and are scored in the background. Loading them again updates the same conversations instead of adding copies.

Your own conversations go to the same endpoint, `POST /api/v1/calls/add` with the header `X-API-Key`. The example files show the fields it accepts. Use an **Ingest** key there, the default type.

| Key type | Can |
|---|---|
| Ingest | Send conversations and traces, and send its own again. It reads nothing back, and cannot move a conversation to another agent, replace a recording, or change a conversation that a sync, a platform webhook, a test call or the demo stored |
| Admin | Also read and change what an admin can, except API keys, credentials, webhook secrets and the demo project, which need a signed-in admin |

## Features

The `FEATURES` setting in `.env` turns parts of the app on or off. Empty (the default) means this release's features:

`agents`, `conversations`, `metrics`, `overview`, `online_evals`, `test_suites` (simulated customers try an agent before release), `sources` (your own [connectors](#your-own-connectors), under Settings → Ingestion)

A list of your own offers only what it names: an install that already has one adds `sources` to it. Set a comma-separated list to keep only some of them, for example `FEATURES=agents,conversations,metrics`. A feature that needs another one (metrics needs conversations, conversations needs agents) stops the backend at start with a message naming what to add. Apply a change with `docker compose up -d`. A feature that is off has no page and its API paths answer 404; `GET /api/v1/features` lists the ones that are on.

`FEATURES=all` also turns on previews of features planned for later releases: `alerts`, `sync` (import from Vapi, ElevenLabs and Bolna), `webhooks`, `traces`, `logs`, `review` (expert notes), `insights`, `simulations` (test calls) and `loop` (finding and fixing issues). They are not finished or supported yet. Insights needs its embedding model in the image: the ready-made images do not have it, so set `INCLUDE_INSIGHTS_MODEL=true` in `.env` and [build from source](#build-from-source) (about 100 MB more).

Some features need more settings:

- **A model server on your own machine or network** (Ollama, vLLM, a gateway): set the three `CUSTOM_OPENAI_` settings and list its host in `ALLOWED_PRIVATE_HOSTS` (see [Your network](#your-network)). For one on the same machine, the base URL is `http://host.docker.internal:<port>/v1`, not `localhost`. A model server on a public address must use `https://`.
- **Sync from Vapi or ElevenLabs** (preview): `VAPI_API_KEY` or `ELEVENLABS_API_KEY` in `.env`, or add the key under **Settings → Credentials**. Bolna, Kore.ai and Sarvam keys go under Settings → Credentials.
- **Audio uploads:** an ElevenLabs key, used to transcribe with ElevenLabs Scribe. Without it, send a transcript with the audio.
- **Voice test suites:** `CARTESIA_API_KEY` and `DEEPGRAM_API_KEY` in `.env`, or add the keys under **Settings → Credentials**. A Cartesia voice needs both, a Deepgram voice only Deepgram's. Without them, run a suite with offline voice (marker tones instead of speech).
- **Webhooks from voice platforms** (preview): `APP_URL` must be reachable from the internet. A tunnel such as cloudflared or ngrok works.

`.env.example` lists every setting with a short explanation.

## Upgrading

```sh
git pull
docker compose up -d
```

[Back up](#back-up-and-restore) first: a database that a new version has upgraded does not go back to the old one. The new `compose.yaml` names the new version, and its images are fetched. When you [build from source](#build-from-source), add `--build`.

**From a copy that always built its images** (`compose.yaml` before version 0.1.0): it no longer builds by itself. To go on building, add `COMPOSE_FILE=compose.yaml:selfhost/compose.build.yaml` to `.env` and run `docker compose up -d --build`. With your own Postgres the line is `COMPOSE_FILE=compose.yaml:selfhost/compose.external-db.yaml:selfhost/compose.build.yaml`. To use the ready-made images instead, change nothing. Your data is kept either way.

Your data stays in place. The database schema is updated when the backend starts.

**To a version with ClickHouse.** `docker compose up -d` starts a `clickhouse` service beside the others (`VOICE_BENCH_CLICKHOUSE_IMAGE`; up to 2.5 GB of memory, `CLICKHOUSE_MEMORY`; set `CLICKHOUSE_PASSWORD` to letters and digits). The older conversations and results are copied to it by themselves, in the background, about 1,000 a minute. Until then the pages leave out what is missing and say how much that is, and `doctor` says it too. A conversation whose text cannot be masked stays out and is tried again every hour; the log of `worker-slow` names it. To copy at once and watch it: `docker compose exec backend python -m app.backfill_analytics`.

**To a version with background workers.** `docker compose up -d` starts three more services, `worker-fast`, `worker-slow` and `worker-long`, from the backend's image. They need no new setting, but more memory (see [Requirements](#requirements)). If a `compose.override.yaml` of yours changes `backend`, make the same change for all three. Conversations that were waiting to be scored are found within about ten minutes.

**To a version with three workers.** `docker compose up -d` also starts `worker-long`, which does what may take an hour, such as pulls and UAT runs. Pull connectors now run there, not in `worker-slow`: what a `compose.override.yaml` of yours gives `worker-slow` for them (certificates, for example), give `worker-long` too. The connectors folder is already mounted in all three (see [Your own connectors](#your-own-connectors)). The bundled Postgres now takes 200 connections; raise `max_connections` of [your own](#your-own-postgres) to match.

**To a version with metric roles.** The first start takes longer, once: the upgrade works out the verdict of every stored conversation again in one step, and the app is unavailable until it ends. It took about 20 seconds for 300,000 conversations (measured, with about 10 results each). For larger installs that is an estimate in proportion, about a minute for 900,000. The table of conversations is written again, so the database needs free disk for a second copy of it.

**Scoring and restarts.** An upgrade restarts the workers. What waits stays in the queue. A conversation that was being scored gets 30 seconds to finish, or is scored again by the new worker, which keeps the results it already has. A test call or a release to a platform is never repeated: it is marked as interrupted.

## Check the install

One command says whether the install is healthy, with one line per check and what to do about each problem:

```sh
docker compose exec backend doctor                  # while it runs
docker compose run --rm backend doctor              # when the backend cannot start
docker compose run --rm --no-deps backend doctor    # when the database, sign-in or sandbox cannot start either
```

It checks the settings, the database, the vault key, sign-in, the address, storage, the metric sandbox, the way out through your proxy, and whether a model key is configured. Add `--llm` to try each model key with one tiny paid request, and `--json` for a script. The exit status is 0 when all is well (warnings allowed), 1 when there is a problem and 2 for a wrong option.

It is safe on a running install: it changes nothing except one small test object in your recordings storage, which it removes again. It prints no passwords or keys, but it does name hosts, folders and buckets, so read the output before you share it. After a change to `.env`, run `docker compose up -d` first or use the `run` form: `exec` sees the settings the container was started with. [docs/backend/app/doctor.md] explains each check.

## Your own Postgres

By default Eval Factory runs a Postgres of its own. To use yours, put these in `.env`:

```sh
VOICE_BENCH_DATABASE_URL=postgresql://USER:PASSWORD@HOST:5432/DATABASE?sslmode=verify-full
DATABASE_CA_FILE=/run/voice-bench/db-ca.pem     # see below; the file goes in selfhost/secrets/
COMPOSE_FILE=compose.yaml:selfhost/compose.external-db.yaml
```

A plain `DATABASE_URL` is ignored on purpose: Docker Compose prefers variables exported in your shell over `.env`, and one exported for another project would otherwise be used.

The last line leaves the bundled Postgres out. Without it everything works too, but an unused Postgres runs beside yours. Data is not copied from one to the other: choose before you start using Eval Factory, or move it with `pg_dump` and `pg_restore`.

What the database needs:

- **Postgres 15 or newer.** 15 is the oldest version the Postgres project still maintains. We test on 18.
- **Encoding UTF8.** `CREATE DATABASE voicebench ENCODING 'UTF8' TEMPLATE template0;`
- **A user that may create tables** in the first schema of its search path. It need not be a superuser. `CREATE DATABASE voicebench OWNER voicebench ...` is enough, and so is a schema of its own: `CREATE SCHEMA voicebench AUTHORIZATION voicebench;`.
- **`max_connections` of at least 150** (the bundled one has 200): each of the three workers takes up to 20, the backend about 55, and the sign-in service a few. Behind a pooler such as PgBouncer, use session mode.

If something is wrong, the `backend` and `auth` services stop with one line in their log that says what to change.

Percent-encode special characters in the password: `@` is `%40`, `/` is `%2F`, `:` is `%3A`, `#` is `%23`, `%` is `%25`. The URL may also have `application_name`, `connect_timeout`, `options`, `channel_binding`, and `host` for a socket folder. Client certificates are not supported.

`sslmode` says how the connection is protected. It means the same in both services:

| `sslmode` | Encrypted | The server's certificate is checked |
|---|---|---|
| `disable` | No | No |
| `prefer` (default) | When the server offers it | No |
| `require` | Yes | No, unless `DATABASE_CA_FILE` is set: then as `verify-ca` |
| `verify-ca` | Yes | It must be signed by the authority in `DATABASE_CA_FILE` |
| `verify-full` (default with `DATABASE_CA_FILE`) | Yes | The same, and it must be made out to the host name in the URL |

Use `verify-full` on any network you do not fully trust. `DATABASE_CA_FILE` is the PEM certificate of the authority that signed your server's certificate; cloud providers offer it for download. Without the file, `verify-full` accepts the public authorities that browsers trust. Some managed databases have a certificate made out to another name than the one you connect to: use `verify-ca` there.

## Secrets in files

Every secret below can be given as itself, or as a file that holds it, as Kubernetes and Docker secrets do. Set one of the two, not both.

| Setting | Or a file | Without either |
|---|---|---|
| `VOICE_BENCH_DATABASE_URL` | `VOICE_BENCH_DATABASE_URL_FILE` | The bundled Postgres |
| `VAULT_KEY`: encrypts the stored API keys | `VAULT_KEY_FILE` | Made at the first start, in the `appdata` volume |
| `BETTER_AUTH_SECRET`: signs sessions | `BETTER_AUTH_SECRET_FILE` | Made at the first start, in the `authdata` volume |
| `PIIMASK_TAG_KEY`: gives one value the same tag each time it is masked | `PIIMASK_TAG_KEY_FILE` | Made at the first start, in the `appdata` volume |
| `SETUP_CODE` | `SETUP_CODE_FILE` | Made at the first start, in the log |

Put the files in `selfhost/secrets/` (or the folder in `SECRETS_DIR`). The containers see them under `/run/voice-bench/`, read-only, so `selfhost/secrets/vault-key` is `VAULT_KEY_FILE=/run/voice-bench/vault-key`. Git and the image builds ignore the folder, and an empty or missing one is fine.

**The sign-in service and the backend share this folder: each can read every file in it.** Put nothing else there. If one of them must not see the other's secrets, mount separate files in a `compose.override.yaml` of your own. The workers read the backend's settings and files: whatever you change for `backend` there, change for `worker-fast`, `worker-slow` and `worker-long` too.

The containers do not run as root. The backend is user 10001 and the sign-in service user 1000, and both are in group 10001. On Linux, give the files to that group, and to nobody else:

```sh
sudo chown -R root:10001 selfhost/secrets
sudo chmod 750 selfhost/secrets
sudo chmod 640 selfhost/secrets/*
```

**Moving to a `VAULT_KEY` of your own on an install that has data:** use the key it already has, `docker compose exec backend cat /app/data/vault.key`. With another key the stored API keys cannot be read. The backend's log then says `WRONG VAULT KEY` and how many; it deletes nothing, and the right key makes them readable again.

## Your own connectors

A connector is one Python file that reads your database or warehouse and hands over conversations (how to write one: `docs/backend/hyprel_ingest.md`). Put the file in `selfhost/connectors/`, or in the folder named by `CONNECTORS_DIR` in `.env`. The containers see it under `/app/connectors/`, read-only, in `backend`, `worker-slow` and `worker-long`; the folder holds `turn_pairs.py`, a Postgres table with one row per user message and bot reply, to copy from.

Sources are the `sources` feature, which is on by default. If your `.env` has its own `FEATURES` list, add `sources` to it, then `docker compose up -d`. Without it `/api/v1/connectors` answers 404 and Settings → Ingestion is not shown.

To keep your files in another folder, name it in `.env`, for example `CONNECTORS_DIR=./my-conn`. Write the `./` in front of a folder beside `compose.yaml`: Docker Compose takes a bare name for a volume.

Connector files are read when those containers start, so after you add or change one:

```sh
docker compose restart backend worker-slow worker-long
```

The connector then shows under **Settings → Ingestion** with the `display_name` the file gives it. Connector code runs with the same rights as the app: put only files you trust in the folder. A relative `CONNECTORS_DIR` is read from the folder where `compose.yaml` is, like `SECRETS_DIR`.

## Your network

| Setting | Use it when |
|---|---|
| `ALLOWED_PRIVATE_HOSTS` | A model server, gateway or webhook is on a private address, for example `llm.corp.example:8000,10.20.0.0/24` or `host.docker.internal:11434` |
| `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY` | The server reaches the internet through a company proxy |
| `EXTRA_CA_FILE` | Your proxy or your own hosts use certificates from a company authority. Put the PEM file in the secrets folder and set `/run/voice-bench/<file name>` |

Write a proxy address with `http://` or `https://` in front. Without it neither service starts.

Compose prefers variables exported in your shell to those in `.env`. A shell that exports `HTTP_PROXY=http://127.0.0.1:...` for its own use breaks the calls to providers, because inside the containers that address is the container itself. Check what the containers get, and unset the variable or start from a clean shell:

```sh
docker compose config | grep -i proxy
env -u HTTP_PROXY -u HTTPS_PROXY -u NO_PROXY docker compose up -d
```

Private addresses that are not listed stay blocked, and the cloud metadata server and Eval Factory's own services stay blocked even if a listed range covers them. `ALLOW_PRIVATE_PROVIDER_URLS=true` opens every private address and is not recommended. Certificate checks cannot be turned off.

[docs/network.md] explains the details and lists every outside address Eval Factory can call, why, and how to turn it off.

## Where data lives

Everything is kept in Docker volumes, which survive `docker compose down` and upgrades:

| Volume | Contents |
|---|---|
| `voice-bench_pgdata` | The Postgres database: conversations, metrics, scores, users, projects |
| `voice-bench_chdata` | ClickHouse: what was said in each conversation and each score |
| `voice-bench_appdata` | Recordings (unless you use a bucket), the key that encrypts stored credentials (`vault.key`), the key of the PII tags (`piimask.key`), logs |
| `voice-bench_authdata` | The sign-in secret (`auth.secret`) |
| `voice-bench_sandbox-token` | The token the backend and the metric-code sandbox share |
| `voice-bench_web-tmp` | Uploads on their way through the web server. Nothing to keep |

These belong together: the credentials in the database can only be read with the `vault.key` in `appdata`, and masked values only match with its `piimask.key`. [Back up and restore](#back-up-and-restore) copies these two together with the database; it does not copy ClickHouse (`chdata`) yet. `docker compose down -v` deletes all volumes, and with them all data.

### Back up and restore

Both scripts need Python 3.9 or newer on the machine, and nothing else. They work on the install in their own folder.

```sh
python3 selfhost/scripts/backup.py /var/backups/voice-bench      # a folder that exists
```

It runs while Eval Factory is in use and writes one new file with the database, the recordings and the [original messages](#where-recordings-are-kept) on local disk, `vault.key`, `auth.secret`, `piimask.key` (with it the same phone number or id keeps the same tag when it is masked), `.env`, the files in the secrets folder and your [connector files](#your-own-connectors) (the `*.py` files directly in the folder that Docker Compose mounts for them: `selfhost/connectors/`, or the one `CONNECTORS_DIR` or your `compose.override.yaml` names; links are not followed). It reads the file again to check it, and never replaces an older one. The exit status is 0 when the backup is complete, 1 when there is none, and **3 when the file was written but something is missing in it**, such as a recording that is no longer on the disk. It then says what.

**The file opens every stored AI key and every conversation. Keep it as you keep a password**, on another machine, readable by you alone. To encrypt it, put a passphrase in a file and keep a copy of the passphrase somewhere else: without it nobody can open the backup.

```sh
(umask 077; openssl rand -base64 32 > ~/voice-bench-passphrase)
python3 selfhost/scripts/backup.py --passphrase-file ~/voice-bench-passphrase /var/backups/voice-bench
```

The encryption is AES-256 by `openssl enc`, which does not notice a change by itself. So the file ends with a seal (HMAC-SHA256, with a key of its own from the passphrase), and `restore.py` checks it before it decrypts anything. Nothing unencrypted is written to disk. Without the script, on Linux: `head -c -56 FILE | openssl enc -d -aes-256-cbc -md sha256 -pbkdf2 -iter 600000 -pass file:PASSPHRASE_FILE > backup.tar`; the database is then `cat database/*`, for `pg_restore`.

**Every night**, with two weeks kept (`crontab -e`, as a user who may use Docker):

```cron
PATH=/usr/local/bin:/usr/bin:/bin
30 2 * * * cd /srv/voice-bench && python3 selfhost/scripts/backup.py --passphrase-file "$HOME/voice-bench-passphrase" /var/backups/voice-bench && find /var/backups/voice-bench -name '*.tar.enc' -mtime +14 -delete
```

Old backups are only deleted after a complete new one. Watch the exit status or cron's mail, and copy the folder to another machine: a backup on the same disk is lost together with the install.

#### Restore

`restore.py` makes a **new** install from a backup. It never changes or deletes one that is there: when the project has a volume or a container already, or your own Postgres is not empty, it stops before it changes anything, and there is no option to get around that. You decide yourself when the old install goes.

**On a new machine, or after the install was lost.** Install Eval Factory as above, the same version or a newer one, but do not start it, and leave out the `.env`. In its folder:

```sh
python3 selfhost/scripts/restore.py --passphrase-file ~/voice-bench-passphrase BACKUP
```

**Beside an install on the same machine**, to go back to a backup. Unpack or clone Eval Factory into a **new folder**, without the old `.env` or `compose.override.yaml`. In the new folder, with a name that no install has or had, and a port that nothing uses:

```sh
python3 selfhost/scripts/restore.py --as "voice-bench-$(date +%Y%m%d)" --port 8081 --passphrase-file ~/voice-bench-passphrase BACKUP
```

The old install goes on running and does not notice. Docker's disk needs room for both, and that is checked first. With images of your own, put `VOICE_BENCH_IMAGE_REPO=...` (and `VOICE_BENCH_VERSION`) in front of the command.

- The file is checked before anything else. A damaged or changed one, or one from a newer version, is refused. An older one is upgraded when the app starts.
- **Settings are not restored, only keys.** From the backup's `.env` it takes `VAULT_KEY`, `BETTER_AUTH_SECRET`, `PIIMASK_TAG_KEY` and the AI keys. It names the settings that are only in the old `.env`, such as `APP_URL`, `PII_MASKING`, `PIIMASK_CONFIG`, a bucket or your own Postgres: `restore.py --settings NEW_FOLDER BACKUP` writes the old `.env` and secrets to a private folder, and you copy what you need. A `.env` that is in the folder already is used as it is, and only gets the first three when it has others.
- **Connector files** go to the folder that the new `.env` names with `CONNECTORS_DIR`, else to `selfhost/connectors/`. A different file of the same name that is there already is kept, also a `turn_pairs.py` that you had changed, and `restore.py` names it. `restore.py --settings NEW_FOLDER BACKUP` writes the backup's copy to `NEW_FOLDER/connectors/`.
- **Data sources are switched off** in the new install, so it reads nothing from your systems by itself. Their settings, secrets and the point each has read to stay. `restore.py` says how many were on; switch them on again under **Settings → Ingestion** once this is the install to use.
- **Alerts are switched off** too, so the new install posts nothing to your webhooks. Their metric, threshold, webhook and history stay. `restore.py` says how many were on; switch them on again under **Alerts** once this is the install to use.
- It says `restored` only when the app runs on the data, `doctor` finds it in order, and all accounts and conversations are there.
- **Background jobs that waited or ran in the backup do not run in the new install**, so no alert, release to a platform or test call goes out from a copy. It says how many there were. Start again what you still want.
- The new install has the real AI keys, and spends money when it scores. **Conversations that were waiting to be scored in the backup are scored in the new install, and in the old one too while it runs: you pay twice.**
- **Only `.env` counts, not your shell.** `backup.py` and `restore.py` stop when the shell exports another project name, compose file, `VOICE_BENCH_` setting or key than `.env` has. Other exported settings are named and not used. They work with the Docker that `DOCKER_HOST`, `DOCKER_CONTEXT` or `docker context use` selects at their start.

**When a restore fails or is cut off**, the app of the new install does not start: `.env` has a line `VOICE_BENCH_RESTORE_UNFINISHED` until all data is in place. Correct the reason and run the same command again in the same folder. It prints the command that removes what the first try made, and nothing else; run that, and then the restore once more. Leave the line in: without it the app may start as an empty install, or with a part of the data, and `doctor` does not see the difference.

When the line is gone but it did not say `restored`, it was cut off while the app started. All data is there: run `docker compose up -d` and `docker compose exec backend doctor`.

#### Test your backups

Now and then, with a name and a port only for this. In a new folder, as above:

```sh
python3 selfhost/scripts/restore.py --as "voice-bench-test-$(date +%Y%m%d)" --port 8095 --passphrase-file ~/voice-bench-passphrase BACKUP
```

Sign in at http://localhost:8095, open a conversation, play its recording. Leave its data sources and alerts switched off: switched on, the test reads your database, may score what it reads with your AI keys, and posts to your real webhooks. Then remove the test with the command that `restore.py` printed when it began (`docker ... down -v`, with the name of the test in it). Never go live with a test: make a new install as below. `restore.py --check BACKUP` only looks whether a file is complete.

#### Switch to the restored install

What arrives in the old install after the backup is not in the new one. So to lose nothing, close the old one to everybody first, and make the backup then:

1. In the old folder: `docker compose stop web`, then `backup.py` as above. Leave this out when you go back to an older backup.
2. In a new folder: `restore.py --as ... --port 8081 ... BACKUP`, as above. Open http://localhost:8081, sign in, open a conversation, play its recording.
3. In the old folder: `docker compose stop`. Its data stays.
4. In the new folder, set in `.env` what people use: `VOICE_BENCH_PORT` as in the old `.env` (8080 if it had none), `APP_URL`, `BIND_ADDRESS` and the other settings that `restore.py` named. Leave `CONNECTORS_DIR` out: the connector files are in the folder that `restore.py` printed, and it works as it is. Set it only if you also copy the files to the folder it names. Change these lines one by one. Do not copy the old `.env` over the new one, and leave `COMPOSE_PROJECT_NAME`, `COOKIE_PREFIX` and `POSTGRES_PASSWORD` as they are. Then `docker compose up -d` and `docker compose exec backend doctor`. Everybody signs in again, and switches the data sources on again under **Settings → Ingestion** and the alerts under **Alerts**.
5. Point the nightly backup at the new folder. Now the new install is the real one: the command that `restore.py` printed for removing it would delete your data.

When recordings are in a bucket, both installs use the same ones: what somebody deletes in one is gone for the other too.

**To go back to the old install**: `docker compose stop` in the new folder, then `docker compose up -d` in the old one. It is as you left it. What arrived in the new one since is only there.

**To delete the old install** when you are satisfied. There is no way back but a backup, so do it in two steps. First, in the old folder, `docker compose down`. This deletes no data. Open Eval Factory at the address people use. When it does not answer, you were in the wrong folder: `docker compose up -d` there brings it back. When all is well, see what is left of the old one, and delete exactly that, with its name in place of `OLD_NAME`:

```sh
docker compose config | head -1                                              # in the old folder: its name
docker volume ls --filter label=com.docker.compose.project=OLD_NAME          # its data
docker volume rm OLD_NAME_pgdata OLD_NAME_chdata OLD_NAME_appdata OLD_NAME_authdata OLD_NAME_sandbox-token OLD_NAME_web-tmp
```

Docker refuses the last command for an install that is not down, whether it runs or is only stopped.

**Restore only files you made yourself, and only a backup you trust: its connector files are code, which runs in Eval Factory with the same rights as the app.** `restore.py` names each one it puts in place. It takes nothing from a backup that decides about images, folders, ports or addresses, loads the database as a user without rights outside it, and refuses one that holds anything but tables with their indexes, keys and defaults, and the job queue's types, functions and triggers exactly as Eval Factory makes them. It stops the new Postgres when a file makes it write far more than its size, but it looks only once a second: a file made to do harm can still take about 5 GB until you remove the new install, on the disk that your other installs use too. And the conversations, accounts and keys in a stranger's file become yours: whoever made it can sign in with an account it brings. Encrypt your backups. With `--passphrase-file` a file that was not made with your passphrase is refused.

#### Not in a backup

- **ClickHouse (the `chdata` volume).** It holds the scores and the traces, which are therefore not backed up.
- Recordings and original messages in a bucket. Use your storage provider's versioning or copies.
- Subfolders of the connectors folder, and files in it that are not `*.py`. A connector file that cannot be read, is a link or is over 1 MB makes the exit status 3, and so does a `CONNECTORS_DIR` that names a folder which is not there.
- Logs, `compose.override.yaml` and other files you added, the images, and settings exported in the shell instead of written to `.env`.
- The audio of a conversation that is being received at the very moment the database is copied, now and then. The conversation itself appears up to ten minutes after the restored app starts, usually with its audio. To be sure, stop `web` first, as in [Switch to the restored install](#switch-to-the-restored-install).
- The files of a conversation that somebody deletes while the backup runs. A recording that is replaced meanwhile counts as missing (exit status 3): run the backup again.

#### Backups with your own Postgres

Yours is backed up too, with the `pg_dump` of `postgres:18` (your server may not be newer than that), and only the schema Eval Factory uses. A restore that says nothing about a database, as above, uses the bundled Postgres. To restore into yours, make a **new, empty database** and write a `.env` in the new folder before you run `restore.py` there, without `--as` and `--port`:

```sh
COMPOSE_PROJECT_NAME=voice-bench-new         # these three when another install is on this machine: a name that none has or had
VOICE_BENCH_PORT=8081
COOKIE_PREFIX=voice-bench-new
COMPOSE_FILE=compose.yaml:selfhost/compose.external-db.yaml
VOICE_BENCH_DATABASE_URL=postgresql://USER:PASSWORD@HOST:5432/NEW_DATABASE?sslmode=verify-full
```

- SQL from the file runs as the user in the URL, so make one that owns this database and nothing else. A superuser is refused, and so is a user with `CREATEROLE` or with a right to the server's files or programs.
- A file with anything but tables is refused here too, before the app starts, but then it is in the database already. What your provider's extensions put there before is left alone.
- Nothing here can limit how much a file made to do harm writes to your server's disk. Set a limit there, or restore only encrypted backups of your own.
- After a restore that failed, drop the new database **and its user**, and make both again, besides removing the project. `restore.py` never deletes anything in a database of yours.

### Where recordings are kept

By default recordings are files in the `appdata` volume. To keep them in a bucket of yours instead, set `RECORDINGS_BUCKET` in `.env` and run `docker compose up -d`. The backend checks at start that it can list the bucket; when a setting is wrong or the store refuses, it stops with one line that says what to fix (`docker compose logs backend`). When the store is only unreachable, it starts and logs a warning.

**Amazon S3, or a store that speaks S3** (MinIO, Ceph, Cloudflare R2):

```sh
RECORDINGS_BUCKET=s3://my-recordings
S3_REGION=eu-west-1
S3_ACCESS_KEY_ID=...
S3_SECRET_ACCESS_KEY_FILE=/run/voice-bench/s3-secret   # a file in the secrets folder, or S3_SECRET_ACCESS_KEY itself
S3_ENDPOINT_URL=https://minio.example.com:9000         # only for a store that is not Amazon's
```

- Without keys, the role of the machine or pod is used. For containers on an EC2 machine to reach its role, set the instance's metadata hop limit to 2.
- The key or role needs `s3:ListBucket` on the bucket, and `s3:GetObject`, `s3:PutObject` and `s3:DeleteObject` on `recordings/*` and `raw/*` in it.
- Over `http://` recordings cross the network readable. Use it only inside a network you trust.
- `S3_PATH_STYLE=false` is for a compatible store that wants the bucket in the host name.

**Google Cloud Storage:**

```sh
RECORDINGS_BUCKET=gs://my-recordings
GOOGLE_APPLICATION_CREDENTIALS=/run/voice-bench/gcs.json   # a service account's key file in the secrets folder
```

Leave `GOOGLE_APPLICATION_CREDENTIALS` empty on a Google Cloud machine with a service account of its own, or in a pod with workload identity. The account needs the role Storage Object User on the bucket.

Conversations sent by a platform or your code are also kept as they arrived, without their secrets, under `raw/` in the same bucket (`data/raw` on local disk) for `RAW_PAYLOAD_DAYS` (30) days. After an update that fixes how one is read, `docker compose exec backend python -m app.reparse` shows what would change, and `--apply` stores it; see [docs/backend/app/raw_payloads.md].

Keep the bucket private: people listen through Eval Factory, never from the bucket. Up to `RECORDINGS_CACHE_MAX_MB` (2048) of recordings are also kept on this machine so they play faster.

**Changing the store later** does not move anything. Each conversation remembers where its recording is:

- From local disk to a bucket: old recordings still play from the `appdata` volume and new ones go to the bucket. To move the old ones too, run `docker compose exec backend python scripts/migrate_recordings_to_gcs.py` to see what would move, then again with `--apply`. It works for both kinds of bucket.
- From one bucket to another, or back to local disk: old recordings stop playing, with a message that says so. Nothing is deleted, and they play again when you set the old bucket back. Deleting such a conversation leaves its recording in the old bucket. To move between buckets, stop the backend, copy the objects with the same names (`rclone copy`, for example), then tell the database:

  ```sql
  UPDATE call_logs SET recording_path = replace(recording_path, 'gs://old-bucket/', 's3://new-bucket/')
  WHERE recording_path LIKE 'gs://old-bucket/%';
  ```

- To another S3 address with the same bucket name: the address of the store is not part of what a conversation remembers, so copy the objects before you switch. A recording that is not there counts as lost.

## How it runs

Nine services: `postgres`, `clickhouse` (conversations and results), `auth` (sign-in), `backend` (the API), `worker-fast`, `worker-slow` and `worker-long` (the background work), `web` (nginx, the only published port) and `sandbox`. The sandbox runs all metric code, with no network access, a read-only file system, no secrets and no capability; each rule runs in a process of its own that a seccomp filter lets do nothing but compute. It is required: without it no metric code runs, the library's included. A one-off `sandbox-token` service creates its token on the first start. To run it on Kubernetes instead, use [`k8s/sandbox.yaml`](k8s/sandbox.yaml).

The backend puts longer work in a queue in Postgres, and the workers do it: `worker-fast` scores and transcribes what arrives, eight at once; `worker-long` does what may take an hour, such as pulls from your systems and UAT runs; `worker-slow` does the rest, such as scoring many conversations again. Without them nothing is scored. When something stays "Waiting", `doctor` says whether all three run, and their logs say what they do:

```sh
docker compose logs -f worker-fast worker-slow worker-long
```

A worker may use 1 GB of memory. To change that, set `WORKER_FAST_MEMORY=2g`, `WORKER_SLOW_MEMORY=2g` or `WORKER_LONG_MEMORY=2g` in `.env` and run `docker compose up -d`.

## Security and contributing

Report a security problem privately, as [SECURITY.md](SECURITY.md) says. To change the code, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

[MIT](LICENSE).
