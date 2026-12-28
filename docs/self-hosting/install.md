# Install and run

[← All self-hosting guides](README.md)

Requirements, building from source, the first sign-up, putting it on a network, and upgrading.

- [Requirements](#requirements)
- [Install](#install)
  - [Build from source](#build-from-source)
  - [Versions and a registry of your own](#versions-and-a-registry-of-your-own)
  - [Install without internet](#install-without-internet)
- [First sign-up](#first-sign-up)
  - [Plain HTTP on a private network](#plain-http-on-a-private-network)
  - [Two installs on one host](#two-installs-on-one-host)
  - [Only publish the `web` port](#only-publish-the-web-port)
  - [Behind your own proxy](#behind-your-own-proxy)
  - [Admins and viewers](#admins-and-viewers)
  - [Forgotten password](#forgotten-password)
- [Upgrading](#upgrading)
- [Check the install](#check-the-install)
- [How it runs](#how-it-runs)

## Requirements

- Docker with the Compose plugin (`docker compose`, not the old `docker-compose`). Tested with Docker 29 and Compose 5.8.
- 8 GB of memory, and 10 GB of disk for the images. All containers together used up to 2 GB with 300 conversations at once. ClickHouse, the three workers and the sandbox may take 6.5 GB together before Docker stops them.
- An API key for one LLM provider (OpenAI, Anthropic, OpenRouter, Groq or any OpenAI-compatible endpoint). The judge that scores conversations uses it.

## Install

```sh
git clone https://github.com/Hyprel/eval-factory-oss.git && cd eval-factory-oss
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

The scoring model must be one the server can reach: see [Your network](configuration.md#your-network). To make such an archive yourself, run `selfhost/scripts/save-images.sh --pull` on a machine with internet. To upgrade, unpack the new archive, load it, copy your `.env`, `selfhost/secrets/` and your [connector files](configuration.md#your-own-connectors) into the new folder and start it there. The data is in Docker's volumes, not in the folder. For the connector files, in the new folder:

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

## Upgrading

```sh
git pull
docker compose up -d
```

[Back up](backup.md#back-up-and-restore) first: a database that a new version has upgraded does not go back to the old one. The new `compose.yaml` names the new version, and its images are fetched. When you [build from source](#build-from-source), add `--build`.

**From a copy that always built its images** (`compose.yaml` before version 0.1.0): it no longer builds by itself. To go on building, add `COMPOSE_FILE=compose.yaml:selfhost/compose.build.yaml` to `.env` and run `docker compose up -d --build`. With your own Postgres the line is `COMPOSE_FILE=compose.yaml:selfhost/compose.external-db.yaml:selfhost/compose.build.yaml`. To use the ready-made images instead, change nothing. Your data is kept either way.

Your data stays in place. The database schema is updated when the backend starts.

**To a version with ClickHouse.** `docker compose up -d` starts a `clickhouse` service beside the others (`VOICE_BENCH_CLICKHOUSE_IMAGE`; up to 2.5 GB of memory, `CLICKHOUSE_MEMORY`; set `CLICKHOUSE_PASSWORD` to letters and digits). The older conversations and results are copied to it by themselves, in the background, about 1,000 a minute. Until then the pages leave out what is missing and say how much that is, and `doctor` says it too. A conversation whose text cannot be masked stays out and is tried again every hour; the log of `worker-slow` names it. To copy at once and watch it: `docker compose exec backend python -m app.backfill_analytics`.

**To a version with background workers.** `docker compose up -d` starts three more services, `worker-fast`, `worker-slow` and `worker-long`, from the backend's image. They need no new setting, but more memory (see [Requirements](#requirements)). If a `compose.override.yaml` of yours changes `backend`, make the same change for all three. Conversations that were waiting to be scored are found within about ten minutes.

**To a version with three workers.** `docker compose up -d` also starts `worker-long`, which does what may take an hour, such as pulls and UAT runs. Pull connectors now run there, not in `worker-slow`: what a `compose.override.yaml` of yours gives `worker-slow` for them (certificates, for example), give `worker-long` too. The connectors folder is already mounted in all three (see [Your own connectors](configuration.md#your-own-connectors)). The bundled Postgres now takes 200 connections; raise `max_connections` of [your own](configuration.md#your-own-postgres) to match.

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

It is safe on a running install: it changes nothing except one small test object in your recordings storage, which it removes again. It prints no passwords or keys, but it does name hosts, folders and buckets, so read the output before you share it. After a change to `.env`, run `docker compose up -d` first or use the `run` form: `exec` sees the settings the container was started with. [docs/backend/app/doctor.md](../backend/app/doctor.md) explains each check.

## How it runs

Nine services: `postgres`, `clickhouse` (conversations and results), `auth` (sign-in), `backend` (the API), `worker-fast`, `worker-slow` and `worker-long` (the background work), `web` (nginx, the only published port) and `sandbox`. The sandbox runs all metric code, with no network access, a read-only file system, no secrets and no capability; each rule runs in a process of its own that a seccomp filter lets do nothing but compute. It is required: without it no metric code runs, the library's included. A one-off `sandbox-token` service creates its token on the first start. To run it on Kubernetes instead, use [`k8s/sandbox.yaml`](../../selfhost/k8s/sandbox.yaml).

The backend puts longer work in a queue in Postgres, and the workers do it: `worker-fast` scores and transcribes what arrives, eight at once; `worker-long` does what may take an hour, such as pulls from your systems and UAT runs; `worker-slow` does the rest, such as scoring many conversations again. Without them nothing is scored. When something stays "Waiting", `doctor` says whether all three run, and their logs say what they do:

```sh
docker compose logs -f worker-fast worker-slow worker-long
```

A worker may use 1 GB of memory. To change that, set `WORKER_FAST_MEMORY=2g`, `WORKER_SLOW_MEMORY=2g` or `WORKER_LONG_MEMORY=2g` in `.env` and run `docker compose up -d`.
