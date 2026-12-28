# Configuration

[← All self-hosting guides](README.md)

Features, your own Postgres, secrets, connectors, your network and recordings storage.

- [Features](#features)
- [Your own Postgres](#your-own-postgres)
- [Secrets in files](#secrets-in-files)
- [Your own connectors](#your-own-connectors)
- [Your network](#your-network)
- [Where recordings are kept](#where-recordings-are-kept)

## Features

The `FEATURES` setting in `.env` turns parts of the app on or off. Empty (the default) means this release's features:

`agents`, `conversations`, `metrics`, `overview`, `online_evals`, `test_suites` (simulated customers try an agent before release), `sources` (your own [connectors](#your-own-connectors), under Settings → Ingestion)

A list of your own offers only what it names: an install that already has one adds `sources` to it. Set a comma-separated list to keep only some of them, for example `FEATURES=agents,conversations,metrics`. A feature that needs another one (metrics needs conversations, conversations needs agents) stops the backend at start with a message naming what to add. Apply a change with `docker compose up -d`. A feature that is off has no page and its API paths answer 404; `GET /api/v1/features` lists the ones that are on.

`FEATURES=all` also turns on previews of features planned for later releases: `alerts`, `sync` (import from Vapi, ElevenLabs and Bolna), `webhooks`, `traces`, `logs`, `review` (expert notes), `insights`, `simulations` (test calls) and `loop` (finding and fixing issues). They are not finished or supported yet. Insights needs its embedding model in the image: the ready-made images do not have it, so set `INCLUDE_INSIGHTS_MODEL=true` in `.env` and [build from source](install.md#build-from-source) (about 100 MB more).

Some features need more settings:

- **A model server on your own machine or network** (Ollama, vLLM, a gateway): set the three `CUSTOM_OPENAI_` settings and list its host in `ALLOWED_PRIVATE_HOSTS` (see [Your network](#your-network)). For one on the same machine, the base URL is `http://host.docker.internal:<port>/v1`, not `localhost`. A model server on a public address must use `https://`.
- **Sync from Vapi or ElevenLabs** (preview): `VAPI_API_KEY` or `ELEVENLABS_API_KEY` in `.env`, or add the key under **Settings → Credentials**. Bolna, Kore.ai and Sarvam keys go under Settings → Credentials.
- **Audio uploads:** an ElevenLabs key, used to transcribe with ElevenLabs Scribe. Without it, send a transcript with the audio.
- **Voice test suites:** `CARTESIA_API_KEY` and `DEEPGRAM_API_KEY` in `.env`, or add the keys under **Settings → Credentials**. A Cartesia voice needs both, a Deepgram voice only Deepgram's. Without them, run a suite with offline voice (marker tones instead of speech).
- **Webhooks from voice platforms** (preview): `APP_URL` must be reachable from the internet. A tunnel such as cloudflared or ngrok works.

`.env.example` lists every setting with a short explanation.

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

[docs/network.md](../network.md) explains the details and lists every outside address Eval Factory can call, why, and how to turn it off.

## Where recordings are kept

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

Conversations sent by a platform or your code are also kept as they arrived, without their secrets, under `raw/` in the same bucket (`data/raw` on local disk) for `RAW_PAYLOAD_DAYS` (30) days. After an update that fixes how one is read, `docker compose exec backend python -m app.reparse` shows what would change, and `--apply` stores it; see [docs/backend/app/raw_payloads.md](../backend/app/raw_payloads.md).

Keep the bucket private: people listen through Eval Factory, never from the bucket. Up to `RECORDINGS_CACHE_MAX_MB` (2048) of recordings are also kept on this machine so they play faster.

**Changing the store later** does not move anything. Each conversation remembers where its recording is:

- From local disk to a bucket: old recordings still play from the `appdata` volume and new ones go to the bucket. To move the old ones too, run `docker compose exec backend python scripts/migrate_recordings_to_gcs.py` to see what would move, then again with `--apply`. It works for both kinds of bucket.
- From one bucket to another, or back to local disk: old recordings stop playing, with a message that says so. Nothing is deleted, and they play again when you set the old bucket back. Deleting such a conversation leaves its recording in the old bucket. To move between buckets, stop the backend, copy the objects with the same names (`rclone copy`, for example), then tell the database:

  ```sql
  UPDATE call_logs SET recording_path = replace(recording_path, 'gs://old-bucket/', 's3://new-bucket/')
  WHERE recording_path LIKE 'gs://old-bucket/%';
  ```

- To another S3 address with the same bucket name: the address of the store is not part of what a conversation remembers, so copy the objects before you switch. A recording that is not there counts as lost.
