# Data and backups

[← All self-hosting guides](README.md)

Where data lives, how to back it up, and how to restore it.

- [Where data lives](#where-data-lives)
  - [Back up and restore](#back-up-and-restore)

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

It runs while Eval Factory is in use and writes one new file with the database, the recordings and the [original messages](configuration.md#where-recordings-are-kept) on local disk, `vault.key`, `auth.secret`, `piimask.key` (with it the same phone number or id keeps the same tag when it is masked), `.env`, the files in the secrets folder and your [connector files](configuration.md#your-own-connectors) (the `*.py` files directly in the folder that Docker Compose mounts for them: `selfhost/connectors/`, or the one `CONNECTORS_DIR` or your `compose.override.yaml` names; links are not followed). It reads the file again to check it, and never replaces an older one. The exit status is 0 when the backup is complete, 1 when there is none, and **3 when the file was written but something is missing in it**, such as a recording that is no longer on the disk. It then says what.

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
