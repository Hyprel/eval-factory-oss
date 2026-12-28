# Self-hosting guides

Everything about running Eval Factory on your own machine or server. New here? Start with the [quick start](../../README.md#quick-start).

| Guide | What is in it |
|---|---|
| [Install and run](install.md) | Requirements, building from source, installing without internet, the first sign-up, HTTPS and proxies, roles, upgrading, health checks |
| [Conversations](conversations.md) | The demo project, the example calls, sending your own, API key types |
| [Configuration](configuration.md) | Feature switches, your own Postgres, secrets in files, connectors, private networks, S3 and Google Cloud Storage |
| [Data and backups](backup.md) | Where data lives, backing up while it runs, restoring, moving to a new machine |

More detail:

- [Network](../network.md): every outside address Eval Factory can call, why, and how to turn it off
- [Writing a connector](../backend/hyprel_ingest.md): pull conversations from your own database or warehouse
- [What `doctor` checks](../backend/app/doctor.md)
- [`.env.example`](../../.env.example): every setting, with a short explanation
