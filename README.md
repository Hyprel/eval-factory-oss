<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
  <img alt="Eval Factory" src="docs/assets/logo-light.svg" width="360">
</picture>

### Find out where your voice and chat agents fail, and why

Eval Factory OSS scores every conversation your AI agents have against checks you choose,<br>
and shows the exact line where each one went wrong. Open source, on your own servers.

[![License: MIT](https://img.shields.io/badge/license-MIT-3b5bdb)](LICENSE)
[![Self-hosted](https://img.shields.io/badge/self--hosted-Docker%20Compose-3b5bdb?logo=docker&logoColor=white)](#quick-start)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3b5bdb?logo=python&logoColor=white)](pyproject.toml)
[![GitHub stars](https://img.shields.io/github/stars/Hyprel/eval-factory-oss?color=3b5bdb&logo=github)](https://github.com/Hyprel/eval-factory-oss/stargazers)

[**Quick start**](#quick-start) · [**Features**](#features) · [**Send conversations**](#send-your-own-conversations) · [**Guides**](docs/self-hosting/README.md) · [**Contributing**](CONTRIBUTING.md) · [**Report a bug**](https://github.com/Hyprel/eval-factory-oss/issues)

</div>

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/conversation-dark.png">
  <img alt="A scored call. The timeline marks three failures, the transcript highlights the sentence that broke the rules, and the panel on the right explains why." src="docs/assets/conversation-light.png">
</picture>

<p align="center"><sub>A clinic's agent tells a caller it is open on Sunday. Its own tool had just said "closed". From the built-in demo project; every call in it is synthetic.</sub></p>

## Why Eval Factory?

Voice agents rarely crash. They skip the identity check, promise a refund that does not exist, or read out the wrong opening hours, and the call still ends politely. Listening to a handful of recordings does not find that.

- **Every conversation is scored**, not a sample.
- **Failures come with evidence:** the quote, the moment in the call and the reason.
- **Your rules, not a generic score.** Start from 77 ready-made metrics, then edit the prompt, the code or the pass rule.
- **Your data stays with you.** It runs on your servers, and personal data in transcripts is masked before it is stored or sent to a model.

## Quick start

You need [Docker](https://docs.docker.com/get-docker/) with Compose and `buildx` (Docker Desktop has both), 8 GB of memory, and 10 GB of disk.

```sh
git clone https://github.com/Hyprel/eval-factory-oss.git
cd eval-factory-oss
cp .env.example .env
echo 'COMPOSE_FILE=compose.yaml:selfhost/compose.build.yaml' >> .env

docker compose build backend auth web sandbox    # a few minutes, the first time
docker compose up -d
```

When `docker compose ps` shows every service as healthy:

1. Open **http://localhost:8080** and create the first account. It becomes the admin.
2. Choose **Explore a demo project**: 94 synthetic calls, already scored. It needs no AI key and costs nothing.
3. To score your own calls, add a model key under **Settings → Credentials**, or set one in `.env`, such as `OPENAI_API_KEY`.

> [!NOTE]
> Ready-made images arrive with version 0.1.0. Until then, build from source as above. [Install and run](docs/self-hosting/install.md) covers HTTPS, servers without internet, and upgrades.

## Features

<table>
<tr>
<td width="50%" valign="top">

### See what is failing

Pass rates by day, agent and metric, with the failing conversations one click away.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/overview-dark.png">
  <img alt="The overview: 94 conversations, a 63% pass rate, a daily chart and a table of agents" src="docs/assets/overview-light.png">
</picture>

</td>
<td width="50%" valign="top">

### Start from 77 metrics

Outcome, accuracy, compliance, contact-centre QA, Indian languages and more. Each is a prompt or Python code you can edit.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/metric-library-dark.png">
  <img alt="The metric library, with LLM and code metrics grouped by category" src="docs/assets/metric-library-light.png">
</picture>

</td>
</tr>
</table>

### Test before you release

Simulated customers talk to your agent, by chat or voice, and every conversation gets a verdict. Give each one a goal or a script, a persona such as *terse*, *hesitant* or *adversarial*, and the statements that must hold.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/test-suite-dark.png">
  <img alt="A test suite for a clinic's agent with four cases, each with its own persona and checks" src="docs/assets/test-suite-light.png">
</picture>

### And the parts you need in production

| Feature | What you get |
|---|---|
| **LLM judges and code metrics** | Pass or fail, scores, numbers and labels, each with your own pass rule |
| **Any model** | OpenAI, Anthropic, OpenRouter, Groq, Vertex AI, or any OpenAI-compatible server such as Ollama or vLLM |
| **PII masking** | On by default for transcripts, before they are stored or sent to a model, with settings for each project. Audio recordings are not masked |
| **Pull from your own systems** | One Python file reads your database or warehouse. [Write a connector](docs/backend/hyprel_ingest.md) |
| **Sandboxed metric code** | No network, no secrets, a read-only file system, and one process per rule |
| **Teams** | Projects, admins and viewers, invitations, and separate send-only API keys |
| **Your infrastructure** | Your own Postgres, S3 or Google Cloud Storage, a company proxy, or no internet at all |
| **Operations** | [Back up](docs/self-hosting/backup.md) the database and recordings while it runs, and a `doctor` command that says what is wrong and how to fix it |

## Send your own conversations

Create an **Ingest** key under **Settings → API keys**, then send a transcript when a call ends:

```sh
curl http://localhost:8080/api/v1/calls/add \
  -H "X-API-Key: $EVAL_FACTORY_KEY" \
  -F external_id=call-1042 \
  -F duration_s=9 \
  -F 'transcript=[
    {"role": "agent",  "content": "Thanks for calling. How can I help?",    "start_time": 0.4, "end_time": 2.6},
    {"role": "caller", "content": "Can you move my appointment to Friday?", "start_time": 3.1, "end_time": 5.4},
    {"role": "agent",  "content": "Done. You are booked for Friday at 10.", "start_time": 6.2, "end_time": 9.0}
  ]'
```

It appears under **Conversations** and is scored in the background with the metrics you installed. Sending the same `external_id` again updates it instead of adding a copy.

Want more to look at first? [Load 20 example calls](docs/self-hosting/conversations.md#load-the-example-calls) and let your own model score them.

## How it works

```mermaid
flowchart LR
  A["Your agents"] -->|API| M["Mask<br/>personal data"]
  D[("Your database")] -->|connector| M
  T["Simulated<br/>customers"] --> M
  M --> S["Store"]
  S --> Q["Score"]
  Q <-->|judge prompts| L["Your LLM"]
  Q <-->|metric code| X["Sandbox<br/>no network"]
  Q --> R["Verdicts,<br/>quotes, reasons"]
  R --> U["Dashboard"]
```

A FastAPI backend and a React app, with Postgres for the workspace and job queue, ClickHouse for conversations and results, and three background workers. Only the web server publishes a port. [How it runs](docs/self-hosting/install.md#how-it-runs) describes each service.

## Guides

| Guide | What is in it |
|---|---|
| [**Install and run**](docs/self-hosting/install.md) | Networks and HTTPS, proxies, roles, offline installs, upgrades, health checks |
| [**Conversations**](docs/self-hosting/conversations.md) | The demo, example calls, the API and its keys |
| [**Configuration**](docs/self-hosting/configuration.md) | Features, your own Postgres, secrets, connectors, recordings storage |
| [**Data and backups**](docs/self-hosting/backup.md) | Where data lives, backing up, restoring |
| [**Network**](docs/network.md) | Every outside address it can call, and how to turn each one off |

## What is next

These are in the code as unsupported previews. Turn them on with `FEATURES=all`, and expect rough edges:

- Sync and webhooks for Vapi, ElevenLabs and Bolna
- Alerts when a pass rate drops
- OpenTelemetry traces
- Expert review notes, and insights across conversations
- A loop that groups failures into issues and proposes prompt fixes

## Contributing

Bug reports, ideas and fixes are welcome. [Open an issue](https://github.com/Hyprel/eval-factory-oss/issues) to start, and see [CONTRIBUTING.md](CONTRIBUTING.md) for running the tests and how changes land. If Eval Factory is useful to you, a star helps other people find it.

Found a security problem? Please report it privately, as [SECURITY.md](SECURITY.md) describes.

## License

[MIT](LICENSE). The bundled `piimask` package is [Apache 2.0](packages/piimask/LICENSE).
