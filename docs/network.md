# The network around Eval Factory

What the server may call, how it gets there, and every outside address it can use. The code is `backend/app/outbound.py` (proxy, certificates), `backend/app/netguard.py` and `backend/app/private_hosts.py` (which addresses are allowed).

A bad value in any of these settings stops the backend with one line that names the setting and the fix. An empty value means unset.

## Private addresses: `ALLOWED_PRIVATE_HOSTS`

Four things people enter make the server call an address: a credential's base URL, a Jira site, an alert webhook, and a recording link. These may point at the public internet only, so that nobody can use the server to reach its neighbours. `ALLOWED_PRIVATE_HOSTS` lists the exceptions, separated by commas:

| Entry | Opens |
|---|---|
| `llm.corp.example` | That name, on every port, at whatever private address it has. Not the names under it |
| `llm.corp.example:8000` | That name on that port |
| `10.20.0.5`, `[fd12::5]:443` | That address |
| `10.20.0.0/24`, `10.20.0.0/24:8000` | Every address in the range, and every name that resolves into it |
| `127.0.0.1:11434` | A program beside the backend, in the same container or pod. Loopback needs one IP and a port |

Ranges must lie inside `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`, `100.64.0.0/10` or `fc00::/7`. Wildcards are not supported.

Always blocked, whatever the list says:

- the cloud metadata servers (`169.254.169.254` and the others) and every link-local address
- Eval Factory's own services: the names `auth`, `backend`, `postgres`, `sandbox` and `web`, the addresses they have now, and the addresses in `AUTH_URL`, `SANDBOX_URL` and `DATABASE_URL` on their ports
- loopback, except an entry like the last one above
- multicast and reserved addresses

Naming one of these in the list stops the start. When a listed range merely covers one, it stays blocked, and so does a listed name that resolves to one. On Kubernetes, prefer names or single addresses to a range that covers your pods.

The server connects to the exact address it checked, so a DNS answer that changes afterwards has no effect. Through a company proxy see the table below. Redirects are not followed, except for recording links, where every hop is checked again. The model SDKs work under the same rules.

**A public model address must be `https://`.** A credential's base URL and `CUSTOM_OPENAI_BASE_URL` get the API key and the conversations, so plain `http://` is accepted only when every address of the host is private and the server may call it. This is checked when the credential is saved and again at every call, also with `ALLOW_PRIVATE_PROVIDER_URLS=true`. A name that this server cannot look up, because only the company proxy knows it, needs `https://` even when it is listed: nothing here can tell that it is private. A public `http://` address in `CUSTOM_OPENAI_BASE_URL` is not used, and the log says so at start.

`ALLOW_PRIVATE_PROVIDER_URLS=true` opens private addresses to base URLs and webhooks: **every** private address can then be called, the metadata server included. It still works but is not recommended. Recording links follow the list only.

## Company proxy: `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`

`HTTPS_PROXY` is for `https://` and `wss://` addresses and `HTTP_PROXY` for `http://` ones. Set `HTTPS_PROXY` at least: every provider is called over https. Write `http://proxy.corp.example:3128`, always with `http://` or `https://`, and with `user:password@` in front of the host if needed and special characters percent-encoded. SOCKS is not supported and `ALL_PROXY` is not read.

`NO_PROXY` takes names (which include everything under them), IPs, CIDR ranges, each with an optional port, or `*`. The storage libraries read the same setting with small differences: use a name, not a range, for a private S3 store.

| Calls | Through the proxy |
|---|---|
| Providers, model SDKs, the voice websocket, webhooks, recording links, Google Cloud Storage, S3, Langfuse, Google and Microsoft sign-in | Yes |
| Backend to sign-in service, backend to metric sandbox | Never, whatever the settings: they carry session cookies and tokens |
| The database | Never |
| Cloud metadata servers, for the machine's own storage credentials | Never |
| A base URL, webhook or recording link that resolves to a private address | Never. If the list allows it, it is called directly |

A proxy looks names up by itself, and its answer may differ from the one the server checked. So for a base URL, webhook or recording link:

| The host | What the proxy is asked for |
|---|---|
| Resolves to a private address from here | Nothing. If the list allows it, it is called directly |
| Is in `ALLOWED_PRIVATE_HOSTS` | Its name, on the ports the entry allows, http included (not for a model address, which then needs https) |
| Is one of OpenAI, Anthropic, OpenRouter, Groq, Kore.ai or Sarvam | Its name, https on port 443 only |
| Is anything else | The IP address the server checked, https on port 443 only. The name is still used for TLS and the request |
| Is anything else, and cannot be looked up here or has only an IPv6 address | Nothing: refused |

- **A proxy that filters by name**, or refuses addresses, turns the fourth kind down. Add those hosts to `ALLOWED_PRIVATE_HOSTS`, for example `hooks.slack.com:443`. Do the same on a network where only the proxy can look up outside names.
- **Listing a host means trusting its name**: the proxy decides where it leads. List hosts you know, not ones that others control.
- **Configure the proxy to refuse private destinations** all the same. That protects listed names as well, and everything else that uses the proxy.
- A proxy that opens TLS itself must check the certificates of the servers it calls. The server only sees the proxy's certificate and cannot tell.

Fixed provider addresses in the code (ElevenLabs, Vapi, Bolna, storage) go by name.

## Company certificates: `EXTRA_CA_FILE`

A PEM file with one or more certificate authorities. They are trusted in addition to the public ones, for every call the backend makes, and for Google and Microsoft sign-in (Compose passes the file on as `NODE_EXTRA_CA_CERTS`). The database is separate: it uses `DATABASE_CA_FILE` only. There is no setting to turn certificate checks off.

In Compose, put the file in the secrets folder and set `EXTRA_CA_FILE=/run/voice-bench/<file name>`. The backend combines it with the public authorities in `ca-bundle.pem` in its data folder at each start.

When running the sign-in service without Compose, set `NODE_EXTRA_CA_CERTS=<the file>`, and `NODE_USE_ENV_PROXY=1` beside the proxy settings. This needs Node 22.21 or newer.

## Every outside address

Nothing is called until its reason applies: a fresh install with no keys calls none of these.

| Address | Why | How to turn it off |
|---|---|---|
| `api.openai.com` | Scoring and other model calls with an OpenAI key | Add no OpenAI key, or give the key another base URL |
| `api.anthropic.com` | The same with an Anthropic key | Add no Anthropic key, or give the key another base URL |
| `openrouter.ai` | The same with an OpenRouter key | Add no OpenRouter key, or give the key another base URL |
| `api.groq.com` | The same with a Groq key | Add no Groq key, or give the key another base URL |
| `aiplatform.googleapis.com` (also as `<location>-aiplatform.googleapis.com`), `aiplatform.us.rep.googleapis.com`, `aiplatform.eu.rep.googleapis.com`, `oauth2.googleapis.com` | The same with a Google Vertex AI service-account key; the second trades the key for a short-lived token (or the key file's own `token_uri`) | Add no Vertex AI key |
| The base URL of a credential, or `CUSTOM_OPENAI_BASE_URL` | Your own model endpoint | Remove the credential |
| `api.elevenlabs.io` | Transcribing uploaded audio, sync, and test calls (https and wss) | Add no ElevenLabs key |
| `api.deepgram.com` | Transcribing uploaded or pulled audio when the project has a Deepgram key and no ElevenLabs key. Test suites run as voice, with a Deepgram key: turning speech into text and speaking a line. Behind a proxy that filters by name, add `api.deepgram.com:443` to `ALLOWED_PRIVATE_HOSTS` | Add no Deepgram key and leave `DEEPGRAM_API_KEY` empty, or run test suites as chat or with offline voice |
| `api.cartesia.ai` | Test suites run as voice, with a Cartesia key: speaking a line. Behind a proxy that filters by name, add `api.cartesia.ai:443` to `ALLOWED_PRIVATE_HOSTS` | Add no Cartesia key and leave `CARTESIA_API_KEY` empty, or run test suites as chat or with offline voice |
| `api.vapi.ai` | Sync from Vapi | Add no Vapi key, or leave the `sync` feature off |
| `api.bolna.ai`, `api.bolna.dev` | Sync from Bolna, and its recordings | Add no Bolna key, or leave `sync` off |
| `agents.kore.ai`, or the host on the credential | Sync from Kore.ai | Add no Kore.ai key, or leave `sync` off |
| `apps.sarvam.ai` | Sync from Sarvam | Add no Sarvam key, or leave `sync` off |
| `api.mypurecloud.com`, `login.mypurecloud.com`, `api.mypurecloud.ie`, `login.mypurecloud.ie`, `api.mypurecloud.de`, `login.mypurecloud.de`, `api.mypurecloud.jp`, `login.mypurecloud.jp`, `api.mypurecloud.com.au`, `login.mypurecloud.com.au`, `api.aps1.pure.cloud`, `login.aps1.pure.cloud`, `api.apne2.pure.cloud`, `login.apne2.pure.cloud`, `api.cac1.pure.cloud`, `login.cac1.pure.cloud`, `api.euw2.pure.cloud`, `login.euw2.pure.cloud`, `api.mec1.pure.cloud`, `login.mec1.pure.cloud`, `api.sae1.pure.cloud`, `login.sae1.pure.cloud`, `api.usw2.pure.cloud`, `login.usw2.pure.cloud`, `api.use2.us-gov-pure.cloud`, `login.use2.us-gov-pure.cloud`, and the transcript and recording links Genesys answers with | The Genesys Cloud CX pull connector (`selfhost/connectors/genesys_cloud.py`): signing in, listing calls, reading transcripts, recordings and queue names. Only the region a source names is called. On a hardened server the connector calls public addresses only, and directly: not through a company proxy | Set up no Genesys Cloud source, or leave the `sources` feature off |
| `api.github.com` | With a GitHub token from Settings → Integrations: listing repositories, branches and folders, and reading the files of the repository an agent names, at one commit. Behind a proxy that filters by name, add `api.github.com:443` to `ALLOWED_PRIVATE_HOSTS` | Add no GitHub token, or leave the `loop` feature off |
| Your Jira site, the address entered under Settings → Integrations (Jira Cloud or Data Center) | Listing projects, issue types and boards, and filing a ticket when an admin asks. `https://`, or plain `http://` to a private address the list allows | Add no Jira connection, or leave the `loop` feature off |
| Recording links | Copying a recording that a platform or an API caller sent as a link. The host is in the link, often a storage service | Send audio files instead of links |
| Webhook addresses, for example `hooks.slack.com` | Alerts you set up | Leave the `alerts` feature off, or set no webhook on an alert |
| `storage.googleapis.com`, `oauth2.googleapis.com`, `metadata.google.internal` | Recordings in Google Cloud Storage, and signing in to it | Leave `RECORDINGS_BUCKET` empty |
| `s3.<region>.amazonaws.com` or `S3_ENDPOINT_URL`, and AWS's credential services | Recordings in S3 | Leave `RECORDINGS_BUCKET` empty |
| `cloud.langfuse.com`, or `LANGFUSE_HOST` | Traces of Eval Factory's own model calls: names, timings and token counts | Off unless both Langfuse keys are set |
| `accounts.google.com`, `oauth2.googleapis.com`, `www.googleapis.com` | Google sign-in | Off unless `GOOGLE_CLIENT_ID` is set |
| `login.microsoftonline.com`, `graph.microsoft.com` | Microsoft sign-in | Off unless `MICROSOFT_CLIENT_ID` is set |
| `huggingface.co` and its download hosts | The embedding model of the `insights` preview | Off in Compose (`HF_HUB_OFFLINE=1`); `INCLUDE_INSIGHTS_MODEL=true` downloads it when the image is built |
| `<team>.cloudflareaccess.com` | Signing keys of Cloudflare Access, only when an operator puts it in front | Off unless both `CF_ACCESS_` settings are set. Self-hosting needs neither |

`doctor` ([its page](backend/app/doctor.md)) runs a piece of metric code that tries to open connections to `1.1.1.1`, `2606:4700:4700::1111` and `169.254.169.254`, to look up `example.com`, and to ask `8.8.8.8` for that name. In a sound install none of it leaves the machine. With the sandbox service that code cannot open a socket at all, so this says nothing about the sandbox container's own network, and `doctor` answers that the network was not tested.

The usage reporting of the libraries inside (Hugging Face, Better Auth) is switched off in code. The app's pages load nothing from other hosts.

Building the images also downloads from Docker Hub, `ghcr.io`, PyPI and the npm registry.

`tests/test_outside_hosts.py` fails when the code of the backend or the sign-in service names an outside host that this page does not.
