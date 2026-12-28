# Who may call which route (`permissions.py`)

Every route the app serves has exactly one **kind**, listed in `ROUTES` in `backend/app/permissions.py`. One middleware reads
that table, finds out who is calling, and refuses before the request body is read. Routes do not check roles themselves.

| Kind | Who gets in |
| --- | --- |
| `PUBLIC` | anyone: health, the feature list, the page and its assets (and `/docs` on a developer machine) |
| `AUTH` | `/api/auth/*`: passed to the sign-in service, which decides |
| `HOOK` | a platform's webhook: the route checks its own token, signature or key |
| `WHOAMI` | `GET /auth/me`: any API key, a signed-in admin or viewer |
| `INGEST` | an Ingest or Admin key, a signed-in admin: adding a conversation, observe, OTLP traces |
| `READ` | GET only: an Admin key, a signed-in admin or viewer |
| `ADMIN` | an Admin key, a signed-in admin: everything that is not a GET, the server's logs, and the list of agents on a connected platform |
| `HUMAN_ADMIN` | a signed-in admin, never a key: API keys, credentials, webhook addresses and secrets, the demo project, how long conversations are kept |

The roles are `admin` and `viewer` (`enums.Role`), stored by the sign-in service. Any other value, an empty one included, gets 403
everywhere. The session is looked up on every request, so a changed or removed role counts on the next one.

| Answer | When |
| --- | --- |
| 401 | not signed in, or a key nobody has |
| 403 `Viewers can only look. Ask an admin to make this change.` | a viewer, on a route for admins |
| 403 naming the key type | a key of the wrong type |
| 409 | a write from a tab that shows another project than the session's (`X-Project-Id`) |
| 404, 405 | no route has this path, or this method: the router answers as before |

## Adding a route

Add its line to one kind, as the router spells it (`GET /api/v1/things/{thing_id}`). Without it the app does not start:
`permissions.check` runs at the end of `main.py` and names the route. Then:

- A GET that a viewer may open is `READ`, and must not write to the database for the caller. Leave the write to a background
  job, the loop's sweep or an admin's action.
- One GET writes for a viewer: playing a recording (`/calls/{id}/recording` or `/audio`, `/recording/peaks`) stores the platform's audio
  first when the background fetch has not. The player asks for many byte ranges, so streaming without storing would download
  the whole file from the platform for each. Only the conversation's recording path and its `recording_source` change.
- A GET that returns a secret, or a token that works as one, is `HUMAN_ADMIN`. When only one field is secret, leave that field out for
  viewers (`GET /alerts` shows them the host of the webhook address only).
- Take the caller with `p: Principal = Depends(current)`. It refuses to work when the check did not run for this route.
- A route outside sign-in is a `HOOK` that authenticates itself, and is also listed in `cf_access.WEBHOOKS`.

`tests/test_permissions.py` calls every mounted route as every kind of caller, and checks that a refused call changes no row
and that a viewer's GETs write nothing. It reads the live routes, so a new one is covered without a new test.

## How the route is found

The middleware asks the app's own routes, in their order and with their own matching (`answering`), which one answers the
request. There is no path prefix to get out of step with the router: an encoded path, a feature that is off or a mounted
folder comes out as it does in the router. Headers such as `X-HTTP-Method-Override` are not read. As a second lock, `current`
compares the route the middleware checked with the one that is running.

Order, outermost first: Cloudflare Access, `Cache-Control: no-store`, CORS, telemetry, permissions, routes. So a preflight
needs no sign-in, and a refused action is in the system log under its route's name.

## Projects

An admin's first request in a new organization makes its project (`deps.project_for`). A viewer's request never makes, links or
renames one; before an admin has opened the project a viewer gets 403.

## API keys

`api_keys.scope` is `ingest` (the default) or `admin`. Keys made before scopes existed are `admin`. `POST /api-keys` takes `scope`,
and only a signed-in admin can call it: a key never makes another key. `last_used_at` changes only when the key was let in.

An Ingest key sits in other people's systems, so what it can do to a stored conversation is narrow, on `/calls/add`, both
observe routes, the Vapi webhook and the OTLP routes alike (`Principal.intake_only`):

- It may send again what came through the intake API (`call_logs.intake`), and a new transcript replaces the old one. Any
  other conversation (from a sync, a platform's webhook, a test call, the loop or the demo) answers 409 in one fixed sentence.
- It reads nothing back: `/calls/add` answers the id, `external_id`, status, `has_recording` and perhaps a warning.
- The agent of a conversation and a recording already there stay. A warning says so, instead of an error, so a retry works.
- A trace leaves its conversation only while that is still filed under the trace's own id (a session id that arrived late).

`call_logs.intake` becomes false once anything but the intake API writes the conversation. For one stored before the column
existed, `calls.from_intake` goes by its source; those from Vapi and ElevenLabs could be a sync's and are refused.
Admin keys and signed-in admins are not limited.

## Plain HTTP

- `ALLOW_INSECURE_HTTP=true` (only with `ENV=selfhost`) lets `APP_URL` and `CORS_ORIGINS` be `http://` on any host. Without it a
  self-hosted server starts on http for `localhost` only. The sign-in service reads the same setting, and both take `1`,
  `true`, `yes` and `on` for yes and anything else for no.
- `GET /api/v1/features` answers `insecure_http: true` when `APP_URL` is http and not this machine; the app warns admins.
- Every answer under `/api/`, `/v1/` and `/observability/` carries `Cache-Control: no-store` unless its route sets another.
- `COOKIE_PREFIX` is read by the sign-in service only; the backend passes cookies through.
