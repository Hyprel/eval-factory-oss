#!/usr/bin/env python3
# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Load the example calls into a running Eval Factory.

    python3 selfhost/load_examples.py --api-key <key>              # an Admin key: Settings -> API keys
    VOICE_BENCH_API_KEY=<key> python3 selfhost/load_examples.py --url https://bench.example.com

Each file in examples/calls/ is one conversation, posted to POST /api/v1/calls/add (multipart form, header X-API-Key).
The files' fields are that endpoint's form fields; `description` and `expected_issues` are notes for people and are
not sent. Loading again updates the same conversations (same external_id) instead of adding copies.

The key must be of type Admin, because the script creates agents. With --no-agents an Ingest key is enough.

Each business in the examples has an agent in examples/agents/ with its instructions, which the judge scores its calls
against. The first load creates those agents and links the calls to them; an agent of that name already in the project
is used as it is. --agent-id links every call to one agent of yours instead; --no-agents links none.

By default the start times are moved so the newest call started an hour ago and the rest keep their spacing, so they
show up in the Overview's recent range. --keep-dates sends the dates in the files. Python 3.9+, standard library only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

FIELDS = ("external_id", "transcript", "duration_s", "ended_reason", "customer_number", "metadata",
          "dynamic_variables", "started_at")
DEFAULT_DIR = Path(__file__).resolve().parent / "examples" / "calls"


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def multipart(fields: dict[str, str]) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts = []
    for name, value in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n')
    parts.append(f"--{boundary}--\r\n")
    return "".join(parts).encode("utf-8"), f"multipart/form-data; boundary={boundary}"


def form_fields(call: dict, shift: timedelta, agent_id: int | None, evaluate: bool) -> dict[str, str]:
    out: dict[str, str] = {}
    for name in FIELDS:
        if name not in call or call[name] is None:
            continue
        value = call[name]
        if name == "started_at":
            value = (parse_time(value) + shift).astimezone(timezone.utc).isoformat()
        out[name] = json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value)
    if agent_id is not None:
        out["agent_id"] = str(agent_id)
    out["evaluate"] = "true" if evaluate else "false"
    return out


def post(url: str, api_key: str, fields: dict[str, str]) -> dict:
    body, content_type = multipart(fields)
    req = urllib.request.Request(url, data=body, method="POST",
                                 headers={"X-API-Key": api_key, "Content-Type": content_type, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read() or b"{}")


def problem(exc: urllib.error.HTTPError) -> str:
    return f"HTTP {exc.code} {exc.read().decode('utf-8', 'replace')[:300]}"


def agent_ids(url: str, api_key: str, folder: Path) -> dict[str, int]:
    """{group: agent id} for the agent files in `folder`, creating the agents the project does not have yet. A call
    belongs to the group its file name starts with (clinic-01-... to "clinic")."""
    def ask(method: str, body: dict | None = None):
        req = urllib.request.Request(url.rstrip("/") + "/api/v1/agents", method=method,
                                     data=None if body is None else json.dumps(body).encode("utf-8"),
                                     headers={"X-API-Key": api_key, "Content-Type": "application/json", "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read())

    files = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(folder.glob("*.json"))]
    if not files:
        return {}
    have = {a["name"]: a["id"] for a in ask("GET")}
    out = {}
    for agent in files:
        name = agent["name"]
        if name not in have:
            have[name] = ask("POST", {k: agent[k] for k in ("name", "language", "description")})["id"]
            print(f"ok   agent {name}")
        out[agent["group"]] = have[name]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Load the example calls into a running Eval Factory.")
    ap.add_argument("--url", default=os.environ.get("VOICE_BENCH_URL", "http://localhost:8080"),
                    help="the app's address (default: $VOICE_BENCH_URL or http://localhost:8080)")
    ap.add_argument("--api-key", default=os.environ.get("VOICE_BENCH_API_KEY", ""),
                    help="an API key of type Admin from Settings -> API keys (default: $VOICE_BENCH_API_KEY)")
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR, help=f"folder of call files (default: {DEFAULT_DIR})")
    ap.add_argument("--agent-id", type=int, default=None, help="attach every call to this agent (optional)")
    ap.add_argument("--no-agents", action="store_true", help="do not create the example agents or link calls to them")
    ap.add_argument("--no-evaluate", action="store_true", help="store the calls without scoring them")
    ap.add_argument("--keep-dates", action="store_true", help="send the start times in the files unchanged")
    args = ap.parse_args()

    if not args.api_key:
        ap.error("an API key is required: --api-key or VOICE_BENCH_API_KEY (create one of type Admin under Settings -> API keys)")
    files = sorted(args.dir.glob("*.json"))
    if not files:
        ap.error(f"no .json files in {args.dir}")
    calls = [(f, json.loads(f.read_text(encoding="utf-8"))) for f in files]

    shift = timedelta(0)
    starts = [parse_time(c["started_at"]) for _, c in calls if c.get("started_at")]
    if starts and not args.keep_dates:
        shift = (datetime.now(timezone.utc) - timedelta(hours=1)) - max(starts)

    endpoint = args.url.rstrip("/") + "/api/v1/calls/add"
    failed = 0
    try:
        agents = {} if args.no_agents or args.agent_id is not None else agent_ids(args.url, args.api_key, args.dir.resolve().parent / "agents")
        for path, call in calls:
            agent_id = args.agent_id if args.agent_id is not None else agents.get(path.name.split("-")[0])
            try:
                made = post(endpoint, args.api_key, form_fields(call, shift, agent_id, not args.no_evaluate))
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403):
                    raise
                failed += 1
                print(f"FAIL {path.name}: {problem(exc)}", file=sys.stderr)
                continue
            print(f"ok   {path.name} -> conversation {made.get('id')} ({made.get('status', '')})")
    except urllib.error.HTTPError as exc:
        print(f"FAIL {problem(exc)}", file=sys.stderr)
        if exc.code in (401, 403):
            print("The API key was refused. Create one of type Admin under Settings -> API keys.", file=sys.stderr)
        return 1
    except urllib.error.URLError as exc:
        print(f"Cannot reach {args.url}: {exc.reason}. Is Eval Factory running?", file=sys.stderr)
        return 1
    print(f"{len(calls) - failed} of {len(calls)} calls loaded into {args.url}.")
    if not args.no_evaluate and failed < len(calls):
        print("Scoring runs in the background; results appear under Conversations in a minute or two.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
