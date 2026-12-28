# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Build backend/app/demo_project.json, the demo project a self-hosted server can load (backend/app/demo_project.py).

The calls and agents come from selfhost/examples and selfhost/demo; the results come from a running Eval Factory that
scored them. In an empty project there, with an AI key and an API key:

    uv run python scripts/build_demo_project.py --load-url http://localhost:8080 --api-key <key>   # add --group asha for one agent
    uv run python scripts/build_demo_project.py --from-url http://localhost:8080 --api-key <key>   # once all are scored

--from-url prints what each call should have got next to what it got, and stops without writing when a call is missing,
not finished, or no longer what the files say. --no-scores writes the file without results. The same input always gives
the same bytes. `description`, `expected_issues` and `borderline` in the call files are notes for people and are not
put in the built file.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app import demo_project
from app.demo_project import STARTERS
from app.eval.verdict import call_outcome
from app.transcript import normalize

SELFHOST = ROOT / "selfhost"
START_CALL = "example-clinic-02-wrong-hours"
EXAMPLE_DAYS = 14  # the examples, which have dates, are spread over this many days
AGENT_FIELDS = ("group", "name", "language", "description")
CALL_FIELDS = ("external_id", "days_ago", "time", "duration_s", "ended_reason", "customer_number", "metadata", "dynamic_variables", "transcript")
STORED_FIELDS = ("duration_s", "ended_reason", "customer_number", "metadata", "dynamic_variables")  # sent and stored unchanged
NOTES = ("description", "expected_issues", "borderline")
SCORE_FIELDS = ("status", "value", "passed", "explanation", "evidence", "details", "latency_ms")


class Problem(Exception):
    """Why nothing was written."""


def stop(problems: list[str]) -> None:
    if problems:
        raise Problem("\n  ".join(["Not done:", *problems]))


# the files


def spread(calls: list[dict[str, Any]]) -> None:
    """Replace `started_at` by days_ago and time (UTC): the calls keep their order and time of day, over EXAMPLE_DAYS."""
    calls.sort(key=lambda c: c["started_at"])
    later: Optional[dict[str, Any]] = None
    for i in reversed(range(len(calls))):
        c = calls[i]
        c["time"] = datetime.fromisoformat(c.pop("started_at")).astimezone(timezone.utc).strftime("%H:%M")
        c["days_ago"] = EXAMPLE_DAYS - i * EXAMPLE_DAYS // len(calls)
        if later:  # not after the next call: on its day only when earlier in the day
            c["days_ago"] = max(c["days_ago"], later["days_ago"] + (c["time"] >= later["time"]))
        later = c


def read_sources(folder: Path = SELFHOST) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(agents, calls) of the examples and the demo, each call with its `group` and its notes."""
    agents: list[dict[str, Any]] = []
    calls: list[dict[str, Any]] = []
    problems: list[str] = []
    for source, prefix in (("examples", "example"), ("demo", "demo")):
        agents += [json.loads(f.read_text(encoding="utf-8")) for f in sorted((folder / source / "agents").glob("*.json"))]
        found = []
        for f in sorted((folder / source / "calls").glob("*.json")):
            call = {**json.loads(f.read_text(encoding="utf-8")), "group": f.name.split("-")[0]}
            if call.get("external_id") != f"{prefix}-{f.stem}":
                problems.append(f"{f.name}: external_id must be {prefix}-{f.stem}")
            if source == "examples" and "started_at" not in call:
                problems.append(f"{f.name}: no started_at")
            found.append(call)
        stop(problems)
        if source == "examples":
            spread(found)
        calls += found
    for c in calls:
        fields = set(c) - {"group"}
        if missing := set(CALL_FIELDS) - fields:
            problems.append(f"{c['external_id']}: no {', '.join(sorted(missing))}")
        if unknown := fields - set(CALL_FIELDS) - set(NOTES):
            problems.append(f"{c['external_id']}: unknown field {', '.join(sorted(unknown))}")
        if "expected_issues" not in c:
            problems.append(f"{c['external_id']}: no expected_issues")
    stop(problems)
    return agents, sorted(calls, key=lambda c: c["external_id"])


def problems_in(data: dict[str, Any]) -> list[str]:
    """What is wrong with a built file, or nothing. A file without results is right too; one with some is not."""
    out: list[str] = []
    groups = [a["group"] for a in data["agents"]]
    ids = [c["external_id"] for c in data["calls"]]
    names = [a["name"] for a in data["agents"]]
    for what, values in (("group", groups), ("agent name", names), ("external_id", ids)):
        out += [f"{what} {v} is used more than once" for v in sorted({v for v in values if values.count(v) > 1})]
    out += [f"agent {g} has no calls" for g in groups if g not in {c["group"] for c in data["calls"]}]
    if data["start_call"] not in ids:
        out.append(f"start_call {data['start_call']} is not one of the calls")
    scored = any(c["scores"] for c in data["calls"])
    if scored and not data["judge"]:
        out.append("results without the name of the judge model")
    if scored and any(c["external_id"] == data["start_call"] and c["success"] is not False for c in data["calls"]):
        out.append(f"start_call {data['start_call']} did not fail, and it is the example of a failed call")
    for c in data["calls"]:
        name = c["external_id"]
        if c["group"] not in groups:
            out.append(f"{name}: no agent for group {c['group']}")
        try:
            demo_project.call_start(c["days_ago"], c["time"], "UTC", datetime.now(timezone.utc))
        except (TypeError, ValueError):
            out.append(f"{name}: days_ago must be a number and time HH:MM")
        else:
            if not 1 <= c["days_ago"] <= 29:
                out.append(f"{name}: days_ago must be 1 to 29")
        turns = c["transcript"]
        if [(t["role"], t["content"]) for t in normalize(turns)] != [(t.get("role"), t.get("content")) for t in turns]:
            out.append(f"{name}: the app would drop or rewrite a turn (an unknown role or an empty text)")
        if not any(t.get("role") in ("agent", "caller") for t in turns):
            out.append(f"{name}: nobody speaks in the transcript")
        if scored and [s["metric"] for s in c["scores"]] != list(STARTERS):
            out.append(f"{name}: needs one result of each starter metric, in their order")
            continue
        rows = [{"metric_id": s["metric"], "eval_type": STARTERS[s["metric"]]["eval_type"], **s} for s in c["scores"]]
        if (c["success"], c["unscored"]) != call_outcome(rows, set(STARTERS)):
            out.append(f"{name}: success and unscored do not follow from its results")
    return out


# a running install


def loader() -> Any:
    """selfhost/load_examples.py, which posts calls and creates agents."""
    spec = importlib.util.spec_from_file_location("load_examples", SELFHOST / "load_examples.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def get(url: str, key: str, path: str, **query: Any) -> Any:
    address = f"{url.rstrip('/')}/api/v1/{path}" + (f"?{urllib.parse.urlencode(query)}" if query else "")
    req = urllib.request.Request(address, headers={"X-API-Key": key, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read())


def load_into(url: str, key: str, group: Optional[str]) -> None:
    """Create the agents and send the calls, to be scored there in the background."""
    script = loader()
    _, calls = read_sources()
    calls = [c for c in calls if group in (None, c["group"])]
    if not calls:
        raise Problem(f"No calls in group {group}")
    agents = {g: i for source in ("examples", "demo") for g, i in script.agent_ids(url, key, SELFHOST / source / "agents").items()}
    stop([f"{c['external_id']}: no agent file for group {c['group']}" for c in calls if c["group"] not in agents])
    tz, now = get(url, key, "settings")["project"]["timezone"], datetime.now(timezone.utc)
    for c in calls:
        started = demo_project.call_start(c["days_ago"], c["time"], tz, now).isoformat()
        made = script.post(f"{url.rstrip('/')}/api/v1/calls/add", key,
                           script.form_fields({**c, "started_at": started}, timedelta(0), agents[c["group"]], True))
        print(f"ok   {c['external_id']} -> conversation {made['id']} ({made['status']})")
    print(f"{len(calls)} calls sent. When all are scored, run this again with --from-url.")


def read_scores(url: str, key: str, agents: list[dict[str, Any]], calls: list[dict[str, Any]]) -> tuple[str, dict[str, list[dict[str, Any]]]]:
    """(judge model, results by external_id) of the calls, from the install that scored them."""
    problems: list[str] = []
    metrics = {m["id"]: m for m in get(url, key, "metrics")}
    by_key = {m["builtin_key"]: m for m in metrics.values() if m["builtin_key"]}
    for name, spec in STARTERS.items():
        if name not in by_key or any(by_key[name][f] != v for f, v in spec.items()):
            problems.append(f"the starter metric {spec['name']} is missing or was changed there")
    there = {a["id"]: a for a in get(url, key, "agents")}
    wanted_agents = {a["group"]: a for a in agents}
    listed: dict[str, int] = {}
    offset = 0
    while True:
        page = get(url, key, "calls", paged="true", limit=500, offset=offset)
        listed.update({c["external_id"]: c["id"] for c in page["items"] if c["source"] == "api"})
        offset += len(page["items"])
        if not page["items"] or offset >= page["total"]:
            break
    results: dict[str, list[dict[str, Any]]] = {}
    judges: set[str] = set()
    left_out: dict[str, int] = {}
    for c in calls:
        name = c["external_id"]
        if name not in listed:
            problems.append(f"{name}: not there (send it with --load-url)")
            continue
        got = get(url, key, f"calls/{listed[name]}")
        if got["status"] != "completed":
            problems.append(f"{name}: {got['status']}, not completed")
            continue
        changed = [f for f in STORED_FIELDS if got[f] != c[f]] + (["transcript"] if got["transcript"] != normalize(c["transcript"]) else [])
        agent, wanted = there.get(got["agent_id"]), wanted_agents.get(c["group"])
        if not agent or not wanted or any(agent[f] != wanted[f] for f in AGENT_FIELDS[1:]):
            changed.append("agent")
        if changed:
            problems.append(f"{name}: scored on another version of its {', '.join(changed)}")
        mine: dict[str, dict[str, Any]] = {}
        for s in got["scores"]:
            builtin = (metrics.get(s["metric_id"]) or {}).get("builtin_key")
            if builtin not in STARTERS:
                left_out[s["metric_name"]] = left_out.get(s["metric_name"], 0) + 1
                continue
            if s["status"] == "error":
                problems.append(f"{name}: {s['metric_name']} errored: {s['explanation'][:200]}")
            if s["details"].get("judge_model"):
                judges.add(s["details"]["judge_model"])
            mine[builtin] = {"metric": builtin, **{f: s[f] for f in SCORE_FIELDS}}
        if missing := [str(m["name"]) for k, m in STARTERS.items() if k not in mine]:
            problems.append(f"{name}: no result of {', '.join(missing)}")
        results[name] = [mine[k] for k in STARTERS if k in mine]
    if len(judges) > 1:
        problems.append(f"scored by more than one model: {', '.join(sorted(judges))}")
    elif not judges and not problems:
        problems.append("no result names the model that judged it")
    stop(problems)
    for metric, n in sorted(left_out.items()):
        print(f"left out: {n} results of {metric}, which is not a starter metric")
    return judges.pop(), results


# the built file


def build(agents: list[dict[str, Any]], calls: list[dict[str, Any]], judge: str = "", results: Optional[dict[str, list[dict[str, Any]]]] = None,
          start_call: str = START_CALL) -> dict[str, Any]:
    built = []
    for c in calls:
        scores = (results or {}).get(c["external_id"], [])
        rows = [{"metric_id": s["metric"], "eval_type": STARTERS[s["metric"]]["eval_type"], **s} for s in scores]
        success, unscored = call_outcome(rows, set(STARTERS))
        built.append({"group": c["group"], **{f: c[f] for f in CALL_FIELDS}, "success": success, "unscored": unscored, "scores": scores})
    data = {"version": demo_project.VERSION, "judge": judge, "start_call": start_call,
            "agents": [{f: a[f] for f in AGENT_FIELDS} for a in agents], "calls": built}
    stop(problems_in(data))
    return data


def as_text(data: dict[str, Any], *private: str) -> str:
    """The file's text. Refused when it holds a web address or one of `private` (the install's address and key)."""
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    stop([f"the file would contain {what}" for what, found in (
        ("a web address", "http://" in text or "https://" in text),
        ("the address or the API key of the install", any(p and p in text for p in private))) if found])
    return text


def compare(calls: list[dict[str, Any]], data: dict[str, Any]) -> str:
    """A table of the result each call should have got and the one it got."""
    built = {c["external_id"]: c for c in data["calls"]}
    lines, wrong = [], 0
    width = max(len(name) for name in built)
    for c in calls:
        got = built[c["external_id"]]
        expected = "either" if c.get("borderline") else "fail" if c["expected_issues"] else "pass"
        actual = {True: "pass", False: "fail", None: "none"}[got["success"]]
        bad = actual == "none" or expected not in ("either", actual)
        wrong += bad
        failed = ", ".join(str(STARTERS[s["metric"]]["name"]) for s in got["scores"] if s["passed"] is False)
        lines.append(f"{'!!' if bad else '  '} {c['external_id']:<{width}}  {expected:<8}  {actual:<6}  {failed}".rstrip())
    head = f"   {'call':<{width}}  expected  actual  failed metrics"
    return "\n".join([head, *lines, f"{len(calls) - wrong} of {len(calls)} as expected" + (f"; {wrong} not (marked !!)" if wrong else "")])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--load-url", metavar="URL", help="send the agents and calls to this Eval Factory to be scored")
    mode.add_argument("--from-url", metavar="URL", help="write the file with the results from this Eval Factory")
    mode.add_argument("--no-scores", action="store_true", help="write the file without results")
    ap.add_argument("--api-key", default=os.environ.get("VOICE_BENCH_API_KEY", ""), help="an API key of type Admin there (default: $VOICE_BENCH_API_KEY)")
    ap.add_argument("--group", help="with --load-url: only this group's calls")
    ap.add_argument("--judge-name", default="", help="with --from-url: how to name the model that scored, instead of that install's provider/model")
    ap.add_argument("--out", type=Path, default=demo_project.FILE, help=f"the file to write (default: {demo_project.FILE})")
    args = ap.parse_args()
    url = args.load_url or args.from_url
    if url and not args.api_key:
        ap.error("--api-key or VOICE_BENCH_API_KEY is required")
    if args.group and not args.load_url:
        ap.error("--group only goes with --load-url")
    try:
        if args.load_url:
            load_into(url, args.api_key, args.group)
            return 0
        agents, calls = read_sources()
        judge, results = read_scores(url, args.api_key, agents, calls) if url else ("", None)
        if args.judge_name and results:
            judge = args.judge_name
            for s in (s for scores in results.values() for s in scores):
                if "judge_model" in s["details"]:
                    s["details"] = {**s["details"], "judge_model": judge}
        data = build(agents, calls, judge, results)
        text = as_text(data, args.api_key, urllib.parse.urlsplit(url).netloc if url else "")
    except Problem as exc:
        print(exc, file=sys.stderr)
        return 1
    except urllib.error.HTTPError as exc:
        print(f"{url} answered HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:300]}", file=sys.stderr)
        return 1
    except urllib.error.URLError as exc:
        print(f"Cannot reach {url}: {exc.reason}", file=sys.stderr)
        return 1
    if url:
        print(compare(calls, data))
    args.out.write_text(text, encoding="utf-8")
    print(f"wrote {args.out}: {len(data['agents'])} agents, {len(calls)} calls, {'judged by ' + judge if judge else 'no results'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
