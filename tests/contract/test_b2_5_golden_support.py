# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A filled project, what the pages answer about it, and a comparison of two such recordings field by field
(bucket2-contract.md §8.8 no. 1). Holds no tests of its own.

The project holds the cases of the traps table in docs/pr5-plan.md: several versions of one conversation, a result scored
twice, a corrected start, yes/no results, results of single steps, results that do not count, labels, a deleted agent,
odd metadata, an expert's note, a failed trace step, a renamed metric. Everything in it is made up.

A recording holds no id and no clock time: ids are written as names and moments as days before today, so one made today
equals one made next year. `differences` lists every recorded field that is missing or not the same. A field that is new
is no difference: §8.4 adds some."""
import json
import re

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NamedTuple
from zoneinfo import ZoneInfo


from test_b2_1_support import ingest, turn, conversation
from test_b2_5_support import KOLKATA, Scripted, Shop, local, pg, today

GOLDEN = Path(__file__).with_name("b2_5_golden.json")
OTEL_TRACE, OWN_TRACE = "a1" * 16, "b2" * 16
NEVER = None  # the judge says that the metric does not apply
BROKEN = RuntimeError("the judge gave no answer")


class Case(NamedTuple):
    day: int  # days ago, in the project's time zone
    at: str
    agent: str
    answers: dict  # by metric; what is not named passes
    metadata: dict = {}
    environment: str = "production"
    fields: dict = {}


RECORDED = {"recording_url": "https://example.invalid/synthetic.wav"}
# by external id. The window under test is the last 7 days, so days 7 to 13 are the period before it
CASES: dict[str, Case] = {
    "g01": Case(1, "10:00", "Asha", {"Intent": "order", "Quality": 5}, {"tier": "gold", "vip": True, "attempt": 3}, fields=RECORDED),
    "g02": Case(1, "23:30", "Asha", {"Intent": "refund", "Quality": 2}, {"tier": "silver", "vip": False, "attempt": "3"}),
    "g03": Case(2, "00:10", "Asha", {"Intent": "order", "Solved": False, "Quality": 1}, {"tier": "gold", "vip": True}),
    "g04": Case(2, "11:00", "Meera", {"Intent": "refund", "Polite": False, "Quality": 4}, {"tier": "silver", "vip": False}, fields=RECORDED),
    "g05": Case(2, "12:00", "Meera", {"Intent": "order"}, {"tier": "gold", "long": "x" * 61}),  # an expert says that it failed
    "g06": Case(3, "09:00", "Asha", {"Intent": "order", "Mood": "calm", "Words": NEVER}, {"tier": "gold"}),  # results of single steps beside its own
    "g07": Case(3, "10:00", "Asha", {"Intent": "refund", "Quality": 3, "Words": NEVER}, {"tier": "silver"}),  # scored twice
    "g08": Case(3, "13:00", "Meera", {"Intent": "other"}, {"tier": "gold", "nested": {"tier": "deep"}}),  # sent twice, longer the second time
    "g09": Case(4, "10:00", "Asha", {"Intent": "order", "Mood": "angry"}, {"tier": "silver"}),  # its start is corrected to 21:00; the last of its day either way
    "g10": Case(4, "08:00", "Ravi", {"Ravi only": False}, {"tier": "gold"}),
    "g11": Case(4, "09:00", "Ravi", {"Solved": False}, {"tier": "gold"}),  # Ravi is scored on his own metrics only
    "g12": Case(5, "10:00", "Gone", {"Intent": "refund", "Quality": 2}, {"tier": "silver"}),
    "g13": Case(5, "11:00", "Gone", {"Intent": "order"}, {"tier": "gold"}, fields=RECORDED),
    "g14": Case(5, "12:00", "", {"Intent": "order", "Solved": BROKEN}, {"tier": "gold"}),
    "g15": Case(5, "18:00", "", {"Intent": BROKEN, "Quality": BROKEN}, {"tier": "silver"}, "unknown"),
    "g16": Case(6, "00:05", "Asha", {"Intent": "refund", "Solved": NEVER, "Quality": 4}, {}, "unknown"),
    "g17": Case(6, "20:00", "Asha", {"Intent": "order", "Retired": False}, {"tier": "gold"}),
    "g18": Case(6, "21:00", "Meera", {"Intent": "order", "Solved": False, "Mood": "angry"}, {"tier": "gold"}),
    "g19": Case(7, "23:59", "Asha", {"Solved": False}, {"tier": "gold"}),
    "g20": Case(8, "10:00", "Asha", {}, {"tier": "gold"}),
    "g21": Case(9, "10:00", "Meera", {}, {"tier": "gold"}),
    "g22": Case(1, "12:00", "Asha", {"Solved": False}, {"tier": "gold"}, "uat"),
    "g23": Case(1, "13:00", "Asha", {"Solved": False}, {"tier": "gold"}, "simulation"),
}
LATER = ("g01", "g02", "g03", "g04")  # scored after "Solved" is renamed
METRICS: dict[str, dict] = {
    "Solved": {}, "Polite": {}, "Retired": {}, "Never": {},
    "Quality": {"eval_type": "score", "pass_condition": {"op": ">=", "value": 3}},
    "Intent": {"eval_type": "enum", "enum_values": ["order", "refund", "other"]},
    "Mood": {"eval_type": "enum", "enum_values": ["calm", "happy", "angry"], "pass_condition": {"op": "!=", "value": "angry"}},
    "Words": {"eval_type": "numeric"},
}
USUAL = {"Quality": 5, "Intent": "order", "Mood": "happy", "Never": NEVER}


class Filled(NamedTuple):
    shop: Shop
    began: datetime
    calls: dict[str, int]
    agents: dict[str, int]
    metrics: dict[str, int]


def _spoken(name: str) -> list[tuple[str, str]]:
    return [("user", f"This is synthetic case {name}. Where is my order?"), ("assistant", f"Synthetic answer to {name}: it shipped yesterday.")]


def _turns(name: str, more: int = 0) -> list:
    pairs = _spoken(name) + [("user", "And the synthetic refund?"), ("assistant", "It is on its way.")][:more]
    return [turn(i + 1, role, words, i * 2, i * 2 + 1) for i, (role, words) in enumerate(pairs)]


def _otlp(session: str) -> bytes:
    """An agent, a model call with its tokens, and a tool that failed."""
    start = int(local(2, "11:00").timestamp()) * 1_000_000_000

    def attrs(**named: Any) -> list[dict]:
        return [{"key": k.replace("__", "."), "value": {"intValue": str(v)} if isinstance(v, int) else {"stringValue": v}} for k, v in named.items()]

    def made(n: int, name: str, status: dict, **named: Any) -> dict:
        return {"traceId": OTEL_TRACE, "spanId": f"{n:016x}", "parentSpanId": "" if n == 1 else f"{1:016x}", "name": name, "kind": 1,
                "startTimeUnixNano": str(start + n * 100_000_000), "endTimeUnixNano": str(start + n * 100_000_000 + 50_000_000),
                "attributes": attrs(session__id=session, **named), "status": status}

    spans = [
        made(1, "agent", {"code": 1}, openinference__span__kind="AGENT"),
        made(2, "answer", {"code": 1}, openinference__span__kind="LLM", llm__model_name="synthetic-model", input__value="Where is it?", output__value="Shipped.",
             llm__token_count__prompt=11, llm__token_count__completion=7, llm__token_count__total=18),
        made(3, "lookup_order", {"code": 2, "message": "synthetic timeout"}, openinference__span__kind="TOOL", input__value="17"),
    ]
    return json.dumps({"resourceSpans": [{"resource": {"attributes": attrs(service__name="golden-agent")}, "scopeSpans": [{"spans": spans}]}]}).encode()


def fill(client, judge: Scripted) -> Filled:
    """Everything through intake, scoring and the routes a person uses, except what no route makes."""
    shop, began = Shop(client), datetime.now(timezone.utc)
    agents = {name: shop.agent(name) for name in ("Asha", "Meera", "Ravi", "Gone")}
    metrics = {name: shop.made(name, **fields) for name, fields in METRICS.items()}
    metrics["Ravi only"] = shop.made("Ravi only", agent_id=agents["Ravi"])
    # the recording was made when every pass rule decided a conversation; now the Deciding ones do
    shop.decide(*(metrics[name] for name in ("Solved", "Polite", "Retired", "Never", "Quality", "Mood", "Ravi only")))
    shop.ask("PUT", f"/agents/{agents['Ravi']}/metrics-scope", json={"own_only": True})
    shop.ask("PUT", f"/agents/{agents['Meera']}/metrics/{metrics['Polite']}", json={"on": False})

    calls: dict[str, int] = {}

    def send(name: str, more: int = 0, at: str = "") -> int:
        case = CASES[name]
        return ingest(shop.project_id, conversation(_turns(name, more), name, agent_id=agents.get(case.agent), environment=case.environment, metadata=case.metadata,
                                                    started_at=local(case.day, at or case.at), latency={"turn_ms": [900, 1100], "avg_ms": 1000}, **case.fields))

    for name, case in CASES.items():
        for metric in metrics:
            answer = case.answers.get(metric, USUAL.get(metric, 11 if metric == "Words" and name == "g01" else 8 if metric == "Words" else True))
            judge.answers[(metric, f"case {name}")] = answer
            if metric == "Solved":
                judge.answers[("Problem solved", f"case {name}")] = answer
        calls[name] = send(name)
    judge.answers[("Solved", "case g07")] = False
    # Meera scored "Polite" before it was switched off for her: that result is kept and does not count
    shop.ask("PUT", f"/agents/{agents['Meera']}/metrics/{metrics['Polite']}", json={"on": True})
    shop.ask("PUT", f"/agents/{agents['Ravi']}/metrics-scope", json={"own_only": False})
    for name in calls:
        if name == "g08":
            assert send(name, more=2) == calls[name]
        if name not in LATER:
            shop.score_now(calls[name])
    shop.ask("PUT", f"/agents/{agents['Ravi']}/metrics-scope", json={"own_only": True})
    judge.answers[("Solved", "case g07")] = True
    shop.score_now(calls["g07"])
    shop.ask("PATCH", f"/metrics/{metrics['Solved']}", json={"name": "Problem solved"})
    for name in LATER:
        shop.score_now(calls[name])
    shop.ask("PUT", f"/agents/{agents['Meera']}/metrics/{metrics['Polite']}", json={"on": False})
    assert send("g09", at="21:00") == calls["g09"]
    shop.score_now(calls["g09"])

    shop.plant(calls["g06"], metrics["Solved"], "fail", mirror=False, target_step_idx=2)
    shop.plant(calls["g06"], metrics["Mood"], "fail", "angry", mirror=False, target_span_id="7" * 16)
    shop.ask("POST", f"/calls/{calls['g05']}/sme", json={"reason": "The synthetic answer named the wrong day."}, headers=shop.person("expert@example.test", "Expert One"))
    shop.ask("POST", "/feedback", json={"metric_id": metrics["Quality"], "call_log_id": calls["g02"], "agrees": False, "expected_value": 4, "comment": "Kinder than that."},
             headers=shop.person("reviewer@example.test", "Reviewer One"))
    shop.ask("POST", "/alerts", json={"name": "Quality drops", "metric_id": metrics["Quality"], "window_hours": 168, "threshold": 0.75, "min_evaluations": 5})
    shop.ask("PATCH", f"/metrics/{metrics['Retired']}", json={"enabled": False})
    shop.ask("DELETE", f"/agents/{agents['Gone']}")

    sent = shop.client.post("/v1/traces", content=_otlp("g04"), headers={**shop.headers, "Content-Type": "application/json"})
    assert sent.status_code == 200, sent.text
    pg("INSERT INTO spans (project_id, agent_id, source, source_call_id, trace_id, span_id, parent_span_id, name, kind, start_time, end_time, duration_ms, status, "
       "status_message, model, input, output, prompt_tokens, completion_tokens, total_tokens, attributes, created_at) VALUES (:p, :a, 'loop', :c, :t, :s, '', "
       "'find issues', 'LLM', :at, :at, 0, 'ok', '', 'synthetic-model', 'own input', 'own output', 5, 6, 11, '{}', now())",
       p=shop.project_id, a=agents["Asha"], c=calls["g03"], t=OWN_TRACE, s="1" * 16, at=local(1, "09:00"))
    return Filled(shop, began, calls, agents, metrics)


def record(filled: Filled) -> dict[str, Any]:
    """name of the request -> its answer, in names that mean the same in every run"""
    ask, calls, agents, metrics = filled.shop.ask, filled.calls, filled.agents, filled.metrics
    names = Names(filled)
    out: dict[str, Any] = {}

    def keep(name: str, path: str, **params: Any) -> None:
        out[name] = names.of(ask("GET", path, params=params))

    def listed(name: str, **params: Any) -> None:
        rows = ask("GET", "/calls", params={"days": 14, "paged": True, **params})
        out[f"calls, {name}"] = {"total": rows["total"], "listed": " ".join(r["external_id"] for r in rows["items"])}

    keep("monitor", "/monitor", days=7)
    keep("monitor of Asha", "/monitor", days=7, agent_id=agents["Asha"])
    keep("monitor of Ravi", "/monitor", days=7, agent_id=agents["Ravi"])
    keep("voice", "/overview/voice", days=7, recent=5)
    keep("calls", "/calls", days=7, paged=True)
    solved, intent, never = metrics["Solved"], metrics["Intent"], metrics["Never"]
    for name, params in {
        "passed": {"success": "true"}, "failed": {"success": "false"}, "incomplete": {"success": "incomplete"}, "no agent": {"agent_id": "none"},
        "production": {"environment": "production"}, "uat": {"environment": "uat"},
        "said": {"q": "synthetic refund"}, "said, in capitals": {"q": "CASE G03"}, "a wildcard is no wildcard": {"q": "case_g03"}, "external id": {"q": "g11"},
        "solved passed": {"metric_id": solved, "metric_passed": True}, "solved failed": {"metric_id": solved, "metric_passed": False},
        "solved errors": {"metric_id": solved, "metric_status": "error"}, "never applies": {"metric_id": never, "metric_status": "not_applicable"},
        "intent refund": {"metric_id": intent, "metric_value": "refund"}, "intent no label": {"metric_id": intent, "no_label": True},
        "solved yes": {"metric_id": solved, "metric_value": "yes"},
        "tier gold": {"meta_key": "tier", "meta_value": "gold"}, "vip no": {"meta_key": "vip", "meta_value": "no"}, "attempt 3": {"meta_key": "attempt", "meta_value": "3"},
        "no tier": {"meta_key": "tier", "no_label": True},
    }.items():
        listed(name, **params)
    for name in ("g02", "g04", "g05", "g06", "g07", "g08", "g09", "g11", "g12", "g14"):
        keep(f"conversation {name}", f"/calls/{calls[name]}")
    keep("traces", "/traces")
    keep("traces with errors", "/traces", errors=True)
    keep("a customer's trace", f"/traces/{OTEL_TRACE}")
    keep("our own trace", f"/traces/{OWN_TRACE}")
    keep("spans of g04", f"/calls/{calls['g04']}/spans")
    return out


MOMENT = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?(Z|[+-]\d\d:\d\d)")
DAY = re.compile(r"\d{4}-\d\d-\d\d")
DROPPED = {"project_id", "metric_version"}  # the version is what no. 4 and 5 are about: a rename no longer raises it
TIMED = {"latency_ms"}
WHAT_ID_IS = {"recent_failures": "calls", "recent": "calls", "items": "calls", "voice_agent": "agents", "unscored_metrics": "metrics", "": "calls"}


class Names:
    """Answers with names for ids and days before today for moments."""

    def __init__(self, filled: Filled):
        self.began, self.today = filled.began, today()
        self.ids = {kind: {i: name for name, i in getattr(filled, kind).items()} for kind in ("calls", "agents", "metrics")}

    def _id(self, kind: str, value: Any) -> Any:
        if value in (None, "", "all", "none"):
            return value
        return self.ids[kind].get(int(value), "one that is gone")

    def _moment(self, value: str) -> str:
        at = datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(ZoneInfo(KOLKATA))
        if at >= self.began:
            return "now"
        return f"{(self.today - at.date()).days} days ago {at.time().isoformat()}"

    def of(self, value: Any, key: str = "", inside: str = "") -> Any:
        if isinstance(value, dict):
            out = {}
            for k, v in value.items():
                if k in DROPPED:
                    continue
                if k == "id":
                    if inside in WHAT_ID_IS:
                        out[k] = self._id(WHAT_ID_IS[inside], v)
                    continue
                kind = {"agent_id": "agents", "metric_id": "metrics", "call_id": "calls", "call_log_id": "calls", "source_call_id": "calls"}.get(k)
                out[k] = self._id(kind, v) if kind else "some" if k in TIMED else f"{len(v)} notes" if k == "note_ids" else self.of(v, k, inside=k)
            return out
        if isinstance(value, list):
            return [self.of(v, key, inside=inside) for v in value]
        if isinstance(value, str) and MOMENT.fullmatch(value):
            return self._moment(value)
        if isinstance(value, str) and DAY.fullmatch(value):
            return f"{(self.today - datetime.fromisoformat(value).date()).days} days ago"
        return value


IDENTITY = (("date",), ("span_id",), ("trace_id",), ("external_id",), ("metric_name",), ("key",), ("value",), ("name",))
UNORDERED = {"scores", "failed_metrics", "unscored_metrics"}  # no order is promised for these
BY_COUNT = {"distribution": "count", "values": "calls"}  # the most first; two that have as many stand in any order


def _in_order(kind: str, entries: list[dict], called: list[str]) -> list[str]:
    if kind in UNORDERED:
        return sorted(called)
    if kind not in BY_COUNT:
        return called
    counts = [e[BY_COUNT[kind]] for e in entries if not e.get("no_label")]
    placed = [c for _, c in sorted(zip([(bool(e.get("no_label")), -e[BY_COUNT[kind]]) for e in entries], called))]
    return placed if counts == sorted(counts, reverse=True) else ["not the most first:", *called]


def flat(value: Any, path: str = "") -> dict[str, Any]:
    """path -> value of every field. The entries of a list go by what they are about, not by their place, so one that is
    added or gone does not shift the others; `[]` says which entries there are, in order."""
    if isinstance(value, dict) and value:
        return {k: v for key, inner in value.items() for k, v in flat(inner, f"{path}.{key}" if path else str(key)).items()}
    if isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
        name = next((keys for keys in IDENTITY if all(k in v for v in value for k in keys)), None)
        called = [" ".join(str(v[k]) for k in name) if name else str(i) for i, v in enumerate(value)]
        if len(set(called)) < len(called):
            called = [f"{c} no. {i}" for i, c in enumerate(called)]
        out: dict[str, Any] = {f"{path}[]": " | ".join(_in_order(path.rpartition(".")[2], value, called))}
        for one_name, inner in zip(called, value):
            out.update(flat(inner, f"{path}[{one_name}]"))
        return out
    if isinstance(value, list) and path.rpartition(".")[2] in UNORDERED:
        return {path: sorted(value)}
    return {path: value}


def differences(before: dict[str, dict[str, Any]], after: dict[str, dict[str, Any]]) -> list[str]:
    """One line per field of `before` that `after` does not have, or has another value for (another type is another value)."""
    found = []
    for request, fields in before.items():
        if request not in after:
            found.append(f"{request}: not asked")
            continue
        have = after[request]
        for path, value in fields.items():
            if path not in have:
                if value == {} and any(k.startswith(f"{path}.") for k in have):
                    continue  # recorded as {} and it has fields now: new fields are no difference
                found.append(f"{request}: {path} is missing, was {value!r}")
            elif json.dumps(have[path], sort_keys=True) != json.dumps(value, sort_keys=True):
                found.append(f"{request}: {path} is {have[path]!r}, was {value!r}")
    return found


def fields_of(recording: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {request: flat(answer) for request, answer in recording.items()}


def dumped(recording: dict[str, Any]) -> str:
    """A line per request."""
    return "{\n" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v, ensure_ascii=False, separators=(',', ':'))}" for k, v in recording.items()) + "\n}\n"


def golden() -> dict[str, dict[str, Any]]:
    return fields_of(json.loads(GOLDEN.read_text(encoding="utf-8")))
