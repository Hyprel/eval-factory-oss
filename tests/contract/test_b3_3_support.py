# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Shared helpers for the B3-3 contract tests. Holds no tests of its own.

Black box: HTTP as a signed-in admin, a viewer or an API key, the documented `python -m` commands, SQL, ClickHouse reads
and the signatures the contracts print. A project here is made the way a person's is (a signed-in admin opens it) and
its seeded starter metrics are removed, so only the metrics a test makes score its conversations.

Metrics are custom code where the judge's answer is not the subject: `marker_code("A")` fails a conversation that says
FAIL-A, errors on BOOM-A and does not apply on NA-A.
"""
import contextlib
import json
import secrets
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from conftest import sign_in
from sqlalchemy import text
from test_b2_1_support import BACKEND, ch, otlp_json, ref, wait_until

# the head of PR #113: what a B3-3 install is upgraded from
B2_5_HEAD = "c3f1a0b2d405"

# a job waiting for its time (erase_deleted, ten minutes out) is not work to wait for, and `blocker` is a test's own row
_OPEN = """SELECT count(*) FROM procrastinate_jobs WHERE task_name <> 'blocker' AND (status = 'doing'
           OR (status = 'todo' AND (scheduled_at IS NULL OR scheduled_at <= now() + interval '5 seconds')))"""


def settle(seconds: float = 90) -> None:
    """Until the worker (`from background import worker`) has nothing left that is due."""
    from app.db import engine

    def quiet():
        with engine.connect() as conn:
            return not conn.scalar(text(_OPEN))

    # twice in a row: a job's commit and the job it asks for can be seen apart
    wait_until(lambda: quiet() and (time.sleep(0.15) or quiet()), seconds, "the jobs to finish")


def sql(statement: str, **values) -> list:
    from app.db import engine

    with engine.begin() as conn:
        result = conn.execute(text(statement), values)
        return list(result.all()) if result.returns_rows else []


def one(statement: str, **values):
    rows = sql(statement, **values)
    return rows[0][0] if rows else None


def code_rows(statement: str, url: str = "", **params) -> list[dict]:
    """A ClickHouse SELECT with `{name:Type}` parameters."""
    return ch(statement, url, **{f"param_{k}": v for k, v in params.items()})


def scores_of(project_id: int, conversation_id: int | None = None, metric_id: int | None = None, *, final: bool = True, url: str = "") -> list[dict]:
    """eval_scores rows of a project, of one conversation or metric when named."""
    where, params = ["project_id = {p:UInt64}"], {"p": project_id}
    if conversation_id is not None:
        where.append("conversation_id = {c:UInt64}")
        params["c"] = conversation_id
    if metric_id is not None:
        where.append("metric_id = {m:UInt64}")
        params["m"] = metric_id
    rows = code_rows(f"SELECT * FROM eval_scores {'FINAL' if final else ''} WHERE {' AND '.join(where)}", url, **params)
    return sorted(rows, key=lambda r: (r["conversation_id"], r["metric_id"], r["scoring_version"], r.get("run_scope_id", 0)))


def marker_code(marker: str, *, numeric: bool = False) -> str:
    verdict = f"2 if 'FAIL-{marker}' in said else 5" if numeric else f"'FAIL-{marker}' not in said"
    return f"""said = ' '.join(t['content'] for t in data['transcript_json'])
if 'BOOM-{marker}' in said or 'UNSURE-{marker}' in said:
    raise ValueError('boom {marker}')
_applicable = 'NA-{marker}' not in said
_result = {verdict}
_explanation = 'marker {marker}'
_evidence = [{{'timestamp': '00:00', 'quote': 'quote for {marker}'}}]
"""


def turns(*agent_lines: str, caller: str = "Where is synthetic order 17?") -> list[dict]:
    made = [{"role": "caller", "content": caller}]
    for line in agent_lines or ("It shipped yesterday.",):
        made.append({"role": "agent", "content": line})
    return made


def result_of(call: dict, metric_id: int) -> dict:
    found = [s for s in call["scores"] if s["metric_id"] == metric_id]
    assert len(found) == 1, f"conversation {call['id']} has {len(found)} results for metric {metric_id}: {call['scores']}"
    return found[0]


class Project:
    """A project of its own: `admin` and `viewer` are signed-in members, `key` is an admin API key."""

    def __init__(self, client, label: str = "b33", *, keep_starters: bool = False):
        from app.security import hash_token, new_token

        self.client = client
        tag = secrets.token_hex(5)
        org = f"{label} {tag}"
        self.admin = sign_in(None, org, email=f"admin-{tag}@example.test", name="Asha Admin")
        self.viewer = sign_in(None, org, email=f"viewer-{tag}@example.test", role="viewer", name="Vik Viewer")
        self.org = org
        me = client.get("/api/v1/auth/me", headers=self.admin)
        assert me.status_code == 200, me.text
        self.project_id = me.json()["project"]["id"]
        raw = new_token("cb_")
        sql("INSERT INTO api_keys (project_id, name, prefix, key_hash, scope, created_at) VALUES (:p, 'contract', :x, :h, 'admin', now())",
            p=self.project_id, x=raw[:7], h=hash_token(raw))
        self.key = {"X-API-Key": raw}
        if not keep_starters:
            sql("DELETE FROM metrics WHERE project_id = :p", p=self.project_id)

    def member(self, email: str, name: str, role: str = "admin") -> dict:
        return sign_in(None, self.org, email=email, name=name, role=role)

    # requests

    def request(self, method: str, path: str, *, as_: dict | None = None, **kwargs):
        return self.client.request(method, path if path.startswith("/observability") else f"/api/v1{path}",
                                   headers=self.admin if as_ is None else as_, **kwargs)

    def ok(self, method: str, path: str, *, status: tuple[int, ...] = (200,), **kwargs):
        answer = self.request(method, path, **kwargs)
        assert answer.status_code in status, f"{method} {path}: {answer.status_code} {answer.text[:600]}"
        return answer.json()

    def get(self, path: str, *, as_: dict | None = None, **params):
        return self.ok("GET", path, as_=as_, params=params)

    # conversations

    def add(self, said: list[dict], external_id: str = "", *, status: tuple[int, ...] = (200,), **form) -> int:
        data = {"transcript": json.dumps(said), "external_id": external_id or f"c-{secrets.token_hex(6)}"}
        for k, v in form.items():
            data[k] = v.isoformat() if isinstance(v, datetime) else str(v).lower() if isinstance(v, bool) else json.dumps(v) if isinstance(v, dict) else str(v)
        return self.ok("POST", "/calls/add", as_=self.key, data=data, status=status)["id"]

    def scored(self, said: list[dict], external_id: str = "", **form) -> int:
        """Add a conversation and wait until it is scored."""
        call_id = self.add(said, external_id, **form)
        settle()
        call = self.call(call_id)
        assert call["status"] == "completed", call
        return call_id

    def call(self, call_id: int) -> dict:
        return self.get(f"/calls/{call_id}")

    def rescore(self, call_id: int, **body) -> dict:
        self.ok("POST", f"/calls/{call_id}/evaluate", json=body, status=(202,))
        settle()
        return self.call(call_id)

    def listed(self, **params) -> list[int]:
        return [item["id"] for item in self.get("/calls", paged=True, limit=200, **params)["items"]]

    def outcome(self, call_id: int) -> str:
        """passed | failed | incomplete | not_scored (contract §6)."""
        success = self.call(call_id)["success"]
        if success is not None:
            return "passed" if success else "failed"
        return "incomplete" if call_id in self.listed(success="incomplete") else "not_scored"

    # metrics and agents

    def metric(self, name: str, **fields) -> int:
        body = {"name": name, "eval_type": "binary", "category": "Contract", **fields}
        return self.ok("POST", "/metrics", json=body)["id"]

    def code_metric(self, name: str, marker: str, *, numeric: bool = False, **fields) -> int:
        rule = {"op": ">=", "value": 3} if numeric else {"op": "==", "value": True}
        return self.metric(name, **{"type": "custom_code", "code": marker_code(marker, numeric=numeric), "pass_condition": rule,
                                    "eval_type": "numeric" if numeric else "binary", **fields})

    def judge_metric(self, name: str, prompt: str, **fields) -> int:
        return self.metric(name, **{"type": "llm_judge", "prompt": prompt, "pass_condition": {"op": "==", "value": True}, **fields})

    def patch_metric(self, metric_id: int, **fields) -> dict:
        return self.ok("PATCH", f"/metrics/{metric_id}", json=fields)

    def get_metric(self, metric_id: int) -> dict:
        return self.get(f"/metrics/{metric_id}")

    def scoring(self, metric_id: int) -> int:
        """The scoring version dashboards count (#113: `scoring.version`; the column stays empty until a first edit)."""
        return self.get_metric(metric_id)["scoring"]["version"]

    def deciding(self, *metric_ids: int) -> None:
        for mid in metric_ids:
            answer = self.patch_metric(mid, role="deciding")
            assert answer.get("role") == "deciding", f"an admin could not make metric {mid} Deciding: {answer}"

    def agent(self, name: str, prompt: str = "", channel: str = "voice") -> int:
        return self.ok("POST", "/agents", json={"name": name, "description": prompt, "provider": "custom", "channel": channel},
                       status=(200, 201))["id"]


class Judge:
    """Stands in for the judge model. `answer(prompt)` decides the value; every prompt is kept."""

    def __init__(self):
        self.prompts: list[str] = []
        self.value: object = True
        self.answer = None

    async def __call__(self, cfg, messages, **kwargs):
        prompt = "\n\n".join(m["content"] for m in messages)
        self.prompts.append(prompt)
        value = await self.answer(prompt) if self.answer else self.value
        return {"applicable": True, "value": value, "explanation": "Synthetic verdict.", "evidence": []}


def answers_turns(monkeypatch, judge_module, fake: Judge) -> None:
    """The judge talks in turns, its content in parts: `fake` is asked as before."""
    async def turn(cfg, messages, tools=None, **kwargs):
        said = "\n\n".join(m["content"] if isinstance(m["content"], str) else "\n\n".join(p["text"] for p in m["content"]) for m in messages)
        reply = {**await fake(cfg, [{"content": said}]), "quotes": [], "items": []}
        return {"text": json.dumps(reply), "tool_calls": [], "raw": None, "stop": "end"}

    monkeypatch.setattr(judge_module, "chat_turn", turn)


def stand_in_judge(monkeypatch) -> Judge:
    from app import stack
    from app.eval import judge as judge_module
    from app.providers import llm

    fake = Judge()
    monkeypatch.setattr(llm, "chat_json", fake)
    answers_turns(monkeypatch, judge_module, fake)
    monkeypatch.setattr(stack, "judge_llm", lambda db, project, override=None: llm.LLMConfig("mock", "mock"))
    return fake


def versions_of(metric_id: int) -> list:
    return sql("SELECT version, snapshot FROM metric_versions WHERE metric_id = :m ORDER BY version", m=metric_id)


def draft_beside(t: Project, call_id: int, metric_id: int, state: str) -> int:
    """A draft run's row of this metric on this conversation, written as the contract's signatures allow."""
    from app import analytics_store
    from app.db import session_scope
    from app.services import runs

    with session_scope() as db:
        run_id = runs.open_run(db, t.project_id, "draft", {metric_id: t.scoring(metric_id)})
    found = ref(call_id)
    [record] = [r for r in analytics_store.read_scores([found])[found.id] if r.metric_id == metric_id and r.run_scope_id == 0]
    analytics_store.write_scores([record.model_copy(update={"run_kind": "draft", "run_id": run_id, "run_scope_id": run_id, "state": state,
                                                            "value": state == "pass", "explanation": "a draft said so"})])
    return run_id


def results_as(monkeypatch, change) -> None:
    """`change(result, data)` alters every result on its way out of the judge: what B3-4's judge gives (§5.4's seams)."""
    from app.eval import engine

    real = engine.score_all

    async def score_all(metrics, data, llm_for, on_result=None, *args, **kwargs):
        def arrived(result):
            change(result, data)
            if on_result:
                on_result(result)

        results = await real(metrics, data, llm_for, arrived, *args, **kwargs)
        for result in results:
            change(result, data)
        return results

    monkeypatch.setattr(engine, "score_all", score_all)


def undecidable(monkeypatch, reasons: dict[int, str]) -> None:
    """A metric's errored result on a conversation that says UNSURE carries `reasons[metric_id]`, as B3-4's judge gives it."""

    def change(result, data):
        said = " ".join(t["content"] for t in data["transcript_json"])
        if "UNSURE" in said and result["status"] == "error" and result["metric_id"] in reasons:
            result["details"] = {**(result.get("details") or {}), "reason_code": reasons[result["metric_id"]]}

    results_as(monkeypatch, change)


def openai_judge(t: Project, monkeypatch, model: str) -> Judge:
    """The project's default judge is a real provider and `model`; only the call to the provider is stood in for."""
    from app.eval import judge as judge_module
    from app.providers import llm

    fake = Judge()
    monkeypatch.setattr(llm, "chat_json", fake)
    answers_turns(monkeypatch, judge_module, fake)
    use_openai(t, model)
    return fake


def use_openai(t: Project, model: str) -> None:
    t.ok("POST", "/credentials", json={"provider": "openai", "secret": "sk-synthetic-contract"}, status=(200, 201))
    default_judge(t, model)


def default_judge(t: Project, model: str) -> None:
    t.ok("PATCH", "/settings", json={"settings": {"judge_llm": {"provider": "openai", "model": model}}})


def old_agent(stores, project_id: int, channel: str) -> int:
    """A custom agent as a PR #113 install holds it, set to `voice` or `chat`."""
    return stores.one("INSERT INTO agents (project_id, name, description, language, provider, provider_config, loop_jobs, channel, created_at, "
                      "updated_at) VALUES (:p, :n, '', 'en', 'custom', '{}', '{}', :c, now(), now()) RETURNING id",
                      p=project_id, n=f"Agent {secrets.token_hex(3)}", c=channel)


def channels_of(t: Project, call_id: int) -> tuple[str, set[str], set[str]]:
    """The stored channel: the Postgres column, the conversation's ClickHouse rows and its score rows."""
    said = code_rows("SELECT channel FROM conversations FINAL WHERE project_id = {p:UInt64} AND conversation_id = {c:UInt64}",
                     p=t.project_id, c=call_id)
    assert said, f"conversation {call_id} has no ClickHouse row"
    return (one("SELECT channel FROM call_logs WHERE id = :i", i=call_id), {r["channel"] for r in said},
            {r["channel"] for r in scores_of(t.project_id, call_id)})


@contextlib.contextmanager
def running(stores):
    """The release as an install runs it: the app and both workers, on a test's own databases."""
    workers = []
    try:
        for queue in ("slow", "fast"):
            out = (Path(stores.data_dir) / f"worker-{queue}.log").open("w")
            workers.append(subprocess.Popen([sys.executable, "-m", "app.worker", "--queue", queue], cwd=BACKEND, env=stores.env(),
                                            stdout=out, stderr=subprocess.STDOUT))
        with stores.server() as (http, _):
            yield http
    finally:
        for process in workers:
            process.terminate()
            try:
                process.wait(20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(20)


def counted(t: Project, monkeypatch) -> tuple[int, int]:
    """8 pass, 2 fail, 5 error and 3 not_derivable on one Deciding metric; an informational metric beside it."""
    mid = t.code_metric("Greets", "A")
    info = t.code_metric("Mood", "B")
    t.deciding(mid)
    t.patch_metric(info, role="informational")
    undecidable(monkeypatch, {mid: "unverified_evidence"})
    for said in ["All good."] * 8 + ["FAIL-A FAIL-B"] * 2 + ["BOOM-A"] * 5 + ["UNSURE-A"] * 3:
        t.add(turns(said))
    settle(180)
    return mid, info


def add_text(t: Project, agent: int, name: str, content: str) -> dict:
    return t.ok("POST", f"/agents/{agent}/knowledge", json={"name": name, "text": content}, status=(201,))


def context_of(call_id: int) -> tuple[str, str, str, str]:
    """`services/context.context_for`: (the agent's prompt, the knowledge as JSON, sha256, pinned)."""
    from app.db import session_scope
    from app.models import CallLog
    from app.services.context import context_for

    with session_scope() as db:
        found = context_for(db, db.get_one(CallLog, call_id))
        return found.agent_prompt, json.dumps(found.knowledge, default=lambda o: getattr(o, "__dict__", str(o))), found.sha256, found.pinned


def snapshot_of(call_id: int):
    rows = sql("SELECT s.* FROM context_snapshots s JOIN call_logs c ON c.context_snapshot_id = s.id WHERE c.id = :i", i=call_id)
    return rows[0]._mapping if rows else None


def vapi_report(t: Project, agent: int | None, call: str, system: str = "") -> int:
    """A Vapi report of its call `call`, with the system prompt the call ran on when it says one. No `agent`: the report is
    posted for none and names none. The same `call` again is the platform sending that conversation once more."""
    start = 1796700000000
    messages = [{"role": "system", "message": system, "time": start, "secondsFromStart": 0}] if system else []
    messages += [{"role": "bot", "message": "Hi, this is Ava.", "time": start + 500, "secondsFromStart": 0.5},
                 {"role": "user", "message": "When do you open?", "time": start + 3000, "secondsFromStart": 3.0}]
    report = {"message": {"type": "end-of-call-report", "endedReason": "customer-ended-call", "startedAt": "2026-12-07T10:00:00.000Z",
                          "endedAt": "2026-12-07T10:00:12.000Z", "call": {"id": call, "type": "webCall"}, "artifact": {"messages": messages}}}
    query = "" if agent is None else f"?agent_id={agent}"
    call_id = t.ok("POST", f"/observability/v1/vapi/observe/{query}", as_=t.key, json=report, status=(201,))["id"]
    settle()
    assert one("SELECT agent_id FROM call_logs WHERE id = :i", i=call_id) == agent
    return call_id


def platform_call(t: Project, agent: int) -> int:
    """A Vapi report of a call that says which system prompt it ran on."""
    return vapi_report(t, agent, f"vapi-pinned-{secrets.token_hex(4)}", "PLATFORM-PROMPT-GAMMA: the one the call ran on.")


def trace_of(t: Project, agent: int, call_id: int, session: str) -> None:
    """An OpenTelemetry trace of the same conversation arrives, with no system prompt of its own, and joins it."""
    answer = t.client.post(f"/v1/traces?agent_id={agent}", content=otlp_json(session, secrets.token_hex(16)),
                           headers={**t.key, "Content-Type": "application/json"})
    assert answer.status_code == 200, answer.text
    settle()
    assert [r[0] for r in sql("SELECT id FROM call_logs WHERE project_id = :p AND external_id = :e", p=t.project_id, e=session)] == [call_id]
    assert one("SELECT count(*) FROM spans WHERE project_id = :p AND call_log_id = :c", p=t.project_id, c=call_id), "the trace did not join it"
