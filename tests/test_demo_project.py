# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The demo project: loading it (POST /api/v1/demo), deleting it, and the script that builds its file."""
import copy
import importlib.util
import io
import json
import secrets
import threading
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from app.services import scoring
from app import activity, demo_project, features, raw_payloads, recording_store, telemetry
from app.config import settings
from app.db import Base, session_scope
from app.enums import EnumString
from app.eval import engine
from app.main import app
from app.deps import Principal
from app.models import CallLog, Credential, Metric, Project, Score
from app.services import recording as recording_service
from app.services import scoring
from app.routers import demo as demo_router
from conftest import sign_in
from fastapi.testclient import TestClient
from sqlalchemy import JSON, Boolean, DateTime, Float, Integer, LargeBinary, func, select

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_demo_project.py"
_spec = importlib.util.spec_from_file_location("build_demo_project", SCRIPT)
builder = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(builder)

KEYS = list(builder.STARTERS)


def call(name, *, days_ago=2, clock="10:30", failed="", **extra):
    turns = [{"role": "caller", "content": "Hello?", "start_time": 0.0, "end_time": 1.0},
             {"role": "agent", "content": f"Hi, this is {name}.", "start_time": 1.5, "end_time": 4.0}]
    return {"group": name.split("-")[1], "external_id": name, "days_ago": days_ago, "time": clock, "duration_s": 4.0,
            "ended_reason": "customer-ended-call", "customer_number": "+91 00000 00001", "metadata": {"language": "en" if days_ago % 2 else "hi"},
            "dynamic_variables": {}, "transcript": turns, "expected_issues": [failed] if failed else [], **extra}


def results(failed=""):
    values = {"response_latency": 500, "call_ended_cleanly": True, "tool_call_success": None, "instruction_adherence": 5, "unsupported_claims": True}
    out = []
    for key in KEYS:
        value = {"unsupported_claims": False}.get(key, values[key]) if key == failed else values[key]
        out.append({"metric": key, "status": "ok" if value is not None else "not_applicable", "value": value,
                    "passed": None if value is None else key != failed, "explanation": "why", "evidence": [], "details": {}, "latency_ms": 5})
    return out


AGENTS = [{"group": g, "name": f"Agent {g}", "language": "en", "description": f"You are {g}."} for g in ("one", "two")]
CALLS = [call("demo-one-01", days_ago=1), call("demo-one-02", days_ago=3, failed="made up a price"), call("demo-two-01", days_ago=20, clock="23:59")]
RESULTS = {"demo-one-01": results(), "demo-one-02": results("unsupported_claims"), "demo-two-01": results()}


@pytest.fixture
def data(monkeypatch, tmp_path):
    """A small demo file on a server that offers it."""
    built = builder.build(AGENTS, CALLS, "mock/judge", RESULTS, start_call="demo-one-02")
    file = tmp_path / "demo_project.json"
    file.write_text(builder.as_text(built))
    monkeypatch.setattr(demo_project, "FILE", file)
    monkeypatch.setattr(settings, "env", "selfhost")
    return built


@pytest.fixture(scope="module")
def server():
    with TestClient(app) as c:
        sign_in(c)
        c.get("/api/v1/auth/me")  # the first organization takes over the first project, so the tests' get their own
        yield c


@pytest.fixture
def api(server, data):
    c = TestClient(app)
    c.org = f"Demo {secrets.token_hex(4)}"
    sign_in(c, c.org)
    c.pid = c.get("/api/v1/auth/me").json()["project"]["id"]
    return c


def counts(pid):
    """Rows of the project in each table that has a project_id. The system log is written in the background: left out."""
    with session_scope() as db:
        return {t.name: n for t in Base.metadata.sorted_tables if "project_id" in t.columns and t.name != "activity"
                and (n := db.scalar(select(func.count()).select_from(t).where(t.c.project_id == pid)))}


# loading


def test_loads_scored_calls_into_an_empty_project(api, monkeypatch):
    def never(*_, **__):
        raise AssertionError("the demo starts no work")

    for module, name in ((scoring, "_spawn"), (scoring, "_spawn_eval"), (recording_service, "_spawn_recording_fetch")):
        monkeypatch.setattr(module, name, never)
    assert api.get("/api/v1/features").json()["demo"] is True
    r = api.post("/api/v1/demo")
    assert r.status_code == 200, r.text
    loaded = r.json()
    assert (loaded["calls"], loaded["agents"]) == (3, 2)
    assert api.get("/api/v1/auth/me").json()["project"]["settings"]["demo"] == {
        "version": 1, "start_call_id": loaded["start_call_id"], "judge": "mock/judge"}
    start = api.get(f"/api/v1/calls/{loaded['start_call_id']}").json()
    assert (start["external_id"], start["status"], start["success"], start["source"]) == ("demo-one-02", "completed", False, "api")
    assert start["latency"]["turn_ms"] == [500] and all(s["counts"] for s in start["scores"]) and start["unscored_metrics"] == []
    metrics = {m["id"]: m for m in api.get("/api/v1/metrics").json()}
    for s in start["scores"]:
        m = metrics[s["metric_id"]]
        assert (s["metric_name"], s["metric_slug"], s["metric_version"], s["metric_type"], s["eval_type"]) == (
            m["name"], m["slug"], m["version"], m["type"], m["eval_type"])
        stored = datetime.fromisoformat(s["created_at"])
        assert timedelta(0) < stored - datetime.fromisoformat(start["call_started_at"]) < timedelta(minutes=5)

    with session_scope() as db:
        ids = list(db.scalars(select(CallLog.id).where(CallLog.project_id == api.pid)))
        assert engine.reconcile_calls(db, ids) == {}  # the app would work out the same verdicts


def test_the_pages_show_its_numbers(api):
    api.post("/api/v1/demo")
    m = api.get("/api/v1/monitor", params={"days": 30, "agent_id": "all"}).json()
    totals = m["totals"]
    assert (totals["calls"], totals["passed"], totals["failed"], totals["incomplete"]) == (3, 2, 1, 0)
    assert {r["name"]: r["calls"] for r in m["by_agent"]} == {"Agent one": 2, "Agent two": 1}
    assert api.get("/api/v1/monitor", params={"days": 7}).json()["totals"]["calls"] == 2
    assert api.get("/api/v1/overview/voice", params={"days": 30}).status_code == 200
    listed = api.get("/api/v1/calls", params={"days": 30, "success": "false"}).json()
    assert [(c["external_id"], c["failed_metrics"]) for c in listed] == [("demo-one-02", ["No Made-Up Information"])]


def test_times_are_in_the_projects_time_zone(api):
    api.patch("/api/v1/settings", json={"timezone": "Asia/Kolkata"})
    api.post("/api/v1/demo")
    zone = ZoneInfo("Asia/Kolkata")
    started = {c["external_id"]: datetime.fromisoformat(c["call_started_at"]).astimezone(zone) for c in api.get("/api/v1/calls").json()}
    assert started["demo-two-01"].strftime("%H:%M") == "23:59"
    assert (datetime.now(zone).date() - started["demo-two-01"].date()).days == 20


def test_a_time_still_to_come_moves_back_a_day():
    now = datetime(2026, 5, 10, 12, 0, tzinfo=timezone.utc)
    assert demo_project.call_start(0, "11:00", "UTC", now) == datetime(2026, 5, 10, 11, 0, tzinfo=timezone.utc)
    assert demo_project.call_start(0, "13:00", "UTC", now) == datetime(2026, 5, 9, 13, 0, tzinfo=timezone.utc)
    assert demo_project.call_start(1, "13:00", "Asia/Kolkata", now) == datetime(2026, 5, 9, 7, 30, tzinfo=timezone.utc)


def test_only_a_signed_in_admin(api):
    key = api.post("/api/v1/api-keys", json={"name": "k", "scope": "admin"}).json()["key"]
    member, plain = TestClient(app), TestClient(app)
    sign_in(member, api.org, role="viewer")
    for method in ("POST", "DELETE"):
        assert member.request(method, "/api/v1/demo").status_code == 403
        assert plain.request(method, "/api/v1/demo", headers={"X-API-Key": key}).status_code == 403
        assert plain.request(method, "/api/v1/demo").status_code == 401
    assert "agents" not in counts(api.pid)
    admin = TestClient(app)
    sign_in(admin, api.org, role="admin")
    assert admin.post("/api/v1/demo").status_code == 200


def test_a_project_with_an_agent_or_a_conversation_is_refused(api):
    other = TestClient(app)
    sign_in(other, f"{api.org} b")
    assert api.post("/api/v1/agents", json={"name": "Mine"}).status_code == 200
    assert other.post("/api/v1/calls/add", data={"transcript": "Agent: hi", "evaluate": "false"}).status_code == 200
    for c in (api, other):
        r = c.post("/api/v1/demo")
        assert r.status_code == 409 and "empty project" in r.json()["detail"]
    assert api.post("/api/v1/agents", json={"name": "Still works"}).status_code == 200


def test_a_changed_or_missing_starter_metric_is_refused(api):
    mid = api.get("/api/v1/metrics").json()[-1]["id"]
    for change in ({"enabled": False}, {"pass_condition": {"op": "==", "value": False}}, {"builtin_key": None}):
        with session_scope() as db:
            m = db.get_one(Metric, mid)
            before = {k: getattr(m, k) for k in change}
            for k, v in change.items():
                setattr(m, k, v)
        r = api.post("/api/v1/demo")
        assert r.status_code == 409 and "No Made-Up Information" in r.json()["detail"]
        assert set(counts(api.pid)) == {"metrics"}
        with session_scope() as db:
            for k, v in before.items():
                setattr(db.get_one(Metric, mid), k, v)
    assert api.post("/api/v1/demo").status_code == 200


def test_only_a_self_hosted_server_with_the_file_offers_it(api, monkeypatch, tmp_path):
    def refused():
        return api.get("/api/v1/features").json()["demo"] is False and api.post("/api/v1/demo").status_code == 404

    for env in ("", "production"):
        monkeypatch.setattr(settings, "env", env)
        assert not demo_project.offered()
    monkeypatch.setattr(settings, "env", "")
    assert refused()
    monkeypatch.setattr(settings, "env", "selfhost")
    with monkeypatch.context() as m:
        m.setattr(demo_project, "FILE", tmp_path / "none.json")
        assert refused()
    with monkeypatch.context() as m:
        m.setattr(features, "enabled", lambda key: key != "metrics")
        assert refused()
    assert demo_project.offered()


def test_a_failure_half_way_leaves_nothing(api, data):
    broken = copy.deepcopy(data)
    broken["calls"][-1]["scores"][-1]["status"] = "nonsense"
    demo_project.FILE.write_text(json.dumps(broken))
    assert TestClient(app, headers=dict(api.headers), raise_server_exceptions=False).post("/api/v1/demo").status_code == 500
    assert set(counts(api.pid)) == {"metrics"}
    assert "demo" not in api.get("/api/v1/auth/me").json()["project"]["settings"]


def test_two_clicks_at_once_load_it_once(api, monkeypatch):
    both = threading.Barrier(2)
    real = demo_project.offered
    monkeypatch.setattr(demo_project, "offered", lambda: (both.wait(10), real())[1])
    with ThreadPoolExecutor(2) as pool:
        answers = [f.result() for f in [pool.submit(api.post, "/api/v1/demo") for _ in range(2)]]
    assert sorted(r.status_code for r in answers) == [200, 409]
    assert counts(api.pid)["call_logs"] == 3


def test_settings_cannot_set_or_drop_the_mark(api):
    api.patch("/api/v1/settings", json={"settings": {"demo": {"version": 9}}})
    assert "demo" not in api.get("/api/v1/auth/me").json()["project"]["settings"]
    assert api.delete("/api/v1/demo").status_code == 409
    api.post("/api/v1/demo")
    mark = api.get("/api/v1/auth/me").json()["project"]["settings"]["demo"]
    for sent in ({"demo": None}, {}, {"demo": {"start_call_id": 1}, "judge_llm": {"provider": "openai"}}):
        r = api.patch("/api/v1/settings", json={"settings": sent, "name": api.org})
        assert r.status_code == 200 and r.json()["project"]["settings"]["demo"] == mark


# deleting


def row_for(table, made):
    """A row with every required column filled in and every foreign key set, whatever the table."""
    row = {}
    for col in table.columns:
        if fk := next(iter(col.foreign_keys), None):
            if fk.column.table.name in made:
                row[col.name] = made[fk.column.table.name]
        elif col.name == "project_id":
            row[col.name] = made["projects"]
        elif (col.primary_key and len(table.primary_key.columns) == 1) or col.nullable or col.default is not None or col.server_default is not None:
            continue
        elif isinstance(col.type, EnumString):
            row[col.name] = next(iter(col.type.enum))
        elif isinstance(col.type, JSON):
            row[col.name] = {}
        elif isinstance(col.type, DateTime):
            row[col.name] = datetime.now(timezone.utc)
        elif isinstance(col.type, Boolean):
            row[col.name] = False
        elif isinstance(col.type, (Integer, Float)):
            row[col.name] = 1
        elif isinstance(col.type, LargeBinary):
            row[col.name] = b""
        else:
            row[col.name] = secrets.token_hex(4)
    return row


def test_delete_removes_every_row_of_the_project_and_no_other(api, monkeypatch):
    """Every table of the app gets a row in the demo and in another project, so a table added later is covered too."""
    api.post("/api/v1/demo")
    other = TestClient(app)
    sign_in(other, f"{api.org} b")
    other_id = other.get("/api/v1/auth/me").json()["project"]["id"]
    made = {pid: {"projects": pid} for pid in (api.pid, other_id)}
    with session_scope() as db:
        for ids in made.values():
            for table in Base.metadata.sorted_tables:
                if table.name != "projects":
                    ids[table.name] = db.execute(table.insert().values(**row_for(table, ids)).returning(next(iter(table.primary_key.columns)))).scalar_one()
        db.get_one(CallLog, made[api.pid]["call_logs"]).recording_path = "demo.wav"
        db.get_one(CallLog, made[other_id]["call_logs"]).recording_path = "other.wav"
    before = counts(other_id)
    assert set(before) == {t.name for t in Base.metadata.sorted_tables if "project_id" in t.columns} - {"activity"}
    removed = []

    def remove(uri):
        assert not counts(api.pid)  # after the commit
        removed.append(uri)

    monkeypatch.setattr(recording_store, "remove", remove)
    r = api.delete("/api/v1/demo")
    assert r.status_code == 200 and r.json() == {"ok": True}
    assert removed == ["demo.wav"]
    assert counts(other_id) == before
    with session_scope() as db:
        assert db.get(Project, api.pid) is None and db.get(Project, other_id) is not None
        for table in Base.metadata.sorted_tables:
            if table.name not in ("projects", "activity"):
                left = set(db.scalars(select(next(iter(table.primary_key.columns)))))
                assert made[api.pid][table.name] not in left, table.name
                assert made[other_id][table.name] in left, table.name
    assert other.delete("/api/v1/demo").status_code == 409


def test_deleting_removes_the_saved_payloads(api):
    api.post("/api/v1/demo")
    assert api.post("/observability/v1/observe", json={"call_id": "added", "transcript_json": [{"role": "agent", "content": "Hi"}]}).status_code == 201
    with session_scope() as db:
        (body,) = raw_payloads.bodies(db, api.pid)
    assert Path(body).is_file()
    assert api.delete("/api/v1/demo").status_code == 200
    assert not Path(body).exists()


def test_deleting_leaves_no_system_log(api):
    api.post("/api/v1/demo")
    telemetry._sampler.queue.join()
    api.delete("/api/v1/demo")
    telemetry._sampler.queue.join()
    with session_scope() as db:
        assert list(db.scalars(select(activity.Activity.name).where(activity.Activity.project_id == api.pid))) == []


def test_deleting_the_only_project_puts_the_first_one_back(api, monkeypatch):
    """The first project holds the keys from .env; when the demo took it over, the next project must still get them."""
    monkeypatch.setattr(settings, "openai_api_key", "sk-test-only")
    api.post("/api/v1/demo")
    with session_scope() as db:  # inside a transaction that is rolled back, so the other tests' projects stay
        for pid in list(db.scalars(select(Project.id).where(Project.id != api.pid))):
            demo_project.delete_project(db, pid)
        db.flush()
        monkeypatch.setattr(db, "commit", db.flush)
        project = db.get_one(Project, api.pid)
        demo_router.delete_demo(Principal(project=project, user={"id": "u"}, role="admin"), db)
        first = db.scalars(select(Project)).one()
        assert first.id != api.pid and first.org_id is None and not first.settings.get("demo")
        assert len(demo_project.starter_metrics(db, first.id)) == 5
        assert db.scalars(select(Credential.provider).where(Credential.project_id == first.id)).all() == ["openai"]
        db.rollback()
        monkeypatch.undo()


# the build script


@pytest.fixture
def sources(tmp_path, monkeypatch):
    """selfhost/ with one example agent and one demo agent, two calls each."""
    folder = tmp_path / "selfhost"
    for source, group in (("examples", "one"), ("demo", "two")):
        (folder / source / "calls").mkdir(parents=True)
        (folder / source / "agents").mkdir()
        (folder / source / "agents" / f"{group}.json").write_text(json.dumps(next(a for a in AGENTS if a["group"] == group)))
        for n in (1, 2):
            c = call(f"{'example' if source == 'examples' else 'demo'}-{group}-0{n}", days_ago=n, description="note")
            del c["group"]
            if source == "examples":
                del c["days_ago"], c["time"]
                c["started_at"] = f"2026-01-0{n}T09:0{n}:00Z"
            (folder / source / "calls" / f"{group}-0{n}.json").write_text(json.dumps(c))
    (folder / "load_examples.py").write_text((SCRIPT.parents[1] / "selfhost" / "load_examples.py").read_text())
    monkeypatch.setattr(builder, "SELFHOST", folder)
    monkeypatch.setattr(builder.read_sources, "__defaults__", (folder,))
    monkeypatch.setattr(builder.build, "__defaults__", ("", None, "example-one-01"))
    return folder


def script(monkeypatch, *args):
    monkeypatch.setattr("sys.argv", ["build_demo_project.py", *args])
    return builder.main()


def test_the_built_file_is_stable_and_holds_no_notes(sources, monkeypatch, tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    assert script(monkeypatch, "--no-scores", "--out", str(a)) == 0 == script(monkeypatch, "--no-scores", "--out", str(b))
    assert a.read_bytes() == b.read_bytes() and a.read_bytes().endswith(b"}\n")
    built = json.loads(a.read_text())
    assert [(c["external_id"], c["days_ago"], c["time"]) for c in built["calls"]] == [
        ("demo-two-01", 1, "10:30"), ("demo-two-02", 2, "10:30"), ("example-one-01", 14, "09:01"), ("example-one-02", 7, "09:02")]
    assert all(not set(builder.NOTES) & set(c) and c["scores"] == [] and c["success"] is None for c in built["calls"])


def test_examples_keep_their_order_and_time_of_day():
    calls = [{"started_at": f"2026-01-{1 + i // 4:02}T{(i % 4) * 5:02}:00:00Z", "n": i} for i in range(28)]
    builder.spread(calls)
    now = datetime(2026, 5, 10, 12, 0, tzinfo=timezone.utc)
    starts = [demo_project.call_start(c["days_ago"], c["time"], "UTC", now) for c in sorted(calls, key=lambda c: c["n"])]
    assert starts == sorted(starts) and len(set(starts)) == 28
    assert min(c["days_ago"] for c in calls) == 1


def test_an_unknown_field_or_a_lost_turn_stops_the_build(sources):
    file = sources / "demo" / "calls" / "two-01.json"
    good = json.loads(file.read_text())
    file.write_text(json.dumps({**good, "secret_note": "x"}))
    with pytest.raises(builder.Problem, match="unknown field secret_note"):
        builder.read_sources()
    file.write_text(json.dumps({**good, "transcript": [*good["transcript"], {"role": "narrator", "content": "x"}]}))
    with pytest.raises(builder.Problem, match="drop or rewrite a turn"):
        builder.build(*builder.read_sources())


def test_scores_come_from_the_install_that_scored_the_calls(api, sources, monkeypatch, tmp_path, capsys):
    """--load-url, then --from-url, with the script's HTTP calls answered by the app."""
    key = api.post("/api/v1/api-keys", json={"name": "k", "scope": "admin"}).json()["key"]
    plain, out = TestClient(app), tmp_path / "built.json"

    def urlopen(req, timeout=None):
        r = plain.request(req.get_method(), req.full_url.removeprefix("http://bench.test"), content=req.data, headers=dict(req.header_items()))
        if r.status_code >= 400:
            raise urllib.error.HTTPError(req.full_url, r.status_code, "", {}, io.BytesIO(r.content))
        return io.BytesIO(r.content)

    def export():
        capsys.readouterr()
        code = script(monkeypatch, "--from-url", "http://bench.test", "--api-key", key, "--out", str(out))
        return code, "".join(capsys.readouterr())

    monkeypatch.setattr(builder.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(scoring, "_spawn_eval", lambda _: None)  # scored by hand below
    assert script(monkeypatch, "--load-url", "http://bench.test", "--api-key", key, "--group", "two") == 0
    code, said = export()
    assert code == 1 and "example-one-01: not there" in said and "demo-two-01: received, not completed" in said and not out.exists()

    assert script(monkeypatch, "--load-url", "http://bench.test", "--api-key", key) == 0
    failing = "example-one-01"
    with session_scope() as db:
        metrics = demo_project.starter_metrics(db, api.pid)
        for c in db.scalars(select(CallLog).where(CallLog.project_id == api.pid)):
            c.status = "completed"
            for s in results("unsupported_claims" if c.external_id == failing else ""):
                m = metrics[s["metric"]]
                details = {"judge_model": "mock/judge"} if m.type == "llm_judge" else {}
                db.add(Score(project_id=api.pid, call_log_id=c.id, metric_id=m.id, metric_name=m.name, metric_type=m.type, eval_type=m.eval_type,
                             **{**{k: v for k, v in s.items() if k != "metric"}, "details": details}))
    code, said = export()
    assert code == 0, said
    assert "3 of 4 as expected; 1 not (marked !!)" in said and "!! example-one-01  pass      fail    No Made-Up Information" in said
    built = json.loads(out.read_text())
    assert built["judge"] == "mock/judge" and builder.problems_in(built) == []
    assert {c["external_id"]: c["success"] for c in built["calls"]}[failing] is False
    first = out.read_bytes()
    assert export()[0] == 0 and out.read_bytes() == first
    assert not {"id", "metric_id", "project_id"} & {k for c in built["calls"] for k in (*c, *(k for s in c["scores"] for k in s))}

    with session_scope() as db:
        s = db.scalars(select(Score).where(Score.project_id == api.pid, Score.metric_type == "llm_judge")).first()
        s.status, s.value, s.passed, s.explanation = "error", None, None, "Judge failed: no credit"
    code, said = export()
    assert code == 1 and "errored: Judge failed: no credit" in said and out.read_bytes() == first


def test_the_file_never_names_the_install():
    built = builder.build(AGENTS, CALLS, "mock/judge", RESULTS, start_call="demo-one-02")
    with pytest.raises(builder.Problem, match="address or the API key"):
        builder.as_text(built, "mock/judge")
    built["judge"] = "https://models.example.com"
    with pytest.raises(builder.Problem, match="web address"):
        builder.as_text(built)


# the shipped file


def test_the_shipped_file_is_sound_and_loads(server, monkeypatch):
    shipped = demo_project.read()
    assert builder.problems_in(shipped) == []
    # never ship it without results: the first screen promises scored calls
    assert shipped["judge"] and "/" not in shipped["judge"]
    assert all({r["metric"] for r in c["scores"]} == set(KEYS) and isinstance(c["success"], bool) and not c["unscored"] for c in shipped["calls"])
    text = demo_project.FILE.read_text(encoding="utf-8")
    assert text == builder.as_text(shipped)  # as the script writes it
    monkeypatch.setattr(settings, "env", "selfhost")
    c = TestClient(app)
    sign_in(c, f"Shipped demo {secrets.token_hex(4)}")
    r = c.post("/api/v1/demo")
    assert r.status_code == 200, r.text
    assert (r.json()["calls"], r.json()["agents"]) == (len(shipped["calls"]), len(shipped["agents"]))
    with session_scope() as db:
        pid = db.get_one(CallLog, r.json()["start_call_id"]).project_id
        assert engine.reconcile_calls(db, list(db.scalars(select(CallLog.id).where(CallLog.project_id == pid)))) == {}
    assert c.get("/api/v1/monitor", params={"days": 30}).json()["totals"]["calls"] == len(shipped["calls"])
    assert c.delete("/api/v1/demo").status_code == 200


# the first project waits for the user's own


@pytest.mark.parametrize("mark", [{"demo": True}, {"metadata": '{"demo":true}'}, {"metadata": {"demo": True}}])
def test_a_demo_never_takes_the_first_project(mark):
    """The oldest project holds the keys from .env. A demo opened first gets a project of its own, and the user's own
    first project still takes the oldest one over; the next one starts fresh. (Rolled back: the test database's.)"""
    from app import deps

    with session_scope() as db:
        real_commit, db.commit = db.commit, db.flush
        try:
            for other in db.scalars(select(Project)):
                other.org_id = None
            db.flush()
            oldest = db.scalar(select(func.min(Project.id)))
            demo = deps.project_for(db, {"id": secrets.token_hex(8), "name": "Demo project", **mark})
            assert demo.id != oldest and demo.settings == {"demo_org": True}
            assert deps.project_for(db, {"id": secrets.token_hex(8), "name": "Mine"}).id == oldest
            assert deps.project_for(db, {"id": secrets.token_hex(8), "name": "Second"}).id not in (oldest, demo.id)
        finally:
            db.commit = real_commit
            db.rollback()


def test_an_ordinary_organization_is_not_a_demo():
    from app import deps

    for org in ({}, {"demo": False}, {"metadata": None}, {"metadata": "not json"}, {"metadata": '["demo"]'}, {"metadata": '{"demo":"yes"}'}, {"name": "Demo project", "slug": "demo-ab12c"}):
        assert deps._is_demo_org(org) is False
