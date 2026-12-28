# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Black-box contract tests for Test suites V1: the feature flag, the migration, the
routes for personas, profiles, suites and cases, the preflight and other launch refusals, tenancy, the Viewer role and
the builder. Nothing here runs a job."""
import re
import secrets
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from alembic import command
from app import features, main, permissions
from app import migrate as migrations
from app.db import session_scope
from app.models import Agent
from conftest import sign_in
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError
from test_b2_1_support import stores  # noqa: F401  (a database of the test's own)
from test_suites_support import Clinic, bot, client, clinic, empty_queue, model, sql  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
STARTERS = ["Adversarial", "Cooperative", "Hesitant", "Terse", "Typo-prone"]


def names(rows: list[dict]) -> list[str]:
    return sorted(r["name"] for r in rows)


# the feature

def test_the_feature_needs_agents_conversations_and_metrics_and_is_released():
    assert set(features.FEATURES["test_suites"]) == {"agents", "conversations", "metrics"}
    assert "test_suites" in features.RELEASED
    assert "test_suites" in features.parse("agents,conversations,metrics,test_suites")
    for missing in ("conversations", "metrics"):
        with pytest.raises(features.FeatureError, match=f"test_suites needs .*{missing}"):
            features.parse(",".join(k for k in ("agents", "conversations", "metrics", "test_suites") if k != missing))
    compose = (ROOT / "selfhost" / "compose.yaml").read_text()
    default = re.search(r"FEATURES: \$\{FEATURES:-([a-z_,]+)\}", compose)
    assert default and "test_suites" in default[1].split(",")


def test_with_the_feature_off_its_routes_are_404(clinic):
    suite = clinic.suite(clinic.agent())
    paths = ["/test-personas", "/test-profiles", "/test-suites", f"/test-suites/{suite}", "/test-runs"]
    for path in paths:
        assert clinic.get(path).status_code == 200, path
    small = FastAPI()
    permissions.install(small)
    main.mount(small, set(features.FEATURES) - {"test_suites"})
    off = TestClient(small)
    for path in paths:
        assert off.get(f"/api/v1{path}", headers=clinic.headers).status_code == 404, path
    for path in ("/test-suites", f"/test-suites/{suite}/runs", "/test-suites/builder/chat", "/test-personas"):
        assert off.post(f"/api/v1{path}", json={}, headers=clinic.headers).status_code in (404, 405), path
    assert off.get("/api/v1/agents", headers=clinic.headers).status_code == 200


# the migration

def test_the_migration_upgrades_a_database_that_has_rows(stores):  # noqa: F811
    stores.upgrade_to("c3f1a0b2d408")
    project = stores.project()
    insert = ("INSERT INTO call_logs (project_id, source, external_id, status, unscored, transcript, duration_s, ended_reason, "
              "recording_url, recording_path, customer_number, latency, metadata, dynamic_variables, error, environment, created_at, started_at, "
              "started_at_source) VALUES (:p, 'api', :x, 'completed', 0, '[]', 0, '', '', '', '', '{}', '{}', '{}', '', :e, now(), now(), 'received')")
    stores.sql(insert, p=project, x="kept", e="production")
    with pytest.raises(IntegrityError):
        stores.sql(insert, p=project, x="early", e="test")

    migrations.migrate(stores.engine)
    assert stores.sql("SELECT version_num FROM alembic_version")[0][0] == "c3f1a0b2d411"
    stores.sql(insert, p=project, x="rehearsal", e="test")
    with pytest.raises(IntegrityError):
        stores.sql(insert, p=project, x="bad", e="staging")
    assert [r[0] for r in stores.sql("SELECT external_id FROM call_logs ORDER BY id")] == ["kept", "rehearsal"]

    wanted = {
        "test_personas": {"name", "behavior", "language", "is_starter", "voice_config", "updated_at"},
        "test_profiles": {"name", "main_agent_variables", "testing_agent_variables", "updated_at"},
        "test_suites": {"agent_id", "name", "description", "updated_at"},
        "test_cases": {"suite_id", "name", "mode", "goal", "script", "expected_outcome", "metric_ids", "persona_id", "profile_id",
                       "language", "max_turns", "exit_phrases", "stop_on_transfer", "position", "updated_at"},
        "test_suite_runs": {"suite_id", "agent_id", "status", "execution_mode", "channel", "snapshot", "total", "error", "started_at", "finished_at"},
        "test_run_results": {"run_id", "case_id", "position", "repeat", "status", "call_log_id", "checks", "metrics", "error", "started_at", "finished_at"},
    }
    for table, columns in wanted.items():
        have = {r[0] for r in stores.sql("SELECT column_name FROM information_schema.columns WHERE table_name = :t", t=table)}
        assert columns | {"id", "project_id", "created_at"} <= have, (table, columns - have)
        indexed = [r[0] for r in stores.sql("SELECT indexdef FROM pg_indexes WHERE tablename = :t", t=table)]
        assert any(re.search(r"\(project_id[,)]", d) for d in indexed), f"{table}.project_id is indexed: {indexed}"

    def constraints(table: str) -> str:
        rows = stores.sql("SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conrelid = CAST(:relation AS regclass) "
                          "UNION ALL SELECT indexdef FROM pg_indexes WHERE tablename = :name", relation=table, name=table)
        return "\n".join(r[0] for r in rows)

    for table, values in {"test_cases": ["goal", "script"], "test_suite_runs": ["queued", "completed", "live_http", "prompt_simulation"],
                          "test_run_results": ["inconclusive", "no_verdict"]}.items():
        checks = "\n".join(line for line in constraints(table).splitlines() if line.startswith("CHECK"))
        assert all(f"'{v}'" in checks for v in values), (table, checks)
    assert re.search(r"\(project_id, name\)", constraints("test_personas"))
    assert re.search(r"\(project_id, name\)", constraints("test_profiles"))
    assert re.search(r"\(run_id, \"?position\"?\)", constraints("test_run_results"))
    with stores.engine.begin() as conn:
        command.check(migrations.alembic_config(conn))  # models.py and the migrations agree


# personas

def test_the_starters_are_seeded_once_and_a_deleted_one_stays_gone(clinic):
    first = clinic.ok(clinic.get("/test-personas"))
    assert names(first) == STARTERS
    assert all(p["is_starter"] is True and p["behavior"].strip() and p["language"] == "en" for p in first), first
    terse = next(p for p in first if p["name"] == "Terse")
    calm = next(p for p in first if p["name"] == "Cooperative")
    assert clinic.ok(clinic.patch(f"/test-personas/{calm['id']}", {"behavior": "Agrees with everything."}))["behavior"] == "Agrees with everything."
    clinic.ok(clinic.delete(f"/test-personas/{terse['id']}"))
    again = clinic.ok(clinic.get("/test-personas"))
    assert names(again) == [n for n in STARTERS if n != "Terse"]
    for persona in again:
        clinic.ok(clinic.delete(f"/test-personas/{persona['id']}"))
    assert clinic.ok(clinic.get("/test-personas")) == []


def test_two_first_reads_at_once_seed_one_set(clinic):
    with ThreadPoolExecutor(8) as pool:
        answers = list(pool.map(lambda _: clinic.get("/test-personas"), range(8)))
    assert [a.status_code for a in answers] == [200] * 8, [a.text for a in answers if a.status_code != 200]
    assert names(clinic.ok(clinic.get("/test-personas"))) == STARTERS
    assert clinic.count("test_personas") == 5


def test_personas_are_made_and_forked_with_their_voice_config(clinic):
    made = clinic.ok(clinic.post("/test-personas", {"name": "Worried parent", "behavior": "Asks twice."}))
    assert (made["language"], made["is_starter"], made["voice_config"]) == ("en", False, None), made
    voice = clinic.ok(clinic.patch(f"/test-personas/{made['id']}", {"voice_config": {"voice": "vikas"}}))["voice_config"]
    assert voice["voice"] == "vikas", voice
    fork = clinic.ok(clinic.post(f"/test-personas/{made['id']}/fork"))
    assert (fork["name"], fork["behavior"]) == ("Worried parent (copy)", "Asks twice.") and fork["id"] != made["id"]
    edited = clinic.ok(clinic.patch(f"/test-personas/{made['id']}", {"behavior": "Asks three times."}))
    assert fork["voice_config"] == edited["voice_config"] == voice
    listed = {p["id"]: p["voice_config"] for p in clinic.ok(clinic.get("/test-personas"))}
    assert listed[made["id"]] == listed[fork["id"]] == voice

    assert clinic.post("/test-personas", {"name": "Worried parent", "behavior": "x"}).status_code in (409, 422)
    assert clinic.patch(f"/test-personas/{fork['id']}", {"name": "Worried parent"}).status_code in (409, 422)
    assert clinic.post(f"/test-personas/{made['id']}/fork").status_code < 500
    clinic.ok(Clinic(clinic.client, None).post("/test-personas", {"name": "Worried parent", "behavior": "x"}))  # another project


# profiles

def test_profile_variables_are_flat_strings(clinic):
    made = clinic.ok(clinic.post("/test-profiles", {"name": "Asha", "main_agent_variables": {"patient_id": "P-1", "age": 41, "vip": True},
                                                    "testing_agent_variables": {"_dob": "1990-02-03", "balance2": 12.5}}))
    assert made["main_agent_variables"]["patient_id"] == "P-1" and made["main_agent_variables"]["age"] == "41"
    assert made["main_agent_variables"]["vip"].lower() == "true"
    assert made["testing_agent_variables"] == {"_dob": "1990-02-03", "balance2": "12.5"}
    for side in ("main_agent_variables", "testing_agent_variables"):
        for bad in ({"a": {"b": "c"}}, {"a": ["b"]}, {"1abc": "x"}, {"a-b": "x"}, {"a b": "x"}, {"": "x"}, {"test_profile.a": "x"}):
            refused = clinic.post("/test-profiles", {"name": f"bad {secrets.token_hex(4)}", side: bad})
            assert refused.status_code == 422, (side, bad, refused.status_code, refused.text)
        assert clinic.patch(f"/test-profiles/{made['id']}", {side: {"a": {"b": "c"}}}).status_code == 422
    assert [p["name"] for p in clinic.ok(clinic.get("/test-profiles"))] == ["Asha"]
    assert clinic.post("/test-profiles", {"name": "Asha"}).status_code in (409, 422)


# suites and cases

def test_suites_and_cases_are_made_changed_and_listed(clinic):
    agent = clinic.agent("Reception")
    other = clinic.agent("Billing")
    suite = clinic.suite(agent)
    clinic.suite(other)
    case = clinic.ok(clinic.post(f"/test-suites/{suite}/cases", {"name": "Cancel", "goal": "Cancel a cleaning."}))
    assert (case["mode"], case["max_turns"], case["stop_on_transfer"], case["exit_phrases"], case["expected_outcome"], case["metric_ids"]) == \
        ("goal", 15, True, [], [], []), case
    assert case["persona_id"] is None and case["profile_id"] is None

    [row] = clinic.ok(clinic.get("/test-suites", agent_id=agent))
    assert (row["id"], row["case_count"], row["last_run"]) == (suite, 1, None) and row["agent_name"].startswith("Reception"), row
    assert len(clinic.ok(clinic.get("/test-suites"))) == 2
    detail = clinic.ok(clinic.get(f"/test-suites/{suite}"))
    assert [c["id"] for c in detail["cases"]] == [case["id"]]

    assert clinic.ok(clinic.patch(f"/test-suites/{suite}", {"name": "Late cancellations"}))["name"] == "Late cancellations"
    assert clinic.ok(clinic.patch(f"/test-cases/{case['id']}", {"max_turns": 4}))["max_turns"] == 4
    script = {"role": "A patient", "first_message": "Hi", "turns": [{"when": "", "say": "Cancel it", "mode": "intent", "then": [
        {"when": "fee", "say": "Fine", "mode": "fixed"}]}]}
    scripted = clinic.ok(clinic.post(f"/test-suites/{suite}/cases", {"name": "Scripted", "mode": "script", "script": script}))
    assert scripted["script"]["turns"][0]["when"] == "" and scripted["script"]["turns"][0]["then"][0]["say"] == "Fine", scripted

    for bad in ({"goal": "no name"}, {"name": " ", "goal": "blank name"}, {"name": "No goal"}, {"name": "No turns", "mode": "script"},
                {"name": "Empty turns", "mode": "script", "script": {"role": "x", "first_message": "Hi", "turns": []}},
                {"name": "Odd mode", "mode": "voice", "goal": "x"},
                {"name": "Odd turn", "mode": "script", "script": {"turns": [{"when": "a", "say": "b", "mode": "shout"}]}}):
        refused = clinic.post(f"/test-suites/{suite}/cases", bad)
        assert refused.status_code == 422, (bad, refused.status_code, refused.text)
    assert clinic.count("test_cases") == 2
    clinic.ok(clinic.delete(f"/test-cases/{scripted['id']}"))
    assert clinic.count("test_cases") == 1


# preflight and other refusals

def nothing_started(clinic) -> None:
    assert (clinic.count("test_suite_runs"), clinic.count("test_run_results")) == (0, 0)
    assert sql("SELECT count(*) FROM procrastinate_jobs WHERE task_name = 'run_test_suite'")[0][0] == 0


def test_preflight_lists_every_placeholder_without_a_value(clinic, bot):
    pharmacy = bot()
    suite = clinic.suite(clinic.live_agent(pharmacy))
    profile = clinic.profile(main={"in_main": "1", "blank_main": "  "}, testing={"in_testing": "2", "empty": ""}, name="Half filled")
    script = {"role": "Role {{in_role}} {{in_main}}", "first_message": "Hi {{in_first}} {{in_testing}}", "turns": [
        {"when": "{{in_when}}", "say": "{{in_say}} {{test_profile.empty}}", "mode": "fixed",
         "then": [{"when": "{{in_then_when}}", "say": "{{test_profile.in_then_say}}", "mode": "intent"}]}]}
    scripted = clinic.case(suite, "Scripted", mode="script", goal="", script=script, profile_id=profile,
                           expected_outcome=["mentions {{in_expected}}", "and {{blank_main}}"])
    bare = clinic.case(suite, "No profile", goal="Cancel {{in_goal}} {{test_profile.in_goal}}")

    refused = clinic.launch(suite, repeats=2)
    assert refused.status_code == 422, refused.text
    detail = refused.json()["detail"]
    assert detail["code"] == "missing_variables" and detail["message"].strip()
    got = [(m["case_id"], m["case_name"], m["profile_id"], m["profile_name"] or None, m["field"]) for m in detail["missing"]]
    fields = ("in_role", "in_first", "in_when", "in_say", "empty", "in_then_when", "in_then_say", "in_expected", "blank_main")
    expected = {(scripted, "Scripted", profile, "Half filled", f) for f in fields} | {(bare, "No profile", None, None, "in_goal")}
    assert set(got) == expected and len(got) == len(expected), got
    nothing_started(clinic)
    assert pharmacy.seen == []


def test_preflight_looks_only_at_the_selected_cases_and_the_profile_used(clinic):
    suite = clinic.suite(clinic.agent())
    full = clinic.profile(main={"who": "Asha"})
    hollow = clinic.profile(name="Hollow")
    good = clinic.case(suite, "good", goal="Cancel for {{who}}.", profile_id=full)
    clinic.case(suite, "bad", goal="Cancel for {{nobody}}.")

    refused = clinic.launch(suite, case_ids=[good], profile_id=hollow)
    assert refused.status_code == 422, refused.text
    assert [(m["case_id"], m["profile_id"], m["field"]) for m in refused.json()["detail"]["missing"]] == [(good, hollow, "who")]
    nothing_started(clinic)
    assert clinic.ok(clinic.launch(suite, case_ids=[good]))["total"] == 1


def test_other_launch_refusals(clinic):
    agent = clinic.agent()
    empty = clinic.suite(agent)
    suite = clinic.suite(agent)
    case = clinic.case(suite)

    def refused(who, suite_id, **body) -> None:
        answer = who.launch(suite_id, **body)
        assert answer.status_code == 422, (body, answer.status_code, answer.text)

    refused(clinic, empty)
    assert isinstance(clinic.launch(empty).json()["detail"], str)
    for repeats in (0, 6):
        refused(clinic, suite, repeats=repeats)

    nobody = Clinic(clinic.client, None)
    bare = nobody.suite(nobody.agent())
    nobody.case(bare)
    answer = nobody.launch(bare)
    assert answer.status_code == 422 and isinstance(answer.json()["detail"], str), answer.text
    nobody.ok(nobody.patch("/settings", {"settings": {"judge_llm": {"provider": "mock"}}}))
    answer = nobody.launch(bare)
    assert answer.status_code == 422 and isinstance(answer.json()["detail"], str), answer.text
    nothing_started(clinic)
    nothing_started(nobody)

    for i in range(40):
        clinic.case(suite, f"more {i}")
    refused(clinic, suite, repeats=5)  # 41 cases, five times: 205
    nothing_started(clinic)
    assert clinic.ok(clinic.launch(suite, case_ids=[c["id"] for c in clinic.ok(clinic.get(f"/test-suites/{suite}"))["cases"] if c["id"] != case],
                                   repeats=5))["total"] == 200


def test_runs_are_listed_newest_first(clinic):
    agent, other = clinic.agent("one"), clinic.agent("two")
    suite, second = clinic.suite(agent), clinic.suite(other)
    clinic.case(suite)
    clinic.case(second)
    ids = [clinic.ok(clinic.launch(s))["id"] for s in (suite, suite, second)]
    assert [r["id"] for r in clinic.ok(clinic.get("/test-runs"))] == ids[::-1]
    assert [r["id"] for r in clinic.ok(clinic.get("/test-runs", suite_id=suite))] == ids[1::-1]
    assert [r["id"] for r in clinic.ok(clinic.get("/test-runs", agent_id=other))] == ids[2:]
    assert [r["id"] for r in clinic.ok(clinic.get("/test-runs", limit=1))] == ids[2:]


# tenancy and roles

def everything_of(owner: Clinic) -> dict:
    agent = owner.agent("theirs")
    suite = owner.suite(agent, "Theirs")
    made = {"agent": agent, "suite": suite, "persona": owner.persona("Theirs."), "profile": owner.profile(main={"a": "THEIR-VALUE"}),
            "metric": owner.metric("METRIC-PASS"), "credential": owner.secret("THEIR-BOT-SECRET-5581")}
    made["case"] = owner.case(suite, "Their case")
    made["run"] = owner.ok(owner.launch(suite))["id"]
    empty_queue()
    return made


def writes(ids: dict) -> list[tuple[str, str, dict | None]]:
    return [
        ("PATCH", f"/test-personas/{ids['persona']}", {"behavior": "taken"}),
        ("POST", f"/test-personas/{ids['persona']}/fork", {}),
        ("DELETE", f"/test-personas/{ids['persona']}", None),
        ("PATCH", f"/test-profiles/{ids['profile']}", {"name": "taken"}),
        ("DELETE", f"/test-profiles/{ids['profile']}", None),
        ("PATCH", f"/test-suites/{ids['suite']}", {"name": "taken"}),
        ("POST", f"/test-suites/{ids['suite']}/cases", {"name": "planted", "goal": "x"}),
        ("PATCH", f"/test-cases/{ids['case']}", {"name": "taken"}),
        ("POST", f"/test-suites/{ids['suite']}/runs", {}),
        ("DELETE", f"/test-cases/{ids['case']}", None),
        ("DELETE", f"/test-suites/{ids['suite']}", None),
    ]


def reads(ids: dict) -> list[str]:
    return [f"/test-suites/{ids['suite']}", f"/test-runs/{ids['run']}"]


def state(owner: Clinic) -> list:
    return [owner.ok(owner.get(p)) for p in ("/test-personas", "/test-profiles", "/test-suites", "/test-runs")]


def test_another_projects_ids_are_404(client, model, bot):
    owner, stranger = Clinic(client, model), Clinic(client, model)
    theirs = everything_of(owner)
    before = state(owner)
    pharmacy = bot()
    for path in reads(theirs):
        assert stranger.get(path).status_code == 404, path
        assert owner.get(path).status_code == 200, path
    for method, path, body in writes(theirs):
        answer = stranger.request(method, path, body)
        assert answer.status_code == 404, (method, path, answer.status_code, answer.text)
    answer = stranger.post(f"/agents/{theirs['agent']}/chat-target/test", {"url": pharmacy.url})
    assert answer.status_code == 404, answer.text
    assert owner.post(f"/agents/{theirs['agent']}/chat-target/test", {"url": pharmacy.url}).status_code == 200
    builder = {"agent_id": theirs["agent"], "messages": [{"role": "user", "content": "BUILDERMARK late fees"}]}
    assert stranger.post("/test-suites/builder/chat", builder).status_code in (404, 422)
    for path, params in (("/test-suites", {"agent_id": theirs["agent"]}), ("/test-runs", {"suite_id": theirs["suite"]}),
                         ("/test-runs", {"agent_id": theirs["agent"]}), ("/test-profiles", {}), ("/test-suites", {}), ("/test-runs", {})):
        answer = stranger.get(path, **params)
        assert answer.status_code == 404 or answer.json() == [], (path, params, answer.text)
    assert state(owner) == before


def test_another_projects_ids_in_a_body_are_refused(client, model, bot):
    owner, stranger = Clinic(client, model), Clinic(client, model)
    theirs = everything_of(owner)
    pharmacy = bot()
    agent = stranger.live_agent(pharmacy)
    suite = stranger.suite(agent)
    case = stranger.case(suite, "mine")

    def refused(method: str, path: str, body: dict) -> None:
        answer = stranger.request(method, path, body)
        assert answer.status_code in (404, 422), (method, path, body, answer.status_code, answer.text)

    refused("POST", "/test-suites", {"agent_id": theirs["agent"], "name": "planted"})
    for foreign in ({"persona_id": theirs["persona"]}, {"profile_id": theirs["profile"]}, {"metric_ids": [theirs["metric"]]}):
        refused("POST", f"/test-suites/{suite}/cases", {"name": "planted", "goal": "x", **foreign})
        refused("PATCH", f"/test-cases/{case}", foreign)
    for foreign in ({"persona_id": theirs["persona"]}, {"profile_id": theirs["profile"]}, {"case_ids": [theirs["case"]]},
                    {"case_ids": [case, theirs["case"]]}):
        refused("POST", f"/test-suites/{suite}/runs", foreign)
    refused("PATCH", f"/agents/{agent}", {"provider_config": {"chat_target": {"url": pharmacy.url, "credential_id": theirs["credential"]}}})
    refused("POST", f"/agents/{agent}/chat-target/test", {"url": pharmacy.url, "credential_id": theirs["credential"]})
    refused("POST", "/test-suites/builder/chat", {"agent_id": agent, "suite_id": theirs["suite"],
                                                  "messages": [{"role": "user", "content": "BUILDERMARK late fees"}]})
    assert pharmacy.seen == [], "another project's secret or test was used"
    assert stranger.count("test_cases") == 1 and stranger.count("test_suite_runs") == 0 and stranger.count("test_suites") == 1
    [mine] = stranger.ok(stranger.get(f"/test-suites/{suite}"))["cases"]
    assert (mine["persona_id"], mine["profile_id"], mine["metric_ids"]) == (None, None, [])


def test_a_viewer_reads_and_cannot_write(client, model, bot):
    owner = Clinic(client, model)
    ids = everything_of(owner)
    pharmacy = bot()
    viewer = owner.viewer()
    for path in ["/test-personas", "/test-profiles", "/test-suites", "/test-runs", *reads(ids)]:
        assert owner.request("GET", path, headers=viewer).status_code == 200, path
    before = state(owner)
    more = [("POST", "/test-personas", {"name": "v", "behavior": "v"}), ("POST", "/test-profiles", {"name": "v"}),
            ("POST", "/test-suites", {"agent_id": ids["agent"], "name": "v"}),
            ("POST", "/test-suites/builder/chat", {"agent_id": ids["agent"], "messages": [{"role": "user", "content": "BUILDERMARK x"}]}),
            ("POST", f"/agents/{ids['agent']}/chat-target/test", {"url": pharmacy.url})]
    for method, path, body in [*writes(ids), *more]:
        answer = owner.request(method, path, body, headers=viewer)
        assert answer.status_code == 403, (method, path, answer.status_code, answer.text)
    assert state(owner) == before and pharmacy.seen == [] and model.of("builder") == []


def test_a_viewers_read_seeds_nothing_and_an_admins_does(clinic):
    """A viewer's GET writes nothing (docs/backend/app/permissions.md): the starters come with an admin's first GET."""
    viewer = clinic.viewer()

    def project_row() -> str:
        return sql("SELECT row_to_json(t)::text FROM projects t WHERE id = :p", p=clinic.pid)[0][0]

    def seen_by_viewer() -> list[dict]:
        answer = clinic.request("GET", "/test-personas", headers=viewer)
        assert answer.status_code == 200, answer.text
        return answer.json()

    before = project_row()
    assert seen_by_viewer() == [] and seen_by_viewer() == []
    assert clinic.count("test_personas") == 0 and project_row() == before
    assert names(clinic.ok(clinic.get("/test-personas"))) == STARTERS
    assert names(seen_by_viewer()) == STARTERS


# the builder

def stored_rows(clinic) -> list[int]:
    return [clinic.count(t) for t in ("test_personas", "test_profiles", "test_suites", "test_cases", "test_suite_runs")]


def ask(clinic, agent: int, suite: int | None = None):
    body = {"agent_id": agent, "messages": [{"role": "user", "content": "BUILDERMARK: patients cancelling late must hear the fee."}]}
    return clinic.post("/test-suites/builder/chat", body if suite is None else {**body, "suite_id": suite})


def test_the_builder_asks_and_stores_nothing(clinic, model):
    agent = clinic.agent()
    suite = clinic.suite(agent)
    clinic.ok(clinic.get("/test-personas"))
    clinic.metric("METRIC-PASS")
    clinic.profile(main={"known": "x"}, name="EXISTING-PROFILE-NAME")
    before = stored_rows(clinic)
    answer = clinic.ok(ask(clinic, agent, suite))
    assert set(answer) == {"reply", "proposal"} and answer["reply"].strip() and answer["proposal"] is None, answer
    told = "\n".join(r["text"] for r in model.of("builder"))
    for part in ("Sunrise Dental Clinic", "Cooperative", "EXISTING-PROFILE-NAME", "METRIC-PASS"):
        assert part in told, part
    assert stored_rows(clinic) == before


def test_the_builder_proposes_cases_and_leaves_creating_them_to_the_page(clinic, model):
    agent = clinic.agent()
    clinic.ok(clinic.get("/test-personas"))
    model.builder_want = {"reply": "Here is one case. Check the made up values.", "proposal": {
        "profiles": [{"name": "Late canceller", "main_agent_variables": {"patient_id": "P-9"}, "testing_agent_variables": {"date_of_birth": "1990-02-03"}}],
        "cases": [{"name": "Hears the fee", "mode": "goal", "goal": "Cancel; you were born on {{date_of_birth}}.", "script": None,
                   "expected_outcome": ["The assistant states the late fee"], "persona_name": "Cooperative", "profile_name": "Late canceller",
                   "max_turns": 6}]}}
    before = stored_rows(clinic)
    answer = clinic.ok(ask(clinic, agent))
    proposal = answer["proposal"]
    assert proposal and answer["reply"].strip(), answer
    [profile], [case] = proposal["profiles"], proposal["cases"]
    assert (profile["name"], profile["main_agent_variables"], profile["testing_agent_variables"]) == \
        ("Late canceller", {"patient_id": "P-9"}, {"date_of_birth": "1990-02-03"})
    assert (case["name"], case["mode"], case["profile_name"], case["persona_name"], case["max_turns"]) == \
        ("Hears the fee", "goal", "Late canceller", "Cooperative", 6)
    assert stored_rows(clinic) == before


def test_a_proposal_with_unfilled_placeholders_is_repaired_once_and_then_left_out(clinic, model):
    agent = clinic.agent()
    model.builder_want = {"reply": "Here.", "proposal": {"profiles": [], "cases": [
        {"name": "Unfilled", "mode": "goal", "goal": "Cancel {{never_filled}}.", "script": None, "expected_outcome": [],
         "persona_name": None, "profile_name": None, "max_turns": 5}]}}
    answer = clinic.ok(ask(clinic, agent))
    assert answer["proposal"] is None and answer["reply"].strip() and answer["reply"] != "Here.", answer
    assert len(model.of("builder")) == 2, "asked once, repaired once"
    assert clinic.count("test_cases") == 0 and clinic.count("test_profiles") == 0


def test_the_builder_without_a_model_is_422(client):
    nobody = Clinic(client, None)
    agent = nobody.agent()
    answer = ask(nobody, agent)
    assert answer.status_code == 422, answer.text


def test_the_builder_needs_an_agent_of_the_project(clinic):
    with session_scope() as db:
        other = sign_in(None, f"Elsewhere {secrets.token_hex(3)}")
        theirs = clinic.client.get("/api/v1/auth/me", headers=other).json()["project"]["id"]
        agent = Agent(project_id=theirs, name="theirs")
        db.add(agent)
        db.flush()
        agent_id = agent.id
    assert ask(clinic, agent_id).status_code in (404, 422)
    assert ask(clinic, clinic.agent()).status_code == 200
