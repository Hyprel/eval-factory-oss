# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B2-1 (spine and ClickHouse): the contract tests of BUCKET2-CONTRACT.md §4.9 about migrations, commands, processes and
lint. The number in each test's name is its invariant there. Each test that needs stores makes a Postgres and a
ClickHouse database of its own and drops them; none stops the shared servers. Every row here is synthetic."""
import ast
import json
import re
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from app.db import session_scope
from app.models import Metric
from test_b2_1_support import (
    BACKEND,
    PREVIOUS_HEAD,
    ROOT,
    Proxy,
    Tenant,
    ch,
    client,  # noqa: F401
    conversation,
    free_port,
    ingest,
    stores,  # noqa: F401
    turn,
    wait_until,
    with_address,
)

BASE_COMMIT = "3307328cb625cbdf2106b8f3dfc0c0425a875aec"
TABLES = ("conversations", "conversation_steps", "eval_scores")
TRANSCRIPT = json.dumps([{"role": "caller", "content": "Synthetic question.", "start_time": 0.0, "end_time": 1.0},
                         {"role": "agent", "content": "Synthetic answer.", "start_time": 2.0, "end_time": 3.0}])


def legacy_insert(stores, project_id: int, source: str = "api", external_id: str = "", environment=None) -> int:
    """A row as it stands at PREVIOUS_HEAD, before the migration under test."""
    return stores.one(
        "INSERT INTO call_logs (project_id, source, external_id, status, unscored, transcript, duration_s, ended_reason, recording_url, "
        "recording_path, customer_number, latency, metadata, dynamic_variables, error, environment, call_started_at, created_at) VALUES "
        "(:p, :s, :e, 'completed', 0, CAST(:t AS json), 3, '', '', '', '', '{}', '{}', '{}', '', :env, NULL, now()) RETURNING id",
        p=project_id, s=source, e=external_id, t=TRANSCRIPT, env=environment)


def metric(stores, project_id: int, name: str) -> int:
    return stores.one(
        "INSERT INTO metrics (project_id, name, slug, description, type, eval_type, enum_values, prompt, code, trigger, trigger_prompt, trigger_code, "
        "pass_condition, model, enabled, version, category, criteria, created_at, updated_at) VALUES (:p, :n, :n, '', 'llm_judge', 'binary', '[]', "
        "'Grade it.', '', 'always', '', '', '{}', '{}', true, 1, '', '', now(), now()) RETURNING id", p=project_id, n=name)


def score(stores, project_id: int, call_id: int, metric_id: int, status: str = "ok", passed=True):
    value = None if status != "ok" else ("true" if passed or passed is None else "false")
    stores.sql(
        "INSERT INTO scores (project_id, call_log_id, metric_id, metric_name, metric_slug, metric_version, metric_type, eval_type, status, value, passed, "
        "explanation, evidence, details, latency_ms, created_at) VALUES (:p, :c, :m, 'Synthetic', 'synthetic', 1, 'llm_judge', 'binary', :s, "
        "CAST(:v AS json), :ok, 'synthetic', '[]', '{}', 0, now())", p=project_id, c=call_id, m=metric_id, s=status, v=value, ok=passed)


def test_18_migrate_fills_the_new_columns_of_rows_that_were_already_there(stores):
    stores.upgrade_to(PREVIOUS_HEAD)
    project_id = stores.project()
    ids = [legacy_insert(stores, project_id, "api"), legacy_insert(stores, project_id, "vapi")]
    stores.migrate()
    rows = [stores.sql("SELECT environment, started_at_source, external_id, started_at, created_at, content_version, channel, external_id_source, tags "
                       "FROM call_logs WHERE id = :i", i=i)[0] for i in ids]
    for environment, source, external_id, started_at, created_at, content_version, channel, id_source, tags in rows:
        assert (environment, source, content_version, channel, id_source, tags) == ("production", "received", 0, "voice", "provided", [])
        assert re.fullmatch(r"call-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", external_id), external_id
        assert started_at == created_at
    assert rows[0][2] != rows[1][2]


def test_18_the_migrated_schema_keeps_sources_apart_and_has_the_new_columns(stores):
    stores.migrate()

    def unique_and_columns(table: str) -> dict[str, tuple[bool, list[str]]]:
        found = stores.sql(
            "SELECT i.relname, x.indisunique, array_agg(a.attname::text ORDER BY k.n) FROM pg_index x "
            "JOIN pg_class i ON i.oid = x.indexrelid JOIN unnest(x.indkey) WITH ORDINALITY AS k(attnum, n) ON true "
            "JOIN pg_attribute a ON a.attrelid = x.indrelid AND a.attnum = k.attnum "
            "WHERE x.indrelid = CAST(:t AS regclass) GROUP BY i.relname, x.indisunique", t=table)
        return {name: (unique, columns) for name, unique, columns in found}

    calls = unique_and_columns("call_logs")
    assert calls["call_logs_project_id_source_external_id_key"] == (True, ["project_id", "source", "external_id"])
    assert calls["ix_call_logs_project_external"] == (False, ["project_id", "external_id"])
    assert unique_and_columns("metric_versions")["uq_metric_versions_metric_version"] == (True, ["metric_id", "version"])
    columns = {(t, c) for t, c in stores.sql("SELECT table_name, column_name FROM information_schema.columns WHERE table_schema = 'public'")}
    assert {("call_logs", "external_id_source"), ("call_logs", "tags"), ("deleted_conversations", "source")} <= columns
    tables = {t["name"] for t in ch("SELECT name FROM system.tables WHERE database = currentDatabase()", url=stores.ch_url)}
    assert set(TABLES) <= tables


def add(client, key: str, external_id: str, evaluate: str = "false"):
    return client.post("/api/v1/calls/add", data={"transcript": TRANSCRIPT, "external_id": external_id, "evaluate": evaluate}, headers={"X-API-Key": key})


def test_04_clickhouse_down_answers_503_stores_nothing_and_recovers(stores):
    stores.migrate()
    key = stores.api_key(stores.project())
    external_id = f"down-{secrets.token_hex(4)}"
    proxy = Proxy(stores.ch_url)
    proxy.start()
    try:
        with stores.server(CLICKHOUSE_URL=proxy.url, CLICKHOUSE_TIMEOUT_S="3") as (client, _):
            proxy.stop()
            answer = add(client, key, external_id, evaluate="true")
            assert answer.status_code == 503, answer.text
            assert answer.headers.get("retry-after") == "5"
            assert stores.one("SELECT count(*) FROM call_logs") == 0
            assert stores.one("SELECT count(*) FROM procrastinate_jobs") == 0
            proxy.start()
            answer = add(client, key, external_id, evaluate="true")
            assert answer.status_code == 200, answer.text
            assert stores.sql("SELECT external_id FROM call_logs") == [(external_id,)]
            assert ch("SELECT count() AS n FROM conversation_steps", url=stores.ch_url)[0]["n"] == 2
            assert ch("SELECT count() AS n FROM conversations FINAL", url=stores.ch_url)[0]["n"] == 1
    finally:
        proxy.stop()


def test_07_two_concurrent_posts_of_one_new_id_make_one_row_and_no_500(stores):
    stores.migrate()
    key = stores.api_key(stores.project())
    with stores.server() as (client, _):
        for _ in range(10):
            external_id, barrier, answers = f"race-{secrets.token_hex(4)}", threading.Barrier(2), []

            def deliver():
                barrier.wait(10)
                answers.append(add(client, key, external_id))

            threads = [threading.Thread(target=deliver) for _ in range(2)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(90)
            assert [a.status_code for a in answers] == [200, 200], [a.text for a in answers]
            assert len({a.json()["id"] for a in answers}) == 1
            assert stores.one("SELECT count(*) FROM call_logs WHERE external_id = :e", e=external_id) == 1


def test_16_backfill_killed_halfway_and_rerun_copies_everything_once(stores):
    total = 240
    stores.upgrade_to(PREVIOUS_HEAD)
    project_id = stores.project()
    metrics = [metric(stores, project_id, name) for name in ("passes", "fails", "not-applicable", "errors")]
    outcomes = [("ok", True, "pass"), ("ok", False, "fail"), ("not_applicable", None, "not_applicable"), ("error", None, "error")]
    ids = [legacy_insert(stores, project_id, external_id=f"legacy-{i}") for i in range(total)]
    for call_id in ids:
        for metric_id, (status, passed, _) in zip(metrics, outcomes):
            score(stores, project_id, call_id, metric_id, status, passed)
    stores.migrate()
    assert stores.one("SELECT count(*) FROM call_logs WHERE content_version = 0") == total

    stores.sql("CREATE FUNCTION b21_slow() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN PERFORM pg_sleep(0.03); RETURN NEW; END $$")
    stores.sql("CREATE TRIGGER b21_slow BEFORE UPDATE ON call_logs FOR EACH ROW EXECUTE FUNCTION b21_slow()")

    def remaining() -> int:
        return stores.one("SELECT count(*) FROM call_logs WHERE content_version = 0")

    log = Path(stores.data_dir) / "backfill.log"
    with log.open("w") as out:
        process = subprocess.Popen([sys.executable, "-m", "app.backfill_analytics", "--batch", "10"], cwd=BACKEND,
                                   env=stores.env(), stdout=out, stderr=subprocess.STDOUT)
    try:
        wait_until(lambda: remaining() < total or process.poll() is not None, 90, "the first batch")
        assert process.poll() is None, f"the backfill ended before it could be stopped: {log.read_text()[-3000:]}"
    finally:
        process.kill()
        process.wait(30)
    time.sleep(1)
    assert 0 < remaining() < total, "the backfill is not safe to stop: it does not keep its progress batch by batch"
    stores.sql("DROP TRIGGER b21_slow ON call_logs")
    code, out = stores.run("app.backfill_analytics", "--batch", "10")
    assert code == 0, out[-3000:]
    assert "copied" in out.lower() and "remaining" in out.lower(), out[-1000:]
    assert remaining() == 0

    versions = dict(stores.sql("SELECT id, content_version FROM call_logs"))
    steps = ch("SELECT conversation_id, content_version, idx, content FROM conversation_steps FINAL", url=stores.ch_url)
    visible = sorted((int(s["conversation_id"]), int(s["idx"]), s["content"]) for s in steps
                     if int(s["content_version"]) == versions[int(s["conversation_id"])])
    assert visible == [(c, i, t) for c in sorted(ids) for i, t in ((1, "Synthetic question."), (2, "Synthetic answer."))]
    copied = ch("SELECT conversation_id, metric_id, state FROM eval_scores FINAL", url=stores.ch_url)
    assert sorted((int(s["conversation_id"]), int(s["metric_id"]), s["state"]) for s in copied) == sorted(
        (c, m, state) for c in ids for m, (_, _, state) in zip(metrics, outcomes))


def doctor(stores, **env: str) -> tuple[int, list[dict], str]:
    """(exit status, the results of the ClickHouse check, everything printed)"""
    code, out = stores.run("app.doctor", "--json", **env)
    assert "Traceback" not in out, out[-3000:]
    checks = json.JSONDecoder().raw_decode(out[out.index('{\n'):])[0]["checks"]
    return code, [c for c in checks if "clickhouse" in c["check"].lower()], out


def test_17_doctor_fails_naming_clickhouse_when_it_is_unreachable(stores):
    stores.migrate()
    _, found, out = doctor(stores)
    assert found and all(c["status"] != "FAIL" for c in found), out[-3000:]
    code, found, out = doctor(stores, CLICKHOUSE_URL=with_address(stores.ch_url, "127.0.0.1", free_port()), CLICKHOUSE_TIMEOUT_S="3")
    assert code != 0 and any(c["status"] == "FAIL" for c in found), out[-3000:]


@pytest.mark.parametrize("table", TABLES)
def test_17_doctor_fails_when_one_of_the_three_tables_is_missing(stores, table):
    stores.migrate()
    ch(f"DROP TABLE {table} SYNC", url=stores.ch_url)
    code, found, out = doctor(stores)
    assert code != 0 and any(c["status"] == "FAIL" for c in found), out[-3000:]


@pytest.mark.parametrize("setting", ["unreachable", "unset"])
def test_17_the_app_refuses_to_start_without_clickhouse(stores, setting):
    stores.upgrade_to("head")
    url = with_address(stores.ch_url, "127.0.0.1", free_port()) if setting == "unreachable" else ""
    log = Path(stores.data_dir) / "refused.log"
    with log.open("w") as out:
        process = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(free_port())],
                                   cwd=BACKEND, env=stores.env(CLICKHOUSE_URL=url, CLICKHOUSE_TIMEOUT_S="3"), stdout=out, stderr=subprocess.STDOUT)
    try:
        code = process.wait(90)
    except subprocess.TimeoutExpired:
        pytest.fail(f"the app kept running with ClickHouse {setting}: {log.read_text()[-2000:]}")
    finally:
        process.kill()
    assert code != 0 and "clickhouse" in log.read_text().lower(), log.read_text()[-3000:]


def python_files() -> list[Path]:
    listed = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "*.py"], cwd=ROOT, capture_output=True, text=True, check=True)
    return [ROOT / name for name in listed.stdout.splitlines() if not name.startswith("vendor/") and (ROOT / name).is_file()]


def imported(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
        elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
            if getattr(node.func, "attr", getattr(node.func, "id", "")) in ("import_module", "__import__"):
                names.add(str(node.args[0].value))
    return names


def test_18_only_analytics_store_imports_clickhouse_connect():
    users = [p.relative_to(ROOT).as_posix() for p in python_files()
             if any(n.split(".")[0] == "clickhouse_connect" for n in imported(ast.parse(p.read_text(encoding="utf-8"))))]
    assert users == ["backend/app/analytics_store.py"]


def legacy_uses(tree: ast.AST) -> list[tuple[int, str]]:
    """Reads and writes of CallLog.transcript, Score, Issue.evidence and Span rows with source='otel'."""
    found = []
    rows = {("transcript", "CallLog"), ("transcript", "call"), ("transcript", "c"), ("transcript", "known"), ("transcript", "control"),
            ("evidence", "Issue"), ("evidence", "issue"), ("evidence", "i")}

    def otel(node) -> bool:
        return isinstance(node, ast.Constant) and node.value == "otel"

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[-1] == "models" and any(a.name == "Score" for a in node.names):
            found.append((node.lineno, "imports models.Score"))
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id == "models" and node.attr == "Score":
                found.append((node.lineno, "models.Score"))
            elif (node.attr, node.value.id) in rows:
                found.append((node.lineno, f"{node.value.id}.{node.attr}"))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            for keyword in node.keywords:
                if (node.func.id, keyword.arg) in (("CallLog", "transcript"), ("Issue", "evidence")) or (node.func.id == "Span" and keyword.arg == "source" and otel(keyword.value)):
                    found.append((node.lineno, f"{node.func.id}({keyword.arg}=...)"))
        elif isinstance(node, ast.Compare) and isinstance(node.ops[0], ast.Eq):
            sides = [node.left, *node.comparators]
            if any(otel(s) for s in sides) and any(isinstance(s, ast.Attribute) and s.attr == "source" and getattr(s.value, "id", "") == "Span" for s in sides):
                found.append((node.lineno, "Span.source == 'otel'"))
    return found


def test_18_the_legacy_columns_are_used_only_inside_services_models_and_migrations():
    app = BACKEND / "app"
    assert (app / "services").is_dir(), "there is no app/services"
    found = []
    for path in sorted(app.rglob("*.py")):
        where = path.relative_to(app).as_posix()
        if where.startswith(("services/", "migrations/")) or where == "models.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        found += [f"{where}:{line}: {what}" for line, what in legacy_uses(tree)]
    assert not found, "\n".join(found)


@pytest.mark.parametrize("source", [
    "from ..models import CallLog, Score",
    "select(CallLog.transcript)",
    "turns = call.transcript or []",
    "n = len(issue.evidence)",
    "Span(project_id=1, source='otel')",
    "select(Span).where(Span.source == 'otel')",
])
def test_18_the_lint_flags_what_it_is_meant_to(source):
    assert legacy_uses(ast.parse(source))


def test_18_there_is_one_alembic_head_on_the_b2_1_revisions():
    from alembic.script import ScriptDirectory
    from app import migrate as migrations

    scripts = ScriptDirectory.from_config(migrations.alembic_config())
    [head] = scripts.get_heads()
    chain = [r.revision for r in scripts.iterate_revisions(head, PREVIOUS_HEAD)][::-1]
    assert chain in (["c3f1a0b2d401", "c3f1a0b2d402"], ["c3f1a0b2d401", "c3f1a0b2d402", "c3f1a0b2d405"],  # 405 is B2-5's
                     ["c3f1a0b2d401", "c3f1a0b2d402", "c3f1a0b2d405", "c3f1a0b2d406"],  # 406 is B3-3's
                     ["c3f1a0b2d401", "c3f1a0b2d402", "c3f1a0b2d405", "c3f1a0b2d406", "c3f1a0b2d407"],  # 407 is B3-4's
                     ["c3f1a0b2d401", "c3f1a0b2d402", "c3f1a0b2d405", "c3f1a0b2d406", "c3f1a0b2d407", "c3f1a0b2d408"],  # 408 is Bucket 4's
                     ["c3f1a0b2d401", "c3f1a0b2d402", "c3f1a0b2d405", "c3f1a0b2d406", "c3f1a0b2d407", "c3f1a0b2d408", "c3f1a0b2d409"],  # test suites
                     ["c3f1a0b2d401", "c3f1a0b2d402", "c3f1a0b2d405", "c3f1a0b2d406", "c3f1a0b2d407", "c3f1a0b2d408", "c3f1a0b2d409", "c3f1a0b2d410"],  # their V1.1
                     ["c3f1a0b2d401", "c3f1a0b2d402", "c3f1a0b2d405", "c3f1a0b2d406", "c3f1a0b2d407", "c3f1a0b2d408", "c3f1a0b2d409", "c3f1a0b2d410", "c3f1a0b2d411"])  # the audit ledger
    assert "c3f1a0b2d403" not in {r.revision for r in scripts.walk_revisions()}
    assert scripts.get_revision("c3f1a0b2d401").down_revision == PREVIOUS_HEAD


# Bucket 3 §9.1 deletes DeepEval: these files and tests went with it, and what they held of the judge's and the model
# calls' behaviour is in tests/test_llm.py and tests/test_judge.py.
DEEPEVAL_FILES = ("deepeval_geval", "deepeval_metrics", "deepeval_value_type", "llm_chat", "structured_output")
DEEPEVAL_TESTS = {"test_deepeval_custom_criteria_context_is_filtered", "test_deepeval_run_without_a_data_class_is_treated_as_raw"}
RENAMED = {"test_a_model_sdk_that_drops_our_client_is_not_used": "test_a_model_sdk_sends_through_our_client",
           "test_a_deepeval_estimate_never_gives_n_as_an_upper_bound": "test_19_a_judge_estimate_never_gives_n_as_an_upper_bound",
           "test_without_values_the_prompt_is_unchanged": "test_without_values_there_is_no_section"}

# Tests of the Intent Harvester's routes and of the FEATURES key that offered them, removed with them (track 1, December 2026).
RETIRED_WITH_THE_HARVESTER = {
    "test_a_build_without_the_harvester_package", "test_a_harvest_started_after_a_waiting_one_was_stopped_runs",
    "test_a_harvester_run_refuses_a_stored_public_http_address", "test_a_list_the_harvester_wrote_is_what_the_list_route_declares",
    "test_a_refused_start_of_a_harvest_keeps_no_lock", "test_add_industry_keeps_given_web_search_queries",
    "test_add_industry_seeds_domain_keywords", "test_add_industry_writes_a_profile_that_needs_discovery",
    "test_add_industry_writes_india_gov_suffixes_as_a_label", "test_failed_run_keeps_the_log",
    "test_lists_industries_and_needs_an_anthropic_key", "test_quick_run_is_kept_apart_from_the_full_list",
    "test_quick_run_of_an_industry_without_sources_fails_fast", "test_run_stores_exported_intents",
    "test_stop_ends_a_running_run_and_answers_with_it", "test_the_clusters_answer_declares_every_key_it_passes_on",
    "test_two_presses_start_one_harvest",
}

# Two tests of what B3-1 changed on purpose (bucket3-contract §3), each replaced: metric code now opens no socket at all, so the app
# is no exception (test_network_reaches_nothing), and a server without the sandbox runs no metric code, the library's included
# (test_without_the_service_a_server_runs_no_metric_code).
REPLACED_WITH_THE_SANDBOX = {"test_network_reaches_nothing_but_the_app", "test_selfhost_refuses_user_code_with_a_clear_error_but_runs_library_code"}


# Tests of the harvest job itself (`services/harvest_jobs.py`, its settings and its credential), removed with it by B3-3
# (bucket3-contract.md §8). Tests of the standalone harvester/ package are not on this list: it stays.
RETIRED_WITH_THE_HARVEST_JOB = {
    "test_parallel_env_prefers_the_credential_then_the_server_env", "test_parallel_is_a_credential_provider_without_a_test_call",
    "test_quick_budget_message_names_the_quick_cap", "test_quick_map_needs_three_intents", "test_read_intents_exposes_the_domain_flag",
    "test_read_stats_web_search_hits", "test_run_env_has_the_parallel_key_only_when_there_is_one", "test_run_in_quick_builds_the_cli_args",
    "test_shutdown_stops_a_running_harvester_subprocess",
}


def test_19_no_existing_test_was_dropped_to_make_the_suite_pass():
    """The full suite itself is run by CI and `verify.sh test`; this guards what "passes" may cost: every test function
    of the base commit is still there. Skipped where the checkout does not have that commit."""

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout

    try:
        before = git("grep", "-hE", r"^[[:space:]]*(async )?def test_", BASE_COMMIT, "--", "tests", ":!tests/test_inflight.py", ":!tests/test_resume_scoring.py",  # §5.7: B2-2 deletes these
                     ":!tests/test_pre_push_hook.py",  # #108: a push runs static checks only
                     *(f":!tests/test_{name}.py" for name in DEEPEVAL_FILES))
    except subprocess.CalledProcessError:
        pytest.skip("this checkout does not have the base commit")
    named = re.compile(r"def (test_\w+)")
    now = {name for path in (ROOT / "tests").rglob("test_*.py") for name in named.findall(path.read_text(encoding="utf-8"))}
    assert set(RENAMED.values()) <= now
    assert not sorted(set(named.findall(before)) - now - set(RENAMED) - DEEPEVAL_TESTS
                      - RETIRED_WITH_THE_HARVESTER - REPLACED_WITH_THE_SANDBOX - RETIRED_WITH_THE_HARVEST_JOB)


@pytest.mark.parametrize("kind", ["llm_judge", "extract_code"])
def test_19_a_judge_estimate_never_gives_n_as_an_upper_bound(client, kind):
    """The rule the DeepEval test held, for every metric that calls the judge: one conversation can take several calls
    (look-ups, an unreadable or unproven reply asked again), so neither estimate may give N as the most there will be.
    `several_per_call` is how the API says that N is the least."""
    tenant = Tenant(client)
    metric = tenant.metric(f"Asked {kind}", type=kind, prompt="Was the caller helped?", code="result = True")
    for _ in range(2):
        ingest(tenant.project_id, conversation([turn(1, "user", "Synthetic question.", 0, 1), turn(2, "assistant", "Synthetic answer.", 2, 3)]))

    def estimate():
        answer = client.get(f"/api/v1/metrics/{metric}/backfill", params={"calls": 2}, headers=tenant.headers)
        assert answer.status_code == 200, answer.text
        return answer.json()

    for code_trigger in (False, True):
        if code_trigger:  # "up to N" was the wording of an estimate behind a code trigger
            with session_scope() as db:
                row = db.get(Metric, metric)
                row.trigger, row.trigger_code = "code", "_result = True"
        said = estimate()
        assert (said["model_calls"], said["code_trigger"], said.get("several_per_call")) == (2, code_trigger, True), said
        listed = client.get("/api/v1/metrics", headers=tenant.headers)
        assert listed.status_code == 200, listed.text
        [scoring] = [m["scoring"] for m in listed.json() if m["id"] == metric]
        assert scoring["several_per_call"] is True, scoring


def test_19_the_new_queue_tables_are_in_a_migrated_database(stores):
    stores.migrate()
    wanted = {"procrastinate_jobs", "procrastinate_events", "procrastinate_periodic_defers", "procrastinate_workers"}
    have = {t for (t,) in stores.sql("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")}
    assert wanted <= have and "eval_scores" not in have
    expected = (ROOT / "tests" / "test_migrations.py").read_text(encoding="utf-8")
    assert all(name in expected for name in wanted)
