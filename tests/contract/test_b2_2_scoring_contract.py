# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Contract §5.9 for conversations and alerts, with real worker processes that are killed: nothing is lost, and nothing is
paid for or told to anybody twice."""
import json
import subprocess
import sys
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from app.models import AlertRule, Score
from app.services.alerts import INTERRUPTED
from test_b2_1_support import BACKEND, Proxy, otlp_json
from test_b2_2_support import TURNS, lab  # noqa: F401


def send(client, key, external_id="", **form):
    answer = client.post("/api/v1/calls/add", data={"transcript": json.dumps(TURNS), "external_id": external_id, "evaluate": "true", **form}, headers={"X-API-Key": key})
    assert answer.status_code == 200, answer.text
    return answer.json()["id"]


@pytest.fixture()
def tenant(lab):  # noqa: F811
    project = lab.project()
    return project, lab.api_key(project)


def test_04_a_killed_scoring_is_finished_and_no_metric_is_paid_for_twice(lab, tenant):  # noqa: F811
    project, _ = tenant
    for name in "ABCDE":
        lab.metric(project, f"CHECK-{name}")
    lab.sql("UPDATE metrics SET role = 'deciding' WHERE project_id = :p", p=project)  # only these make an outcome
    first = lab.worker(HANG="judge:2")
    call = lab.conversation(project)
    job = lab.defer("score_conversation", lock=f"conv:{call}", call_id=call)
    lab.until(lambda: lab.one("SELECT count(*) FROM eval_runs") and scored(lab, call) == 2 and len(lab.calls("judge CHECK")) == 5, what="two verdicts and three open calls")
    done = verdicts(lab, call)
    lab.kill(first)
    assert lab.job(job) == ("doing", 0) and lab.call(call).status == "evaluating"
    lab.worker()
    lab.recover()
    lab.until(lambda: lab.call(call).status == "completed", what="the recovery")
    assert len(verdicts(lab, call)) == 5 and lab.call(call).success is True and lab.call(call).error == ""
    times = Counter(line.split()[1] for line in lab.calls("judge CHECK"))
    assert len(times) == 5 and {name: n for name, n in times.items() if name in done} == dict.fromkeys(done, 1)


def verdicts(lab, call) -> set[str]:  # noqa: F811
    from test_b2_1_support import ch

    return {r["metric_name"] for r in ch(f"SELECT DISTINCT metric_name FROM eval_scores WHERE conversation_id = {call}", url=lab.ch_url)}


def scored(lab, call) -> int:  # noqa: F811
    return len(verdicts(lab, call))


def test_a_second_attempt_scores_what_another_scoring_did_not(lab, tenant):  # noqa: F811
    """While a scoring waits for its next attempt, one metric is scored on its own and the conversation is completed."""
    project, _ = tenant
    one, *_ = [lab.metric(project, f"CHECK-{name}") for name in "ABC"]
    call = lab.conversation(project, status="evaluating")
    whole = lab.defer("score_conversation", lock=f"conv:{call}", call_id=call)
    lab.sql("UPDATE procrastinate_jobs SET attempts = 1, scheduled_at = now() + interval '1 hour' WHERE id = :i", i=whole)
    lab.worker()
    alone = lab.defer("score_conversation", lock=f"conv:{call}", call_id=call, metric_ids=[one])
    lab.until(lambda: lab.job(alone).status == "succeeded" and lab.call(call).status == "completed", what="the one metric")
    lab.sql("UPDATE procrastinate_jobs SET scheduled_at = now() WHERE id = :i", i=whole)
    lab.until(lambda: lab.job(whole).status == "succeeded", what="the second attempt")
    assert {line.split()[1] for line in lab.calls("judge CHECK")} == {"CHECK-A", "CHECK-B", "CHECK-C"} == verdicts(lab, call)
    assert lab.one("SELECT count(*) FROM scores WHERE call_log_id = :c", c=call) == 3


@pytest.mark.parametrize("before_the_kill", [0, 1])
def test_score_again_that_is_cut_off_does_not_answer_with_the_verdicts_from_before_it(lab, tenant, before_the_kill):  # noqa: F811
    project, _ = tenant
    for name in "AB":
        lab.metric(project, f"CHECK-{name}")
    call = lab.conversation(project)
    first = lab.worker()
    scored = lab.defer("score_conversation", lock=f"conv:{call}", call_id=call)
    lab.until(lambda: lab.job(scored).status == "succeeded", what="the first scoring")  # not only the call: a job killed at its end keeps the lock
    old = made_at(lab, call)
    lab.kill(first)
    lab.sql("UPDATE call_logs SET status = 'evaluating' WHERE id = :c", c=call)  # what "Score again" writes
    job = lab.defer("score_conversation", lock=f"conv:{call}", call_id=call)
    second = lab.worker(HANG=f"judge:{2 + before_the_kill}")
    lab.until(lambda: len(lab.calls("judge CHECK")) == 4 and sum(made_at(lab, call)[m] != old[m] for m in old) == before_the_kill, what="the judge to hang")
    lab.kill(second)
    lab.worker()
    lab.recover()
    lab.until(lambda: lab.job(job).status == "succeeded", what="the recovery")
    new = made_at(lab, call)
    assert lab.call(call).status == "completed" and len(new) == 2 and all(new[m] > old[m] for m in old)


def made_at(lab, call) -> dict[str, str]:  # noqa: F811
    from test_b2_1_support import ch

    return {r["metric_name"]: str(r["created_at"]) for r in ch(f"SELECT metric_name, created_at FROM eval_scores FINAL WHERE conversation_id = {call}", url=lab.ch_url)}


def test_06_and_14_evaluate_answers_at_once_and_survives_a_restart_of_the_web(lab, tenant):  # noqa: F811
    project, key = tenant
    lab.metric(project, "CHECK-A")
    call = lab.conversation(project, status="completed")
    with lab.server() as (client, _):
        answer = client.post(f"/api/v1/calls/{call}/evaluate", json={}, headers={"X-API-Key": key})
        assert answer.status_code == 202 and answer.json()["status"] == "evaluating" and answer.json()["id"] == call
    lab.worker()  # the web process is gone
    lab.until(lambda: lab.call(call).status == "completed", what="the scoring")
    assert len(lab.calls("judge CHECK")) == 1
    with lab.server() as (client, _):  # Score again on a scored conversation scores it again
        assert client.post(f"/api/v1/calls/{call}/evaluate", json={}, headers={"X-API-Key": key}).status_code == 202
        lab.until(lambda: lab.call(call).status == "completed", what="the second scoring")
    assert len(lab.calls("judge CHECK")) == 2


def test_07_one_conversation_is_never_scored_twice_at_a_time(lab, tenant):  # noqa: F811
    project, _ = tenant
    lab.metric(project, "CHECK-A")
    lab.worker(HANG="judge:0")
    one, two = lab.conversation(project), lab.conversation(project)
    jobs = [lab.defer("score_conversation", lock=f"conv:{c}", call_id=c) for c in (one, one, two)]
    lab.until(lambda: len(lab.calls("judge CHECK")) == 2, what="both conversations at once")
    time.sleep(1)
    assert [lab.job(j).status for j in jobs] == ["doing", "todo", "doing"] and len(lab.calls("judge CHECK")) == 2


def test_08_batches_of_one_trace_are_scored_once_after_the_last(lab, tenant):  # noqa: F811
    project, key = tenant
    lab.metric(project, "CHECK-A")
    lab.worker()
    with lab.server(OTEL_SCORE_DELAY_S="2") as (client, _):
        for i in range(5):
            answer = client.post("/v1/traces", content=otlp_json("session-1", f"{i + 1:032x}"), headers={"X-API-Key": key, "content-type": "application/json"})
            assert answer.status_code == 200, answer.text
            assert not lab.calls("judge CHECK")
            time.sleep(1)
        lab.until(lambda: lab.sql("SELECT 1 FROM call_logs WHERE status = 'completed'"), what="the scoring")
        time.sleep(3)
    assert len(lab.calls("judge CHECK")) == 1


def test_09_long_jobs_do_not_keep_a_new_conversation_waiting(lab, tenant):  # noqa: F811
    project, key = tenant
    lab.metric(project, "CHECK-A")
    for i in range(500):
        lab.defer("bulk_rescore", queue="slow", run_id=i)
    lab.worker()
    with lab.server() as (client, _):
        call = send(client, key)
        lab.until(lambda: lab.call(call).status == "completed", 20, "the scoring")
    assert lab.one("SELECT count(*) FROM procrastinate_jobs WHERE queue_name = 'slow' AND status = 'todo'") >= 500


def test_11_without_clickhouse_the_scoring_is_tried_again_and_nothing_passes(lab, tenant):  # noqa: F811
    project, _ = tenant
    lab.metric(project, "CHECK-A")
    proxy = Proxy(lab.ch_url)
    call = lab.conversation(project)
    lab.worker(CLICKHOUSE_URL=proxy.url, CLICKHOUSE_TIMEOUT_S="1")
    job = lab.defer("score_conversation", lock=f"conv:{call}", call_id=call)
    lab.until(lambda: lab.job(job).status == "failed", what="the last attempt")
    failed = lab.call(call)
    assert lab.job(job).attempts == 4 and failed.status == "failed" and failed.error and failed.success is None
    proxy.start()
    try:
        lab.defer("score_conversation", lock=f"conv:{call}", call_id=call)
        lab.until(lambda: lab.call(call).status == "completed", what="the scoring")
    finally:
        proxy.stop()


# alerts


class Webhook:
    """A receiver on this machine that answers with these statuses in turn, then 200. The first `hang` calls get no answer."""

    def __init__(self, *answers: int, hang: int = 0):
        self.got: list[dict] = []
        self.delivered = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                outer.got.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
                if len(outer.got) <= hang:
                    time.sleep(30)
                status = answers[len(outer.got) - 1] if len(outer.got) <= len(answers) else 200
                outer.delivered += status == 200
                self.send_response(status)
                self.end_headers()

            def log_message(self, format, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_port}/hook"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture()
def breached(lab, tenant):  # noqa: F811
    """A rule over its threshold that nobody has been told about: (project, rule)."""
    project, _ = tenant
    metric = lab.metric(project, "CHECK-A")
    call = lab.conversation(project, status="completed", environment="production")
    lab.add(Score(project_id=project, call_log_id=call, metric_id=metric, metric_name="CHECK-A", metric_slug="check-a", value=False, passed=False, status="ok"))
    # alerts read what the dashboards read (ClickHouse), so the row written by hand is copied there, as an upgrade does
    subprocess.run([sys.executable, "-c", f"from app.services import backfill; backfill.run({project})"], cwd=BACKEND, check=True,
                   env=lab.env(PYTHONPATH=str(BACKEND), VAULT_KEY=lab.vault_key))

    def rule(url: str) -> int:
        return lab.add(AlertRule(project_id=project, name="Rule", metric_id=metric, threshold=0.9, window_hours=24, min_evaluations=1, webhook_url=url, enabled=True))

    return project, rule


def fired(lab, rule):  # noqa: F811
    return lab.sql("SELECT last_status, last_fired_at, last_error FROM alert_rules WHERE id = :i", i=rule)[0]


def test_10_an_alert_that_was_refused_twice_arrives_once(lab, breached):  # noqa: F811
    project, rule = breached
    hook = Webhook(500, 500)
    made = rule(hook.url)
    lab.worker(WEBHOOK="real")
    lab.defer("evaluate_alerts", project_id=project)
    lab.until(lambda: fired(lab, made).last_fired_at, what="the delivery")
    lab.defer("evaluate_alerts", project_id=project)  # still breached: nothing new to tell
    lab.until(lab.quiet)
    assert len(hook.got) == 3 and hook.delivered == 1 and fired(lab, made).last_error == ""
    assert hook.got[-1]["type"] == "alert.breached" and hook.got[-1]["evaluations"] == 1


def test_10_a_crash_between_the_change_and_the_delivery_still_delivers_once(lab, breached):  # noqa: F811
    project, rule = breached
    hook = Webhook()
    made = rule(hook.url)
    first = lab.worker(STOP_BEFORE="deliver_alert")
    lab.defer("evaluate_alerts", project_id=project)
    lab.until(lambda: lab.calls("before deliver_alert"), what="the job to begin")
    lab.kill(first)
    assert fired(lab, made).last_status == "breached" and not hook.got
    lab.worker(WEBHOOK="real")
    lab.recover()
    lab.until(lambda: fired(lab, made).last_fired_at, what="the delivery")
    assert len(hook.got) == 1


@pytest.mark.parametrize("how", ["killed", "stopped"])
def test_an_alert_whose_worker_ends_during_the_call_is_sent_again(lab, breached, how):  # noqa: F811
    """A duplicate is better than a missed alert; once a delivery is recorded, nothing more is sent for it."""
    project, rule = breached
    hook = Webhook(hang=1)
    made = rule(hook.url)
    first = lab.worker(WEBHOOK="real", GRACE="1")
    lab.defer("evaluate_alerts", project_id=project)
    lab.until(lambda: hook.got, what="the call")
    if how == "killed":
        lab.kill(first)
    else:
        first.terminate()
        first.wait(20)
    assert fired(lab, made).last_fired_at is None
    lab.worker(WEBHOOK="real")
    if how == "killed":
        lab.recover()
    lab.until(lambda: fired(lab, made).last_fired_at, what="the delivery")
    lab.until(lab.quiet)
    assert len(hook.got) == 2 and fired(lab, made).last_error == ""
    args = lab.one("SELECT args FROM procrastinate_jobs WHERE task_name = 'deliver_alert'")
    again = lab.defer("deliver_alert", lock=f"alert:{made}", **args)
    lab.until(lambda: lab.job(again).status == "succeeded", what="the second job for it")
    assert len(hook.got) == 2


def test_an_alert_that_is_refused_every_time_says_why(lab, breached):  # noqa: F811
    project, rule = breached
    hook = Webhook(*[500] * 10)
    made = rule(hook.url)
    lab.worker(WEBHOOK="real")
    lab.defer("evaluate_alerts", project_id=project)
    lab.until(lambda: lab.sql("SELECT 1 FROM procrastinate_jobs WHERE task_name = 'deliver_alert' AND status = 'failed'"), what="the last try")
    assert len(hook.got) == 6  # the first and five more
    assert fired(lab, made).last_fired_at is None and fired(lab, made).last_error == "Webhook answered 500"


def test_an_alert_cut_off_on_its_last_try_says_it_was_not_delivered(lab, breached):  # noqa: F811
    project, rule = breached
    hook = Webhook(hang=1)
    made, delivered = rule(hook.url), rule(hook.url)
    first = lab.worker(WEBHOOK="real")
    lost = lab.defer("deliver_alert", lock=f"alert:{made}", alert_id=made, fired_at="2026-12-01T10:00:00+00:00")
    lab.until(lambda: hook.got, what="the call")
    lab.kill(first)
    # the other one was recorded as delivered just before its worker died
    done = lab.defer("deliver_alert", lock=f"alert:{delivered}", alert_id=delivered, fired_at="2026-12-01T10:00:00+00:00")
    lab.sql("UPDATE alert_rules SET last_fired_at = now() WHERE id = :i", i=delivered)
    lab.sql("UPDATE procrastinate_jobs SET status = 'doing', attempts = 5 WHERE task_name = 'deliver_alert'")
    lab.worker(WEBHOOK="real")
    lab.recover()
    lab.until(lambda: {lab.job(lost).status, lab.job(done).status} == {"failed"}, what="the recovery")
    lab.until(lambda: fired(lab, made).last_error, what="the reason")
    assert fired(lab, made).last_error == INTERRUPTED and fired(lab, made).last_fired_at is None
    assert fired(lab, delivered).last_error == "" and len(hook.got) == 1


def test_12_no_words_and_no_numbers_in_the_queue(lab, tenant):  # noqa: F811
    project, key = tenant
    with lab.server() as (client, _):
        send(client, key, "one", customer_number="+919876543210")
        client.post("/v1/traces", content=otlp_json("session-2", "b" * 32), headers={"X-API-Key": key, "content-type": "application/json"})
        call = send(client, key, "two")
        client.post(f"/api/v1/calls/{call}/evaluate", json={"metric_ids": []}, headers={"X-API-Key": key})
        lab.until(lambda: lab.one("SELECT count(*) FROM procrastinate_jobs") >= 3, what="the jobs")
    args = json.dumps([row.args for row in lab.sql("SELECT args FROM procrastinate_jobs")])
    assert "balance" not in args and "98765" not in args and "synthetic order" not in args


def test_a_killed_rescore_goes_on_where_it_was(lab, tenant):  # noqa: F811
    project, key = tenant
    metric = lab.metric(project, "CHECK-A")
    calls = [lab.conversation(project, status="completed", environment="production") for _ in range(30)]
    first = lab.worker("slow", HANG="judge:27")
    with lab.server() as (client, _):
        answer = client.post(f"/api/v1/metrics/{metric}/backfill", json={"calls": 50}, headers={"X-API-Key": key})
        assert answer.status_code == 200 and answer.json()["queued"]["calls"] == 30, answer.text
        assert client.post(f"/api/v1/metrics/{metric}/backfill", json={}, headers={"X-API-Key": key}).status_code == 409
        lab.until(lambda: len(lab.calls("judge")) >= 30, what="the second step to hang")
        lab.kill(first)
        half = client.get(f"/api/v1/metrics/{metric}/backfill", headers={"X-API-Key": key}).json()
        assert half["running"] and 25 <= half["progress"]["done"] <= 27
        lab.worker("slow")
        lab.worker("fast")
        lab.recover()
        lab.until(lambda: lab.one("SELECT status FROM eval_runs WHERE kind = 'rescore'") == "done", what="the rest")
        whole = client.get(f"/api/v1/metrics/{metric}/backfill", headers={"X-API-Key": key}).json()
    assert not whole["running"] and whole["progress"]["done"] == whole["progress"]["total"] == 30 and whole["progress"]["failed"] == 0
    assert len(lab.calls("judge")) <= 33  # 30, and the open ones once more
    assert {r.status for r in lab.sql("SELECT status FROM call_logs")} == {"completed"} and len(calls) == 30


def test_two_presses_start_one_rescore(lab, tenant, monkeypatch):  # noqa: F811
    from concurrent.futures import ThreadPoolExecutor

    from app.config import settings
    from app.models import Metric, Project
    from app.principal import Principal
    from app.services import rescore
    from app.services.errors import Conflict
    from sqlalchemy.orm import sessionmaker

    monkeypatch.setattr(settings, "clickhouse_url", lab.ch_url)
    project, _ = tenant
    metric = lab.metric(project, "CHECK-A")
    lab.conversation(project, status="completed", environment="production")
    together = threading.Barrier(4)

    def press(_):
        with sessionmaker(lab.engine, autoflush=False, expire_on_commit=False)() as db:
            who, what = Principal(project=db.get(Project, project)), db.get(Metric, metric)
            together.wait(10)
            try:
                return rescore.start(db, who, what, 50)[0]
            except Conflict as exc:
                return exc.detail

    with ThreadPoolExecutor(4) as pool:
        said = list(pool.map(press, range(4)))
    assert said.count(1) == 1 and said.count(rescore.RESCORE_BUSY) == 3
    assert lab.one("SELECT count(*) FROM eval_runs") == lab.one("SELECT count(*) FROM procrastinate_jobs") == 1


def test_jobs_that_ask_for_the_same_job_do_not_stop_the_worker(lab, tenant):  # noqa: F811
    """Every scoring asks for the project's alerts to be looked at, while the worker takes that very job. On one event loop
    the two waited for each other for good, which Postgres cannot see."""
    project, _ = tenant
    lab.metric(project, "CHECK-A")
    lab.worker(FAR_DATABASE="1")
    calls = [lab.conversation(project) for _ in range(60)]
    for call in calls:  # one after the other: the alerts' job is taken in between, not after all of them
        lab.defer("score_conversation", lock=f"conv:{call}", call_id=call)
        time.sleep(0.1)
    lab.until(lab.quiet, 60, "all of them")
    assert {r.status for r in lab.sql("SELECT status FROM call_logs")} == {"completed"}
