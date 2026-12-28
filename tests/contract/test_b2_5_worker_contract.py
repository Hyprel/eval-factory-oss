# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B2-5 with the workers of B2-2 (bucket2-contract.md §5.3, §8.2): `restate_metric` and "Score the others" as jobs whose
worker is killed. The version that counts moves once, when everything is judged, and nothing is paid for twice."""
from collections import Counter

import pytest
from app.config import settings
from app.models import Metric, MetricVersion, Project
from app.principal import Principal
from app.services import rescore, scores
from sqlalchemy.orm import sessionmaker
from test_b2_1_support import ch
from test_b2_2_support import lab  # noqa: F401

CALLS = 12
YES, NO = {"op": "==", "value": True}, {"op": "==", "value": False}


@pytest.fixture(autouse=True)
def here(lab, monkeypatch):  # noqa: F811
    """What a test does in its own process, it does in the lab's stores."""
    monkeypatch.setattr(settings, "clickhouse_url", lab.ch_url)


@pytest.fixture()
def scored(lab):  # noqa: F811
    return filled(lab, CALLS)


def filled(lab, n: int) -> tuple[int, int]:  # noqa: F811
    """A metric with a passed result on each of n conversations. Every move of the version that counts is written down."""
    project = lab.project()
    # a project this release made: it has nothing from before the switch to ClickHouse
    lab.sql("INSERT INTO eval_runs (project_id, kind, status, live_key, engine_version, metric_versions, scope) VALUES "
            "(:p, 'manual', 'done', 'results-copy-1', '1', '{}', json_build_object('last_id', 0, 'served_from', now()))", p=project)
    metric = lab.metric(project, "CHECK-A")
    lab.sql("UPDATE metrics SET pass_condition = CAST(:r AS json), role = 'deciding' WHERE id = :m", r='{"op": "==", "value": true}', m=metric)
    for _ in range(n):
        lab.conversation(project, status="completed", environment="production")
    with session(lab) as db:
        rescore.start(db, Principal(project=db.get(Project, project)), db.get(Metric, metric), 50)
    worker = lab.worker("slow")
    lab.until(lambda: lab.one("SELECT status FROM eval_runs WHERE kind = 'rescore'") == "done", what="the first results")
    # the run is done a moment before its jobs are: killed in between, a job would hold its lock in the test
    lab.until(lambda: not lab.one("SELECT count(*) FROM procrastinate_jobs WHERE task_name IN ('bulk_rescore', 'score_conversation') AND status IN ('todo', 'doing')"),
              what="its jobs to end")
    lab.kill(worker)
    lab.sql("CREATE TABLE moves (at TIMESTAMPTZ DEFAULT clock_timestamp(), was INT, is_now INT)")
    lab.sql("""CREATE FUNCTION moved() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN
               INSERT INTO moves (was, is_now) VALUES (OLD.scoring_version, NEW.scoring_version); RETURN NEW; END $$""")
    lab.sql("CREATE TRIGGER moved AFTER UPDATE ON metrics FOR EACH ROW WHEN (OLD.scoring_version IS DISTINCT FROM NEW.scoring_version) EXECUTE FUNCTION moved()")
    return project, metric


def session(lab):  # noqa: F811
    return sessionmaker(lab.engine, autoflush=False, expire_on_commit=False)()


def edited(lab, metric: int, **fields) -> scores.Restatement | None:  # noqa: F811
    """As the metric's route does it, without judging anything itself."""
    with session(lab) as db:
        m = db.get_one(Metric, metric)
        if not lab.one("SELECT count(*) FROM metric_versions WHERE metric_id = :m", m=metric):
            db.add(MetricVersion(metric_id=metric, version=m.version, snapshot={k: getattr(m, k) for k in scores.VERSIONED}))
        for name, value in fields.items():
            setattr(m, name, value)
        m.version += 1
        db.add(MetricVersion(metric_id=metric, version=m.version, snapshot={k: getattr(m, k) for k in scores.VERSIONED}))
        todo = scores.metric_edited(db, m)
        db.commit()
        return todo


def moves(lab) -> list[tuple]:  # noqa: F811
    return [tuple(r) for r in lab.sql("SELECT was, is_now FROM moves ORDER BY at")]


def verdicts(lab) -> Counter:  # noqa: F811
    return Counter(r.success for r in lab.sql("SELECT success FROM call_logs"))


def states(lab, metric: int) -> Counter:  # noqa: F811
    return Counter((int(r["v"]), r["state"]) for r in ch(f"SELECT scoring_version AS v, state FROM eval_scores FINAL WHERE metric_id = {metric}", url=lab.ch_url))


def judge(lab, todo: scores.Restatement) -> int:  # noqa: F811
    return lab.defer("restate_metric", queue="slow", lock=f"metric:{todo.metric_id}", metric_id=todo.metric_id, from_version=todo.from_version, to_version=todo.to_version)


# the first batch written, all but the last, all judged and nothing moved, and the last commit under way
@pytest.mark.parametrize("where", ["_restate:2", "_restate:3", "_restate:4", "reconcile_calls:1"])
def test_a_killed_restatement_moves_the_version_once_and_only_when_it_is_complete(lab, scored, where):  # noqa: F811
    _, metric = scored
    todo = edited(lab, metric, pass_condition=NO)
    assert todo and todo.results == CALLS and moves(lab) == [(None, 1)]
    first = lab.worker("slow", RESTATE_BATCH="4", HANG_IN=f"app.services.scores:{where}")
    job = judge(lab, todo)
    lab.until(lambda: lab.calls("stopped in"), what="the job to stop")
    assert (moves(lab), verdicts(lab)) == ([(None, 1)], {True: CALLS})
    lab.kill(first)
    assert (moves(lab), verdicts(lab)) == ([(None, 1)], {True: CALLS}) and lab.job(job).status == "doing"
    lab.worker("slow", RESTATE_BATCH="4")
    lab.worker("fast")
    lab.recover()
    lab.until(lambda: lab.job(job).status == "succeeded", what="the second attempt")
    assert (moves(lab), verdicts(lab)) == ([(None, 1), (1, 2)], {False: CALLS})
    assert states(lab, metric) == {(1, "pass"): CALLS, (2, "fail"): CALLS}
    again = judge(lab, todo)  # and as if it had died after its last commit
    lab.until(lambda: lab.job(again).status == "succeeded", what="the same job again")
    assert moves(lab) == [(None, 1), (1, 2)] and len(lab.calls("judge")) == CALLS


def test_the_job_of_an_older_edit_that_comes_last_moves_nothing_back(lab, scored):  # noqa: F811
    _, metric = scored
    first, second = edited(lab, metric, pass_condition=NO), edited(lab, metric, pass_condition=YES)
    assert first and second
    lab.worker("slow")
    for todo in (second, first):
        job = judge(lab, todo)
        lab.until(lambda job=job: lab.job(job).status == "succeeded", what="the job")
    assert (moves(lab), verdicts(lab)) == ([(None, 1), (1, 3)], {True: CALLS})


def test_the_others_are_scored_once_each_though_the_worker_is_killed(lab):  # noqa: F811
    project, metric = filled(lab, 30)
    assert edited(lab, metric, prompt="CHECK-B : was the caller helped?") is None and moves(lab) == [(None, 2)]
    # four at once, the slow lane of bucket3-contract.md §4: the hang needs more than the two of today's default
    wide = ("slow", "--concurrency", "4")
    first = lab.worker(*wide, HANG="judge:57")  # 30 of the old prompt, and 27
    with lab.server() as (client, _):
        client.headers["X-API-Key"] = lab.api_key(project)
        path = f"/api/v1/metrics/{metric}"
        before = client.get(path).json()["scoring"]
        assert (before["to_score"], before["model_calls"], before["coverage"]) == (30, 30, {"scored": 0, "eligible": 30})
        assert client.post(f"{path}/backfill", json={"others": True}).json()["queued"]["calls"] == 30
        assert client.post(f"{path}/backfill", json={"others": True}).status_code == 409
        lab.until(lambda: len(lab.calls("judge")) >= 60, what="the second step to hang")
        lab.kill(first)
        half = client.get(f"{path}/backfill").json()
        assert half["running"] and 25 <= half["progress"]["done"] <= 27
        lab.worker(*wide)
        lab.worker("fast")
        lab.recover()
        lab.until(lambda: not client.get(f"{path}/backfill").json()["running"], what="the rest")
        whole, after = client.get(f"{path}/backfill").json()["progress"], client.get(path).json()["scoring"]
    assert (whole["done"], whole["total"], whole["failed"]) == (30, 30, 0) and after["to_score"] == 0
    assert len(lab.calls("judge")) <= 63  # 30 of each prompt, and the open ones once more


def test_a_killed_copy_of_older_results_goes_on_by_itself_and_pages_name_what_is_missing(lab, scored):  # noqa: F811
    """The switch on an install: results of a prompt the previous release edited, then this release starts. Nobody runs a command."""
    project, metric = scored
    edited(lab, metric, prompt="CHECK-B : was the caller helped?")
    lab.sql("UPDATE metrics SET scoring_version = NULL WHERE id = :m", m=metric)  # the previous release does not move it
    lab.sql("DELETE FROM eval_runs WHERE live_key = 'results-copy-1'")
    with lab.server() as (client, _):
        client.headers["X-API-Key"] = lab.api_key(project)

        def seen() -> tuple:
            page = client.get("/api/v1/monitor").json()
            return page["backfill_pending"], page["totals"]["calls"], [(m["passed"], m["failed"]) for m in page["metrics"] if m["metric_id"] == metric]

        assert seen() == (CALLS, 0, [])
        assert client.post(f"/api/v1/metrics/{metric}/backfill", json={"others": True}).status_code == 409
        first = lab.worker("slow", RESTATE_BATCH="4", HANG_IN="app.services.backfill:_copy_results_of:2")
        lab.until(lambda: lab.calls("stopped in"), what="the copy to stop")
        lab.kill(first)
        assert seen() == (CALLS - 4, 4, [(4, 0)])
        lab.worker("slow", RESTATE_BATCH="4")
        lab.worker("fast")
        lab.recover()
        lab.until(lambda: seen() == (0, CALLS, [(CALLS, 0)]), what="the rest")
        assert client.get(f"/api/v1/metrics/{metric}").json()["scoring"]["to_score"] == 0
    assert len(lab.calls("judge")) == CALLS
