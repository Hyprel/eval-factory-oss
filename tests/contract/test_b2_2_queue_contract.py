# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Contract §5.2 to §5.5: jobs are written with the data they are about, workers wait for the schema, and what a dead worker
leaves behind is taken up by name."""
import re
import subprocess
import time
from pathlib import Path

import pytest
from app import tasks
from app.services import jobs
from sqlalchemy import event, text
from sqlalchemy.orm import sessionmaker
from test_b2_1_support import BACKEND, Proxy
from test_b2_2_support import lab  # noqa: F401


@pytest.fixture()
def db(lab):  # noqa: F811
    with sessionmaker(lab.engine, autoflush=False)() as session:
        yield session


def waiting(lab) -> int:  # noqa: F811
    return lab.one("SELECT count(*) FROM procrastinate_jobs")


def test_02_a_job_exists_exactly_when_its_transaction_commits(lab, db):  # noqa: F811
    assert jobs.enqueue(db, "score_conversation", call_id=1)
    assert waiting(lab) == 0
    db.rollback()
    assert waiting(lab) == 0
    assert jobs.enqueue(db, "score_conversation", call_id=1)
    db.commit()
    job, = lab.sql("SELECT queue_name, task_name, lock, lock_mode::text AS mode, queueing_lock, args, scheduled_at FROM procrastinate_jobs")
    assert (job.queue_name, job.task_name, job.lock, job.mode, job.queueing_lock, job.args) == ("fast", "score_conversation", "conv:1", "mutex", "score:1", {"call_id": 1})


def test_03_a_duplicate_leaves_the_callers_transaction_alone(lab, db):  # noqa: F811
    """Also when the job is the first thing the session sends, and when the one waiting is from another transaction."""
    sent = []
    event.listen(lab.engine, "before_cursor_execute", lambda *a: sent.append(a[2]))
    for _ in range(2):
        jobs.enqueue(db, "score_conversation", call_id=1)
        assert jobs.enqueue(db, "score_conversation", call_id=1) is False
        db.execute(text("INSERT INTO projects (name, settings, created_at) VALUES ('kept', '{}', now())"))
        db.commit()
    assert waiting(lab) == 1 and lab.one("SELECT count(*) FROM projects WHERE name = 'kept'") == 2


def test_some_metrics_do_not_take_the_place_of_all(lab, db):  # noqa: F811
    from app.services import scoring

    assert scoring.ask(db, 1, [5]) and scoring.ask(db, 1) and not scoring.ask(db, 1, [5]) and scoring.ask(db, 1, [5, 6])
    db.commit()
    assert waiting(lab) == 3


def test_jobs_whose_lock_the_arguments_do_not_name_say_so(db):
    with pytest.raises(ValueError, match="lock"):
        jobs.enqueue(db, "run_simulation", sim_id=1)


# §5.3: the lock and the waiting name of every task. The two that say None take their lock from the caller, as their
# arguments do not name it. publish_version waits under its version as well, or a second version would never be published.
LOCKS = {
    "score_conversation": ("conv:{call_id}", "score:{call_id}"), "fetch_recording": ("conv:{call_id}", "rec:{call_id}"),
    "transcribe": ("conv:{call_id}", "stt:{call_id}"), "finish_elevenlabs": ("conv:{call_id}", "el:{call_id}"),
    "evaluate_alerts": ("alerts:{project_id}", "alerts:{project_id}"), "deliver_alert": ("alert:{alert_id}", ""),
    "purge_conversation": (None, "purge:{deleted_id}"), "erase_deleted": ("erase", "erase"), "bulk_rescore": (None, ""),
    "restate_metric": ("metric:{metric_id}", "restate:{metric_id}:{to_version}"),
    "copy_results": ("copy", "copy:{project_id}"), "settle_move": ("conv:{call_id}", "move:{call_id}"), "loop_job": ("agent:{agent_id}", "loop:{agent_id}:{step}"),
    "publish_version": ("agent:{agent_id}", "publish:{agent_id}:{number}"), "run_simulation": (None, "sim:{sim_id}"),
    "run_uat": ("agent:{agent_id}", "uat:{agent_id}:{number}"), "run_confirm": ("agent:{agent_id}", "confirm:{agent_id}:{number}"),
    "run_test_suite": ("test_run:{suite_run_id}", "test_run:{suite_run_id}"),
    "build_insights": ("facet:{facet_id}", "facet:{facet_id}"), "poll_sources": ("poll_sources", "poll_sources"),
    "pull_source": ("source:{source_id}", "source:{source_id}"), "replay_unstored": ("replay_unstored", "replay_unstored"), "sweep": ("sweep", "sweep"),
    "retention": ("retention", "retention"), "recover_stalled": ("", "recover"),
}


def test_every_lock_is_the_contracts():
    assert {name: (None if name in jobs.NEEDS_LOCK else spec.lock, spec.waiting) for name, spec in jobs.JOBS.items()} == LOCKS


def test_13_a_worker_started_before_the_migration_waits_for_it(lab):  # noqa: F811
    lab.engine.dispose()
    lab.sql("DROP SCHEMA public CASCADE")
    lab.sql("CREATE SCHEMA public")
    worker = lab.worker()
    lab.until(lambda: "waiting for the database" in lab.log(), what="the worker to wait")
    assert worker.poll() is None
    lab.migrate()
    job = lab.defer("evaluate_alerts", project_id=1)
    lab.until(lambda: lab.job(job).status == "succeeded", what="the job")


def test_16_every_task_is_in_exactly_one_list():
    registered = {name for name in tasks.app.tasks if not name.startswith("builtin:") and not name.startswith("procrastinate.")}
    assert not tasks.SAFE_TO_RETRY_TASKS & tasks.NEVER_RETRY_STALLED
    assert tasks.SAFE_TO_RETRY_TASKS | tasks.NEVER_RETRY_STALLED == set(jobs.JOBS)
    # Insights still runs in the web process: there is no place in the database for its progress.
    assert set(jobs.JOBS) - registered == {"build_insights"}
    for name in tasks.NEVER_RETRY_STALLED - {"loop_job"}:
        assert not jobs.JOBS[name].waits, f"{name} would be repeated after an error"
    assert tasks.app.tasks["recover_stalled"].lock is None  # not "": that is a lock like any other


def test_16_and_18_dead_workers_jobs_are_decided_by_name(lab):  # noqa: F811
    """One of a name that no release knows is failed; so is a safe one without attempts left. A dead sweeper is in no one's way."""
    dead = lab.one("INSERT INTO procrastinate_workers (last_heartbeat) VALUES (now() - interval '1 hour') RETURNING id")

    def stalled(task, attempts=0, lock=None, **args):
        job = lab.defer(task, lock=lock, **args)
        lab.sql("UPDATE procrastinate_jobs SET status = 'doing', worker_id = :w, attempts = :a WHERE id = :i", w=dead, a=attempts, i=job)
        return job

    sweeper = stalled("recover_stalled")
    unknown = stalled("no_such_task", lock="conv:1", call_id=1)
    safe, spent = stalled("evaluate_alerts", project_id=1), stalled("evaluate_alerts", attempts=3, project_id=2)
    behind = lab.defer("evaluate_alerts", lock="conv:1", project_id=3)
    lab.worker()
    lab.defer("recover_stalled")
    lab.until(lambda: lab.job(behind).status == "succeeded" and lab.job(safe).status == "succeeded", 30, "the jobs behind the dead ones")
    assert lab.job(unknown).status == "failed" and lab.job(spent).status == "failed"
    assert lab.job(sweeper).status in ("succeeded", "todo", "doing")


def test_a_release_and_the_recovery_go_before_a_backlog(lab, db):  # noqa: F811
    """A person waits for the one, and the jobs of a dead worker for the other: neither stands behind every conversation."""
    from app.models import Agent, AgentVersion

    project = lab.project()
    lab.metric(project, "CHECK-A")
    agent = lab.add(Agent(project_id=project, name="Helpline", provider="elevenlabs", provider_config={"agent_id": "live-agent"}))
    lab.add(AgentVersion(project_id=project, agent_id=agent, number=2, prompt="Two.", status="draft", source="manual", issue_ids=[],
                         test={"publish": {"status": "running", "by": "a@example.test", "sent": False}}))
    for _ in range(3):
        jobs.enqueue(db, "score_conversation", call_id=lab.conversation(project))
    jobs.enqueue(db, "publish_version", queue="fast", agent_id=agent, number=2)
    db.commit()
    lab.worker("fast", "--concurrency", "1", HANG="judge:0")  # the first conversation keeps the only place for good
    lab.until(lambda: lab.calls("judge"), what="the first conversation")
    assert lab.calls("prompt")
    assert lab.one("SELECT status::text FROM procrastinate_jobs WHERE task_name = 'publish_version'") == "succeeded"
    lab.until(lambda: lab.sql("SELECT 1 FROM procrastinate_jobs WHERE task_name = 'recover_stalled' AND priority > 0"), what="the periodic recovery")


def test_19_another_schema_and_time_zone(lab):  # noqa: F811
    role = lab.pg_url.username
    name = lab.pg_url.database
    lab.sql("DROP SCHEMA public CASCADE")
    lab.sql("CREATE SCHEMA other")
    lab.sql(f'ALTER DATABASE "{name}" SET search_path = other')
    lab.sql(f"ALTER DATABASE \"{name}\" SET timezone = 'Asia/Kolkata'")
    lab.engine.dispose()
    lab.migrate()
    lab.worker(ON_CONNECT="1")
    job = lab.defer("evaluate_alerts", project_id=1)
    lab.until(lambda: lab.job(job).status == "succeeded", what="the job")
    lab.until(lambda: lab.calls("connection"), what="the line about the connection")  # nothing in the job waits for it
    assert lab.calls("connection") == ["connection UTC other"], role


def test_a_time_limit_frees_the_lock_and_stops_what_cannot_be_cancelled(lab):  # noqa: F811
    first = lab.worker(LIMIT="score_conversation:1", HANG="judge:0")
    project = lab.project()
    lab.metric(project, "CHECK-A")
    call = lab.conversation(project)
    job = lab.defer("score_conversation", lock=f"conv:{call}", call_id=call)
    behind = lab.defer("evaluate_alerts", lock=f"conv:{call}", project_id=project)
    lab.until(lambda: lab.job(behind).status == "succeeded", what="the job behind it")
    lab.until(lambda: lab.job(job).status == "failed", what="the last attempt")
    assert lab.call(call).status == "failed" and "not finished after 1 seconds" in lab.call(call).error
    assert len(lab.calls("judge")) == 4  # the first and three more
    assert first.poll() is None
    lab.kill(first)

    stuck = lab.worker(LIMIT="score_conversation:1", OVERRUN="1", BLOCK="judge")  # keeps the whole process busy
    call = lab.conversation(project)
    lab.defer("score_conversation", lock=f"conv:{call}", call_id=call)
    assert stuck.wait(30) == 70
    lab.until(lambda: "does not stop at its time limit" in lab.log(), 1)


def test_a_worker_whose_own_loop_hangs_is_ended(lab):  # noqa: F811
    """Recording how a job ended waits for a row that something else holds, and with it the loop that takes jobs."""
    project = lab.project()
    lab.metric(project, "CHECK-A")
    call = lab.conversation(project)
    worker = lab.worker(LIMIT="score_conversation:3", HANG="judge:0", HUNG="3")
    lab.defer("score_conversation", lock=f"conv:{call}", call_id=call)
    lab.until(lambda: lab.calls("judge"), what="the scoring to begin")
    with lab.engine.begin() as held:
        held.execute(text("SELECT 1 FROM call_logs WHERE id = :i FOR UPDATE"), {"i": call})
        assert worker.wait(30) == 71
    assert "the event loop has not turned" in lab.log()


def test_sigterm_gives_running_jobs_time_and_puts_the_rest_back(lab):  # noqa: F811
    worker = lab.worker(HANG="judge:0", GRACE="1")
    project = lab.project()
    lab.metric(project, "CHECK-A")
    call = lab.conversation(project)
    job = lab.defer("score_conversation", lock=f"conv:{call}", call_id=call)
    lab.until(lambda: lab.calls("judge"), what="the scoring to begin")
    began = time.monotonic()
    worker.terminate()
    worker.wait(20)
    assert time.monotonic() - began < 15
    assert lab.job(job) == ("todo", 1) and lab.call(call).status == "evaluating"
    lab.worker()
    lab.until(lambda: lab.call(call).status == "completed", what="the next worker to finish it")


@pytest.mark.parametrize("seconds", [0.5, 12])
def test_a_short_database_interruption_does_not_end_what_runs(lab, seconds):  # noqa: F811
    """A restart of the database's proxy: the call goes on, and the same worker takes new jobs, at once as before."""
    from app.models import Agent, SimRun

    project = lab.project()
    agent = lab.add(Agent(project_id=project, name="Helpline", provider="elevenlabs", provider_config={"agent_id": "live-agent"}))
    sim = lab.add(SimRun(project_id=project, agent_id=agent, environment="production", purpose="manual", scenario="", script=["Hello"], variables={}))
    call = lab.defer("run_simulation", queue="slow", lock=f"agent:{agent}", sim_id=sim)
    database = Proxy(f"http://127.0.0.1:{lab.pg_url.port}")
    database.start()
    worker = lab.worker("slow", HANG="phone:0", DATABASE_URL=lab.pg_url.set(port=database.port).render_as_string(hide_password=False))
    lab.until(lambda: lab.calls("phone"), what="the call")
    time.sleep(1)
    database.stop()
    time.sleep(seconds)
    database.start()
    after = lab.defer("bulk_rescore", queue="slow", run_id=0)
    lab.until(lambda: lab.job(after).status == "succeeded", what="the next job")
    time.sleep(2)
    began = time.monotonic()
    after = lab.defer("bulk_rescore", queue="slow", run_id=0)
    lab.until(lambda: lab.job(after).status == "succeeded", what="one more")
    assert time.monotonic() - began < 3  # it hears of it again; looking alone takes up to 5 s
    assert worker.poll() is None and lab.job(call).status == "doing"
    assert lab.one("SELECT status FROM sim_runs") == "calling" and len(lab.calls("phone")) == 1


def test_rules_that_hold_in_the_code():
    """defer() names its connection, the queue is opened with open_async() only, and only the sweeper repeats a job."""
    app = BACKEND / "app"
    text_of = {p.relative_to(app).as_posix(): re.sub(r'""".*?"""|#[^\n]*', "", p.read_text(), flags=re.S) for p in Path(app).rglob("*.py")}
    assert {n for n, t in text_of.items() if re.search(r"\.defer(_async)?\(", t)} == {"services/jobs.py"}
    assert "connection=raw" in text_of["services/jobs.py"]
    assert {n for n, t in text_of.items() if "open_async()" in t} == {"worker.py"}
    assert not [n for n, t in text_of.items() if re.search(r"\b(app|tasks\.app|jobs\.app)\.open\(", t)]
    assert {n for n, t in text_of.items() if "retry_job(" in t} == {"tasks.py"}


def test_a_worker_that_masks_needs_its_key(lab):  # noqa: F811
    worker = lab.worker(PII_MASKING="true", PIIMASK_TAG_KEY="", DATA_DIR=str(Path(lab.data_dir) / "empty"), ENV="production")
    try:
        assert worker.wait(60) not in (0, None)
    except subprocess.TimeoutExpired:
        raise AssertionError(lab.log()) from None
