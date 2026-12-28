# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B3-2 (bucket3-contract.md §4.1, §4.3, §4.4): three lanes, what runs in each, and thread jobs that keep their lock while
their thread runs. Black box: real workers, the queue's own tables, `doctor` and the Compose files."""
import json
import re
import subprocess
import sys
import time
from collections.abc import Callable
from typing import Any, get_args

import pytest
import yaml
from app import tasks, worker
from app.models import SimRun
from app.services import jobs
from app.services.jobs import Queue
from sqlalchemy import text
from test_b2_1_support import BACKEND, ROOT
from test_b3_2_support import LANE, Clickhouse, LanesLab, lanes_lab  # noqa: F401

LANES = {
    "fast": {"score_conversation", "fetch_recording", "transcribe", "finish_elevenlabs", "evaluate_alerts", "deliver_alert",
             "purge_conversation", "settle_move", "poll_sources", "recover_stalled"},
    "slow": {"erase_deleted", "bulk_rescore", "restate_metric", "copy_results", "loop_job", "publish_version", "run_simulation", "replay_unstored",
             "sweep", "retention"},
    "long": {"pull_source", "run_uat", "run_confirm", "run_test_suite", "build_insights"},  # B3-3 removed run_harvest (§8)
}
COMPOSE = ("selfhost/compose.yaml", "the compose file", "e2e/compose.e2e.yaml")


def test_each_task_has_its_lane():
    assert set(get_args(jobs.Queue)) == set(LANES)
    assert {queue: {name for name, spec in jobs.JOBS.items() if spec.queue == queue} for queue in LANES} == LANES
    for name, made in tasks.app.tasks.items():
        if name in jobs.JOBS:
            assert made.queue == jobs.JOBS[name].queue, f"{name} is registered for another lane than JOBS gives it"


def test_no_job_of_an_hour_or_more_is_outside_long_but_the_nightly_clean_up():
    assert {name for name, spec in jobs.JOBS.items() if spec.limit_s >= 3600 and spec.queue != "long"} == {"retention"}


def test_a_uat_and_a_check_go_first_and_a_pull_does_not():
    assert (jobs.JOBS["run_uat"].first, jobs.JOBS["run_confirm"].first, jobs.JOBS["pull_source"].first) == (True, True, False)


def test_the_lanes_take_8_4_and_4_jobs_unless_told_otherwise():
    assert dict(worker.CONCURRENCY) == {"fast": 8, "slow": 4, "long": 4}


def up(lab: LanesLab, check: Callable[[], Any], seconds: float = 60, what: str = "the expected state") -> Any:
    """`lab.until`, which also gives up at once when a worker has ended."""

    def looked():
        assert all(w.poll() is None for w in lab.workers), f"a worker ended\n{lab.log()[-3000:]}"
        return check()

    return lab.until(looked, seconds, what)


def calls_of(lab: LanesLab, project: int, count: int) -> list[int]:
    return [lab.conversation(project, status="completed", environment="production") for _ in range(count)]


def a_call(lab: LanesLab, project: int, agent: int) -> int:
    return lab.add(SimRun(project_id=project, agent_id=agent, environment="production", purpose="manual", scenario="", script=["Hello"], variables={}))


def test_each_lane_runs_its_number_of_jobs_at_once(lanes_lab: LanesLab):  # noqa: F811
    lab = lanes_lab
    project = lab.project()
    lab.metric(project, "CHECK-A")
    for _ in range(5):
        agent = lab.voice_agent(project)
        lab.ask("run_uat", agent_id=agent, number=2)
        sim = a_call(lab, project, agent)
        lab.ask("run_simulation", lock=f"b32-sim:{sim}", sim_id=sim)
    for _ in range(9):
        lab.ask("score_conversation", call_id=lab.conversation(project))
    lab.worker("long", HANG="prompt:0")
    lab.worker("slow", HANG="phone:0")
    lab.worker("fast", HANG="judge:0")

    def doing() -> tuple[int, int, int]:
        return tuple(lab.statuses(task).count("doing") for task in ("score_conversation", "run_simulation", "run_uat"))  # pyright: ignore[reportReturnType]

    up(lab, lambda: doing() == (8, 4, 4), 60, "every lane to be full")
    time.sleep(3)
    assert doing() == (8, 4, 4)
    assert [lab.statuses(task).count("todo") for task in ("score_conversation", "run_simulation", "run_uat")] == [1, 1, 1]


def test_four_hanging_uats_and_ten_waiting_pulls_leave_scoring_and_test_calls_moving(lanes_lab: LanesLab):  # noqa: F811
    lab = lanes_lab
    project = lab.project()
    metric = lab.metric(project, "CHECK-A")
    lab.worker("long", HANG="prompt:0")
    pulled = lab.pull(project=project, evaluate=True, before=0, total=2)
    lab.ask("pull_source", source_id=pulled.id, started_by="manual")
    up(lab, pulled.done, 60, "the first pull")
    arrived = [r.id for r in lab.sql("SELECT id FROM call_logs WHERE project_id = :p ORDER BY id", p=project)]
    queued = lab.sql("SELECT queue_name FROM procrastinate_jobs WHERE task_name = 'score_conversation' AND status = 'todo'")
    assert len(arrived) == 2 and [r.queue_name for r in queued] == ["slow", "slow"], "pulled conversations are scored in slow"

    for _ in range(4):
        lab.ask("run_uat", agent_id=lab.voice_agent(project), number=2)
    up(lab, lambda: len(lab.calls("prompt")) == 4, 60, "four UAT runs to hang")
    waiting = [lab.pull(before=0, total=1) for _ in range(10)]
    for pull in waiting:
        lab.ask("pull_source", source_id=pull.id, started_by="manual")

    agent = lab.voice_agent(project)
    sim = a_call(lab, project, agent)
    lab.ask("run_simulation", lock=f"agent:{agent}", sim_id=sim)
    calls_of(lab, project, 3)
    lab.rescore(project, metric)
    lab.worker("slow")
    lab.worker("fast")

    up(lab, lambda: lab.statuses("run_simulation") == ["succeeded"], 60, "the test call")
    up(lab, lambda: lab.one("SELECT status FROM eval_runs WHERE kind = 'rescore'") == "done", 60, "the re-score")
    up(lab, lambda: {lab.call(c).status for c in arrived} == {"completed"}, 60, "the pulled conversations to be scored")
    assert lab.statuses("run_uat") == ["doing"] * 4
    assert lab.statuses("pull_source") == ["succeeded"] + ["todo"] * 10 and not any(p.runs() for p in waiting)


def test_a_uat_and_a_check_go_before_the_pulls_that_wait(lanes_lab: LanesLab):  # noqa: F811
    lab = lanes_lab
    project = lab.project()
    running = lab.pull(mode="wait")
    lab.ask("pull_source", source_id=running.id, started_by="manual")
    lab.worker(LANE, "--concurrency", "1")
    up(lab, running.pids, 60, "the pull that keeps the only place")
    for _ in range(3):
        pull = lab.pull(before=0, total=1)
        lab.ask("pull_source", source_id=pull.id, started_by="manual")
    lab.ask("run_uat", agent_id=lab.voice_agent(project), number=2)
    lab.ask("run_confirm", agent_id=lab.voice_agent(project), number=2, count=1)
    running.go()
    up(lab, lambda: not lab.sql("""SELECT 1 FROM procrastinate_jobs WHERE status IN ('todo', 'doing')
                                   AND task_name IN ('pull_source', 'run_uat', 'run_confirm')"""), 90, "all of them")
    started = [r.task_name for r in lab.sql("""SELECT j.task_name FROM procrastinate_jobs j JOIN procrastinate_events e ON e.job_id = j.id AND e.type = 'started'
                                               WHERE j.task_name IN ('pull_source', 'run_uat', 'run_confirm') GROUP BY j.id, j.task_name ORDER BY min(e.at)""")]
    assert started[0] == "pull_source" and set(started[1:3]) == {"run_uat", "run_confirm"} and started[3:] == ["pull_source"] * 3, started


def test_jobs_an_older_release_left_in_slow_still_run_there_and_new_ones_go_to_long(lanes_lab: LanesLab):  # noqa: F811
    lab = lanes_lab
    project = lab.project()
    uat, check = lab.voice_agent(project), lab.voice_agent(project)
    pull = lab.pull(before=0, total=2)
    left = [lab.defer("run_uat", queue="slow", lock=f"agent:{uat}", agent_id=uat, number=2),
            lab.defer("run_confirm", queue="slow", lock=f"agent:{check}", agent_id=check, number=2, count=1),
            pull.defer("slow")]
    lab.worker("slow")  # and no long worker at all
    up(lab, lambda: {lab.job(j).status for j in left} == {"succeeded"}, 90, "the old jobs")
    assert pull.done()

    lab.ask("run_uat", agent_id=uat, number=2)
    lab.ask("run_confirm", agent_id=check, number=2, count=1)
    lab.ask("pull_source", source_id=pull.id, started_by="manual")
    lab.ask("build_insights", facet_id=1, args={})
    lab.ask("run_test_suite", suite_run_id=1)
    new = lab.sql("SELECT task_name, queue_name FROM procrastinate_jobs WHERE status = 'todo' AND task_name = ANY(:t)", t=sorted(LANES["long"]))
    assert {(r.task_name, r.queue_name) for r in new} == {(name, "long") for name in LANES["long"]}


def test_a_harvest_job_an_older_release_left_queued_fails_and_holds_nothing_up(lanes_lab: LanesLab):  # noqa: F811
    """§8: B3-3 removes `run_harvest`. B3-1 queued it in `slow`, B3-2 in `long`; one of each is still waiting after the upgrade."""
    lab = lanes_lab
    project = lab.project()
    left, behind = [], []
    for queue in ("slow", "long"):
        left.append(lab.defer("run_harvest", queue=queue, lock=f"harvest-{queue}", args={"run_id": 1}))
        behind.append(lab.defer("evaluate_alerts", queue=queue, lock=f"harvest-{queue}", project_id=project))  # needs the same lock
        lab.worker(queue, "--concurrency", "1")
    up(lab, lambda: [lab.job(j).status for j in behind] == ["succeeded"] * 2, 60, "the jobs behind the harvests")
    assert [lab.job(j).status for j in left] == ["failed"] * 2
    later = [lab.defer("evaluate_alerts", queue=queue, project_id=project) for queue in ("slow", "long")]
    up(lab, lambda: [lab.job(j).status for j in later] == ["succeeded"] * 2, 60, "the workers to go on")


def most_connections(lab: LanesLab, queue: str, seconds: float = 6) -> int:
    most, end = 0, time.monotonic() + seconds
    while time.monotonic() < end:
        most = max(most, lab.connections(queue))
        time.sleep(0.05)
    return most


@pytest.mark.parametrize("queue", ["fast", "slow", LANE], ids=["fast", "slow", "long"])
def test_full_lanes_keep_each_worker_at_20_connections_or_fewer(lanes_lab: LanesLab, queue: str):  # noqa: F811
    """Eight jobs in one worker, each held where it records its run: there a pull has its run lock, its session and more,
    and a worker without a cap holds over 25 connections. `fast` takes eight as it is; the others are told to. (With four
    pulls, no load gets near 20.) Every pull still ends, so the cap starves none of them."""
    lab = lanes_lab
    pulls = [lab.pull(before=2, total=2) for _ in range(8)]
    with lab.engine.connect() as held:
        held.execute(text("LOCK TABLE source_runs IN ACCESS EXCLUSIVE MODE"))
        for pull in pulls:
            pull.defer(queue)
        lab.worker(queue, *([] if queue == "fast" else ["--concurrency", "8"]))
        up(lab, lambda: lab.statuses("pull_source").count("doing") == 8, 60, "eight pulls at once")
        most = most_connections(lab, queue, 10)
        held.rollback()
    assert 0 < most <= 20, f"one worker held {most} connections"
    up(lab, lambda: all(p.done() for p in pulls), 90, "the pulls to end")


def test_a_lane_run_with_more_jobs_at_once_opens_no_more_than_20_connections(lanes_lab: LanesLab):  # noqa: F811
    """`long` at the most it takes, ten: a worker without a cap holds about 30 here. Every pull still ends."""
    lab = lanes_lab
    pulls = [lab.pull(before=2, total=2) for _ in range(10)]
    with lab.engine.connect() as held:
        held.execute(text("LOCK TABLE source_runs IN ACCESS EXCLUSIVE MODE"))  # each pull waits where it records its run
        for pull in pulls:
            lab.ask("pull_source", source_id=pull.id, started_by="manual")
        lab.worker(LANE, "--concurrency", "10")
        up(lab, lambda: lab.statuses("pull_source").count("doing") == 10, 60, "ten pulls at once")
        most = most_connections(lab, LANE, 10)
        held.rollback()
    assert 0 < most <= 20, f"one worker held {most} connections"
    up(lab, lambda: all(p.done() for p in pulls), 90, "the pulls to end")


def test_the_long_worker_refuses_more_than_10_jobs_at_once(lanes_lab: LanesLab):  # noqa: F811
    lab = lanes_lab
    try:
        status, said = lab.run("app.worker", "--queue", "long", "--concurrency", "11", timeout=60, TMPDIR=lab.data_dir, VAULT_KEY=lab.vault_key)
    except subprocess.TimeoutExpired:
        raise AssertionError("the long worker started with --concurrency 11") from None
    told = re.sub(r"\d{4}-\d\d-\d\d[ T][\d:.,]+", "", said)  # without the times of its log lines
    assert status != 0 and re.search(r"\b10\b", told), f"refused, naming the limit of 10: exit {status}\n{said[-2000:]}"
    lab.worker("long", "--concurrency", "10")
    up(lab, lambda: lab.run("app.worker", "--queue", "long", "--check", TMPDIR=lab.data_dir)[0] == 0, 45, "the long worker with 10")


def doctor_says(lab: LanesLab) -> dict[str, str]:
    ran = subprocess.run([sys.executable, "-m", "app.doctor", "--json"], cwd=BACKEND, env=lab.env(VAULT_KEY=lab.vault_key, AUTH_URL="http://127.0.0.1:1"),
                         capture_output=True, text=True, timeout=150)
    found = [c for c in json.loads(ran.stdout)["checks"] if c["check"] == "workers"]
    assert len(found) == 1, found
    return found[0]


def test_doctor_expects_a_live_worker_in_each_lane(lanes_lab: LanesLab):  # noqa: F811
    lab = lanes_lab
    lab.worker("fast")
    lab.worker("slow")
    up(lab, lambda: lab.connections("fast") and lab.connections("slow"), 60, "two workers")
    said = doctor_says(lab)
    assert said["status"] == "FAIL" and "long" in said["found"], said
    lab.worker("long")
    up(lab, lambda: lab.connections("long"), 60, "the third")
    assert doctor_says(lab)["status"] == "OK"
    up(lab, lambda: lab.run("app.worker", "--queue", "long", "--check", TMPDIR=lab.data_dir)[0] == 0, 30, "its healthcheck")


# Thread jobs (§4.3): the function each runs in its thread, held by b3_2_child's $STUCK until the test lets it go.
THREADS: dict[str, tuple[Queue, str, str]] = {
    "erase_deleted": ("slow", "app.services.retention:purge_deleted", "erase"),
    "poll_sources": ("fast", "app.services.pull:poll_sources", "poll_sources"),
    "replay_unstored": ("slow", "app.services.ingest:replay_unstored", "replay_unstored"),
    "sweep": ("slow", "app.services.scoring:reconcile", "sweep"),
    "retention": ("slow", "app.services.retention:delete_expired", "retention"),
}


def held_job(lab: LanesLab, task: str, **over: str) -> tuple[int, int, subprocess.Popen[bytes]]:
    """`task`, its thread held, and a job behind it that needs the same lock: (the job, the one behind, the worker)."""
    queue, stuck, lock = THREADS[task]
    job = lab.defer(task, queue=queue, lock=lock)
    behind = lab.defer("evaluate_alerts", queue=queue, lock=lock, project_id=lab.project())
    made = lab.worker(queue, STUCK=stuck, LIMIT=f"{task}:2", **over)
    up(lab, lambda: lab.calls("thread-began"), 60, "the thread")
    return job, behind, made


@pytest.mark.parametrize("task", list(THREADS))
def test_a_thread_job_past_its_limit_keeps_its_lock_while_the_thread_runs(lanes_lab: LanesLab, task: str):  # noqa: F811
    lab = lanes_lab
    job, behind, made = held_job(lab, task)
    time.sleep(8)  # the limit of 2 s and well past it
    assert not lab.calls("thread-ended")
    assert (lab.job(job).status, lab.job(job).attempts) == ("doing", 0), "the job ended while its thread still ran"
    assert lab.job(behind).status == "todo", "the job's lock was given to another while its thread still ran"
    lab.release.touch()
    up(lab, lambda: lab.job(behind).status == "succeeded", 45, "the job behind it")
    assert lab.job(job).status != "doing" or lab.job(job).attempts > 0


@pytest.mark.parametrize("task", ["erase_deleted", "poll_sources"])
def test_a_thread_that_goes_on_past_the_overrun_ends_the_process(lanes_lab: LanesLab, task: str):  # noqa: F811
    lab = lanes_lab
    _, behind, made = held_job(lab, task, OVERRUN="3")
    lab.until(lambda: made.poll() is not None, 40, "the worker to end itself")
    assert made.returncode == 70, lab.log()[-3000:]
    assert lab.job(behind).status == "todo" and not lab.calls("thread-ended")


def test_a_replay_backlog_against_a_silent_clickhouse_stops_itself_and_is_stored_later(lanes_lab: LanesLab):  # noqa: F811
    """§4.3 and §4.4 item 10: 40 payloads wait, each try takes a second, and the job may take 5 s. It is told to stop; the
    overrun (10 s more) would end the process and the test call with it."""
    lab = lanes_lab
    clickhouse = Clickhouse(lab.ch_url)
    clickhouse.start()
    try:
        made = lab.worker("slow", CLICKHOUSE_URL=clickhouse.url, CLICKHOUSE_TIMEOUT_S="1", LIMIT="replay_unstored:5",
                          OVERRUN="10", PHONE_RELEASE=str(lab.phone))
        up(lab, lambda: lab.connections("slow"), 60, "the worker")
        clickhouse.silent.set()
        project = lab.project()
        lab.unstored(project, 40)
        call = lab.call_in_progress("slow")
        up(lab, lambda: lab.calls("phone"), 60, "the test call")
        job = lab.defer("replay_unstored", queue="slow", lock="replay_unstored")
        up(lab, lambda: clickhouse.heard, 60, "the replay to reach ClickHouse")
        began = time.monotonic()
        up(lab, lambda: lab.job(job).status not in ("todo", "doing"), 90, "the job to stop by itself")
        up(lab, lambda: time.monotonic() - (clickhouse.heard or 0) > 4, 60, "the work to stop with the job: ClickHouse is still being asked")
        time.sleep(max(0.0, began + 5 + 10 + 5 - time.monotonic()))
        assert made.poll() is None, f"the worker ended with {made.poll()}\n{lab.log()[-3000:]}"
        assert lab.job(call).status == "doing", "the test call in the same lane was cut off"
        lab.phone.touch()
        up(lab, lambda: lab.job(call).status == "succeeded", 30, "the test call to finish")

        def statuses() -> dict[str, int]:
            return dict(lab.sql("SELECT status, count(*) FROM raw_payloads WHERE project_id = :p GROUP BY status", p=project))  # pyright: ignore[reportArgumentType]

        assert statuses() == {"received": 40}, "what was not handled has to be still waiting"
        clickhouse.answer()
        runs = [lab.defer("replay_unstored", queue="slow", lock="replay_unstored")]

        def stored() -> bool:
            if statuses() != {"stored": 40} and lab.job(runs[-1]).status not in ("todo", "doing"):  # one run may not get through all of it
                runs.append(lab.defer("replay_unstored", queue="slow", lock="replay_unstored"))
            return statuses() == {"stored": 40}

        up(lab, stored, 90, "later runs to store them")
        assert lab.one("SELECT count(*) FROM call_logs WHERE project_id = :p", p=project) == 40
    finally:
        clickhouse.stop()


def test_the_clean_up_against_a_silent_clickhouse_stops_itself_and_erases_later(lanes_lab: LanesLab):  # noqa: F811
    """§4.3 with the nightly `retention`: what was deleted in 40 months waits to be erased, month by month, and each try takes
    a second. The job may take 5 s. It is told to stop; the overrun (10 s more) would end the process and the test call with it."""
    lab = lanes_lab
    clickhouse = Clickhouse(lab.ch_url)
    clickhouse.start()
    try:
        made = lab.worker("slow", CLICKHOUSE_URL=clickhouse.url, CLICKHOUSE_TIMEOUT_S="1", LIMIT="retention:5",
                          OVERRUN="10", PHONE_RELEASE=str(lab.phone))
        up(lab, lambda: lab.connections("slow"), 60, "the worker")
        clickhouse.silent.set()
        project = lab.project()
        lab.deleted(project, 40)

        def left() -> int:
            return lab.one("SELECT count(*) FROM deleted_conversations WHERE purged_at IS NULL")  # pyright: ignore[reportReturnType]

        call = lab.call_in_progress("slow")
        up(lab, lambda: lab.calls("phone"), 60, "the test call")
        job = lab.defer("retention", queue="slow", lock="retention")
        up(lab, lambda: clickhouse.heard, 60, "the clean-up to reach ClickHouse")
        began = time.monotonic()
        up(lab, lambda: lab.job(job).status not in ("todo", "doing"), 90, "the job to stop by itself")
        up(lab, lambda: time.monotonic() - (clickhouse.heard or 0) > 4, 60, "the work to stop with the job: ClickHouse is still being asked")
        time.sleep(max(0.0, began + 5 + 10 + 5 - time.monotonic()))
        assert made.poll() is None, f"the worker ended with {made.poll()}\n{lab.log()[-3000:]}"
        assert lab.job(call).status == "doing", "the test call in the same lane was cut off"
        lab.phone.touch()
        up(lab, lambda: lab.job(call).status == "succeeded", 30, "the test call to finish")
        assert left() == 40, "what was not erased has to be still waiting"
        clickhouse.answer()
        runs = [lab.defer("retention", queue="slow", lock="retention")]

        def erased() -> bool:
            if left() and lab.job(runs[-1]).status not in ("todo", "doing"):  # one run may not get through all of it
                runs.append(lab.defer("retention", queue="slow", lock="retention"))
            return not left()

        up(lab, erased, 90, "later runs to erase what waited")
    finally:
        clickhouse.stop()


def services(file: str) -> dict[str, Any]:
    return yaml.safe_load((ROOT / file).read_text())["services"]


def size(value: object) -> int:
    """A Compose memory size in bytes; `${NAME:-default}` is its default."""
    plain = re.sub(r"\$\{\w+:-([^}]*)\}", r"\1", str(value)).strip().lower()
    number, unit = re.fullmatch(r"(\d+)\s*([kmg]?)b?", plain).groups()  # pyright: ignore[reportOptionalMemberAccess]
    return int(number) * 1024 ** " kmg".index(unit or " ")


@pytest.mark.parametrize("file", COMPOSE)
def test_compose_has_a_worker_for_each_lane(file: str):
    found = services(file)
    assert {name for name in found if name.startswith("worker-")} == {f"worker-{lane}" for lane in LANES}
    for lane in LANES:
        made = found[f"worker-{lane}"]
        assert made["command"] == ["python", "-m", "app.worker", "--queue", lane]
        assert made["healthcheck"]["test"] == ["CMD", "python", "-m", "app.worker", "--queue", lane, "--check"]
        assert made["stop_grace_period"] == "40s"
        assert size(made.get("mem_limit", "0")) == 1024 ** 3, f"{file}: worker-{lane} has 1g"
    slow, long = ({k: v for k, v in found[f"worker-{lane}"].items() if k != "mem_limit"} for lane in ("slow", "long"))
    assert long == json.loads(json.dumps(slow).replace("slow", "long")), f"{file}: worker-long is worker-slow but for its lane"


def test_the_bundled_postgres_takes_200_connections():
    made = services("selfhost/compose.yaml")["postgres"]
    said = json.dumps(made)
    for volume in made.get("volumes", []):  # or in a configuration file that is mounted
        source = str(volume).split(":")[0]
        if source.startswith(".") and (ROOT / "selfhost" / source).is_file():
            said += (ROOT / "selfhost" / source).read_text()
    assert re.search(r"max_connections\s*=\s*200\b", said), "selfhost/compose.yaml: Postgres is started with max_connections=200"
