# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B3-2 (bucket3-contract.md §4.2, §4.4): `connector.fetch` runs in a child process that is killed on time. Black box: real
workers, real connector files and real processes; what is looked at is the stores, the log and the pids."""
import os
import re
import signal
import subprocess
import time
from typing import Any

import pytest
from sqlalchemy import text
from test_b2_1_support import ch
from test_b3_2_support import LANE, LanesLab, alive, lanes, lanes_lab  # noqa: F401

LIMIT = 8  # pull_source's hour, shortened with b2_2_child's $LIMIT
# The contract prints the text for the hour. A server that names the limit it enforced says the seconds here.
STOPPED = r"Stopped: the connector did not finish within (60 minutes|{} seconds)"
DIED = r"The connector process ended with code {}"
OUT_OF_MEMORY = r"(The connector process )?ran out of memory"
RAISED = r"{} at b32_probe\.py:\d+"
MODEL_KEYS = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "GROQ_API_KEY", "CUSTOM_OPENAI_API_KEY", "ELEVENLABS_API_KEY")


def gone(lab: LanesLab, pids: dict[str, int], seconds: float) -> None:
    lab.until(lambda: not any(map(alive, pids.values())), seconds, f"every process of the connector to be gone: {pids}")


def kept(lab: LanesLab) -> str:
    """Every row of both stores, and the worker's log."""
    tables = [r[0] for r in lab.sql("SELECT quote_ident(tablename) FROM pg_tables WHERE schemaname = 'public'")]
    found = [str(lab.sql(f"SELECT t::text FROM {table} t")) for table in tables]
    for table in ch(f"SELECT name FROM system.tables WHERE database = '{lab.ch_database}'", url=lab.ch_url):
        found.append(str(ch(f"SELECT * FROM `{table['name']}`", url=lab.ch_url)))
    return "\n".join([*found, lab.log()])


@pytest.mark.parametrize("mode, kinds", [("sleep", ("child",)), ("stubborn", ("child",)), ("tree", ("child", "grandchild")), ("gil", ("child",))],
                         ids=["sleeps-for-ever", "ignores-sigterm", "has-a-child-of-its-own", "holds-the-gil"])
def test_a_connector_that_hangs_is_killed_at_the_limit_and_the_source_is_pulled_again(lanes_lab: LanesLab, mode: str, kinds: tuple[str, ...]):  # noqa: F811
    lab = lanes_lab
    pull = lab.pull(mode=mode, again="wait")
    job = pull.defer()
    worker = lab.worker(LANE, LIMIT=f"pull_source:{LIMIT}")
    first = lab.ran_apart(pull, worker, *kinds)
    gone(lab, first, LIMIT + 5 + 10)
    assert worker.poll() is None, "the worker did not have to end"
    failed = lab.until(pull.runs, 30, "the run to be recorded")[0]
    assert failed.status == "failed" and re.fullmatch(STOPPED.format(LIMIT), failed.error), (failed.status, failed.error)
    assert pull.cursor() == failed.last_cutoff == lab.began_at
    pull.go()  # the second attempt waits for this
    lab.until(pull.done, 45, "the next run of the source to succeed: the lock is free and the job is tried again")
    assert pull.stored() == lanes(6) and pull.cursor() > lab.began_at
    lab.until(lambda: lab.job(job).status == "succeeded", 30, "the job")


def test_batches_stored_before_the_limit_stay_and_the_next_run_skips_them(lanes_lab: LanesLab):  # noqa: F811
    lab = lanes_lab
    pull = lab.pull(mode="sleep", again="wait", before=60, total=70)
    pull.defer()
    worker = lab.worker(LANE, LIMIT="pull_source:30")
    lab.ran_apart(pull, worker)
    failed = lab.until(pull.runs, 75, "the run to be stopped")[0]
    assert failed.status == "failed"
    stored = pull.stored()
    assert lanes(50) <= stored <= lanes(60) and pull.cursor() == lab.began_at
    pull.go()
    done = lab.until(pull.done, 60, "the next run")[0]
    assert (done.accepted, done.skipped, done.rejected) == (70 - len(stored), len(stored), 0)
    assert pull.stored() == lanes(70) and pull.cursor() > lab.began_at


def test_the_child_is_killed_on_time_while_the_worker_is_still_storing(lanes_lab: LanesLab):  # noqa: F811
    """§4.2 and §4.3: the kill does not wait for the thread that stores, and the job does not end, or give its lock away,
    while that thread runs."""
    lab = lanes_lab
    pull = lab.pull(mode="flood", size=20_000)
    with lab.engine.connect() as held:
        held.execute(text("LOCK TABLE raw_payloads IN ACCESS EXCLUSIVE MODE"))  # no original can be saved, so nothing is stored
        job = pull.defer()
        behind = lab.defer("evaluate_alerts", queue=LANE, lock=f"source:{pull.id}", project_id=pull.project)
        worker = lab.worker(LANE, LIMIT=f"pull_source:{LIMIT}")
        first = lab.ran_apart(pull, worker)
        gone(lab, first, LIMIT + 5 + 10)
        time.sleep(5)
        assert (lab.job(job).status, lab.job(job).attempts) == ("doing", 0), "the job ended while its thread still stored"
        assert lab.job(behind).status == "todo", "the job's lock was given to another while its thread still ran"
        held.rollback()
    failed = lab.until(pull.runs, 45, "the run to be recorded")[0]
    assert failed.status == "failed" and re.fullmatch(STOPPED.format(LIMIT), failed.error), (failed.status, failed.error)
    assert failed.last_cutoff == lab.began_at
    lab.until(lambda: lab.job(behind).status == "succeeded", 45, "the job behind it")
    lab.until(pull.done, 45, "the next run")
    assert lanes(6) <= pull.stored()


def test_sigterm_ends_the_connector_at_once_and_the_pull_is_tried_again(lanes_lab: LanesLab):  # noqa: F811
    lab = lanes_lab
    pull = lab.pull(mode="worst")  # a child of its own, SIGTERM ignored, the GIL held
    job = pull.defer()
    worker = lab.worker(LANE)
    first = lab.ran_apart(pull, worker, "child", "grandchild")
    asked = time.monotonic()
    worker.terminate()
    gone(lab, first, 5 + 10)
    try:
        worker.wait(max(1.0, 45 - (time.monotonic() - asked)))
    except subprocess.TimeoutExpired:
        raise AssertionError(f"the worker did not exit within 40 s of SIGTERM\n{lab.log()[-3000:]}") from None
    runs = pull.runs()
    assert [r.status for r in runs] == ["failed"], runs
    assert pull.marker not in runs[0].error and pull.token not in runs[0].error
    assert pull.cursor() == lab.began_at and lab.job(job).status == "todo"
    lab.worker(LANE)
    lab.until(pull.done, 60, "the next worker to pull the source")
    assert pull.stored() == lanes(6) and pull.cursor() > lab.began_at


@pytest.mark.parametrize("mode, kinds", [("sleep", ("child",)), ("worst", ("child", "grandchild"))], ids=["sleeps", "tree-that-holds-the-gil"])
def test_a_killed_worker_leaves_no_connector_and_the_source_is_pulled_to_the_end(lanes_lab: LanesLab, mode: str, kinds: tuple[str, ...]):  # noqa: F811
    lab = lanes_lab
    pull = lab.pull(mode=mode, before=60, total=70)
    pull.defer()
    worker = lab.worker(LANE)
    first = lab.ran_apart(pull, worker, *kinds)
    lab.until(lambda: len(pull.stored()) >= 50, 60, "the first batch to be stored")
    os.kill(worker.pid, signal.SIGKILL)  # the worker alone, not its group: nothing else is told
    worker.wait(20)
    gone(lab, first, 10 + 5)
    stored = pull.stored()
    assert not pull.done() and pull.cursor() == lab.began_at
    lab.worker("fast")
    lab.worker(LANE)
    lab.recover()
    done = lab.until(pull.done, 90, "the source to be pulled to the end")[0]
    assert (done.accepted, done.skipped, done.rejected) == (70 - len(stored), len(stored), 0)
    assert pull.stored() == lanes(70) and pull.cursor() > lab.began_at


@pytest.mark.parametrize("mode, said", [("os_exit:3", DIED.format(3)), ("os_exit:0", DIED.format(0)), ("sigkill", OUT_OF_MEMORY)],
                         ids=["exit-code-3", "exit-code-0", "a-sigkill-that-was-not-ours"])
def test_a_connector_process_that_dies_fails_the_run_and_says_how(lanes_lab: LanesLab, mode: str, said: str):  # noqa: F811
    lab = lanes_lab
    pull = lab.pull(mode=mode, again=mode, before=60, total=70)
    job = pull.defer()
    worker = lab.worker(LANE)
    lab.ran_apart(pull, worker)

    def over() -> bool:
        assert worker.poll() is None, f"the connector's end ended the worker\n{lab.log()[-3000:]}"
        return lab.job(job).status == "failed"

    lab.until(over, 120, "the last attempt")
    runs = pull.runs()
    assert len(runs) == 4 and lab.job(job).attempts == 4, "tried as §5.3 says: once, and three times more"
    for run in runs:
        assert run.status == "failed" and re.fullmatch(said, run.error), (run.status, run.error)
    assert pull.cursor() == lab.began_at and pull.stored() <= lanes(60)
    assert f"PRIVATE-{pull.marker}" not in kept(lab) and pull.token not in kept(lab)


@pytest.mark.parametrize("mode, said", [("raise_exit", f"{RAISED.format('SystemExit')}|{DIED.format(0)}"), ("forge_and_exit", DIED.format(0))],
                         ids=["raises-SystemExit-0", "forges-an-end-and-exits-0"])
def test_a_connector_that_leaves_halfway_is_failed_and_invents_nothing(lanes_lab: LanesLab, mode: str, said: str):  # noqa: F811
    lab = lanes_lab
    pull = lab.pull(mode=mode, again=mode)
    job = pull.defer()
    worker = lab.worker(LANE)
    lab.ran_apart(pull, worker)

    def over() -> bool:
        assert worker.poll() is None, f"the connector's end ended the worker\n{lab.log()[-3000:]}"
        return lab.job(job).status in ("failed", "succeeded")

    lab.until(over, 120, "the job")
    runs = pull.runs()
    assert runs and {r.status for r in runs} == {"failed"}, [(r.status, r.error) for r in runs]
    assert all(re.fullmatch(said, r.error) for r in runs), [r.error for r in runs]
    assert pull.cursor() == lab.began_at and pull.stored() <= lanes(3)


def test_what_a_connector_prints_or_writes_to_descriptor_1_changes_nothing_and_is_not_kept(lanes_lab: LanesLab):  # noqa: F811
    lab = lanes_lab
    pull = lab.pull(mode="noisy")  # 10 MB printed, forged lines and half a line on descriptor 1, secrets on stderr
    job = pull.defer()
    worker = lab.worker(LANE)
    lab.ran_apart(pull, worker)
    lab.until(lambda: lab.job(job).status in ("succeeded", "failed"), 90, "the job")
    runs = pull.runs()
    assert [(r.status, r.accepted, r.rejected, r.error) for r in runs] == [("done", 6, 0, "")], runs
    assert pull.stored() == lanes(6)
    log = lab.log()
    assert len(log) < 2_000_000, f"the connector's output went into the worker's log ({len(log)} characters)"
    assert "NOISE-" not in log and pull.marker not in log and pull.token not in log
    everything = kept(lab)
    assert f"PRIVATE-{pull.marker}" not in everything and pull.token not in everything and "lane-forged" not in everything


@pytest.mark.parametrize("mode, said", [("boom", RAISED.format("ValueError")), ("sys_exit", f"{RAISED.format('SystemExit')}|{DIED.format(1)}")],
                         ids=["raises", "sys-exit-with-a-message"])
def test_a_failing_connectors_message_secret_and_rows_are_kept_nowhere(lanes_lab: LanesLab, mode: str, said: str):  # noqa: F811
    lab = lanes_lab
    pull = lab.pull(mode=mode, again=mode)
    job = pull.defer()
    worker = lab.worker(LANE)
    lab.ran_apart(pull, worker)
    lab.until(lambda: lab.job(job).status == "failed", 120, "the last attempt")
    runs = pull.runs()
    assert runs and all(r.status == "failed" and re.fullmatch(said, r.error) for r in runs), [(r.status, r.error) for r in runs]
    everything = kept(lab)
    assert f"PRIVATE-{pull.marker}" not in everything and pull.token not in everything and "login failed" not in everything
    assert "synthetic question" not in lab.log() + "".join(r.error for r in runs)


def test_the_connector_gets_its_secret_and_nothing_of_ours(lanes_lab: LanesLab):  # noqa: F811
    lab = lanes_lab
    ours = {name: f"b32-{name.lower()}-must-stay" for name in (*MODEL_KEYS, "LANGFUSE_SECRET_KEY", "PIIMASK_TAG_KEY", "BETTER_AUTH_SECRET",
                                                               "SANDBOX_TOKEN", "B32_ANY_OTHER_VARIABLE")}
    pull = lab.pull()
    pull.defer()
    worker = lab.worker(LANE, **ours)
    lab.ran_apart(pull, worker)
    lab.until(pull.done, 60, "the run")
    said = pull.said()
    assert said["token_ok"], "the connector did not get the secret of its credential"
    env = said["env"]
    assert not [k for k in env if k.startswith(("DATABASE_URL", "CLICKHOUSE_URL", "VAULT_KEY")) or k in ours], sorted(env)
    told = "\n".join([*env.values(), *said["argv"]])
    addresses = [lab.pg_url.render_as_string(hide_password=False), lab.ch_url, lab.vault_key, pull.token]
    assert not [value for value in [*ours.values(), *addresses] if value in told]


def test_a_slow_store_slows_the_connector_and_nothing_waits_on_a_disk(lanes_lab: LanesLab):  # noqa: F811
    """100,000 conversations of 20 KB and a database that takes none: the connector has to stop soon."""
    lab = lanes_lab
    pull = lab.pull(mode="flood", before=0, size=20_000)
    progress = pull.state / "progress"

    def yielded() -> int:
        return int(progress.read_text() or 0) if progress.exists() else 0

    with lab.engine.connect() as held:
        held.execute(text("LOCK TABLE raw_payloads IN ACCESS EXCLUSIVE MODE"))  # no original can be saved, so nothing is stored
        pull.defer()
        worker = lab.worker(LANE)
        lab.ran_apart(pull, worker)

        def stalled():
            before = yielded()
            time.sleep(5)
            return before if before and before == yielded() else None

        assert lab.until(stalled, 90, "the connector to be held back") < 1000
        for folder, _, files in os.walk(lab.data_dir):
            for name in files:
                if not name.endswith((".py", ".pyc")):
                    with open(os.path.join(folder, name), "rb") as f:
                        assert b"synthetic question" not in f.read(), f"a conversation is on disk: {folder}/{name}"
        held.rollback()


def resident(pid: int) -> int:
    said = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return int(said or 0)  # KB


def peak(lab: LanesLab, refused: int) -> int:
    """The most memory one worker held while it pulled one conversation and `refused` of 500 KB that the gate refuses."""
    pull = lab.pull(mode="bulk", before=1, total=refused, size=500_000)
    pull.defer()
    worker = lab.worker(LANE)
    lab.ran_apart(pull, worker)
    most, end = 0, time.monotonic() + 240
    while not pull.done():
        assert worker.poll() is None and time.monotonic() < end, f"{[(r.status, r.error) for r in pull.runs()]}\n{lab.log()[-3000:]}"
        most = max(most, resident(worker.pid))
        time.sleep(0.05)
    row = pull.done()[0]
    assert (row.accepted, row.rejected) == (1, refused)
    lab.kill(worker)
    return most


def test_the_workers_memory_does_not_grow_with_the_number_of_conversations(lanes_lab: LanesLab):  # noqa: F811
    small = peak(lanes_lab, 100)  # 50 MB of conversations
    large = peak(lanes_lab, 1000)  # 500 MB: 450 MB more, if they were held
    assert large - small < 150 * 1024, f"the worker's peak was {small // 1024} MB for 100 conversations and {large // 1024} MB for 1,000"


OVERRUN = 8  # tasks.OVERRUN_S, shortened with b2_2_child's $OVERRUN


def beside(lab: LanesLab, pull_mode: str, **config: Any):
    """A pull on `pull_mode` whose later runs behave, and a test call that is in progress on the same worker."""
    pull = lab.pull(mode=pull_mode, again="wait", **config)
    call = lab.call_in_progress(LANE)
    job = pull.defer()
    worker = lab.worker(LANE, LIMIT=f"pull_source:{LIMIT}", OVERRUN=str(OVERRUN), PHONE_RELEASE=str(lab.phone))
    lab.until(lambda: lab.calls("phone"), 60, "the test call")
    return pull, call, job, worker


def nothing_was_cut_off(lab: LanesLab, call: int, worker: subprocess.Popen[bytes], began: float) -> None:
    """Past the time at which a thread that never ended would have ended the process, the call beside is still going."""
    time.sleep(max(0.0, began + LIMIT + OVERRUN + 5 - time.monotonic()))
    assert worker.poll() is None, f"the worker ended with {worker.poll()}\n{lab.log()[-3000:]}"
    assert lab.job(call).status == "doing", "the test call beside the pull was cut off"
    lab.phone.touch()
    lab.until(lambda: lab.job(call).status == "succeeded", 30, "the test call to finish")


@pytest.mark.parametrize("then", ["returns", "hangs"])
@pytest.mark.parametrize("session", ["same", "own"])
def test_a_copy_the_connector_forked_does_not_keep_the_pull_going(lanes_lab: LanesLab, session: str, then: str):  # noqa: F811
    """§4.4 item 11. The copy stays alive and holds what the connector's process holds, its end of the pipe included. In a
    session of its own it is outside the process group, so no kill reaches it."""
    lab = lanes_lab
    pull, call, job, worker = beside(lab, f"idle-copy-{session}-{then}")
    first = lab.ran_apart(pull, worker, "child", "copy")
    began = time.monotonic()
    run = lab.until(pull.runs, LIMIT + 5 + 15, "the run to be recorded")[0]
    if then == "hangs" or run.status != "done":
        assert run.status == "failed" and re.fullmatch(STOPPED.format(LIMIT), run.error), (run.status, run.error)
        assert pull.cursor() == lab.began_at
    else:
        assert pull.stored() == lanes(6) and pull.cursor() > lab.began_at
    if session == "same":  # "when the connector process ends by itself, well or badly, whatever it started is killed too"
        assert then == "hangs" or run.status == "done", (run.status, run.error)
        gone(lab, {"copy": first["copy"]}, 10)
    pull.go()  # a run that failed is tried again, and the second attempt waits for this
    lab.until(lambda: pull.done() and lab.job(job).status == "succeeded", 45, "the source to be pulled")
    assert pull.stored() == lanes(6)
    nothing_was_cut_off(lab, call, worker, began)


@pytest.mark.parametrize("when", ["first", "along"])
@pytest.mark.parametrize("session", ["same", "own"])
def test_a_forked_copy_that_also_yields_never_ends_the_pull_early(lanes_lab: LanesLab, session: str, when: str):  # noqa: F811
    """§4.4 item 11. The copy yields as many conversations of its own and ends, either long before the connector goes on or
    while it yields large ones of its own. However the stream then looks, a run that is `done` has every conversation."""
    lab = lanes_lab
    total, size = (6, 0) if when == "first" else (18, 20_000)
    pull, call, job, worker = beside(lab, f"yielding-copy-{session}-{when}", total=total, size=size)
    lab.ran_apart(pull, worker, "child", "copy")
    began = time.monotonic()
    run = lab.until(pull.runs, LIMIT + 5 + 15, "the run to be recorded")[0]
    if run.status == "done":
        assert lanes(total) <= pull.stored(), f"recorded as complete with {sorted(lanes(total) - pull.stored())} never stored"
    else:
        assert run.status == "failed" and pull.cursor() == lab.began_at, (run.status, run.error)
    pull.go()
    lab.until(lambda: pull.done() and lab.job(job).status == "succeeded", 60, "the source to be pulled")
    assert lanes(total) <= pull.stored()
    nothing_was_cut_off(lab, call, worker, began)
