# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B2-5: the cases that docs/pr5-plan.md (section 7, "To add") adds to §8.8: the traps of its section 2, a rename and quick
edits, and a worker killed in the middle of a delete. A bulk re-score during a delete and the copies the contract forgets
are beside numbers 12 and 10 in test_b2_5_deletion_contract.py; a failed trace step is in the recording of number 1."""
import contextlib
import os
import secrets
import signal
import subprocess
import sys
from datetime import datetime, timezone

import pytest
from cryptography.fernet import Fernet
from process_groups import kill_group
from test_b2_1_support import BACKEND, client, conversation, ingest, stores, wait_until  # noqa: F401
from test_b2_5_support import (
    SPOKEN,
    Gate,
    in_clickhouse,
    in_files,
    in_postgres,
    local,
    one,
    pg,
    said,
    scripted,  # noqa: F401
    settle,
    shop,  # noqa: F401
    worker,  # noqa: F401
)



def test_trap_versions_of_one_conversation_are_not_added_up(shop):
    metric, external_id = shop.metric("Versions"), f"v-{secrets.token_hex(4)}"
    call = shop.conv(external_id=external_id)
    for n in (1, 2, 3):
        more = [("user", f"More {i}.") for i in range(n)]
        assert ingest(shop.project_id, conversation(said(*SPOKEN, *more), external_id, started_at=local(1), environment="production")) == call
    shop.plant(call, metric, "pass")
    assert len(in_clickhouse(external_id)) == 1  # one column, with a row for each version
    [listed] = shop.ask("GET", "/calls")
    assert (listed["turns"], shop.monitor()["totals"]["calls"], shop.of_metric(metric)["evaluations"]) == (5, 1, 1)


def test_trap_a_result_made_twice_counts_once_and_the_later_one_wins(shop):
    metric, call = shop.metric("Twice"), shop.conv()
    for state in ("fail", "pass", "fail"):
        shop.plant(call, metric, state)
    m = shop.of_metric(metric)
    assert (m["passed"], m["failed"], m["evaluations"]) == (0, 1, 1)


def corrected(shop) -> tuple[int, str, str]:
    """A conversation that is said to have started five days ago, and later two days ago."""
    metric, external_id = shop.metric("Corrected"), f"late-{secrets.token_hex(4)}"
    call = shop.conv(local(5), external_id=external_id)
    assert ingest(shop.project_id, conversation(said(*SPOKEN), external_id, started_at=local(2), environment="production")) == call
    shop.plant(call, metric, "fail")
    return metric, local(5).date().isoformat(), local(2).date().isoformat()


def days_of(shop, metric: int) -> tuple[list[str], list[str]]:
    seen = shop.monitor(days=7)
    [m] = [m for m in seen["metrics"] if m["metric_id"] == metric]
    return [d["date"] for d in seen["daily"] if d["calls"]], [d["date"] for d in m["daily"] if d["evaluations"]]


def test_trap_tiles_and_charts_put_a_corrected_start_on_the_same_day(shop):
    metric, _, _ = corrected(shop)
    tiles, chart = days_of(shop, metric)
    assert tiles == chart and len(tiles) == 1


def test_trap_the_day_of_a_conversation_is_that_of_its_first_start(shop):
    """§2 no. 8: `started_at` is frozen and is the date-filter key; the corrected time is shown on the page only."""
    metric, first, later = corrected(shop)
    tiles, chart = days_of(shop, metric)
    assert (tiles, chart) != ([later], [later]), "counted on the corrected day"
    assert (tiles, chart) == ([first], [first])


def test_trap_yes_and_no_have_no_average(shop):
    metric, number = shop.metric("Yes or no"), shop.metric("Number", eval_type="numeric")
    for state, n in (("pass", 2), ("fail", 5)):
        call = shop.conv()
        shop.plant(call, metric, state)
        shop.plant(call, number, "pass", n)
    m = shop.of_metric(metric)
    assert m["avg_value"] is None and {d["avg_value"] for d in m["daily"]} == {None}
    assert {d["value"]: d["count"] for d in m["distribution"]} == {"yes": 1, "no": 1}
    assert shop.of_metric(number)["avg_value"] == 3.5


def test_trap_results_of_single_steps_are_not_conversations(shop):
    metric, call = shop.metric("Steps"), shop.conv()
    shop.plant(call, metric, "pass")
    for i in range(1, 4):
        shop.plant(call, metric, "fail", mirror=False, target_step_idx=i)
    shop.plant(call, metric, "fail", mirror=False, target_span_id="7" * 16)
    m = shop.of_metric(metric)
    assert (m["passed"], m["failed"], m["evaluations"]) == (1, 0, 1)
    assert shop.result(call, metric)["passed"] is True


def test_trap_a_slice_leaves_out_what_does_not_count(shop):
    metric, here, off, own = shop.metric("Counts"), shop.agent("Here"), shop.agent("Off"), shop.agent("Own")
    for agent in (here, off, own):
        shop.plant(shop.conv(agent_id=agent), metric, "pass")
    shop.plant(shop.conv(agent_id=here), metric, "fail", mirror=False, target_step_idx=1)
    shop.ask("PUT", f"/agents/{off}/metrics/{metric}", json={"on": False})
    shop.ask("PUT", f"/agents/{own}/metrics-scope", json={"own_only": True})
    answer = shop.ask("GET", "/scores/slice", params={"metric_id": metric, "group_by": "agent_id"})
    [found] = [v for v in answer.values() if isinstance(v, list)]
    assert [(g["agent_id"], g["passed"], g["failed"]) for g in found] == [(here, 1, 0)]


def test_trap_a_label_shows_the_verdict_of_the_conversation_after_an_edit(shop):
    verdict, intent = shop.made("Decides"), shop.metric("Intent", eval_type="enum", enum_values=["order", "refund"])
    shop.decide(verdict)
    for label, state in (("order", "pass"), ("order", "fail"), ("refund", "fail")):
        call = shop.conv()
        shop.plant(call, verdict, state)
        shop.plant(call, intent, "pass", label)
    shop.ask("PATCH", f"/metrics/{verdict}", json={"prompt": "Another question?\n{{transcript}}"})
    [by_label] = [b for b in shop.monitor()["breakdowns"] if b["metric_id"] == intent]
    assert {v["value"]: (v["calls"], v["failed"], v["pass_rate"]) for v in by_label["values"]} == {"order": (2, 1, 0.5), "refund": (1, 1, 0.0)}


def test_trap_the_conversations_of_a_deleted_agent_belong_to_no_agent(shop):
    metric, agent = shop.metric("Orphans"), shop.agent("Gone")
    shop.decide(metric)
    shop.plant(shop.conv(agent_id=agent), metric, "pass")
    shop.ask("DELETE", f"/agents/{agent}")
    seen = shop.monitor()
    assert [(a["agent_id"], a["calls"], a["passed"]) for a in seen["by_agent"]] == [(None, 1, 1)]
    assert shop.of_metric(metric)["passed"] == 1


def test_trap_a_number_in_the_metadata_is_no_label(shop):
    for i, attempt in enumerate((3, "3", 4, True, "4", False)):
        shop.conv(metadata={"attempt": attempt, "customer": f"c{i}"})
    of = {b["key"]: {v["value"]: v["calls"] for v in b["values"]} for b in shop.monitor()["breakdowns"]}
    assert of["attempt"] == {"3": 1, "4": 1, "yes": 1, "no": 1, "(no label)": 2}


def test_trap_a_key_that_is_different_everywhere_is_no_breakdown(shop):
    for i in range(61):
        shop.conv(metadata={"ticket": f"t{i}", "tier": "gold" if i % 2 else "silver"})
    assert [b["key"] for b in shop.monitor()["breakdowns"]] == ["tier"]


def test_trap_an_experts_note_fails_a_conversation(shop):
    metric, call = shop.metric("Fine"), shop.conv()
    shop.plant(call, metric, "pass")
    shop.ask("POST", f"/calls/{call}/sme", json={"reason": "Synthetic reason."}, headers=shop.person("expert@example.test"))
    seen = shop.monitor()
    assert (seen["totals"]["failed"], seen["expert_failed"], [m["name"] for m in seen["metrics"]]) == (1, 1, ["Fine"])
    [listed] = shop.ask("GET", "/calls", params={"success": "false"})
    assert listed["failed_metrics"] == ["SME review"]


def test_trap_what_is_not_copied_yet_is_said_and_not_counted(shop):
    metric = shop.metric("Copied")
    shop.plant(shop.conv(), metric, "pass")
    old = shop.conv()
    shop.plant(old, metric, "fail")
    pg("UPDATE call_logs SET content_version = 0, transcript = CAST(:t AS json) WHERE id = :c", c=old, t='[{"role": "caller", "content": "Said long ago."}]')
    assert shop.monitor()["backfill_pending"] == 1
    m = shop.of_metric(metric)
    assert (m["passed"], m["failed"]) == (1, 0)
    assert [t["content"] for t in shop.get(old)["transcript"]] == ["Said long ago."]


def test_after_a_rename_new_results_are_counted_with_the_old_ones(shop, scripted):
    metric, before, after = shop.made("First name"), shop.conv(), shop.conv()
    shop.score_now(before, metric)
    shop.ask("PATCH", f"/metrics/{metric}", json={"name": "Second name"})
    shop.score_now(after, metric)
    m = shop.of_metric(metric)
    assert (m["name"], m["passed"], m["evaluations"]) == ("Second name", 2, 2)
    stored = {tuple(v) for v in shop.in_clickhouse(metric).values()}
    assert stored == {(1,)}, f"stored under version 2: {stored}"


VALUES = (5, 5, 4, 3, 1)


def rated(shop) -> int:
    metric = shop.made("Quality", eval_type="score", pass_condition={"op": ">=", "value": 3})
    for value in VALUES:
        shop.plant(shop.conv(), metric, "pass" if value >= 3 else "fail", value)
    return metric


def pointer(metric: int) -> int:
    return one("SELECT scoring_version FROM metrics WHERE id = :m", m=metric)


def test_two_quick_edits_of_the_rule_end_at_the_second(shop):
    metric = rated(shop)
    for value in (4, 5):
        shop.ask("PATCH", f"/metrics/{metric}", json={"pass_condition": {"op": ">=", "value": value}})
    settle()
    assert pointer(metric) == 3, f"after two edits the live version is {pointer(metric)}"
    m = shop.of_metric(metric)
    assert (m["passed"], m["failed"], m["evaluations"]) == (2, 3, 5)


def test_a_late_job_of_the_first_edit_does_not_move_the_version_back(shop):
    from app.db import session_scope
    from app.services import jobs

    metric = rated(shop)
    for value in (4, 5):
        shop.ask("PATCH", f"/metrics/{metric}", json={"pass_condition": {"op": ">=", "value": value}})
    settle()
    with session_scope() as db:
        jobs.enqueue(db, "restate_metric", metric_id=metric, from_version=1, to_version=2)
    settle()
    assert pointer(metric) == 3, f"after two edits the live version is {pointer(metric)}"
    assert (shop.of_metric(metric)["passed"], shop.of_metric(metric)["failed"]) == (2, 3)


def test_a_new_prompt_right_after_a_new_rule_counts_nothing_old(shop):
    metric = rated(shop)
    shop.ask("PATCH", f"/metrics/{metric}", json={"pass_condition": {"op": ">=", "value": 4}})
    shop.ask("PATCH", f"/metrics/{metric}", json={"prompt": "Another question?\n{{transcript}}"})
    settle()
    assert pointer(metric) == 3, f"after two edits the live version is {pointer(metric)}"
    assert [m for m in shop.monitor()["metrics"] if m["metric_id"] == metric and m["evaluations"]] == []


def test_score_the_others_takes_those_without_a_new_result(shop, scripted):
    metric, calls = shop.made("Reworded"), [shop.conv() for _ in range(6)]
    for call in calls:
        shop.plant(call, metric, "fail")
    shop.ask("PATCH", f"/metrics/{metric}", json={"prompt": "Another question?\n{{transcript}}"})
    for call in calls[-2:]:  # the newest
        shop.score_now(call, metric)
    shop.ask("POST", f"/metrics/{metric}/backfill", json={"calls": 4})
    settle()
    wait_until(lambda: not shop.ask("GET", f"/metrics/{metric}/backfill")["running"], what="the re-score")
    left = [c for c, held in shop.in_clickhouse(metric).items() if 2 not in held]
    assert not left, f"{len(left)} conversations have no result of the new prompt"
    assert len(scripted.prompts) == 6


def test_at_the_switch_every_older_result_counts_once_as_the_live_version(shop):
    """The owner's decision 1: what was stored before a metric's last edit is copied to the version that is live now."""
    from app import backfill_analytics

    metric, calls = shop.made("Edited before"), [shop.conv() for _ in range(4)]
    for call, version, state in zip(calls, (1, 2, 3, 3), ("pass", "fail", "pass", "pass")):
        shop.plant(call, metric, state, version=version)
    pg("UPDATE metrics SET version = 3, scoring_version = 1 WHERE id = :m", m=metric)
    backfill_analytics.main(["--project", str(shop.project_id)])
    live = pointer(metric)
    stored = shop.in_clickhouse(metric)
    assert all(live in stored[c] for c in calls), f"results are not under the live version {live}: {stored}"
    assert [stored[c][live] for c in calls] == ["pass", "fail", "pass", "pass"]
    assert (shop.of_metric(metric)["passed"], shop.of_metric(metric)["failed"]) == (3, 1)


def test_a_rule_learned_only_from_a_deleted_conversation_is_switched_off(shop):
    call, other = shop.conv(), shop.conv()

    def note(of: int) -> int:
        return one("INSERT INTO sme_notes (project_id, call_log_id, reason, author, created_at) VALUES (:p, :c, 'synthetic', 'Expert', now()) RETURNING id", p=shop.project_id, c=of)

    def rule(*notes: int) -> int:
        return one("INSERT INTO memories (project_id, text, applies_to, note_ids, enabled, batch, created_at) VALUES (:p, 'Synthetic rule.', 'both', CAST(:n AS json), "
                   "true, 1, now()) RETURNING id", p=shop.project_id, n=str(list(notes)))

    mine, theirs = note(call), note(other)
    only, shared = rule(mine), rule(mine, theirs)
    shop.ask("DELETE", f"/calls/{call}")
    on = {i: one("SELECT enabled FROM memories WHERE id = :i", i=i) for i in (only, shared)}
    assert not on[only], "the rule is still switched on"
    assert on[shared]


def test_only_a_signed_in_admin_sets_how_long_conversations_are_kept(shop):
    path, admin = f"/projects/{shop.project_id}/retention", shop.person("admin@example.test")
    shop.ask("PATCH", path, headers=admin, json={"retention_days": 90})
    assert one("SELECT retention_days FROM projects WHERE id = :p", p=shop.project_id) == 90
    for wrong in (0, -1, 1.5, "90"):
        shop.ask("PATCH", path, headers=admin, json={"retention_days": wrong}, status=422)
    shop.ask("PATCH", path, json={"retention_days": 1}, status=403)
    shop.ask("PATCH", path, headers=shop.person("viewer@example.test", role="viewer"), json={"retention_days": 1}, status=403)
    assert one("SELECT retention_days FROM projects WHERE id = :p", p=shop.project_id) == 90
    shop.ask("PATCH", path, headers=admin, json={"retention_days": None})
    assert one("SELECT retention_days FROM projects WHERE id = :p", p=shop.project_id) is None


class Workers:
    """Real workers in processes of their own, on the databases of one test."""

    def __init__(self, stores):
        self.stores, self.running = stores, []
        self.log = open(os.path.join(stores.data_dir, "worker.log"), "ab")  # noqa: SIM115 - the children keep it
        self.key = Fernet.generate_key().decode()

    def start(self, queue: str, **over: str) -> subprocess.Popen:
        env = self.stores.env(TMPDIR=self.stores.data_dir, VAULT_KEY=self.key, **over)
        made = subprocess.Popen([sys.executable, "-m", "app.worker", "--queue", queue], cwd=BACKEND, env=env, stdout=self.log, stderr=self.log, start_new_session=True)
        self.running.append(made)
        return made

    def kill(self, process: subprocess.Popen) -> None:
        kill_group(process)
        process.wait(20)

    def finish(self, seconds: float = 90) -> None:
        """What happens within minutes of a death, now: the silence is noticed, the sweeper runs, what waits is due."""
        self.stores.sql("UPDATE procrastinate_workers SET last_heartbeat = now() - interval '1 hour'")
        for queue in ("fast", "slow"):
            self.start(queue)
        self.stores.sql("INSERT INTO procrastinate_jobs (queue_name, task_name, lock_mode, args) VALUES ('fast', 'recover_stalled', 'mutex', '{}')")

        def erased():
            self.stores.sql("UPDATE procrastinate_jobs SET scheduled_at = now() WHERE status = 'todo' AND scheduled_at > now()")
            return self.stores.one("SELECT bool_and(files_removed_at IS NOT NULL AND purged_at IS NOT NULL) FROM deleted_conversations")

        wait_until(erased, seconds, "the deletion to be finished")

    def close(self) -> None:
        for process in self.running:
            self.kill(process)
        self.log.close()


# where the process is killed: which one, and while it waits for the answer to what
KILLED = {
    "after the commit, before anything is hidden": ("server", r"DELETE FROM\s+\S*conversations"),
    "after one table is hidden": ("server", r"DELETE FROM\s+\S*conversation_steps"),
    "in the second pass": ("fast", r"DELETE FROM\s+\S*eval_scores"),
    "at the first erase": ("slow", r"APPLY DELETED MASK"),
    "between two erases": ("slow", r"ALTER TABLE\s+\S*eval_scores\S*\s+APPLY DELETED MASK"),
}


@pytest.mark.parametrize("when", KILLED)
def test_a_delete_that_is_killed_is_finished(stores, when):
    who, waits_for = KILLED[when]
    stores.migrate()
    key, phrase = stores.api_key(stores.project()), f"zebra-{secrets.token_hex(6)}"
    turns = f'[{{"role": "user", "content": "{phrase}", "start_time": 0, "end_time": 1}}]'
    gate, workers = Gate(stores.ch_url, waits_for), Workers(stores)
    gate.start()
    try:
        with stores.server(**({"CLICKHOUSE_URL": gate.url} if who == "server" else {})) as (http, server):
            http.headers["X-API-Key"] = key
            sent = http.post("/api/v1/calls/add", data={"transcript": turns, "external_id": "killed-1", "evaluate": "false"})
            assert sent.status_code == 200, sent.text
            if who == "server":
                with contextlib.suppress(Exception):
                    http.delete(f"/api/v1/calls/{sent.json()['id']}", timeout=3)
                assert gate.hit.is_set(), "the delete did not reach ClickHouse"
                server.send_signal(signal.SIGKILL)
                server.wait(20)
            else:
                assert http.delete(f"/api/v1/calls/{sent.json()['id']}").status_code == 200
        assert stores.one("SELECT count(*) FROM call_logs") == 0
        jobs = stores.one("SELECT count(*) FROM procrastinate_jobs WHERE task_name = 'purge_conversation'")
        assert jobs, "no job waits to finish the deletion"
        if who != "server":
            doomed = [workers.start(queue, CLICKHOUSE_URL=gate.url) for queue in dict.fromkeys(("fast", who))]

            def reached():
                stores.sql("UPDATE procrastinate_jobs SET scheduled_at = now() WHERE status = 'todo' AND scheduled_at > now()")
                return gate.hit.is_set()

            wait_until(reached, 60, f"the worker to be {when}")
            for process in doomed:
                workers.kill(process)
        workers.finish()
        left = [*in_postgres(phrase, stores.sql), *in_clickhouse(phrase, hidden=True, url=stores.ch_url), *in_files(phrase, stores.data_dir)]
        assert not left, left
    finally:
        gate.stop()
        workers.close()


def test_the_clock_of_these_tests_is_the_projects():
    """`local` gives moments of the project's calendar, whatever the time zone of this machine."""
    assert local(0, "00:00") <= datetime.now(timezone.utc) and (local(0) - local(1)).total_seconds() == 86400

