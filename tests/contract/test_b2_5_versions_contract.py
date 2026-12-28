# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B2-5: the contract tests of bucket2-contract.md §8.8 about editing and deleting a metric (§8.2). The number in each
test's name is its number there."""
import threading

import pytest
from test_b2_1_support import ch, client  # noqa: F401
from test_b2_5_support import (
    local,
    one,
    pg,
    scripted,  # noqa: F401
    settle,
    shop,  # noqa: F401
    worker,  # noqa: F401
)

VALUES = (5, 5, 4, 4, 3, 3, 3, 2, 2, 1)  # 7 pass ">= 3", 4 pass ">= 4"
OLD_RULE, NEW_RULE = {"op": ">=", "value": 3}, {"op": ">=", "value": 4}


def judged(shop, name: str = "Quality") -> tuple[int, list[int]]:
    """A metric of 1 to 5 with a result on each of ten conversations, the best first."""
    metric = shop.made(name, eval_type="score", pass_condition=OLD_RULE)
    shop.decide(metric)
    calls = [shop.conv(local(1 + i % 4)) for i in range(len(VALUES))]
    for call, value in zip(calls, VALUES):
        shop.plant(call, metric, "pass" if value >= 3 else "fail", value)
    return metric, calls


def seen(shop, metric: int) -> tuple:
    m = shop.of_metric(metric)
    return m["scoring_version"], m["passed"], m["failed"]


def scoring_version(metric: int) -> int:
    return one("SELECT coalesce(scoring_version, version) FROM metrics WHERE id = :m", m=metric)


def versions(metric: int) -> list[tuple]:
    return [(v, s["pass_condition"], s["prompt"]) for v, s in pg("SELECT version, snapshot FROM metric_versions WHERE metric_id = :m ORDER BY version", m=metric)]


def test_04_a_new_pass_rule_judges_the_old_results_again_without_a_model(shop, scripted):
    metric, calls = judged(shop)
    assert (shop.of_metric(metric)["passed"], shop.of_metric(metric)["failed"]) == (7, 3)
    shop.ask("PATCH", f"/metrics/{metric}", json={"pass_condition": NEW_RULE})
    settle()
    m = shop.of_metric(metric)
    assert (m["passed"], m["failed"], m["pass_rate"], m["evaluations"]) == (4, 6, 0.4, 10)
    assert [shop.result(c, metric)["passed"] for c in calls] == [v >= 4 for v in VALUES]
    assert [shop.get(c)["success"] for c in calls] == [v >= 4 for v in VALUES]
    assert not scripted.prompts


def test_04_the_new_verdicts_are_copies_under_the_new_version(shop, scripted):
    metric, calls = judged(shop)
    before = versions(metric)
    shop.ask("PATCH", f"/metrics/{metric}", json={"pass_condition": NEW_RULE})
    settle()
    stored = shop.in_clickhouse(metric)
    assert all(2 in stored[c] for c in calls), f"no result under version 2: {stored}"
    for call, value in zip(calls, VALUES):
        assert stored[call] == {1: "pass" if value >= 3 else "fail", 2: "pass" if value >= 4 else "fail"}
    kept = ch(f"SELECT DISTINCT scoring_version, value, value_num, explanation FROM eval_scores FINAL WHERE metric_id = {metric} AND conversation_id = {calls[0]}")
    assert sorted((int(r["scoring_version"]), r["value"], r["value_num"], r["explanation"]) for r in kept) == [(1, "5", 5, "synthetic"), (2, "5", 5, "synthetic")]
    assert scoring_version(metric) == 2
    after = versions(metric)
    assert after[:1] == before and [v for v, _, _ in after] == [1, 2] and after[1][1] == NEW_RULE
    assert not scripted.prompts


def test_04_no_answer_mixes_the_old_and_the_new_rule(shop):
    metric, _ = judged(shop)
    answers, stop = [], threading.Event()

    def watch():
        while not stop.is_set():
            answers.append(seen(shop, metric))

    assert seen(shop, metric) == (1, 7, 3)
    watcher = threading.Thread(target=watch)
    watcher.start()
    try:
        shop.ask("PATCH", f"/metrics/{metric}", json={"pass_condition": NEW_RULE})
        settle()
    finally:
        stop.set()
        watcher.join(30)
    answers.append(seen(shop, metric))
    assert answers[-1] == (2, 4, 6)
    assert set(answers) <= {(1, 7, 3), (2, 4, 6)}, set(answers)


def test_04_errors_and_what_did_not_apply_are_copied_as_they_are(shop):
    metric, _ = judged(shop)
    broken, never = shop.conv(), shop.conv()
    shop.plant(broken, metric, "error", None)
    shop.plant(never, metric, "not_applicable", None)
    shop.ask("PATCH", f"/metrics/{metric}", json={"pass_condition": NEW_RULE})
    settle()
    stored = shop.in_clickhouse(metric)
    assert 2 in stored[broken], f"no result under version 2: {stored[broken]}"
    assert (stored[broken][2], stored[never][2]) == ("error", "not_applicable")
    assert (shop.of_metric(metric)["errors"], shop.of_metric(metric)["not_applicable"]) == (1, 1)


def reworded(shop, scripted) -> tuple[int, list[int]]:
    """Ten results of the old prompt; after the edit three of those conversations are scored again: 2 pass, 1 fails."""
    metric, calls = judged(shop)
    shop.ask("PATCH", f"/metrics/{metric}", json={"prompt": "Was it a kind answer?\n{{transcript}}"})
    for call, value in zip(calls[:3], (1, 5, 4)):
        scripted.value = value
        shop.score_now(call, metric)
    return metric, calls


def test_05_a_new_prompt_counts_only_new_results_and_says_how_many_there_are(shop, scripted):
    metric, _ = reworded(shop, scripted)
    m = shop.of_metric(metric)
    assert (m["scoring_version"], m["passed"], m["failed"], m["evaluations"]) == (2, 2, 1, 3)
    assert m["coverage"] == {"scored": 3, "eligible": 10}
    assert len(scripted.prompts) == 3


def test_05_the_old_results_stay_on_their_conversations_and_are_marked(shop, scripted):
    metric, calls = reworded(shop, scripted)
    shown = [shop.result(c, metric) for c in calls]
    assert [s["stale"] for s in shown] == [False] * 3 + [True] * 7
    assert [s["value"] for s in shown] == [1, 5, 4, *VALUES[3:]]
    assert [s["scoring_version"] for s in shown] == [2] * 3 + [1] * 7


def test_05_a_conversation_keeps_its_verdict_until_it_is_scored_again(shop, scripted):
    """The owner's decision 2: a failed conversation is not a passed one because a prompt changed."""
    metric, calls = reworded(shop, scripted)
    assert [shop.get(c)["success"] for c in calls] == [False, True, True] + [v >= 3 for v in VALUES[3:]]
    totals = shop.monitor()["totals"]
    assert (totals["passed"], totals["failed"]) == (6, 4)


@pytest.mark.parametrize("field, value", [("name", "Kindness"), ("description", "How kind the answer was.")])
def test_05_a_new_name_or_description_changes_no_number(shop, field, value):
    metric, _ = judged(shop)
    shop.ask("PATCH", f"/metrics/{metric}", json={field: value})
    settle()
    m = shop.of_metric(metric)
    assert (m["passed"], m["failed"], m["evaluations"]) == (7, 3, 10)
    assert len(versions(metric)) == 2


def test_18_a_deleted_metric_keeps_its_versions_and_gives_up_its_name(shop):
    metric, calls = judged(shop)
    slug = one("SELECT slug FROM metrics WHERE id = :m", m=metric)
    shop.ask("PATCH", f"/metrics/{metric}", json={"description": "Changed once."})
    shop.ask("DELETE", f"/metrics/{metric}")
    settle()
    assert [v for v, _, _ in versions(metric)] == [1, 2], "its versions are gone"
    [(archived, enabled, now_called)] = pg("SELECT archived_at IS NOT NULL, enabled, slug FROM metrics WHERE id = :m", m=metric)
    assert (archived, enabled, now_called) == (True, False, f"{slug}~{metric}")
    again = shop.ask("POST", "/metrics", json={"name": "Quality", "type": "llm_judge", "eval_type": "binary", "prompt": "Again?\n{{transcript}}", "category": "Contract"})
    assert (again["slug"], again["name"]) == (slug, "Quality") and again["id"] != metric
    assert [m["id"] for m in shop.ask("GET", "/metrics")] == [again["id"]]
    assert metric not in [m["metric_id"] for m in shop.monitor()["metrics"]]
    [left] = [s for s in shop.get(calls[0])["scores"] if s["metric_name"] == "Quality"]
    assert (left["counts"], left["not_counted"]) == (False, "metric deleted: not counted")


def test_18_a_deleted_metric_no_longer_decides_a_conversation(shop):
    metric, calls = judged(shop)
    assert shop.get(calls[-1])["success"] is False
    shop.ask("DELETE", f"/metrics/{metric}")
    settle()
    assert shop.get(calls[-1])["success"] is None
    totals = shop.monitor()["totals"]
    assert (totals["calls"], totals["scored"]) == (10, 0)
