# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B2-5: number 1 of bucket2-contract.md §8.8. The pages say about one filled project what they said before the switch.

b2_5_golden.json was recorded from main at f9d4e58, where every page reads Postgres. Never record it from code that reads
ClickHouse: it would agree with itself. After a change of the project itself (test_b2_5_golden_support.CASES), record it on a
checkout of f9d4e58:

    B2_5_RECORD=1 uv run pytest tests/contract/test_b2_5_golden_contract.py -k test_01"""
import copy
import os

import pytest
from test_b2_1_support import client  # noqa: F401
from test_b2_5_golden_support import GOLDEN, differences, dumped, fields_of, fill, flat, golden, record
from test_b2_5_support import scripted, today, worker  # noqa: F401


def test_01_every_page_gives_the_recorded_numbers_and_words(client, scripted):
    day = today()
    found = record(fill(client, scripted))
    if today() != day:
        pytest.skip("midnight passed while the project was filled")
    if os.environ.get("B2_5_RECORD"):
        GOLDEN.write_text(dumped(found), encoding="utf-8")
    recorded = golden()
    # One thing B3-4 must answer differently (bucket3-contract.md §9.4: a quote is shown as proof only where it was said).
    # The recording's judge cited "synthetic order", which no conversation of this project holds; today's cites what was said.
    for fields in recorded.values():
        fields.update({path: "synthetic case" for path, value in fields.items() if path.endswith(".evidence[0].quote") and value == "synthetic order"})
    wrong = differences(recorded, fields_of(found))
    assert not wrong, f"{len(wrong)} fields differ from the recording:\n" + "\n".join(wrong[:80])


def test_01_the_recording_holds_the_cases_it_is_there_for():
    """A recording in which a trap changes no number would prove nothing."""
    recorded = golden()
    monitor = recorded["monitor"]

    def metric(name: str) -> dict:
        head = f"metrics[{name}]."
        return {k.removeprefix(head): v for k, v in monitor.items() if k.startswith(head)}

    assert metric("Problem solved")["avg_value"] is None and metric("Quality")["avg_value"] is not None  # yes/no results have no average
    assert "metrics[Retired].passed" not in monitor  # switched off
    assert metric("Polite")["evaluations"] < metric("Problem solved")["evaluations"]  # switched off for one agent
    assert metric("Ravi only")["failed"] == 1
    assert monitor["expert_failed"] == 1 and monitor["totals.incomplete"] == 2 and monitor["previous.calls"] == 3
    assert monitor["by_agent[(no agent)].calls"] == 4  # two of them belonged to the deleted agent
    keys = monitor["breakdowns[]"].split(" | ")
    assert {"tier", "vip", "Intent"} <= set(keys) and "attempt" not in keys
    assert recorded["conversation g08"]["transcript[]"].count("|") == 3 and recorded["calls"]["items[g08].turns"] == 4
    assert recorded["conversation g09"]["call_started_at"] == "4 days ago 21:00:00"
    assert recorded["conversation g07"]["scores[Solved].passed"] is True
    trace = recorded["a customer's trace"]
    assert trace["spans[0000000000000003].status_message"] == "synthetic timeout" and trace["spans[0000000000000002].total_tokens"] == 18
    assert recorded["conversation g05"]["success"] is False


def test_01_the_recording_is_small_and_has_no_order_by_chance():
    assert GOLDEN.stat().st_size < 120_000
    recorded = golden()
    for request in ("monitor", "monitor of Asha", "monitor of Ravi"):
        said = recorded[request]
        names = said["metrics[]"].split(" | ")
        place = [(said[f"metrics[{n}].not_measured"], said[f"metrics[{n}].pass_rate"], said[f"metrics[{n}].evaluations"]) for n in names]
        assert len(set(place)) == len(place), f"{request}: metrics that tie, so their order means nothing: {list(zip(names, place))}"


CHANGES = {
    "a number": lambda g: g["monitor"].__setitem__("totals.calls", g["monitor"]["totals.calls"] + 1),
    "1 for yes": lambda g: g["conversation g07"].__setitem__("scores[Solved].value", 1),
    "a field that is gone": lambda g: g["calls"].pop("items[g08].turns"),
    "an entry too many": lambda g: g["calls"].__setitem__("items[]", g["calls"]["items[]"] + " | g99"),
    "words": lambda g: g["conversation g08"].__setitem__("transcript[0].content", "Something else."),
}


@pytest.mark.parametrize("change", CHANGES)
def test_01_the_comparison_sees(change):
    recorded = golden()
    other = copy.deepcopy(recorded)
    CHANGES[change](other)
    assert len(differences(recorded, other)) == 1


def test_01_a_new_field_is_no_difference():
    recorded = golden()
    assert not differences(recorded, {**recorded, "monitor": {**recorded["monitor"], "backfill_pending": 0, "metrics[Quality].coverage.scored": 3}})


GONE = object()
LOST = {"gone": GONE, "null": None, "text": "lost", "empty text": "", "no": False, "nought": 0, "an empty list": [], "a list": ["a"],
        "a list of entries": [{"name": "a"}]}


def with_details(recorded: dict, value: object) -> dict:
    """The recording, with a result's `details`, recorded as {}, answered as `value`."""
    fields = dict(recorded["conversation g07"])
    assert fields.pop("scores[Never].details") == {}
    return {**recorded, "conversation g07": {**fields, **({} if value is GONE else flat(value, "scores[Never].details"))}}


def test_01_an_empty_object_that_gained_fields_is_no_difference():
    recorded = golden()
    assert not differences(recorded, with_details(recorded, {"context": "call_time", "context_sha256": "0" * 64}))


@pytest.mark.parametrize("value", LOST.values(), ids=LOST)
def test_01_an_empty_object_that_is_no_longer_an_object_is_seen(value):
    recorded = golden()
    [found] = differences(recorded, with_details(recorded, value))
    assert "scores[Never].details" in found, found


def test_01_a_value_lost_from_an_object_that_gained_another_is_seen():
    recorded = golden()
    fields = dict(recorded["monitor"])
    del fields["totals.incomplete"]
    [found] = differences(recorded, {**recorded, "monitor": {**fields, "totals.newly_counted": 1}})
    assert "totals.incomplete is missing" in found, found
