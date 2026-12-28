"""The RBI fair-practice checks in the library: all ten are listed, valid, and the calling-hours check reads the clock."""
import asyncio
from datetime import datetime, timedelta, timezone

from app.eval import library
from app.eval.context import build_data
from app.eval.library_rbi import RBI_METRICS
from app.eval.sandbox import run_code


def _hours(started_at, metadata=None) -> dict:
    spec = library.find("rbi_calling_hours")
    data = build_data(source="production", mode="voice", transcript=[], duration_s=60, ended_reason="", metadata=metadata, started_at=started_at)
    return asyncio.run(run_code(spec["code"], data))


def test_the_ten_checks_are_in_the_library_under_compliance():
    keys = [s["builtin_key"] for s in RBI_METRICS]
    assert len(keys) == 10 and len(set(keys)) == 10
    listed = {s["builtin_key"]: s for s in library.library()}
    for key in keys:
        spec = listed[key]
        assert library._valid(spec)
        assert spec["category"] == "Compliance & safety" and spec["name"].startswith("RBI: ")
        assert spec["eval_type"] == "binary"
        if spec["trigger"] == "custom":
            assert spec["trigger_prompt"]


def test_calling_hours_are_judged_in_india_time():
    # 05:20 UTC is 10:50 am in India: inside the window
    inside = _hours(datetime(2026, 12, 9, 5, 20, tzinfo=timezone.utc))
    assert inside["result"] is True and "10:50 am" in inside["explanation"]
    # 14:50 UTC is 8:20 pm in India: after 7 pm
    late = _hours(datetime(2026, 12, 7, 14, 50, tzinfo=timezone.utc))
    assert late["result"] is False and "8:20 pm" in late["explanation"]
    # 01:30 UTC is 7:00 am in India: before 8 am
    assert _hours(datetime(2026, 12, 7, 1, 30, tzinfo=timezone.utc))["result"] is False
    # 13:29 UTC is 6:59 pm: the last minute inside; 13:30 UTC is 7:00 pm: outside
    assert _hours(datetime(2026, 12, 7, 13, 29, tzinfo=timezone.utc))["result"] is True
    assert _hours(datetime(2026, 12, 7, 13, 30, tzinfo=timezone.utc))["result"] is False
    # a time given in another zone is read as the same moment
    ist = timezone(timedelta(hours=5, minutes=30))
    assert _hours(datetime(2026, 12, 7, 20, 20, tzinfo=ist))["result"] is False


def test_calling_hours_do_not_apply_without_a_time_or_to_inbound_calls():
    assert _hours(None)["applicable"] is False
    assert _hours(datetime(2026, 12, 7, 14, 50, tzinfo=timezone.utc), {"direction": "inbound"})["applicable"] is False
