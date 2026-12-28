# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B2-4 PR 4a: the `hyprel_ingest` SDK (BUCKET2-CONTRACT.md §7.2, §7.3 and discovery of §7.1)."""
from abc import ABC
from datetime import datetime, timedelta, timezone

import hyprel_ingest as sdk
import pytest
from test_b2_4a_support import listing

PUBLIC = ("Conversation", "Turn", "ToolCall", "ToolResult", "InternalNote", "Retrieval", "Span", "Step", "PullConnector", "Cursor",
          "OtlpTraces", "PairColumns", "parse_timestamp", "group_rows", "window_params", "turns_from_pairs", "validate", "discover")
START = datetime(2026, 3, 2, 9, 0, tzinfo=timezone.utc)
CUT = datetime(2026, 3, 2, 10, 40, tzinfo=timezone.utc)
LAST = datetime(2026, 3, 2, 8, 40, tzinfo=timezone.utc)
SECRET = "SYNTHETIC-SECRET-VALUE-93"


@pytest.mark.parametrize("name", PUBLIC)
def test_public_name_is_importable(name):
    assert hasattr(sdk, name), f"hyprel_ingest.{name} is missing"


def test_step_types_are_the_platform_types():
    from app.evalcore import schema

    for name in ("Conversation", "Turn", "ToolCall", "ToolResult", "InternalNote", "Retrieval", "Span"):
        assert getattr(sdk, name) is getattr(schema, name)


def test_pull_connector_is_an_abstract_generic():
    assert issubclass(sdk.PullConnector, ABC)
    assert {"fetch", "build"} <= set(sdk.PullConnector.__abstractmethods__)
    sdk.PullConnector[sdk.PairColumns]  # Generic[C]
    with pytest.raises(TypeError):
        sdk.PullConnector()


def test_cursor_wants_an_aware_time_and_pair_columns_have_defaults():
    with pytest.raises(ValueError):
        sdk.Cursor(last_cutoff=datetime(2026, 3, 2, 8, 40))
    cols = sdk.PairColumns()
    assert (cols.time, cols.user, cols.bot) == ("event_time", "user_message", "bot_response")
    assert sdk.OtlpTraces(payload={"resourceSpans": []}).payload == {"resourceSpans": []}


def pairs(*rows, **kwargs):
    made = [{"event_time": START + timedelta(seconds=10 * i), "user_message": u, "bot_response": b} for i, (u, b) in enumerate(rows)]
    return [(t.role, t.content) for t in sdk.turns_from_pairs(made, started_at=START, **kwargs)]


@pytest.mark.parametrize("rows, expected", [
    ([("hi", "hello")], [("user", "hi"), ("assistant", "hello")]),
    ([("hi", "A\n\nB")], [("user", "hi"), ("assistant", "A"), ("assistant", "B")]),
    ([("first", ""), ("second", "reply")], [("user", "first"), ("user", "second"), ("assistant", "reply")]),
    ([("(bot-initiated)", "Welcome")], [("assistant", "Welcome")]),
    ([("  (Bot-Initiated)  ", "Welcome")], [("assistant", "Welcome")]),
    ([("hi", "A\n\n(live agent) B\n\nC")], [("user", "hi"), ("assistant", "A"), ("human_agent", "B"), ("human_agent", "C")]),
    ([("hi", "(LIVE Agent) B")], [("user", "hi"), ("human_agent", "B")]),
    ([("hi", "A\n\n   (live agent) B")], [("user", "hi"), ("assistant", "A"), ("human_agent", "B")]),
    ([("(live agent)", "one\n\ntwo")], [("human_agent", "one"), ("human_agent", "two")]),
    ([(" (Live Agent) ", "one")], [("human_agent", "one")]),
    ([("hi", "A\n\n\n\nB\n\n")], [("user", "hi"), ("assistant", "A"), ("assistant", "B")]),
    ([("hi", "A\n\n(live agent)\n\nC")], [("user", "hi"), ("assistant", "A"), ("human_agent", "C")]),
    ([("hi", "(live agent) B"), ("ok", "back to the bot")],
     [("user", "hi"), ("human_agent", "B"), ("user", "ok"), ("assistant", "back to the bot")]),
    ([("please (live agent) now", "a (live agent) mention")], [("user", "please (live agent) now"), ("assistant", "a (live agent) mention")]),
], ids=["normal", "buffered", "flushed", "bot-initiated", "bot-initiated-case", "handoff-mid-reply", "marker-case", "marker-spaces",
        "live-agent-user", "live-agent-user-case", "empty-parts", "marker-only-part", "marker-ends-with-its-row", "marker-inside-text"])
def test_turns_from_pairs_row_kinds(rows, expected):
    assert pairs(*rows) == expected


def test_turns_from_pairs_takes_custom_columns_and_markers():
    rows = [{"at": START, "q": "<open>", "a": "Welcome\n\n<human> Done"}]
    made = sdk.turns_from_pairs(rows, started_at=START, columns=sdk.PairColumns(time="at", user="q", bot="a"),
                                bot_initiated="<open>", live_agent="<human>")
    assert [(t.role, t.content) for t in made] == [("assistant", "Welcome"), ("human_agent", "Done")]


def test_every_turn_starts_at_its_row_relative_to_started_at():
    rows = [{"event_time": START + timedelta(seconds=5), "user_message": "a", "bot_response": "b\n\nc"},
            {"event_time": START + timedelta(seconds=65, milliseconds=500), "user_message": "d", "bot_response": ""}]
    assert [t.start_ms for t in sdk.turns_from_pairs(rows, started_at=START)] == [5000, 5000, 5000, 65500]


def test_group_rows_groups_contiguous_keys():
    rows = [{"k": "a", "n": 1}, {"k": "a", "n": 2}, {"k": "b", "n": 3}]
    assert [(k, [r["n"] for r in g]) for k, g in sdk.group_rows(iter(rows), "k")] == [("a", [1, 2]), ("b", [3])]
    assert list(sdk.group_rows([], "k")) == []


def test_group_rows_refuses_a_key_that_comes_back():
    with pytest.raises(ValueError):
        list(sdk.group_rows([{"k": "a"}, {"k": "b"}, {"k": "a"}], "k"))


@pytest.mark.parametrize("value, tz, expected", [
    ("2026-03-02T09:00:00Z", "UTC", START),
    ("2026-03-02T14:30:00+05:30", "UTC", START),
    ("2026-03-02T14:30:00", "Asia/Kolkata", START),
    ("2026-03-02 09:00:00", "UTC", START),
    (datetime(2026, 3, 2, 14, 30), "Asia/Kolkata", START),
    (datetime(2026, 3, 2, 9, 0), "UTC", START),
    (START, "Asia/Kolkata", START),
    ("2026-03-02T09:00:00Z", "Asia/Kolkata", START),
    (int(START.timestamp()), "Asia/Kolkata", START),
    (START.timestamp() + 0.5, "UTC", START + timedelta(milliseconds=500)),
])
def test_parse_timestamp_gives_aware_utc(value, tz, expected):
    made = sdk.parse_timestamp(value, tz=tz)
    assert made == expected and made.utcoffset() == timedelta(0)


def test_window_params():
    assert sdk.window_params(sdk.Cursor(last_cutoff=LAST), CUT) == {"last_cutoff": LAST, "cutoff": CUT}


def good(**fields):
    base = {"source_type": "probe", "external_id": "c-1", "started_at": START, "ended_at": START + timedelta(minutes=1),
            "steps": [sdk.Turn(idx=1, role="user", content="hello", start_ms=0)]}
    return sdk.Conversation(**{**base, **fields})


def check(conv, windowed: bool = True):
    return sdk.validate(conv, sdk.Cursor(last_cutoff=LAST) if windowed else None, CUT if windowed else None)


def test_a_good_conversation_passes():
    assert check(good()) == []
    assert check(good(), windowed=False) == []


def bad_turn(**fields):
    return sdk.Turn.model_construct(**{"idx": 1, "kind": "turn", "role": "user", "content": "hello", "start_ms": 0.0, **fields})


@pytest.mark.parametrize("change, code, path", [
    ({"steps": []}, "invalid_conversation", "steps"),
    ({"steps": [bad_turn(content="")]}, "invalid_conversation", "content"),
    ({"steps": [bad_turn(start_ms=-1.0)]}, "invalid_conversation", "start_ms"),
    ({"started_at": datetime(2026, 3, 2, 9, 0)}, "invalid_conversation", "started_at"),
    ({"ended_at": datetime(2026, 3, 2, 9, 1)}, "invalid_conversation", "ended_at"),
    ({"ended_at": START - timedelta(seconds=1)}, "invalid_conversation", "ended_at"),
    ({"steps": [bad_turn(content=123)]}, "invalid_conversation", "content"),
    ({"steps": [bad_turn(role=SECRET)]}, "unknown_role", "role"),
    ({"external_id": ""}, "missing_external_id", "external_id"),
    ({"ended_at": None}, "outside_window", "ended_at"),
], ids=["no-turn", "empty-text", "negative-start", "naive-start", "naive-end", "ends-before-start", "wrong-type", "unknown-role",
        "no-external-id", "no-ended-at"])
def test_validate_rejects(change, code, path):
    found = check(good().model_copy(update=change))
    assert code in {r.reason_code for r in found}, found
    assert any(path in r.detail for r in found if r.reason_code == code), found


def test_validate_rejects_an_unknown_field():
    class Extra(sdk.Conversation):
        surprise: str = "x"

    made = Extra(**good().model_dump())
    assert [r.reason_code for r in check(made)] == ["invalid_conversation"]


def test_validate_without_a_window_still_wants_ended_at():
    found = check(good(ended_at=None), windowed=False)
    assert [r.reason_code for r in found] == ["outside_window"]


@pytest.mark.parametrize("ended, taken", [
    (LAST, False), (LAST + timedelta(seconds=1), True), (CUT, True), (CUT + timedelta(seconds=1), False),
], ids=["at-last-cutoff", "just-after", "at-cutoff", "just-past-cutoff"])
def test_validate_window_is_half_open(ended, taken):
    found = check(good(started_at=LAST - timedelta(minutes=5), ended_at=ended))
    assert [r.reason_code for r in found] == ([] if taken else ["outside_window"])


def test_validate_rejects_over_five_megabytes():
    big = good(steps=[sdk.Turn(idx=1, role="user", content="x" * (5 * 1024 * 1024 + 1000))])
    assert [r.reason_code for r in check(big)] == ["too_large"]


def test_detail_never_holds_a_value():
    broken = [
        good().model_copy(update={"steps": [bad_turn(role=SECRET)]}),
        good().model_copy(update={"steps": [bad_turn(content=SECRET, start_ms=-1.0)]}),
        good().model_copy(update={"external_id": SECRET * 20}),
        good().model_copy(update={"steps": [bad_turn(content={"text": SECRET})]}),
    ]
    for conv in broken:
        found = check(conv)
        assert found
        for r in found:
            assert SECRET not in r.detail and SECRET.lower() not in r.detail.lower(), r.detail


def connector_file(name: str, cls: str = "Made") -> str:
    return f'''
from hyprel_ingest import PullConnector
from pydantic import BaseModel, ConfigDict


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")


class {cls}(PullConnector[Config]):
    name = "{name}"
    Config = Config
    sample_rows = [{{}}]

    def fetch(self, config, secrets, cursor, cutoff):
        yield from self.build([], config)

    def build(self, rows, config):
        yield from ()
'''


def test_discover_lists_bad_files_and_keeps_the_good_ones(tmp_path):
    files = {
        "a_broken.py": "def (:\n",
        "b_bad_name.py": connector_file("Bad-Name"),
        "c_dup.py": connector_file("twice"),
        "d_dup.py": connector_file("twice"),
        "e_reserved.py": connector_file("vapi"),
        "f_long.py": connector_file("x" * 31),
        "g_good.py": connector_file("good_one"),
        "h_good.py": connector_file("good_two"),
        "_private.py": "def (:\n",
        "notes.txt": "not a connector",
    }
    for file, body in files.items():
        (tmp_path / file).write_text(body)
    found = listing(sdk.discover(tmp_path))
    assert "_private.py" not in found and "notes.txt" not in found
    assert not found["g_good.py"]["error"] and found["g_good.py"]["name"] == "good_one"
    assert not found["h_good.py"]["error"] and found["h_good.py"]["name"] == "good_two"
    for file in ("a_broken.py", "b_bad_name.py", "e_reserved.py", "f_long.py"):
        assert found[file]["error"], file
    twice = [v for f, v in found.items() if f in ("c_dup.py", "d_dup.py")]
    assert twice and all(v["error"] for v in twice), found


def test_discover_an_empty_folder(tmp_path):
    assert listing(sdk.discover(tmp_path)) == {}
