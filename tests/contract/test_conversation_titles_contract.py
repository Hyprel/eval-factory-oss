# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Track 3a contract (research/ui-audit/build/tracks/3-conversations.md, section 3a), black box over HTTP:

- every item of GET /calls, and GET /calls/{id}, carries `title` and `title_source` ("summary" | "intent" |
  "first_message" | "time"); the rule is: first of metadata.summary, metadata.intent, the caller's first turn that is
  not blank, else "Conversation at YYYY-MM-DD HH:MM" in the project's time zone; whitespace collapsed; more than 80
  characters is cut at a word and ends with "…"; non-text values count as blank; no model call, nothing stored; a
  masked transcript gives a masked title.
- GET /calls?environment=test lists everything that is not production by simulation.production() (uat and simulation
  here; unset and "unknown" are production); the existing environment values keep their meaning.

Assumptions where the contract is silent: the first turn is the first turn whose role is "caller"; a title keeps its
80 characters before the "…" (so at most 81 characters), and a text of exactly 80 is not cut. All data is synthetic."""
import json
import re
import secrets
from datetime import datetime, timezone

import pytest
from app.config import settings
from app.db import session_scope
from app.main import app
from app.models import CallLog
from app.providers import llm
from app.services import scoring
from both_stores import copy_to_clickhouse
from conftest import sign_in
from fastapi.testclient import TestClient
from sqlalchemy import select

SOURCES = {"summary", "intent", "first_message", "time"}
AGENT = {"role": "agent", "content": "Thank you for calling, how can I help?"}


def caller(text):
    return {"role": "caller", "content": text}


@pytest.fixture()
def client(monkeypatch):
    async def score(call_id):
        return None

    monkeypatch.setattr(scoring, "_score_and_alert", score)
    with TestClient(app) as c:
        sign_in(c, f"Titles {secrets.token_hex(3)}")
        c.pid = c.get("/api/v1/auth/me").json()["project"]["id"]
        yield c


def make(client, turns=None, metadata=None, *, environment=None, started=None, created=None, ext=None, **extra) -> int:
    """One stored conversation, written the way intake leaves it. Returns its id."""
    with session_scope() as db:
        call = CallLog(project_id=client.pid, source="api", external_id=ext or f"t-{secrets.token_hex(5)}", status="completed",
                       transcript=[AGENT, caller("hello")] if turns is None else turns, call_metadata=metadata or {},
                       environment=environment, call_started_at=started, **extra)
        if created is not None:
            call.created_at = created
        db.add(call)
        db.flush()
        return call.id


def detail(client, cid) -> dict:
    r = client.get(f"/api/v1/calls/{cid}")
    assert r.status_code == 200, r.text
    return r.json()


def item(client, cid, **params) -> dict:
    r = client.get("/api/v1/calls", params={"limit": 500, **params})
    assert r.status_code == 200, r.text
    rows = [c for c in r.json() if c["id"] == cid]
    assert len(rows) == 1, f"call {cid} is not in the list"
    return rows[0]


def titled(client, cid) -> tuple[str, str]:
    """The title and its source, after checking that the list and the call page agree."""
    d, i = detail(client, cid), item(client, cid)
    assert (d["title"], d["title_source"]) == (i["title"], i["title_source"])
    assert isinstance(d["title"], str) and d["title"].strip()
    assert d["title_source"] in SOURCES
    return d["title"], d["title_source"]


def words(n: int, size: int = 6) -> str:
    """n words of `size` letters, each different from the next."""
    return " ".join(("abcdefghij"[i % 10] * (size - 1)) + str(i % 10) for i in range(n))


# the four sources, in order


def test_every_list_item_and_the_call_page_carry_a_title_and_its_source(client):
    cid = make(client)
    assert {"title", "title_source"} <= set(item(client, cid))
    assert {"title", "title_source"} <= set(detail(client, cid))
    paged = client.get("/api/v1/calls", params={"paged": "true"}).json()
    assert paged["items"] and all(isinstance(c["title"], str) and c["title_source"] in SOURCES for c in paged["items"])


def test_the_summary_wins_over_the_intent_and_the_first_message(client):
    cid = make(client, [AGENT, caller("Where is my parcel?")], {"summary": "Customer asked about a late parcel", "intent": "track_order"})
    assert titled(client, cid) == ("Customer asked about a late parcel", "summary")


def test_the_intent_is_used_when_there_is_no_summary(client):
    cid = make(client, [AGENT, caller("Where is my parcel?")], {"intent": "Track an order"})
    assert titled(client, cid) == ("Track an order", "intent")


def test_the_first_caller_turn_is_used_when_there_is_no_summary_or_intent(client):
    cid = make(client, [AGENT, caller("Where is my parcel?"), AGENT, caller("It was due on Monday.")])
    assert titled(client, cid) == ("Where is my parcel?", "first_message")


def test_the_first_message_is_the_callers_not_the_agents_or_a_tools(client):
    turns = [{"role": "system", "content": "You are a helpful agent."}, {"role": "agent", "content": "Hello!"},
             {"role": "human_agent", "content": "A person here."}, caller("My card was declined.")]
    assert titled(client, make(client, turns)) == ("My card was declined.", "first_message")


@pytest.mark.parametrize("turns", [[], [AGENT], [{"role": "agent", "content": "Hello"}, {"role": "agent", "content": "Anyone there?"}],
                                   [AGENT, caller("   \n\t ")]])
def test_a_conversation_with_no_text_from_the_caller_is_titled_by_its_time(client, turns):
    started = datetime(2026, 3, 4, 9, 30, tzinfo=timezone.utc)
    cid = make(client, turns, started=started)
    title, source = titled(client, cid)
    assert source == "time"
    assert re.fullmatch(r"Conversation at \d{4}-\d{2}-\d{2} \d{2}:\d{2}", title), title


@pytest.mark.parametrize("blank", ["", "   ", "\n\t  \n", None, 0, 42, 3.5, True, False, ["a summary"], {"text": "a summary"}])
def test_a_blank_or_non_text_summary_falls_through_to_the_intent(client, blank):
    cid = make(client, metadata={"summary": blank, "intent": "Cancel plan"})
    assert titled(client, cid) == ("Cancel plan", "intent")


@pytest.mark.parametrize("blank", ["", "  ", None, 7, True, ["x"], {"a": 1}])
def test_a_blank_or_non_text_intent_falls_through_to_the_first_message(client, blank):
    cid = make(client, [AGENT, caller("Change my address")], {"summary": blank, "intent": blank})
    assert titled(client, cid) == ("Change my address", "first_message")


INVISIBLE = ["\u200b", "\u200b\u200b\u200b", " \u200b \n\u200b "]


@pytest.mark.parametrize("blank", INVISIBLE)
def test_a_summary_of_only_invisible_characters_is_blank(client, blank):
    cid = make(client, [AGENT, caller("Change my address")], {"summary": blank, "intent": "Cancel plan"})
    assert titled(client, cid) == ("Cancel plan", "intent")


@pytest.mark.parametrize("blank", INVISIBLE)
def test_an_intent_of_only_invisible_characters_is_blank(client, blank):
    cid = make(client, [AGENT, caller("Change my address")], {"summary": blank, "intent": blank})
    assert titled(client, cid) == ("Change my address", "first_message")


@pytest.mark.parametrize("blank", INVISIBLE)
def test_a_first_message_of_only_invisible_characters_falls_back_to_the_time(client, blank):
    set_zone(client, "Asia/Kolkata")
    cid = make(client, [AGENT, caller(blank)], {"summary": blank}, started=datetime(2026, 3, 4, 21, 15, tzinfo=timezone.utc))
    assert titled(client, cid) == ("Conversation at 2026-03-05 02:45", "time")


def test_a_non_text_summary_and_intent_with_no_caller_text_fall_through_to_the_time(client):
    cid = make(client, [AGENT], {"summary": {"a": 1}, "intent": 12}, started=datetime(2026, 3, 4, 9, 30, tzinfo=timezone.utc))
    assert titled(client, cid)[1] == "time"


def test_a_summary_that_is_a_digit_string_is_text(client):
    assert titled(client, make(client, metadata={"summary": "12345"})) == ("12345", "summary")


# whitespace and length


def test_whitespace_is_collapsed(client):
    cid = make(client, metadata={"summary": "  Wants   a refund\n for\tthe  order \r\n"})
    assert titled(client, cid) == ("Wants a refund for the order", "summary")
    cid = make(client, [AGENT, caller("  hello\n\n   there   friend ")])
    assert titled(client, cid) == ("hello there friend", "first_message")


def test_a_title_of_exactly_80_characters_is_kept_whole(client):
    text = (words(20, 3))[:80].rstrip()
    text = text + "x" * (80 - len(text))
    assert len(text) == 80
    assert titled(client, make(client, metadata={"summary": text})) == (text, "summary")


@pytest.mark.parametrize("where", ["summary", "intent", "first_message"])
def test_a_longer_title_is_cut_at_a_word_and_ends_with_an_ellipsis(client, where):
    text = words(40)  # 7 characters a word with the space: far over 80
    assert len(text) > 80
    if where == "first_message":
        cid = make(client, [AGENT, caller("  " + text.replace(" ", "  ") + "  ")])
    else:
        cid = make(client, metadata={where: text})
    title, source = titled(client, cid)
    assert source == where
    assert title.endswith("…") and not title.endswith(" …")
    cut = title[:-1]
    assert 0 < len(cut) <= 80, len(cut)
    assert text.startswith(cut), (cut, text)
    assert text[len(cut)] == " ", "the cut is inside a word"  # cut at a word: what follows it is a space
    assert len(cut) > 80 - 8, "cut earlier than the last whole word that fits"


def test_a_text_of_81_characters_is_cut(client):
    text = "word " * 16 + "x"  # 81 characters, the last word is one letter
    assert len(text) == 81
    title, _ = titled(client, make(client, metadata={"summary": text}))
    assert title.endswith("…") and len(title) <= 81 and text.startswith(title[:-1])


def test_a_cut_title_is_cut_after_whitespace_is_collapsed(client):
    text = "alpha" + " " * 30 + "beta" + "\n" * 30 + "gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau"
    assert len(" ".join(text.split())) > 80, "the sample must be longer than 80 characters once collapsed"
    title, _ = titled(client, make(client, metadata={"intent": text}))
    assert "  " not in title and "\n" not in title
    assert title.startswith("alpha beta gamma delta")
    assert title.endswith("…")


# the time fallback, in the project's time zone


def set_zone(client, name):
    r = client.patch("/api/v1/settings", json={"timezone": name})
    assert r.status_code == 200, r.text


@pytest.mark.parametrize("zone,expected", [("UTC", "2026-03-04 21:15"), ("Asia/Kolkata", "2026-03-05 02:45"),
                                           ("America/Los_Angeles", "2026-03-04 13:15")])
def test_the_time_title_is_the_start_time_in_the_projects_time_zone(client, zone, expected):
    set_zone(client, zone)
    cid = make(client, [AGENT], started=datetime(2026, 3, 4, 21, 15, 42, tzinfo=timezone.utc))
    assert titled(client, cid) == (f"Conversation at {expected}", "time")


def test_the_time_title_falls_back_to_when_it_was_stored_when_there_is_no_start_time(client):
    set_zone(client, "Asia/Kolkata")
    cid = make(client, [AGENT], started=None, created=datetime(2026, 7, 1, 20, 0, tzinfo=timezone.utc))
    assert titled(client, cid) == ("Conversation at 2026-07-02 01:30", "time")


def test_a_change_of_time_zone_changes_the_title_with_nothing_stored(client):
    cid = make(client, [AGENT], started=datetime(2026, 3, 4, 21, 15, tzinfo=timezone.utc))
    set_zone(client, "Asia/Kolkata")
    assert titled(client, cid)[0] == "Conversation at 2026-03-05 02:45"
    set_zone(client, "America/Los_Angeles")
    assert titled(client, cid)[0] == "Conversation at 2026-03-04 13:15"


# derived on read: no model, nothing stored


def test_no_model_is_called_and_nothing_is_stored(client, monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a model was called to make a title")

    # assert_route_allowed is the first thing every model call does, so it also catches a function another module imported by name
    for name in ("chat", "chat_turn", "chat_json", "chat_json_with_schema", "assert_route_allowed", "_client", "http"):
        monkeypatch.setattr(llm, name, refuse)
    metadata = {"summary": "  Spaced   summary ", "keep": "me"}
    cid = make(client, [AGENT, caller("hello there")], dict(metadata))
    for _ in range(2):
        assert titled(client, cid) == ("Spaced summary", "summary")
    with session_scope() as db:
        call = db.get(CallLog, cid)
        assert call.call_metadata == metadata  # metadata untouched: no title written back
        assert call.transcript == [AGENT, caller("hello there")]
    body = detail(client, cid)
    assert body["metadata"] == metadata  # and the title is not added to it on the way out


def test_the_title_follows_a_changed_summary_at_once(client):
    cid = make(client, metadata={"summary": "First"})
    assert titled(client, cid)[0] == "First"
    with session_scope() as db:
        db.get(CallLog, cid).call_metadata = {"summary": "Second"}
    assert titled(client, cid)[0] == "Second"


# a masked transcript gives a masked title


@pytest.fixture()
def masked_client(monkeypatch):
    monkeypatch.setattr(settings, "pii_masking", True)
    monkeypatch.setattr(settings, "piimask_tag_key", "pii-test-key")
    monkeypatch.setattr(settings, "piimask_config", "")

    async def score(call_id):
        return None

    monkeypatch.setattr(scoring, "_score_and_alert", score)
    with TestClient(app) as c:
        sign_in(c, f"Masked titles {secrets.token_hex(3)}")
        yield c


def test_a_masked_transcript_gives_a_masked_title(masked_client):
    email = "qa.person@example.test"
    turns = [{"role": "agent", "content": "How can I help?"}, {"role": "caller", "content": f"Please email me at {email} about my refund"}]
    r = masked_client.post("/api/v1/calls/add", data={"external_id": f"mask-{secrets.token_hex(4)}", "transcript": json.dumps(turns), "evaluate": "false"})
    assert r.status_code == 200, r.text
    cid = r.json()["id"]
    d = detail(masked_client, cid)
    assert email not in json.dumps(d["transcript"]), "masking is off: this test proves nothing"
    assert d["title_source"] == "first_message"
    assert email not in d["title"], d["title"]
    assert "refund" in d["title"]
    listed = next(c for c in masked_client.get("/api/v1/calls").json() if c["id"] == cid)
    assert email not in json.dumps(listed)
    assert listed["title"] == d["title"]


# environment=test


ENVIRONMENTS = {"none": None, "production": "production", "unknown": "unknown", "uat": "uat", "simulation": "simulation"}


@pytest.fixture()
def per_environment(client):
    tag = secrets.token_hex(3)
    ids = {name: make(client, ext=f"env-{name}-{tag}", environment=value) for name, value in ENVIRONMENTS.items()}
    return client, ids


def listed(client, **params) -> set[int]:
    r = client.get("/api/v1/calls", params={"limit": 500, **params})
    assert r.status_code == 200, r.text
    return {c["id"] for c in r.json()}


def test_environment_test_lists_what_is_not_production(per_environment):
    client, ids = per_environment
    assert listed(client, environment="test") == {ids["uat"], ids["simulation"]}


def test_environment_production_keeps_its_meaning(per_environment):
    client, ids = per_environment
    assert listed(client, environment="production") == {ids["none"], ids["production"], ids["unknown"]}


@pytest.mark.parametrize("name", ["uat", "simulation"])
def test_environment_uat_and_simulation_keep_their_meaning(per_environment, name):
    client, ids = per_environment
    assert listed(client, environment=name) == {ids[name]}


def test_no_environment_lists_every_call(per_environment):
    client, ids = per_environment
    assert listed(client) == set(ids.values())
    assert listed(client, environment="") == set(ids.values())


def test_test_and_production_never_overlap_and_together_are_everything(per_environment):
    client, _ = per_environment
    test, production = listed(client, environment="test"), listed(client, environment="production")
    assert not test & production
    assert test | production == listed(client)


def test_environment_test_counts_in_a_paged_list(per_environment):
    client, ids = per_environment
    page = client.get("/api/v1/calls", params={"environment": "test", "paged": "true", "limit": 1}).json()
    assert page["total"] == 2 and len(page["items"]) == 1
    assert page["items"][0]["id"] in {ids["uat"], ids["simulation"]}


def test_environment_test_combines_with_the_other_filters(client):
    tag = secrets.token_hex(3)
    wanted = make(client, [AGENT, caller(f"refund {tag}")], environment="uat")
    make(client, [AGENT, caller(f"other {tag}")], environment="uat")
    make(client, [AGENT, caller(f"refund {tag}")], environment=None)
    make(client, [AGENT, caller(f"refund {tag}")], environment="simulation", success=True)
    assert listed(client, environment="test", q=f"refund {tag}", success="none") == {wanted}


def test_environment_test_never_lists_another_projects_calls(client):
    mine = make(client, environment="uat")
    make(client, environment=None)
    with TestClient(app) as other:
        sign_in(other, f"Other {secrets.token_hex(3)}")
        other.pid = other.get("/api/v1/auth/me").json()["project"]["id"]
        theirs = make(other, environment="uat")
        assert listed(other, environment="test") == {theirs}
    assert listed(client, environment="test") == {mine}


def test_environment_test_items_carry_titles_and_their_environment(per_environment):
    client, ids = per_environment
    rows = client.get("/api/v1/calls", params={"environment": "test"}).json()
    assert {r["environment"] for r in rows} == {"uat", "simulation"}
    assert all(r["title_source"] in SOURCES and r["title"] for r in rows)
    with session_scope() as db:  # the filter reads nothing into the rows
        assert {r.environment for r in db.scalars(select(CallLog).where(CallLog.id.in_([ids["uat"], ids["simulation"]])))} == {"uat", "simulation"}


# the first thing the caller said, in both stores and for long conversations (rule 2 of the review)


def seed(client, turns, metadata=None, store="both", **kw) -> int:
    """A stored conversation; `store` "both" also copies it to ClickHouse, as the product does for what it stored by hand."""
    cid = make(client, turns, metadata, **kw)
    if store == "both":
        copy_to_clickhouse(client.pid)
    return cid


STORES = ["postgres", "both"]


def cut_of(title: str, text: str) -> None:
    assert title.endswith("…"), title
    cut = title[:-1]
    assert 0 < len(cut) <= 80 and text.startswith(cut) and text[len(cut)] == " " and len(cut) > 72, (cut, text)


@pytest.mark.parametrize("store", STORES)
def test_the_agent_speaking_first_does_not_make_its_words_the_title(client, store):
    turns = [AGENT, {"role": "agent", "content": "Are you still there?"}, caller("I want to cancel my plan"), AGENT, caller("Today, please")]
    assert titled(client, seed(client, turns, store=store)) == ("I want to cancel my plan", "first_message")


@pytest.mark.parametrize("store", STORES)
def test_a_person_or_a_tool_speaking_before_the_caller_is_not_the_title(client, store):
    turns = [{"role": "system", "content": "Be kind."}, {"role": "human_agent", "content": "A person here."}, AGENT, caller("My card was declined")]
    assert titled(client, seed(client, turns, store=store)) == ("My card was declined", "first_message")


@pytest.mark.parametrize("blank", ["", "   ", "\u200b", "\u200b \u200b\n"])
@pytest.mark.parametrize("store", STORES)
def test_a_blank_first_caller_turn_gives_the_time_title_even_when_a_later_turn_has_words(client, store, blank):
    set_zone(client, "UTC")
    turns = [AGENT, caller(blank), AGENT, caller("A real question about my bill")]
    cid = seed(client, turns, store=store, started=datetime(2026, 3, 4, 9, 30, tzinfo=timezone.utc))
    assert titled(client, cid) == ("Conversation at 2026-03-04 09:30", "time")


@pytest.mark.parametrize("store", STORES)
def test_a_first_message_over_80_characters_is_cut_at_a_word(client, store):
    text = words(40)
    cid = seed(client, [AGENT, caller(text)], store=store)
    title, source = titled(client, cid)
    assert source == "first_message"
    cut_of(title, text)


def many_turns(count: int, first_caller_at: int) -> list[dict]:
    """`count` turns: the agent speaks until `first_caller_at`, then they alternate, each caller turn numbered."""
    turns = []
    for i in range(count):
        if i < first_caller_at or (i - first_caller_at) % 2:
            turns.append({"role": "agent", "content": f"Agent line {i}", "start_time": float(i), "end_time": i + 0.5})
        else:
            turns.append({"role": "caller", "content": f"Caller line {i}", "start_time": float(i), "end_time": i + 0.5})
    return turns


@pytest.mark.parametrize("store", STORES)
@pytest.mark.parametrize("count,first", [(600, 1), (600, 450), (301, 300)])
def test_a_conversation_of_hundreds_of_turns_is_titled_by_the_first_caller_turn(client, store, count, first):
    cid = seed(client, many_turns(count, first), store=store)
    assert titled(client, cid) == (f"Caller line {first}", "first_message")


def test_a_page_of_long_conversations_has_each_ones_own_title(client):
    ids = {seed(client, many_turns(400, first), store="postgres"): first for first in (1, 2, 3, 150, 399)}
    copy_to_clickhouse(client.pid)
    page = client.get("/api/v1/calls", params={"limit": 500, "paged": "true"}).json()["items"]
    got = {c["id"]: (c["title"], c["title_source"]) for c in page if c["id"] in ids}
    assert got == {cid: (f"Caller line {first}", "first_message") for cid, first in ids.items()}


def test_a_long_conversation_added_over_http_is_titled_by_the_first_caller_turn(client):
    turns = many_turns(500, 7)
    r = client.post("/api/v1/calls/add", data={"external_id": f"long-{secrets.token_hex(3)}", "transcript": json.dumps(turns), "evaluate": "false"})
    assert r.status_code == 200, r.text
    assert titled(client, r.json()["id"]) == ("Caller line 7", "first_message")


@pytest.mark.parametrize("how", ["http", "stored by hand"])
def test_two_projects_with_the_same_external_id_never_mix_titles(client, how):
    ext = f"shared-{secrets.token_hex(3)}"
    mine, theirs = "I want to move my appointment", "Where is my parcel"
    with TestClient(app) as other:
        sign_in(other, f"Titles other {secrets.token_hex(3)}")
        other.pid = other.get("/api/v1/auth/me").json()["project"]["id"]
        ids = {}
        for c, said in ((client, mine), (other, theirs)):
            turns = [AGENT, caller(said)]
            if how == "http":
                r = c.post("/api/v1/calls/add", data={"external_id": ext, "transcript": json.dumps(turns), "evaluate": "false"})
                assert r.status_code == 200, r.text
                ids[c.pid] = r.json()["id"]
            else:
                ids[c.pid] = make(c, turns, ext=ext)
                copy_to_clickhouse(c.pid)
        assert ids[client.pid] != ids[other.pid]
        for c, said in ((client, mine), (other, theirs)):
            assert titled(c, ids[c.pid]) == (said, "first_message")
            found = c.get("/api/v1/calls", params={"q": ext, "limit": 50}).json()
            assert [(x["id"], x["title"]) for x in found] == [(ids[c.pid], said)]
