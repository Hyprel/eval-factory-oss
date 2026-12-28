# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B2-5: the contract tests of bucket2-contract.md §8.8 about deletion and retention (§8.5, §8.6). The number in each test's
name is its number there. A phrase that occurs nowhere else is planted and then looked for in every column of every
Postgres table, every ClickHouse table with and without the rows a DELETE hid, and the data folder."""
import json
import re
import secrets
import threading
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from real_audio import wav
from test_b2_1_support import ch, client, otlp_json  # noqa: F401
from test_b2_5_support import (
    SPOKEN,
    TABLES,
    Gate,
    NotBuilt,
    Shop,
    clickhouse_down,
    given_out,
    in_clickhouse,
    in_postgres,
    leftovers,
    one,
    pg,
    phrase_of,
    retained,
    scripted,  # noqa: F401
    settle,
    shop,  # noqa: F401
    through,
    worker,  # noqa: F401
)

CREATED = "created_at, updated_at) VALUES"


def in_transcript(shop: Shop, call: int, phrase: str) -> None:
    send_again(shop, call, [{"role": "user", "content": f"My word is {phrase}."}, {"role": "assistant", "content": "Noted."}])


def in_tool_result(shop: Shop, call: int, phrase: str) -> None:
    send_again(shop, call, [
        {"role": "user", "content": "Look it up."},
        {"role": "tool_call", "content": "lookup()", "data": {"id": "t1", "name": "lookup", "arguments": {}}},
        {"role": "tool_result", "content": phrase, "data": {"id": "t1", "name": "lookup", "result": phrase}}, {"role": "assistant", "content": "Found."}])


def send_again(shop: Shop, call: int, turns: list[dict]) -> None:
    """What was said before and these turns. They need times: words without do not replace words with."""
    before = [{"role": role, "content": content} for role, content in SPOKEN]
    timed = [{**t, "start_time": i * 2, "end_time": i * 2 + 1} for i, t in enumerate(before + turns)]
    assert shop.added(timed, one("SELECT external_id FROM call_logs WHERE id = :c", c=call), evaluate=False) == call


def in_trace(shop: Shop, call: int, phrase: str) -> None:
    """In the spans, and in the original that is saved in the data folder."""
    body = otlp_json(one("SELECT external_id FROM call_logs WHERE id = :c", c=call), secrets.token_hex(16), extra={"synthetic.word": phrase})
    answer = shop.client.post("/v1/traces", content=body, headers={**shop.headers, "Content-Type": "application/json"})
    assert answer.status_code == 200, answer.text


def in_explanation(shop: Shop, call: int, phrase: str) -> None:
    shop.plant(call, shop.metric("Explained"), "fail", explanation=f"It said {phrase}.")


def in_label_comment(shop: Shop, call: int, phrase: str) -> None:
    metric = shop.metric("Labelled")
    shop.plant(call, metric, "pass")
    shop.ask("POST", "/feedback", json={"metric_id": metric, "call_log_id": call, "agrees": False, "comment": phrase}, headers=shop.person("asha@example.test"))


def in_label_row(shop: Shop, call: int, phrase: str) -> None:
    """The row B2-5 keeps, whether or not the route writes it yet."""
    a_label(shop, call, shop.metric("Kept label"), phrase)


def a_label(shop: Shop, call: int, metric: int, phrase: str = "synthetic") -> int:
    return one("INSERT INTO human_labels (project_id, conversation_id, metric_id, metric_version, reviewer_key, reviewer, agrees, judged_state, judged_value, "
               "expected_value, comment, pinned_text, pinned_sha256) VALUES (:p, :c, :m, 1, 'asha@example.test', 'Asha', false, 'pass', CAST(:j AS json), "
               "CAST(:j AS json), :w, :w, :s) RETURNING id", p=shop.project_id, c=call, m=metric, j=json.dumps(phrase), w=phrase, s="0" * 64)


def in_expert_note(shop: Shop, call: int, phrase: str) -> None:
    shop.ask("POST", f"/calls/{call}/sme", json={"reason": f"It should not have said {phrase}."}, headers=shop.person("expert@example.test"))


def an_issue(shop: Shop, call: int, phrase: str = "", root_cause: object = None) -> int:
    from app.db import session_scope
    from app.services.evidence import add_evidence

    issue = one(f"INSERT INTO issues (project_id, agent_id, title, kind, cause, metric_name, status, evidence, reopened, root_cause, {CREATED} (:p, :a, "
                "'Synthetic issue', 'business', 'synthetic', '', 'open', '[]', 0, CAST(:r AS json), now(), now()) RETURNING id", p=shop.project_id,
                a=shop.agent("Asha"), r=None if root_cause is None else json.dumps(root_cause))
    with session_scope() as db:
        add_evidence(db, issue, [{"call_id": call, "quote": phrase, "span": "00:01", "note": phrase, "metrics": []}])
    return issue


def in_issue_quote(shop: Shop, call: int, phrase: str) -> None:
    an_issue(shop, call, phrase)


def in_insight(shop: Shop, call: int, phrase: str) -> None:
    pg("INSERT INTO insight_items (project_id, facet_id, call_log_id, text, source_hash, model, created_at, updated_at) VALUES (:p, :f, :c, :w, '', '', now(), now())",
       p=shop.project_id, f=a_facet(shop), c=call, w=phrase)


def a_facet(shop: Shop) -> int:
    return one("INSERT INTO insight_facets (project_id, key, name, instruction, kind, auto, created_at) VALUES (:p, 'wanted', 'Wanted', '', 'custom', false, now()) "
               "RETURNING id", p=shop.project_id)


def in_recording_name(shop: Shop, call: int, phrase: str) -> None:
    from app.config import settings

    path = Path(settings.recordings_dir) / f"call-{call}-{phrase}.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(wav())
    pg("UPDATE call_logs SET recording_path = :r, recording_url = :u WHERE id = :c", r=str(path), u=f"https://example.invalid/{phrase}.wav", c=call)


def in_brief(shop: Shop, call: int, phrase: str) -> None:
    """A test call that was written from this conversation, and is not itself deleted."""
    pg("INSERT INTO sim_runs (project_id, agent_id, environment, purpose, scenario, script, variables, source_call_id, status, log, external_id, error, created_at) "
       "VALUES (:p, :a, 'production', 'manual', :w, CAST(:j AS json), CAST(:o AS json), :c, 'done', CAST(:l AS json), '', '', now())", p=shop.project_id,
       a=shop.agent("Caller"), w=phrase, j=json.dumps([phrase]), o=json.dumps({"word": phrase}), l=json.dumps([{"at": "now", "text": phrase}]), c=call)


def in_root_cause(shop: Shop, call: int, phrase: str) -> None:
    result = {"call_id": call, "metric": "Helpful", "check_really_failed": True, "cause": "prompt", "runner_up": None, "evidence": phrase, "evidence_verified": True,
              "reason": phrase, "next_step": "Synthetic.", "error": ""}
    an_issue(shop, call, "", {"cause": "prompt", "runner_up": None, "reason": f"It quotes {phrase}.", "evidence": phrase, "evidence_verified": True, "next_step": "Synthetic.",
                              "results": [result], "model": "mock", "analysed_at": "2026-12-01T00:00:00+00:00", "review": None, "past_reviews": []})


def in_expert_check(shop: Shop, call: int, phrase: str) -> None:
    """The check the loop writes from an expert's note (memory.expert_checks): the note's words are in its name too."""
    note = one("INSERT INTO sme_notes (project_id, call_log_id, reason, author, created_at) VALUES (:p, :c, 'synthetic', 'Expert', now()) RETURNING id",
               p=shop.project_id, c=call)
    metric = shop.metric(f"Expert check: {phrase}", description=f"Written from an expert's note: {phrase}", prompt=f"Did it say {phrase}? {{{{transcript}}}}")
    pg("UPDATE metrics SET slug = :s WHERE id = :m", s=f"expert_check_{note}", m=metric)


def in_topics(shop: Shop, call: int, phrase: str) -> None:
    facet = a_facet(shop)
    groups = [{"no": 1, "keywords": [phrase], "name": "Synthetic", "samples": [phrase], "subs": []}]
    pg("INSERT INTO insight_items (project_id, facet_id, call_log_id, text, source_hash, model, created_at, updated_at) VALUES (:p, :f, :c, 'other', '', '', now(), now())",
       p=shop.project_id, f=facet, c=call)
    pg("INSERT INTO insight_maps (project_id, facet_id, model, item_count, groups, loose_below, none_below, named_by, arrays, built_at) VALUES "
       "(:p, :f, 'hash', 1, CAST(:g AS json), 0, 0, '', '', now())", p=shop.project_id, f=facet, g=json.dumps(groups))


# place -> how to plant there
PLACES: dict[str, Callable[[Shop, int, str], None]] = {
    "transcript": in_transcript,
    "tool result": in_tool_result,
    "trace": in_trace,
    "explanation": in_explanation,
    "label comment": in_label_comment,
    "label row": in_label_row,
    "expert note": in_expert_note,
    "issue quote": in_issue_quote,
    "insight": in_insight,
    "recording name": in_recording_name,
}
# plan, section 5: copies the contract does not name
FORGOTTEN: dict[str, Callable[[Shop, int, str], None]] = {
    "test-call brief": in_brief,
    "root cause": in_root_cause,
    "expert check": in_expert_check,
    "topic example": in_topics,
}
ALL = {**PLACES, **FORGOTTEN}


def planted(shop: Shop, *places: str) -> tuple[int, dict[str, str]]:
    call, phrases = shop.conv(), {}
    for place in places:
        phrases[place] = phrase_of(place)
        ALL[place](shop, call, phrases[place])
        assert leftovers(phrases[place]), f"nothing was planted in {place}"
    return call, phrases


@pytest.mark.parametrize("place", ALL)
def test_10_the_words_are_in_no_table_when_the_delete_returns(shop, place):
    call, phrases = planted(shop, place)
    shop.ask("DELETE", f"/calls/{call}")
    left = [*in_postgres(phrases[place]), *in_clickhouse(phrases[place])]
    if left:
        raise NotBuilt(f"planted in {place}, still in: {left}")


@pytest.mark.parametrize("place", ALL)
def test_10_the_words_are_nowhere_after_the_erase(shop, place):
    call, phrases = planted(shop, place)
    shop.ask("DELETE", f"/calls/{call}")
    settle()
    left = leftovers(phrases[place], hidden=True)
    if left:
        raise NotBuilt(f"planted in {place}, still in: {left}")


def test_10_everything_at_once_is_gone_and_the_deletion_is_on_record(shop):
    call, phrases = planted(shop, *PLACES)
    external_id = one("SELECT external_id FROM call_logs WHERE id = :c", c=call)
    shop.ask("DELETE", f"/calls/{call}")
    shop.ask("GET", f"/calls/{call}", status=404)
    settle()
    left = {place: found for place, words in {**phrases, "its id": external_id}.items() if (found := leftovers(words, hidden=True))}
    assert not left, f"still there after the delete: {left}"
    marks = pg("SELECT reason, conversation_id, files_removed_at IS NOT NULL AS files, purged_at IS NOT NULL AS purged FROM deleted_conversations "
               "WHERE project_id = :p", p=shop.project_id)
    assert marks and {tuple(m) for m in marks} == {("user", call, True, True)}


def test_10_no_row_names_the_deleted_conversation(shop):
    """The number itself: in every column that holds a conversation's id, and in JSON under call_id. `deleted_conversations` keeps it (§4.4)."""
    call, _ = planted(shop, "transcript", "expert note", "issue quote", "insight", "label row")
    pg("INSERT INTO sim_runs (project_id, agent_id, environment, purpose, scenario, script, variables, call_log_id, status, log, external_id, error, created_at) "
       "VALUES (:p, :a, 'production', 'manual', '', '[]', '{}', :c, 'done', '[]', '', '', now())", p=shop.project_id, a=shop.agent("Caller"), c=call)
    shop.ask("DELETE", f"/calls/{call}")
    columns = pg("SELECT table_name, column_name FROM information_schema.columns WHERE table_schema = current_schema() AND "
                 "column_name IN ('conversation_id', 'call_log_id', 'source_call_id') AND table_name <> 'deleted_conversations'")
    left = [f"{t}.{c}" for t, c in columns if one(f'SELECT count(*) FROM "{t}" WHERE "{c}" = :c', c=call)]
    cited = pg("SELECT id FROM issues WHERE CAST(evidence AS text) ~ :r", r=rf'"call_id": {call}\M')
    assert not left and not cited, f"still names the deleted conversation: {left} {['issues.evidence'] * bool(cited)}"
    for table in TABLES:
        assert not ch(f"SELECT 1 AS x FROM {table} WHERE project_id = {shop.project_id} AND conversation_id = {call}")


def test_10_a_label_loses_its_words_and_keeps_its_verdict(shop):
    call = shop.conv()
    label = a_label(shop, call, shop.metric("Kept label"))
    shop.ask("DELETE", f"/calls/{call}")
    [row] = pg("SELECT * FROM human_labels WHERE id = :i", i=label)
    assert row.archived_reason == "conversation_deleted" and row.archived_at, "the label was not archived"
    assert (row.pinned_text, row.pinned_sha256, row.judged_value, row.expected_value, row.comment) == (None, None, None, None, "")
    assert (row.agrees, row.judged_state, row.reviewer_key, row.conversation_id) == (False, "pass", "asha@example.test", None)


def rows_of(shop: Shop, call: int) -> dict[str, int]:
    return {t: int(ch(f"SELECT count() AS n FROM {t} WHERE project_id = {shop.project_id} AND conversation_id = {call}")[0]["n"]) for t in TABLES}


def test_11_a_delete_with_clickhouse_down_answers_and_is_done_later(shop):
    call = shop.conv()
    shop.plant(call, shop.metric("Planted"), "pass")
    assert all(rows_of(shop, call).values())
    with clickhouse_down() as proxy:
        shop.ask("DELETE", f"/calls/{call}")
        assert one("SELECT count(*) FROM call_logs WHERE id = :c", c=call) == 0
        proxy.start()
        settle()
    left = rows_of(shop, call)
    assert not any(left.values()), f"the rows did not go when ClickHouse came back: {left}"


INSERTING_A_RESULT = r"INSERT INTO\s+\S*eval_scores"


def deleted_while(shop: Shop, call: int, start: Callable[[], object]) -> None:
    """Delete the conversation at the moment its result is on the way to ClickHouse. If the delete waits for the scoring
    (or the other way round), the result is let through after two seconds, so either order may be right."""
    from app.config import settings

    with through(Gate(settings.clickhouse_url, INSERTING_A_RESULT)) as gate:
        scoring = threading.Thread(target=start)
        scoring.start()
        assert gate.hit.wait(30), "no result was written"
        failed: list[Exception] = []

        def delete() -> None:  # not the route: before B2-2 this process's event loop is busy with the scoring
            from app.db import session_scope
            from app.services.deletion import delete_conversation

            try:
                with session_scope() as db:
                    delete_conversation(db, call, reason="user")
            except Exception as exc:  # noqa: BLE001 - raised below, in the test's own thread
                failed.append(exc)

        deleting = threading.Thread(target=delete)
        deleting.start()
        deleting.join(2)
        gate.open()
        for t in (deleting, scoring):
            t.join(60)
            assert not t.is_alive(), "the delete and the scoring wait for each other"
        assert not failed, failed
        assert there(call) == [False]
        settle()
        time.sleep(0.5)  # before B2-2 the rest of the scoring runs in this process


def test_12_a_delete_while_it_is_scored_leaves_no_result(shop, scripted):
    shop.made("Scored late")
    call = shop.conv()
    deleted_while(shop, call, lambda: shop.client.post(f"/api/v1/calls/{call}/evaluate", json={}, headers=shop.headers))
    assert one("SELECT count(*) FROM scores WHERE call_log_id = :c", c=call) == 0
    assert not any(rows_of(shop, call).values()), f"a result of the deleted conversation is there: {rows_of(shop, call)}"


def test_12_nor_does_a_delete_during_a_bulk_rescore(shop, scripted):
    metric, call = shop.made("Scored in bulk"), shop.conv()
    deleted_while(shop, call, lambda: shop.client.post(f"/api/v1/metrics/{metric}/backfill", json={"calls": 10}, headers=shop.headers))
    assert one("SELECT count(*) FROM scores WHERE call_log_id = :c", c=call) == 0
    assert not any(rows_of(shop, call).values()), f"a result of the deleted conversation is there: {rows_of(shop, call)}"


def aged(shop: Shop, days: float) -> int:
    return shop.conv(datetime.now(timezone.utc) - timedelta(days=days))


def there(*calls: int) -> list[bool]:
    return [bool(one("SELECT count(*) FROM call_logs WHERE id = :c", c=c)) for c in calls]


def test_13_retention_takes_what_is_older_and_spares_a_label(shop):
    old, young, labelled = aged(shop, 31), aged(shop, 29), aged(shop, 31)
    label = a_label(shop, labelled, shop.metric("Kept label"))
    other = Shop(shop.client)
    kept_for_ever = aged(other, 400)
    pg("UPDATE projects SET retention_days = 30 WHERE id = :p", p=shop.project_id)
    n = retained("delete_expired")
    assert n == 1, f"retention deleted {n}"
    settle()
    assert there(old, young, labelled, kept_for_ever) == [False, True, True, True]
    assert not any(rows_of(shop, old).values()) and all(rows_of(shop, labelled)[t] for t in TABLES[:2])
    assert [r for (r,) in pg("SELECT DISTINCT reason FROM deleted_conversations WHERE project_id = :p", p=shop.project_id)] == ["retention"]

    shop.ask("DELETE", f"/calls/{labelled}")
    [row] = pg("SELECT pinned_text, comment, agrees, archived_reason FROM human_labels WHERE id = :i", i=label)
    assert tuple(row) == (None, "", False, "conversation_deleted")


def test_13_a_removed_label_spares_nothing_and_more_than_one_batch_is_done(shop):
    call = aged(shop, 31)
    label = a_label(shop, call, shop.metric("Removed label"))
    pg("UPDATE human_labels SET archived_at = now(), archived_reason = 'removed' WHERE id = :i", i=label)
    pg("INSERT INTO call_logs (project_id, source, external_id, status, unscored, transcript, duration_s, ended_reason, recording_url, recording_path, customer_number, "
       "latency, metadata, dynamic_variables, error, created_at, started_at, started_at_source, content_version) SELECT project_id, source, 'copy-' || i, status, 0, "
       "'[]', 0, '', '', '', '', '{}', '{}', '{}', '', created_at, started_at, 'provided', 1 FROM call_logs, generate_series(1, 520) i WHERE id = :c", c=call)
    pg("UPDATE projects SET retention_days = 30 WHERE id = :p", p=shop.project_id)
    n = retained("delete_expired")
    assert n == 521, f"retention deleted {n}"
    assert one("SELECT count(*) FROM call_logs WHERE project_id = :p", p=shop.project_id) == 0


def test_13_without_a_limit_nothing_is_deleted(shop):
    call = aged(shop, 4000)
    retained("delete_expired")
    assert there(call) == [True]


def copy_rows(table: str, where: str, hours: float, **changed: object) -> None:
    """The same rows again under other values, written `hours` ago."""
    said = ", ".join(f"{v} AS {k}" for k, v in {**changed, "written_at": f"now64(6) - INTERVAL {int(hours * 60)} MINUTE"}.items())
    ch(f"INSERT INTO {table} SELECT * REPLACE ({said}) FROM (SELECT * FROM {table} WHERE {where})")


def test_16_the_sweep_takes_old_orphans_and_leaves_live_and_fresh_versions(shop):
    call = shop.conv()
    shop.plant(call, shop.metric("Swept"), "pass")
    live, orphan, ghost, new_ghost = 7_000_001, 7_000_002, 990_000_000 + call, 995_000_000 + call
    mine = f"project_id = {shop.project_id} AND conversation_id = {call}"
    in_trace(shop, call, "synthetic")
    fresh = one("SELECT content_version FROM call_logs WHERE id = :c", c=call)
    for table in TABLES[:2]:
        now = f"{mine} AND content_version = {fresh}"
        copy_rows(table, now, 3, content_version=live)
        copy_rows(table, now, 2, content_version=orphan)
    pg("UPDATE call_logs SET content_version = :v WHERE id = :c", v=live, c=call)  # so the version it had is an orphan too, a minute old
    for table in TABLES:
        copy_rows(table, mine, 2, conversation_id=ghost)
        copy_rows(table, mine, 0.2, conversation_id=new_ghost)

    def held(conversation: int) -> dict[str, set[int]]:
        return {t: {int(r["content_version"]) for r in ch(f"SELECT DISTINCT content_version FROM {t} WHERE project_id = {shop.project_id} "
                                                         f"AND conversation_id = {conversation}")} for t in TABLES}

    before, scored = held(new_ghost), held(call)["eval_scores"]
    assert held(call)["conversation_steps"] == {0, fresh, live, orphan} and all(before.values()) and all(held(ghost).values())
    with given_out(new_ghost):
        retained("sweep_superseded")
    after = held(call)
    assert orphan not in after["conversations"] | after["conversation_steps"], "the sweep removed nothing"
    assert {fresh, live} <= after["conversations"] and {0, fresh, live} <= after["conversation_steps"] and after["eval_scores"] == scored
    assert held(ghost) == {t: set() for t in TABLES}, "rows of a conversation that does not exist"
    assert held(new_ghost) == before, "a conversation that is only just being written"
    assert shop.get(call)["transcript"]


NUMBER = "toUInt64(extract(mutation_id, '[0-9]+'))"


def newest(table: str) -> int:
    return int(ch(f"SELECT max({NUMBER}) AS n FROM system.mutations WHERE database = currentDatabase() AND table = '{table}'")[0]["n"])


def erases(table: str, after: int) -> int:
    """Only those later than `after`: ClickHouse forgets old mutations, so a count before and one after do not compare."""
    return int(ch(f"SELECT count() AS n FROM system.mutations WHERE database = currentDatabase() AND table = '{table}' AND {NUMBER} > {after} "
                  "AND command LIKE '%APPLY DELETED MASK%'")[0]["n"])


def test_21_fifty_deletions_are_erased_by_one_statement_per_table(shop):
    calls = [shop.conv(datetime(2026, 11, 3 + i % 20, 9, 0, tzinfo=timezone.utc)) for i in range(50)]
    pg("UPDATE deleted_conversations SET purged_at = now() WHERE purged_at IS NULL")  # what other tests left, in other months
    before = {t: newest(t) for t in TABLES}
    for call in calls:
        shop.ask("DELETE", f"/calls/{call}")
    settle(120)
    erased = one("SELECT count(DISTINCT conversation_id) FROM deleted_conversations WHERE project_id = :p AND purged_at IS NOT NULL", p=shop.project_id)
    assert erased == 50, f"{erased} of 50 deletions are erased"
    assert {t: erases(t, before[t]) for t in TABLES} == {t: 1 for t in TABLES}


@pytest.mark.parametrize("where", ["postgres", "clickhouse", "clickhouse, hidden", "file name", "file", "packed file"])
def test_10_the_search_finds_a_phrase_wherever_it_is(shop, where):
    """A search that finds nothing proves nothing unless it can find."""
    from app.config import settings

    call, phrase, folder = shop.conv(), phrase_of("search"), Path(settings.data_dir)
    if where == "postgres":
        pg("UPDATE call_logs SET metadata = CAST(:m AS json) WHERE id = :c", m=json.dumps({"a": [{"b": phrase}]}), c=call)
    elif where.startswith("clickhouse"):
        shop.plant(call, shop.metric("Found"), "pass", mirror=False, metadata={"word": phrase})
        if where != "clickhouse":
            ch(f"DELETE FROM eval_scores WHERE project_id = {shop.project_id}")
            assert not leftovers(phrase)
    elif where == "file name":
        (folder / f"{phrase}.txt").write_text("")
    else:
        import gzip

        data = f"some {phrase} text".encode()
        (folder / f"search-{secrets.token_hex(3)}").write_bytes(gzip.compress(data) if where == "packed file" else data)
    found = leftovers(phrase, hidden=where == "clickhouse, hidden")
    assert len(found) == 1 and re.match(where.partition(",")[0].removeprefix("packed "), found[0]), found
    assert not leftovers(phrase_of("absent"), hidden=True)
