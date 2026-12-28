# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B2-5: the contract tests of bucket2-contract.md §8.8 about labels, evidence and the revision that moves them (§8.3, §8.4).
The number in each test's name is its number there. Every person and conversation is made up."""
import hashlib
import json
import secrets

from test_b2_1_support import client, conversation, ingest, stores  # noqa: F401
from test_b2_5_support import (
    SPOKEN,
    local,
    one,
    pg,
    said,
    shop,  # noqa: F401
    worker,  # noqa: F401
)

BEFORE, REVISION = "c3f1a0b2d402", "c3f1a0b2d405"


def labelled(shop) -> tuple[int, int, dict, dict]:
    """A metric that passed a conversation, and two people. The first agrees with it, the second does not."""
    metric, call = shop.made("Helpful"), shop.conv()
    shop.plant(call, metric, "pass")
    asha, bela = shop.person("Asha.One@Example.test"), shop.person("bela.two@example.test")
    label(shop, metric, call, asha, agrees=True, comment="Clear answer.")
    label(shop, metric, call, bela, agrees=False, comment="It named no date.")
    return metric, call, asha, bela


def label(shop, metric: int, call: int, person: dict, **body) -> dict:
    return shop.ask("POST", "/feedback", headers=person, json={"metric_id": metric, "call_log_id": call, **body})


def stored(call: int) -> list:
    rows = pg("SELECT id, reviewer_key, agrees, comment, archived_reason, archived_at IS NULL AS active, metric_version, judged_state, judged_value, "
              "expected_value, pinned_text, pinned_sha256 FROM human_labels WHERE conversation_id = :c ORDER BY id", c=call)
    assert rows, "0 rows in human_labels"
    return rows


def test_06_two_reviewers_who_disagree_have_a_label_each(shop):
    metric, call, _, _ = labelled(shop)
    assert [(r.reviewer_key, r.agrees, r.comment, r.active) for r in stored(call)] == [
        ("asha.one@example.test", True, "Clear answer.", True), ("bela.two@example.test", False, "It named no date.", True)]
    assert {(r.metric_version, r.judged_state, r.judged_value) for r in stored(call)} == {(1, "pass", True)}
    answer = shop.ask("GET", f"/metrics/{metric}/feedback")
    assert {(row["reviewer_email"].lower(), row["agrees"]) for row in answer["labels"]} == {("asha.one@example.test", True), ("bela.two@example.test", False)}
    assert (answer["total"], answer["compared"], answer["agreement"], answer["disagreements"]) == (2, 2, 0.5, 1)


def test_06_changing_ones_label_archives_it_and_leaves_the_others(shop):
    metric, call, asha, _ = labelled(shop)
    first, other = stored(call)
    answer = label(shop, metric, call, asha, agrees=False, comment="On second thought, no.")
    assert (answer["metric_version"], answer["agrees"]) == (1, False)
    rows = stored(call)
    assert [(r.reviewer_key, r.agrees, r.active, r.archived_reason) for r in rows] == [
        ("asha.one@example.test", True, False, "replaced"), ("bela.two@example.test", False, True, None), ("asha.one@example.test", False, True, None)]
    assert rows[0].id == first.id and rows[1] == other


def test_06_removing_a_label_archives_it_and_a_second_time_it_is_not_found(shop):
    metric, call, asha, _ = labelled(shop)
    stored(call)
    mine = label(shop, metric, call, asha, agrees=True)["id"]
    shop.ask("DELETE", f"/feedback/{mine}", headers=asha)
    shop.ask("DELETE", f"/feedback/{mine}", headers=asha, status=404)
    assert [(r.reviewer_key, r.archived_reason) for r in stored(call)] == [
        ("asha.one@example.test", "replaced"), ("bela.two@example.test", None), ("asha.one@example.test", "removed")]
    assert shop.ask("GET", f"/metrics/{metric}/feedback")["total"] == 1


def test_07_a_label_keeps_the_text_its_reviewer_saw(shop):
    from app.eval.context import format_transcript

    metric, external_id = shop.made("Helpful"), f"pinned-{secrets.token_hex(4)}"
    call = shop.conv(external_id=external_id)
    shop.plant(call, metric, "pass")
    saw = format_transcript(shop.get(call)["transcript"])
    label(shop, metric, call, shop.person("asha.one@example.test"), agrees=True)
    [before] = stored(call)
    assert (before.pinned_text, before.pinned_sha256) == (saw, hashlib.sha256(saw.encode()).hexdigest())

    longer = (*SPOKEN, ("user", "And the synthetic refund?"))
    assert ingest(shop.project_id, conversation(said(*longer), external_id, started_at=local(1), environment="production")) == call
    assert "refund" in json.dumps(shop.get(call)["transcript"])
    assert stored(call) == [before]


def an_issue(shop) -> int:
    agent = shop.agent("Asha")
    return one("INSERT INTO issues (project_id, agent_id, title, kind, cause, metric_name, status, evidence, reopened, created_at, updated_at) VALUES "
               "(:p, :a, 'Synthetic issue', 'business', 'synthetic', '', 'open', '[]', 0, now(), now()) RETURNING id", p=shop.project_id, a=agent)


def cited(shop, issue: int, n: int) -> list[int]:
    """`n` conversations as evidence of the issue, in this order."""
    from app.db import session_scope
    from app.services.evidence import add_evidence

    calls = [shop.conv(local(1 + i % 20)) for i in range(n)]
    with session_scope() as db:
        add_evidence(db, issue, [{"call_id": c, "quote": f"quote {i}", "span": "00:01", "note": "", "metrics": ["Helpful"]} for i, c in enumerate(calls)])
    return calls


def test_08_an_issue_with_150_conversations_shows_60_and_says_150(shop):
    issue = an_issue(shop)
    calls = cited(shop, issue, 150)
    answer = shop.ask("GET", f"/loop/issues/{issue}")
    assert (len(answer["members"]), answer["evidence_total"]) == (60, 150)
    everything = shop.ask("GET", f"/loop/issues/{issue}", params={"limit": 1000})
    assert {m["call_id"] for m in everything["members"]} == set(calls)
    assert len(shop.ask("GET", f"/loop/issues/{issue}", params={"limit": 7})["members"]) == 7


def test_08_every_one_of_the_150_is_a_row(shop):
    issue = an_issue(shop)
    calls = cited(shop, issue, 150)
    rows = pg("SELECT conversation_id, quote, metrics FROM issue_conversations WHERE issue_id = :i AND detached_at IS NULL", i=issue)
    assert len(rows) == 150, f"{len(rows)} rows in issue_conversations"
    assert {r.conversation_id: (r.quote, r.metrics) for r in rows} == {c: (f"quote {i}", ["Helpful"]) for i, c in enumerate(calls)}


def old_store(stores) -> dict[str, int]:
    """A database as B2-1 leaves it, with labels and evidence in the old places."""
    stores.upgrade_to(BEFORE)
    project = stores.project()

    def call(name: str) -> int:
        return stores.one(
            "INSERT INTO call_logs (project_id, source, external_id, status, unscored, transcript, duration_s, ended_reason, recording_url, recording_path, "
            "customer_number, latency, metadata, dynamic_variables, error, created_at, started_at, started_at_source) VALUES (:p, 'api', :e, 'completed', 0, "
            "CAST(:t AS json), 3, '', '', '', '', '{}', '{}', '{}', '', now(), now(), 'received') RETURNING id", p=project, e=name,
            t=json.dumps([{"role": "caller", "content": f"Synthetic question of {name}.", "start_time": 0.0, "end_time": 1.0}]))

    metric = stores.one(
        "INSERT INTO metrics (project_id, name, slug, description, type, eval_type, enum_values, prompt, code, trigger, trigger_prompt, trigger_code, "
        "pass_condition, model, enabled, version, scoring_version, category, criteria, created_at, updated_at) VALUES (:p, 'Helpful', 'helpful', '', "
        "'llm_judge', 'binary', '[]', 'Grade it.', '', 'always', '', '', '{}', '{}', true, 4, 4, '', '', now(), now()) RETURNING id", p=project)
    ids = {"project": project, "metric": metric, **{name: call(name) for name in ("mail", "name", "nobody")}}
    stores.sql("INSERT INTO scores (project_id, call_log_id, metric_id, metric_name, metric_slug, metric_version, metric_type, eval_type, status, value, passed, "
               "explanation, evidence, details, latency_ms, created_at) VALUES (:p, :c, :m, 'Helpful', 'helpful', 2, 'llm_judge', 'binary', 'ok', 'true', true, '', "
               "'[]', '{}', 0, now())", p=project, c=ids["mail"], m=metric)
    past = [{"agrees": a, "judged_value": True, "expected_value": e, "comment": c, "reviewer": "Bela", "reviewer_email": "bela@example.test", "at": at}
            for a, e, c, at in ((True, None, "first", "2026-12-01T10:00:00+00:00"), (False, False, "second", "2026-12-02T10:00:00+00:00"))]
    for name, reviewer, email, history in (("mail", "Asha", "Asha.One@Example.test", past), ("name", "API key: nightly", None, []), ("nobody", "", None, [])):
        stores.sql("INSERT INTO feedback (project_id, metric_id, call_log_id, agrees, judged_value, expected_value, comment, reviewer, reviewer_email, history, "
                   "created_at, updated_at) VALUES (:p, :m, :c, true, 'true', NULL, 'current', :r, :e, CAST(:h AS json), '2026-11-30T10:00:00Z', "
                   "'2026-12-03T10:00:00Z')", p=project, m=metric, c=ids[name], r=reviewer, e=email, h=json.dumps(history))
    agent = stores.one("INSERT INTO agents (project_id, name, description, language, provider, provider_config, loop_jobs, created_at, updated_at) VALUES "
                       "(:p, 'Asha', '', 'en', 'mock', '{}', '{}', now(), now()) RETURNING id", p=project)
    evidence = [{"call_id": ids["mail"], "quote": "first quote", "span": "00:01", "note": "why", "metrics": ["Helpful"]},
                {"call_id": ids["mail"], "quote": "second quote", "span": "00:02", "note": "", "metrics": ["Kind", "Helpful"]},
                {"call_id": ids["name"], "quote": "no metrics on an old entry", "span": "", "note": ""},
                {"call_id": 999_999, "quote": "its conversation is gone", "span": "", "note": "", "metrics": []}]
    ids["issue"] = stores.one("INSERT INTO issues (project_id, agent_id, title, kind, cause, metric_name, status, evidence, reopened, created_at, updated_at) VALUES "
                              "(:p, :a, 'Synthetic', 'business', 'synthetic', '', 'open', CAST(:e AS json), 0, now(), now()) RETURNING id",
                              p=project, a=agent, e=json.dumps(evidence))
    return ids


def moved_labels(stores, call: int) -> list:
    return stores.sql("SELECT comment, agrees, reviewer_key, metric_version, archived_reason, archived_at IS NULL AS active, expected_value FROM human_labels "
                      "WHERE conversation_id = :c ORDER BY created_at, id", c=call)


def test_09_a_label_with_two_earlier_ones_becomes_one_active_and_two_archived(stores):
    ids = old_store(stores)
    stores.upgrade_to(REVISION)
    rows = moved_labels(stores, ids["mail"])
    assert sorted((r.comment, r.active, r.archived_reason) for r in rows) == [("current", True, None), ("first", False, "replaced"), ("second", False, "replaced")]
    of = {r.comment: r for r in rows}
    assert (of["current"].reviewer_key, of["first"].reviewer_key) == ("asha.one@example.test", "bela@example.test")
    assert (of["second"].agrees, of["second"].expected_value) == (False, False)
    assert {r.metric_version for r in rows} == {2}, "the version of the result that was labelled"


def test_09_a_label_without_an_address_or_a_result_is_moved_too(stores):
    ids = old_store(stores)
    stores.upgrade_to(REVISION)
    assert [(r.reviewer_key.lower(), r.metric_version) for r in moved_labels(stores, ids["name"])] == [("api key: nightly", 4)]
    assert [(r.reviewer_key, r.metric_version) for r in moved_labels(stores, ids["nobody"])] == [("unknown", 4)]


def test_09_evidence_is_moved_once_per_conversation_and_nothing_old_is_changed(stores):
    ids = old_store(stores)
    old = [stores.sql("SELECT CAST(f AS text) FROM feedback f ORDER BY id"), stores.sql("SELECT CAST(evidence AS text) FROM issues")]
    stores.upgrade_to(REVISION)
    rows = stores.sql("SELECT conversation_id, quote, span, note, metrics FROM issue_conversations WHERE issue_id = :i ORDER BY conversation_id", i=ids["issue"])
    assert [(r.conversation_id, r.quote, r.span, r.note, sorted(r.metrics)) for r in rows] == [
        (ids["mail"], "first quote", "00:01", "why", ["Helpful", "Kind"]), (ids["name"], "no metrics on an old entry", "", "", [])]
    assert [stores.sql("SELECT CAST(f AS text) FROM feedback f ORDER BY id"), stores.sql("SELECT CAST(evidence AS text) FROM issues")] == old


def test_09_the_copy_command_pins_the_text_of_moved_labels(stores):
    ids = old_store(stores)
    stores.migrate()
    if stores.one("SELECT count(*) FROM human_labels") == 0:
        stores.upgrade_to(REVISION)  # names the revision that is not there
    code, out = stores.run("app.backfill_analytics")
    assert code == 0, out[-3000:]
    rows = stores.sql("SELECT pinned_text, pinned_sha256 FROM human_labels WHERE conversation_id = :c", c=ids["mail"])
    assert rows and all(r.pinned_text for r in rows), "a moved label has no pinned text"
    text = "[00:00] Caller: Synthetic question of mail."
    assert {(r.pinned_text, r.pinned_sha256) for r in rows} == {(text, hashlib.sha256(text.encode()).hexdigest())}


def test_09_the_old_store_is_what_b2_1_leaves(stores):
    """The data the migration tests start from is accepted by today's schema."""
    ids = old_store(stores)
    assert stores.one("SELECT count(*) FROM feedback") == 3 and stores.one("SELECT json_array_length(evidence) FROM issues WHERE id = :i", i=ids["issue"]) == 4
