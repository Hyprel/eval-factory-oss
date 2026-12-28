# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Deleting a conversation: exactly what was asked, every copy of it, and for good (services/deletion.py). The contract tests
are in tests/contract/test_b2_5_deletion_contract.py; retention is in test_retention.py."""
import asyncio
import json
import secrets
import sys
import threading
from pathlib import Path

import pytest
from app import recording_store
from app.config import settings
from app.db import session_scope
from app.models import CallLog, Issue, SimRun
from app.providers.llm import LLMConfig
from app.services import deletion, evidence, jobs, retention
from app.services import ingest as ingestion
from real_audio import wav

sys.path.insert(0, str(Path(__file__).parent / "contract"))
from test_b2_1_support import ch, client, conversation, otlp_json  # noqa: E402, F401
from test_b2_3_intake_and_custom_contract import bolna_agent, bolna_execution, bolna_payload, vapi, vapi_messages, vapi_report, vapi_stored  # noqa: E402
from test_b2_5_deletion_contract import a_label  # noqa: E402
from test_b2_5_support import SPOKEN, TABLES, Shop, clickhouse_down, in_clickhouse, in_postgres, leftovers, one, pg, said, settle, shop, worker  # noqa: E402, F401

LEFT_OUT = ("activity", "procrastinate_jobs", "procrastinate_events", "procrastinate_workers", "deleted_conversations", "spans")


@pytest.fixture(autouse=True)
def unmasked(monkeypatch):
    monkeypatch.setattr(settings, "pii_masking", False)


def rows_of_project(project_id: int) -> dict[str, list]:
    """Every row of a project, in both databases, but for our own logs."""
    tables = [t for (t,) in pg("SELECT table_name FROM information_schema.columns WHERE table_schema = current_schema() AND column_name = 'project_id'") if t not in LEFT_OUT]
    out = {t: sorted(str(r[0]) for r in pg(f'SELECT row_to_json(whole)::text FROM "{t}" whole WHERE project_id = :p', p=project_id)) for t in tables}
    out["spans"] = sorted(str(tuple(r)) for r in pg("SELECT trace_id, span_id, call_log_id FROM spans WHERE project_id = :p AND source = 'otel'", p=project_id))
    return out | {f"clickhouse {t}": sorted(json.dumps(r, sort_keys=True) for r in ch(f"SELECT * FROM {t} WHERE project_id = {project_id}")) for t in TABLES}


def marks(shop) -> set[tuple[str, int]]:
    return {tuple(r) for r in pg("SELECT source, conversation_id FROM deleted_conversations WHERE project_id = :p", p=shop.project_id)}


def send_trace(shop, session: str, trace: str, spans: int = 3):
    answer = shop.client.post("/v1/traces", content=otlp_json(session, trace, spans), headers={**shop.headers, "Content-Type": "application/json"})
    assert answer.status_code == 200, answer.text


def calls_of(shop) -> list[tuple[int, str, str]]:
    return [tuple(r) for r in pg("SELECT id, source, external_id FROM call_logs WHERE project_id = :p ORDER BY id", p=shop.project_id)]


def originals(shop, *status: str) -> list[tuple[str, str]]:
    return [tuple(r) for r in pg("SELECT source, uri FROM raw_payloads WHERE project_id = :p AND status = ANY(:s) ORDER BY id", p=shop.project_id,
                                 s=list(status or ("stored", "received", "not_stored", "failed")))]


# no more than was asked


def test_the_same_conversation_in_another_project_is_not_touched(client):  # noqa: F811
    here, there = Shop(client), Shop(client)
    trace, external_id = secrets.token_hex(16), f"same-{secrets.token_hex(4)}"
    ids = []
    for s in (here, there):
        call = s.conv(external_id=external_id)
        send_trace(s, external_id, trace)
        s.plant(call, s.metric("Planted"), "fail")
        s.ask("POST", f"/calls/{call}/sme", json={"reason": "It was wrong."}, headers=s.person("expert@example.test"))
        with session_scope() as db:
            issue = Issue(project_id=s.project_id, agent_id=s.agent("Asha"), title="Synthetic", cause="synthetic", evidence=[])
            db.add(issue)
            db.flush()
            evidence.add_evidence(db, issue.id, [{"call_id": call, "quote": "word", "span": "", "note": "", "metrics": []}])
        ids.append(call)
    before = rows_of_project(there.project_id)
    assert all(before[t] for t in ("call_logs", "raw_payloads", "scores", "sme_notes", "issues", "spans", "clickhouse eval_scores", "clickhouse conversation_steps"))
    here.ask("DELETE", f"/calls/{ids[0]}")
    settle()
    assert rows_of_project(there.project_id) == before
    assert not marks(there) and {c for _, c in marks(here)} == {ids[0]}
    assert not calls_of(here)
    send_trace(there, external_id, trace, spans=4)  # and it still receives what is sent to it
    assert one("SELECT count(*) FROM spans WHERE project_id = :p AND call_log_id = :c", p=there.project_id, c=ids[1]) == 4


def test_a_conversation_id_of_another_project_is_not_found(client):  # noqa: F811
    here, there = Shop(client), Shop(client)
    call = there.conv()
    here.ask("DELETE", f"/calls/{call}", status=404)
    with session_scope() as db:
        assert deletion.committed(db, here.project_id, [call], reason="user").refs == []
    assert [c for c, _, _ in calls_of(there)] == [call]


def test_two_platforms_with_one_id_are_deleted_apart(shop):  # noqa: F811
    external_id, trace = f"1001-{secrets.token_hex(4)}", secrets.token_hex(16)
    agent, hook = bolna_agent(shop)
    mine = vapi_stored(shop, external_id, vapi_messages())
    body = bolna_payload(agent, bolna_execution(external_id))
    assert shop.client.post(hook, json=body).json()["stored"]
    send_trace(shop, external_id, trace)  # nobody can tell whose it is: a conversation of its own
    assert [s for _, s, _ in calls_of(shop)] == ["vapi", "bolna", "otel"]
    pg("UPDATE raw_payloads SET refs = refs || CAST(:e AS text) WHERE project_id = :p AND source = 'otel'", e=external_id, p=shop.project_id)  # as one that names its session
    kept = {source: uri for source, uri in originals(shop)}
    shop.ask("DELETE", f"/calls/{mine}")
    settle()
    assert [s for _, s, _ in calls_of(shop)] == ["bolna", "otel"]
    assert {source for source, _ in marks(shop)} == {"vapi"}
    assert {source for source, _ in originals(shop)} == {"bolna", "otel"} and all(Path(kept[s]).exists() for s in ("bolna", "otel"))
    assert not Path(kept["vapi"]).exists()

    assert vapi(shop, vapi_report(external_id, vapi_messages())).json() == {"ignored": "deleted"}
    assert shop.client.post(hook, json=body).status_code == 200
    assert [s for _, s, _ in calls_of(shop)] == ["bolna", "otel"]


def test_a_trace_shared_with_another_conversation_stays_open_for_that_one(shop):  # noqa: F811
    trace, (mine, theirs) = secrets.token_hex(16), (f"a-{secrets.token_hex(4)}", f"b-{secrets.token_hex(4)}")
    send_trace(shop, mine, trace)
    other = shop.conv(external_id=theirs)
    pg("UPDATE spans SET call_log_id = :c WHERE project_id = :p AND trace_id = :t AND span_id = :s", c=other, p=shop.project_id, t=trace, s=f"{3:016x}")
    call = calls_of(shop)[0][0]
    shop.ask("DELETE", f"/calls/{call}")
    settle()
    assert [i for i, _, _ in calls_of(shop)] == [other]
    assert pg("SELECT span_id FROM spans WHERE trace_id = :t AND project_id = :p", t=trace, p=shop.project_id) == [(f"{3:016x}",)]
    assert one("SELECT count(*) FROM deleted_conversations WHERE project_id = :p", p=shop.project_id) == 1  # its id, not the trace
    send_trace(shop, theirs, trace, spans=4)
    assert one("SELECT count(*) FROM spans WHERE call_log_id = :c", c=other) == 4


def test_an_original_that_holds_several_conversations_goes_for_all_and_they_stay(shop):  # noqa: F811
    """Accepted (docs/backend/app/deletion.md): the others can no longer be read again from it."""
    (a, b), (one_, two) = (f"a-{secrets.token_hex(4)}", f"b-{secrets.token_hex(4)}"), (secrets.token_hex(16), secrets.token_hex(16))
    first, second = json.loads(otlp_json(a, one_)), json.loads(otlp_json(b, two))
    body = json.dumps({"resourceSpans": first["resourceSpans"] + second["resourceSpans"]})
    assert shop.client.post("/v1/traces", content=body, headers={**shop.headers, "Content-Type": "application/json"}).status_code == 200
    [(source, uri)] = originals(shop)
    (mine, _, _), (other, _, _) = calls_of(shop)
    before = shop.get(other)["transcript"]
    shop.ask("DELETE", f"/calls/{mine}")
    settle()
    assert source == "otel" and not Path(uri).exists() and not originals(shop, "deleted")
    assert [c for c, _, _ in calls_of(shop)] == [other] and shop.get(other)["transcript"] == before


def test_a_traces_original_goes_although_a_platform_sent_the_conversation(shop):  # noqa: F811
    external_id = f"both-{secrets.token_hex(4)}"
    call = vapi_stored(shop, external_id, vapi_messages())
    send_trace(shop, external_id, secrets.token_hex(16))
    assert {s for s, _ in originals(shop)} == {"vapi", "otel"}
    files = [Path(u) for _, u in originals(shop)]
    assert all(f.exists() for f in files)
    shop.ask("DELETE", f"/calls/{call}")
    settle()
    assert not any(f.exists() for f in files) and not originals(shop, "deleted", "stored")


# a trace that moves to the conversation it belongs to


def test_a_merge_keeps_what_people_added_and_refuses_nothing(shop):  # noqa: F811
    from app import memory

    trace, session, phrase = secrets.token_hex(16), f"s-{secrets.token_hex(4)}", f"zebra-{secrets.token_hex(6)}"
    send_trace(shop, "", trace)  # no session id yet: a conversation of its own
    [(alone, _, _)] = calls_of(shop)
    agent = shop.agent("Asha")
    pg("UPDATE call_logs SET agent_id = :a WHERE id = :c", a=agent, c=alone)
    label = a_label(shop, alone, shop.metric("Labelled"), phrase)
    shop.ask("POST", f"/calls/{alone}/sme", json={"reason": f"It said {phrase}."}, headers=shop.person("expert@example.test"))
    with session_scope() as db:
        asyncio.run(memory.optimize(db, shop.project_id, agent, LLMConfig("mock", "mock")))
        check = memory.expert_checks(db, db.get_one(CallLog, alone))[0].id
        sim = SimRun(project_id=shop.project_id, agent_id=agent, scenario=phrase, source_call_id=alone)
        db.add(sim)
        db.flush()
        sim_id = sim.id

    def added() -> list:
        return [tuple(r) for q, i in (("SELECT comment, pinned_text, archived_at, archived_reason FROM human_labels WHERE id = :i", label),
                                      ("SELECT text, enabled, note_ids::text FROM memories WHERE project_id = :i", shop.project_id),
                                      ("SELECT status, scenario, source_call_id FROM sim_runs WHERE id = :i", sim_id),
                                      ("SELECT name, prompt, enabled, archived_at FROM metrics WHERE id = :i", check)) for r in pg(q, i=i)]

    before, kept = added(), originals(shop)
    send_trace(shop, session, trace, spans=4)
    [(there, _, external_id)] = calls_of(shop)
    assert there != alone and external_id == session
    assert added() == before and phrase in str(before)
    assert not marks(shop) and set(kept) <= set(originals(shop)) and all(Path(u).exists() for _, u in kept)
    settle()
    send_trace(shop, "", trace, spans=5)  # a later batch without the session id
    assert one("SELECT count(*) FROM spans WHERE call_log_id = :c", c=there) == 5


# it stays deleted


def test_nothing_that_arrives_later_brings_it_back_and_an_admin_does(shop):  # noqa: F811
    external_id, trace, phrase = f"gone-{secrets.token_hex(4)}", secrets.token_hex(16), f"zebra-{secrets.token_hex(6)}"
    turns = [{"role": "user", "content": phrase, "start_time": 0, "end_time": 1}]
    call = shop.added(turns, external_id, evaluate=False)
    send_trace(shop, external_id, trace)
    [(source, uri)] = [o for o in originals(shop) if o[0] == "api"]
    saved = Path(uri).read_bytes()
    shop.ask("DELETE", f"/calls/{call}")
    settle()

    for via in ("webhook", "sync", "pull", "otel", "reparse"):
        for sent_by in ("api", "otel"):
            with session_scope() as db:
                got = ingestion.ingest_canonical(db, shop.project_id, conversation(said(*SPOKEN), external_id, source_type=sent_by), via=via, by=None, policy_version=None)
                assert (got.outcome, got.call) == ("rejected", None), (via, sent_by)
    send_trace(shop, "", trace)  # a later batch that does not name the conversation
    send_trace(shop, external_id, secrets.token_hex(16))
    # an original that a restored folder and table bring back
    Path(uri).write_bytes(saved)
    pg("INSERT INTO raw_payloads (project_id, source, format, refs, status, note, sha256, size, uri, received_at) VALUES (:p, :s, 'calls_add', :r, 'received', '', 'x', 1, "
       ":u, now() - interval '1 hour')", p=shop.project_id, s=source, r=[external_id], u=uri)
    with session_scope() as db:
        ingestion.replay_unstored(db)
    # and jobs of a queue that is older than the deletion
    with session_scope() as db:
        for task in ("score_conversation", "fetch_recording", "finish_elevenlabs"):
            jobs.enqueue(db, task, call_id=call)
        jobs.enqueue(db, "transcribe", call_id=call, evaluate=True)
    settle()
    assert not calls_of(shop)
    pg("DELETE FROM raw_payloads WHERE project_id = :p AND note LIKE '%deleted%'", p=shop.project_id)
    Path(uri).unlink(missing_ok=True)
    assert not leftovers(phrase)

    again = shop.added(turns, external_id, evaluate=False)
    assert again != call and shop.get(again)["transcript"][0]["content"] == phrase
    send_trace(shop, external_id, secrets.token_hex(16))
    assert [(i, e) for i, _, e in calls_of(shop)] == [(again, external_id)]


def test_a_job_that_runs_after_the_conversation_was_uploaded_again_leaves_the_new_one(shop):  # noqa: F811
    """The upload takes the marks away, and the job finds only its lock."""
    external_id = f"back-{secrets.token_hex(4)}"
    turns = [{"role": "user", "content": "Hello.", "start_time": 0, "end_time": 1}]
    old = shop.added(turns, external_id, evaluate=False)
    shop.ask("DELETE", f"/calls/{old}")
    mark = one("SELECT id FROM deleted_conversations WHERE conversation_id = :c", c=old)
    settle()
    path = recorded(old)
    new = shop.added(turns, external_id, evaluate=False)
    kept = recorded(new)
    assert not one("SELECT count(*) FROM deleted_conversations WHERE project_id = :p", p=shop.project_id)
    with session_scope() as db:
        jobs.enqueue(db, "purge_conversation", lock=f"conv:{old}", deleted_id=mark)
    settle()
    assert not path.exists() and kept.exists() and shop.get(new)["transcript"]


def test_a_mark_that_names_a_living_conversation_removes_nothing(shop):  # noqa: F811
    """After a restored backup an id can be given out again."""
    call = shop.conv()
    path = recorded(call)
    before = rows_of_project(shop.project_id)
    pg("INSERT INTO deleted_conversations (project_id, source, external_id_sha256, conversation_id, started_at, reason) SELECT project_id, 'api', 'x', id, started_at, "
       "'user' FROM call_logs WHERE id = :c", c=call)
    with session_scope() as db:
        assert deletion.purge(db, shop.project_id, [call]) == 0
    pg("UPDATE deleted_conversations SET files_removed_at = now() WHERE conversation_id = :c", c=call)
    with session_scope() as db:
        retention.purge_deleted(db)
    assert path.exists() and rows_of_project(shop.project_id) == before


# the copies


def recorded(call: int, name: str = "") -> Path:
    path = Path(settings.recordings_dir) / f"call-{call}-{name or secrets.token_hex(4)}.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(wav())
    return path


def test_an_experts_check_is_blanked_everywhere_and_counts_for_nobody(shop):  # noqa: F811
    from app import memory

    agent, phrase = shop.agent("Asha"), f"zebra-{secrets.token_hex(6)}"
    call, other = shop.conv(agent_id=agent), shop.conv(agent_id=agent)
    shop.ask("POST", f"/calls/{call}/sme", json={"reason": f"It said {phrase}."}, headers=shop.person("expert@example.test"))
    with session_scope() as db:
        [check] = memory.expert_checks(db, db.get_one(CallLog, call))
        check.role = "deciding"  # a person's choice: its fail then fails the conversation
        metric = check.id
        finding = memory.note_finding(db, check)
        db.add(Issue(project_id=shop.project_id, agent_id=agent, title=finding["title"], cause=finding["cause"], metric_id=metric, metric_name=check.name,
                     evidence=[{"call_id": other, "quote": "theirs", "metrics": [check.name, "Tone"]}]))
        db.add(SimRun(project_id=shop.project_id, agent_id=agent, status="done", log=[{"at": "now", "text": f"Failed: Tone, {check.name}"}]))
    for version in (2, 3):
        shop.ask("PATCH", f"/metrics/{metric}", json={"description": f"{phrase} again"} if version == 2 else {"prompt": f"Not {phrase}? {{{{transcript}}}}"})
    shop.plant(other, metric, "fail")
    with session_scope() as db:
        asyncio.run(memory.optimize(db, shop.project_id, agent, LLMConfig("mock", "mock")))
    assert pg("SELECT 1 FROM memories WHERE project_id = :p AND enabled AND text LIKE :w", p=shop.project_id, w=f"%{phrase}%")
    assert one("SELECT success FROM call_logs WHERE id = :c", c=other) is False
    assert in_clickhouse(phrase)

    shop.ask("DELETE", f"/calls/{call}")
    assert not in_postgres(phrase)
    settle()
    assert not leftovers(phrase, hidden=True)
    m = pg("SELECT archived_at, enabled FROM metrics WHERE id = :m", m=metric)[0]
    assert m.archived_at and not m.enabled
    assert one("SELECT count(*) FROM metric_versions WHERE metric_id = :m", m=metric) >= 3
    assert one("SELECT count(DISTINCT snapshot->>'prompt') FROM metric_versions WHERE metric_id = :m", m=metric) == 2  # versions still differ where they did
    assert one("SELECT success FROM call_logs WHERE id = :c", c=other) is not False
    assert len(shop.get(other)["transcript"]) == 2
    [cited] = pg("SELECT metrics FROM issue_conversations WHERE conversation_id = :c", c=other)[0]
    assert cited[1] == "Tone" and "was deleted" in cited[0]
    assert not pg("SELECT 1 FROM memories WHERE project_id = :p AND enabled", p=shop.project_id)


def test_only_the_checks_of_the_deleted_conversation_are_renamed(shop):  # noqa: F811
    """Checks are named after their notes, so two can have one name, and one name can be the beginning of another."""
    from app import memory

    agent = shop.agent("Asha")
    said = {"a": "Unique words", "b": "The agent was rude", "c": "The agent was rude", "d": "Unique words were said"}
    calls, names = {k: shop.conv(agent_id=agent) for k in said}, {}
    for k, reason in said.items():
        shop.ask("POST", f"/calls/{calls[k]}/sme", json={"reason": reason}, headers=shop.person("expert@example.test"))
        with session_scope() as db:
            [check] = memory.expert_checks(db, db.get_one(CallLog, calls[k]))
            names[k] = check.name
    witness = shop.conv(agent_id=agent)
    with session_scope() as db:
        issue = Issue(project_id=shop.project_id, agent_id=agent, title="T", cause="c", metric_name=names["c"],
                      evidence=[{"call_id": witness, "quote": "q", "metrics": [names["a"], names["b"], names["d"]]}])
        sim = SimRun(project_id=shop.project_id, agent_id=agent, status="done", log=[{"at": "now", "text": f"Failed: {names['d']}, {names['b']}"}])
        db.add_all([issue, sim])
        db.flush()
        issue_id, sim_id = issue.id, sim.id
    for k in ("a", "b"):
        shop.ask("DELETE", f"/calls/{calls[k]}")
    with session_scope() as db:
        issue, sim = db.get_one(Issue, issue_id), db.get_one(SimRun, sim_id)
        renamed, same, longer = issue.evidence[0]["metrics"]
        assert "was deleted" in renamed and (same, longer) == (names["b"], names["d"])
        assert issue.metric_name == names["c"] and sim.log[0]["text"] == f"Failed: {names['d']}, {names['b']}"
    shop.ask("DELETE", f"/calls/{calls['c']}")  # the last one of that name
    assert not in_postgres(names["c"])


def test_an_analysis_keeps_what_the_other_conversations_said(shop):  # noqa: F811
    call, other = shop.conv(), shop.conv()

    def result(of: int, words: str) -> dict:
        return {"call_id": of, "metric": "M", "check_really_failed": True, "cause": "prompt", "runner_up": None, "evidence": words, "evidence_verified": True,
                "reason": f"because {words}", "next_step": f"fix {words}", "error": ""}

    def cause(top: dict) -> dict:
        return {**{k: top[k] for k in ("cause", "runner_up", "reason", "evidence", "evidence_verified", "next_step")}, "results": [result(call, "mine"), result(other, "theirs")],
                "model": "mock", "analysed_at": "2026-12-01T00:00:00+00:00", "review": None, "past_reviews": []}

    with session_scope() as db:
        agent = shop.agent("Asha")
        both = [{"call_id": str(call), "quote": "mine"}, {"call_id": other, "quote": "theirs"}]
        made = [Issue(project_id=shop.project_id, agent_id=agent, title="T", cause=c, evidence=both, root_cause=cause(result(of, w)))
                for c, of, w in (("a", call, "mine"), ("b", other, "theirs"))]
        db.add_all(made)
        db.flush()
        a, b = [i.id for i in made]
    at = pg("SELECT id, updated_at FROM issues WHERE id IN (:a, :b) ORDER BY id", a=a, b=b)
    shop.ask("DELETE", f"/calls/{call}")
    with session_scope() as db:
        first, second = db.get_one(Issue, a), db.get_one(Issue, b)
        assert [e["quote"] for e in first.evidence] == [e["quote"] for e in second.evidence] == ["theirs"]
        assert (first.root_cause["evidence"], first.root_cause["reason"], first.root_cause["cause"]) == ("", "", "prompt")
        assert second.root_cause["evidence"] == "theirs" and [r["call_id"] for r in second.root_cause["results"]] == [other]
    assert pg("SELECT id, updated_at FROM issues WHERE id IN (:a, :b) ORDER BY id", a=a, b=b) == at  # the loop reads it as a release's time


def test_an_analysis_loses_every_quote_and_snippet_it_cites(shop):  # noqa: F811
    call, other = shop.conv(), shop.conv()
    cited = {"source": "transcript", "ref": str(call), "quote": "my words", "start_line": 1, "end_line": 1, "snippet": "caller: my words", "verified": True}
    analysis = {"cause": "not_followed", "runner_up": None, "reason": "r", "evidence": "", "evidence_verified": False, "next_step": "", "model": "mock",
                "results": [{"call_id": of, "metric": "M", "check_really_failed": True, "cause": "not_followed", "runner_up": None, "evidence": "",
                             "evidence_verified": False, "reason": "r", "next_step": "", "error": ""} for of in (call, other)],
                "analysed_at": "2026-12-01T00:00:00+00:00", "review": None, "past_reviews": [], "category": "prompt", "citations": [cited]}
    with session_scope() as db:
        issue = Issue(project_id=shop.project_id, agent_id=shop.agent("Asha"), title="T", cause="c", evidence=[{"call_id": other, "quote": "theirs"}], root_cause=analysis)
        db.add(issue)
        db.flush()
        issue_id = issue.id
    shop.ask("DELETE", f"/calls/{call}")
    with session_scope() as db:
        found = db.get_one(Issue, issue_id).root_cause
        assert found["citations"] == [] and "my words" not in json.dumps(found) and found["category"] == "prompt"


def test_a_citation_of_a_conversation_that_became_another_points_at_that_one(shop):  # noqa: F811
    gone, kept = shop.conv(), shop.conv()
    cited = [{"source": source, "ref": str(gone), "quote": "q", "start_line": 1, "end_line": 1, "snippet": "q", "verified": True} for source in ("transcript", "code")]
    analysis = {"results": [{"call_id": gone}], "citations": cited}
    with session_scope() as db:
        issue = Issue(project_id=shop.project_id, agent_id=shop.agent("Asha"), title="T", cause="c", evidence=[{"call_id": gone, "quote": "q"}], root_cause=analysis)
        db.add(issue)
        db.flush()
        deletion._hand_over_citations(db, shop.project_id, gone, kept)
        assert [c["ref"] for c in issue.root_cause["citations"]] == [str(kept), str(gone)]
        db.delete(issue)


def test_an_issue_loses_its_title_with_the_only_conversation_it_cites(shop):  # noqa: F811
    call, other = shop.conv(), shop.conv()
    with session_scope() as db:
        made = [Issue(project_id=shop.project_id, agent_id=shop.agent("Asha"), title=title, cause=cause, evidence=[])
                for title, cause in (("Zebra was refused a refund", "solo"), ("Refunds are refused", "shared"))]
        db.add_all(made)
        db.flush()
        for issue, cited in zip(made, ([call], [call, other])):
            evidence.add_evidence(db, issue.id, [{"call_id": c, "quote": "word", "span": "", "note": "", "metrics": []} for c in cited])
        solo, shared = (i.id for i in made)
    shop.ask("DELETE", f"/calls/{call}")
    assert pg("SELECT title FROM issues WHERE id IN (:a, :b) ORDER BY id", a=solo, b=shared) == [("",), ("Refunds are refused",)]


def test_what_a_running_session_writes_back_is_taken_out_again(shop):  # noqa: F811
    """The loop reads an issue's list, works for minutes, and saves the whole list."""
    call, other = shop.conv(), shop.conv()
    with session_scope() as db:
        issue = Issue(project_id=shop.project_id, agent_id=shop.agent("Asha"), title="T", cause="c", evidence=[{"call_id": call, "quote": "mine"}])
        db.add(issue)
        db.flush()
        issue_id = issue.id
    with session_scope() as db:
        held = db.get_one(Issue, issue_id)
        have = evidence.entries(held)
        shop.ask("DELETE", f"/calls/{call}")
        evidence.set_entries(held, [*have, {"call_id": other, "quote": "theirs"}])
    assert "mine" not in one("SELECT evidence::text FROM issues WHERE id = :i", i=issue_id)
    settle()
    assert [e["quote"] for e in one("SELECT evidence FROM issues WHERE id = :i", i=issue_id)] == ["theirs"]


def test_a_map_of_topics_keeps_what_others_still_say(shop):  # noqa: F811
    call, other = shop.conv(), shop.conv()
    facet = one("INSERT INTO insight_facets (project_id, key, name, instruction, kind, auto, created_at) VALUES (:p, 'w', 'W', '', 'custom', false, now()) RETURNING id",
                p=shop.project_id)
    for c, words in ((call, "Zebra parking permit"), (other, "Lost parking card")):
        pg("INSERT INTO insight_items (project_id, facet_id, call_log_id, text, source_hash, model, created_at, updated_at) VALUES (:p, :f, :c, :t, '', '', now(), now())",
           p=shop.project_id, f=facet, c=c, t=words)
    groups = [{"no": 1, "keywords": ["zebra", "parking"], "name": "Parking", "samples": ["Zebra parking permit", "Lost parking card"],
               "subs": [{"no": 1, "keywords": ["permit", "card"], "name": ""}]}]
    pg("INSERT INTO insight_maps (project_id, facet_id, model, item_count, groups, loose_below, none_below, named_by, arrays, built_at) VALUES "
       "(:p, :f, 'hash', 2, CAST(:g AS json), 0, 0, '', '', now())", p=shop.project_id, f=facet, g=json.dumps(groups))
    shop.ask("DELETE", f"/calls/{call}")
    [now] = one("SELECT groups FROM insight_maps WHERE facet_id = :f", f=facet)
    assert (now["name"], now["keywords"], now["samples"], now["subs"][0]["keywords"]) == ("Parking", ["parking"], ["Lost parking card"], ["card"])


def test_a_test_call_that_waits_is_not_placed_without_its_brief(shop):  # noqa: F811
    call, agent = shop.conv(), shop.agent("Asha")
    made = {s: one("INSERT INTO sim_runs (project_id, agent_id, environment, purpose, scenario, script, variables, source_call_id, status, log, external_id, error, created_at) "
                   "VALUES (:p, :a, 'uat', 'uat', 'words', '[\"words\"]', '{}', :c, :s, '[]', '', '', now()) RETURNING id", p=shop.project_id, a=agent, c=call, s=s)
            for s in ("queued", "done")}
    shop.ask("DELETE", f"/calls/{call}")
    rows = {i: tuple(r) for i, *r in pg("SELECT id, status, scenario, error FROM sim_runs WHERE project_id = :p", p=shop.project_id)}
    assert rows == {made["queued"]: ("failed", "", deletion.SOURCE_DELETED), made["done"]: ("done", "", "")}


# files


def test_a_recording_is_found_by_its_name_and_no_others_is(shop):  # noqa: F811
    calls = sorted(shop.conv() for _ in range(2))
    mine, others = recorded(calls[0]), [recorded(calls[1]), recorded(int(f"{calls[0]}1")), recorded(int(f"1{calls[0]}"))]
    pg("UPDATE call_logs SET recording_path = '' WHERE id = :c", c=calls[0])  # what the row says does not matter
    shop.ask("DELETE", f"/calls/{calls[0]}")
    settle()
    assert not mine.exists() and all(p.exists() for p in others)


def test_a_recording_that_another_conversation_uses_stays(shop):  # noqa: F811
    call, other = shop.conv(), shop.conv()
    shared, own = recorded(call), recorded(call)
    pg("UPDATE call_logs SET recording_path = :r WHERE id = :c", r=str(shared), c=other)
    shop.ask("DELETE", f"/calls/{call}")
    settle()
    assert shared.exists() and not own.exists()


def test_recordings_in_a_bucket(shop, monkeypatch, tmp_path):  # noqa: F811
    from fake_s3 import KEY_ID, SECRET, FakeS3

    server = FakeS3()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    options = recording_store.S3Options(endpoint_url=server.url, region="us-east-1", access_key_id=KEY_ID, secret_access_key=SECRET)
    store = recording_store.S3Store("test-bucket", "recordings", options=options, cache=recording_store.DiskCache(tmp_path / "cache", 10**9))
    monkeypatch.setattr(recording_store, "_store", store)
    try:
        call, other = shop.conv(), shop.conv()
        uri = store.put(shop.project_id, call, wav())
        orphan = store.put(shop.project_id, call, wav())  # its row never pointed at it
        kept = [store.put(shop.project_id, other, wav()), store.put(shop.project_id + 1, call, wav()), store.put(shop.project_id, int(f"{call}0"), wav())]
        cached = store.local_path(orphan)
        pg("UPDATE call_logs SET recording_path = :u WHERE id = :c", u=uri, c=call)
        server.fail = [("DELETE", 403, "AccessDenied")] * 2  # at the request, and at the job's first try
        shop.ask("DELETE", f"/calls/{call}")
        settle()
        assert not store.exists(uri) and not store.exists(orphan) and not cached.exists()
        assert all(store.exists(u) for u in kept)
        assert one("SELECT bool_and(files_removed_at IS NOT NULL AND purged_at IS NOT NULL) FROM deleted_conversations WHERE conversation_id = :c", c=call)
    finally:
        server.shutdown()


def test_a_file_that_cannot_be_removed_is_not_called_removed(shop, monkeypatch):  # noqa: F811
    call = shop.conv()
    recorded(call)

    def refuse(self, uri):
        raise PermissionError(uri)

    with monkeypatch.context() as m:
        m.setattr(recording_store.LocalStore, "delete", refuse)
        shop.ask("DELETE", f"/calls/{call}")
        settle()
        where = "FROM deleted_conversations WHERE conversation_id = :c"
        assert one(f"SELECT count(files_removed_at) + count(purged_at) {where}", c=call) == 0
        pg("UPDATE deleted_conversations SET deleted_at = now() - interval '2 days' WHERE conversation_id = :c", c=call)
        with session_scope() as db:
            retention.purge_deleted(db)  # the bytes in ClickHouse do not wait for the file for ever
        assert one(f"SELECT bool_and(purged_at IS NOT NULL AND files_removed_at IS NULL) {where}", c=call)
    with session_scope() as db:
        assert retention.purge_left(db) >= 1
    assert one(f"SELECT bool_and(files_removed_at IS NOT NULL) {where}", c=call)


# the job


def test_one_job_settles_every_mark(shop):  # noqa: F811
    external_id = f"many-{secrets.token_hex(4)}"
    call = vapi_stored(shop, external_id, vapi_messages())
    for _ in range(3):
        send_trace(shop, external_id, secrets.token_hex(16))
    shop.ask("DELETE", f"/calls/{call}")
    assert one("SELECT count(*) FROM deleted_conversations WHERE conversation_id = :c", c=call) == 5  # vapi, otel and three traces
    settle()
    assert one("SELECT count(*) FROM procrastinate_jobs WHERE task_name = 'purge_conversation' AND lock = :l", l=f"conv:{call}") == 1
    assert one("SELECT count(*) FROM deleted_conversations WHERE conversation_id = :c AND files_removed_at IS NOT NULL AND purged_at IS NOT NULL", c=call) == 5


def test_the_job_is_in_the_same_transaction(shop):  # noqa: F811
    call = shop.conv()
    before = rows_of_project(shop.project_id)
    with session_scope() as db:
        deletion.remove(db, shop.project_id, [call], reason="user")
        db.rollback()
    assert rows_of_project(shop.project_id) == before
    assert not marks(shop) and not one("SELECT count(*) FROM procrastinate_jobs WHERE lock = :l", l=f"conv:{call}")


def test_a_deadlock_begins_the_deletion_again(shop, monkeypatch):  # noqa: F811
    from sqlalchemy.exc import OperationalError

    class Deadlock(Exception):
        sqlstate = "40P01"

    call, real, tries = shop.conv(), deletion._forget_copies, []

    def once(*args, **kwargs):
        tries.append(1)
        if len(tries) == 1:
            raise OperationalError("DELETE", {}, Deadlock())
        return real(*args, **kwargs)

    monkeypatch.setattr(deletion, "_forget_copies", once)
    shop.ask("DELETE", f"/calls/{call}")
    assert len(tries) == 2 and not calls_of(shop) and len(marks(shop)) == 1


def test_an_erase_marks_only_what_it_covered(shop, monkeypatch):  # noqa: F811
    from app import analytics_store

    first, second = shop.conv(), shop.conv()
    real = analytics_store.purge_partitions

    def another_meanwhile(months, halt=None):
        if not marks(shop) & {("api", second)}:
            with session_scope() as db:
                deletion.clear(deletion.committed(db, shop.project_id, [second], reason="retention"))
                deletion.purge(db, shop.project_id, [second])
        return real(months, halt)

    with session_scope() as db:
        deletion.clear(deletion.committed(db, shop.project_id, [first], reason="retention"))
        deletion.purge(db, shop.project_id, [first])
        monkeypatch.setattr(analytics_store, "purge_partitions", another_meanwhile)
        retention.purge_deleted(db)
    done = dict(tuple(r) for r in pg("SELECT conversation_id, purged_at IS NOT NULL FROM deleted_conversations WHERE project_id = :p", p=shop.project_id))
    assert done == {first: True, second: False}


def test_a_queue_that_was_emptied_is_made_up_for_at_night(shop, monkeypatch):  # noqa: F811
    """restore.py empties the queue of a backup, and with it the jobs of its unfinished deletions."""
    phrase = f"zebra-{secrets.token_hex(6)}"
    call = shop.conv(None, ("user", phrase))
    path = recorded(call, phrase)
    monkeypatch.setattr(jobs, "enqueue", lambda *a, **k: True)
    with clickhouse_down():
        with session_scope() as db:
            deletion.committed(db, shop.project_id, [call], reason="user")
    assert path.exists() and in_clickhouse(phrase)
    for step in ("purge_left", "purge_deleted"):
        with session_scope() as db:
            getattr(retention, step)(db)
    assert not leftovers(phrase, hidden=True)


def test_logs_hold_no_words_and_no_external_id(shop, caplog):  # noqa: F811
    phrase = f"zebra-{secrets.token_hex(6)}"
    call = shop.added([{"role": "user", "content": phrase, "start_time": 0, "end_time": 1}], f"id-{phrase}", evaluate=False)
    recorded(call)
    caplog.set_level("DEBUG", logger="app")
    with clickhouse_down() as proxy:
        shop.ask("DELETE", f"/calls/{call}")
        proxy.start()
    settle()
    assert str(call) in caplog.text and phrase not in caplog.text
    assert not pg("SELECT 1 FROM procrastinate_jobs WHERE args::text LIKE :w", w=f"%{phrase}%")


def test_a_viewer_cannot_delete(shop):  # noqa: F811
    call = shop.conv()
    shop.ask("DELETE", f"/calls/{call}", headers=shop.person("viewer@example.test", role="viewer"), status=403)
    assert calls_of(shop) and not marks(shop)
