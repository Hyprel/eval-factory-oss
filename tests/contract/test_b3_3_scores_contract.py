# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B3-3 `eval_scores`, run kinds, versions, undecidable results and the stored channel (bucket3-contract.md §2.8, §4.5, §5, §9.4
and §13 items 1-3 and 13). Restating stays PR #113's. A rescore's own run needs `eval/engine.py`: see the engine file."""
import json
import secrets
import time
from datetime import datetime, timedelta, timezone

import pytest
from background import worker  # noqa: F401
from test_b2_1_ops_contract import legacy_insert, metric as legacy_metric, score as legacy_score
from test_b2_1_support import BACKEND, PREVIOUS_HEAD, ch, client, stores  # noqa: F401
from test_b2_4a_support import calls, run_pull, source
from test_b3_3_support import (B2_5_HEAD, Judge, Project, answers_turns, channels_of, code_rows, default_judge, draft_beside, old_agent, one, openai_judge,
                               platform_call, result_of, results_as, scores_of, settle, sql, stand_in_judge, turns, undecidable, use_openai,
                               versions_of)

QUOTES = "Array(Tuple(role String, source String, step_idx Nullable(UInt32), quote String, match String, timestamp String, field String))"
PROOF = {"role": "violating", "source": "tool", "step_idx": 1, "quote": "refund done", "match": "exact", "timestamp": "00:02",
         "field": "refund_amount"}
LOOKED_UP = [{"name": "lookup", "args": {"query": "refund"}, "result": "found"}]


def with_proof(result: dict, data: dict) -> None:
    result["evidence"] = [dict(PROOF), {"quote": "bare"}]
    result["details"] = {**result["details"], "tools": LOOKED_UP}


def test_01_the_table_has_the_run_columns_the_key_and_the_constraints(client):
    t = Project(client)
    mid = t.code_metric("Greets", "A")
    call_id = t.scored(turns("All good."))
    columns = {r["name"]: r["type"] for r in ch("SELECT name, type FROM system.columns WHERE database = currentDatabase() AND table = 'eval_scores'")}
    assert columns.get("run_kind") == "LowCardinality(String)", columns
    assert (columns["run_id"], columns["run_scope_id"], columns["role"], columns["tools"]) == ("UInt64", "UInt64", "LowCardinality(String)", "String"), columns
    assert columns["quotes"] == QUOTES, columns["quotes"]
    key = ch("SELECT sorting_key FROM system.tables WHERE database = currentDatabase() AND name = 'eval_scores'")[0]["sorting_key"]
    assert key == ("project_id, toDate(conversation_started_at), conversation_id, metric_id, scoring_version, run_scope_id, "
                   "target_step_idx, target_span_id")

    def copy(replace: str) -> None:
        # the row is picked in a subquery: a WHERE beside REPLACE would read the replaced values
        picked = f"project_id = {t.project_id} AND conversation_id = {call_id} AND metric_id = {mid} AND run_scope_id = 0"
        ch(f"INSERT INTO eval_scores SELECT * REPLACE ({replace}) FROM (SELECT * FROM eval_scores WHERE {picked} LIMIT 1)")

    for refused in ("'draft' AS run_kind", "'calibration' AS run_kind", "'replay' AS run_kind", "toUInt64(5) AS run_scope_id",
                    "'bogus' AS run_kind", "'rescore' AS run_kind, run_id AS run_scope_id",
                    "'draft' AS run_kind, run_id + 1 AS run_scope_id", "'draft' AS run_kind, toUInt64(0) AS run_id, toUInt64(0) AS run_scope_id"):
        try:
            copy(refused)
        except RuntimeError as exc:
            assert "VIOLATED_CONSTRAINT" in str(exc) or "Constraint" in str(exc), str(exc)[:300]
        else:
            raise AssertionError(f"ClickHouse took a row with {refused}")
    copy("'draft' AS run_kind, run_id AS run_scope_id")
    copy("'rescore' AS run_kind")


def test_03_a_live_row_says_its_run_its_role_and_its_quotes(client):
    t = Project(client)
    deciding = t.code_metric("Greets", "A")
    watched = t.code_metric("Closes", "B")
    t.deciding(deciding)
    call_id = t.scored(turns("All good."))
    rows = {r["metric_id"]: r for r in scores_of(t.project_id, call_id)}
    assert set(rows) == {deciding, watched}, rows
    assert (rows[deciding]["role"], rows[watched]["role"]) == ("deciding", "observational")
    for r in rows.values():
        assert (r["run_kind"], r["run_scope_id"], r["tools"]) == ("live", 0, "[]"), r
        assert one("SELECT kind FROM eval_runs WHERE id = :i AND project_id = :p", i=r["run_id"], p=t.project_id) == "live", r
    assert rows[deciding]["quotes"] == [{"role": "supporting", "source": "step", "step_idx": None, "quote": "quote for A",
                                         "match": "none", "timestamp": "00:00", "field": ""}], rows[deciding]["quotes"]


def test_04_the_quotes_and_tools_of_a_result_are_stored_as_given(client, monkeypatch):
    results_as(monkeypatch, with_proof)
    t = Project(client)
    mid = t.code_metric("Greets", "A")
    call_id = t.scored(turns("All good."))
    [row] = scores_of(t.project_id, call_id, mid)
    assert row["quotes"] == [PROOF, {"role": "supporting", "source": "step", "step_idx": None, "quote": "bare", "match": "none", "timestamp": "",
                                     "field": ""}]
    assert json.loads(row["tools"]) == LOOKED_UP, row["tools"]
    answered = result_of(t.call(call_id), mid)["evidence"]
    assert [(e["quote"], e.get("field") or "") for e in answered] == [("refund done", "refund_amount"), ("bare", "")], answered


def test_04b_a_conversation_may_answer_the_new_evidence_keys(client, monkeypatch):
    """§4.5 item 2: `ScoreEvidence` declares `role`, `source`, `step_idx`, `match` and `field`, all optional."""
    import response_check
    from app.models import ScoreEvidence

    assert response_check.check(ScoreEvidence, json.dumps(PROOF).encode()) == []
    assert response_check.check(ScoreEvidence, json.dumps({**PROOF, "source": "knowledge:7", "step_idx": None}).encode()) == []
    assert response_check.check(ScoreEvidence, b"{}") == [], "every key is optional"
    results_as(monkeypatch, lambda result, data: result.update(evidence=[dict(PROOF), {"quote": "bare"}]))
    t = Project(client)
    mid = t.code_metric("Greets", "A")
    call_id = t.scored(turns("All good."))
    assert [e["quote"] for e in result_of(t.call(call_id), mid)["evidence"]] == ["refund done", "bare"]


def test_05_the_backfill_writes_rescore_rows_under_a_manual_run(stores):
    stores.upgrade_to(PREVIOUS_HEAD)
    project_id = stores.project()
    mid = legacy_metric(stores, project_id, "passes")
    call_id = legacy_insert(stores, project_id, external_id="legacy-1")
    legacy_score(stores, project_id, call_id, mid, "ok", True)
    stores.migrate()
    code, out = stores.run("app.backfill_analytics")
    assert code == 0, out[-3000:]
    [row] = ch(f"SELECT * FROM eval_scores FINAL WHERE conversation_id = {call_id}", stores.ch_url)
    assert (row["run_kind"], row["run_scope_id"], row["state"], row["role"]) == ("rescore", 0, "pass", "observational"), row
    assert stores.one("SELECT kind FROM eval_runs WHERE id = :i", i=row["run_id"]) == "manual"


def test_06_a_draft_row_lives_beside_the_live_one_and_counts_nowhere(client):
    """Alerts and /monitor are in the monitor file."""
    t = Project(client)
    mid = t.code_metric("Greets", "A")
    t.deciding(mid)
    call_id = t.scored(turns("All good."))
    before = t.get_metric(mid)
    run_id = draft_beside(t, call_id, mid, "fail")

    rows = scores_of(t.project_id, call_id, mid)
    assert [(r["run_kind"], r["run_scope_id"], r["state"]) for r in rows] == [("live", 0, "pass"), ("draft", run_id, "fail")], rows
    assert one("SELECT kind FROM eval_runs WHERE id = :i", i=run_id) == "draft"
    from app.db import session_scope
    from app.models import CallLog
    from app.services import scores

    with session_scope() as db:
        scores.refresh_outcome(db, db.get_one(CallLog, call_id))
    assert t.outcome(call_id) == "passed"
    shown = result_of(t.call(call_id), mid)
    assert (shown["passed"], shown["explanation"]) == (True, "marker A"), shown
    after = t.get_metric(mid)
    assert (after["stats"]["evaluations"], after["stats"]["pass_rate"]) == (1, 1.0) == (before["stats"]["evaluations"], before["stats"]["pass_rate"])
    assert after["scoring"]["coverage"] == before["scoring"]["coverage"] == {"scored": 1, "eligible": 1}
    assert t.listed(metric_id=mid, metric_passed=False) == [], "the list of conversations found the draft's failure"


# -- §5.2 versions ------------------------------------------------------------------------------------------------------------


def test_09_rename_description_category_and_role_keep_the_scoring_version(client, monkeypatch):
    fake = stand_in_judge(monkeypatch)
    t = Project(client)
    mid = t.judge_metric("Helpful", "Was the agent helpful?")
    call_id = t.scored(turns("All good."))
    version, asked = t.scoring(mid), len(fake.prompts)
    stored = scores_of(t.project_id, call_id, mid)
    kept = versions_of(mid)
    for n, edit in enumerate(({"name": "Helpfulness"}, {"description": "Did it help?"}, {"category": "Quality"}, {"role": "deciding"}), start=1):
        t.patch_metric(mid, **edit)
        settle()
        assert t.scoring(mid) == version, f"{edit} moved the scoring version"
        now = versions_of(mid)
        assert len(now) == len(kept) + n and now[:len(kept)] == kept, f"{edit}: metric_versions is {now}"
    assert len(fake.prompts) == asked, "an edit that changes no measurement called the judge"
    assert scores_of(t.project_id, call_id, mid) == stored
    assert versions_of(mid)[-1].snapshot.get("role") == "deciding"
    assert t.get_metric(mid)["scoring"]["judging"] == 0
    assert not result_of(t.call(call_id), mid).get("stale")


def test_10_a_new_prompt_is_a_new_version_that_records_its_judge(client, monkeypatch):
    t = Project(client)
    fake = openai_judge(t, monkeypatch, "synthetic-judge-one")
    mid = t.judge_metric("Helpful", "Was the agent helpful?")
    old_call = t.scored(turns("All good."))
    version, asked = t.scoring(mid), len(fake.prompts)
    old_rows = scores_of(t.project_id, old_call, mid)
    t.patch_metric(mid, prompt="Did the agent give the order number?")
    settle()
    assert t.scoring(mid) != version and len(fake.prompts) == asked
    assert scores_of(t.project_id, old_call, mid) == old_rows
    judge = versions_of(mid)[-1].snapshot["judge"]
    assert {k: judge[k] for k in ("provider", "model", "source")} == {"provider": "openai", "model": "synthetic-judge-one", "source": "project"}, judge


def test_11_a_new_default_judge_starts_a_new_version_for_each_metric_that_follows_it(client, monkeypatch):
    t, stranger = Project(client), Project(client, "other")
    fake = openai_judge(t, monkeypatch, "synthetic-judge-one")
    use_openai(stranger, "synthetic-judge-one")
    follows = [t.judge_metric("Helpful", "Was the agent helpful?"), t.judge_metric("Polite", "Was the agent polite?")]
    own = t.judge_metric("Strict", "Was the agent exact?", model={"provider": "openai", "model": "synthetic-judge-own"})
    code = t.code_metric("Greets", "A")
    theirs = stranger.judge_metric("Helpful", "Was the agent helpful?")
    call_id = t.scored(turns("All good."))
    others = [(t, own), (t, code), (stranger, theirs)]
    every = [(t, mid) for mid in follows] + others
    version = {mid: project.scoring(mid) for project, mid in every}
    kept = {mid: versions_of(mid) for _, mid in every}
    stored, asked = scores_of(t.project_id, call_id), len(fake.prompts)

    default_judge(t, "synthetic-judge-two")
    settle()
    for mid in follows:
        assert t.scoring(mid) != version[mid], f"metric {mid} follows the default and kept its scoring version"
        now = versions_of(mid)
        assert len(now) == len(kept[mid]) + 1 and now[:-1] == kept[mid], now
        judge = now[-1].snapshot["judge"]
        assert (judge["provider"], judge["model"], judge["source"]) == ("openai", "synthetic-judge-two", "project"), judge
        assert result_of(t.call(call_id), mid)["stale"] is True
    for project, mid in others:
        assert (project.scoring(mid), versions_of(mid)) == (version[mid], kept[mid]), f"metric {mid} does not follow that default"
    assert len(fake.prompts) == asked and scores_of(t.project_id, call_id) == stored, "a new default judge scored something"
    t.patch_metric(own, name="Very strict")
    assert versions_of(own)[-1].snapshot["judge"]["source"] == "metric"


def test_11c_a_key_that_is_added_edited_or_deleted_changes_the_default_judge_and_the_versions(client, monkeypatch):
    """A project that chose no judge: its keys decide the default one."""
    from app.eval import judge as judge_module
    from app.providers import llm

    fake = Judge()
    monkeypatch.setattr(llm, "chat_json", fake)
    answers_turns(monkeypatch, judge_module, fake)  # the judge's own door: "nothing was scored" below looks here
    t, stranger = Project(client), Project(client, "other")

    def key(project: Project, provider: str, model: str) -> int:
        body = {"provider": provider, "secret": f"sk-synthetic-{model}", "meta": {"model": model}}
        return project.ok("POST", "/credentials", json=body, status=(200, 201))["id"]

    key(t, "anthropic", "synthetic-judge-first")
    key(stranger, "anthropic", "synthetic-judge-first")
    follows = t.judge_metric("Helpful", "Was the agent helpful?")
    own = t.judge_metric("Strict", "Was the agent exact?", model={"provider": "anthropic", "model": "synthetic-judge-own"})
    theirs = stranger.judge_metric("Helpful", "Was the agent helpful?")
    others = [(t, own), (stranger, theirs)]
    kept = {mid: (project.scoring(mid), versions_of(mid)) for project, mid in others}
    seen = [t.scoring(follows)]

    def a_new_version_judged_by(provider: str, model: str, what: str) -> None:
        settle()
        assert model in t.get("/settings")["stack"]["judge_llm"]["using"], f"{what}: the default judge did not change"
        version = t.scoring(follows)
        assert version not in seen, f"{what}: the scoring version is still {version}"
        seen.append(version)
        judge = versions_of(follows)[-1].snapshot["judge"]
        assert (judge["provider"], judge["model"], judge["source"]) == (provider, model, "project"), f"{what}: {judge}"
        t.patch_metric(follows, name=f"Helpful {what}")
        settle()
        assert t.scoring(follows) == version, f"{what}: a rename afterwards moved the scoring version"

    added = key(t, "openai", "synthetic-judge-second")
    a_new_version_judged_by("openai", "synthetic-judge-second", "added")
    assert key(t, "openai", "synthetic-judge-third") == added, "the same name: the key is edited"
    a_new_version_judged_by("openai", "synthetic-judge-third", "edited")
    t.ok("DELETE", f"/credentials/{added}")
    a_new_version_judged_by("anthropic", "synthetic-judge-first", "deleted")
    for project, mid in others:
        assert (project.scoring(mid), versions_of(mid)) == kept[mid], f"metric {mid} does not follow that default"
    assert fake.prompts == [], "a new default judge scored something"


def test_11d_a_version_from_before_uses_knowledge_restores_it_to_off(client, monkeypatch):
    stand_in_judge(monkeypatch)
    t = Project(client)
    mid = t.judge_metric("Helpful", "Was the agent helpful?")
    old = versions_of(mid)[0].version
    sql("UPDATE metric_versions SET snapshot = CAST(CAST(snapshot AS jsonb) - 'uses_knowledge' - 'role' - 'extraction' - 'judge' AS json) "
        "WHERE metric_id = :m AND version = :v", m=mid, v=old)  # as PR #113 wrote it
    t.patch_metric(mid, uses_knowledge=True)
    newer = versions_of(mid)[-1].version

    def restored(version: int) -> tuple[bool, object]:
        t.ok("POST", f"/metrics/{mid}/versions/{version}/restore")
        settle()
        return one("SELECT uses_knowledge FROM metrics WHERE id = :m", m=mid), versions_of(mid)[-1].snapshot.get("uses_knowledge")

    assert restored(old) == (False, False), "today's value stayed"
    assert restored(newer) == (True, True)
    assert restored(old) == (False, False)


@pytest.mark.parametrize("edit", [{"uses_knowledge": True}], ids=["uses_knowledge"])
def test_11b_what_the_judge_is_given_is_measuring(client, monkeypatch, edit):
    fake = stand_in_judge(monkeypatch)
    t = Project(client)
    mid = t.judge_metric("Helpful", "Was the agent helpful?")
    call_id = t.scored(turns("All good."))
    version, asked = t.scoring(mid), len(fake.prompts)
    t.patch_metric(mid, **edit)
    settle()
    assert t.scoring(mid) != version and len(fake.prompts) == asked
    assert {k: versions_of(mid)[-1].snapshot.get(k) for k in edit} == edit
    assert result_of(t.call(call_id), mid)["stale"] is True


def test_12_a_new_pass_rule_copies_the_new_columns_and_leaves_a_draft_behind(client, monkeypatch):
    results_as(monkeypatch, with_proof)
    t = Project(client)
    mid = t.code_metric("Score", "N", numeric=True)
    t.patch_metric(mid, role="deciding")
    calls = [t.scored(turns("All good.")) for _ in range(2)]
    draft_beside(t, calls[0], mid, "fail")
    old = t.scoring(mid)
    before = {r["conversation_id"]: r for r in scores_of(t.project_id, metric_id=mid) if r["run_scope_id"] == 0}
    t.patch_metric(mid, pass_condition={"op": ">=", "value": 6})
    settle()
    new = t.scoring(mid)
    assert new != old
    copied = [r for r in scores_of(t.project_id, metric_id=mid) if r["scoring_version"] == new and r["run_scope_id"] == 0]
    assert [(r["conversation_id"], r["state"], r["value"], r["explanation"]) for r in copied] == [(c, "fail", "5", "marker N") for c in calls], copied
    for r in copied:
        source = before[r["conversation_id"]]
        assert (r["role"], r["quotes"], r["tools"]) == ("deciding", source["quotes"], source["tools"]), r
        assert r["run_kind"] in ("live", "rescore"), r
    assert [t.outcome(c) for c in calls] == ["failed"] * 2


# -- §5.4 undecidable results ------------------------------------------------------------------------------------------------


def test_13_three_reasons_are_not_derivable_and_any_other_error_is_an_error(client, monkeypatch):
    t = Project(client)
    reasons = ["judge_uncertain", "unverified_evidence", "budget_exceeded", "judge_timeout", ""]
    metrics = {t.code_metric(f"Check {letter}", letter): reason for letter, reason in zip("ABCDE", reasons, strict=True)}
    t.deciding(*metrics)
    undecidable(monkeypatch, {mid: reason for mid, reason in metrics.items() if reason})
    call_id = t.scored(turns("UNSURE-A UNSURE-B UNSURE-C UNSURE-D UNSURE-E"))
    found = {r["metric_id"]: (r["state"], r["reason_code"]) for r in scores_of(t.project_id, call_id)}
    want = {mid: ("not_derivable" if reason in reasons[:3] else "error", reason) for mid, reason in metrics.items()}
    assert found == want
    assert t.outcome(call_id) == "incomplete"
    for mid, reason in metrics.items():
        stats = t.get_metric(mid)["stats"]
        assert (stats["errors"], stats["not_derivable"]) == ((0, 1) if reason in reasons[:3] else (1, 0)), (reason, stats)


# -- §2.8: the stored channel is chat or voice, from `channel_of`, on every write ---------------------------------------


def test_15_every_text_channel_is_stored_as_chat_when_first_written(client):
    t = Project(client)
    t.code_metric("Greets", "A")
    voice_agent = t.agent("Desk", channel="voice")
    chat_agent = t.agent("Web", channel="chat")
    cases = [(voice_agent, {"channel": name}, "chat") for name in ("chat", "text", "sms", "email", "whatsapp")]
    cases += [(None, {"channel": "chat"}, "chat"), (voice_agent, {}, "voice"), (voice_agent, {"channel": "voice"}, "voice"), (None, {}, "voice"),
              (chat_agent, {}, "chat"), (chat_agent, {"channel": "voice"}, "voice")]
    wrong = []
    for agent, metadata, stored in cases:
        call_id = t.scored(turns("All good."), metadata=metadata, **({"agent_id": agent} if agent else {}))
        if (found := channels_of(t, call_id)) != (stored, {stored}, {stored}):
            wrong.append(f"agent={'chat' if agent == chat_agent else 'voice' if agent else None} {metadata}: {found}, want {stored}")
    assert not wrong, "\n".join(wrong)


def test_16_no_write_copies_an_old_rows_voice_channel(client):
    t = Project(client)
    t.code_metric("Greets", "A")
    agent = t.agent("Desk", channel="voice")
    call_id = t.scored(turns("All good."), "chat-1", agent_id=agent, metadata={"channel": "chat"})
    sql("UPDATE call_logs SET channel = 'voice' WHERE id = :i", i=call_id)  # as every row written before B3-3 holds it
    t.rescore(call_id)
    assert {r["channel"] for r in scores_of(t.project_id, call_id)} == {"chat"}, "a score row copied the raw column"
    sql("UPDATE call_logs SET channel = 'voice' WHERE id = :i", i=call_id)
    assert t.scored(turns("All good.", "Anything else?"), "chat-1", agent_id=agent, metadata={"channel": "chat"}) == call_id
    conversation, = code_rows("SELECT channel FROM conversations FINAL WHERE project_id = {p:UInt64} AND conversation_id = {c:UInt64} "
                              "ORDER BY content_version DESC LIMIT 1", p=t.project_id, c=call_id)
    assert conversation["channel"] == "chat", "a re-sent conversation copied the raw column"
    assert {r["channel"] for r in scores_of(t.project_id, call_id)} == {"chat"}


# a connector of the test's own, whose conversations name no channel unless its metadata does
PULLED = '''
from datetime import datetime

from hyprel_ingest import Conversation, PullConnector, Turn
from pydantic import BaseModel, ConfigDict


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    external_id: str
    at: str
    metadata: dict = {}


class Pulled(PullConnector[Config]):
    name = "b33_pulled"
    Config = Config
    sample_rows = [{}]

    def fetch(self, config, secrets, cursor, cutoff):
        yield from self.build([{}], config)

    def build(self, rows, config):
        for _ in rows:
            at = datetime.fromisoformat(config.at)
            made = Conversation(source_type="b33_pulled", external_id=config.external_id, started_at=at, ended_at=at, metadata=config.metadata)
            yield made.model_copy(update={"steps": [Turn(idx=1, role="user", content="synthetic question", start_ms=0),
                                                    Turn(idx=2, role="assistant", content="synthetic answer", start_ms=1000)]})
'''


def posted(t: Project, agent: int, metadata: dict) -> int:
    body = {"agent_id": agent, "call_id": f"posted-{secrets.token_hex(5)}", "transcript_json": turns("All good."), "metadata": metadata}
    return t.ok("POST", "/observability/v1/observe", as_=t.key, json=body, status=(201,))["id"]


def traced(t: Project, agent: int, metadata: dict) -> int:
    session, start = f"traced-{secrets.token_hex(5)}", int((time.time() - 3600) * 1e9)
    attributes = {"session.id": session, "openinference.span.kind": "LLM", "llm.input_messages.0.message.role": "user",
                  "llm.input_messages.0.message.content": "synthetic question", "llm.output_messages.0.message.role": "assistant",
                  "llm.output_messages.0.message.content": "synthetic answer", **{f"metadata.{k}": v for k, v in metadata.items()}}
    span = {"traceId": secrets.token_hex(16), "spanId": secrets.token_hex(8), "name": "llm", "startTimeUnixNano": str(start),
            "endTimeUnixNano": str(start + 10**9), "attributes": [{"key": k, "value": {"stringValue": v}} for k, v in attributes.items()]}
    answer = t.client.post(f"/v1/traces?agent_id={agent}", json={"resourceSpans": [{"scopeSpans": [{"spans": [span]}]}]}, headers=t.key)
    assert answer.status_code == 200, answer.text
    return one("SELECT id FROM call_logs WHERE project_id = :p AND external_id = :e", p=t.project_id, e=session)


def pulled(t: Project, agent: int, metadata: dict) -> int:
    external_id, now = f"pulled-{secrets.token_hex(5)}", datetime.now(timezone.utc)
    config = {"external_id": external_id, "at": (now - timedelta(hours=1)).isoformat(), "metadata": metadata}
    made = source(t.project_id, "b33_pulled", config, last_cutoff=now - timedelta(hours=2), agent_id=agent, evaluate=True)
    assert run_pull(made) is None
    return calls(t.project_id)[external_id]


@pytest.fixture()
def pulling(tmp_path, monkeypatch):
    from app.config import settings

    (tmp_path / "b33_pulled.py").write_text(PULLED)
    monkeypatch.setenv("CONNECTORS_PATH", str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", str(BACKEND))
    monkeypatch.setattr(settings, "connectors_path", type(settings.connectors_path)(tmp_path))


# /calls/add is test 15; a platform's webhook is the Vapi one, which takes any agent. Platforms' own agents cannot be set to chat.
WAYS = {"posted": posted, "trace": traced, "pulled": pulled, "webhook": lambda t, agent, metadata: platform_call(t, agent)}


@pytest.mark.parametrize("way", WAYS)
def test_18_a_chat_agents_channel_counts_on_every_way_in(client, pulling, way):
    t = Project(client)
    t.code_metric("Greets", "A")
    chat_agent, voice_agent = t.agent("Web", channel="chat"), t.agent("Desk", channel="voice")
    cases = [(chat_agent, {}, "chat"), (voice_agent, {}, "voice")]
    if way != "webhook":  # the report carries no metadata of ours
        cases.append((chat_agent, {"channel": "voice"}, "voice"))
    wrong = []
    for agent, metadata, stored in cases:
        call_id = WAYS[way](t, agent, metadata)
        settle()
        assert one("SELECT agent_id FROM call_logs WHERE id = :i", i=call_id) == agent
        first = one("SELECT channel FROM call_logs WHERE id = :i", i=call_id)
        t.rescore(call_id)
        if (first, channels_of(t, call_id)) != (stored, (stored, {stored}, {stored})):
            wrong.append(f"{'chat' if agent == chat_agent else 'voice'} agent {metadata}: stored {first}, then {channels_of(t, call_id)}, want {stored}")
    assert not wrong, "\n".join(wrong)


def test_19_changing_an_agents_channel_changes_no_stored_conversation(client):
    t = Project(client)
    t.code_metric("Greets", "A")
    for before, after in (("chat", "voice"), ("voice", "chat")):
        agent = t.agent(f"Desk {before}", channel=before)
        kept = t.scored(turns("All good."), f"kept-{before}", agent_id=agent)
        t.ok("PATCH", f"/agents/{agent}", json={"channel": after})
        settle()
        stored = (before, {before}, {before})
        assert channels_of(t, kept) == stored, f"the agent went {before} -> {after}"
        t.rescore(kept)
        assert channels_of(t, kept) == stored, "a rescore took the agent's new channel"
        assert t.scored(turns("All good.", "Anything else?"), f"kept-{before}", agent_id=agent) == kept
        assert channels_of(t, kept) == stored, "sending it again took the agent's new channel"
        new = t.scored(turns("All good."), agent_id=agent)
        assert channels_of(t, new) == (after, {after}, {after}), "a conversation stored after the change"


def test_17_the_backfill_stores_old_chats_as_chat(stores):
    stores.upgrade_to(PREVIOUS_HEAD)
    project_id = stores.project()
    mid = legacy_metric(stores, project_id, "passes")
    ids = {}
    for channel in ("chat", "text", "sms", "email", "whatsapp", "voice", ""):
        call_id = legacy_insert(stores, project_id, "koreai", external_id=f"k-{channel or 'none'}")
        if channel:
            stores.sql("UPDATE call_logs SET metadata = CAST(:m AS json) WHERE id = :i", m=json.dumps({"channel": channel}), i=call_id)
        legacy_score(stores, project_id, call_id, mid, "ok", True)
        ids[channel] = call_id
    want = {call_id: ("voice" if channel in ("voice", "") else "chat") for channel, call_id in ids.items()}
    # conversations of an agent: (the agent's channel, the channel the conversation names, what is stored)
    of_agents = []
    for agent_channel, said, stored in (("chat", "", "chat"), ("chat", "voice", "voice"), ("voice", "", "voice"), ("voice", "chat", "chat")):
        call_id = legacy_insert(stores, project_id, external_id=f"a-{agent_channel}-{said or 'none'}")
        if said:
            stores.sql("UPDATE call_logs SET metadata = CAST(:m AS json) WHERE id = :i", m=json.dumps({"channel": said}), i=call_id)
        legacy_score(stores, project_id, call_id, mid, "ok", True)
        of_agents.append((call_id, agent_channel))
        want[call_id] = stored
    stores.upgrade_to(B2_5_HEAD)  # agents have a channel from here on
    agents = {channel: old_agent(stores, project_id, channel) for channel in ("chat", "voice")}
    for call_id, agent_channel in of_agents:
        stores.sql("UPDATE call_logs SET agent_id = :a WHERE id = :i", a=agents[agent_channel], i=call_id)
    stores.migrate()
    code, out = stores.run("app.backfill_analytics")
    assert code == 0, out[-3000:]
    assert dict(stores.sql("SELECT id, channel FROM call_logs")) == want
    for table in ("conversations", "eval_scores"):
        rows = ch(f"SELECT conversation_id, channel FROM {table} FINAL", stores.ch_url)
        assert {r["conversation_id"]: r["channel"] for r in rows} == want, table
