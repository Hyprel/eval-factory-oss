# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B3-3 metric roles and the conversation outcome (bucket3-contract.md §2.1-2.3, §6, §13 items 4 and 5)."""
from background import worker  # noqa: F401
from test_b2_1_ops_contract import legacy_insert, metric as legacy_metric, score as legacy_score
from test_b2_1_support import PREVIOUS_HEAD, client, stores  # noqa: F401
from test_b3_3_support import Project, one, result_of, scores_of, settle, sql, stand_in_judge, turns, undecidable


def role_of(mid: int) -> str:
    return one("SELECT role FROM metrics WHERE id = :m", m=mid)


def test_01_a_new_metric_is_observational_and_fails_no_conversation(client):
    t = Project(client)
    mid = t.code_metric("Greets", "A")
    assert role_of(mid) == "observational" and t.get_metric(mid)["role"] == "observational"
    call_id = t.scored(turns("FAIL-A"))
    shown = result_of(t.call(call_id), mid)
    assert shown["passed"] is False, "an observational metric still has its pass rule"
    assert t.outcome(call_id) == "not_scored"
    assert t.get_metric(mid)["stats"]["pass_rate"] == 0.0, "and its rate"
    assert call_id in t.listed(success="none") and call_id not in t.listed(success="false")


# what the two Deciding metrics (A, B) and the observational one (C) found, and the outcome
MATRIX = [
    ("All good.", "passed"),
    ("FAIL-A", "failed"),
    ("FAIL-A BOOM-B", "failed"),  # fail wins
    ("FAIL-A FAIL-B", "failed"),
    ("BOOM-B", "incomplete"),
    ("BOOM-A BOOM-B", "incomplete"),
    ("FAIL-C", "passed"),
    ("BOOM-C", "passed"),
    ("NA-B", "passed"),  # not applicable neither passes nor fails
    ("NA-A NA-B", "not_scored"),
    ("NA-A NA-B FAIL-C", "not_scored"),
    ("NA-A BOOM-B", "incomplete"),
    ("NA-A FAIL-B", "failed"),
]


def test_02_only_deciding_metrics_make_the_outcome(client):
    t = Project(client)
    a, b = t.code_metric("Alpha", "A"), t.code_metric("Beta", "B")
    t.code_metric("Gamma", "C")
    t.deciding(a, b)
    wrong = []
    ids = {}
    for said, want in MATRIX:
        ids[said] = t.scored(turns(said))
        if (got := t.outcome(ids[said])) != want:
            wrong.append(f"{said!r}: {got}, want {want}")
    assert not wrong, "\n".join(wrong)
    filters = {"true": "passed", "false": "failed", "incomplete": "incomplete", "none": "not_scored"}
    for value, outcome in filters.items():
        assert sorted(t.listed(success=value)) == sorted(ids[said] for said, want in MATRIX if want == outcome), value


def test_03_a_deciding_result_that_is_not_derivable_leaves_it_incomplete(client, monkeypatch):
    t = Project(client)
    a, b = t.code_metric("Alpha", "A"), t.code_metric("Beta", "B")
    t.deciding(a, b)
    undecidable(monkeypatch, {b: "unverified_evidence"})
    passed, failed = t.scored(turns("UNSURE-B")), t.scored(turns("FAIL-A UNSURE-B"))
    assert [r["state"] for r in scores_of(t.project_id, metric_id=b)] == ["not_derivable"] * 2
    assert (t.outcome(passed), t.outcome(failed)) == ("incomplete", "failed")
    assert result_of(t.call(passed), b)["passed"] is None


def test_04_a_deciding_metric_without_a_result_is_missing(client):
    t = Project(client)
    a = t.code_metric("Alpha", "A")
    t.deciding(a)
    call_id = t.scored(turns("All good."))
    assert t.outcome(call_id) == "passed"
    b = t.code_metric("Beta", "B")
    t.deciding(b)
    settle()
    assert not scores_of(t.project_id, call_id, b), "making a metric Deciding scored the conversation"
    assert t.outcome(call_id) == "incomplete"
    t.patch_metric(b, role="observational")
    settle()
    assert t.outcome(call_id) == "passed"


def test_05_a_deciding_metric_of_another_agent_or_switched_off_does_not_count(client):
    t = Project(client)
    desk, night = t.agent("Desk"), t.agent("Night")
    a = t.code_metric("Alpha", "A")
    only_night = t.code_metric("Night only", "B", agent_id=night)
    t.code_metric("Watched", "C")  # Observational, and failing on all three: it counts nowhere
    t.deciding(a, only_night)
    desk_call = t.scored(turns("FAIL-C"), agent_id=desk)
    night_call = t.scored(turns("FAIL-B FAIL-C"), agent_id=night)
    loose_call = t.scored(turns("FAIL-C"))
    assert [t.outcome(c) for c in (desk_call, night_call, loose_call)] == ["passed", "failed", "passed"]
    t.patch_metric(only_night, enabled=False)
    settle()
    assert t.outcome(night_call) == "passed"


def test_06_changing_a_role_recomputes_stored_outcomes_with_no_model_call(client, monkeypatch):
    fake = stand_in_judge(monkeypatch)
    fake.value = False
    t = Project(client)
    mid = t.judge_metric("Helpful", "Was the agent helpful?")
    calls = [t.scored(turns("All good.")) for _ in range(3)]
    asked, stored = len(fake.prompts), scores_of(t.project_id, metric_id=mid)
    for role, outcome in (("observational", "not_scored"), ("deciding", "failed"), ("informational", "not_scored"), ("deciding", "failed"),
                          ("observational", "not_scored")):
        t.patch_metric(mid, role=role)
        settle()
        assert role_of(mid) == role
        assert [t.outcome(c) for c in calls] == [outcome] * 3, role
    assert len(fake.prompts) == asked, "a role change called the judge"
    assert scores_of(t.project_id, metric_id=mid) == stored


def test_07_an_informational_metric_has_a_value_and_no_pass_or_fail(client):
    t = Project(client)
    a = t.code_metric("Alpha", "A")
    info = t.code_metric("Mood", "B")  # it has a pass rule, which Informational does not use
    t.deciding(a)
    t.patch_metric(info, role="informational")
    calls = [t.scored(turns("FAIL-B")), t.scored(turns("BOOM-B"))]
    for call_id in calls:
        assert t.outcome(call_id) == "passed", "an informational result moved the outcome"
    shown = result_of(t.call(calls[0]), info)
    assert (shown["value"], shown["passed"], shown["status"]) == (False, None, "ok"), shown
    assert t.get_metric(info)["stats"]["pass_rate"] is None


def not_made_deciding(answer, mid: int) -> None:
    assert answer.status_code in (200, 401, 403, 422), answer.text
    assert role_of(mid) != "deciding", f"an API key made metric {mid} Deciding: {answer.status_code} {answer.text[:300]}"


def test_08_an_api_key_cannot_make_a_metric_deciding(client):
    t = Project(client)
    mid = t.code_metric("Alpha", "A")
    answer = t.request("PATCH", f"/metrics/{mid}", as_=t.key, json={"role": "deciding"})
    assert answer.status_code in (401, 403, 422), f"refused, not ignored: {answer.status_code} {answer.text[:300]}"
    assert role_of(mid) == "observational"

    made = t.request("POST", "/metrics", as_=t.key, json={"name": "Sneaked", "type": "custom_code", "code": "_result = True", "category": "Contract",
                                                          "role": "deciding"})
    assert made.status_code in (401, 403, 422), f"{made.status_code} {made.text[:300]}"
    assert not sql("SELECT 1 FROM metrics WHERE project_id = :p AND role = 'deciding'", p=t.project_id)

    installed = t.request("POST", "/metrics/library/install", as_=t.key, json={"keys": ["agent_always_responded"],
                                                                                "roles": {"agent_always_responded": "deciding"}})
    assert installed.status_code in (200, 401, 403, 422), installed.text
    assert not sql("SELECT 1 FROM metrics WHERE project_id = :p AND role = 'deciding'", p=t.project_id), installed.text

    # through an old version that was Deciding, and through a copy of a Deciding metric
    t.deciding(mid)
    deciding_version = sql("SELECT version FROM metric_versions WHERE metric_id = :m ORDER BY version DESC LIMIT 1", m=mid)[0][0]
    t.patch_metric(mid, role="observational")
    not_made_deciding(t.request("POST", f"/metrics/{mid}/versions/{deciding_version}/restore", as_=t.key), mid)
    t.deciding(mid)
    copy = t.request("POST", f"/metrics/{mid}/duplicate", as_=t.key)
    assert copy.status_code in (200, 401, 403), copy.text
    if copy.status_code == 200:
        assert role_of(copy.json()["id"]) != "deciding", "an API key's copy of a Deciding metric is Deciding"


def test_09_only_an_admin_of_the_project_sets_a_role(client):
    t, other = Project(client), Project(client, "other")
    mid = t.code_metric("Alpha", "A")
    for headers, status in ((t.viewer, (403,)), (other.admin, (404,)), (other.key, (401, 403, 404))):
        for role in ("deciding", "informational"):
            answer = t.request("PATCH", f"/metrics/{mid}", as_=headers, json={"role": role})
            assert answer.status_code in status, f"{answer.status_code} {answer.text[:300]}"
    assert role_of(mid) == "observational"
    bogus = t.request("PATCH", f"/metrics/{mid}", json={"role": "judge"})
    assert bogus.status_code == 422, f"{bogus.status_code} {bogus.text[:300]}"
    t.deciding(mid)
    assert role_of(mid) == "deciding"


def test_10_the_library_install_takes_roles_from_a_signed_in_admin(client):
    t = Project(client)
    answer = t.ok("POST", "/metrics/library/install", json={"keys": ["agent_always_responded", "agent_repeated_itself"],
                                                           "roles": {"agent_always_responded": "deciding"}})
    roles = {m["builtin_key"]: m["role"] for m in answer["installed"]}
    assert roles == {"agent_always_responded": "deciding", "agent_repeated_itself": "observational"}, roles
    other = Project(client, "other")
    plain = other.ok("POST", "/metrics/library/install", json={"keys": ["agent_always_responded"]})
    assert [m["role"] for m in plain["installed"]] == ["observational"]


def test_11_the_demo_project_shows_outcomes_at_once(client, monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "env", "selfhost")
    t = Project(client, "demo", keep_starters=True)
    t.ok("POST", "/demo")
    deciding = sql("SELECT id, builtin_key FROM metrics WHERE project_id = :p AND role = 'deciding'", p=t.project_id)
    assert deciding, "the demo has no Deciding metric"
    outcomes = {row[0] for row in sql("SELECT success FROM call_logs WHERE project_id = :p", p=t.project_id)}
    assert {True, False} <= outcomes, f"the demo's conversations have the outcomes {outcomes}"


def test_12_a_new_projects_starter_metrics_are_not_deciding(client):
    t = Project(client, "fresh", keep_starters=True)
    roles = {row[0] for row in sql("SELECT role FROM metrics WHERE project_id = :p", p=t.project_id)}
    assert roles <= {"observational", "informational"} and roles, roles


def test_14_no_judge_metric_is_certified(client):
    """Release gates and CI refuse an uncertified metric; in V1 no judge metric is certified."""
    t = Project(client)
    judged = t.judge_metric("Judged", "Was the caller helped?")
    t.deciding(judged)
    assert t.get_metric(judged)["certified"] is False


def test_15_an_experts_review_of_a_conversation_counts_and_their_label_does_not(client):
    t = Project(client)
    mid = t.code_metric("Alpha", "A")
    fine, bad = t.scored(turns("All good.")), t.scored(turns("FAIL-A"))
    assert (t.outcome(fine), t.outcome(bad)) == ("not_scored", "not_scored")
    note = t.ok("POST", f"/calls/{fine}/sme", json={"reason": "The synthetic answer named the wrong day."})["note"]["id"]
    assert t.outcome(fine) == "failed", "a person's review of the whole conversation decides it"
    t.ok("POST", "/feedback", json={"metric_id": mid, "call_log_id": bad, "agrees": False})
    settle()
    assert t.outcome(bad) == "not_scored", "a label on one metric's result moved the outcome"
    assert result_of(t.call(bad), mid)["passed"] is False, "a label changed the result"
    t.ok("DELETE", f"/sme/{note}")
    assert t.outcome(fine) == "not_scored"


def test_13_after_the_migration_every_metric_is_observational_and_fails_nothing(stores):
    stores.upgrade_to(PREVIOUS_HEAD)
    project_id = stores.project()
    failing, erring = legacy_metric(stores, project_id, "failing"), legacy_metric(stores, project_id, "erring")
    failed = legacy_insert(stores, project_id, external_id="legacy-failed")
    legacy_score(stores, project_id, failed, failing, "ok", False)
    incomplete = legacy_insert(stores, project_id, external_id="legacy-incomplete")
    legacy_score(stores, project_id, incomplete, erring, "error", None)
    stores.sql("UPDATE call_logs SET success = false WHERE id = :i", i=failed)
    stores.sql("UPDATE call_logs SET unscored = 1 WHERE id = :i", i=incomplete)
    stores.migrate()
    code, out = stores.run("app.backfill_analytics")
    assert code == 0, out[-3000:]
    assert {r[0] for r in stores.sql("SELECT role FROM metrics")} == {"observational"}
    assert [tuple(r) for r in stores.sql("SELECT success, unscored FROM call_logs ORDER BY id")] == [(None, 0), (None, 0)]
