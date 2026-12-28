# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B3-3 agreement compares labels with the result in ClickHouse (bucket3-contract.md §4.5 item 10)."""
from background import worker  # noqa: F401
from test_b2_1_support import client  # noqa: F401
from test_b3_3_support import Project, draft_beside, sql, turns


def labelled(t: Project) -> tuple[int, int]:
    mid = t.code_metric("Greets", "A")
    call_id = t.scored(turns("All good."))
    t.ok("POST", "/feedback", json={"metric_id": mid, "call_log_id": call_id, "agrees": True})
    return mid, call_id


def agreement(t: Project, mid: int) -> tuple:
    read = t.get(f"/metrics/{mid}/feedback")
    [shown] = read["labels"]
    return read["agreement"], read["compared"], shown["current_value"], shown["matches_now"], shown["explanation"]


def test_01_agreement_reads_the_judges_result_from_clickhouse(client):
    t, stranger = Project(client), Project(client, "other")
    mid, call_id = labelled(t)
    # the old table is still written (a later change ends that), so make it say something else
    changed = sql("UPDATE scores SET value = CAST('false' AS json), passed = false, explanation = 'only in Postgres' "
                  "WHERE call_log_id = :c AND metric_id = :m RETURNING id", c=call_id, m=mid)
    assert changed, "the old table holds no row of this result"
    assert agreement(t, mid) == (1.0, 1, True, True, "marker A")
    for headers in (stranger.admin, stranger.key):
        assert t.request("GET", f"/metrics/{mid}/feedback", as_=headers).status_code == 404


def test_02_agreement_does_not_read_a_draft(client):
    t = Project(client)
    mid, call_id = labelled(t)
    draft_beside(t, call_id, mid, "fail")
    assert agreement(t, mid) == (1.0, 1, True, True, "marker A")
