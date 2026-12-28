# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B3-4 contract §12 and §13 items 15, 16 and 19: what an alert sends, keeps and says, seen at a webhook and on the API.

Needs services/alerts.py, so it can be run apart. Assumed where the contract names nothing: an alert lists its deliveries under
`deliveries`. The 5-minute task is whatever job the clock starts at least that often; `check()` starts one round of them by hand."""
import socket
import time
from datetime import datetime, timedelta, timezone

import pytest
from app.config import settings
from app.db import engine, session_scope
from app.services import jobs
from background import idle, worker  # noqa: F401
from sqlalchemy import text
from test_b3_4_support import Hook, Project, Say, client, model, turns, verdict  # noqa: F401

ANSWERS = {"pass": lambda: verdict(True), "fail": lambda: verdict(False), "garbled": lambda: Say("I would rather not say."),
           "not_applicable": lambda: verdict(applicable=False)}


@pytest.fixture()
def hook():
    with Hook().serve() as made:
        yield made


def check() -> None:
    """One round of what the clock starts every five minutes."""
    with session_scope() as db:
        for name, spec in jobs.JOBS.items():
            if spec.cron and spec.cron.split()[0] in ("*", "*/5", "0/5"):
                jobs.enqueue(db, name)
    idle(90)


class Watched:
    """A judge metric over three conversations whose verdicts the test sets."""

    def __init__(self, client, model, hook, **form):
        self.project = Project(client, model)
        self.hook, self.mode = hook, "pass"
        model.script = lambda request: ANSWERS[self.mode]()
        self.metric = self.project.metric()
        self.agent = self.project.agent()
        self.calls = [self.project.call(turns(("caller", f"Question {i}"), ("agent", "Answer")), self.agent, **form) for i in range(3)]
        self.alert_id = 0

    def score(self, mode: str) -> None:
        self.mode = mode
        for call_id in self.calls:
            self.project.evaluate(call_id, self.metric)

    def body(self, **more) -> dict:
        return {"metric_id": self.metric["id"], "window_hours": 24, "threshold": 0.9, "min_evaluations": 3, **more}

    def watch(self, url: str = "", **more) -> int:
        made = self.project.post("/api/v1/alerts", self.body(webhook_url=url or f"{self.hook.url}/hooks/T0/SECRET-PATH-9Z", **more))
        self.alert_id = made["id"]
        return made["id"]

    def alert(self) -> dict:
        return next(a for a in self.project.get("/api/v1/alerts") if a["id"] == self.alert_id)

    def deliveries(self) -> list[dict]:
        alert = self.alert()
        assert "deliveries" in alert, f"the alert has no deliveries: {sorted(alert)}"
        return sorted(alert["deliveries"], key=lambda d: d["at"])

    def events(self) -> list[str]:
        return [d["event"] for d in self.deliveries()]


@pytest.fixture()
def watched(client, model, hook):
    return Watched(client, model, hook)


# what is sent, and when

def test_one_breach_and_one_recovery_and_the_recovery_only_at_the_end(watched):
    watched.watch()
    watched.score("fail")
    check()
    assert watched.events() == ["breached"] and len(watched.hook.seen) == 1
    sent = watched.deliveries()[0]
    assert (sent["status"], sent["attempts"]) == ("sent", 1), sent
    assert not sent["last_error"] and sent["at"]

    watched.score("garbled")
    check()
    check()
    assert watched.events() == ["breached", "cannot_measure"], "judge errors must not count as recovered"

    watched.score("not_applicable")
    check()
    check()
    assert watched.events() == ["breached", "cannot_measure"], "too few results must not count as recovered"

    watched.score("fail")
    check()
    assert watched.events() == ["breached", "cannot_measure"], "still the same breach"

    watched.score("pass")
    check()
    check()
    assert watched.events() == ["breached", "cannot_measure", "recovered"]
    assert len(watched.hook.seen) == 3


def test_a_healthy_alert_sends_nothing_even_after_judge_errors(watched):
    watched.watch()
    for mode in ("pass", "garbled", "pass"):
        watched.score(mode)
    check()
    assert watched.events() == [] and watched.hook.seen == []


def test_rescores_alone_never_send_the_judge_errors_notice(watched):
    watched.watch()
    watched.score("garbled")
    watched.score("garbled")  # six scorings, each followed by its own look at the alerts
    assert watched.events() == [] and watched.hook.seen == []
    check()
    assert watched.events() == [], "one check of the 5-minute task is not two in a row"
    check()
    assert watched.events() == ["cannot_measure"]


def test_the_judge_errors_notice_needs_two_checks_in_a_row_and_is_sent_once(watched):
    watched.score("garbled")
    watched.watch()  # nothing has checked this alert yet
    check()
    assert watched.events() == [], "one check is not two in a row"
    check()
    assert watched.events() == ["cannot_measure"]
    check()
    check()
    assert watched.events() == ["cannot_measure"] and len(watched.hook.seen) == 1
    said = watched.hook.seen[0][1]
    assert "3 of 3 could not be judged" in said, said


def test_silence_is_noticed_when_nothing_arrives_and_said_once(client, model, hook):
    # results live in ClickHouse too, so time really passes: the conversations leave a window of one hour after 90 s
    leaves = datetime.now(timezone.utc) + timedelta(seconds=90)
    began = leaves - timedelta(hours=1)
    watched = Watched(client, model, hook, started_at=began.isoformat())
    with engine.begin() as conn:  # they arrived when they began
        for call_id in watched.calls:
            conn.execute(text("UPDATE call_logs SET created_at = :at, last_ingested_at = :at WHERE id = :c"), {"at": began, "c": call_id})
    watched.score("pass")
    watched.watch(window_hours=1)
    check()
    assert datetime.now(timezone.utc) < leaves, "the machine was too slow for this test: the window had already passed"
    assert watched.events() == []
    time.sleep(max(0.0, (leaves - datetime.now(timezone.utc)).total_seconds()) + 5)
    check()
    assert watched.events() == ["no_data"] and len(watched.hook.seen) == 1
    check()
    check()
    assert watched.events() == ["no_data"] and len(watched.hook.seen) == 1


def test_an_alert_that_never_had_a_conversation_is_silent(client, model, hook):
    watched = Watched(client, model, hook)
    watched.calls = []
    watched.watch(agent_id=watched.project.agent())
    check()
    check()
    assert watched.events() == [] and hook.seen == []


# failed deliveries

def no_quote(error: str | None, url: str) -> None:
    for secret in (url, "SECRET-PATH-9Z", "HOOK-BODY-CANARY", "/hooks/"):
        assert secret not in (error or ""), f"the error quotes {secret!r}: {error!r}"


def test_a_hook_that_is_down_leaves_failed_on_the_alert_and_a_retry_sends_it(watched):
    url = f"{watched.hook.url}/hooks/T0/SECRET-PATH-9Z"
    watched.hook.status, watched.hook.reply = 500, "HOOK-BODY-CANARY"
    watched.watch(url)
    watched.score("fail")
    check()
    [failed] = watched.deliveries()
    assert (failed["event"], failed["status"]) == ("breached", "failed"), failed
    assert failed["attempts"] >= 2 and failed["last_error"], failed
    no_quote(failed["last_error"], url)
    no_quote(watched.alert().get("last_error"), url)

    tries = len(watched.hook.seen)
    watched.hook.status, watched.hook.reply = 200, "ok"
    check()
    assert len(watched.hook.seen) == tries, "an event that failed waits to be sent again by hand"
    watched.project.post(f"/api/v1/alerts/{watched.alert_id}/deliveries/{failed['id']}/retry")
    idle()
    assert len(watched.hook.seen) == tries + 1
    [again] = watched.deliveries()
    assert (again["id"], again["event"], again["status"]) == (failed["id"], "breached", "sent"), again
    assert not again["last_error"]


def test_a_hook_that_does_not_answer_is_failed_without_quoting_its_address(watched):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}/hooks/T0/SECRET-PATH-9Z"
    watched.watch(url)
    watched.score("fail")
    check()
    [failed] = watched.deliveries()
    assert failed["status"] == "failed" and failed["last_error"], failed
    no_quote(failed["last_error"], url)
    assert str(port) not in failed["last_error"], failed


def test_an_alert_answers_with_its_last_five_deliveries(watched):
    watched.watch()
    for _ in range(7):
        watched.project.post(f"/api/v1/alerts/{watched.alert_id}/test")
    idle()
    got = watched.deliveries()
    assert len(got) == 5 and {d["event"] for d in got} == {"test"}, got


# preview and test-send

def test_preview_says_what_would_happen_and_stores_and_sends_nothing(watched):
    def preview(**more) -> dict:
        return watched.project.post("/api/v1/alerts/preview", watched.body(**more))

    watched.score("fail")
    got = preview()
    assert got["would_fire"] is True and got["health"]["state"] == "failing", got
    assert (got["health"]["passed"], got["health"]["failed"], got["health"]["target"], got["health"]["min_results"]) == (0, 3, 0.9, 3), got
    few = preview(min_evaluations=4)
    assert few["would_fire"] is False and few["health"]["state"] == "insufficient_data", few
    elsewhere = preview(agent_id=watched.project.agent())
    assert elsewhere["would_fire"] is False and elsewhere["health"]["applicable"] == 0, elsewhere
    watched.score("pass")
    fine = preview()
    assert fine["would_fire"] is False and fine["health"]["state"] == "passing", fine
    watched.score("garbled")
    unknown = preview()
    assert unknown["would_fire"] is False and unknown["health"]["state"] == "cannot_measure", unknown
    idle()
    assert watched.project.get("/api/v1/alerts") == [] and watched.hook.seen == []


def unchanged(alert: dict) -> tuple:
    return alert.get("status"), alert["last_fired_at"], (alert.get("health") or {}).get("state")


@pytest.mark.parametrize("mode", ["pass", "fail"])
def test_a_test_send_is_marked_kept_and_changes_nothing(watched, mode):
    watched.score(mode)
    watched.watch()
    before = unchanged(watched.alert())
    answer = watched.project.post(f"/api/v1/alerts/{watched.alert_id}/test")
    idle()
    assert answer["status"] == "sent" and not answer["last_error"], answer
    [body] = watched.hook.bodies()
    assert body["test"] is True, body
    assert [(d["event"], d["status"]) for d in watched.deliveries()] == [("test", "sent")]
    assert unchanged(watched.alert()) == before


def test_a_test_send_leaves_the_real_breach_still_to_be_told(watched):
    watched.score("fail")
    watched.watch()
    watched.project.post(f"/api/v1/alerts/{watched.alert_id}/test")
    idle()
    check()
    assert watched.events() == ["test", "breached"]
    assert [b.get("test", False) for b in watched.hook.bodies()] == [True, False]


def test_a_test_send_to_a_refused_address_says_so_without_quoting_it(watched, monkeypatch):
    url = f"{watched.hook.url}/hooks/T0/SECRET-PATH-9Z"
    watched.watch(url)
    before = unchanged(watched.alert())
    monkeypatch.setattr(settings, "allow_private_provider_urls", False)  # the address is now one the server must not call
    answer = watched.project.post(f"/api/v1/alerts/{watched.alert_id}/test")
    idle()
    assert answer["status"] == "failed" and answer["last_error"], answer
    no_quote(answer["last_error"], url)
    assert watched.hook.seen == []
    assert unchanged(watched.alert()) == before


def test_another_project_reaches_no_alert_of_this_one(client, watched):
    watched.watch()
    watched.score("fail")
    check()
    [delivery] = watched.deliveries()
    other = Project(client)
    for url in (f"/api/v1/alerts/{watched.alert_id}/test", f"/api/v1/alerts/{watched.alert_id}/deliveries/{delivery['id']}/retry"):
        assert other.request("POST", url).status_code == 404, url
    preview = other.request("POST", "/api/v1/alerts/preview", json=watched.body())
    assert preview.status_code == 404, preview.text
    idle()
    assert len(watched.hook.seen) == 1
