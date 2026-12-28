# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Which notices a check of an alert gives (contract §12), and one attempt at sending one."""
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from app.config import settings
from app.services import alert_checks
from app.services.health import health


def walk(states, had_has=None):
    """The events of each check, one after another, as a rule would remember them."""
    breached, last, noticed, out = False, None, None, []
    for i, state in enumerate(states):
        had, has = had_has[i] if had_has else (True, True)
        result = alert_checks.check(state, breached=breached, last_state=last, noticed=noticed, had=had, has=has, periodic=True)
        breached, noticed, last = result.breached, result.noticed, result.last_state
        out.append(result.events)
    return out


def test_one_breach_one_recovery_and_the_recovery_only_at_the_end():
    events = walk(["failing", "cannot_measure", "insufficient_data", "failing", "passing", "passing"])
    assert events == [["breached"], [], [], [], ["recovered"], []]


def test_unknown_twice_in_a_row_is_told_once_per_stretch():
    events = walk(["cannot_measure", "passing", "cannot_measure", "cannot_measure", "cannot_measure", "passing", "cannot_measure", "cannot_measure"])
    assert events == [[], [], [], ["cannot_measure"], [], [], [], ["cannot_measure"]]


def test_only_the_five_minute_task_counts_towards_unknown_twice_in_a_row():
    """A rescore checks after every result: two of those in a row are one moment, not an outage."""
    def after(last, state, periodic, breached=False, noticed=None):
        return alert_checks.check(state, breached=breached, last_state=last, noticed=noticed, had=True, has=True, periodic=periodic)

    for _ in range(3):
        assert after(None, "cannot_measure", False) == ([], False, None, None)
    first = after(None, "cannot_measure", True)
    assert first.events == [] and after(first.last_state, "cannot_measure", True).events == ["cannot_measure"]
    # one in between neither ends the stretch nor lets the notice be given twice
    assert after("cannot_measure", "passing", False, noticed="cannot_measure") == ([], False, "cannot_measure", "cannot_measure")
    # a breach and a recovery are told by any check
    assert after("passing", "failing", False).events == ["breached"]
    assert after("failing", "passing", False, breached=True).events == ["recovered"]


def test_silence_after_conversations_is_told_once():
    states = ["passing", "insufficient_data", "insufficient_data", "passing", "insufficient_data", "insufficient_data"]
    events = walk(states, [(True, True), (True, False), (False, False), (False, True), (True, False), (False, False)])
    assert events == [[], ["no_data"], [], [], ["no_data"], []]
    assert walk(["insufficient_data"], [(False, False)]) == [[]]  # a new project is not silence


def test_an_alert_that_is_off_says_nothing_and_stays_breached():
    off = alert_checks.check("off", breached=True, last_state="failing", noticed=None, had=True, has=False, periodic=True)
    assert off == ([], True, None, "failing")


def test_the_words_of_a_judge_outage_count_what_could_not_be_judged():
    now = health(True, 10, 0, 990, 0.9)
    assert alert_checks.message("cannot_measure", "Refunds", now) == "Judge errors: 990 of 1,000 could not be judged"
    body = alert_checks.payload("test", alert="A", metric="Refunds", window_hours=24, now=now)
    assert body["test"] is True and body["type"] == "alert.test" and (body["evaluations"], body["errors"], body["pass_rate"]) == (10, 990, 1.0)
    assert "test" not in alert_checks.payload("breached", alert="A", metric="Refunds", window_hours=24, now=now)


@pytest.fixture()
def hook():
    got, answer = [], [200]

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            got.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
            self.send_response(answer[0])
            self.end_headers()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/hook/SECRET", got, answer
    server.shutdown()
    server.server_close()


def test_a_hook_that_fails_is_tried_again_and_its_address_is_never_quoted(hook, monkeypatch):
    url, got, answer = hook
    assert asyncio.run(alert_checks.send(url, {"test": True})) == ("", False) and got == [{"test": True}]
    answer[0] = 503
    assert asyncio.run(alert_checks.send(url, {})) == ("Webhook answered 503", True)
    dead = asyncio.run(alert_checks.send("http://127.0.0.1:1/hook/SECRET", {}))
    assert dead.retry and dead.error.startswith("Webhook failed: ") and "SECRET" not in dead.error
    monkeypatch.setattr(settings, "env", "selfhost")
    refused = asyncio.run(alert_checks.send(url, {"token": "SECRET"}))
    assert refused.retry is False and refused.error.startswith("Webhook refused") and "SECRET" not in refused.error
