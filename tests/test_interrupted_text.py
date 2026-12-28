# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Which jobs' interruption warns of a call. That the Test calls page has the server's text is in test_page_source.py."""
from app.services.jobs import INTERRUPTED


def test_only_work_that_phones_somebody_warns_of_a_call():
    from app import tasks
    from app.services import jobs

    assert {name for name in jobs.JOBS if tasks._interrupted(name) == INTERRUPTED} == {"run_simulation", "run_uat", "run_confirm"}
