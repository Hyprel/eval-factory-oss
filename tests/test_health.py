# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""services/health.py: an unknown result is never good news (Bucket 3 contract, §11)."""
from types import SimpleNamespace

import pytest

from app.services.health import health, of_counts


@pytest.mark.parametrize("passed, failed, unknown, state", [
    (990, 10, 0, "passing"), (10, 0, 990, "cannot_measure"), (0, 0, 1000, "cannot_measure"), (0, 50, 950, "cannot_measure"),
    (790, 210, 0, "failing"), (412, 6, 12, "passing"), (6, 14, 2, "failing"), (2, 17, 0, "insufficient_data"),
])
def test_the_table_of_the_contract(passed, failed, unknown, state):
    assert health(True, passed, failed, unknown, 0.9)["state"] == state


def test_off_comes_first_and_nothing_is_divided_by_zero():
    assert health(False, 0, 0, 0, 0.9)["state"] == "off"
    empty = health(True, 0, 0, 0, 0.9, min_results=0)
    assert empty["state"] == "insufficient_data" and (empty["rate"], empty["rate_low"], empty["rate_high"]) == (None, None, None)


def test_rates_and_exact_target():
    h = health(True, 18, 2, 0, 0.9)
    assert (h["state"], h["rate"], h["rate_low"], h["rate_high"], h["applicable"]) == ("passing", 0.9, 0.9, 0.9, 20)
    h = health(True, 17, 1, 2, 0.9)
    assert (h["state"], h["rate"], h["rate_low"], h["rate_high"]) == ("cannot_measure", 17 / 18, 0.85, 0.95)


def test_an_alert_can_ask_for_fewer_results():
    assert health(True, 3, 0, 0, 0.9, min_results=3)["state"] == "passing"
    assert health(True, 3, 0, 0, 0.9)["state"] == "insufficient_data"


def test_counts_say_what_the_unknown_ones_are():
    h = of_counts(True, SimpleNamespace(passed=10, failed=0, error=980, not_derivable=7, overdue=3, not_applicable=5, eligible=1005), 0.9)
    assert h["unknown"] == 990 and h["applicable"] == 1000 and h["state"] == "cannot_measure"
    assert h["unknown_by"] == {"error": 980, "not_derivable": 7, "overdue": 3}
