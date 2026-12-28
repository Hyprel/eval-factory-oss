# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""A test that takes over LIMIT_S, set-up and tear-down counted, fails the run and says so (tests/conftest.py)."""

LIMIT_S = 120

# Tests that must take longer, by node id (`path::name`), each with why.
ALLOWED = {
    "tests/contract/test_b2_5_speed_contract.py::test_19_thirty_days_of_300000_conversations_take_under_a_second":
        "it fills 300,000 conversations first (run by hand, with B2_5_SPEED=1)",
}
