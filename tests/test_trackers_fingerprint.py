# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""The fingerprint that says two problems are the same, and the marker that finds a ticket again."""
import pytest
from app.enums import Cause
from app.trackers.fingerprint import fingerprint, marker

# printf '1:7:42:not_followed' | shasum -a 256
PINNED = "f3dfe2dfb24023427f58329864b26365d11cf02f375c0f2fe086a341dc699b9e"


def test_the_fingerprint_never_changes_between_releases():
    assert fingerprint(7, 42, Cause.NOT_FOLLOWED) == PINNED


def test_different_problems_have_different_fingerprints():
    problems = [(7, 42), (8, 42), (7, 43), (42, 7), (1, 23), (12, 3), (123, 1), (1, 231)]
    found = {fingerprint(agent, metric, cause) for agent, metric in problems for cause in Cause}
    assert len(found) == len(problems) * len(Cause)


@pytest.mark.parametrize("bad", [None, True, 0, -1, "7", 1.5, 7.0])
def test_an_id_that_is_not_a_positive_integer_is_refused(bad):
    with pytest.raises(ValueError):
        fingerprint(bad, 42, Cause.NOT_FOLLOWED)
    with pytest.raises(ValueError):
        fingerprint(7, bad, Cause.NOT_FOLLOWED)


@pytest.mark.parametrize("bad", [None, "", "made_up"])
def test_a_cause_that_is_not_a_cause_is_refused(bad):
    with pytest.raises(ValueError):
        fingerprint(7, 42, bad)


def test_the_marker_is_vb_and_the_first_24_characters():
    assert marker(PINNED) == "vbf3dfe2dfb24023427f583298"


@pytest.mark.parametrize("bad", [
    "",
    PINNED[:-1],
    PINNED + "0",
    PINNED.upper(),
    "g" + PINNED[1:],
    PINNED + "\n",
    PINNED[:-1] + "\n",
    "\uff11" + PINNED[1:],  # a full-width 1, which int(text, 16) accepts
    "vbf3dfe2dfb24023427f583298",
])
def test_a_marker_is_made_only_from_a_fingerprint(bad):
    with pytest.raises(ValueError):
        marker(bad)
