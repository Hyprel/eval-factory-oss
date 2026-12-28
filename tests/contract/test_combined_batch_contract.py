# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""UI Batch 1, the branches together: a title made from masked words reads [PERSON], without the code masking put on it, in the
conversations list and on the conversation page alike. The transcript itself keeps the coded word. Fictional data only."""
import pytest
from test_conversation_titles_contract import AGENT, caller, client, detail, make, titled  # noqa: F401

SAID = "This is [PERSON_ff69b1dd93], call me on [PHONE_NUMBER_0a1b2c3d4e] about [PERSON_77aa01]."
READ = "This is [PERSON], call me on [PHONE_NUMBER] about [PERSON]."


@pytest.mark.parametrize(("turns", "metadata", "source"), [
    ([AGENT, caller(SAID)], {}, "first_message"),
    ([AGENT, caller("hello")], {"summary": SAID}, "summary"),
    ([AGENT, caller("hello")], {"intent": SAID}, "intent"),
])
def test_a_masked_title_reads_without_codes_in_the_list_and_on_the_page(client, turns, metadata, source):  # noqa: F811
    cid = make(client, turns, metadata)
    assert titled(client, cid) == (READ, source)  # titled() also checks the list and the page agree
    assert detail(client, cid)["transcript"][1]["content"] == turns[1]["content"]
