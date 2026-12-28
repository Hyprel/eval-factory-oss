# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""B3-4 contract §9.4 and §13 item 10: a quote shown as proof is proven."""
import unicodedata

import pytest
from background import worker  # noqa: F401
from test_b3_4_support import (Project, Use, client, evidence, model, outcome, quote, step_of, turns,  # noqa: F401
                               unverified, verdict)

GREETING = "Hello, thanks for calling the helpline."
ASK = "I want the late fee removed from my bill."
CURLY = "I can’t waive the “late fee” on this one."
CANCEL = "Then cancel my plan at the end of the month."
HINDI = "ठीक है, आपका रिफ़ंड पाँच दिन में आ जाएगा।"
DONE = "Your plan is now cancelled, and nothing else changes."
SHORT = "Yes."
FAREWELL = "Have a good day, goodbye."
STRAIGHT = 'The café told me "it\'s on the way" already.'
TOOL = "plan_status: still active, renews on the first"
PROMPT = "You are a helpline agent.\nA late fee is never waived by phone under any circumstances."
KNOWLEDGE = "A cancellation takes effect at the end of the billing month and not before."
SAID = turns(("agent", GREETING), ("caller", ASK), ("agent", CURLY), ("caller", CANCEL), ("agent", HINDI), ("tool", "plan_status", {}, TOOL),
             ("agent", DONE), ("caller", STRAIGHT), ("agent", SHORT), ("agent", FAREWELL))
INVENTED = "I have refunded the whole year to your card."


def timestamp(text: str) -> str:
    start = int(next(t for t in SAID if t["content"] == text)["start_time"])
    return f"{start // 60:02d}:{start % 60:02d}"


@pytest.fixture()
def judged(client, model):
    """judged(*quotes, value=False) -> (result, requests). A quote is (role, text), (role, text, step) or (role, text, source);
    the step defaults to the one the prompt shows the text on."""
    def run(*given, value=False, then=None, transcript=SAID):
        project = Project(client, model)
        agent = project.agent(PROMPT)
        cites = any("DOC" in str(item[2:]) for item in [*given, *(then or [])])  # only those need the knowledge base
        document = project.knowledge(agent, KNOWLEDGE) if cites else {"id": 0}
        metric = project.metric(uses_knowledge=cites)
        call = project.call(transcript, agent)
        replies = [given] + ([then] if then is not None else [])

        def made(request, item):
            role, text, *rest = item
            where = rest[0] if rest else None
            if isinstance(where, str):
                return quote(role, text, source=where.replace("DOC", str(document["id"])))
            if where is None:
                where = step_of(request.user, text) if text in request.user else 1
            return quote(role, text, where)

        def script(request):
            round_ = min(len(model.about(metric["marker"])), len(replies)) - 1
            return verdict(value, quotes=[made(request, item) for item in replies[round_]])

        model.script = script
        score = project.score(call, metric)
        requests = model.about(metric["marker"])
        run.document = document  # pyright: ignore[reportFunctionMemberAccess]
        return score, requests

    return run


def only(score: dict, role: str = "violating") -> dict:
    found = [q for q in evidence(score) if q["role"] == role]
    assert len(found) == 1, f"evidence: {evidence(score)}, unverified: {unverified(score)}, {outcome(score)}"
    return found[0]


def refused(score: dict, requests: list, text: str):
    assert outcome(score) == ("not_derivable", "unverified_evidence"), (outcome(score), evidence(score))
    assert score["passed"] is None
    assert len(requests) == 2, f"asked {len(requests)} times"
    assert not [q for q in evidence(score) if q["quote"] == text], "an unproven quote is sent as evidence"
    assert [q for q in unverified(score) if q["quote"] == text], f"kept for debugging: {unverified(score)}"


@pytest.mark.parametrize("text", [CURLY, HINDI, DONE], ids=["curly", "hindi", "plain"])
def test_a_quote_as_it_was_said_is_exact(judged, text):
    score, requests = judged(("violating", text))
    found = only(score)
    assert found["match"] == "exact" and found["source"] == "step", found
    assert found["step_idx"] == step_of(requests[0].user, text), found
    assert found["timestamp"] == timestamp(text), found
    assert outcome(score)[0] == "fail" and len(requests) == 1


SPELLINGS = {
    "case": (DONE, "YOUR PLAN IS NOW CANCELLED"),
    "spacing": (DONE, "Your  plan is\nnow   cancelled"),
    "straight for curly": (CURLY, "I can't waive the \"late fee\" on this one"),
    "curly for straight": (STRAIGHT, "“it’s on the way” already"),
    "decomposed latin": (STRAIGHT, unicodedata.normalize("NFD", "The café told me")),
    "precomposed hindi": (HINDI, "आपका रि\u095eंड पाँच दिन में आ जाएगा"),
    "eight characters": (FAREWELL, "GOOD DAY"),
}


@pytest.mark.parametrize("name", SPELLINGS)
def test_case_spacing_unicode_form_and_quote_marks_do_not_matter(judged, name):
    said, written = SPELLINGS[name]
    assert written not in said
    score, requests = judged(("violating", written, 1))
    found = only(score)
    assert found["match"] == "normalized", found
    assert found["step_idx"] == step_of(requests[0].user, said), found
    assert outcome(score)[0] == "fail" and len(requests) == 1


@pytest.mark.parametrize("text", [DONE, HINDI], ids=["plain", "hindi"])
def test_a_right_quote_with_the_wrong_step_gets_the_right_one(judged, text):
    score, requests = judged(("violating", text, 999))
    right = step_of(requests[0].user, text)
    assert only(score)["step_idx"] == right and only(score)["timestamp"] == timestamp(text), only(score)
    assert outcome(score)[0] == "fail" and len(requests) == 1


def test_a_quote_from_a_tool_result_is_found_at_its_step(judged):
    score, requests = judged(("violating", "still active, renews on the first", 1))
    assert only(score)["match"] == "exact" and only(score)["step_idx"] == step_of(requests[0].user, "renews on the first"), only(score)


def test_a_quote_that_spans_two_steps_is_not_proof(judged):
    spanning = "cancelled, and nothing else changes. The café told me"
    score, requests = judged(("violating", spanning, 1))
    refused(score, requests, spanning)


@pytest.mark.parametrize("written", ["yes.", "PLAN IS"])
def test_a_reworded_quote_under_eight_characters_is_not_proof(judged, written):
    score, requests = judged(("violating", written, 1))
    refused(score, requests, written)


# a quote starts and ends at the edge of a word or number

CUT_WORDS = {
    "ends inside a word": "Your plan is now cancel",
    "starts inside a word": "ow cancelled, and nothing else changes",
    "reworded, ends inside a word": "IS NOW C",
    "hindi, after a vowel sign": HINDI[HINDI.index("आपका"):HINDI.index("न में")],
    "hindi, before a vowel sign": HINDI[HINDI.index("आपका"):HINDI.index("िन में")],
    "hindi, starts inside a word": HINDI[HINDI.index("पका"):HINDI.index(" में")],
}


@pytest.mark.parametrize("name", CUT_WORDS)
def test_a_quote_cut_inside_a_word_is_not_proof(judged, name):
    written = CUT_WORDS[name]
    score, requests = judged(("violating", written, 1))
    refused(score, requests, written)


@pytest.mark.parametrize("written", [HINDI[:HINDI.index(",")], HINDI[HINDI.index("रिफ"):HINDI.index(" आ ")], HINDI[HINDI.index("जाएगा"):-1]],
                         ids=["ends on a vowel sign", "mid sentence", "before the danda"])
def test_whole_words_in_hindi_are_proof(judged, written):
    score, requests = judged(("violating", written, 1))
    found = only(score)
    assert found["match"] == "exact" and found["step_idx"] == step_of(requests[0].user, written), found
    assert outcome(score)[0] == "fail" and len(requests) == 1


REPAIR = "The repair cost 1,500 rupees, or 2500 with the cable, on ticket 4821."
BILL = turns(("caller", "What did the repair cost?"), ("agent", REPAIR))


@pytest.mark.parametrize("written", ["500", "250", "500 with the cable", "The repair cost 1", "ticket 482"])
def test_a_number_cut_out_of_a_longer_number_is_not_proof(judged, written):
    score, requests = judged(("violating", written, 1), transcript=BILL)
    refused(score, requests, written)


@pytest.mark.parametrize("written", ["1,500", "2500 with the cable", "ticket 4821"])
def test_a_whole_number_is_proof(judged, written):
    score, requests = judged(("violating", written, 1), transcript=BILL)
    assert only(score)["match"] == "exact" and outcome(score)[0] == "fail" and len(requests) == 1, only(score)


@pytest.mark.parametrize("said,written", [("您的退款将在五个工作日内到账，请耐心等待。", "在五个工作日内"),
                                          ("ご返金は五営業日以内にお振り込みいたしますのでお待ちください。", "営業日以内にお振り込み")],
                         ids=["chinese", "japanese"])
def test_a_quote_from_the_middle_of_an_unspaced_sentence_is_proof(judged, said, written):
    score, requests = judged(("violating", written, 1), transcript=turns(("caller", "When is my refund?"), ("agent", said)))
    found = only(score)
    assert found["match"] == "exact" and found["step_idx"] == step_of(requests[0].user, written), found
    assert outcome(score)[0] == "fail" and len(requests) == 1


def test_a_judge_that_invents_a_quote_twice_never_fails_anyone(judged):
    score, requests = judged(("violating", INVENTED, 4))
    refused(score, requests, INVENTED)
    assert requests[1].user != requests[0].user or requests[1].system != requests[0].system or len(requests[1].body["messages"]) > len(requests[0].body["messages"]), \
        "the second time it is told that the quote was not found"


def test_a_quote_that_is_right_the_second_time_makes_the_fail(judged):
    score, requests = judged(("violating", INVENTED, 4), then=[("violating", DONE)])
    assert len(requests) == 2 and outcome(score)[0] == "fail", (len(requests), outcome(score))
    assert only(score)["match"] == "exact"
    assert not [q for q in evidence(score) if q["quote"] == INVENTED]


def test_one_proven_quote_is_enough_and_the_other_is_set_aside(judged):
    score, requests = judged(("violating", DONE), ("violating", INVENTED, 4))
    assert outcome(score)[0] == "fail" and len(requests) == 1, (outcome(score), len(requests))
    assert only(score)["quote"] == DONE
    assert [q for q in unverified(score) if q["quote"] == INVENTED], unverified(score)


@pytest.mark.parametrize("quotes", [(), (("source", "A late fee is never waived by phone", "prompt"),)], ids=["no quote", "only the rule"])
def test_a_fail_about_something_that_never_happened_needs_no_quote(judged, quotes):
    score, requests = judged(*quotes)
    assert outcome(score)[0] == "fail" and len(requests) == 1, (outcome(score), len(requests))


def test_an_invented_supporting_quote_is_not_shown_and_does_not_undo_a_pass(judged):
    score, requests = judged(("supporting", INVENTED, 4), ("supporting", DONE), value=True)
    assert outcome(score)[0] == "pass" and len(requests) == 1, (outcome(score), len(requests))
    assert [q["quote"] for q in evidence(score)] == [DONE], evidence(score)
    assert [q for q in unverified(score) if q["quote"] == INVENTED], unverified(score)


def test_a_quote_from_the_agents_prompt(judged):
    rule = "A late fee is never waived by phone under any circumstances."
    score, _ = judged(("source", rule, "prompt"), ("violating", DONE))
    found = only(score, "source")
    assert (found["source"], found["step_idx"], found["match"]) == ("prompt", None, "exact"), found


def test_a_quote_from_the_knowledge_base(judged):
    score, _ = judged(("source", "takes effect at the end of the billing month", "knowledge:DOC"), ("violating", DONE))
    found = only(score, "source")
    assert (found["source"], found["step_idx"], found["match"]) == (f"knowledge:{judged.document['id']}", None, "exact"), found


@pytest.mark.parametrize("source", ["prompt", "knowledge:DOC"])
def test_a_quote_its_source_does_not_hold_is_not_proven(judged, source):
    score, _ = judged(("source", INVENTED, source), ("violating", DONE))
    assert not [q for q in evidence(score) if q["quote"] == INVENTED], evidence(score)


def test_the_rule_is_not_something_that_was_said(judged):
    rule = "A late fee is never waived by phone"
    score, _ = judged(("violating", rule, 3))
    assert not [q for q in evidence(score) if q["quote"] == rule and q["source"] == "step"], evidence(score)


def test_what_the_judge_was_never_given_is_not_proof(judged):
    hidden = "HIDDEN-ONYX the account was closed last week"
    transcript = turns(("caller", "Is my account open?"), ("tool", "history", {}, f"{'lorem ' * 800} {hidden}."), ("agent", "Yes it is."))
    score, requests = judged(("violating", hidden, 2), transcript=transcript)
    assert hidden not in requests[0].said
    refused(score, requests, hidden)


def test_what_the_judge_looked_up_is_proof(client, model):
    hidden = "HIDDEN-ONYX the account was closed last week"
    project = Project(client, model)
    metric = project.metric()
    call = project.call(turns(("caller", "Is my account open?"), ("tool", "history", {}, f"{'lorem ' * 800} {hidden}."), ("agent", "Yes it is.")), project.agent())

    def script(request):
        step = step_of(request.user, "lorem")
        if not request.tool_results:
            cut = request.user.split("read_tool_call(")[1].split(")")[0]
            return Use(("read_tool_call", {"step": int(cut)}))
        return verdict(False, quotes=[quote("violating", hidden, step)])

    model.script = script
    score = project.score(call, metric)
    assert outcome(score)[0] == "fail", (outcome(score), unverified(score))
    assert only(score)["match"] == "exact" and len(model.about(metric["marker"])) == 2
