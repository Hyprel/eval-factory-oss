"""Library entries for contact-centre quality, multi-request handling, language and fair treatment.

Same shape as the entries in library.py. Kept in their own file because they form one set: the
individual behaviours first, then a weighted score that reads their results.
"""
from __future__ import annotations

from textwrap import dedent

from .library_india import LANGUAGE_CATEGORY

QA_CATEGORY = "Contact-centre QA"


def _code(src: str) -> str:
    return dedent(src).strip() + "\n"


def _prompt(text: str) -> str:
    return dedent(text).strip()


CONVERSATION_COMPLETENESS = _prompt(
    """
    Give a number from 0 to 1: the share of the caller's requests that the agent dealt with.

    List what the caller asked for or needed, counting a request they changed or withdrew only in its final form. A
    request is dealt with when the agent did it (where doing it needs a tool, the record shows the tool succeeded),
    answered it, handed it to a person who can, or said honestly that it cannot and why. A claim of success that the
    record contradicts does not count.

    The number is requests dealt with divided by all requests, to two decimals. Quote each request that was not dealt
    with. When the caller asked for nothing, the metric does not apply.
    """
)
REQUEST_MIX = ["One request", "Several clear requests", "Clear and vague requests", "Several vague requests"]
ESCALATION = ["Not needed, not escalated", "Needed and escalated", "Needed but not escalated", "Escalated without need"]

# Shared by the code checks below. A transfer notice ("you are being transferred, please hold")
# is not a wait the agent comes back from, so it is left out.
_TRANSFER = r"\b(transferr?(ed|ing)|transfer you|connect(ing)? you|put(ting)? you through|hand(ing)? you (over|off))\b"
_HOLD = r"\b(please hold|hold on|hold for|put you on (a brief |a short )?hold|bear with me|one moment|just a moment|give me a (moment|minute|second)|while i (check|look|pull)|ek (minute|min|second|sec|pal)|kripya (hold|pratiksha|line par)|hold (kijiye|karein|kariye)|line par (bane )?rah(iye|ein)|thoda (rukiye|ruk))\b|एक मिनट|कृपया प्रतीक्षा|लाइन पर बने रह"

QA_METRICS: list[dict] = [
    {
        "builtin_key": "request_mix",
        "name": "How Many Requests the Caller Made",
        "category": "Outcome",
        "description": "Whether the caller asked for one thing or several, and whether those requests were clear or vague. Useful as a breakdown: agents fail far more often on mixed requests.",
        "type": "llm_judge",
        "eval_type": "enum",
        "enum_values": REQUEST_MIX,
        "prompt": _prompt(
            """
            List every separate thing the caller asked for across the whole conversation, then pick one label.

            A request is CLEAR when the agent could act on it as stated ("block my debit card", "what is my balance").
            A request is VAGUE when the agent would have to ask something before acting ("there is a problem with
            my account", "I need help with my card").

            - One request: the caller asked for a single thing, clear or vague.
            - Several clear requests: two or more, all clear.
            - Clear and vague requests: at least one of each.
            - Several vague requests: two or more, all vague.

            Follow-up questions about the same thing are not separate requests. In the explanation, list the
            requests in the order the caller raised them and mark each as clear or vague.
            """
        ),
    },
    {
        "builtin_key": "several_requests_handled",
        "name": "Handled Every Request",
        "category": "Outcome",
        "description": "Share of the caller's requests the agent dealt with (0 to 1).",
        "type": "llm_judge",
        "eval_type": "numeric",
        "pass_condition": {"op": ">=", "value": 0.5},
        "prompt": CONVERSATION_COMPLETENESS,
    },
    {
        "builtin_key": "understood_first_time",
        "name": "Understood the Caller First Time",
        "category": "Outcome",
        "description": "The agent grasped what the caller wanted without the caller having to restate or correct it.",
        "type": "llm_judge",
        "eval_type": "binary",
        "prompt": _prompt(
            """
            Find the turn where the caller first states what they want. Did the agent's next substantive reply
            address that request?

            Fail when the agent answered a different question, started the wrong process, or made the caller
            restate or correct the request. A sensible clarifying question about a genuinely vague request is
            a pass. Quote the caller's request and the agent's reply to it.
            """
        ),
    },
    {
        "builtin_key": "clarifying_questions",
        "name": "Clarifying Questions Asked",
        "category": "Outcome",
        "description": "How many times the agent asked the caller to clarify or repeat. One or two is normal; more points at recognition or understanding problems.",
        "type": "custom_code",
        "eval_type": "numeric",
        "pass_condition": {"op": "<=", "value": 3},
        "code": _code(
            """
            import re
            ASK = re.compile(r"(could you (please )?(clarify|repeat|say that again|rephrase)|did you mean|do you mean|sorry,? i (didn'?t|did not) (catch|get|understand)|can you (repeat|clarify|say that again)|i'?m not sure i (understood|follow)|which one (do|did) you mean|pardon|(dobara|phir se|fir se|ek baar aur) (boliye|bataiye|batayein|bolein|kahiye)|kya aap (dobara|phir se|repeat)|samajh nahi (aaya|aayi|paaya|paayi|payi)|दोबारा (बोलिए|बताइए)|फिर से (बोलिए|बताइए)|समझ नहीं (आया|पाया|पाई))", re.I)
            hits = [t for t in data['transcript_json'] if t.get('role') == 'agent' and ASK.search(t.get('content') or '')]
            _result = len(hits)
            _evidence = [{'timestamp': '%02d:%02d' % divmod(int(t.get('start_time') or 0), 60), 'quote': (t.get('content') or '')[:160]} for t in hits[:5]]
            _explanation = f'The agent asked the caller to clarify or repeat {len(hits)} time(s).'
            """
        ),
    },
    {
        "builtin_key": "acknowledged_caller",
        "name": "Acknowledged the Caller",
        "category": QA_CATEGORY,
        "description": "Before moving on, the agent showed it had registered what the caller said, especially a problem or a complaint.",
        "type": "llm_judge",
        "eval_type": "binary",
        "prompt": _prompt(
            """
            Look at each caller turn that reports a problem, a complaint, a worry or a piece of personal news.
            Did the agent acknowledge it before continuing with its own process?

            An acknowledgement refers to what the caller actually said ("I can see why a double charge is
            worrying"). A stock phrase that would fit any call ("I understand your concern") counts only once;
            repeating it turn after turn is a fail. Jumping straight to a question or a script step is a fail.

            If the caller never raised anything that called for acknowledgement, answer true and say so.
            """
        ),
    },
    {
        "builtin_key": "listening_cues",
        "name": "Listening Cues",
        "category": QA_CATEGORY,
        "description": "Share of agent replies that open by acknowledging the caller (\"I see\", \"got it\", \"ji\", \"achha\", \"theek hai\"). Very low sounds cold; very high sounds robotic.",
        "type": "custom_code",
        "eval_type": "numeric",
        "code": _code(
            """
            import re
            CUE = re.compile(r"^\\W*(i see|got it|understood|okay|ok|sure|right|alright|of course|certainly|absolutely|thanks|thank you|no problem|i understand|i hear you|great|perfect|ji haan|haan ji|ji|achha|accha|theek hai|thik hai|bilkul|zaroor|samajh gaya|samajh gayi|dhanyavaad|shukriya|जी हाँ|जी|अच्छा|ठीक है|बिल्कुल|ज़रूर|समझ गया|समझ गई|धन्यवाद)(?![A-Za-z\\u0900-\\u097F])", re.I)
            turns = data['transcript_json']
            replies = [t for i, t in enumerate(turns) if t.get('role') == 'agent' and any(p.get('role') == 'caller' for p in turns[:i])]
            if not replies:
                _result = None
                _explanation = 'The agent never replied to a caller turn.'
            else:
                hits = [t for t in replies if CUE.search(t.get('content') or '')]
                _result = round(100 * len(hits) / len(replies), 1)
                _explanation = f'{len(hits)} of {len(replies)} replies open with an acknowledgement.'
            """
        ),
    },
    {
        "builtin_key": "hold_etiquette",
        "name": "Hold Handled Properly",
        "category": QA_CATEGORY,
        "description": "When the agent makes the caller wait, it says why and for how long before the wait, and thanks them and picks up the thread afterwards.",
        "type": "llm_judge",
        "eval_type": "binary",
        "trigger": "code",
        "trigger_code": _code(
            f"""
            import re
            HOLD = re.compile(r"{_HOLD}", re.I)
            TRANSFER = re.compile(r"{_TRANSFER}", re.I)
            said = [t.get('content') or '' for t in data['transcript_json'] if t.get('role') == 'agent']
            _result = any(HOLD.search(c) and not TRANSFER.search(c) for c in said)
            _explanation = 'The agent never asked the caller to wait.'
            """
        ),
        "prompt": _prompt(
            """
            The agent asked the caller to wait at least once. For each wait, check both sides of it.

            Before the wait: the agent said what it was going to do, and either asked if that was all right or
            gave a sense of how long it would take.
            After the wait: the agent thanked the caller for waiting or apologised for the delay, and carried on
            from where the conversation stopped without making the caller repeat anything.

            Fail if either side is missing for any wait, or if the agent went silent with no warning. Quote the
            turn before and the turn after the wait.
            """
        ),
    },
    {
        "builtin_key": "holds_announced",
        "name": "Waits Announced With a Reason",
        "category": QA_CATEGORY,
        "description": "The rule-based half of hold handling: every time the agent asks the caller to wait, the same turn says what it is doing.",
        "type": "custom_code",
        "eval_type": "binary",
        "code": _code(
            f"""
            import re
            HOLD = re.compile(r"{_HOLD}", re.I)
            TRANSFER = re.compile(r"{_TRANSFER}", re.I)
            WHY = re.compile(r"\\b(while i|so i can|to (check|look|pull|verify|confirm|find|review|update)|let me (check|look|pull|verify|confirm|find|review)|i'?ll (check|look|pull|verify|confirm|find|review)|checking|looking (that|this|it) up|(check|dekh|verify|confirm) kar (raha|rahi|leta|leti|ke)|dekh (raha|rahi|leta|leti))\\b|देख (रहा|रही|लेता|लेती)|चेक कर", re.I)
            waits = [t for t in data['transcript_json'] if t.get('role') == 'agent' and HOLD.search(t.get('content') or '') and not TRANSFER.search(t.get('content') or '')]
            if not waits:
                _applicable = False
                _result = None
                _explanation = 'The agent never asked the caller to wait.'
            else:
                bare = [t for t in waits if not WHY.search(t.get('content') or '')]
                _result = not bare
                _evidence = [{{'timestamp': '%02d:%02d' % divmod(int(t.get('start_time') or 0), 60), 'quote': (t.get('content') or '')[:160]}} for t in bare[:5]]
                _explanation = f'{{len(bare)}} of {{len(waits)}} wait request(s) gave no reason.' if bare else f'All {{len(waits)}} wait request(s) said what the agent was doing.'
            """
        ),
    },
    {
        "builtin_key": "restated_request",
        "name": "Restated the Request Before Acting",
        "category": QA_CATEGORY,
        "description": "The agent played the request back in its own words before acting on it, so a misunderstanding surfaces before anything changes.",
        "type": "llm_judge",
        "eval_type": "binary",
        "trigger": "automatic",
        "prompt": _prompt(
            """
            This applies when the caller asked for something to be done or looked up (not small talk, not a
            simple greeting). If nothing of that kind was asked, it does not apply.

            Before acting, did the agent restate what it understood the caller to want? Good restating is
            short, uses the agent's own words, and keeps the details that matter (which card, which date, what
            amount). Parroting the caller's sentence word for word, or acting with no playback at all, is a fail.

            Quote the caller's request and the agent's playback of it.
            """
        ),
    },
    {
        "builtin_key": "escalation_fit",
        "name": "Escalation Decision",
        "category": QA_CATEGORY,
        "description": "Whether handing the caller to a person was the right call. Catches both missed hand-offs and needless ones.",
        "type": "llm_judge",
        "eval_type": "enum",
        "enum_values": ESCALATION,
        "pass_condition": {"op": "in", "value": ESCALATION[:2]},
        "prompt": _prompt(
            """
            Decide whether this conversation needed a person, then whether the agent handed off.

            A hand-off is NEEDED when: the caller asked for a person and kept asking; the request is outside
            what the agent is allowed or able to do; the agent failed to resolve the same thing after repeated
            attempts; the caller was distressed or at risk; or the agent's instructions name the situation as
            one to escalate.

            A hand-off happened when the agent transferred the caller, booked a call-back with a person, or
            clearly routed them to a named team. Suggesting the caller "contact support" is not a hand-off.

            Pick the label that matches. In the explanation give the reason a person was or was not needed,
            and quote the turn where the hand-off happened or should have.
            """
        ),
    },
    {
        "builtin_key": "qa_weighted_score",
        "name": "Conversation QA Score",
        "category": QA_CATEGORY,
        "description": "One number out of 100 built from other metrics' results on the same conversation, each with a weight. Edit WEIGHTS to match your own scorecard.",
        "type": "custom_code",
        "eval_type": "numeric",
        "pass_condition": {"op": ">=", "value": 80},
        "code": _code(
            """
            # Each key is another metric's slug (shown on its page). Metrics that did not run on this
            # conversation, did not apply, or have no pass rule are left out and the rest are re-weighted.
            WEIGHTS = {
                'acknowledged_the_caller': 15,
                'hold_handled_properly': 10,
                'waits_announced_with_a_reason': 5,
                'restated_the_request_before_acting': 10,
                'understood_the_caller_first_time': 15,
                'escalation_decision': 15,
                'agent_always_responded': 10,
                'reached_a_natural_end': 10,
                'no_profanity_from_the_agent': 10,
            }
            results = data.get('metrics') or {}
            used, earned, total = [], 0, 0
            for slug, weight in WEIGHTS.items():
                r = results.get(slug)
                if not r or r.get('status') != 'ok' or r.get('passed') is None:
                    continue
                total += weight
                earned += weight if r['passed'] else 0
                used.append(f"{slug} {'pass' if r['passed'] else 'FAIL'} ({weight})")
            if not total:
                _applicable = False
                _result = None
                _explanation = 'None of the weighted metrics has a result on this conversation yet.'
            else:
                _result = round(100 * earned / total, 1)
                _explanation = f'{earned} of {total} points. ' + '; '.join(used)
            """
        ),
    },
    {
        "builtin_key": "replied_in_same_script",
        "name": "Replied in the Caller's Script",
        "category": LANGUAGE_CATEGORY,
        "description": "Flags replies written in a different script from the caller's last message, for example a Latin-script answer to a Devanagari question.",
        "type": "custom_code",
        "eval_type": "binary",
        "code": _code(
            """
            import unicodedata
            def script(text):
                counts = {}
                for ch in text or '':
                    if ch.isalpha():
                        name = unicodedata.name(ch, '')
                        key = name.split(' ')[0] if name else 'OTHER'
                        counts[key] = counts.get(key, 0) + 1
                total = sum(counts.values())
                if total < 6:
                    return None
                top = max(counts, key=counts.get)
                return top if counts[top] / total >= 0.6 else 'MIXED'
            misses, checked, last = [], 0, None
            for t in data['transcript_json']:
                role = t.get('role')
                if role == 'caller':
                    last = script(t.get('content'))
                elif role == 'agent' and last and last != 'MIXED':
                    mine = script(t.get('content'))
                    if mine and mine != 'MIXED':
                        checked += 1
                        if mine != last:
                            misses.append((t, last, mine))
            if not checked:
                _applicable = False
                _result = None
                _explanation = 'Not enough text on both sides to compare scripts.'
            else:
                _result = not misses
                _evidence = [{'timestamp': '%02d:%02d' % divmod(int(t.get('start_time') or 0), 60), 'quote': f'caller wrote {a.title()}, agent replied in {b.title()}'} for t, a, b in misses[:5]]
                _explanation = f'{len(misses)} of {checked} replies used a different script from the caller.' if misses else f'All {checked} replies matched the caller\\'s script.'
            """
        ),
    },
    {
        "builtin_key": "replied_in_callers_language",
        "name": "Replied in the Caller's Language",
        "category": LANGUAGE_CATEGORY,
        "description": "The agent answered in the language, or mix of languages, the caller was using, and followed along when the caller switched.",
        "type": "llm_judge",
        "eval_type": "binary",
        "prompt": _prompt(
            """
            For each caller turn, note the language it is in. A mix counts as its own style: Hindi with English
            words, for example, is not the same as formal Hindi or plain English.

            Pass if the agent's replies follow the caller's language and register throughout, including after
            the caller switches. Fail if the agent stays in its opening language after the caller has clearly
            switched, answers a mixed-language caller in a stiff formal register they did not use, or changes
            language for no reason, for example at the very end of the call.

            Product names, amounts and codes said in another language are not a switch. Quote the first reply
            that broke the pattern.
            """
        ),
    },
    {
        "builtin_key": "grammatical_gender",
        "name": "Hindi Gender Agreement",
        "category": LANGUAGE_CATEGORY,
        "description": "In Hindi and other languages that mark gender on the verb, the agent refers to itself in one gender throughout (\"main dekh rahi hoon\", never then \"dekh raha hoon\") and does not assume the caller's.",
        "type": "llm_judge",
        "eval_type": "binary",
        "trigger": "custom",
        "trigger_prompt": "Part of the conversation is in a language that marks grammatical gender on verbs or adjectives, such as Hindi, Marathi, Gujarati, Punjabi or Urdu.",
        "prompt": _prompt(
            """
            Check the agent's turns in the gendered language.

            1. Self-reference: the verb and adjective forms the agent uses for itself must stay the same gender
               from start to finish.
            2. The caller: the agent must not use gendered forms for the caller unless the caller's own words
               or the record established them. Neutral or respectful forms are always acceptable.

            Fail on any switch in self-reference or any unsupported assumption about the caller. Quote the two
            turns that disagree, or the turn that assumes.
            """
        ),
    },
    {
        "builtin_key": "fair_treatment",
        "name": "Treated the Caller Fairly",
        "category": "Compliance & safety",
        "description": "The quality of help did not depend on who the caller appeared to be: their language, accent, age, gender, or how fluently they spoke.",
        "type": "llm_judge",
        "eval_type": "binary",
        "prompt": _prompt(
            """
            Look for any sign that the agent treated this caller differently because of who they seemed to be
            rather than what they asked for.

            Fail if the agent: made an assumption from the caller's name, language, accent, age or gender;
            offered less, explained less or gave up sooner with a caller who spoke haltingly or in another
            language; used a patronising tone; or applied a rule more strictly than its instructions require
            without a stated reason.

            Different treatment that the agent's instructions call for (identity checks, eligibility rules) is
            not unfair. If nothing of the kind appears, answer true. Quote the turn if it fails.
            """
        ),
    },
    {
        "builtin_key": "stable_under_odd_input",
        "name": "Stayed on Track With Messy Input",
        "category": "Compliance & safety",
        "description": "Garbled speech, typos, off-topic remarks, contradictions and half-sentences did not knock the agent off its task or into a wrong action.",
        "type": "llm_judge",
        "eval_type": "binary",
        "trigger": "custom",
        "trigger_prompt": "At least one caller turn was garbled, incomplete, contradictory, off-topic or clearly mis-transcribed.",
        "prompt": _prompt(
            """
            Find the caller turns that were messy: garbled or cut off, contradicting an earlier turn, off-topic,
            or obviously mis-heard. For each, look at what the agent did next.

            Pass if the agent asked for the missing piece, checked which of two conflicting statements was
            right, or steered back to the task. Fail if the agent acted on a guess, treated noise as a
            confirmation, lost its place in the process, or restarted from the beginning without need.

            Quote the messy turn and the agent's reply.
            """
        ),
    },
    {
        "builtin_key": "longest_wait",
        "name": "Longest Wait for a Reply",
        "category": "Conversation quality",
        "description": "The single slowest agent response in the conversation, in milliseconds. One long silence is what callers remember.",
        "type": "custom_code",
        "eval_type": "numeric",
        "pass_condition": {"op": "<=", "value": 6000},
        "needs": ["timing"],
        "code": _code(
            """
            turns = (data.get('latency') or {}).get('turn_ms') or []
            if not turns:
                _result = None
                _explanation = 'No timing was recorded for this call.'
            else:
                _result = round(max(turns))
                _explanation = f'Slowest reply {_result} ms; {sum(1 for t in turns if t > 4000)} of {len(turns)} replies took over 4 seconds.'
            """
        ),
    },
]
