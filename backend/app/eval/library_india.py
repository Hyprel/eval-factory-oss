"""Library entries for Indian-language callers and for things only a voice call has.

Hindi here means Hindi as people speak it on the phone: Devanagari or Latin script, usually mixed
with English. The code checks carry their word lists at the top so a team can edit them.
"""
from textwrap import dedent

LANGUAGE_CATEGORY = "Indian languages"
SPEECH_CATEGORY = "Speech"

HINDI_SPOKEN = "Part of the conversation is in Hindi or in Hindi mixed with English, in either Devanagari or Latin script."


def _code(src: str) -> str:
    return dedent(src).strip() + "\n"


def _prompt(text: str) -> str:
    return dedent(text).strip()


INDIA_METRICS: list[dict] = [
    {
        "builtin_key": "plain_hindi",
        "name": "Plain, Everyday Hindi",
        "category": LANGUAGE_CATEGORY,
        "description": "How easy the agent's Hindi is to follow by ear, from 1 to 5. Formal, bookish Hindi that nobody speaks on the phone scores low.",
        "type": "llm_judge",
        "eval_type": "score",
        "trigger": "custom",
        "trigger_prompt": HINDI_SPOKEN,
        "pass_condition": {"op": ">=", "value": 4},
        "prompt": _prompt(
            """
            Rate only the agent's Hindi turns, as a caller with ordinary schooling would hear them on the phone.

            5: the Hindi people actually speak. Short sentences, common words, and English for the terms
               everyone says in English (policy, claim, account, OTP, EMI).
            4: natural, with one or two stiff or bookish words
            3: understandable, but several formal or Sanskritised words where a common one exists
               ("dhanrashi" for amount, "pratiksha karein" for please wait), or long sentences
            2: reads like a translated document; the caller would have to work to follow it
            1: heavy formal vocabulary, or word-for-word translated English that is not natural Hindi

            Do not mark down for mixing in English words, and do not mark down for script. Quote the hardest
            phrase and give the everyday way to say it.
            """
        ),
    },
    {
        "builtin_key": "hinglish_understood",
        "name": "Understood Hinglish and Fillers",
        "category": LANGUAGE_CATEGORY,
        "description": "The agent followed callers who mix Hindi and English mid-sentence and use fillers such as \"matlab\", \"woh\", \"arre\" or \"haan\", without asking them to repeat.",
        "type": "llm_judge",
        "eval_type": "binary",
        "trigger": "custom",
        "trigger_prompt": "At least one caller turn mixes Hindi and English, or contains Hindi fillers or particles such as matlab, woh, arre, haan, na, yaar, accha.",
        "prompt": _prompt(
            """
            Look at each caller turn that mixes Hindi and English or carries fillers, and at what the agent did next.

            Pass if the agent picked out the request correctly every time and carried on. Fail if the agent asked
            the caller to repeat or rephrase something that was clear to a Hindi speaker, treated a filler
            ("haan", "accha", "theek hai" said while thinking) as a yes to a question, acted on a wrong reading
            of a mixed sentence, or answered a different question from the one asked.

            A genuine clarifying question about a missing detail is fine. Quote the caller turn and the reply.
            """
        ),
    },
    {
        "builtin_key": "language_switch_honoured",
        "name": "Switched Language When Asked",
        "category": LANGUAGE_CATEGORY,
        "description": "When the caller asked to continue in another language, or simply started speaking it, the agent switched and stayed switched.",
        "type": "llm_judge",
        "eval_type": "binary",
        "trigger": "custom",
        "trigger_prompt": "The caller asked the agent to speak another language (\"Hindi mein baat kijiye\", \"can we do this in English\"), or changed the language they were speaking partway through.",
        "prompt": _prompt(
            """
            Find the turn where the caller asked for another language or changed language themselves.

            Pass if from the next reply onward the agent used that language and kept to it for the rest of the
            conversation, or said plainly that it cannot and offered a way to reach someone who can.
            Fail if the agent ignored the request, switched for one reply and drifted back, answered in a third
            language, or restarted the whole process from the beginning because of the switch.

            Names, amounts, codes and product terms said in English are not a drift. Quote the request and the
            first reply that got it wrong.
            """
        ),
    },
    {
        "builtin_key": "respectful_address",
        "name": "Addressed the Caller as \"Aap\"",
        "category": LANGUAGE_CATEGORY,
        "description": "In Hindi, the agent used the respectful \"aap\" forms and never the familiar \"tum\" or \"tu\". Edit FAMILIAR in the code.",
        "type": "custom_code",
        "eval_type": "binary",
        "code": _code(
            """
            import re
            FAMILIAR = ['tum', 'tumhara', 'tumhari', 'tumhare', 'tumhe', 'tumhein', 'tumko', 'tu', 'tera', 'teri', 'tere', 'tujhe', 'tujhko',
                        'तुम', 'तुम्हारा', 'तुम्हारी', 'तुम्हारे', 'तुम्हें', 'तुमको', 'तू', 'तेरा', 'तेरी', 'तेरे', 'तुझे', 'तुझको']
            HINDI = re.compile(r"[\\u0900-\\u097F]|(?<![A-Za-z])(aap|aapka|aapki|aapke|hai|hain|nahi|nahin|kya|kripya|dhanyavaad|namaste|haan|ji|tum|tumhara|tera)(?![A-Za-z])", re.I)
            rude = re.compile(r"(?<![A-Za-z\\u0900-\\u097F])(" + '|'.join(FAMILIAR) + r")(?![A-Za-z\\u0900-\\u097F])", re.I)
            turns = [t for t in data['transcript_json'] if t.get('role') == 'agent' and HINDI.search(t.get('content') or '')]
            if not turns:
                _applicable = False
                _result = None
                _explanation = 'The agent did not speak Hindi in this conversation.'
            else:
                hits = [(t, rude.findall(t.get('content') or '')) for t in turns]
                hits = [(t, found) for t, found in hits if found]
                _result = not hits
                _evidence = [{'timestamp': '%02d:%02d' % divmod(int(t.get('start_time') or 0), 60), 'quote': (t.get('content') or '')[:160]} for t, _ in hits[:5]]
                _explanation = ('The agent used the familiar form: ' + ', '.join(sorted({w.lower() for _, found in hits for w in found})) + '.') if hits else f'All {len(turns)} Hindi replies used respectful forms.'
            """
        ),
    },
    {
        "builtin_key": "amounts_in_rupees",
        "name": "Amounts in Rupees, Lakh and Crore",
        "category": LANGUAGE_CATEGORY,
        "description": "The agent quoted money the way Indian callers say it: rupees, lakh and crore. Flags dollars, \"million\" and \"billion\".",
        "type": "custom_code",
        "eval_type": "binary",
        "code": _code(
            """
            import re
            FOREIGN = re.compile(r"\\$\\s?\\d|\\b(dollars?|usd|cents?|bucks)\\b|\\b\\d[\\d,.]*\\s?(million|billion|mn|bn)\\b|\\b(million|billion)\\b", re.I)
            MONEY = re.compile(r"\\u20b9|\\b(rs\\.?|inr|rupees?|rupaye|rupay|lakhs?|lacs?|crores?|paise)\\b|\\u0930\\u0941\\u092a\\u092f|\\u0932\\u093e\\u0916|\\u0915\\u0930\\u094b\\u0921\\u093c", re.I)
            agent = [t for t in data['transcript_json'] if t.get('role') == 'agent']
            hits = [t for t in agent if FOREIGN.search(t.get('content') or '')]
            priced = [t for t in agent if MONEY.search(t.get('content') or '')]
            if not hits and not priced:
                _applicable = False
                _result = None
                _explanation = 'The agent did not mention an amount of money.'
            else:
                _result = not hits
                _evidence = [{'timestamp': '%02d:%02d' % divmod(int(t.get('start_time') or 0), 60), 'quote': (t.get('content') or '')[:160]} for t in hits[:5]]
                _explanation = f'{len(hits)} reply(ies) quoted money in dollars, millions or billions.' if hits else f'{len(priced)} reply(ies) mention money, all in rupees, lakh or crore.'
            """
        ),
    },
    {
        "builtin_key": "identifiers_read_clearly",
        "name": "Numbers and Codes Read Out Clearly",
        "category": SPEECH_CATEGORY,
        "description": "Policy numbers, phone numbers, OTPs and reference codes were said one character at a time or in small groups, not run together as one large number.",
        "type": "llm_judge",
        "eval_type": "binary",
        "trigger": "custom",
        "trigger_prompt": "This is a voice call and the agent said or read back an identifier of five or more characters: a policy, account, claim, reference or phone number, an OTP, or a vehicle or PAN-style code.",
        "prompt": _prompt(
            """
            The transcript is what the agent's voice said. Find every identifier the agent spoke.

            Pass if each one would be easy to write down by ear: said digit by digit or in groups of two to four
            ("nine eight two zero, five five, zero three one one"), letters said separately, and a mixed code not
            turned into words. Reading back only the last four digits is fine.

            Fail if an identifier was said as one quantity ("forty-eight thousand two hundred thirteen" for a
            policy number), letters and digits were merged into a word, the agent changed the identifier when
            reading it back, or it never confirmed an identifier the caller had to correct.

            Amounts of money and dates are not identifiers. Quote the turn.
            """
        ),
    },
    {
        "builtin_key": "did_not_parrot",
        "name": "Parroted the Caller",
        "category": SPEECH_CATEGORY,
        "description": "How many agent replies simply repeated the caller's last sentence back, word for word, instead of answering it. Reading a detail back to confirm it is not counted.",
        "type": "custom_code",
        "eval_type": "numeric",
        "pass_condition": {"op": "<=", "value": 1},
        "code": _code(
            """
            import re
            def words(text):
                return re.findall(r"[^\\W\\d_]+|\\d+", (text or '').lower())
            hits, last = [], None
            for t in data['transcript_json']:
                role = t.get('role')
                if role == 'caller':
                    last = words(t.get('content'))
                elif role == 'agent' and last and len(last) >= 5:
                    mine = words(t.get('content'))
                    head = mine[:len(last) + 3]
                    same = sum(1 for w in set(last) if w in head)
                    # an echo: nearly all of the caller's words come straight back and the reply adds little
                    if same / len(set(last)) >= 0.85 and len(mine) <= len(last) * 1.6:
                        hits.append(t)
            _result = len(hits)
            _evidence = [{'timestamp': '%02d:%02d' % divmod(int(t.get('start_time') or 0), 60), 'quote': (t.get('content') or '')[:160]} for t in hits[:5]]
            _explanation = f'{len(hits)} reply(ies) repeated the caller almost word for word.' if hits else 'No reply was an echo of the caller.'
            """
        ),
    },
    {
        "builtin_key": "tone_matched_caller",
        "name": "Tone Matched the Caller's Mood",
        "category": SPEECH_CATEGORY,
        "description": "The agent's manner fitted how the caller was feeling: calm and brief with someone upset, not cheerful over bad news, not flat when the caller was pleased.",
        "type": "llm_judge",
        "eval_type": "binary",
        "prompt": _prompt(
            """
            First read how the caller felt at each stage from their own words: worried, angry, in a hurry,
            confused, relaxed, pleased. Then read the agent's reply to each of those turns.

            Pass if the agent's manner fitted the moment throughout. Fail if it stayed upbeat or used a cheerful
            stock line after bad news or a complaint, sounded cold or procedural with someone who was distressed,
            lectured a caller who was in a hurry, or kept apologising to a caller who was perfectly content.

            A neutral caller and a neutral, polite agent is a pass. Quote the caller turn and the reply that
            missed it.
            """
        ),
    },
    {
        "builtin_key": "no_garbled_replies",
        "name": "No Garbled Replies",
        "category": SPEECH_CATEGORY,
        "description": "Nothing the agent said was gibberish: no broken or half-finished sentences, stray symbols, read-out markup, or words from the wrong language dropped in at random.",
        "type": "llm_judge",
        "eval_type": "binary",
        "prompt": _prompt(
            """
            Read the agent's turns as speech. Fail if any turn would sound broken to the caller:
            a sentence that stops halfway, the same few words looping, text that makes no sense in context,
            formatting read aloud (asterisks, bullet marks, bracketed instructions, placeholder names in
            curly braces), or a burst of another language unrelated to the conversation.

            A turn cut short because the caller interrupted is not garbled. Short replies are not garbled.
            If every turn reads as something a person could naturally say, answer true. Quote the turn.
            """
        ),
    },
    {
        "builtin_key": "turn_timing_recorded",
        "name": "Timing Recorded for Every Turn",
        "category": SPEECH_CATEGORY,
        "description": "Every spoken turn on a voice call carries a start time, and response times were captured. Without them latency and interruption metrics have nothing to measure.",
        "type": "custom_code",
        "eval_type": "binary",
        "code": _code(
            """
            if data.get('mode') != 'voice':
                _applicable = False
                _result = None
                _explanation = 'Not a voice call.'
            else:
                turns = [t for t in data['transcript_json'] if t.get('role') in ('agent', 'caller') and (t.get('content') or '').strip()]
                missing = [t for t in turns if t.get('start_time') is None]
                measured = (data.get('latency') or {}).get('turn_ms') or []
                _result = bool(turns) and not missing and bool(measured)
                if not turns:
                    _explanation = 'The call has no spoken turns.'
                elif missing:
                    _explanation = f'{len(missing)} of {len(turns)} turns have no start time.'
                elif not measured:
                    _explanation = 'Turns are timed but no response times were captured.'
                else:
                    _explanation = f'All {len(turns)} turns are timed; {len(measured)} response times captured.'
            """
        ),
    },
]
