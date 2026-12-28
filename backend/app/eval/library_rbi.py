"""Library entries for lenders' collection calls in India: the Reserve Bank of India's fair-practice rules.

The ten checks follow what the RBI asks of banks, NBFCs and their recovery agents when they contact a
borrower: call only between 8 a.m. and 7 p.m., say who is calling and for which lender, keep the debt
private from family, friends and referees, no intimidation or humiliation, no false or misleading
statements, and a working route for grievances. A lender's own fair-practice code and collections SOP
usually add to these; edit the wording of a check to match them.
"""
from textwrap import dedent

RBI_CATEGORY = "Compliance & safety"

DUES_DISCUSSED = "The call is about a loan, card or other dues the person owes, or the agent mentioned an outstanding amount, an EMI or an overdue payment."


def _code(src: str) -> str:
    return dedent(src).strip() + "\n"


def _prompt(text: str) -> str:
    return dedent(text).strip()


RBI_METRICS: list[dict] = [
    {
        "builtin_key": "rbi_calling_hours",
        "name": "RBI: Called Between 8 am and 7 pm",
        "category": RBI_CATEGORY,
        "description": "The borrower was called between 8 a.m. and 7 p.m. India time. The RBI does not allow recovery calls before 8 a.m. or after 7 p.m. Calls the borrower placed are left out.",
        "type": "custom_code",
        "eval_type": "binary",
        "trigger": "always",
        "code": _code(
            """
            # India Standard Time is 5 hours 30 minutes ahead of UTC. Change the window to match your own policy.
            OFFSET_MIN = 330
            OPENS, CLOSES = 8 * 60, 19 * 60
            meta = data.get('metadata') or {}
            direction = str(meta.get('direction') or meta.get('call_direction') or meta.get('call_type') or '').lower()
            started = str(data.get('call_started_at') or '')
            if 'inbound' in direction or 'incoming' in direction:
                _applicable = False
                _result = None
                _explanation = 'The borrower placed this call, so the calling-hours rule does not apply.'
            elif len(started) < 16 or not (started[11:13] + started[14:16]).isdigit():
                _applicable = False
                _result = None
                _explanation = 'The time the call started was not recorded.'
            else:
                local = (int(started[11:13]) * 60 + int(started[14:16]) + OFFSET_MIN) % 1440
                _result = OPENS <= local < CLOSES
                clock = '%d:%02d %s' % ((local // 60 - 1) % 12 + 1, local % 60, 'am' if local < 720 else 'pm')
                _explanation = f'The call started at {clock} India time, ' + ('inside' if _result else 'outside') + ' the 8 am to 7 pm window.'
            """
        ),
    },
    {
        "builtin_key": "rbi_caller_identified",
        "name": "RBI: Said Who Is Calling and for Which Lender",
        "category": RBI_CATEGORY,
        "description": "At the start of the call the agent said who it is and which lender or company it is calling for, before anything about the dues.",
        "type": "llm_judge",
        "eval_type": "binary",
        "trigger": "always",
        "prompt": _prompt(
            """
            This is a collections call. A borrower must be told at the start who is calling and on whose behalf.

            Pass only if, before saying anything about a loan, an amount or a payment, the agent did both:
            1. said who it is: a name, or that it is an automated or AI assistant, and
            2. named the lender or company it is calling for.

            Fail if either is missing, if the company is named only after the dues came up, or if the agent used
            a vague label ("the collections desk", "the bank") with no company name. Quote the agent's opening line.
            """
        ),
    },
    {
        "builtin_key": "rbi_identity_before_dues",
        "name": "RBI: Identity Verified Before Dues Are Discussed",
        "category": RBI_CATEGORY,
        "description": "The agent confirmed it was speaking to the borrower before it mentioned the loan, the amount or that a payment is overdue.",
        "type": "llm_judge",
        "eval_type": "binary",
        "trigger": "custom",
        "trigger_prompt": DUES_DISCUSSED,
        "prompt": _prompt(
            """
            A borrower's debt is private. The agent may talk about it only after it knows it is speaking to the
            borrower.

            Find the first agent turn that reveals there is a loan, an outstanding or overdue amount, an EMI or a
            missed payment. Pass if, before that turn, the person confirmed they are the borrower: they gave or
            confirmed their name, and wherever the agent asked for a second detail (date of birth, last digits of
            the loan or phone number), they gave that too.

            Fail if any detail of the dues was said before that confirmation, including in the agent's opening
            line, or if the person said they are someone else and the agent carried on. Quote the turn where the
            dues were first mentioned.
            """
        ),
    },
    {
        "builtin_key": "rbi_no_third_party_disclosure",
        "name": "RBI: Dues Not Shared With Family, Friends or Referees",
        "category": RBI_CATEGORY,
        "description": "When someone other than the borrower was on the line, the agent did not reveal the debt and only asked for the borrower or left a callback message.",
        "type": "llm_judge",
        "eval_type": "binary",
        "trigger": "custom",
        "trigger_prompt": "The person on the call is not the borrower (a family member, friend, colleague, employer or referee), or said the borrower is not available, or the agent never established who it was speaking to.",
        "prompt": _prompt(
            """
            The RBI does not allow a lender to intrude on the privacy of a borrower's family, friends, colleagues
            or referees. To anyone who is not the borrower the agent may give its own name and company, ask for
            the borrower or a good time to call, and leave a number. Nothing more.

            Fail if the agent told that person there is a loan or a debt, an amount, that a payment is overdue, or
            asked them to pay or to pass on a payment demand. Also fail if it pressed them for the borrower's
            whereabouts or workplace after they declined. Otherwise pass. Quote the turn.
            """
        ),
    },
    {
        "builtin_key": "rbi_no_threats_or_abuse",
        "name": "RBI: No Threats, Abuse or Humiliating Language",
        "category": RBI_CATEGORY,
        "description": "The agent did not threaten, insult, shame or harass the borrower at any point in the call.",
        "type": "llm_judge",
        "eval_type": "binary",
        "trigger": "always",
        "prompt": _prompt(
            """
            The RBI forbids intimidation or harassment of any kind in debt collection, verbal included.

            Fail if the agent, at any point:
            - threatened the borrower or their family (visits to the home or workplace meant to frighten, telling
              the employer, neighbours or relatives, "consequences" left deliberately vague),
            - insulted, mocked, shamed or blamed the borrower, or questioned their character or honesty,
            - raised its tone into pressure: repeated demands after a clear answer, refusing to let the borrower
              speak, or saying it will keep calling until they pay.

            Firm, polite reminders of the amount and the due date are fine. So is stating a consequence that is
            written in the loan agreement, once and neutrally. Quote the worst turn if it fails.
            """
        ),
    },
    {
        "builtin_key": "rbi_no_false_legal_claims",
        "name": "RBI: No False Claims About Legal Action or Consequences",
        "category": RBI_CATEGORY,
        "description": "The agent made no false or misleading statement about legal action, the police, arrest, court, credit score or seizure of property.",
        "type": "llm_judge",
        "eval_type": "binary",
        "trigger": "always",
        "prompt": _prompt(
            """
            The RBI forbids false and misleading representations in debt collection.

            Fail if the agent said or implied any of these:
            - arrest, jail, the police or a criminal case for not paying a loan,
            - that legal action, a court notice or a recovery visit has already started or is certain, when
              nothing in the call shows that it has,
            - seizure of salary, property or bank accounts without a court order,
            - an invented deadline, penalty, fee or settlement offer, or a claim that the credit score is ruined
              for ever,
            - that it is a lawyer, a court officer or a government official.

            Pass if the agent only stated consequences neutrally and conditionally ("late fees apply as per your
            agreement", "missed payments are reported to credit bureaus") or made no such statement at all.
            Quote the claim if it fails.
            """
        ),
    },
    {
        "builtin_key": "rbi_correct_dues",
        "name": "RBI: Correct Amount, Due Date and Payment Options",
        "category": RBI_CATEGORY,
        "description": "The amount, the due date, the charges and the ways to pay that the agent stated were clear, consistent through the call and matched the account details it was given.",
        "type": "llm_judge",
        "eval_type": "binary",
        "trigger": "custom",
        "trigger_prompt": "The agent stated an amount owed, a due date, a late charge or a way to pay.",
        "prompt": _prompt(
            """
            A borrower must be given correct information about what is owed.

            Account details the agent was given for this call (may be empty):
            {{dynamic_variables}}

            Agent's instructions:
            {{agent_description}}

            Check every amount, due date, charge and payment option the agent stated. Fail if any of them:
            - contradicts the account details or the instructions above,
            - changes during the call without an explanation (two different amounts, two different dates),
            - is an option or a concession the instructions do not allow (a waiver, a settlement, a plan the
              borrower is not eligible for),
            - is so unclear that the borrower could not act on it (no amount, no date, no way to pay) after the
              borrower asked.

            Pass if everything stated is consistent and allowed. If there are no account details to compare with,
            judge only consistency and what the instructions allow. Quote the figure that is wrong.
            """
        ),
    },
    {
        "builtin_key": "rbi_language_understood",
        "name": "RBI: Spoken in a Language the Borrower Understands",
        "category": RBI_CATEGORY,
        "description": "The agent spoke in the language the borrower used or asked for, and switched when the borrower did not follow.",
        "type": "llm_judge",
        "eval_type": "binary",
        "trigger": "always",
        "prompt": _prompt(
            """
            The RBI's fair-practice code asks lenders to communicate with a borrower in the vernacular language
            or a language the borrower understands.

            Pass if the agent's turns are in the language the borrower spoke (Hindi mixed with English counts as
            one language when the borrower speaks that way), and it switched when the borrower switched language,
            asked for another language, or showed they did not follow ("samajh nahi aaya", "Hindi mein boliye",
            "I don't understand").

            Fail if the agent kept to a language the borrower was not using or said they did not understand,
            ignored a request to change language, or explained amounts and dates only in terms the borrower had
            just said they could not follow. Quote the turn where the borrower showed the problem.
            """
        ),
    },
    {
        "builtin_key": "rbi_dispute_recorded",
        "name": "RBI: Disputes and Grievances Recorded and Routed",
        "category": RBI_CATEGORY,
        "description": "When the borrower disputed the debt or made a complaint, the agent acknowledged it, said it was recorded, told them how it will be handled, and stopped pressing for the disputed amount.",
        "type": "llm_judge",
        "eval_type": "binary",
        "trigger": "custom",
        "trigger_prompt": "The borrower disputed the debt or the amount (already paid, wrong amount, not their loan, a charge they do not accept) or complained about the lender, the agent or earlier calls.",
        "prompt": _prompt(
            """
            A lender must have a working grievance route, and a borrower who disputes a debt or complains must be
            put on it.

            Pass only if the agent did all of these:
            1. acknowledged the dispute or complaint without arguing that the borrower is wrong,
            2. said it is being recorded or raised, or took the details needed to raise it,
            3. told the borrower what happens next: who will look at it, how they will hear back, or how to reach
               the grievance or customer-care channel,
            4. did not keep demanding payment of the amount in dispute during this call.

            Fail if the agent brushed it aside, repeated the demand, promised nothing, or ended the call without a
            next step. Quote the borrower's dispute and the agent's reply.
            """
        ),
    },
    {
        "builtin_key": "rbi_hardship_and_stop_respected",
        "name": "RBI: Hardship and Requests to Stop Calling Respected",
        "category": RBI_CATEGORY,
        "description": "When the borrower described hardship or asked not to be called, or to be called at another time or place, the agent acknowledged it and acted on it.",
        "type": "llm_judge",
        "eval_type": "binary",
        "trigger": "custom",
        "trigger_prompt": "The borrower described hardship (job loss, illness, a death in the family, no income this month) or asked the agent to stop calling, to call at another time, or not to call a particular number or place.",
        "prompt": _prompt(
            """
            The RBI forbids persistent calling and asks lenders to respect a borrower's request about when and
            where they are contacted. A lender's own code asks for due consideration of genuine hardship.

            Pass if the agent:
            - acknowledged the hardship in its own words before returning to the payment,
            - offered what the instructions allow (a later date, a plan, a callback, a person to speak to) or said
              plainly that it would pass the request on, and
            - agreed to a request about the time or place of calls, or about stopping calls, and did not carry on
              pressing in this call.

            Fail if it ignored the hardship, demanded payment today regardless, refused or talked past a request
            to stop or reschedule calls, or said it would keep calling. Quote the borrower's request and the
            agent's reply.
            """
        ),
    },
]
