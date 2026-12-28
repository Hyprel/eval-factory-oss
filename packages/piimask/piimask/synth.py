"""Seeded expansion of the hand-written hard cases into hundreds of varied ones.

The method: write ~20 very hard cases by hand, then have Claude
expand at that difficulty. This module is that expansion. It is deterministic
(same seed, same set) and writes gold in the same markup as the hand-written
cases, so everything flows through the same scorer.

Variety axes: how digits are spoken, how letters are spelled, ASR noise
(lowercase, no punctuation, fillers), self-corrections, read-backs, lookalike
numbers, products that contain condition names, and names that are common words.
"""
from __future__ import annotations

import random
from pathlib import Path

import yaml

from .gold import compile_markup
from .validators import luhn_valid, verhoeff_check_digit
from .detectors.cues import load_list

DIGITS = "zero one two three four five six seven eight nine".split()
PHON = {"A": "apple", "B": "boy", "C": "cat", "D": "dog", "E": "elephant", "F": "fish", "G": "goat", "H": "hat", "J": "jug",
        "K": "king", "L": "lamp", "M": "mango", "N": "nest", "P": "Peter", "R": "rose", "S": "sun", "T": "tiger", "U": "umbrella"}

FIRST = [n.capitalize() for n in load_list("first_names.txt") if n not in {"om", "dev", "raj", "hope"}]
LAST = [n.capitalize() for n in load_list("surnames.txt")]
COMMON_WORD_NAMES = ["Hope", "Sunny", "Rose", "Faith", "Honey", "Happy", "Pearl", "Rocky", "Bobby", "Lucky"]
CITIES = ["Pune", "Mumbai", "Nashik", "Jaipur", "Lucknow", "Kolkata", "Chennai", "Indore", "Surat", "Nagpur", "Bengaluru", "Hyderabad"]
SOCIETIES = ["Sai Krupa Apartments", "Green Valley Society", "Shanti Nagar Colony", "Lotus Heights", "Gokul Residency", "Akash Towers", "Rose Garden Enclave"]
LANDMARKS = ["Phoenix Mall", "City Hospital", "Axis Bank", "the metro station", "Ganesh Temple", "Central Park", "the bus stand"]
LOCALITIES = ["Viman Nagar", "Andheri East", "Salt Lake", "Koramangala", "Banjara Hills", "Aundh", "Vastrapur", "Civil Lines"]
CONDITIONS = ["type 2 diabetes", "hypertension", "dengue", "kidney stones", "knee replacement", "bypass surgery", "cataract surgery",
              "asthma", "appendicitis", "breast cancer", "fracture", "pneumonia", "angioplasty", "thyroid"]
HOSPITALS = ["Apollo Hospital", "Fortis Hospital", "Max Super Speciality Hospital", "Manipal Hospital", "Lilavati Hospital", "Kokilaben Hospital"]
PRODUCTS = ["Health Guard Diabetes Plus", "Heart Secure Plan", "Cancer Shield Gold", "Family Floater Plus", "Senior Care Platinum", "Critical Care Max"]
INSURERS = ["Prudential Health India", "HDFC Life", "Star Health", "Care Health Insurance", "Bajaj Allianz", "Niva Bupa", "Tata AIA"]
STATES = ["KA", "MH", "DL", "TN", "GJ", "UP", "WB", "RJ", "TS", "MP"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
ORD = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh", "twelfth",
       "thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth", "eighteenth", "nineteenth", "twentieth",
       "twenty first", "twenty second", "twenty third", "twenty fourth", "twenty fifth", "twenty sixth", "twenty seventh",
       "twenty eighth"]
YEARS_SPOKEN = {1965: "nineteen sixty five", 1972: "nineteen seventy two", 1980: "nineteen eighty", 1984: "nineteen eighty four",
                1991: "nineteen ninety one", 1988: "nineteen eighty eight", 1975: "nineteen seventy five", 1999: "nineteen ninety nine"}


class Gen:
    def __init__(self, seed: int = 7):
        self.r = random.Random(seed)

    # --- value makers -------------------------------------------------------
    def digits(self, n, first=None):
        d = "".join(str(self.r.randint(0, 9)) for _ in range(n))
        return (first if first else d[0]) + d[1:] if first else d

    def person(self):
        return f"{self.r.choice(FIRST)} {self.r.choice(LAST)}"

    def aadhaar(self, valid=True):
        base = str(self.r.randint(2, 9)) + self.digits(10)
        d = base + verhoeff_check_digit(base)
        if not valid:
            d = d[:-1] + str((int(d[-1]) + self.r.randint(1, 8)) % 10)
        return d

    def phone(self):
        return str(self.r.choice("6789")) + self.digits(9)

    def card(self):
        while True:
            c = "4" + self.digits(14)
            for x in range(10):
                if luhn_valid(c + str(x)):
                    return c + str(x)

    def pan(self):
        L = lambda n: "".join(self.r.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(n))
        return L(3) + self.r.choice("PCHFATBLJG") + L(1) + self.digits(4) + L(1)

    def ifsc(self):
        return "".join(self.r.choice("ABCDEFGHIJKLMNOPRSTUVWXYZ") for _ in range(4)) + "0" + self.digits(6)

    def vehicle(self):
        return f"{self.r.choice(STATES)}{self.r.randint(1, 60):02d}{''.join(self.r.choice('ABCDEFGHJKLMNPRSTUVWXYZ') for _ in range(self.r.choice([1, 2])))}{self.digits(4)}"

    # --- spoken renderings --------------------------------------------------
    def say_digits(self, d: str, style: str) -> str:
        if style == "numerals":
            return d
        if style == "grouped":
            n = 4 if len(d) == 12 else (5 if len(d) == 10 else 4)
            return " ".join(d[i:i + n] for i in range(0, len(d), n))
        if style == "spaced":
            return " ".join(d)
        words, i, out = [DIGITS[int(c)] for c in d], 0, []
        while i < len(d):
            if style in ("double", "grouped_words") and i + 1 < len(d) and d[i] == d[i + 1] and self.r.random() < 0.8:
                if i + 2 < len(d) and d[i + 2] == d[i] and self.r.random() < 0.5:
                    out.append("triple " + words[i]); i += 3
                else:
                    out.append("double " + words[i]); i += 2
            else:
                out.append(words[i]); i += 1
        if style == "grouped_words":
            return ", ".join(" ".join(out[i:i + 3]) for i in range(0, len(out), 3))
        return " ".join(out)

    def spell(self, s: str, style: str) -> str:
        parts = []
        for ch in s:
            if ch.isdigit():
                parts.append(DIGITS[int(ch)] if style != "mixed_numerals" else ch)
            elif style == "phonetic" and ch in PHON:
                parts.append(f"{ch} as in {PHON[ch]}")
            else:
                parts.append(ch)
        return (", " if style == "phonetic" else " ").join(parts)

    def spoken_date(self, d, m, y):
        return self.r.choice([f"{ORD[d - 1]} of {MONTHS[m - 1]} {YEARS_SPOKEN.get(y, y)}",
                              f"{d}/{m:02d}/{y}", f"{d} {MONTHS[m - 1]} {y}", f"{MONTHS[m - 1]} {d}, {y}"])

    def email(self, name):
        a, b = name.lower().split()
        n = self.r.choice(["", "88", "07", "1985"])
        dom = self.r.choice(["gmail", "outlook", "yahoo", "rediffmail"])
        written = f"{a}.{b}{'_' + n if n else ''}@{dom}.com"
        spoken = f"{a} dot {b}" + (f" underscore {n}" if n else "") + f" at {dom} dot com"
        return written, spoken

    # --- scenario templates -------------------------------------------------
    def scenario(self):
        r = self.r
        kind = r.choice(["aadhaar", "aadhaar_lookalike", "phone", "phone_correction", "pan", "card", "bank", "email", "vehicle",
                         "policy_claim", "dob", "address", "health", "names", "negatives", "otp", "intro", "mixed"])
        return getattr(self, f"s_{kind}")()

    def s_aadhaar(self):
        d, v = self.aadhaar(valid=self.r.random() < 0.4), self.r.choice(["numerals", "grouped", "words", "double", "grouped_words"])
        cue = self.r.choice(["My Aadhaar number is", "Aadhaar is", "The Aadhaar on my card is", "My UID is"])
        t = f"Agent: Please share your Aadhaar for KYC.\nCustomer: {cue} [[AADHAAR#a|{self.say_digits(d, v)}]]."
        if self.r.random() < 0.6:
            t += f"\nAgent: Reading back, [[AADHAAR#a|{self.say_digits(d, 'grouped')}]], is that correct?"
        return t, "aadhaar"

    def s_aadhaar_lookalike(self):
        a = self.aadhaar(True)
        inv, order, txn = self.digits(12, "2"), self.phone(), self.digits(12)
        return (f"Customer: My Aadhaar is [[AADHAAR|{self.say_digits(a, 'grouped')}]].\n"
                f"Agent: Your invoice number {inv}, order ID {order} and transaction reference {txn} are in the email."), "lookalike"

    def s_phone(self):
        p, v = self.phone(), self.r.choice(["numerals", "grouped", "words", "double", "spaced"])
        cue = self.r.choice(["My mobile number is", "You can reach me on", "Call me on", "My WhatsApp number is", "The contact number is"])
        pre = "+91 " if self.r.random() < 0.2 and v in ("numerals", "grouped") else ""
        return f"Customer: {cue} [[PHONE|{pre}{self.say_digits(p, v)}]]. Please call after five.", "phone"

    def s_phone_correction(self):
        p = self.phone(); q = p[:-1] + str((int(p[-1]) + 1) % 10); v = self.r.choice(["words", "double"])
        return (f"Customer: My mobile is [[PHONE#a|{self.say_digits(p, v)}]]. Sorry, [[PHONE#b|{self.say_digits(q, v)}]], "
                f"the last digit is {DIGITS[int(q[-1])]}."), "phone_fix"

    def s_pan(self):
        p, v = self.pan(), self.r.choice(["phonetic", "plain", "mixed_numerals"])
        spoken = p if v == "written" else self.spell(p, v if v != "plain" else "plain")
        if v == "plain":
            spoken = " ".join(p[:5]) + " " + " ".join(DIGITS[int(c)] for c in p[5:9]) + " " + p[9]
        return f"Agent: And your PAN?\nCustomer: [[PAN#a|{spoken}]].\nAgent: So that is [[PAN#a|{p}]], correct?", "pan"

    def s_card(self):
        c = self.card()
        return (f"Agent: For the premium I need the card details.\nCustomer: The card number is [[CARD|{self.say_digits(c, 'grouped')}]] "
                f"and the CVV is [[SECRET|{self.digits(3)}]]."), "card"

    def s_bank(self):
        acct, ifsc = self.digits(self.r.randint(10, 16), "5"), self.ifsc()
        upi = f"{self.person().lower().replace(' ', '.')}@{self.r.choice(['okhdfcbank', 'oksbi', 'ybl', 'okaxis'])}"
        return (f"Customer: Account number [[BANK_ACCOUNT|{self.say_digits(acct, self.r.choice(['spaced', 'words', 'numerals']))}]], "
                f"IFSC [[IFSC|{self.spell(ifsc, 'plain')}]], or UPI [[UPI|{upi}]]."), "bank"

    def s_email(self):
        n = self.person(); w, s = self.email(n)
        return f"Customer: My email is [[EMAIL#a|{s}]].\nAgent: Just to confirm, [[EMAIL#a|{w}]]?", "email"

    def s_vehicle(self):
        v = self.vehicle(); chassis = "MA3" + "".join(self.r.choice("ABCDEFGHJKLMNPRSTUVWXYZ0123456789") for _ in range(14))
        spoken = " ".join(v[:2]) + " " + self.say_digits(v[2:4].lstrip("0") or "0", "words") + " " + " ".join(v[4:-4]) + " " + self.say_digits(v[-4:], "words") if v[2:4].isdigit() else v
        return (f"Customer: My car registration is [[VEHICLE_REG|{self.r.choice([v, spoken])}]] and the chassis number is "
                f"[[VEHICLE_ID|{chassis}]]."), "vehicle"

    def s_policy_claim(self):
        pol = "".join(self.r.choice("ABCDEFGHJKLMNPRSTUVWXYZ") for _ in range(self.r.randint(2, 3))) + self.digits(self.r.randint(6, 9))
        clm = f"CLM-2026-{self.digits(6)}"
        return (f"Customer: The policy number is [[POLICY_NO|{self.spell(pol, 'plain') if self.r.random() < 0.5 else pol}]].\n"
                f"Agent: And your claim reference number is [[CLAIM_NO|{clm}]]."), "policy"

    def s_dob(self):
        d, m, y = self.r.randint(1, 28), self.r.randint(1, 12), self.r.choice(list(YEARS_SPOKEN))
        sd = self.spoken_date(d, m, y)
        return (f"Customer: I was born on [[DOB|{sd}]]. The policy started on {self.r.randint(1, 28)}/{self.r.randint(1, 12):02d}/2024 "
                f"and the claim date is {self.r.randint(1, 28)}/{self.r.randint(1, 12):02d}/2026."), "dob"

    def s_address(self):
        addr = f"flat {self.r.randint(1, 900)}, {self.r.choice(SOCIETIES)}, near {self.r.choice(LANDMARKS)}, {self.r.choice(LOCALITIES)}"
        pin = self.digits(6, str(self.r.randint(1, 8)))
        return (f"Agent: Please confirm your address.\nCustomer: I live at [[ADDRESS|{addr}]], [[LOCATION|{self.r.choice(CITIES)}]], "
                f"pin [[PINCODE|{self.say_digits(pin, self.r.choice(['numerals', 'words']))}]]."), "address"

    def s_health(self):
        c1, c2 = self.r.sample(CONDITIONS, 2)
        prod = self.r.choice(PRODUCTS)
        doc = self.r.choice(LAST)
        return (f"Customer: My husband was diagnosed with [[HEALTH|{c1}]] and admitted at [[PROVIDER|{self.r.choice(HOSPITALS)}]] in "
                f"[[LOCATION|{self.r.choice(CITIES)}]] for [[HEALTH|{c2}]]. Dr. [[PERSON|{doc}]] did the procedure.\n"
                f"Agent: Is this under the {{{{keep|{prod}}}}} plan from {{{{keep|{self.r.choice(INSURERS)}}}}}?"), "health"

    def s_names(self):
        a, b, c = self.r.sample(COMMON_WORD_NAMES, 3)
        return (f"Customer: I hope you can help. My daughter [[PERSON#a|{a}]] and my son [[PERSON#b|{b}]] are the nominees. "
                f"My wife, [[PERSON#c|{c} {self.r.choice(LAST)}]], is the proposer."), "names"

    def s_negatives(self):
        prem = f"{self.r.randint(5, 95)},{self.r.randint(100, 999)}"
        ins = self.r.choice(INSURERS)
        return (f"Agent: Your premium is {prem} rupees, due on {self.r.randint(1, 28)}th {self.r.choice(MONTHS)}. The sum assured is "
                f"{self.r.randint(5, 50)},00,000, the waiting period is {self.r.choice([30, 60, 90])} days and the ticket number is "
                f"{self.phone()}. You are covered by {{{{keep|{ins}}}}} under the {{{{keep|{self.r.choice(PRODUCTS)}}}}} plan."), "negatives"

    def s_otp(self):
        o = self.digits(6)
        return (f"Customer: I got the OTP, it is [[SECRET|{self.say_digits(o, self.r.choice(['words', 'numerals']))}]].\n"
                f"Agent: Thank you. Your callback ticket is {o}."), "otp"

    def s_intro(self):
        a, b = self.person(), self.person()
        ins = self.r.choice(INSURERS)
        return (f"Agent: Thank you for calling {{{{keep|{ins}}}}}, you are speaking with [[PERSON#b|{b.split()[0]}]].\n"
                f"Customer: Hi, this is [[PERSON#a|{a}]]. Is that Mr. [[PERSON#c|{b.split()[1]}]]?"), "intro"

    def s_mixed(self):
        parts = [getattr(self, f"s_{k}")()[0] for k in self.r.sample(["phone", "aadhaar", "address", "dob", "email", "health"], 3)]
        # distinct entity ids per part so tag-consistency isn't confused
        return "\n".join(f"{p}".replace("#a|", f"#m{i}a|").replace("#b|", f"#m{i}b|") for i, p in enumerate(parts)), "mixed"


def asr_variant(marked: str, rng: random.Random) -> str:
    """Raw-ASR look: lowercase, no punctuation, no speaker labels, occasional fillers.
    Markup tokens ([[TYPE#id| ... ]] and {{keep| ... }}) are preserved verbatim."""
    import re
    tok = re.compile(r"(\[\[[A-Z_]+(?:#[^|\]]+)?\||\]\]|\{\{keep\||\}\})")
    out, inside = [], False
    for part in tok.split(marked):
        if tok.fullmatch(part):
            inside = part.startswith("[[") or part.startswith("{{") if part not in ("]]", "}}") else False
            out.append(part)
        else:
            part = part.lower()
            if not inside:  # ASR drops punctuation between phrases, but "a.b@x.com" written forms keep theirs
                part = re.sub(r"\b(agent|customer):\s*", "", part)
                part = re.sub(r"[.,?!](?=\s|$)", "", part)
            else:
                part = re.sub(r",", "", part)
            out.append(part)
    s = "".join(out).replace("\n", " ")
    words = s.split(" ")
    for _ in range(rng.randint(0, 2)):
        i = rng.randrange(1, max(2, len(words)))
        prev, cur = words[i - 1], words[i] if i < len(words) else ""
        if "[[" not in prev and "]]" not in prev and "|" not in prev and "[[" not in cur and "]]" not in cur:
            words.insert(i, rng.choice(["um", "uh"]))
    return " ".join(words)


def generate(n: int = 300, seed: int = 7, asr_fraction: float = 0.3) -> list[dict]:
    g = Gen(seed)
    cases = []
    for i in range(n):
        marked, kind = g.scenario()
        tags = [kind]
        if g.r.random() < asr_fraction:
            marked = asr_variant(marked, g.r)
            tags.append("asr")
        try:
            compile_markup(marked)
        except Exception as e:  # never emit a malformed case
            continue
        cases.append({"id": f"s{i:04d}_{kind}", "tags": tags, "why": f"synthetic expansion ({kind})", "text": marked + "\n"})
    return cases


def write(path: str | Path, n: int = 300, seed: int = 7):
    cases = generate(n, seed)
    Path(path).write_text(yaml.safe_dump(cases, sort_keys=False, allow_unicode=True, width=10_000), encoding="utf-8")
    return len(cases)
