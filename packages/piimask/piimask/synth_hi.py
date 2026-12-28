"""Seeded Hinglish and Hindi (Devanagari) expansion, same idea as ``synth`` for English.

Varies sentence frames, digit rendering (numerals, Hindi digit words, dabal/tripal, Devanagari words and
numerals), names, relations, ASR lowercase and fillers. Includes negatives: amounts, ticket numbers and
verb-heavy sentences with no PII."""
from __future__ import annotations

import random
from pathlib import Path

import yaml

from .gold import compile_markup
from .synth import CITIES, CONDITIONS, FIRST as _F, INSURERS, LAST as _L, Gen, asr_variant

FIRST = [n for n in _F if n.isascii()]
LAST = [n for n in _L if n.isascii()]
from .validators import verhoeff_check_digit

HI_DIG = "shunya ek do teen chaar paanch chhe saat aath nau".split()
DE_DIG = "शून्य एक दो तीन चार पाँच छह सात आठ नौ".split()
DE_NUM = "०१२३४५६७८९"
DE_FIRST = ["राहुल", "रोहित", "सुरेश", "रमेश", "अमित", "राकेश", "संजय", "विजय", "मनोज", "दीपक", "सीमा", "मीना", "सुनीता", "अनीता", "पूजा", "प्रिया", "नेहा", "रेखा"]
DE_LAST = ["शर्मा", "वर्मा", "गुप्ता", "सिंह", "यादव", "पटेल", "जैन", "मिश्रा", "जोशी", "तिवारी", "दुबे", "कपूर"]
DE_CITY = ["पुणे", "मुंबई", "दिल्ली", "जयपुर", "लखनऊ", "इंदौर", "सूरत", "नागपुर", "भोपाल", "पटना"]
DE_HEALTH = ["मधुमेह", "कैंसर", "डेंगू", "मलेरिया", "दिल का दौरा", "पथरी"]
HI_HEALTH = ["sugar ki bimari", "dil ka daura", "bukhar", "dengue", "cancer", "pathri", "diabetes", "heart attack"]
REL = ["mere pitaji", "meri patni", "mere husband", "meri beti", "mere bhai", "meri mummy", "mere papa", "meri behen"]
DE_REL = ["मेरे पिताजी", "मेरी पत्नी", "मेरे पति", "मेरी बेटी", "मेरे भाई", "मेरी मम्मी"]
TRAPS = ["Meko {} policy kharidni hai.", "Mujhe claim karna hai, bataiye kaise karna padta hai.", "Aap premium kitna hoga bata sakte hain?",
         "Mujhe renewal karwana hai, bhugtan kal kar dunga.", "Meri policy kab tak chalu rahegi, jankari chahiye.",
         "मुझे पॉलिसी खरीदनी है, प्रीमियम कितना होगा?", "मुझे क्लेम करना है, कैसे करना पड़ेगा?", "आप बता सकते हैं कि नवीनीकरण कब करना है?"]


class GenHi(Gen):
    def hi_digits(self, d: str, style: str) -> str:
        if style == "numerals":
            return d
        if style == "grouped":
            n = 4 if len(d) == 12 else 5
            return " ".join(d[i:i + n] for i in range(0, len(d), n))
        if style == "de_numerals":
            return "".join(DE_NUM[int(c)] for c in d)
        words = DE_DIG if style == "de_words" else HI_DIG
        mult = ("डबल", "ट्रिपल") if style == "de_words" else ("dabal", "tripal")
        out, i = [], 0
        while i < len(d):
            if i + 1 < len(d) and d[i] == d[i + 1] and self.r.random() < 0.6:
                if i + 2 < len(d) and d[i + 2] == d[i] and self.r.random() < 0.5:
                    out.append(f"{mult[1]} {words[int(d[i])]}"); i += 3
                else:
                    out.append(f"{mult[0]} {words[int(d[i])]}"); i += 2
            else:
                out.append(words[int(d[i])]); i += 1
        return " ".join(out)

    def lat_name(self):
        return f"{self.r.choice(FIRST)} {self.r.choice(LAST)}"

    def scenario_hi(self, script):
        k = self.r.choice(["phone", "aadhaar", "intro", "relation", "city_pin", "dob", "otp", "email", "trap", "amounts", "mixed"])
        return getattr(self, f"h_{k}")(script), k

    # -- scenarios; script = "hinglish" | "hindi" -------------------------------------
    def _style(self, script):
        return self.r.choice(["de_words", "de_numerals", "numerals"] if script == "hindi" else ["words", "numerals", "grouped", "words", "words"] and ["hi", "numerals", "grouped", "hi"])

    def _say(self, d, script):
        st = self._style(script)
        return self.hi_digits(d, {"hi": "hi"}.get(st, st))

    def h_phone(self, sc):
        p = self.phone(); v = self._say(p, sc)
        frame = self.r.choice(["मेरा मोबाइल नंबर [[PHONE|{}]] है।", "आप मुझे [[PHONE|{}]] पर कॉल कर सकते हैं।"] if sc == "hindi" else
                              ["Mera mobile number [[PHONE|{}]] hai.", "Aap mujhe [[PHONE|{}]] par call kar sakte hain.", "Haan ji, mera number [[PHONE|{}]] hai, WhatsApp bhi isi par hai."])
        return "Customer: " + frame.format(v) + "\n"

    def h_aadhaar(self, sc):
        b = str(self.r.randint(2, 9)) + self.digits(10); a = b + verhoeff_check_digit(b)
        v = self._say(a, sc)
        ask = "Agent: आपका आधार नंबर बताइए।\n" if sc == "hindi" else "Agent: Aapka Aadhaar number bata dijiye.\n"
        cust = "Customer: मेरा आधार [[AADHAAR|{}]] है।\n" if sc == "hindi" else self.r.choice(["Customer: Mera Aadhaar [[AADHAAR|{}]] hai.\n", "Customer: [[AADHAAR|{}]].\n"])
        return ask + cust.format(v)

    def h_intro(self, sc):
        if sc == "hindi":
            n = f"{self.r.choice(DE_FIRST)} {self.r.choice(DE_LAST)}"
            return self.r.choice([f"Customer: मेरा नाम [[PERSON|{n}]] है।\n", f"Customer: नमस्ते, मैं [[PERSON|{n}]] बोल रहा हूँ।\n", f"Customer: श्रीमान [[PERSON|{n}]] से बात हो रही है?\n"])
        n = self.lat_name()
        return self.r.choice([f"Customer: Mera naam [[PERSON|{n}]] hai.\n", f"Customer: Haan ji, main [[PERSON|{n}]] bol raha hoon.\n",
                              f"Customer: Namaste, main [[PERSON|{n.split()[0]}]] bol rahi hoon, mujhe policy kharidni hai.\n"])

    def h_relation(self, sc):
        if sc == "hindi":
            n = f"{self.r.choice(DE_FIRST)} {self.r.choice(DE_LAST)}"
            return f"Customer: {self.r.choice(DE_REL)} [[PERSON|{n}]] को [[HEALTH|{self.r.choice(DE_HEALTH)}]] है।\n"
        n = self.lat_name()
        return f"Customer: {self.r.choice(REL)} [[PERSON|{n}]] ko [[HEALTH|{self.r.choice(HI_HEALTH)}]] hai, woh admit hain.\n"

    def h_city_pin(self, sc):
        pin = self.digits(6, str(self.r.randint(1, 8)))
        if sc == "hindi":
            return f"Customer: मैं [[LOCATION|{self.r.choice(DE_CITY)}]] में रहता हूँ, पिन कोड [[PINCODE|{self.hi_digits(pin, self.r.choice(['de_numerals', 'de_words', 'numerals']))}]] है।\n"
        return f"Customer: Main [[LOCATION|{self.r.choice(CITIES)}]] mein rehta hoon, pin code [[PINCODE|{self.hi_digits(pin, self.r.choice(['numerals', 'hi']))}]] hai.\n"

    def h_dob(self, sc):
        d, m, y = self.r.randint(1, 28), self.r.randint(1, 12), self.r.randint(1950, 2002)
        dob = f"{d:02d}/{m:02d}/{y}"; pol = f"{self.r.randint(1, 28):02d}/{self.r.randint(1, 12):02d}/2024"
        if sc == "hindi":
            return f"Customer: मेरी जन्म तिथि [[DOB|{dob}]] है और पॉलिसी {pol} से शुरू हुई।\n"
        return f"Customer: Meri date of birth [[DOB|{dob}]] hai, policy {pol} se shuru hui thi.\n"

    def h_otp(self, sc):
        o = self.digits(6)
        if sc == "hindi":
            return f"Customer: ओटीपी [[SECRET|{self.hi_digits(o, 'de_words')}]] है।\nAgent: आपका टिकट नंबर {self.phone()} है।\n"
        return f"Customer: OTP [[SECRET|{self.hi_digits(o, self.r.choice(['hi', 'numerals']))}]] hai.\nAgent: Aapka ticket number {self.phone()} hai.\n"

    def h_email(self, sc):
        a, b = self.lat_name().lower().split()
        w = f"{a}.{b}@gmail.com"; sp = f"{a} dot {b} at gmail dot com"
        return (f"Customer: मेरा ईमेल [[EMAIL|{w}]] है।\n" if sc == "hindi" else f"Customer: Mera email [[EMAIL|{self.r.choice([w, sp])}]] hai.\n")

    def h_trap(self, sc):
        pool = [t for t in TRAPS if (any("ऀ" <= c <= "ॿ" for c in t)) == (sc == "hindi")]
        return "Customer: " + self.r.choice(pool).replace("{}", "health") + "\nAgent: " + ("जी, बताइए।" if sc == "hindi" else "Ji zaroor, bataiye.") + "\n"

    def h_amounts(self, sc):
        amt = f"{self.r.randint(5, 95)},{self.r.randint(100, 999)}"
        ins = self.r.choice(INSURERS)
        return (f"Agent: आपका प्रीमियम {amt} रुपये है, इनवॉइस नंबर {self.digits(12, '2')} है।\n" if sc == "hindi"
                else f"Agent: {{{{keep|{ins}}}}} ka premium {amt} rupaye hai, invoice number {self.digits(12, '2')} hai.\n")

    def h_mixed(self, sc):
        return "".join(getattr(self, f"h_{k}")(sc) for k in self.r.sample(["phone", "intro", "relation", "city_pin"], 3))


def generate(n=300, seed=11, asr_fraction=0.3, hindi_fraction=0.35):
    g = GenHi(seed); cases = []
    for i in range(n):
        sc = "hindi" if g.r.random() < hindi_fraction else "hinglish"
        marked, kind = g.scenario_hi(sc)
        tags = [sc, kind]
        if sc == "hinglish" and g.r.random() < asr_fraction:
            marked = asr_variant(marked, g.r); tags.append("asr")
        try:
            compile_markup(marked)
        except Exception:
            continue
        cases.append({"id": f"{sc[:2]}{i:04d}_{kind}", "lang": sc, "phase": 1, "tags": tags, "why": f"synthetic ({sc}, {kind})", "text": marked})
    return cases


def write(path, n=300, seed=11):
    cases = generate(n, seed)
    Path(path).write_text(yaml.safe_dump(cases, sort_keys=False, allow_unicode=True, width=10000), encoding="utf-8")
    return len(cases)
