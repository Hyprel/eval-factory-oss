"""Validated structured-ID detection.

Deliberately small: only identifiers with a checksum, a strict format, or a
reliable context cue. Everything free-text (names, addresses) belongs to the
model detectors. Handles spoken digits and spelled letters via ``spoken``.
"""
from __future__ import annotations

import re
import datetime as _dt

from .. import validators as v
from ..spoken import Run, find_runs
from ..types import PRIORITY_PATTERN, PRIORITY_VALIDATED, Span

# --- context cues -----------------------------------------------------------
from ..lang import wrap_word_boundaries  # noqa: E402

_CUES: list[tuple[str, re.Pattern]] = [
    (t, re.compile(wrap_word_boundaries(p))) for t, p in [
        ("AADHAAR", r"\b(?:aadhaar|aadhar|adhaar|adhar|aadhr|adhr|aadhar card|uidai|uid|आधार|आधार कार्ड|आधार नंबर)\b"),
        ("PAN", r"\b(?:pan|permanent account|पैन|पैन कार्ड|पेन)\b"),
        ("CARD", r"\b(?:card|credit|debit|visa|mastercard|rupay|amex|कार्ड|क्रेडिट|डेबिट)\b"),
        ("SECRET", r"\b(?:otp|cvv|cvc|password|passcode|verification code|one time|ओटीपी|पासवर्ड|सीवीवी)\b"),
        ("PINCODE", r"\b(?:pincode|pin code|pin|zip|postal|पिनकोड|पिन कोड|पिन)\b"),
        ("IFSC", r"\bifsc\b"),
        ("BANK_ACCOUNT", r"\b(?:account|acct|a c|savings|khata|khaata|खाता|अकाउंट|खाते)\b"),
        ("POLICY_NO", r"\b(?:policy|certificate|polisi|पॉलिसी|पालिसी)\b"),
        ("CLAIM_NO", r"\b(?:claim|claims|reference|ref|क्लेम)\b"),
        ("CUSTOMER_ID", r"\b(?:customer id|customer number|customer code|member id|proposal|cif)\b"),
        ("AGENT_ID", r"\b(?:agent id|agent code|advisor code|irda licence)\b"),
        ("VEHICLE_ID", r"\b(?:chassis|engine)\b"),
        ("CKYC", r"\bckyc\b"),
        ("PHONE", r"\b(?:phone|mobile|contact|cell|whatsapp|landline|telephone|callback|call back|reach me|mera number|mere number|meri number|my number|sampark|मोबाइल|फोन|फ़ोन|कॉन्टैक्ट|व्हाट्सएप|मेरा नंबर|मेरा नम्बर|संपर्क)\b"),
        ("PASSPORT", r"\bpassport\b"),
        ("VOTER_ID", r"\b(?:voter|epic)\b"),
        ("DL_NUMBER", r"\b(?:driving|licence|license|dl)\b"),
        ("GSTIN", r"\b(?:gstin|gst)\b"),
        ("VEHICLE_REG", r"\b(?:registration|reg|number plate|licence plate|license plate|vehicle number|car number|bike number|gaadi number|gadi number|gaadi ka number|गाड़ी नंबर|गाड़ी का नंबर|वाहन नंबर|रजिस्ट्रेशन)\b"),
        ("NEG", r"\b(?:(?:transaction|txn|order|invoice|ticket|booking|tracking|receipt|bill)(?:\s+(?:reference|ref|id|number|no|num))?|call\s+(?:reference|ref|id)|awb|amount|balance|rupees|rupaye|rupaiye|rs|inr|paid|premium|sum assured|raashi|rashi|रुपये|रुपए|रूपये|राशि|प्रीमियम|बिल|रसीद|टिकट|टिकट नंबर|ऑर्डर|इनवॉइस|इनवाइस|बुकिंग|ट्रांज़ैक्शन|ट्रांजैक्शन|संदर्भ)\b"),
    ]
]
_SENT_END = re.compile(r"[.?!]\s")
from .cues import load_list as _load_list  # noqa: E402

_CITY_WORDS = {c for c in _load_list("cities.txt") if " " not in c}


def _context(text: str, start: int, end: int, window_chars: int = 90):
    ls = text.rfind("\n", 0, start) + 1
    seg = text[max(ls, start - window_chars):start].lower()
    cut = list(_SENT_END.finditer(seg))
    if cut:
        seg = seg[cut[-1].end():]
    seg = re.sub(r"[^a-z\u0900-\u097F\s/]", " ", seg).replace("a/c", "a c")
    seg = " ".join(seg.split()[-7:])
    le = text.find("\n", end)
    after = text[end:(len(text) if le == -1 else le)][:40].lower()
    after = " ".join(re.sub(r"[^a-z\u0900-\u097F\s]", " ", after).split()[:3])
    return seg, after


_ASKING = re.compile(r"\?\s*$|\b(?:can|could|may)\s+i\s+(?:have|get|know|take)\b|\b(?:key\s+in|speak|waiting\s+for|bolo|batao)\b|\b(?:but|except|other\s+than)\s+me\b|\bonly\s+(?:with|to)\s+me\b|\b(?:need|provide|share|give|tell|enter|type|what(?:'s|\s+is)\s+(?:the|your)|confirm|read|state|say|send|require|verify|will\s+(?:get|receive)|sent|shortly|expect|bataiye|bataye|batayein|bataen|bata dijiye|dijiye|bolein|boliye|kijiye|kya hai|(?:number|code|id|otp|cvv|pin)\s*,?\s*please|बताइए|बताइये|बताएं|दीजिए|बोलिए|क्या है|कीजिए)\b")


def cues_by_proximity(seg: str) -> list[str]:
    hits = []
    for idx, (t, rx) in enumerate(_CUES):
        last = None
        for m in rx.finditer(seg):
            last = m
        if last is not None:
            hits.append((last.end(), idx, t))
    hits.sort(reverse=True)
    out: list[str] = []
    for _, _, t in hits:
        if t not in out:
            out.append(t)
    return out


def nearest_cue(seg: str) -> str | None:
    c = cues_by_proximity(seg)
    return c[0] if c else None


# "Account number please." followed by the value on the same line: a request, though a sentence ends between them
_PLEASE = re.compile(r"[^.?!\n]*\b(?:number|code|id|otp|cvv|pin)\s*,?\s*please\s*[.!?:,\-]*\s*$")


_SENTENCES = re.compile(r"(?<=[.?!;।])\s+|(?<=,)\s+(?=(?:(?:so|and|now)\s+)?(?:how|which)\b)")
_CONFIRMED = re.compile(r"\b(?:verified|confirmed|validated|authenticated|successful(?:ly)?|accepted|matched)\b")
# a warning about other people ("never share it with anyone") asks for nothing: its verb, object and recipient are set
# aside to see what the turn says outside it. "don't tell me ..." speaks to the listener, so it is not one
_OBJECT = (r"(?:your|the|this|that|these|it|them|any|my|our|such|other|and|or|of|otp|pin|cvv|cvc|upi|atm|password|passcode"
           r"|card|debit|credit|account|bank|banking|net|internet|mobile|phone|aadhaar|pan|login|secret|security"
           r"|verification|one|time|code|number|digits?|details|information|sensitive|personal)\b")
_RECIPIENT = (r"(?:(?:(?:with|to)\s+)?(?:anyone|anybody|any\s+one|others|someone|somebody|strangers?|any\s+person)\b(?:\s+else\b)?"
              r"|(?:by|over|via|on|through)\s+(?:the\s+)?(?:sms|phone|call|email|e-mail|whatsapp|message|chat)\b)")
_SECRET_NOUN = r"(?:(?:your|the)\s+)?(?:otp|pin|cvv|cvc|password|passcode)\b"
_NEGATED = re.compile(r"\b(?:never|do\s+not|don['’]t)\s+(?:ever\s+)?(?:share|tell|give|disclose|forward|send)\b(?!\s+me\b)")
_WARNING = re.compile(
    _NEGATED.pattern
    + r"(?:(?:\s+" + _RECIPIENT + r")+(?:\s+(?!and\b|or\b)" + _OBJECT + r"(?:(?:\s+|\s*,\s*)" + _OBJECT + r")*)?(?!\s*,?\s*please\b)"   # "anyone your OTP"
    r"|(?:[\s,]+" + _OBJECT + r")*?(?:[\s,]+" + _RECIPIENT + r")+"                                                   # "your OTP with anyone"
    r"|(?:\s+" + _OBJECT + r")*(?:(?:\s*,\s*" + _SECRET_NOUN + r")*\s+(?:or|and)\s+" + _SECRET_NOUN + r")?)")
# after a sensitive word, an amount or order word takes over only on a new request aimed at the listener: a bare
# "confirm", "need" or "verify" ("so I can confirm your order") is the purpose of the first one
_NEW_REQUEST = re.compile(
    r"\bwhat\s*(?:is|s)\b|\bhow\s+many\b|\b(?:can|could|may)\s+(?:i|we)\s+(?:please\s+)?(?:have|get|know|take)\b"
    r"|\b(?:tell|give)\s+me\b|\b(?:provide|share)\s+(?:me\s+)?(?:the|your)\b")
# ... and these say the sensitive value is already dealt with
_DONE_AFTER = re.compile(r"\s*(?:number\s+)?(?:is|was|has\s+been)\s+(?:verified|confirmed|validated|done|received|accepted"
                         r"|matched|successful(?:ly)?|completed?)\b")
_DONE_BEFORE = re.compile(r"\b(?:i|we)(?:\s+have|\s+ve)?\s+(?:received|got)\s+(?:your|the)\s+(?:\w+\s+)?$")
_QUESTION = re.compile(r"\b(?:what|can|could|may)\b")
_SENSITIVE_CUES = {"SECRET", "PINCODE", "AADHAAR", "PAN", "CARD", "BANK_ACCOUNT", "DOB"}
_HOW_MANY = re.compile(r"\bhow\s+(?:many|much)\b")


def _moved_on(words: str) -> bool:
    """Has a turn that names something sensitive and later an amount or order word moved on to the latter: a new
    request stands between them, or the sensitive value is already dealt with."""
    neg = [m for t, rx in _CUES if t == "NEG" for m in rx.finditer(words)]
    named = [m for rx in [DOB_CUE, *(rx for t, rx in _CUES if t in _SENSITIVE_CUES)] for m in rx.finditer(words)]
    before = [m for m in named if neg and m.end() <= neg[-1].start()]
    if not before:
        return True
    last = max(before, key=lambda m: m.end())
    return bool(_NEW_REQUEST.search(words[last.end():neg[-1].start()]) or _DONE_AFTER.match(words, last.end())
                or _DONE_BEFORE.search(words[:last.start()]))


def asked_about(line: str) -> list[str]:
    """What a turn asks the other speaker for: cue types nearest first, plus "DOB". Reads the whole turn (its last
    400 characters or 60 words), so a disclaimer after the question does not hide it. A sentence that only confirms
    ("Your OTP is verified.") asks for nothing."""
    line = " ".join(line[-400:].lower().split()[-60:])
    sentences = [s for s in _SENTENCES.split(line) if s]
    for i, s in enumerate(sentences[:-1]):      # "what is your CVV, how many digits?": the head is a question too
        if s.endswith(",") and sentences[i + 1].endswith("?") and _QUESTION.search(s) and not _CONFIRMED.search(s):
            sentences[i] = s[:-1] + "?"
    def plain(s: str) -> str:
        return " ".join(re.sub(r"[^a-z\u0900-\u097F\s/]", " ", s).replace("a/c", "a c").split())

    def cues(s: str) -> list[str]:
        words = plain(s)
        return (["DOB"] if DOB_CUE.search(words) else []) + cues_by_proximity(words)

    warned = bool(_WARNING.search(line))

    def asks(s: str) -> bool:
        """In a turn that carries a warning, naming something sensitive outside it is a request, however it is put."""
        outside = _WARNING.sub(" ", s)
        return bool(_ASKING.search(outside)
                    or (warned and not _CONFIRMED.search(outside) and _SENSITIVE_CUES & set(cues(outside))))

    if not any(map(asks, sentences)):
        return []
    sentences = [s for s in sentences if asks(s) or not _CONFIRMED.search(s)]

    # a cue-less "how many ...?" asks for a count: it neither cancels an earlier request nor revives a statement
    counts = [s for s in sentences if _HOW_MANY.search(s) and not cues(s)]
    sentences = [s for s in sentences if s not in counts]
    # what the requests name comes first; the rest of the turn still says what "just tell me" is about
    requests = [s for s in reversed(sentences) if asks(s)]
    rest = [s for s in reversed(sentences) if not asks(s)] if requests or not counts else []
    found = [c for s in requests + rest for c in cues(s)]
    if "NEG" in found and _SENSITIVE_CUES & set(found) and not _moved_on(plain(_NEGATED.sub(" ", line))):
        found = [c for c in found if c != "NEG"]    # "the OTP. Is this for the same transaction?": still about the OTP
    return list(dict.fromkeys(c for i, c in enumerate(found) if c != "NEG" or i == 0))


def cue_for(text: str, start: int, end: int):
    """Cues before a run, nearest first. When the run opens its turn, the previous
    line is used if it is a question or a request (\"Can I have your Aadhaar?\")."""
    seg, after = _context(text, start, end)
    cues = cues_by_proximity(seg)
    if not cues and not seg:
        asked = _PLEASE.search(text[max(text.rfind("\n", 0, start) + 1, start - 90):start].lower())
        if asked:
            cues = cues_by_proximity(asked.group().replace("a/c", "a c"))
    if not cues and len(seg.split()) <= 6:
        ls = text.rfind("\n", 0, start)
        if ls > 0:
            ps = text.rfind("\n", 0, ls) + 1
            cues = [c for c in asked_about(text[ps:ls]) if c != "DOB"]
    return cues, seg, after


def _compatible(t: str, d: str) -> bool:
    L = len(d)
    return {
        "AADHAAR": L == 12, "CARD": 13 <= L <= 19, "PHONE": v.indian_mobile(d) is not None,
        "BANK_ACCOUNT": 9 <= L <= 18, "PINCODE": L in (4, 6), "SECRET": 3 <= L <= 8, "CKYC": L == 14,
        "POLICY_NO": 5 <= L <= 20, "CLAIM_NO": 5 <= L <= 20, "CUSTOMER_ID": 5 <= L <= 20,
        "AGENT_ID": 4 <= L <= 20, "VEHICLE_ID": 6 <= L <= 20, "NEG": True,
    }.get(t, False)


_AFTER_CUES = {
    "AADHAAR": re.compile(r"\b(?:is|as|was)\b.*\b(?:aadhaar|aadhar)\b|\b(?:aadhaar|aadhar)\b"),
    "PHONE": re.compile(r"\b(?:mobile|phone)\b"),
}

# --- emails, UPI ------------------------------------------------------------
EMAIL_RE = re.compile(r"(?<![\w.%+-])[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)+")
UPI_RE = re.compile(r"(?<![\w.%+-])[A-Za-z0-9._\-]{2,}@[a-z][a-z0-9]{1,20}(?![\w]*\.[A-Za-z])")
_TLDS = {"com", "in", "org", "net", "co", "edu", "gov", "io"}
SPOKEN_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9])(?P<local>[A-Za-z0-9]+(?:\s+(?:dot|underscore|dash|hyphen|plus)\s+[A-Za-z0-9]+|\s+(?:\d+|zero|oh|one|two|three|four|five|six|seven|eight|nine|ten|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)){0,64})"      # an address local part is at most 64 long
    r"\s+at(?:\s+the\s+rate)?(?:\s+of)?\s+(?P<dom>[A-Za-z0-9\-]+(?:\s+dot\s+[A-Za-z0-9\-]+)+)",
    re.I,
)
_FILLER_RE = re.compile(r"(?<![A-Za-z])(?:um+|uh+|erm?|hmm+)(?![A-Za-z])", re.I)


def _blank_fillers(text: str) -> str:
    """Replace disfluencies with spaces of equal length, so offsets stay valid."""
    return _FILLER_RE.sub(lambda m: " " * len(m.group()), text)


_EMAIL_STOP = {"is", "my", "the", "email", "mail", "id", "address", "it", "its", "and", "at", "to"}

# --- dates of birth ---------------------------------------------------------
_MONTH = (r"(?:january|february|march|april|may|june|july|august|september|october|november|december|"
          r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec|"
          r"जनवरी|फ़रवरी|फरवरी|मार्च|अप्रैल|अप्रेल|मई|जून|जुलाई|अगस्त|सितंबर|सितम्बर|अक्टूबर|नवंबर|नवम्बर|दिसंबर|दिसम्बर)")
_ORD_ONES = r"(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth)"
_ORD = (r"(?:tenth|eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|eighteenth|nineteenth|"
        r"twentieth|thirtieth|twenty[- ]" + _ORD_ONES + r"|thirty[- ]first|" + _ORD_ONES + r")")
_CARD = (r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
         r"seventeen|eighteen|nineteen|twenty(?:[- ](?:one|two|three|four|five|six|seven|eight|nine))?|thirty(?:[- ]one)?)")
_DAY = r"(?:\d{1,2}(?:st|nd|rd|th)?|" + _ORD + r"|" + _CARD + r")"
_ONES = r"(?:one|two|three|four|five|six|seven|eight|nine)"
_TEENS = r"(?:ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen)"
_TENS = r"(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
_YEAR_SPOKEN = (r"(?:(?:nineteen|twenty)\s+(?:(?:oh|zero)\s+)?(?:" + _TENS + r"(?:[\s-]" + _ONES + r")?|" + _TEENS + r"|" + _ONES + r")"
                r"|two\s+thousand(?:\s+(?:and\s+)?(?:" + _TENS + r"(?:[\s-]" + _ONES + r")?|" + _TEENS + r"|" + _ONES + r"))?"
                r"|nineteen\s+hundred)")
_YEAR = r"(?:(?:19|20)\d{2}|" + _YEAR_SPOKEN + r")"
DATE_RES = [
    # year first (ISO 8601), with or without a time
    re.compile(r"\b(?:19|20)\d{2}([\-/])(?:0[1-9]|1[0-2])\1(?:0[1-9]|[12]\d|3[01])"
               r"(?:T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+\-]\d{2}:?\d{2})?)?(?![A-Za-z0-9])"),
    re.compile(r"\b\d{1,2}[/.\-]\d{1,2}[/.\-](?:\d{4}|\d{2})\b"),
    re.compile(r"\b" + _DAY + r"(?:\s+of)?\s+" + _MONTH + r"\b(?:,?\s+" + _YEAR + r"\b)?", re.I),
    re.compile(r"\b" + _MONTH + r"\s+" + _DAY + r"\b(?:,?\s+" + _YEAR + r"\b)?", re.I),
]
BORN_YEAR_RE = re.compile(r"\bborn\s+in\s+(?P<y>" + _YEAR + r")\b", re.I)
DOB_CUE = re.compile(wrap_word_boundaries(r"\b(?:born|birth|dob|d o b|birthday|b day|janm tithi|janam tithi|janmatithi|janam din|janmdin|paida hua|paida hui|paidaish|जन्म तिथि|जन्मतिथि|जन्म|जन्मदिन|पैदा)\b"))
_NON_DOB = re.compile(wrap_word_boundaries(r"\b(?:policy|claim|issued|start|started|expires?|expiry|renewal|renew|due|dated|admitted|discharged|accident|premium|पॉलिसी|क्लेम|प्रीमियम|तारीख़ को शुरू)\b"))
_NUMW = (r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
         r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|and|ek|do|teen|char|paanch|das|bees|tees|chalis|pachas)")
_NUMSEQ = _NUMW + r"(?:[\s-]+" + _NUMW + r"){0,3}"
AGE_RE = re.compile(r"\b(?:\d{1,3}|" + _NUMSEQ + r")\s*[- ]?\s*(?:years?|yrs?)[\s-]*old\b|\baged?\s+(?:\d{1,3}|" + _NUMSEQ + r")\b", re.I)
_AGE_OF_THING = re.compile(r"\b(?:policy|plan|account|car|vehicle|bike|card|loan|contract|house|flat|building|company|business|firm|device|phone|laptop|scheme|fd|deposit)\b[^.\n]{0,25}$", re.I)
_AGE_OF_PERSON = re.compile(r"\b(?:my|his|her|their|our)\s+(?:father|mother|son|daughter|wife|husband|brother|sister|dad|mom|spouse|parents?|kids?|child|children)\b[^.\n]{0,30}$", re.I)
PIN_INLINE_RE = re.compile(r"(?<=[A-Za-z\u0900-\u097F],\s)[1-8]\d{5}\b|(?<=[A-Za-z\u0900-\u097F]\s)[1-8]\d{5}\b")


_THIS_YEAR = _dt.date.today().year


class PatternDetector:
    name = "patterns"
    runs: list[Run] | None = None      # set by a caller that has already run find_runs on the text it passes

    def detect(self, text: str) -> list[Span]:
        out: list[Span] = []
        runs = find_runs(text) if self.runs is None else self.runs
        for run in runs:
            out += self._mixed(text, run)
            for seg in run.digit_segments():
                found = self._digits(text, seg)
                out += found
                if not found and "," in text[seg.start:seg.end]:       # "name, 9811122233, 110017": comma-separated values, not one long number
                    group, parts = [seg.atoms[0]], []
                    for a, b in zip(seg.atoms, seg.atoms[1:]):
                        if "," in text[a.end:b.start]:
                            parts.append(group); group = []
                        group.append(b)
                    parts.append(group)
                    if len(parts) > 1:
                        for g in parts:
                            out += self._digits(text, Run(g))
        out += self._repeats(text, out, runs)
        out += self._links(text)
        out += self._email_upi(text)
        out += self._network_and_iban(text)
        out += self._landline(text)
        out += self._income(text)
        out += self._spoken_email(text)
        out += self._dob(text)
        for m in AGE_RE.finditer(text):
            ctx = text[max(0, m.start() - 40):m.start()]
            if _AGE_OF_THING.search(ctx) and not _AGE_OF_PERSON.search(ctx):
                continue                                        # "my policy is 5 years old"
            out.append(Span(m.start(), m.end(), "AGE", 0.7, self.name, PRIORITY_PATTERN))
        return out

    _REPEATABLE = {"AADHAAR", "PHONE", "CARD", "BANK_ACCOUNT", "CKYC", "POLICY_NO", "CLAIM_NO", "CUSTOMER_ID",
                   "AGENT_ID", "VEHICLE_ID", "SECRET", "PINCODE"}

    def _repeats(self, text: str, found: list[Span], runs: list[Run]) -> list[Span]:
        """A value identified once (with context) is PII every time it is repeated or read back. The digits of a reference
        with letters name the letters written with them in ``meta["whole"]``: (where it starts before the span, its text).
        The span itself stays the digits, so that it competes with no other value for the letters (``Masker.mask_text``)."""
        known: dict[str, tuple[str, float]] = {}
        said = [sp for sp in found if sp.type in self._REPEATABLE and sp.score >= 0.8]
        alone: set[str] = set()         # digits said without letters of their own
        for sp in said:
            d = "".join(r.decoded for r in find_runs(text[sp.start:sp.end]))
            if len(d) >= 4:
                known[d] = (sp.type, sp.score)
                if not any(o.start <= sp.start and sp.end <= o.end and len(o) > len(sp) for o in said):
                    alone.add(d)
        out = []
        if not known:
            return out
        for run in runs:
            at = {atom.start: i for i, atom in enumerate(run.atoms)}
            for seg in run.digit_segments():
                hit = known.get(seg.decoded)
                if hit and not any(seg.start < sp.end and sp.start < seg.end for sp in found):
                    cues, _, _ = cue_for(text, seg.start, seg.end)
                    if cues and cues[0] == "NEG":
                        continue
                    whole = self._token(text, run.atoms, at[seg.start], len(seg.atoms), known)
                    if whole.decoded not in known and seg.decoded in alone:
                        whole = seg
                    out.append(self._mk(seg, hit[0], min(0.9, hit[1]), PRIORITY_PATTERN, text, "repeat"))
                    if len(whole.atoms) > len(seg.atoms):
                        out[-1].meta["whole"] = (seg.start - whole.start, text[whole.start:whole.end])
        return out

    @staticmethod
    def _token(text: str, atoms: list, a: int, n: int, known: dict) -> Run:
        """The value that the ``n`` digit atoms at ``a`` are part of: a known one, also spelled out ("A B X 7 7 8 1"), else
        those digits with the letters and digits written onto them, directly or with a hyphen."""
        b = a + n - 1
        lo, hi = max(0, a - 20), min(len(atoms) - 1, b + 20)        # no known value is longer than 20
        for i in range(lo, a + 1):
            for j in range(hi + 1, b, -1):
                if j - i > n and "".join(atom.chars for atom in atoms[i:j]) in known:
                    return Run(atoms[i:j])
        while a > lo and text[atoms[a - 1].end:atoms[a].start] in ("", "-"):
            a -= 1
        while b < hi and text[atoms[b].end:atoms[b + 1].start] in ("", "-"):
            b += 1
        return Run(atoms[a:b + 1])

    # -- spans from decoded runs ------------------------------------------
    def _mk(self, run: Run, t: str, score: float, prio: int, text: str, note: str = "") -> Span:
        start = run.start
        if start > 0 and text[start - 1] == "+" and t == "PHONE":
            start -= 1
        return Span(start, run.end, t, score, self.name, prio, {"note": note})

    def _mixed(self, text: str, run: Run) -> list[Span]:
        if not any(a.kind != "digit" for a in run.atoms):
            return []
        dec = run.decoded
        cues, seg, after = cue_for(text, run.start, run.end)
        _mixed_ok = {"PAN", "PASSPORT", "VOTER_ID", "DL_NUMBER", "POLICY_NO", "CLAIM_NO", "CUSTOMER_ID", "AGENT_ID",
                     "VEHICLE_ID", "CKYC", "BANK_ACCOUNT", "SECRET", "NEG"}
        cue = next((c for c in cues if c in _mixed_ok), None)
        out: list[Span] = []

        def hits(rx, t, score, prio, need_cue=None, validate=None, note=""):
            for m in rx.finditer(dec):
                s = run.slice_by_decoded(m.start(), m.end())
                if s is None:
                    continue
                if need_cue and cue != need_cue:
                    continue
                if validate and not validate(m.group()):
                    continue
                out.append(self._mk(s, t, score, prio, text, note))

        hits(v.PAN_RE, "PAN", 0.97, PRIORITY_VALIDATED, note="pan-format")
        if cue == "PAN":
            hits(re.compile(r"[A-Z]{5}\d{4}[A-Z]"), "PAN", 0.85, PRIORITY_PATTERN, note="pan-loose")
        hits(v.IFSC_RE, "IFSC", 0.95, PRIORITY_VALIDATED, note="ifsc-format")
        hits(v.VEHICLE_RE, "VEHICLE_REG", 0.9, PRIORITY_VALIDATED, note="vehicle-format")
        for m in v.GSTIN_RE.finditer(dec):
            s = run.slice_by_decoded(m.start(), m.end())
            if s is not None:
                ok = v.gstin_valid(m.group())
                out.append(self._mk(s, "GSTIN", 0.97 if ok else 0.8, PRIORITY_VALIDATED if ok else PRIORITY_PATTERN, text))
        hits(v.PASSPORT_RE, "PASSPORT", 0.9, PRIORITY_PATTERN, need_cue="PASSPORT")
        hits(v.VOTER_RE, "VOTER_ID", 0.9, PRIORITY_PATTERN, need_cue="VOTER_ID")
        hits(v.DL_RE, "DL_NUMBER", 0.9, PRIORITY_PATTERN, need_cue="DL_NUMBER")

        # context-anchored free-format identifiers (letters + digits)
        anchored = {"POLICY_NO": (5, 20), "CLAIM_NO": (5, 20), "CUSTOMER_ID": (5, 20),
                    "AGENT_ID": (4, 20), "VEHICLE_ID": (8, 20), "CKYC": (14, 14),
                    "BANK_ACCOUNT": (9, 18), "SECRET": (4, 10)}
        if cue in anchored and not any(s.type in {"PAN", "IFSC", "VEHICLE_REG", "GSTIN"} for s in out):
            lo, hi = anchored[cue]
            # trim leading all-uppercase words that are prefixes like "NO" or "ID"
            atoms = list(run.atoms)
            while atoms and atoms[0].kind == "upper" and atoms[0].chars in {"NO", "NUM", "ID", "NUMBER", "REF"}:
                atoms = atoms[1:]
            sub = Run(atoms) if atoms else None
            if sub is not None and lo <= len(sub.decoded) <= hi and any(c.isdigit() for c in sub.decoded):
                out.append(self._mk(sub, cue, 0.85, PRIORITY_PATTERN, text, "cue-anchored"))
        return out

    def _digits(self, text: str, seg: Run) -> list[Span]:
        d = seg.decoded
        L = len(d)
        if L < 3:
            return []
        cues, ctx, after = cue_for(text, seg.start, seg.end)
        cue = next((c for c in cues if _compatible(c, d)), None)
        if cue == "NEG":
            return []
        out: list[Span] = []
        mk = lambda t, s, p=PRIORITY_PATTERN, note="": out.append(self._mk(seg, t, s, p, text, note))

        if cue == "AADHAAR" and L == 12:
            ok = v.verhoeff_valid(d)
            mk("AADHAAR", 0.97 if ok else 0.88, PRIORITY_VALIDATED if ok else PRIORITY_PATTERN, "aadhaar-ctx")
        elif cue == "CARD" and 13 <= L <= 19:
            ok = v.luhn_valid(d)
            mk("CARD", 0.95 if ok else 0.7, PRIORITY_VALIDATED if ok else PRIORITY_PATTERN, "card-ctx")
        elif cue == "PHONE" and v.indian_mobile(d):
            mk("PHONE", 0.95, PRIORITY_PATTERN, "phone-ctx")
        elif cue == "BANK_ACCOUNT" and 9 <= L <= 18:
            mk("BANK_ACCOUNT", 0.9, PRIORITY_PATTERN, "account-ctx")
        elif cue == "PINCODE" and L == 6:
            mk("PINCODE", 0.85, PRIORITY_PATTERN, "pin-ctx")
        elif cue == "PINCODE" and L == 4:
            mk("SECRET", 0.85, PRIORITY_PATTERN, "pin-4-digits")     # 4 digits after "PIN" is a card or app PIN, never a pincode
        elif cue == "SECRET" and 3 <= L <= 8:
            mk("SECRET", 0.9, PRIORITY_PATTERN, "secret-ctx")
        elif cue == "CKYC" and L == 14:
            mk("CKYC", 0.9, PRIORITY_PATTERN, "ckyc-ctx")
        elif cue in {"POLICY_NO", "CLAIM_NO", "CUSTOMER_ID", "AGENT_ID"} and 5 <= L <= 20:
            mk(cue, 0.85, PRIORITY_PATTERN, "cue-anchored")
        elif cue == "VEHICLE_ID" and 6 <= L <= 20:
            mk("VEHICLE_ID", 0.8, PRIORITY_PATTERN, "cue-anchored")
        elif cue in (None, "PHONE", "POLICY_NO", "CLAIM_NO", "CUSTOMER_ID", "AADHAAR", "VEHICLE_REG"):
            # no useful cue: only accept what is self-validating
            if v.aadhaar_shape(d) and v.verhoeff_valid(d):
                mk("AADHAAR", 0.75, PRIORITY_PATTERN, "aadhaar-checksum")
            elif cue in (None,) and v.indian_mobile(d) and L in (10, 12):
                mk("PHONE", 0.72, PRIORITY_PATTERN, "mobile-shape")
            elif 13 <= L <= 19 and v.luhn_valid(d):
                mk("CARD", 0.8, PRIORITY_VALIDATED, "luhn")
        if not out and L == 6 and d[0] in "12345678" and seg.start > 1 and text[seg.start - 1] in " ,":
            prev = re.search(r"([A-Za-z]+)[ ,]+$", text[:seg.start])
            if prev and prev.group(1).lower() in _CITY_WORDS:
                out.append(self._mk(seg, "PINCODE", 0.6, PRIORITY_PATTERN, text, "inline-pin"))
        return out


    # -- IDs hidden inside links and file names ---------------------------------
    _LINK_RE = re.compile(
        r"(?i)(?:\b(?:https?|ftp)://|\bwww\.)\S+"
        r"|(?<![\w.\-])[\w.\-]+\.(?:com|in|org|net|co|io|gov|edu|info|app|me)/\S*")
    _FILE_RE = re.compile(r"(?i)(?<![\w\-.])[\w\-.]+\.(?:pdf|jpe?g|png|docx?|xlsx?|txt|csv|zip)\b")
    _CHAIN_RE = re.compile(r"(?<!\d)\d{2,}(?:[ \-_./]{1,3}\d{2,})*(?!\d)")

    def _links(self, text: str) -> list[Span]:
        """A number inside a URL or a file name can be broken up by -, _, ., / or an
        encoded space (%20). Join the pieces and judge the whole number. The host name
        is not used as a cue, so claims.example.com does not make an Aadhaar a claim number."""
        out: list[Span] = []
        for u in (*self._LINK_RE.finditer(text), *self._FILE_RE.finditer(text)):
            raw = u.group().rstrip(".,;:!?)]}>\"'")
            if not any(c.isdigit() for c in raw):
                continue
            norm = re.sub(r"(?i)%20", "   ", raw).replace("+", " ")
            body_at = 0
            m0 = re.match(r"(?i)(?:https?|ftp)://[^/]*|www\.[^/]*|[\w.\-]+\.(?:com|in|org|net|co|io|gov|edu|info|app|me)(?=/)", norm)
            if m0 and u.re is self._LINK_RE:
                body_at = m0.end()                      # skip the host name
            body = norm[body_at:]
            for m in self._CHAIN_RE.finditer(body):
                d = re.sub(r"\D", "", m.group())
                a, b = u.start() + body_at + m.start(), u.start() + body_at + m.end()
                seg = re.sub(r"[^a-z\u0900-\u097F]+", " ", body[:m.start()].lower())
                seg = " ".join(seg.split()[-6:])
                cue = next((c for c in cues_by_proximity(seg) if _compatible(c, d)), None)
                note = {"note": "in-link"}
                if len(d) == 12 and cue in (None, "AADHAAR") and v.aadhaar_shape(d) and v.verhoeff_valid(d):
                    out.append(Span(a, b, "AADHAAR", 0.93, self.name, PRIORITY_VALIDATED, note))
                elif cue == "AADHAAR" and len(d) == 12:
                    out.append(Span(a, b, "AADHAAR", 0.9, self.name, PRIORITY_PATTERN, note))
                elif 13 <= len(d) <= 19 and v.luhn_valid(d):
                    out.append(Span(a, b, "CARD", 0.9, self.name, PRIORITY_VALIDATED, note))
                elif cue == "PHONE" and v.indian_mobile(d):
                    out.append(Span(a, b, "PHONE", 0.9, self.name, PRIORITY_PATTERN, note))
        return out

    # -- text-shaped ids ----------------------------------------------------
    _LANDLINE = re.compile(r"(?<![\d+])0\d{2,4}[\s-]\d{3,4}[\s-]?\d{3,4}(?!\d)")

    def _landline(self, text: str) -> list[Span]:
        """STD code + local number, e.g. 022 2345 6789 or 011-4567-8901."""
        out = []
        for m in self._LANDLINE.finditer(text):
            if 10 <= len(re.sub(r"\D", "", m.group())) <= 12:
                out.append(Span(m.start(), m.end(), "PHONE", 0.85, self.name, PRIORITY_PATTERN, {"note": "landline"}))
        return out

    def _network_and_iban(self, text: str) -> list[Span]:
        out = []
        for m in v.IPV4_RE.finditer(text):
            if re.search(r"(?:version|ver\.?|release|build|policy|section|clause|v)(?:\s+(?:is|no\.?|number))?\s*[:#]?\s*$", text[max(0, m.start() - 22):m.start()], re.I):
                continue
            out.append(Span(m.start(), m.end(), "IP_ADDRESS", 0.92, self.name, PRIORITY_VALIDATED, {"note": "ipv4"}))
        for m in v.IPV6_RE.finditer(text):
            if v.ipv6_valid(m.group()):
                out.append(Span(m.start(), m.end(), "IP_ADDRESS", 0.92, self.name, PRIORITY_VALIDATED, {"note": "ipv6"}))
        for m in v.IBAN_RE.finditer(text):
            if v.iban_valid(m.group()):
                out.append(Span(m.start(), m.end(), "BANK_ACCOUNT", 0.97, self.name, PRIORITY_VALIDATED, {"note": "iban-checksum"}))
        return out

    _SCALE = r"(?:lakhs?|lacs?|lpa|crores?|cr|k|thousand|hazaar|hajar|hazar|हज़ार|हजार|लाख|करोड़)"
    _AMOUNT = (r"(?:(?:rs\.?|rupees|inr|₹)\s*)?(?:(?<!\d)(?<!\d,)(?<!\d,,)(?<!\d,,,)\d+(?:,{1,3}\d+)*,{0,3}(?:\.\d+)?|" + _NUMSEQ + r"(?=\s*" + _SCALE + r"\b)|(?<![\u0966-\u096F])[\u0966-\u096F]+(?=\s*" + _SCALE + r"\b))"
               r"(?:\s*" + _SCALE + r"\b)?(?:\s*(?:rupees|rs\.?|rupaye|rupay|रुपये|रुपए))?")
    _INCOME_CUE = wrap_word_boundaries(r"\b(?:income|incomes|salary|salaries|earnings?|earns?|earned|earning|ctc|package|wages?|pay\s?check|kamai|kamaata|kamati|aay|vetan|tankhwah|tankha|"
                                       r"कमाई|आय|वेतन|तनख्वाह|सैलरी|तनख़्वाह|कमाता|कमाती)\b")
    _INCOME_NEG = re.compile(r"premium|sum assured|claim|invoice|policy|ticket|amount due|bill|prीमियम|प्रीमियम|राशि|क्लेम", re.I)
    _INC_FWD = None

    def _income(self, text: str) -> list[Span]:
        cls = type(self)
        if cls._INC_FWD is None:
            cls._INC_FWD = (re.compile(cls._INCOME_CUE + r"(?P<gap>[^\d\n.!?]{0,40}?)(?P<amt>" + cls._AMOUNT + r")", re.I),
                            re.compile(r"(?P<amt>" + cls._AMOUNT + r")(?P<gap>(?:\s+(?:per|a|each|every|ka|ki|ke|hai|है)\s+\w+|\s+(?:monthly|annual|annually|yearly|pa|p\.a\.))?\s+)" + cls._INCOME_CUE, re.I))
        out = []
        if not re.search(cls._INCOME_CUE, text, re.I):     # both patterns need the cue; most text has none
            return out
        for rx in cls._INC_FWD:
            for m in rx.finditer(text):
                a, b = m.start("amt"), m.end("amt")
                if cls._INCOME_NEG.search(m.group("gap")) or cls._INCOME_NEG.search(text[max(0, m.start() - 25):m.start()]):
                    continue
                if not re.search(r"\d|lakh|lac|crore|thousand|hazaar|लाख|करोड़|हज़ार|हजार", text[a:b], re.I):
                    continue
                out.append(Span(a, b, "INCOME", 0.85, self.name, PRIORITY_PATTERN, {"note": "income-cue"}))
        return out

    def _email_upi(self, text: str) -> list[Span]:
        out = [Span(m.start(), m.end(), "EMAIL", 0.97, self.name, PRIORITY_VALIDATED) for m in EMAIL_RE.finditer(text)]
        for m in UPI_RE.finditer(text):
            if not any(m.start() >= e.start and m.start() < e.end for e in out):
                out.append(Span(m.start(), m.end(), "UPI", 0.9, self.name, PRIORITY_VALIDATED))
        return out

    def _spoken_email(self, text: str) -> list[Span]:
        out = []
        for m in SPOKEN_EMAIL_RE.finditer(_blank_fillers(text)):
            dom_words = m.group("dom").lower().split()
            if dom_words[-1] not in _TLDS:
                continue
            local = m.group("local")
            toks = list(re.finditer(r"\S+", local))
            # drop leading filler words that belong to the sentence, not the address
            i = 0
            while i < len(toks) - 1 and toks[i].group().lower() in _EMAIL_STOP:
                i += 1
            start = m.start("local") + toks[i].start()
            out.append(Span(start, m.end("dom"), "EMAIL", 0.88, self.name, PRIORITY_PATTERN, {"note": "spoken-email"}))
        return out

    def _dob(self, text: str) -> list[Span]:
        out = []
        raw, text = text, _blank_fillers(text)
        for rx in DATE_RES:
            for m in rx.finditer(text):
                before = re.sub(r"[^a-z\u0900-\u097F\s]", " ", text[max(0, m.start() - 60):m.start()].lower())
                before = " ".join(before.split()[-7:])
                after = re.sub(r"[^a-z\u0900-\u097F\s]", " ", re.split(r"[.!?\n]", text[m.end():m.end() + 40], maxsplit=1)[0].lower())   # a cue in the next sentence belongs to the next date
                after = " ".join(after.split()[:5])
                cue_m = None
                for cm in DOB_CUE.finditer(before):
                    cue_m = cm
                near_before = cue_m is not None and not _NON_DOB.search(before[cue_m.end():])
                near_after = DOB_CUE.search(after) is not None
                yrs = [int(y) for y in re.findall(r"(?<!\d)((?:19|20)\d{2})(?!\d)", m.group())]
                if yrs and yrs[-1] > _THIS_YEAR:        # a birth date cannot be in the future
                    continue
                if not (near_before or near_after):          # a bare date answering the line before
                    ls = text.rfind("\n", 0, m.start())
                    mine = text[ls + 1:m.start()].lower()
                    near_before = (ls > 0 and len(mine.split()) <= 6 and not _NON_DOB.search(mine)
                                   and "DOB" in asked_about(text[text.rfind("\n", 0, ls) + 1:ls]))
                if near_before or near_after:
                    out.append(Span(m.start(), m.end(), "DOB", 0.9, self.name, PRIORITY_PATTERN))
        for m in BORN_YEAR_RE.finditer(text):
            out.append(Span(m.start("y"), m.end("y"), "DOB", 0.8, self.name, PRIORITY_PATTERN))
        return out
