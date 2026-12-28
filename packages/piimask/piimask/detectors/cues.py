"""Lexical-cue and gazetteer detectors: names, addresses, health terms, places.

This is the *rules ceiling* baseline. It works without any model so the engine
runs on the smallest machine, and it exposes how far rules alone get. Learned
detectors (see ``hf_token``) are expected to replace most of it.
"""
from __future__ import annotations

import functools
import re
from functools import lru_cache
from importlib import resources

from ..lang import B_AFTER, B_BEFORE, BUSINESS_WORDS, LETTER, UPPER, WORD_RE, common_words, has_devanagari, is_caseless
from ..types import PRIORITY_CUE, Span


@lru_cache(maxsize=None)
def load_list(name: str) -> tuple[str, ...]:
    txt = resources.files("piimask.data").joinpath(name).read_text(encoding="utf-8")
    return tuple(dict.fromkeys(l.strip().lower() for l in txt.splitlines() if l.strip() and not l.startswith("#")))


def _alt(items) -> str:
    return "|".join(re.escape(i).replace(r"\ ", r"\s+") for i in sorted(items, key=len, reverse=True))


# Names
_NAME_STOP = set("""
a an the i me my we our you your he she it they them his her their is am are was were be been being do does did
have has had will would shall should can could may might must and or but if so then than that this these those
to of in on at by for with from about into over after before under again further once here there when where why how
all any both each few more most other some such no nor not only own same too very just also now ok okay yes no
back later soon tomorrow tonight afterwards
hello hi hey dear thanks thank please sorry sir madam mam ma'am uh um er hmm well actually basically calling call
called want wanted need needed bought buy buying took take taking got get getting looking look checking check
speaking speak talking talk regarding concerning reg trying try tried lost losing filed file filing raise raised
raising wanting like love living live stay staying residing reside from here today yesterday tomorrow
policy claim insurance insured health life car bike vehicle motor medical premium renewal renew
monday tuesday wednesday thursday friday saturday sunday january february march april may june july august
september october november december
agent customer caller advisor representative executive manager team department desk support
mr mrs ms miss mister shri smt sri dr prof kumari mx
""".split()) | common_words()

# "I'd", "who's", "y'all": a stem below or any stop word, plus these endings; and anything ending in n't
_ENDINGS = r"(?:['’](?:s|d|m|ve|ll|re)){1,4}"     # capped, so a run of them is still read in linear time
_ENDING = re.compile(_ENDINGS + "$", re.I)
ENDINGS_IN_TEXT = re.compile(_ENDINGS + r"(?![^\W\d_])", re.I)
_POSSESSIVE = re.compile(r"['’]s$", re.I)
_NEGATION = re.compile(r"n't(?:'ve)?$")
_STEMS = {"who", "whom", "what", "which", "let", "one", "nothing", "something", "anything", "everything", "nobody",
          "somebody", "anybody", "everybody", "someone", "anyone", "everyone"}
_STOP_NAMES = {"will", "may", "april", "june", "august", "kar", "more"}   # stop words that are also names, so "Will's" stays one


def is_name_stop(word: str) -> bool:
    """A word that is never a name: a stop word or an English contraction, with ’ read as '."""
    w = word.lower().replace("’", "'")
    if w in _NAME_STOP or w == "y'all" or _NEGATION.search(w):
        return True
    stem = _ENDING.sub("", w)
    if stem == w:
        return False
    return stem in _STEMS or (stem in _NAME_STOP and not (stem in _STOP_NAMES and w[len(stem):] in ("'s", "'d", "'ll")))


def listed_form(word: str) -> str:
    """The word as the name and city lists spell it: ’ as ', without a trailing 's."""
    return _ENDING.sub("", word).lower().replace("’", "'")


def stands_alone(word: str) -> bool:
    """Whether a later mention of this word on its own is worth masking."""
    return not is_name_stop(word) and listed_form(word) not in BUSINESS_WORDS


def name_words(name: str) -> list[str]:
    """The words of a name that may be mentioned alone, a possessive also without its ending."""
    words = [w for m in WORD_RE.finditer(name) for w in (m.group(), _ENDING.sub("", m.group()))]
    return [w for w in dict.fromkeys(words) if stands_alone(w)]


_INTRODUCED = {"title", "title-hindi", "self-strong"}


def same_case_only(word: str, name: str, note: str | None) -> bool:
    """A word cut from a possessive ("Mom" of "Mom's") that nothing says is a name: spread it only as it is written."""
    return (word not in {m.group() for m in WORD_RE.finditer(name)} and note not in _INTRODUCED
            and listed_form(word) not in {*load_list("first_names.txt"), *load_list("surnames.txt")})


# What can follow a possessive without being anybody's name: who people are to each other, and what they own.
_NOT_A_NAME = set("""assistant nurse hygienist patient secretary receptionist dentist therapist coordinator doctor client customer
boss team staff kid kids baby child neighbour neighbor mom mum dad wife husband son daughter brother sister partner friend
colleague mother father new next last first other slot appointment schedule calendar desk front line number name file room
day week time availability birthday note lunch order car prescription results report payment visit cleaning account booking
reservation record records refill test scan form email message address teeth whitening available morning afternoon evening
opening hours savings loan balance credit debit card mortgage insoles""".split())


def capitalised(word: str) -> str:
    return word[:1].upper() + word[1:]


def with_capital(word: str) -> str:
    """A pattern for the word written with that first letter, the rest in any case."""
    return any_apostrophe(re.escape(word[:1])) + "(?i:" + any_apostrophe(re.escape(word[1:])) + ")"


def any_apostrophe(pattern: str) -> str:
    """An escaped literal that matches its apostrophes written either way."""
    return pattern.replace("’", "'").replace("'", "['’]")

_LOWER = rf"(?:(?![{UPPER}]){LETTER})"
_NAME_TOKEN = rf"(?:[{UPPER}]['’])?[{UPPER}]{_LOWER}+"     # a capitalised word in any cased script, "O'Brien" too

_SELF_CUES = (r"my\s+name\s+is|my\s+name['’]s|name\s+is|myself|call\s+me|this\s+is|i\s+am|i['’]m|im|it['’]s|it\s+is|speaking\s+with|"
              r"speaking\s+to|talking\s+to|am\s+i\s+speaking\s+(?:with|to)|on\s+behalf\s+of|ask\s+for|asking\s+for|connect\s+me\s+(?:to|with)")
_STRONG_SELF = re.compile(r"(?:my\s+name\s+is|my\s+name['’]s|myself|call\s+me)\s+", re.I)
_WEAK_SELF = re.compile(r"\b(?:" + _SELF_CUES + r")\s+", re.I)
_TITLE = re.compile(r"\b(?:Mr|Mrs|Ms|Miss|Mister|Shri|Smt|Sri|Dr|Prof|Kumari|Mx)\b\.?\s+", re.I)
_RELATION = (r"wife|husband|son|daughter|mother|father|spouse|nominee|brother|sister|proposer|insured|policyholder|"
             r"beneficiary|friend|colleague|uncle|aunt|nephew|niece|grandfather|grandmother|cousin|partner|"
             r"mother-in-law|father-in-law|son-in-law|daughter-in-law|wife['’]s|husband['’]s|doctor|doc")
_REL_REV = re.compile(B_BEFORE + rf"({_NAME_TOKEN}(?:\s+{_NAME_TOKEN})?)" + r"\s+(?:is|was)\s+(?:also\s+)?my\s+(?:" + _RELATION.replace("wife['’]s|husband['’]s|", "") + r")\b")
_REL_REV_NOT = {"this", "that", "it", "he", "she", "there", "who", "what", "here", "which", "everyone", "someone", "nobody"}
_REL = re.compile(r"\b(?:" + _RELATION + r")\b\s*(?:,|:|-|is|named|called|name\s+is|being)?\s*(?:is\s+)?", re.I)
_ROLE = re.compile(r"\b(?:agent|advisor|executive|representative|officer|manager|rm|doctor|dr)\s+", re.I)
_GREET = re.compile(r"\b(?:hello|hi|hey|dear|thanks|thank\s+you|namaste|welcome)\b,?\s+", re.I)


# Given names that are also ordinary words. Only trusted right after a relation/title/role cue,
# never after "this is"/"i am" ("i am happy").
_WORDLIKE_NAMES = {"hope", "faith", "rose", "honey", "sunny", "pearl", "lucky", "rocky", "bobby", "happy", "joy", "grace",
                   "ruby", "daisy", "lily", "jasmine", "sweety", "pinky", "bunty", "chintu", "guddu", "pappu"}


def _take_known(text: str, pos: int, wordlike_ok: bool):
    """Lowercase/ASR fallback: read 1-3 tokens only if they are known given names or surnames."""
    names = set(load_list("first_names.txt")) | set(load_list("surnames.txt"))
    if wordlike_ok:
        names |= _WORDLIKE_NAMES
    i, first, last = pos, None, None
    for _ in range(3):
        m = WORD_RE.match(text, i)
        if not m or is_name_stop(m.group()) or listed_form(m.group()) not in names:
            break
        first = m.start() if first is None else first
        last = m.end()
        if _POSSESSIVE.search(m.group()):
            break
        gap = re.compile(r"[ \t]+").match(text, last)
        if not gap:
            break
        i = gap.end()
    return [(first, last)] if first is not None else []


_CITIES: set[str] = set()


def _CITYSET() -> set[str]:
    if not _CITIES:
        _CITIES.update(c for c in load_list("cities.txt") if " " not in c)
    return _CITIES


def _take_name(text: str, pos: int, allow_lower: bool, max_tokens: int = 3, allow_city: bool = False,
               lower_owned: list[str] | None = None) -> list[tuple[int, int]]:
    """Read up to max_tokens name tokens from pos. Returns the name as [(start, end)], or [] for none.

    A possessive ends the name ("Shah's next slot"). Within the same reach, a capitalised or listed name after it is
    a further name of its own ("Shah's assistant Emma"). The lower-case words there that may be a name ("shah's
    assistant jessica") are added to ``lower_owned``, so that "Jessica" is masked when it is written with a capital."""
    toks, later = [], []
    i = pos
    owned = False
    for _ in range(max_tokens):
        m = WORD_RE.match(text, i)
        if not m:
            break
        w = m.group()
        if is_name_stop(w) or (w.lower() in _CITYSET() and not (allow_city and not toks)):
            break
        deva = has_devanagari(w) or is_caseless(w)
        cap = deva or (w[0].isupper() and not (w.isupper() and len(w) > 1))
        if not cap and not (allow_lower and (w.islower() or deva)):
            break
        if not owned:
            toks.append(m)
        elif stands_alone(w):
            bare = _ENDING.sub("", w)                 # "zoltan’s mother": remember "zoltan"
            if lower_owned is not None and w.islower() and len(bare) >= 3 and listed_form(w) not in _NOT_A_NAME:
                lower_owned.append(bare)
            if not (cap or listed_form(w) in {*load_list("first_names.txt"), *load_list("surnames.txt"),
                                              *load_list("english_names.txt"), *_WORDLIKE_NAMES}):
                pass                                  # not masked here
            elif later and not text[later[-1][1]:m.start()].strip():
                later[-1] = (later[-1][0], m.end())
            else:
                later.append((m.start(), m.end()))
        owned = owned or bool(_POSSESSIVE.search(w))
        i = m.end()
        gap = re.compile(r"[ \t]+").match(text, i)
        if not gap:
            break
        i = gap.end()
    return [(toks[0].start(), toks[-1].end()), *later] if toks else []


_HI_STRONG = re.compile(
    B_BEFORE + r"(?:mera\s+naam(?:\s+hai)?|mera\s+nam|meri\s+naam|naam\s+hai|naam\s*[:\-]|my\s+naam|apna\s+naam|aapka\s+naam\s+(?:hai|kya\s+hai)|"
    r"(?:ka|ki|ke)\s+naam|(?:का|की|के)\s+नाम|मेरा\s+नाम(?:\s+है)?|मेरा\s+नाम|नाम\s+है|नाम\s*[:\-]|आपका\s+नाम|अपना\s+नाम)\s*", re.I)
_HI_BOL = re.compile(B_BEFORE + r"(?:main|mai|mein|मैं|मै)\s+", re.I)
_HI_BOL_AFTER = re.compile(r"\s+(?:bol|baat|speak|call|बोल|बात|कॉल)", re.I)
_TITLE_HI = re.compile(B_BEFORE + r"(?:shrimati|srimati|shriman|sushri|shri|smt|श्रीमती|श्रीमान|सुश्री|श्री|डॉक्टर|डॉ|कुमारी|कुमार(?=\s))\.?\s+", re.I)
_REL_HI = re.compile(
    B_BEFORE + r"(?:pitaji|papa|pappa|pita|mummy|maa|mataji|patni|pati|biwi|shauhar|beta|beti|bhai|bhaiya|behen|bahan|dada|dadi|nana|nani|"
    r"chacha|mama|massi|bua|saas|sasur|nominee|पिताजी|पापा|पिता|मम्मी|माँ|माता|पत्नी|पति|बीवी|बेटा|बेटी|भाई|बहन|नॉमिनी)"
    r"(?:\s+(?:ka|ki|ke|का|की|के)\s+(?:naam|nam|नाम))?\s*(?:,|:|-|hai|है)?\s*", re.I)
_HONORIFIC = re.compile(B_BEFORE + r"(\S{1,64})\s+(?:ji|jee|sahab|sahib|saab|bhai|bhaiya|didi|जी|साहब|भाई|भैया|दीदी)" + B_AFTER)
_GREET_HI = re.compile(B_BEFORE + r"(?:namaste|namaskar|pranam|नमस्ते|नमस्कार|प्रणाम)\s*,?\s*", re.I)


class CueNameDetector:
    name = "cue-names"

    def detect(self, text: str) -> list[Span]:
        return self._detect(text)[0]

    def lower_owned(self, text: str) -> list[str]:
        """The lower-case words after a possessive that may be a name, capitalised."""
        return [capitalised(w) for w in self._detect(text)[1]] if "'" in text or "’" in text else []

    def _detect(self, text: str) -> tuple[list[Span], list[str]]:
        spans: list[Span] = []
        owned: list[str] = []
        take = functools.partial(_take_name, lower_owned=owned)

        def add(found, score, note):
            for start, end in found:
                spans.append(Span(start, end, "PERSON", score, self.name, PRIORITY_CUE, {"note": note}))

        for m in _STRONG_SELF.finditer(text):
            add(take(text, m.end(), allow_lower=True, allow_city=True), 0.85, "self-strong")
        for m in _WEAK_SELF.finditer(text):
            add(take(text, m.end(), allow_lower=False) or _take_known(text, m.end(), False), 0.75, "self-weak")
        for m in _TITLE.finditer(text):
            add(take(text, m.end(), allow_lower=True, max_tokens=3), 0.85, "title")
        for m in _REL.finditer(text):
            lower_ok = bool(re.search(r"named|called|name", m.group(), re.I))
            add(take(text, m.end(), allow_lower=lower_ok, allow_city=lower_ok) or _take_known(text, m.end(), True), 0.7, "relation")
        for m in _REL_REV.finditer(text):               # "Will is my nominee"
            w = m.group(1)
            if w.lower() not in _REL_REV_NOT:
                add([(m.start(1), m.end(1))], 0.7, "relation-reverse")
        for m in _GREET.finditer(text):
            add(take(text, m.end(), allow_lower=False) or _take_known(text, m.end(), False), 0.6, "greeting")
        for m in _HI_STRONG.finditer(text):
            add(take(text, m.end(), allow_lower=True, allow_city=True), 0.85, "self-hindi")
        for m in _HI_BOL.finditer(text):
            se = take(text, m.end(), allow_lower=True, max_tokens=2)
            if se and _HI_BOL_AFTER.match(text, se[-1][1]):
                add(se, 0.8, "self-bol")
        for m in _TITLE_HI.finditer(text):
            add(take(text, m.end(), allow_lower=True, max_tokens=3), 0.85, "title-hindi")
        for m in _REL_HI.finditer(text):
            add(take(text, m.end(), allow_lower=False, allow_city=bool(re.search(r"naam|nam\b|नाम", m.group(), re.I))) or _take_known(text, m.end(), True), 0.7, "relation-hindi")
        for m in _GREET_HI.finditer(text):
            add(take(text, m.end(), allow_lower=False) or _take_known(text, m.end(), False), 0.6, "greeting-hindi")
        for m in _HONORIFIC.finditer(text):
            w = m.group(1)
            if not is_name_stop(w) and w.lower() not in _CITYSET() and (w[0].isupper() or has_devanagari(w) or is_caseless(w)) and WORD_RE.fullmatch(w):
                add([(m.start(1), m.end(1))], 0.65, "honorific")
        self._pairs(text, add)
        names = load_list("first_names.txt")
        for m in _ROLE.finditer(text):
            add(take(text, m.end(), allow_lower=False) or _take_known(text, m.end(), True), 0.7, "role")
        spans = self._dedupe(spans)
        spans += self._propagate(text, spans)
        for word in dict.fromkeys(owned):
            for m in re.finditer(B_BEFORE + with_capital(capitalised(word)) + B_AFTER, text):
                if not any(m.start() < s.end and s.start < m.end() for s in spans):
                    spans.append(Span(m.start(), m.end(), "PERSON", 0.65, self.name, PRIORITY_CUE, {"note": "propagated"}))
        return spans, owned

    @staticmethod
    def _pairs(text, add):
        """Known given name followed by a known surname, in any script and any case ("Rahul Sharma", "राकेश शर्मा")."""
        first, last = set(load_list("first_names.txt")), set(load_list("surnames.txt"))
        toks = list(WORD_RE.finditer(text))
        for a, b in zip(toks, toks[1:]):
            wa, wb = listed_form(a.group()), listed_form(b.group())
            if wa in first and wb in last and not is_name_stop(a.group()) and not is_name_stop(b.group()) and re.fullmatch(r"[ \t]+", text[a.end():b.start()]):
                add([(a.start(), b.end())], 0.7, "name-pair")

    @staticmethod
    def _dedupe(spans):
        best = {}
        for s in spans:
            k = (s.start, s.end)
            if k not in best or s.score > best[k].score:
                best[k] = s
        return sorted(best.values(), key=lambda s: s.start)

    def _propagate(self, text, spans):
        """Other mentions of a token already identified as part of a name."""
        seen = {}
        for s in spans:
            name = text[s.start:s.end]
            base = _ENDING.sub("", name)
            whole = [base] if re.search(r"\w['’]\w", base) else []             # "Sean O'Connor" again is one name
            for w in name_words(name) + whole:
                if len(w) >= 3:
                    seen[w.replace("’", "'")] = True
        out = []
        for w in sorted(seen, key=len, reverse=True):          # a whole name before the words inside it
            for m in re.finditer(B_BEFORE + any_apostrophe(re.escape(w)).replace(r"\ ", r"[ \t]+") + B_AFTER, text):
                if any(m.start() < s.end and s.start < m.end() for s in spans + out):
                    continue
                out.append(Span(m.start(), m.end(), "PERSON", 0.65, self.name, PRIORITY_CUE, {"note": "propagated"}))
        return out


# Lexicons: health, providers, locations
_PRODUCT_BEFORE = {"guard", "shield", "secure", "protect", "saver", "suraksha"}
_PRODUCT_AFTER = {"shield", "gold", "platinum", "silver", "max", "plan", "floater", "secure", "guard", "protect", "suraksha",
                  "saver", "advantage", "premier"}
_HEALTH_RX_HOLDER: list = []


class LexiconDetector:
    name = "lexicon"

    def __init__(self):
        self.health = re.compile(r"(?<![A-Za-z0-9])(?:" + _alt(load_list("health_terms.txt")) + r")(?![A-Za-z0-9])", re.I)
        _HEALTH_RX_HOLDER[:] = [self.health]
        hosp = _alt(load_list("hospitals.txt"))
        self.hosp_name = re.compile(r"(?<![A-Za-z0-9])(?:" + hosp + r")(?:\s+(?:Super\s+Speciality\s+)?(?:Hospitals?|Clinic|Healthcare|Health\s+Care|Medical\s+Cent(?:er|re)|Institute\S*))?(?![A-Za-z0-9])", re.I)
        self.hosp_generic = re.compile(
            r"(?<![A-Za-z0-9])((?:[A-Z][\w&.'-]+\s+){1,3})(?:Hospitals?|Clinic|Nursing\s+Home|Diagnostics?|Diagnostic\s+Cent(?:er|re)|"
            r"Medical\s+Cent(?:er|re)|Polyclinic|Pathlab|Laborator(?:y|ies))\b")
        cities = [c for c in load_list("cities.txt")]
        self.city = re.compile(r"(?<![A-Za-z0-9])(?:" + _alt(cities) + r")(?![A-Za-z0-9])", re.I)

    @staticmethod
    def _product_like(text: str, a: int, b: int) -> bool:
        """A Capitalised term sitting between other Capitalised words is a plan or product name."""
        if not text[a].isupper():
            # lowercase ASR: no capitalisation signal, so look for product vocabulary right next to the term
            p = re.search(r"([a-z]+) $", text[:a])
            n = re.match(r" ([a-z]+)", text[b:])
            nxt_w = n.group(1) if n else ""
            if nxt_w == "plus":  # "diabetes plus hypertension" is a conjunction, "Diabetes Plus" a plan
                tail = text[b + 1 + len(nxt_w):b + 40]
                return not _HEALTH_RX_HOLDER[0].match(tail.lstrip()) if _HEALTH_RX_HOLDER else True
            return (p is not None and p.group(1) in _PRODUCT_BEFORE) or nxt_w in _PRODUCT_AFTER
        prev = re.search(r"([A-Za-z]+)[ ]$", text[:a])
        nxt = re.match(r"[ ]([A-Za-z]+)", text[b:])
        def cap(w, sentence_start=False):
            return bool(w) and w[0].isupper()
        before_cap = bool(prev) and prev.group(1)[0].isupper() and not re.search(r"[.?!:]\s+[A-Za-z]+ $", text[:a])
        after_cap = bool(nxt) and nxt.group(1)[0].isupper()
        return before_cap or after_cap

    def detect(self, text: str) -> list[Span]:
        out = []
        for m in self.health.finditer(text):
            if self._product_like(text, m.start(), m.end()):
                continue
            out.append(Span(m.start(), m.end(), "HEALTH", 0.8, self.name, PRIORITY_CUE))
        for m in self.hosp_name.finditer(text):
            out.append(Span(m.start(), m.end(), "PROVIDER", 0.8, self.name, PRIORITY_CUE))
        for m in self.hosp_generic.finditer(text):
            out.append(Span(m.start(), m.end(), "PROVIDER", 0.7, self.name, PRIORITY_CUE))
        for m in self.city.finditer(text):
            out.append(Span(m.start(), m.end(), "LOCATION", 0.75, self.name, PRIORITY_CUE))
        return out


# Addresses
_ADDR_START = re.compile(
    r"(?<![A-Za-z])(?:(?:flat|house|plot|door|room|villa|apartment|apt|block|building|tower|wing|shop|office|h\.?\s*no|survey)\b\.?\s*(?:no\.?|number|#)?\s*(?=\W*(?:\d|(?-i:[A-Z])|(?:zero|one|two|three|four|five|six|seven|eight|nine|double|triple|ek|do|teen|char|chaar|paanch|chhe|saat|aath|nau)\b))"
    r"|(?:i\s+)?(?:live|stay|reside|residing|staying|living|located)\s+(?:at|in|on)\s+|(?<!ip\s)(?<!mac\s)(?<!email\s)(?<!e-mail\s)(?<!web\s)address\s+is\s+|(?<!ip\s)(?<!mac\s)(?<!email\s)(?<!e-mail\s)(?<!web\s)(?:residential\s+)?address\s*[:\-]\s*)", re.I)
_ADDR_CONNECT = {"near", "opposite", "opp", "behind", "beside", "next", "to", "of", "the", "road", "street", "st", "rd", "lane",
                 "nagar", "colony", "society", "apartments", "apartment", "complex", "park", "mall", "market", "chowk",
                 "layout", "cross", "main", "sector", "phase", "extension", "ext", "enclave", "vihar", "wadi", "naka",
                 "chawl", "bunglow", "bungalow", "residency", "heights", "towers", "garden", "gardens", "city", "stop",
                 "station", "hospital", "school", "temple", "church", "mosque", "bank", "circle", "square", "bridge",
                 "highway", "ward", "village", "post", "taluka", "dist", "district", "area", "and", "in", "off", "at", "no",
                 "bus", "metro", "railway", "airport", "gate", "pump", "petrol", "junction", "flyover", "signal", "crossing",
                 "stand", "lake", "hills", "hill", "nagar", "east", "west", "north", "south", "central", "old", "new",
                 "salt", "civil", "lines"}
_ADDR_STOP = {"i", "we", "my", "want", "wanted", "need", "please", "so", "because", "which", "that", "is", "was", "have", "has",
              "had", "will", "would", "can", "could", "thank", "thanks", "okay", "ok", "yes", "also", "then", "now", "call",
              "back", "later", "soon", "again", "tomorrow", "tonight", "tonite", "afterwards",
              "calling", "contact", "mobile", "phone", "email", "pin", "pincode", "policy", "claim", "born", "dob", "sir",
              "madam", "but", "or", "you", "your", "he", "she", "they", "it", "uh", "um", "hello", "number", "aadhaar",
              "pan", "card", "bank", "account", "ifsc"}
_ADDR_STOP |= common_words()
_ADDR_STOP -= {"bank"}  # "Bank Road" is an address; "bank" only stops lowercase after digits (handled below)


_LANDMARK = re.compile(
    r"\b(?:near|at|opposite|behind|beside|off)\s+((?:[A-Z][A-Za-z.&'-]*\s+){1,4}(?:junction|circle|signal|chowk|flyover|crossing|bridge|road|highway|mall|station|square|park|temple|market|stand|nagar|colony|layout|sector))\b")


class AddressDetector:
    name = "address"

    def __init__(self):
        cities = set(load_list("cities.txt"))
        self.cities = cities
        self.max_city_words = max(len(c.split()) for c in cities)

    def _is_city_at(self, words: list[tuple[str, int, int]], i: int):
        for n in range(min(self.max_city_words, len(words) - i), 0, -1):
            cand = " ".join(w[0].lower() for w in words[i:i + n])
            if cand in self.cities:
                return n
        return 0

    def detect(self, text: str) -> list[Span]:
        out = []
        for m in _ADDR_START.finditer(text):
            line_end = text.find("\n", m.end())
            line_end = len(text) if line_end == -1 else line_end
            seg = text[m.end():line_end]
            words = [(w.group(), m.end() + w.start(), m.end() + w.end()) for w in re.finditer(r"[A-Za-z0-9/'&.\-]+(?=[,\s]|$)|,", seg)]
            asr_lower = m.group().strip()[:1].islower() and seg[:1].islower()
            is_cue_flat = bool(re.match(r"(?i)(flat|house|plot|door|room|villa|apartment|apt|block|building|tower|wing|shop|office|h\.?\s*no|survey)", m.group().strip()))
            start = m.start() if is_cue_flat else m.end()
            last_end = None
            count = 0
            i = 0
            digit_run = 0
            while i < len(words) and count < 16:
                w, ws, we = words[i]
                lw = w.lower().strip(".,")
                if w == "," or lw in {"um", "uh", "er", "erm", "hmm"}:
                    i += 1
                    continue
                if self._is_city_at(words, i):
                    break
                if re.fullmatch(r"\d{6}", w):
                    break
                if lw in _ADDR_STOP and lw not in _ADDR_CONNECT:
                    break
                if lw in {"zero", "oh", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"} or w.isdigit():
                    digit_run += 1
                    if digit_run > 6 and count > 6:
                        break
                else:
                    digit_run = 0
                ok = w[0].isupper() or w[0].isdigit() or lw in _ADDR_CONNECT or lw in {"zero", "oh", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"} or asr_lower
                if not ok:
                    break
                last_end = we
                count += 1
                i += 1
            if False:
                pass
            if last_end is not None and (last_end - start) >= 6:
                end = last_end
                while end > start and text[end - 1] in ".,; ":
                    end -= 1
                # drop trailing spoken-digit run that is really a pincode (>=5 digit words)
                out.append(Span(start, end, "ADDRESS", 0.75, self.name, PRIORITY_CUE))
        return out + self.landmarks(text)

    def landmarks(self, text: str) -> list[Span]:
        return [Span(m.start(1), m.end(1), "ADDRESS", 0.65, self.name, PRIORITY_CUE, {"note": "landmark"}) for m in _LANDMARK.finditer(text)]
