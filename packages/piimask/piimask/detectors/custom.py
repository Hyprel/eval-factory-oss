"""Customer-declared rules: ``custom_patterns`` (a regex) and ``context_rules`` (a value shape after a cue phrase)."""
from __future__ import annotations

import re
from bisect import bisect_right

import regex

try:                                    # Python 3.11+
    from re import _parser as sre_parse
except ImportError:                     # pragma: no cover
    import sre_parse

from ..types import Span

MAX_PATTERN = 500
MAX_EXPANDED = 1000              # atoms a pattern may unroll to: the regex compiler allocates one copy per repeat
MAX_CHOICES = 64                 # ways one sequence of bounded repeats and alternations can split a text
PATTERN_TIMEOUT_S = 0.1          # hard match-time limit: the load-time check cannot catch everything
FLAGS = {"i": re.I, "m": re.M, "s": re.S, "x": re.X}
VALUE_SHAPES = {
    "digits": r"\b\d{4,16}\b",
    "alphanumeric": r"\b(?=[A-Za-z0-9\-]*\d)[A-Za-z0-9\-]{5,20}\b",   # needs a digit, so plain words stay
}
# above the cue and format rules, below checksum-validated ids
PATTERN_PRIORITY, CONTEXT_PRIORITY = 95, 90


_REPEATS = {"MAX_REPEAT", "MIN_REPEAT", "POSSESSIVE_REPEAT"}


def _children(op: str, arg) -> list:
    """The sub-sequences of one parsed token."""
    if op in _REPEATS:
        return [arg[2]]
    if op == "SUBPATTERN":
        return [arg[-1]]
    if op == "BRANCH":
        return list(arg[1])
    if op in ("ASSERT", "ASSERT_NOT"):
        return [arg[1]]
    if op == "ATOMIC_GROUP":
        return [arg]
    return []


def _flat(seq):
    """The tokens of ``seq`` with groups opened up, so a group cannot hide two repeats from each other."""
    for op, arg in seq:
        name = str(op)
        if name in ("SUBPATTERN", "ATOMIC_GROUP"):
            yield from _flat(_children(name, arg)[0])
        else:
            yield name, arg


def _min_width(op: str, arg) -> int:
    if op in ("AT", "ASSERT", "ASSERT_NOT"):
        return 0
    if op in _REPEATS:
        return arg[0] * sum(_min_width(*t) for t in _flat(arg[2]))
    if op == "BRANCH":
        return min(sum(_min_width(*t) for t in _flat(arm)) for arm in arg[1])
    return 1


def _varies(op: str, arg) -> bool:
    return op in _REPEATS and arg[1] > arg[0] and arg[1] > 2


def _atoms(op: str, arg):
    """The one-character tokens a token can consume."""
    if op in ("LITERAL", "NOT_LITERAL", "ANY", "IN"):
        yield op, arg
    elif op not in ("AT", "ASSERT", "ASSERT_NOT"):
        for child in _children(op, arg):
            for t in _flat(child):
                yield from _atoms(*t)


def _finite(op: str, arg) -> set[str] | None:
    """The characters an atom can match, in both cases, or None when they cannot be listed."""
    items = [(op, arg)] if op == "LITERAL" else [(str(o), a) for o, a in arg] if op == "IN" else []
    codes: list[int] = []
    for o, a in items:
        if o == "LITERAL":
            codes.append(a)
        elif o == "RANGE" and a[1] - a[0] < 1000:
            codes += range(a[0], a[1] + 1)
        else:
            return None
    chars = {chr(c) for c in codes}
    return chars | {c.swapcase() for c in chars} if chars else None


_CATEGORIES = {"DIGIT": str.isdigit, "SPACE": str.isspace, "WORD": lambda c: c.isalnum() or c == "_"}


def _matches(op: str, arg, c: str) -> bool:
    if op == "LITERAL":
        return ord(c) == arg
    if op == "NOT_LITERAL":
        return ord(c) != arg
    if op != "IN":
        return True
    hit = negate = False
    for o, a in arg:
        o = str(o)
        if o == "NEGATE":
            negate = True
        elif o == "LITERAL":
            hit |= ord(c) == a
        elif o == "RANGE":
            hit |= a[0] <= ord(c) <= a[1]
        else:
            name = str(a).rsplit("_", 1)[-1]
            test = _CATEGORIES.get(name)
            hit |= True if test is None else test(c) != ("_NOT_" in str(a))
    return hit != negate


def _disjoint(a, b) -> bool:
    """True only when no character can satisfy both atoms."""
    for x, y in ((a, b), (b, a)):
        chars = _finite(*x)
        if chars is not None:
            return not any(_matches(*y, c) for c in chars)
    kinds = [{str(v) for o, v in arg} if op == "IN" else set() for op, arg in (a, b)]
    space, other = {"CATEGORY_SPACE"}, ({"CATEGORY_DIGIT"}, {"CATEGORY_WORD"})
    return (kinds[0] == space and kinds[1] in other) or (kinds[1] == space and kinds[0] in other)


def _apart(a: list, b: list) -> bool:
    return all(_disjoint(x, y) for x in a for y in b)


def _choices(seq) -> int:
    """How many ways the bounded repeats and alternations of one sequence can split a text. Unbounded repeats are
    limited by how many may overlap instead."""
    total = 1
    for op, arg in _flat(seq):
        if op == "BRANCH":
            total *= sum(_choices(arm) for arm in arg[1])
        elif op in _REPEATS and arg[1] != sre_parse.MAXREPEAT:
            total *= (arg[1] - arg[0] + 1) * (_choices(arg[2]) if arg[1] == 1 else 1)
        total = min(total, MAX_CHOICES + 1)
    return total


def _crowded(seq) -> bool:
    """True when three or more variable parts can compete for the same characters."""
    chain: list[list] = []
    for op, arg in _flat(seq):
        atoms = list(_atoms(op, arg))
        if op == "BRANCH" or (op in _REPEATS and arg[1] > arg[0]):
            if sum(not _apart(atoms, other) for other in chain) >= 2:
                return True
            chain.append(atoms)
        elif _min_width(op, arg) and all(_apart(atoms, other) for other in chain):
            chain = []
    return False


def _backtracks(seq, repeated: int = 0) -> bool:
    """True when the parsed pattern could backtrack without end. ``repeated``: the largest count of an enclosing repeat."""
    pending, wide = False, 0         # a variable repeat with nothing mandatory after it yet; unbounded ones seen
    if _choices(seq) > MAX_CHOICES or _crowded(seq):
        return True
    last: list = []                  # the atoms of the pending repeat
    for op, arg in _flat(seq):
        if op.startswith("GROUPREF"):
            return True
        if repeated and (op in ("BRANCH", "ASSERT", "ASSERT_NOT") or (op in _REPEATS and arg[1] > arg[0])):
            return True
        if op in _REPEATS and repeated > 10 and arg[1] > 1:
            return True
        # a branch that may be empty and holds a variable repeat behaves like one
        loose = _varies(op, arg) or (op == "BRANCH" and _min_width(op, arg) == 0
                                     and any(_varies(*t) for arm in arg[1] for t in _flat(arm)))
        if loose:
            if pending:
                return True
            pending, last = True, list(_atoms(op, arg))
            wide += op in _REPEATS and arg[1] > 10
        elif _min_width(op, arg) and _apart(list(_atoms(op, arg)), last):
            pending = False
        inner = max(repeated, arg[1]) if op in _REPEATS and arg[1] > 1 else repeated
        if any(_backtracks(child, inner) for child in _children(op, arg)):
            return True
    return wide > 3


def _expanded_size(seq, limit: int = MAX_EXPANDED) -> int:
    """How many atoms ``seq`` unrolls to, counted on the parse tree. Stops as soon as the total passes ``limit``."""
    total = 0
    for op, arg in seq:
        name = str(op)
        if name in _REPEATS:
            lo, hi, sub = arg
            unbounded = hi == sre_parse.MAXREPEAT
            if lo > limit or (not unbounded and hi > limit):
                raise ValueError("pattern expands too large")
            total += max(1, lo if unbounded else hi) * max(1, _expanded_size(sub, limit))
        else:
            children = _children(name, arg)
            total += 1                   # a group costs something even when it is empty
            for child in children:
                if total > limit:
                    break
                total += _expanded_size(child, limit)
        if total > limit:
            break
    return total


# The size and backtracking checks read the ``re`` parse tree, but ``regex`` runs the pattern. Syntax the two read
# differently would get past them.
_POSIX_CLASS = re.compile(r"\[:[^\]]*:\]")
_VERBOSE_GROUP = re.compile(r"\(\?[A-Za-z]*x")
_ODD_BRACE = re.compile(r"(?<!\\)(?:\\\\)*\{(?![0-9]*,?[0-9]*\})")


def _read_differently(pattern: str, verbose: bool) -> bool:
    if _POSIX_CLASS.search(pattern):
        return True
    if not (verbose or _VERBOSE_GROUP.search(pattern)):
        return False                     # verbose mode also differs on which spaces and braces it skips
    return any(not (" " <= c <= "~" or c in "\t\n\r") for c in pattern) or bool(_ODD_BRACE.search(pattern))


def compile_safe(pattern, flags: str = "") -> regex.Pattern:
    """Compile a customer regex, or raise ValueError saying why it is not accepted."""
    if not isinstance(pattern, str) or not pattern:
        raise ValueError("pattern must be a non-empty string")
    if len(pattern) > MAX_PATTERN:
        raise ValueError(f"pattern is longer than {MAX_PATTERN} characters")
    if not isinstance(flags, str) or set(flags.lower()) - set(FLAGS):
        raise ValueError(f"flags must be letters from {''.join(FLAGS)!r}")
    bits = 0
    for f in flags.lower():
        bits |= FLAGS[f]
    if _read_differently(pattern, bool(bits & re.X)):
        raise ValueError("pattern uses unsupported syntax: no [:name:] classes; in verbose mode only plain ASCII, and "
                         "braces only as repeats such as {3,8}")
    try:                                 # parse first: it does not unroll repeats, compiling does
        tree = sre_parse.parse(pattern, bits)
        if _expanded_size(tree) > MAX_EXPANDED:
            raise ValueError("pattern expands too large")
        if _backtracks(tree):
            raise ValueError("pattern can backtrack without end: no backreferences, no variable repeats nested or side by "
                             "side, no alternation or lookaround inside a repeat, and few optional parts or alternatives in "
                             "a row")
        rx = regex.compile(pattern, bits)
        empty = rx.search("", timeout=PATTERN_TIMEOUT_S)
    except (re.error, regex.error, OverflowError, RecursionError):
        raise ValueError("invalid regex") from None          # the message can quote the pattern
    except TimeoutError:
        raise ValueError("pattern is too slow") from None
    if empty:
        raise ValueError("pattern matches the empty string")
    return rx


def _cue_regex(cues: list[str]) -> re.Pattern:
    alts = "|".join(r"\s+".join(map(re.escape, c.split())) for c in sorted(cues, key=len, reverse=True))
    return re.compile(r"(?<![^\W_])(?:" + alts + r")(?![^\W_])", re.I)


class CustomDetector:
    name = "custom"

    def __init__(self, custom_patterns: list[dict], context_rules: list[dict], timeout: float = PATTERN_TIMEOUT_S):
        self.timeout = timeout
        self.patterns = [(compile_safe(p["pattern"], p.get("flags", "")), p["type"], float(p.get("confidence", 0.95)), p["name"])
                         for p in custom_patterns]
        self.rules = []
        for r in context_rules:
            value = compile_safe(r["pattern"] if r["value_shape"] == "custom" else VALUE_SHAPES[r["value_shape"]])
            self.rules.append((_cue_regex(r["cues"]), value, int(r.get("max_gap_chars", 80)), r["type"],
                               float(r.get("confidence", 0.92)), r["name"]))

    def __bool__(self) -> bool:
        return bool(self.patterns or self.rules)

    def _find(self, rx: regex.Pattern, text: str) -> list:
        try:
            return list(rx.finditer(text, timeout=self.timeout))
        except TimeoutError:
            raise RuntimeError("custom pattern timed out") from None     # never quote the text or the pattern

    def detect(self, text: str) -> list[Span]:
        out = []
        for rx, type_, score, name in self.patterns:
            out += [Span(m.start(), m.end(), type_, score, "custom-pattern", PATTERN_PRIORITY, {"note": name})
                    for m in self._find(rx, text) if m.end() > m.start()]
        for cue_rx, value_rx, gap, type_, score, name in self.rules:
            ends = [m.end() for m in cue_rx.finditer(text)]
            if not ends:
                continue
            for m in self._find(value_rx, text):
                i = bisect_right(ends, m.start())        # the nearest cue ending before the value
                if m.end() > m.start() and i and m.start() - ends[i - 1] <= gap:
                    out.append(Span(m.start(), m.end(), type_, score, "context-rule", CONTEXT_PRIORITY, {"note": name}))
        return out
