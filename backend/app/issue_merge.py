# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""Merge open issues that share one root cause.

Diagnosis reads conversations in parallel and names causes in free text, so the same mistake can come back under
several slugs. This folds them into one issue: a fix to one prompt rule fixes all of them, so they are one issue.
Only open issues are touched; fixed, verified and escalated issues are left exactly as they are.
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Optional

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from .services import evidence as evidence_store
from . import root_cause
from .models import Agent, AgentVersion, Issue, IssueEvidence
from .tracker_models import TrackerLink
from .providers.llm import LLMConfig, chat_json
from .enums import IssueStatus, VersionStatus

EVIDENCE_CAP = 60

GROUP_SYSTEM = (
    "You group the open issues found on one AI voice agent. Two issues belong in one group when they share one root "
    "cause: a fix to one rule in the agent's instructions would fix all of them, on the same metric. Issues on different "
    "metrics never share a group, even with one cause: each must be judged on its own metric. Issues that need different "
    "changes stay apart. Leave an issue out when it has no partner.\n"
    'Reply with JSON: {"groups": [{"ids": [1, 2], "title": "<one plain title for the shared root cause>"}]}'
)


# a word: letters or digits of any script, Devanagari vowel signs and viramas included (they are not \w on their own)
_NON_WORD = re.compile(r"[^\w\u0900-\u097F]+|_+")
_CONTRACTION = re.compile(r"\b(?:can|won|don|didn|doesn|isn|wasn|aren|weren|couldn|wouldn|shouldn|hasn|haven|hadn)['’]t\b")


def _norm(text: str) -> str:
    return _NON_WORD.sub(" ", _CONTRACTION.sub(" not ", (text or "").lower())).strip()


# words that say nothing about which mistake it was: a restated cause swaps these freely (Hinglish ones included)
_FILLER = {
    "a", "an", "the", "to", "of", "for", "on", "in", "at", "by", "with", "and", "or", "it", "its", "is", "was", "be", "been", "that", "this",
    "did", "does", "do", "t", "too", "clearly", "properly", "correctly", "explicitly",
    "ne", "ko", "ka", "ki", "ke", "kiya", "kiye", "hai", "hain", "tha", "thi", "raha", "rahi", "gaya", "diya", "liya",
    "की", "का", "के", "गई", "गया",
}
# one word for each set of near-synonyms. Saying, stating, mentioning, telling, giving, providing, quoting and sharing
# are one act ("never stated the date" / "did not give the date"); asking and requesting another; and so on
_SYNONYMS = {
    **{w: "say" for w in ("state", "stated", "states", "stating", "say", "said", "says", "saying", "tell", "told", "tells", "telling", "mention",
                         "mentioned", "mentions", "mentioning", "give", "gave", "given", "gives", "giving", "provide", "provided", "provides",
                         "providing", "quote", "quoted", "quotes", "quoting", "share", "shared", "shares", "sharing")},
    **{w: "ask" for w in ("ask", "asked", "asks", "asking", "request", "requested", "requests", "requesting", "enquire", "enquired", "enquires",
                         "enquiring", "inquire", "inquired", "inquires", "inquiring")},
    **{w: "hear" for w in ("hear", "heard", "hears", "hearing", "listen", "listened", "listens", "listening")},
    **{w: "price" for w in ("price", "prices", "priced", "cost", "costs", "charge", "charges", "charged", "fee", "fees")},
}
# words that say who or what in general, not which mistake: they count, but little, and never on their own
_GENERIC = {"say", "agent", "caller", "customer", "user", "bot", "call", "person", "client"}
GENERIC_WEIGHT = 0.3
# words that say which way it went wrong: an omission ("did not confirm"), a wrong action ("confirmed the wrong booking")
# and a mistimed one ("offered too early") are different causes. Every spelling of a negation folds into "not"
_NOT = {"not", "no", "never", "without", "didnt", "doesnt", "dont", "wont", "cant", "cannot", "missed", "miss", "misses", "missing",
        "skipped", "skip", "skips", "skipping", "failed", "fail", "fails", "failing", "unable", "omitted", "nahi", "nahin", "नहीं", "नही", "ना"}
_POLARITY = {**{w: "not" for w in _NOT},
             "wrong": "wrong", "incorrect": "wrong", "incorrectly": "wrong", "wrongly": "wrong",
             "early": "early", "premature": "early", "prematurely": "early", "late": "late", "later": "late", "delayed": "late"}
SAME_CAUSE = 0.6  # weighted word overlap a restated cause must exceed
SHORT = 4  # titles of at most this many words: one shared specific word is enough
_SUFFIXES = ("ications", "ication", "ations", "ation", "ing", "ied", "ies", "ed", "es", "s", "y", "i")


def _stem(w: str) -> str:
    """Crude: "verification", "verify", "verified" and "verifies" all give "verif"; "dates" and "date" one word."""
    for _ in range(2):
        for suffix in _SUFFIXES:
            if len(w) > len(suffix) + 3 and w.endswith(suffix):
                w = w[: -len(suffix)]
                break
    return w


def _words(text: str) -> set[str]:
    """The words of a cause slug or title that name the mistake, crudely stemmed; negations and the like fold into one
    polarity word each ("never", "did not", "missed", "unable to" -> "not"), near-synonyms into one word each."""
    out = set()
    for w in _norm(text).split():
        if w in _POLARITY:
            out.add(_POLARITY[w])
        elif w in _SYNONYMS:
            out.add(_SYNONYMS[w])
        elif w not in _FILLER:
            out.add(_stem(w))
    return out


def _weight(words: set[str]) -> float:
    return sum(GENERIC_WEIGHT if w in _GENERIC else 1.0 for w in words)


def similarity(a: str, b: str) -> float:
    """How alike two causes (slugs or titles) read, 0 to 1: the overlap of their words, generic ones weighing little.
    0 unless they say the same about which way it went wrong (both omissions, both wrong, both too early...) and share
    specific words: two, or one when both are short ("Wrong price quoted" / "Quoted incorrect price")."""
    x, y = _words(a), _words(b)
    polarity = set(_POLARITY.values())
    if x & polarity != y & polarity:
        return 0.0
    x, y = x - polarity, y - polarity
    specific = (x & y) - _GENERIC
    need = 1 if len(x) <= SHORT and len(y) <= SHORT else 2
    if len(specific) < need:
        return 0.0
    return _weight(x & y) / _weight(x | y)


def _alike(issue: Issue, cause: str, title: str) -> float:
    return max(similarity(m, t) for m in (issue.cause or "", issue.title or "") for t in (cause or "", title or ""))


def same_cause(issue: Issue, cause: str, title: str, metric_id: Optional[int]) -> bool:
    """Is a finding (`cause` slug, `title`, the metric it failed) the issue's root cause, restated? The exact slug, as
    before, whatever metric failed; otherwise only on the same metric (both None counts), with slugs or titles that
    share more than SAME_CAUSE of their words and the same polarity. Deterministic and free: no model is asked."""
    if cause and cause == issue.cause:
        return True
    return issue.metric_id == metric_id and _alike(issue, cause, title) > SAME_CAUSE


def shown_title(issue: Issue) -> str:
    """The title words the server writes for a root cause: a blank one (its only conversation was deleted) reads as its number."""
    return issue.title.strip() or f"Root cause #{issue.id}"


def refill_title(issue: Issue, title: Optional[str]) -> None:
    """A finding matched to a root cause whose title is blank gives it that title; a title that is set is never replaced."""
    if not issue.title.strip() and (title or "").strip():
        issue.title = title or ""


def find_issue(issues: list[Issue], cause: str, title: str, metric_id: Optional[int]) -> Optional[Issue]:
    """The agent's issue a finding belongs to: the one with its exact cause slug, else the most alike restated one on
    the same metric (open, released, closed, with a person or resolved alike), else None. `issues` in id order."""
    exact = next((i for i in issues if i.cause == cause), None)
    if exact is not None:
        return exact
    best, score = None, SAME_CAUSE
    for i in issues:
        if i.metric_id != metric_id:
            continue
        s = _alike(i, cause, title)
        if s > score:
            best, score = i, s
    return best


def _conversations(issue: Issue) -> int:
    return len({e.get("call_id") for e in evidence_store.entries(issue) if e.get("call_id") is not None})


def fallback_groups(issues: list[Issue]) -> list[tuple[list[int], Optional[str]]]:
    """Without a model: issues with the same cause slug or the same normalised title are one group."""
    parent = {i.id: i.id for i in issues}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    seen: dict[tuple[str, str], int] = {}
    for i in issues:
        for key in (("cause", i.cause or ""), ("title", _norm(i.title))):
            if not key[1]:
                continue
            if key in seen:
                parent[find(i.id)] = find(seen[key])
            else:
                seen[key] = i.id
    groups: dict[int, list[int]] = {}
    for i in issues:
        groups.setdefault(find(i.id), []).append(i.id)
    return [(ids, None) for ids in groups.values() if len(ids) > 1]


async def _model_groups(issues: Sequence[Issue | SimpleNamespace], llm: LLMConfig) -> list[tuple[list[int], Optional[str]]]:
    lines = []
    for i in issues:
        note = next((str(e.get("note") or e.get("quote") or "") for e in evidence_store.entries(i) if e.get("note") or e.get("quote")), "")
        lines.append(f"- id {i.id}: {i.title} | cause: {i.cause} | metric: {i.metric_name} | evidence: {' '.join(note.split())[:200]}")
    out = await chat_json(llm, [{"role": "system", "content": GROUP_SYSTEM}, {"role": "user", "content": "Open issues:\n" + "\n".join(lines)}], name="loop: group issues", data_class="masked")
    known = {i.id for i in issues}
    used: set[int] = set()
    groups = []
    for g in (out or {}).get("groups") or []:
        if not isinstance(g, dict):
            continue
        ids = []
        for raw in g.get("ids") or []:
            try:
                n = int(raw)
            except (TypeError, ValueError):
                continue
            if n in known and n not in used:  # unknown ids are dropped; an id used twice keeps its first group
                ids.append(n)
                used.add(n)
        title = " ".join(str(g.get("title") or "").split())[:180] or None
        if len(ids) > 1:
            groups.append((ids, title))
    return groups


def _merge_evidence(group: list[Issue]) -> list[IssueEvidence]:
    """The union of the group's evidence, one entry per conversation, newest last, capped."""
    by_call: dict = {}
    order: list = []
    for issue in group:
        for e in evidence_store.entries(issue):
            entry = {**e, "metrics": list(e.get("metrics") or ([issue.metric_name] if issue.metric_name else []))}
            key = e.get("call_id")
            if key is None:
                order.append(entry)
                continue
            if key in by_call:
                kept = by_call[key]
                kept["metrics"] = kept["metrics"] + [m for m in entry["metrics"] if m not in kept["metrics"]]
            else:
                by_call[key] = entry
                order.append(entry)
    order.sort(key=lambda e: (e.get("call_id") is None, e.get("call_id") or 0))
    return order[-EVIDENCE_CAP:]


def _same_metric(groups: list[tuple[list[int], Optional[str]]], by_id: dict[int, Issue]) -> list[tuple[list[int], Optional[str]]]:
    """Each group split by metric (both None is one metric): issues on different metrics are never one issue, whatever
    the model or the matching said. A fix judged on one metric was never judged on the other (production QA, 17 Dec)."""
    out = []
    for ids, title in groups:
        parts: dict = {}
        for i in ids:
            if i in by_id:
                parts.setdefault(by_id[i].metric_id, []).append(i)
        out += [(part, title) for part in parts.values() if len(part) > 1]
    return out


def _remap_drafts(db: Session, agent: Agent, mapping: dict[int, int]) -> None:
    """Drafts that cite a merged-away issue cite its survivor instead, and must be replayed again."""
    drafts = db.scalars(select(AgentVersion).where(AgentVersion.agent_id == agent.id, AgentVersion.status == VersionStatus.DRAFT)).all()
    for v in drafts:
        test = v.test or {}
        cites = (
            any(i in mapping for i in v.issue_ids or [])
            or any(h.get("issue_id") in mapping for h in v.hunks or [])
            or any(r.get("issue_id") in mapping for r in test.get("rows") or [])
        )
        if not cites:
            continue
        ids: list[int] = []
        for i in v.issue_ids or []:
            n = mapping.get(i, i)
            if n not in ids:
                ids.append(n)
        v.issue_ids = ids  # JSON columns: reassign, never mutate in place
        from .loop_stages import refresh_note  # late: loop_stages imports this module

        refresh_note(v)
        v.hunks = [{**h, "issue_id": mapping.get(h.get("issue_id"), h.get("issue_id"))} for h in v.hunks or []]
        # the frozen conversation set stays; the scorecard and any UAT run are void
        v.test = {k: test[k] for k in ("call_ids", "control_ids", "locked_ids") if k in test}


async def consolidate(db: Session, agent: Agent, llm: Optional[LLMConfig], merged: Optional[dict[int, int]] = None) -> int:
    """Merge open issues of this agent that share a root cause. Returns how many issues were merged away; `merged`,
    when given, is filled with {merged-away issue id: the issue it went into}."""
    issues = list(db.scalars(select(Issue).where(Issue.agent_id == agent.id, Issue.status == IssueStatus.OPEN).order_by(Issue.id)).all())
    if len(issues) < 2:
        return 0
    groups = None
    if llm is not None and llm.provider != "mock":
        # what this session wrote is committed first: no row stays locked, and no transaction stays open, while the
        # model is asked (a request waiting on one of these rows would otherwise wait for the model too)
        snapshot = [SimpleNamespace(id=i.id, title=i.title, cause=i.cause, metric_name=i.metric_name, evidence=evidence_store.entries(i)) for i in issues]
        db.commit()  # the connection goes back to the pool: nothing is read while the model is asked
        try:
            groups = await _model_groups(snapshot, llm)
        except Exception:  # noqa: BLE001 - a failed call falls back to plain matching
            groups = None
        # read again: an issue may have been closed or merged, or a conversation it cites deleted, while the model was asked
        issues = list(db.scalars(select(Issue).where(Issue.agent_id == agent.id, Issue.status == IssueStatus.OPEN).order_by(Issue.id)
                                 .with_for_update(key_share=True).execution_options(populate_existing=True)).all())
    if groups is None:
        groups = fallback_groups(issues)

    by_id = {i.id: i for i in issues}
    groups = _same_metric(groups, by_id)
    taken = {(i.agent_id, i.cause, i.metric_name) for i in db.scalars(select(Issue).where(Issue.agent_id == agent.id)).all()}
    mapping: dict[int, int] = {}
    renames: list[tuple[Issue, Optional[int], str]] = []
    for ids, title in groups:
        group = [by_id[i] for i in ids if i in by_id]
        if len(group) < 2:
            continue
        survivor = sorted(group, key=lambda i: (-_conversations(i), i.id))[0]
        gone = [i for i in group if i.id != survivor.id]
        survivor.evidence = _merge_evidence([survivor, *gone])
        survivor.root_cause = root_cause.merged(survivor, gone)
        if title:
            survivor.title = title[:180]
        # the metric most of the group failed, unless that collides with another issue of the same cause
        votes = Counter(i.metric_name for i in group)
        best = max(votes.values())
        if votes[survivor.metric_name] < best:
            name = next(i.metric_name for i in group if votes[i.metric_name] == best)
            donor = next(i for i in group if i.metric_name == name)
            gone_keys = {(i.agent_id, i.cause, i.metric_name) for i in gone}
            key = (survivor.agent_id, survivor.cause, name)
            if key not in taken or key in gone_keys:
                taken.discard((survivor.agent_id, survivor.cause, survivor.metric_name))
                taken.add(key)
                renames.append((survivor, donor.metric_id, name))
        survivor.reopened = max((i.reopened or 0) for i in group)
        for i in gone:
            mapping[i.id] = survivor.id
            taken.discard((i.agent_id, i.cause, i.metric_name))
    if not mapping:
        return 0
    if merged is not None:
        merged.update(mapping)
    _remap_drafts(db, agent, mapping)
    # no extra reset for the survivor: merges are same-metric only, and evidence the merge brings in that a draft's replay
    # didn't cover already holds that draft back (loop_stages.unreplayed). A restatement that adds nothing new keeps its
    # green replay and its UAT, so nobody pays for a replay that would give the same answer.
    # their tickets now stand for the survivor. Only `issue_id` moves: the fingerprint, which is unique, stays as filed
    for gone_id, survivor_id in mapping.items():
        db.execute(update(TrackerLink).where(TrackerLink.project_id == agent.project_id, TrackerLink.issue_id == gone_id)
                   .values(issue_id=survivor_id))
    gone_rows = [by_id[i] for i in mapping]
    for issue in gone_rows:
        db.delete(issue)
    # the survivor may take a metric a deleted row held under the same cause: delete first, then rename
    db.flush()
    for survivor, metric_id, name in renames:
        survivor.metric_id, survivor.metric_name = metric_id, name
    db.flush()
    return len(mapping)
