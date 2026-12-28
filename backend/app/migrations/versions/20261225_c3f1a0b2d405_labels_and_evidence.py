# Copyright (c) 2026 hyprel.ai. Licensed under the MIT License.
"""copy the labels into human_labels and the evidence of issues into issue_conversations

Rows only: no table or column changes, and `feedback` and `issues.evidence` are only read. A label's row becomes the active
label and keeps its id; each entry of its history becomes an archived one. Evidence becomes one row per conversation: the
first entry wins and later ones add their metrics.

Locks: FOR KEY SHARE on the metrics, issues and conversations the new rows point to, which the foreign keys would take
anyway. Reading, scoring and labelling go on; only deleting one of those rows waits until this commits.

Revision ID: c3f1a0b2d405
Revises: c3f1a0b2d402
Create Date: 2026-12-25 17:00:00.000000
"""
import json
import logging
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any

from alembic import op
from sqlalchemy import Connection, Row, text

revision = "c3f1a0b2d405"
down_revision = "c3f1a0b2d402"

SAFE_WITH_PREVIOUS_RELEASE = "only adds rows to two tables the previous release neither reads nor writes"

log = logging.getLogger("app.migrate")
PAGE = 1000
# New labels are also written to `feedback` under their own id, so the pages that still read it can remove them. The ids of
# human_labels start this far above those of `feedback`: a row the previous release adds there never takes one of them.
ID_GAP = 1_000_000

LABELS = text("""
    SELECT f.id, f.project_id, f.metric_id, f.call_log_id, f.agrees, f.judged_value::text AS judged, f.expected_value::text AS expected,
           f.comment, f.reviewer, f.reviewer_email, f.history::text AS history, f.created_at, f.updated_at, m.version AS metric_version,
           (SELECT s.metric_version FROM scores s WHERE s.call_log_id = f.call_log_id AND s.metric_id = f.metric_id
            ORDER BY s.id + 0 DESC LIMIT 1) AS scored_version  -- + 0: by the index on the conversation, not backwards through all results
    FROM feedback f JOIN metrics m ON m.id = f.metric_id
    WHERE f.id < :before ORDER BY f.id DESC LIMIT :page FOR KEY SHARE OF m""")
ISSUES = text("SELECT id, project_id, created_at, evidence::text AS evidence FROM issues WHERE id > :after ORDER BY id LIMIT :page FOR KEY SHARE")
CONVERSATIONS = text("SELECT id, project_id FROM call_logs WHERE id = ANY(:ids) ORDER BY id FOR KEY SHARE")

_COLUMNS = ("project_id, conversation_id, metric_id, metric_version, reviewer_key, reviewer, reviewer_email, agrees, judged_value, "
            "expected_value, comment, created_at, archived_at, archived_reason")
_VALUES = (":project_id, :conversation_id, :metric_id, :metric_version, :reviewer_key, :reviewer, :reviewer_email, :agrees, "
           "CAST(:judged AS json), CAST(:expected AS json), :comment, :created_at, :archived_at, :archived_reason")
ADD_LABEL = text(f"INSERT INTO human_labels (id, {_COLUMNS}) OVERRIDING SYSTEM VALUE VALUES (:id, {_VALUES})")
ADD_REPLACED = text(f"INSERT INTO human_labels ({_COLUMNS}) VALUES ({_VALUES})")
ADD_EVIDENCE = text("""INSERT INTO issue_conversations (issue_id, conversation_id, quote, span, note, metrics, added_at)
    VALUES (:issue_id, :conversation_id, :quote, :span, :note, CAST(:metrics AS json), :added_at)""")


def upgrade() -> None:
    _labels(op.get_bind())
    _evidence(op.get_bind())


def _text(value: Any, length: int | None = None) -> str:
    """What a text column can hold: JSON can carry a NUL or half a surrogate pair, Postgres text cannot."""
    clean = str(value if value is not None else "").replace("\x00", "").encode("utf-8", "replace").decode()
    return clean[:length]


def _list(raw: str | None) -> list[Any]:
    value = json.loads(raw) if raw else None
    return value if isinstance(value, list) else []


def _time(value: Any, otherwise: datetime) -> datetime:
    try:
        at = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return otherwise
    return at if at.tzinfo else at.replace(tzinfo=timezone.utc)


def _number(value: Any) -> int | None:
    """A conversation id, which old evidence may hold as text; None when it cannot be one."""
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        return None
    try:
        number = int(value)
    except ValueError:
        return None
    return number if 0 < number < 2**31 else None


def _existing(conn: Connection, ids: set[int]) -> dict[int, int]:
    """The project of each of these conversations that still exists."""
    return {r.id: r.project_id for r in conn.execute(CONVERSATIONS, {"ids": sorted(ids)})} if ids else {}


def _who(reviewer: Any, email: Any) -> dict[str, Any]:
    name, address = _text(reviewer, 320), _text(email, 320).strip()
    return {"reviewer": name, "reviewer_email": address or None, "reviewer_key": address.lower() or name.strip() or "unknown"}


def _labels(conn: Connection) -> None:
    newest = conn.scalar(text("SELECT COALESCE(max(id), 0) FROM feedback"))
    conn.execute(text("SELECT setval(pg_get_serial_sequence('human_labels', 'id'), :last)"), {"last": newest + ID_GAP})
    done: Counter[str] = Counter()
    seen: set[tuple[Any, ...]] = set()
    before = newest + 1
    while rows := conn.execute(LABELS, {"before": before, "page": PAGE}).all():
        before = rows[-1].id
        projects = _existing(conn, {r.call_log_id for r in rows if r.call_log_id})
        labels: list[dict[str, Any]] = []
        replaced: list[dict[str, Any]] = []
        for r in rows:
            gone = projects.get(r.call_log_id) != r.project_id
            row = {"project_id": r.project_id, "conversation_id": None if gone else r.call_log_id, "metric_id": r.metric_id,
                   "metric_version": r.scored_version or r.metric_version or 1}
            given_at = r.updated_at or r.created_at
            earlier: list[dict[str, Any]] = []
            at = r.created_at
            for h in _list(r.history):
                if not isinstance(h, dict) or not isinstance(h.get("agrees"), bool):
                    done["unreadable"] += 1
                    continue
                at = _time(h.get("at"), at)
                earlier.append({**row, **_who(h.get("reviewer"), h.get("reviewer_email")), "agrees": h["agrees"], "judged": json.dumps(h.get("judged_value")),
                                "expected": json.dumps(h.get("expected_value")), "comment": _text(h.get("comment")), "created_at": at, "archived_reason": "replaced"})
            # each one was replaced when the next was given: services/labels.py reads the history back from these times
            for old, following in zip(earlier, [*(e["created_at"] for e in earlier[1:]), given_at]):
                old["archived_at"] = following
            label = {**row, **_who(r.reviewer, r.reviewer_email), "id": r.id, "agrees": r.agrees, "judged": r.judged, "expected": r.expected,
                     "comment": r.comment or "", "created_at": given_at, "archived_at": None, "archived_reason": None}
            key = (r.call_log_id, r.metric_id, row["metric_version"], label["reviewer_key"])
            if gone:  # as deleting it now does: the verdict and the reviewer stay, the words go
                label |= {"archived_at": given_at, "archived_reason": "conversation_deleted"}
                for one in (label, *earlier):
                    one |= {"judged": None, "expected": None, "comment": ""}
                done["gone"] += 1
            elif key in seen:  # newest first, so the active one is already in
                label |= {"archived_at": given_at, "archived_reason": "replaced"}
            else:
                seen.add(key)
                done["active"] += 1
            labels.append(label)
            replaced += earlier
        conn.execute(ADD_LABEL, labels)
        if replaced:
            conn.execute(ADD_REPLACED, replaced)
        done["history"] += len(replaced)
    log.info("labels copied: %s active, %s from their history, %s whose conversation is gone (kept without text); %s unreadable history entries skipped",
             done["active"], done["history"], done["gone"], done["unreadable"])


def _evidence(conn: Connection) -> None:
    done: Counter[str] = Counter()
    after = 0
    while issues := conn.execute(ISSUES, {"after": after, "page": PAGE}).all():
        after = issues[-1].id
        cited = {i.id: _by_conversation(i, done) for i in issues}
        projects = _existing(conn, {c for found in cited.values() for c in found})
        rows: list[dict[str, Any]] = []
        for i in issues:
            for conversation_id, entry in cited[i.id].items():
                if projects.get(conversation_id) != i.project_id:
                    done["gone"] += 1
                    continue
                rows.append({**entry, "issue_id": i.id, "conversation_id": conversation_id, "metrics": json.dumps(entry["metrics"])})
        if rows:
            conn.execute(ADD_EVIDENCE, rows)
        done["copied"] += len(rows)
    log.info("evidence copied: %s conversations of issues; %s skipped because the conversation is gone, %s because the entry is unreadable",
             done["copied"], done["gone"], done["unreadable"])


def _by_conversation(issue: Row[Any], done: Counter[str]) -> dict[int, dict[str, Any]]:
    found: dict[int, dict[str, Any]] = {}
    for n, e in enumerate(_list(issue.evidence)):
        conversation_id = _number(e.get("call_id")) if isinstance(e, dict) else None
        if conversation_id is None:
            done["unreadable"] += 1
            continue
        metrics = e.get("metrics")
        names = [_text(m) for m in (metrics if isinstance(metrics, list) else [metrics]) if m]
        if conversation_id not in found:
            # the list is oldest first and has no times: a microsecond apart keeps that order
            found[conversation_id] = {"quote": _text(e.get("quote")), "span": _text(e.get("span"), 200), "note": _text(e.get("note") or e.get("explanation")),
                                      "metrics": [], "added_at": _time(e.get("added_at"), issue.created_at + timedelta(microseconds=n))}
        known = found[conversation_id]["metrics"]
        known += [m for m in dict.fromkeys(names) if m not in known]
    return found
