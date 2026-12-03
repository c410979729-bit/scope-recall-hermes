"""How much candidate evaluation never needs a model call, and how old the queue is.

Two numbers an operator cannot get from the status file today:

* how many candidate evaluations were **answered by a local rule before a work
  item was created** (``candidate_intake._schedule`` -> ``_record_unanswerable``),
  against how many were queued for a model;
* how long the ``evaluate_candidate`` rows that are still pending have waited.

Nothing here writes: the connection is opened read-only and every function takes
a plain ``sqlite3.Connection``.  ``summarize`` is the whole answer; ``main`` is a
thin CLI so the numbers can be read without a running worker.

Why this is not part of ``status``: a pass must stay cheap (see the comment on
``_apply_queue_status`` in ``runtime/worker_entry.py`` -- admission counts and
queue age are deliberately left to the doctor).  This module is the doctor-side
read: one bounded window scan plus one walk over the pending page.

Run it against a copied store (``cp`` the sqlite file first) or read-only; the
module opens the database with ``mode=ro``.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

#: The two reasons ``core/evidence_question.py`` decides with a pure function and
#: no model call.  A row carrying either and a ``work_id`` was decided *after*
#: the queue -- the disagreeing pair this module exists to count.
RULE_REASONS = ("value_not_in_evidence", "repeat_without_restatement")

#: Pending ages that matter to an operator: a page is claimed within a pass, so
#: anything past an hour is a backlog symptom, not a transient.
BUCKETS: tuple[tuple[str, timedelta], ...] = (
    ("lt_15m", timedelta(minutes=15)),
    ("lt_1h", timedelta(hours=1)),
    ("lt_1d", timedelta(days=1)),
)
_OVERDUE = "gte_1d"


def _parse(stamp: Any) -> datetime | None:
    """Parse a stored ISO stamp.  The store writes both ``...Z`` and ``...+00:00``."""
    if not isinstance(stamp, str) or not stamp:
        return None
    text = stamp.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def _iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def decision_counts(conn: sqlite3.Connection, *, since: datetime, until: datetime | None = None) -> dict[str, Any]:
    """Evaluations created in the window, split by whether they reached the queue.

    ``decided_before_queue`` is the intake gate doing its job: the row exists, the
    rule answered, no work item was ever made.  ``queued_for_model`` is what the
    pump can actually spend money on.  ``model_attempts`` counts started model
    calls, which is the only column that means "a provider was asked".
    """
    rows = conn.execute(
        "SELECT created_at,work_id,model_attempted_at,reason FROM candidate_evaluations"
    ).fetchall()
    lower = since
    upper = until
    total = 0
    before = 0
    queued = 0
    attempts = 0
    reasons: dict[str, int] = {}
    for created_at, work_id, attempted_at, reason in rows:
        moment = _parse(created_at)
        if moment is None or moment < lower or (upper is not None and moment >= upper):
            continue
        total += 1
        key = str(reason or "unknown")
        reasons[key] = reasons.get(key, 0) + 1
        if work_id is None:
            before += 1
        else:
            queued += 1
        if attempted_at is not None:
            attempts += 1
    return {
        "evaluations": total,
        "decided_before_queue": before,
        "queued_for_model": queued,
        "model_attempts": attempts,
        "ratio_decided_before_queue": (before / total) if total else None,
        "reasons": dict(sorted(reasons.items(), key=lambda pair: -pair[1])),
    }


def rule_decided_after_queue(conn: sqlite3.Connection) -> int:
    """Rows a rule answered *after* a work item existed (all time).  Near zero means
    the intake gate and the dequeue gate agree on the same evidence."""
    marks = ",".join("?" for _ in RULE_REASONS)
    return int(
        conn.execute(
            f"SELECT count(*) FROM candidate_evaluations WHERE work_id IS NOT NULL AND reason IN ({marks})",
            RULE_REASONS,
        ).fetchone()[0]
    )


def queue_report(conn: sqlite3.Connection, *, now: datetime) -> dict[str, Any]:
    """Pending work by type, and how long the pending evaluations have waited."""
    by_type = {
        str(kind): int(count)
        for kind, count in conn.execute(
            "SELECT work_type,count(*) FROM work_items WHERE state='pending' GROUP BY 1 ORDER BY 2 DESC"
        ).fetchall()
    }
    overdue = {name: 0 for name, _ in BUCKETS}
    overdue[_OVERDUE] = 0
    oldest: datetime | None = None
    for (available_at,) in conn.execute(
        "SELECT available_at FROM work_items WHERE state='pending' AND work_type='evaluate_candidate'"
    ).fetchall():
        moment = _parse(available_at)
        if moment is None:
            continue
        if oldest is None or moment < oldest:
            oldest = moment
        waited = now - moment
        for name, limit in BUCKETS:
            if waited < limit:
                overdue[name] += 1
                break
        else:
            overdue[_OVERDUE] += 1
    return {
        "pending_by_type": by_type,
        "evaluate_overdue": overdue,
        "oldest_pending_available_at": _iso(oldest) if oldest is not None else None,
        "oldest_pending_waited_seconds": int((now - oldest).total_seconds()) if oldest is not None else None,
    }


def summarize(conn: sqlite3.Connection, *, now: datetime | None = None, window_hours: int = 24) -> dict[str, Any]:
    """The whole report: decisions in the window, the disagreeing pair, the queue."""
    moment = now or datetime.now(timezone.utc)
    since = moment - timedelta(hours=window_hours)
    return {
        "window_hours": window_hours,
        "as_of": _iso(moment),
        "decisions": decision_counts(conn, since=since, until=moment),
        "rule_decided_after_queue": rule_decided_after_queue(conn),
        "queue": queue_report(conn, now=moment),
    }
