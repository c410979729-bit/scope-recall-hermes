"""Synthetic checks for ``maintenance.candidate_flow``.

No real store, no running installation (CONTRIBUTING: "Tests use synthetic data
only").  Drop this file in ``tests/`` -- the tier runner picks it up by module
name.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

from scope_recall.maintenance.candidate_flow import (
    rule_decided_after_queue,
    summarize,
)

NOW = datetime(2026, 12, 3, 0, 10, tzinfo=timezone.utc)


def _store() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE candidate_evaluations("
        "candidate_ref TEXT, created_at TEXT, work_id INTEGER, model_attempted_at TEXT, reason TEXT)"
    )
    conn.execute("CREATE TABLE work_items(work_id INTEGER, work_type TEXT, state TEXT, available_at TEXT)")
    # Both stamp shapes the store writes ("Z" and "+00:00") are in the fixture on purpose.
    conn.executemany(
        "INSERT INTO candidate_evaluations VALUES (?,?,?,?,?)",
        [
            ("a", "2026-12-02T00:10:00.000Z", None, None, "value_not_in_evidence"),
            ("b", "2026-12-02T00:20:00.000+00:00", None, None, "repeat_without_restatement"),
            ("c", "2026-12-02T00:30:00.000Z", 11, None, "new_evidence"),
            ("d", "2026-12-02T00:40:00.000Z", 12, "2026-12-02T00:41:00.000Z", "value_not_in_evidence"),
            ("e", "2026-11-01T00:00:00.000Z", None, None, "value_not_in_evidence"),  # outside the window
        ],
    )
    conn.executemany(
        "INSERT INTO work_items VALUES (?,?,?,?)",
        [
            (11, "evaluate_candidate", "pending", "2026-12-02T23:55:00.000Z"),
            (12, "evaluate_candidate", "pending", "2026-11-30T00:10:00.000Z"),
            (13, "embed", "pending", "2026-12-03T00:00:00.000Z"),
            (14, "evaluate_candidate", "done", "2026-12-01T00:00:00.000Z"),
        ],
    )
    return conn


def test_decisions_split_before_and_after_the_queue() -> None:
    decisions = summarize(_store(), now=NOW, window_hours=24)["decisions"]
    assert decisions["evaluations"] == 4
    assert decisions["decided_before_queue"] == 2
    assert decisions["queued_for_model"] == 2
    assert decisions["model_attempts"] == 1


def test_a_rule_answer_after_the_queue_is_counted_separately() -> None:
    # Row "d" has a work_id and a rule reason: the dequeue gate, not the intake gate.
    assert rule_decided_after_queue(_store()) == 1


def test_queue_overdue_buckets() -> None:
    overdue = summarize(_store(), now=NOW, window_hours=24)["queue"]["evaluate_overdue"]
    assert overdue == {"lt_15m": 0, "lt_1h": 1, "lt_1d": 0, "gte_1d": 1}


def test_pending_types_exclude_leased_and_done() -> None:
    queue = summarize(_store(), now=NOW, window_hours=24)["queue"]
    assert queue["pending_by_type"] == {"evaluate_candidate": 2, "embed": 1}
    assert queue["oldest_pending_available_at"] == "2026-11-30T00:10:00.000Z"


def test_window_excludes_rows_outside_it() -> None:
    decisions = summarize(_store(), now=NOW, window_hours=1)["decisions"]
    assert decisions["evaluations"] == 0
    assert decisions["ratio_decided_before_queue"] is None


if __name__ == "__main__":
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            function()
            print(f"ok  {name}")
