"""Synthetic checks for ``maintenance.candidate_flow`` and its maintenance CLI command."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest
from scope_recall.maintenance import cli as maintenance_cli
from scope_recall.maintenance.candidate_flow import (
    rule_decided_after_queue,
    summarize,
)

NOW = datetime(2026, 12, 3, 0, 10, tzinfo=UTC)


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
            ("e", "2026-11-01T00:00:00.000Z", None, None, "value_not_in_evidence"),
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


def test_non_positive_window_hours_is_rejected() -> None:
    with pytest.raises(ValueError, match="window_hours"):
        summarize(_store(), now=NOW, window_hours=0)


def test_cli_candidate_flow_opens_database_read_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    store_dir = tmp_path / "TEST-store"
    store_dir.mkdir()
    db_path = store_dir / "memory.sqlite3"
    disk = sqlite3.connect(db_path)
    try:
        disk.execute(
            "CREATE TABLE candidate_evaluations("
            "candidate_ref TEXT, created_at TEXT, work_id INTEGER, model_attempted_at TEXT, reason TEXT)"
        )
        disk.execute("CREATE TABLE work_items(work_id INTEGER, work_type TEXT, state TEXT, available_at TEXT)")
        disk.execute(
            "INSERT INTO work_items VALUES (?,?,?,?)",
            (1, "evaluate_candidate", "pending", "2026-12-02T23:55:00.000Z"),
        )
        disk.commit()
    finally:
        disk.close()

    from scope_recall.maintenance import doctor

    monkeypatch.setattr(doctor, "load_binding", lambda _host, _root: (None, store_dir))
    code = maintenance_cli.main(["candidate-flow", "--host", "dsh", "--instance-root", str(store_dir), "--hours", "24"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["window_hours"] == 24
    assert payload["queue"]["pending_by_type"] == {"evaluate_candidate": 1}

    # Unbound roots and out-of-range --hours return structured exit-2 JSON instead of tracebacks.
    bad_code = maintenance_cli.main(
        ["candidate-flow", "--host", "dsh", "--instance-root", str(store_dir), "--hours", "999999999"]
    )
    assert bad_code == 2
    assert json.loads(capsys.readouterr().out)["status"] == "error"
