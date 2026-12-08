"""Durable CLI subscription accounting in the auxiliary ledger (never USD).

Reservations commit before spawn, including attempts that crash or time out.
Unknown usage retains the reservation. A metering breach fences future calls
until operator review; UTC daily caps reset naturally, not by deleting rows.
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ..core.truth_connection import connect_existing_sqlite, connect_readonly_sqlite
from .model_budget import request_provably_unbilled
from .validation import mapping, only_keys, positive_int

_TABLE = """CREATE TABLE IF NOT EXISTS codex_subscription_requests (
    id INTEGER PRIMARY KEY, day TEXT NOT NULL, model TEXT NOT NULL,
    reserved_input INTEGER NOT NULL, reserved_output INTEGER NOT NULL,
    actual_input INTEGER, actual_output INTEGER, status TEXT NOT NULL,
    meter_breach INTEGER NOT NULL DEFAULT 0, started_ns INTEGER NOT NULL)"""


@dataclass(frozen=True)
class SubscriptionBudgetPolicy:
    """Hard admission limits; token reservations are not provider generation caps."""

    daily_calls: int = 4
    daily_input_tokens: int = 131072
    daily_output_tokens: int = 32768
    reserve_input: int = 32768
    reserve_output: int = 8192
    max_request_bytes: int = 24576

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            positive_int(f"codex_{name}", getattr(self, name))
        if self.reserve_input > self.daily_input_tokens or self.reserve_output > self.daily_output_tokens:
            raise ValueError("codex_reservation_exceeds_daily_cap")

    @classmethod
    def from_mapping(cls, raw):
        if raw is None:
            return cls()
        return cls(
            **only_keys(
                "codex_subscription_budget", mapping("codex_subscription_budget", raw), cls.__dataclass_fields__
            )
        )


def _day() -> str:
    return datetime.now(timezone.utc).date().isoformat()


_UNKNOWN_SUFFIX = "_usage_unknown_reserved"


def _retained_records(db: sqlite3.Connection, day: str, before_ns: int | None = None) -> list[dict]:
    """Settled uncertain subscription calls for one UTC day; in-flight calls are excluded."""
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='codex_subscription_requests'").fetchone():
        return []
    cutoff = " AND started_ns < ?" if before_ns is not None else ""
    values = (day, "*" + _UNKNOWN_SUFFIX) + (() if before_ns is None else (before_ns,))
    keys = ("id", "model", "status", "started_ns", "input_tokens", "output_tokens")
    return [
        dict(zip(keys, row, strict=True))
        for row in db.execute(
            "SELECT id,model,status,started_ns,COALESCE(actual_input,reserved_input),"
            "COALESCE(actual_output,reserved_output) FROM codex_subscription_requests "
            "WHERE day=? AND status GLOB ?" + cutoff + " ORDER BY id",
            values,
        )
    ]


def _retained_totals(records: list[dict]) -> dict:
    """Subscription tokens have no inferred dollar price."""
    return dict(
        requests=len(records),
        input_tokens=sum(row["input_tokens"] for row in records),
        output_tokens=sum(row["output_tokens"] for row in records),
        charge_micro_usd=None,
    )


def _cap_checks(policy: SubscriptionBudgetPolicy, calls: int, inputs: int, outputs: int) -> tuple:
    """Daily admission limits shared by reservation and status reporting."""
    return (
        ("calls", calls, policy.daily_calls, 1),
        ("input_tokens", inputs, policy.daily_input_tokens, policy.reserve_input),
        ("output_tokens", outputs, policy.daily_output_tokens, policy.reserve_output),
    )


class SubscriptionBudgetLedger:
    """Separate call/token table, sharing the configured auxiliary SQLite file."""

    def __init__(self, path: Path, policy: SubscriptionBudgetPolicy):
        if not Path(path).is_absolute():
            raise ValueError("ledger_path_must_be_absolute")
        self.path = Path(path)
        self.policy = policy

    def _connect(self, seconds: float):
        if not self.path.is_file():
            raise ValueError("ledger_not_initialized")
        return connect_existing_sqlite(self.path, timeout=max(0.001, min(seconds, 1.0)))

    def reserve(self, model: str, *, timeout_seconds: float) -> int:
        if timeout_seconds <= 0:
            raise ValueError("ledger_busy_timeout")
        p = self.policy
        with closing(self._connect(timeout_seconds)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            # Schema belongs to this accounting boundary, never the truth DB.
            db.execute(_TABLE)
            if db.execute("SELECT 1 FROM codex_subscription_requests WHERE meter_breach=1 LIMIT 1").fetchone():
                raise ValueError("budget_exhausted_or_meter_breach")
            calls, inputs, outputs = db.execute(
                "SELECT COUNT(*), COALESCE(SUM(COALESCE(actual_input,reserved_input)),0), "
                "COALESCE(SUM(COALESCE(actual_output,reserved_output)),0) "
                "FROM codex_subscription_requests WHERE day=?",
                (_day(),),
            ).fetchone()
            if any(used + need > cap for _, used, cap, need in _cap_checks(p, calls, inputs, outputs)):
                raise ValueError("budget_exhausted_or_meter_breach")
            cursor = db.execute(
                "INSERT INTO codex_subscription_requests(day,model,reserved_input,reserved_output,status,started_ns) "
                "VALUES(?,?,?,?,?,?)",
                (_day(), model, p.reserve_input, p.reserve_output, "reserved_before_spawn", time.time_ns()),
            )
            return int(cursor.lastrowid)

    def finish(self, request_id: int, status: str, usage: tuple[int, int] | None, *, timeout_seconds: float) -> bool:
        """Settle once, retaining unknown usage; return whether usage breached."""
        if request_provably_unbilled(status):
            usage = (0, 0)
        with closing(self._connect(timeout_seconds)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT reserved_input,reserved_output,status FROM codex_subscription_requests WHERE id=?",
                (request_id,),
            ).fetchone()
            if row is None or row[2] != "reserved_before_spawn":
                raise ValueError("reservation_state")
            if usage is None:
                db.execute(
                    "UPDATE codex_subscription_requests SET status=? WHERE id=?",
                    (status + _UNKNOWN_SUFFIX, request_id),
                )
                return False
            if len(usage) != 2 or any(type(v) is not int or v < 0 for v in usage):
                raise ValueError("invalid_meter")
            breach = usage[0] > row[0] or usage[1] > row[1]
            db.execute(
                "UPDATE codex_subscription_requests SET actual_input=?,actual_output=?,status=?,meter_breach=? WHERE id=?",
                (*usage, status, int(breach), request_id),
            )
            return breach

    def release_unknown_reservations(self, *, before_ns: int, apply: bool = False) -> dict:
        """Preview or release old uncertain tokens today, keeping call counts and history."""
        if type(before_ns) is not int or before_ns < 0:
            raise ValueError("invalid_before")
        opener = (
            connect_existing_sqlite(self.path, timeout=5.0)
            if apply
            else connect_readonly_sqlite(self.path, timeout=5.0, row_factory=None)
        )
        with closing(opener) as db, db:
            db.execute("BEGIN IMMEDIATE" if apply else "BEGIN")
            day = _day()
            records = _retained_records(db, day, before_ns)
            if apply:
                db.executemany(
                    "UPDATE codex_subscription_requests SET actual_input=0,actual_output=0,status=? WHERE id=?",
                    (
                        (row["status"][: -len(_UNKNOWN_SUFFIX)] + "_usage_unknown_released_by_operator", row["id"])
                        for row in records
                    ),
                )
        return dict(
            applied=apply,
            period="daily",
            time_zone="UTC",
            day=day,
            before_ns=before_ns,
            records=records,
            totals=_retained_totals(records),
        )

    def status(self) -> dict:
        """Metadata-only read; no ledger creation, no inferred dollar price."""
        result: dict = dict(
            accounting="subscription_unpriced",
            charge_micro_usd=None,
            day=_day(),
            daily_calls=0,
            input_tokens=0,
            output_tokens=0,
            meter_breach=False,
            latest_status=None,
            ledger_exists=self.path.is_file(),
        )
        if not self.path.is_file():
            return result
        with closing(connect_readonly_sqlite(self.path, timeout=1.0, row_factory=None)) as db:
            db.execute("BEGIN")
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='codex_subscription_requests'").fetchone():
                return result
            calls, inputs, outputs = db.execute(
                "SELECT COUNT(*), COALESCE(SUM(COALESCE(actual_input,reserved_input)),0), "
                "COALESCE(SUM(COALESCE(actual_output,reserved_output)),0) FROM codex_subscription_requests WHERE day=?",
                (result["day"],),
            ).fetchone()
            latest = db.execute("SELECT status FROM codex_subscription_requests ORDER BY id DESC LIMIT 1").fetchone()
            breach = db.execute("SELECT 1 FROM codex_subscription_requests WHERE meter_breach=1 LIMIT 1").fetchone()
            retained = _retained_totals(_retained_records(db, result["day"]))
        p = self.policy
        retained["cap_ratios"] = dict(
            calls=retained["requests"] / p.daily_calls,
            input_tokens=retained["input_tokens"] / p.daily_input_tokens,
            output_tokens=retained["output_tokens"] / p.daily_output_tokens,
        )
        blocked = []
        for key, used, cap, need in _cap_checks(p, calls, inputs, outputs):
            if used + need > cap:
                blocked.append(key)
        result.update(
            daily_calls=calls,
            input_tokens=inputs,
            output_tokens=outputs,
            meter_breach=bool(breach),
            latest_status=latest[0] if latest else None,
            retained_unknown=retained,
            blocked_reservations=blocked,
        )
        return result
