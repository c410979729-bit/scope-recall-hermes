"""Snapshot and atomically migrate one truth store under its writer lease."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import time
import uuid
from collections.abc import Callable
from contextlib import closing, contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..contracts import ContractError
from .backup_primitives import (
    BackupError,
    atomic_json,
    backup_deadline,
    backup_sqlite,
    check_backup_deadline,
    safe_path,
    seal_backup_manifest,
    sha256,
    sqlite_busy,
)
from .file_lock import advisory_file_lock
from .retained_artifacts import extended_path
from .truth_connection import connect_readonly_sqlite

UPGRADE_STATE = "store-upgrade.json"
UPGRADE_LOCK = "store-upgrade.lock"
_UPGRADE_PROGRESS_SECONDS = 1.0


def _io(path: Path) -> Path:
    return extended_path(path) if os.name == "nt" and len(str(path)) >= 240 else path


def upgrade_in_progress(directory: Path) -> bool:
    """Check the coordinator lock without waiting or changing the truth database."""
    lock_path = directory / UPGRADE_LOCK
    if not _io(lock_path).exists():
        return False
    try:
        with advisory_file_lock(lock_path, timeout_seconds=0):
            return False
    except TimeoutError:
        # Initialization also uses this lock for current stores. Only a running
        # migration record makes its contention a schema capability gap.
        try:
            state = json.loads(_io(directory / UPGRADE_STATE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return isinstance(state, dict) and state.get("status") == "running"


def read_upgrade_state(directory: Path) -> dict[str, Any]:
    """Read content-free progress; an abandoned running record means interruption."""
    try:
        value = json.loads(_io(directory / UPGRADE_STATE).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        return {"status": "unreadable", "reason": "upgrade_state_unreadable"}
    if not isinstance(value, dict):
        return {"status": "unreadable", "reason": "upgrade_state_unreadable"}
    if value.get("status") == "running" and not upgrade_in_progress(directory):
        value.update(status="interrupted", reason="process_interrupted")
    return value


def _failure_reason(exc: BaseException) -> str:
    if isinstance(exc, ContractError):
        return exc.field or exc.code
    if isinstance(exc, sqlite3.Error):
        return str(getattr(exc, "sqlite_errorname", None) or type(exc).__name__)
    if isinstance(exc, OSError):
        return f"{type(exc).__name__}:errno={exc.errno}"
    return type(exc).__name__


def _snapshot_markers(path: Path) -> tuple[int, int | None]:
    with closing(connect_readonly_sqlite(path, row_factory=None)) as db:
        header = int(db.execute("PRAGMA user_version").fetchone()[0])
        row = db.execute("SELECT schema_version FROM instance_meta WHERE singleton=1").fetchone()
        return header, int(row[0]) if row else None


def _check_upgrade_disk_space(source_path: Path, snapshot_dir: Path) -> tuple[int, int]:
    """Verify sufficient free bytes exist for the pre-upgrade snapshot plus migration headroom."""
    source_bytes = 0
    for candidate in (source_path, source_path.with_name(source_path.name + "-wal")):
        io_candidate = extended_path(candidate)
        if io_candidate.is_file():
            source_bytes += io_candidate.stat().st_size
    headroom = max(source_bytes // 10, min(64 * 1024 * 1024, max(4 * 1024 * 1024, source_bytes)))
    required_bytes = source_bytes + headroom
    probe_dir = snapshot_dir
    while not extended_path(probe_dir).exists() and probe_dir.parent != probe_dir:
        probe_dir = probe_dir.parent
    free_bytes = shutil.disk_usage(extended_path(probe_dir)).free
    return required_bytes, free_bytes


def _automatic_snapshots(directory: Path, role: str | None = None) -> list[Path]:
    """Select only coordinator-owned outputs, never explicit backup directories."""
    snapshots = []
    for manifest in _io(directory).glob("memory-*.json"):
        parts = manifest.stem.split("-")
        if len(parts) != 3 or not parts[1].isdigit() or len(parts[2]) != 32:
            continue
        try:
            uuid.UUID(hex=parts[2])
            value = json.loads(_io(safe_path(manifest)).read_text(encoding="utf-8"))
        except (OSError, ValueError, BackupError):
            continue
        if (
            isinstance(value, dict)
            and value.get("automatic_upgrade") is True
            and (role is None or value.get("upgrade_role", "rollback") == role)
        ):
            snapshots.append(directory / f"{manifest.stem}.sqlite3")
    return snapshots


def _verified_snapshot(path: Path) -> bool:
    try:
        manifest = json.loads(_io(safe_path(path.with_suffix(".json"))).read_text(encoding="utf-8"))
        return (
            isinstance(manifest, dict)
            and manifest.get("quick_check") == "ok"
            and sha256(_io(safe_path(path))) == manifest.get("backup_sha256")
        )
    except (FileNotFoundError, ValueError):
        return False


def _remove_snapshot(path: Path) -> None:
    """Unlink only the named attempt's outputs after all its SQLite handles close."""
    for candidate in (path, path.with_suffix(".json"), Path(str(path) + "-journal")):
        _io(safe_path(candidate)).unlink(missing_ok=True)


def _rotate_snapshots(directory: Path, role: str, keep: Path) -> None:
    """Rotate within one role; an older rollback never replaces fresh pre-upgrade truth."""
    for path in _automatic_snapshots(directory, role):
        if path != keep:
            _remove_snapshot(path)


def _promote_snapshot(path: Path) -> None:
    """Publish the committed upgrade's rollback role before retiring either older role."""
    manifest = path.with_suffix(".json")
    metadata = json.loads(_io(manifest).read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise BackupError("invalid snapshot manifest")
    atomic_json(manifest, seal_backup_manifest({**metadata, "upgrade_role": "rollback"}))
    _rotate_snapshots(path.parent, "rollback", path)
    _rotate_snapshots(path.parent, "attempt", path)


def recover_upgrade_snapshot(directory: Path, *, current_schema: int | None = None) -> None:
    """Clean an interrupted automatic attempt under exclusive upgrade admission."""
    state = read_upgrade_state(directory)
    if state.get("automatic_snapshot") is not True:
        return
    snapshots = directory / "upgrade-snapshots"
    path = Path(str(state.get("backup", "")))
    if path.parent != snapshots or not path.name.startswith("memory-") or path.suffix != ".sqlite3":
        return
    token = path.stem.rpartition("-")[2]
    if len(token) != 32 or any(c not in "0123456789abcdef" for c in token):
        return
    committed = state.get("status") == "complete" or (
        current_schema is not None and current_schema == state.get("schema_target")
    )
    if committed:
        if path in _automatic_snapshots(snapshots, "attempt") and _verified_snapshot(path):
            _promote_snapshot(path)
        return
    # A completed attempt is the freshest pre-upgrade truth, even if a much
    # older successful upgrade left a rollback snapshot of its own.
    complete = state.get("snapshot_verified") or _verified_snapshot(path)
    if not complete:
        _remove_snapshot(path)
    elif path in _automatic_snapshots(snapshots, "attempt"):
        _rotate_snapshots(snapshots, "attempt", path)


def _lock_budget(conn: sqlite3.Connection, deadline: float | None, *, spill_wait: bool = False) -> None:
    if deadline is not None:
        milliseconds = max(0, int((deadline - time.monotonic()) * 1000))
        conn.execute(f"PRAGMA busy_timeout={min(milliseconds, 50) if spill_wait else milliseconds}")


@contextmanager
def _migration_budget(conn: sqlite3.Connection, deadline: float | None, journal: str):
    """Bound repeated cache-spill waits without changing the connection in a progress callback."""
    refreshing = False

    def before_statement(_statement):
        nonlocal refreshing
        if refreshing:
            return
        refreshing = True
        try:
            _lock_budget(conn, deadline, spill_wait=True)
            if deadline is not None and time.monotonic() >= deadline:
                conn.interrupt()
        finally:
            refreshing = False

    try:
        conn.set_progress_handler(lambda: check_backup_deadline() or 0, 1000)
        if deadline is not None and journal == "delete":
            # A spill can retry a busy reader for each row of executemany.
            # Trace refreshes each statement; the guard excludes its own PRAGMA.
            conn.set_trace_callback(before_statement)
        yield
    finally:
        conn.set_trace_callback(None)
        conn.set_progress_handler(None, 0)


def _blocked_reader(conn: sqlite3.Connection, exc: BaseException, journal: str) -> bool:
    """After rollback, distinguish a still-held rollback-journal read lock from CPU timeout."""
    if journal != "delete" or not isinstance(exc, sqlite3.OperationalError):
        return False
    if sqlite_busy(exc):
        return True
    if getattr(exc, "sqlite_errorcode", None) != sqlite3.SQLITE_INTERRUPT:
        return False
    conn.execute("PRAGMA busy_timeout=0")
    try:
        conn.execute("BEGIN EXCLUSIVE")
        conn.rollback()
    except sqlite3.OperationalError as blocked:
        return sqlite_busy(blocked)
    return False


def _save_state(directory: Path, state: dict[str, Any]) -> None:
    """Diagnostic I/O after commit must not turn a committed migration into failure."""
    with suppress(OSError, BackupError):
        atomic_json(directory / UPGRADE_STATE, state)


def _snapshot_progress_recorder(
    directory: Path,
    state: dict[str, Any],
    started: float,
) -> Callable[[dict[str, Any]], None]:
    """Persist progress on stage changes, true completion, or the rate-limit interval.

    A zero-total busy callback is not completion, so it never forces extra writes.
    """
    last_stage: str | None = None
    last_write = started

    def record(update: dict[str, Any]) -> None:
        nonlocal last_stage, last_write
        stage = str(update.get("stage", ""))
        state["snapshot_progress"] = dict(update)
        now = time.monotonic()
        total = update.get("total")
        complete = isinstance(total, int) and total > 0 and update.get("completed") == total
        if stage != last_stage or complete or now - last_write >= _UPGRADE_PROGRESS_SECONDS:
            _save_state(directory, state)
            last_stage = stage
            last_write = now

    return record


def _verify_snapshot_schema(
    snapshot: Path,
    state: dict[str, Any],
    before: int,
    expected: int,
) -> None:
    """Validate snapshot schema markers and record them before any live write."""
    header, metadata = _snapshot_markers(snapshot)
    state.update(backup_schema=header, backup_recorded_schema=metadata)
    if (header, metadata) != (before, expected):
        raise ContractError("SCHEMA_UNSUPPORTED", "backup_schema_mismatch")


def upgrade_store(
    conn: sqlite3.Connection,
    path: Path,
    *,
    target: int,
    verify: Callable[..., object],
    migrate: Callable[[sqlite3.Connection], None],
    backup_dir: Path | None = None,
    recorded_schema: int | None = None,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Snapshot committed truth, then migrate and commit the caller's live transaction.

    The caller holds the coordinator lock, writer lease and BEGIN IMMEDIATE.
    A separate reader can back up committed pages while that transaction fences
    other writers in both rollback and WAL modes. No live write precedes the
    verified snapshot; rollback restores logical truth after any migration error.
    """
    before = int(conn.execute("PRAGMA user_version").fetchone()[0])
    expected = recorded_schema if recorded_schema is not None else before
    if recorded_schema is None:
        verify(conn, expected_schema=expected)
    with backup_deadline(deadline):
        recover_upgrade_snapshot(path.parent, current_schema=before)
    directory = safe_path(backup_dir or path.parent / "upgrade-snapshots")
    snapshot = directory / f"memory-{before}-{uuid.uuid4().hex}.sqlite3"
    automatic = backup_dir is None
    state: dict[str, Any] = {
        "status": "running",
        "phase": "snapshot",
        "schema_before": before,
        "schema_target": target,
        "backup": str(snapshot),
        "snapshot_verified": False,
        "automatic_snapshot": automatic,
    }
    started = time.monotonic()
    journal = str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()

    try:
        with backup_deadline(deadline):
            required_bytes, free_bytes = _check_upgrade_disk_space(path, directory)
            if free_bytes < required_bytes:
                state.update(required_bytes=required_bytes, free_bytes=free_bytes)
                raise ContractError("STORAGE_UNAVAILABLE", "insufficient_disk_space")
            atomic_json(path.parent / UPGRADE_STATE, state)
            backup_sqlite(
                path,
                snapshot,
                manifest=snapshot.with_suffix(".json"),
                automatic_upgrade=automatic,
                progress=_snapshot_progress_recorder(path.parent, state, started),
            )
            _verify_snapshot_schema(snapshot, state, before, expected)
            state.update(phase="migration", snapshot_verified=True)
            atomic_json(path.parent / UPGRADE_STATE, state)
            with _migration_budget(conn, deadline, journal):
                _lock_budget(conn, deadline)
                conn.execute(f"PRAGMA user_version={int(expected)}")
                verify(conn, expected_schema=expected)
                migrate(conn)
                verify(conn, expected_schema=target)
                check_backup_deadline()
                _lock_budget(conn, deadline)
                conn.commit()
    except BaseException as exc:
        if conn.in_transaction:
            conn.rollback()
        reason = (
            "upgrade_deadline_exceeded"
            if deadline is not None and time.monotonic() >= deadline
            else _failure_reason(exc)
        )
        if state["phase"] == "migration" and _blocked_reader(conn, exc, journal):
            reason = "upgrade_blocked_by_reader"
        state.update(
            status="failed",
            reason=reason,
            failed_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        )
        if automatic:
            with suppress(OSError, BackupError):
                if state["snapshot_verified"]:
                    _rotate_snapshots(directory, "attempt", snapshot)
                else:
                    _remove_snapshot(snapshot)
        _save_state(path.parent, state)
        raise
    state.update(status="complete", phase="complete", schema_after=target, seconds=round(time.monotonic() - started, 1))
    if automatic:
        with suppress(OSError, BackupError, ValueError):
            _promote_snapshot(snapshot)
    _save_state(path.parent, state)
    return state
