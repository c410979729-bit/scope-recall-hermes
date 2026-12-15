"""Consistent SQLite backup and path/holding primitives.

Provides atomic write, safe path resolution, store-holding context manager,
and verified SQLite online snapshotting.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from pathlib import Path
from typing import IO, Any

from .file_access import preserve_file_access
from .file_lock import advisory_file_lock
from .retained_artifacts import extended_path, is_link_reparse, is_macos_system_symlink
from .truth_connection import connect_readonly_sqlite
from .writer_lease import holding_truth_writer_lease, truth_writer_process_snapshot


class BackupError(RuntimeError):
    pass


_BACKUP_DEADLINE: ContextVar[float | None] = ContextVar("backup_deadline", default=None)
_BACKUP_CANCELLED: ContextVar[Callable[[], bool] | None] = ContextVar("backup_cancelled", default=None)


@contextmanager
def backup_deadline(deadline: float | None, *, cancelled: Callable[[], bool] | None = None) -> Iterator[None]:
    """Bound this backup's chunked I/O without changing other threads or manual snapshots."""
    token = _BACKUP_DEADLINE.set(deadline if deadline is not None else _BACKUP_DEADLINE.get())
    cancellation = _BACKUP_CANCELLED.set(cancelled if cancelled is not None else _BACKUP_CANCELLED.get())
    try:
        check_backup_deadline()
        yield
    finally:
        _BACKUP_DEADLINE.reset(token)
        _BACKUP_CANCELLED.reset(cancellation)


def check_backup_deadline() -> None:
    """Stop between I/O chunks when the worker's pass has no time left."""
    deadline = _BACKUP_DEADLINE.get()
    cancelled = _BACKUP_CANCELLED.get()
    if cancelled is not None and cancelled():
        raise BackupError("backup cancelled")
    if deadline is not None and time.monotonic() >= deadline:
        raise BackupError("backup deadline exceeded")


def copy_stream(source: IO[bytes], target: IO[bytes]) -> None:
    """Copy bounded chunks, respecting the active backup deadline."""
    while True:
        check_backup_deadline()
        chunk = source.read(1024 * 1024)
        if not chunk:
            return
        target.write(chunk)


def stream_digest(stream: IO[bytes], *, progress: Callable[[int], None] | None = None) -> str:
    """Hash bounded chunks under the same deadline as the snapshot."""
    digest = hashlib.sha256()
    read_bytes = 0
    while True:
        check_backup_deadline()
        chunk = stream.read(1024 * 1024)
        if not chunk:
            return digest.hexdigest()
        digest.update(chunk)
        read_bytes += len(chunk)
        if progress is not None:
            progress(read_bytes)


def sqlite_busy(exc: sqlite3.OperationalError) -> bool:
    code = getattr(exc, "sqlite_errorcode", None)
    if isinstance(code, int):
        return code & 0xFF in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
    text = str(exc).casefold()
    return "busy" in text or "locked" in text


@contextmanager
def exclusive_store(data_directory: Path, *, busy: Callable[[str], Exception]) -> Iterator[None]:
    """Hold writer lease, retained lock, and worker lock during execution."""
    try:
        snapshot = truth_writer_process_snapshot(data_directory)
        if snapshot.get("same_process_holder_count", 0) or snapshot.get("connection_pin_count", 0):
            raise busy("truth_writer")
        with (
            holding_truth_writer_lease(data_directory, role="save_config"),
            advisory_file_lock(data_directory / "scope-recall-retained.lock", timeout_seconds=0),
            advisory_file_lock(data_directory / "runtime-worker.lock", timeout_seconds=0),
        ):
            yield
    except TimeoutError as exc:
        raise busy("owned_lock") from exc
    except sqlite3.OperationalError as exc:
        if sqlite_busy(exc):
            raise busy("truth_database") from exc
        raise
    except RuntimeError as exc:
        if "truth_writer_busy" in str(exc):
            raise busy("truth_writer") from exc
        raise


def first_link(path: Path) -> Path | None:
    """The path itself or nearest ancestor that is a symlink or link/junction reparse point."""
    for part in (path, *path.parents):
        try:
            info = extended_path(part).lstat()
        except FileNotFoundError:
            continue
        if is_link_reparse(info) and not (part != path and is_macos_system_symlink(part)):
            return part
    return None


def safe_path(value: str | Path, *, must_exist: bool = False, error_type: type[Exception] = BackupError) -> Path:
    """Check the original path chain before resolution can erase a link."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    if first_link(path) is not None:
        raise error_type("symlink or reparse paths are not allowed")
    try:
        return path.resolve(strict=must_exist)
    except OSError:
        if os.name == "nt" and len(os.fspath(path)) >= 240:
            if must_exist:
                extended_path(path).lstat()
            return Path(os.path.normpath(os.path.abspath(os.fspath(path))))
        raise


def create_output(path: Path, *, error_type=BackupError) -> None:
    extended_path(path.parent).mkdir(parents=True, exist_ok=True)
    safe_path(path, error_type=error_type)
    target = extended_path(path) if (os.name == "nt" and len(os.fspath(path)) >= 240) else path
    try:
        descriptor = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise error_type("refusing to overwrite existing output") from exc
    os.close(descriptor)


def sha256(path: Path, *, progress: Callable[[int, int], None] | None = None) -> str:
    io_path = extended_path(path)
    if progress is None:
        with io_path.open("rb") as stream:
            return stream_digest(stream)
    total_bytes = io_path.stat().st_size
    with io_path.open("rb") as stream:
        return stream_digest(stream, progress=lambda done: progress(done, total_bytes))


def replace_file_with_retry(source: Path, target: Path, *, attempts: int = 40, delay: float = 0.025) -> None:
    """Replace ``target`` with ``source``, retrying transient Windows sharing violations."""
    io_source = extended_path(source)
    io_target = extended_path(target)
    for attempt in range(max(1, attempts)):
        try:
            os.replace(io_source, io_target)
            return
        except PermissionError:
            if os.name != "nt" or attempt + 1 >= attempts:
                raise
            time.sleep(delay)


def atomic_write(
    path: Path, content: str | bytes, *, mode: int | None = None, access_source: Path | None = None
) -> None:
    """Flush a complete checkpoint before atomically publishing it beside its target."""
    extended_path(path.parent).mkdir(parents=True, exist_ok=True)
    # Keep temporary names short and collision-safe so deep Windows directories never exceed MAX_PATH.
    temporary = path.with_name(f".sr.{secrets.token_hex(6)}.tmp")
    io_temp = extended_path(temporary)
    owned = None
    try:
        with io_temp.open("xb") as stream:
            owned = os.fstat(stream.fileno())
            if mode is not None and os.name != "nt":
                # Restrict the empty temporary before any sensitive bytes enter it.
                os.fchmod(stream.fileno(), mode)
            if access_source is not None:
                preserve_file_access(access_source, temporary)
            # Installation receipts rely on the platform's text newline convention.
            stream.write(content if isinstance(content, bytes) else content.replace("\n", os.linesep).encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        if not os.path.samestat(owned, io_temp.lstat()):
            raise BackupError("checkpoint temporary file identity changed")
        replace_file_with_retry(temporary, path)
        if os.name != "nt":
            descriptor = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    finally:
        if owned is not None:
            with suppress(FileNotFoundError):
                if os.path.samestat(owned, io_temp.lstat()):
                    io_temp.unlink()


def atomic_json(path: Path, value: object, *, sort_keys: bool = False) -> None:
    atomic_write(path, json.dumps(value, ensure_ascii=False, sort_keys=sort_keys, indent=2) + "\n")


def _canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def seal_backup_manifest(value: dict[str, Any]) -> dict[str, Any]:
    """Seal backup metadata, including a changed retention role, with one digest format."""
    structural = {key: item for key, item in value.items() if key != "manifest_sha256"}
    return {**structural, "manifest_sha256": hashlib.sha256(_canonical(structural)).hexdigest()}


class _ClosedWalChangedError(sqlite3.OperationalError):
    """Raised when a writer opens a previously closed WAL file during an immutable read."""


def _sqlite_sidecars_present(path: Path) -> bool:
    return any(
        os.path.lexists(extended_path(path.with_name(path.name + suffix))) for suffix in ("-wal", "-shm", "-journal")
    )


def _sqlite_header_stamp(path: Path) -> tuple[int, int, int, int, int, bytes]:
    io_path = extended_path(path)
    info = io_path.stat()
    with io_path.open("rb") as stream:
        header = stream.read(100)
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, header)


@contextmanager
def readonly_sqlite(
    path: Path, *, timeout: float = 5.0, immutable_when_closed: bool = True, allow_attach_scratch: bool = False
) -> Iterator[sqlite3.Connection]:
    """Read SQLite without creating empty WAL/SHM sidecars on a cleanly closed WAL file."""
    stamp: tuple[int, int, int, int, int, bytes] | None = None
    if immutable_when_closed and not _sqlite_sidecars_present(path):
        candidate = _sqlite_header_stamp(path)
        header = candidate[5]
        if len(header) >= 20 and header[:16] == b"SQLite format 3\x00" and header[18:20] == b"\x02\x02":
            stamp = candidate
    conn = connect_readonly_sqlite(
        path,
        timeout=timeout,
        immutable=stamp is not None,
        query_only=not allow_attach_scratch,
        allow_attach_scratch=allow_attach_scratch,
        row_factory=None,
    )
    try:
        yield conn
    finally:
        conn.close()
    if stamp is not None and (_sqlite_sidecars_present(path) or _sqlite_header_stamp(path) != stamp):
        raise _ClosedWalChangedError("SQLite database changed while reading closed WAL snapshot")


def _stage_progress_reporter(
    progress: Callable[[dict[str, Any]], None] | None,
) -> Callable[..., None]:
    """Build one content-free stage reporter shared by copy, quick check and digest."""

    def report(stage: str, completed: int | None = None, total: int | None = None) -> None:
        if progress is None:
            return
        update: dict[str, Any] = {"stage": stage}
        if completed is not None and total is not None:
            update.update(completed=int(completed), total=int(total))
        progress(update)

    return report


def _pin_read_view(conn: sqlite3.Connection) -> None:
    """Hold one committed source snapshot across all online WAL backup steps.

    Without an explicit read transaction SQLite releases the source snapshot
    after every step, so a concurrent commit makes the next step restart at
    page one. Rollback-journal backups keep their existing per-step locking so
    writers are not held for the whole copy. Ending the WAL read transaction
    right after the copy releases checkpoint and writer resources before
    integrity checking and hashing.
    """
    mode = conn.execute("PRAGMA journal_mode").fetchone()
    if mode is None or str(mode[0]).lower() != "wal":
        return
    conn.execute("BEGIN")
    conn.execute("SELECT count(*) FROM sqlite_master").fetchone()


def _copy_verified_sqlite(
    source_path: Path,
    destination_path: Path,
    *,
    automatic_upgrade: bool,
    immutable_when_closed: bool,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    writer: sqlite3.Connection | None = None
    try:
        with readonly_sqlite(source_path, immutable_when_closed=immutable_when_closed) as reader:
            writer = sqlite3.connect(extended_path(destination_path))
            _pin_read_view(reader)
            report = _stage_progress_reporter(progress)

            def copy_progress(_status: int, remaining: int, total: int) -> None:
                check_backup_deadline()
                total_pages = int(total)
                report("copy", max(0, total_pages - int(remaining)), total_pages)

            try:
                reader.backup(writer, pages=256, progress=copy_progress)
            finally:
                if reader.in_transaction:
                    reader.rollback()
            writer.commit()
        writer.execute("PRAGMA journal_mode=DELETE")
        report("quick_check")

        def quick_progress() -> int:
            check_backup_deadline()
            report("quick_check")
            return 0

        writer.set_progress_handler(quick_progress, 1000)
        try:
            quick = str(writer.execute("PRAGMA quick_check").fetchone()[0])
        except sqlite3.Error:
            check_backup_deadline()
            raise
        finally:
            writer.set_progress_handler(None, 0)
        check_backup_deadline()
        if quick.lower() != "ok":
            raise BackupError(f"backup quick_check failed: {quick}")
        dest_io = (
            extended_path(destination_path)
            if os.name == "nt" and len(str(destination_path)) >= 240
            else destination_path
        )
        size_bytes = dest_io.stat().st_size
        backup_digest = sha256(
            dest_io,
            progress=None if progress is None else lambda done, total: report("hash", done, total),
        )
        structural: dict[str, Any] = {
            "format": "scope-recall-p15-sqlite-backup/1",
            "backup_sha256": backup_digest,
            "size_bytes": size_bytes,
            "user_version": int(writer.execute("PRAGMA user_version").fetchone()[0]),
            "application_id": int(writer.execute("PRAGMA application_id").fetchone()[0]),
            "quick_check": quick,
        }
        if automatic_upgrade:
            structural["automatic_upgrade"] = True
            structural["upgrade_role"] = "attempt"
        return structural
    finally:
        if writer is not None:
            writer.close()


def backup_sqlite(
    source: str | Path,
    destination: str | Path,
    *,
    manifest: str | Path | None = None,
    automatic_upgrade: bool = False,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Create a consistent, verified backup into a new isolated path.

    ``progress`` receives bounded, content-free stage updates while the
    snapshot copy, quick check and digest run.
    """
    source_path = safe_path(source, must_exist=True)
    destination_path = safe_path(destination)
    source_io = extended_path(source_path) if os.name == "nt" and len(str(source_path)) >= 240 else source_path
    dest_io = (
        extended_path(destination_path) if os.name == "nt" and len(str(destination_path)) >= 240 else destination_path
    )
    if source_path == destination_path or source_io.is_symlink() or not source_io.is_file():
        raise BackupError("invalid source database")
    if dest_io.exists() or dest_io.is_symlink():
        raise BackupError("refusing to overwrite existing backup")
    manifest_path = safe_path(manifest) if manifest is not None else None
    manifest_io = (
        extended_path(manifest_path)
        if manifest_path is not None and os.name == "nt" and len(str(manifest_path)) >= 240
        else manifest_path
    )
    if manifest_path is not None and (
        manifest_path in {source_path, destination_path} or (manifest_io is not None and manifest_io.exists())
    ):
        raise BackupError("refusing to overwrite existing backup manifest")
    create_output(destination_path)
    try:
        structural = _copy_verified_sqlite(
            source_path,
            destination_path,
            automatic_upgrade=automatic_upgrade,
            immutable_when_closed=True,
            progress=progress,
        )
    except _ClosedWalChangedError:
        structural = _copy_verified_sqlite(
            source_path,
            destination_path,
            automatic_upgrade=automatic_upgrade,
            immutable_when_closed=False,
            progress=progress,
        )
    structural = seal_backup_manifest(structural)
    if manifest_path is not None and manifest_io is not None:
        manifest_io.parent.mkdir(parents=True, exist_ok=True)
        safe_path(manifest_path)
        with manifest_io.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(structural, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    return {"backup_path": str(destination_path), **structural}


__all__ = [
    "BackupError",
    "atomic_json",
    "atomic_write",
    "backup_sqlite",
    "create_output",
    "exclusive_store",
    "first_link",
    "readonly_sqlite",
    "safe_path",
    "sha256",
    "sqlite_busy",
]
