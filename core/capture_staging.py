"""Disk-backed handoff when SQLite cannot acquire its inbox writer.

Only Core-prepared, fenced envelopes are written here. Entries stay outside
retrieval and become ordinary inbox rows after reauthorization.
"""

from __future__ import annotations

import hashlib
import json
from itertools import islice
from pathlib import Path

from .backup_primitives import atomic_write, safe_path
from .file_lock import advisory_file_lock
from .retained_artifacts import extended_path

_DIR = "capture-staging"
STAGING_DIRECTORY = _DIR
MAX_BYTES = 2 * 1024 * 1024
_MAX_ITEMS = 256
_MAX_TOTAL_BYTES = 64 * 1024 * 1024


def _canonical(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _prefix(scope_id, project_id, branch_id):
    return hashlib.sha256(_canonical([scope_id, project_id, branch_id]).encode()).hexdigest()


def keep(storedir: Path, database: Path, scope_id: str, token: str, body: dict) -> bool:
    """Publish the first fenced copy under a stable identity, within a per-store bound."""
    directory = extended_path(safe_path(storedir / _DIR))
    context = body["context"]
    prefix = _prefix(scope_id, context["project_id"], context["branch_id"])
    fence = body["entry_state_version"]
    path = directory / f"{prefix}-{token}-{fence}.json"
    payload = _canonical({"scope_id": scope_id, "body": body}).encode("utf-8")
    if len(payload) > MAX_BYTES:
        return False
    directory.mkdir(mode=0o700, exist_ok=True)
    with advisory_file_lock(directory / "staging.lock", timeout_seconds=0.05):
        if path.exists():
            return True
        pending = list(islice(directory.glob("*.json"), _MAX_ITEMS))
        size = 0
        for item in pending:
            try:
                size += item.stat().st_size
            except FileNotFoundError:
                # The worker transferred this item while the new prompt was being prepared.
                continue
        if len(pending) == _MAX_ITEMS or size + len(payload) > _MAX_TOTAL_BYTES:
            return False
        atomic_write(path, payload, mode=0o600, access_source=database)
        return True


def pending_paths(storedir: Path, scopes, project_id, branch_id) -> tuple[Path, ...]:
    """Return only files in the resolving worker's audience partition."""
    directory = extended_path(safe_path(storedir / _DIR))
    if not directory.is_dir():
        return ()
    prefixes = {_prefix(scope, project_id, branch_id) for scope in scopes}
    return tuple(sorted(item for item in directory.glob("*.json") if item.name.partition("-")[0] in prefixes))


def read(path: Path) -> bytes:
    """Read a bounded envelope from the private staging directory."""
    with extended_path(safe_path(path, must_exist=True)).open("rb") as stream:
        return stream.read(MAX_BYTES + 1)


def count_pending(storedir: Path) -> int:
    """Return the number of staged disk capture envelopes awaiting inbox replay."""
    directory = extended_path(safe_path(storedir / _DIR))
    if not directory.is_dir():
        return 0
    return sum(1 for _ in directory.glob("*.json"))


def clear_all(storedir: Path) -> int:
    """Unlink every staged envelope under ``staging.lock`` during a non-preserving restore."""
    directory = extended_path(safe_path(storedir / _DIR))
    if not directory.is_dir():
        return 0
    removed = 0
    with advisory_file_lock(directory / "staging.lock", timeout_seconds=1.0):
        for path in tuple(directory.glob("*.json")):
            extended_path(path).unlink(missing_ok=True)
            removed += 1
    return removed


def purge_matching(storedir: Path, scopes, project_id, branch_id, predicate) -> int:
    """Unlink staged envelopes in matching scope/project/branch whose body satisfies ``predicate``."""
    directory = extended_path(safe_path(storedir / _DIR))
    if not directory.is_dir():
        return 0
    removed = 0
    with advisory_file_lock(directory / "staging.lock", timeout_seconds=1.0):
        for path in pending_paths(storedir, scopes, project_id, branch_id):
            try:
                envelope = json.loads(read(path))
                body = envelope.get("body") if isinstance(envelope, dict) else None
                payload = _canonical(body) if isinstance(body, dict) else None
                should_unlink = payload is None or bool(predicate(payload))
            except (OSError, ValueError, TypeError):
                should_unlink = True
            if should_unlink:
                extended_path(path).unlink(missing_ok=True)
                removed += 1
    return removed
