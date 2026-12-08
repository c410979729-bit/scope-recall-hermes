"""Bounded, explicit entry point for one durable work-item drain.

The entry point deliberately accepts only a trusted configuration file.  It
does not initialize a database, infer identity from a request, or keep a
daemon alive after the bounded drain finishes.
"""

from __future__ import annotations

if __name__ == "__main__":
    # Hermes imports worker helpers during setup; only a worker process owns this default.
    from ..core.process_environment import configure_numeric_threads

    configure_numeric_threads()

import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

from ..contracts import ContractError, TrustedContext
from ..core.backup_primitives import BackupError, backup_deadline
from ..core.failure_retry import retry_class
from ..core.file_lock import advisory_file_lock
from ..core.retained_artifacts import is_link_reparse, is_macos_system_symlink
from ..core.storage import SQLiteStorage
from ..core.worker_entities import ENTITY_NAME_LEASED
from ..core.writer_lease import TruthWriterBusyError
from .backup_upkeep import BACKUP_JOB_SECONDS, backup_if_due, record_backup_job_failure
from .instance import build_runtime_instance
from .instance_config import RuntimeInstanceConfig
from .model_budget import pre_request_refusals, provider_refusals
from .recall_log_state import queue_observation
from .store_maintenance import STORE_UPGRADE_SECONDS, store_upgrade_pending
from .validation import DAILY_COUNTER_MAX, strict_float, utc_now

#: Worker metadata files are small JSON documents; anything larger is not one.
METADATA_LIMIT_BYTES = 65536
#: Seconds a watchdog-owned pass stops short of the deadline it was handed, so
#: its refund, status file and receipt land before the owner kills the tree.
FINALIZE_MARGIN_SECONDS = 2.0


def load_config(path: str | Path) -> RuntimeInstanceConfig:
    config_path = Path(path)
    if not config_path.is_absolute():
        raise ValueError("config_must_be_absolute")
    if not config_path.is_file():
        raise ValueError("config_not_found")
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("config_unreadable") from exc
    if not isinstance(raw, dict):
        raise ValueError("config_mapping_required")
    return RuntimeInstanceConfig.from_mapping(raw)


_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_MAX_IGNORED_ENV_KEYS = 32


def _validate_env_allow(allowed_names) -> set[str]:
    """Validate explicit env-file allowlist key names; reject malformed or loader-forbidden identifiers."""
    if not allowed_names:
        return set()
    from .instance_config import WORKER_ENVIRONMENT_FORBIDDEN

    validated: set[str] = set()
    for raw in allowed_names:
        if type(raw) is not str or not _ENV_KEY_RE.fullmatch(raw) or raw.upper() in WORKER_ENVIRONMENT_FORBIDDEN:
            raise ValueError("autostart_env_allow_invalid")
        validated.add(raw)
    return validated


def _configured_credential_names(config) -> set[str]:
    return {
        name
        for route in (getattr(config.auxiliary, "embedding", None), getattr(config.auxiliary, "consolidation", None))
        if route is not None and (name := getattr(route, "credential_env", None))
    }


def _parse_env_file(env_file, allowed_names: set[str]) -> tuple[dict[str, str], tuple[str, ...]]:
    """Read only ``allowed_names`` from ``env_file``; return ``(values, ignored_key_names)``."""
    path = Path(env_file)
    if (
        not path.is_absolute()
        or _is_reparse_point(path)
        or any(_is_reparse_point(part, allow_macos_system=True) for part in path.parents)
        or not path.is_file()
        or path.stat().st_size > 1048576
    ):
        raise ValueError("autostart_environment_invalid")
    result: dict[str, str] = {}
    ignored: set[str] = set()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        match = re.fullmatch(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*", line)
        if match is None:
            continue
        key = match[1]
        if key not in allowed_names:
            ignored.add(key)
            continue
        value = match[2]
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        else:
            value = re.split(r"\s+#", value, maxsplit=1)[0]
        if value and "\x00" not in value and len(value) <= 8192:
            result[key] = value
    return result, tuple(sorted(ignored)[:_MAX_IGNORED_ENV_KEYS])


def credential_environment(config, env_file, *, allowed_names=()):
    """Read configured credential keys plus explicit ``allowed_names``; never execute/interpolate dotenv."""
    names = _configured_credential_names(config) | _validate_env_allow(allowed_names)
    if not env_file or not names:
        return {}
    return _parse_env_file(env_file, names)[0]


def inspect_env_file_keys(config, env_file, *, allowed_names=()) -> tuple[str, ...]:
    """Validate ``env_file`` and ``allowed_names``, returning sorted unforwarded key names (never values)."""
    if not env_file:
        return ()
    names = _configured_credential_names(config) | _validate_env_allow(allowed_names)
    return _parse_env_file(env_file, names)[1]


def ignored_env_file_keys(config, env_file, *, allowed_names=()) -> tuple[str, ...]:
    """Return sorted key names present in ``env_file`` that will not be forwarded (never values)."""
    if not env_file:
        return ()
    try:
        return inspect_env_file_keys(config, env_file, allowed_names=allowed_names)
    except (OSError, UnicodeError, ValueError):
        return ()


def host_process_credential_environment(runtime_config_path, env_file):
    """Credential variables for a process the host launches with its own environment.

    The worker receives them through its autostart control file (``resume_once``);
    a Codex-launched MCP server or hook starts with Codex's environment, which carries
    none of the configured credential names, so it is given the same two paths and
    reads them under the same contract: only the names the trusted runtime config
    declares, never an interpolated dotenv.  Raises ``ValueError`` for an unusable
    env file and ``OSError``/``ValueError`` for an unreadable config; the caller
    decides whether a process may run without credentials.
    """
    config_path = Path(runtime_config_path)
    if not config_path.is_absolute():
        raise ValueError("runtime_config_path_not_absolute")
    return credential_environment(load_config(config_path), str(env_file))


def _is_actionable(error_code: object) -> bool:
    """Whether an operator could still clear this failure.

    Shares ``core/failure_retry``'s classification so the worker's status and
    the doctor's cannot disagree about which failures are by design.
    """
    if not error_code:
        return False

    return retry_class(error_code) != "terminal"


def _ingress_report(ingress) -> tuple[dict[str, int], list[str]]:
    """What a pass says of the capture inbox rows it replayed.  A row put off (``inbox_rules.DEFERRED``) is not
    stored yet, and one given up (``inbox_rules.GAVE_UP``) waits for ``retry-failures --apply``: each is a gap."""
    counts = {
        "ingress_deferred": sum(r.error_code == "DEFERRED" for r in ingress),
        "ingress_given_up": sum(r.error_code == "GAVE_UP" for r in ingress),
        "ingress_replayed": sum(r.durability == "persisted" for r in ingress),
        "ingress_cancelled": sum(r.disposition == "cancelled" for r in ingress),
    }
    gaps = [
        gap
        for gap, key in (
            ("capture_gap:durable_ingress_deferred", "ingress_deferred"),
            ("capture_gap:durable_ingress_given_up", "ingress_given_up"),
        )
        if counts[key]
    ]
    return counts, gaps


def _receipt_payload(config: RuntimeInstanceConfig, receipt: Any, capability_gaps: list[str]) -> dict[str, Any]:
    items = [
        {
            "work_id": int(item.work_id),
            "work_type": str(item.work_type),
            "disposition": str(item.disposition),
            "state": str(item.state),
            "error_code": item.error_code,
            "error_detail": getattr(item, "error_detail", None),
        }
        for item in getattr(receipt, "items", ())
    ]
    idle = bool(getattr(receipt, "idle", False))
    # A run that met only by-design terminal outcomes did its job; counting
    # them as degraded would make the worker disagree with the doctor, which
    # uses the same classification.
    degraded = (
        bool(capability_gaps)
        or int(getattr(receipt, "retried", 0)) > 0
        or any(_is_actionable(item.get("error_code")) for item in items)
    )
    # An empty queue is a successful idle outcome even when optional external
    # routes are unavailable; the gaps remain explicit for the supervisor.
    unavailable = tuple(getattr(receipt, "unavailable_work_types", ()))
    status = "waiting" if idle and unavailable else ("idle" if idle else ("degraded" if degraded else "completed"))
    return {
        "status": status,
        "owner_id": config.owner_id,
        "installation_id": config.binding.installation_id,
        "processed": int(getattr(receipt, "processed", 0)),
        "completed": int(getattr(receipt, "completed", 0)),
        "failed": int(getattr(receipt, "failed", 0)),
        "retried": int(getattr(receipt, "retried", 0)),
        "skipped": int(getattr(receipt, "skipped", 0)),
        "stale": int(getattr(receipt, "stale", 0)),
        "obsolete": int(getattr(receipt, "obsolete", 0)),
        "items": items,
        "capability_gaps": sorted(set(capability_gaps)),
        "deferred": int(getattr(receipt, "deferred", 0)),
        "recovered": int(getattr(receipt, "recovered", 0)),
        "unavailable_work_types": list(unavailable),
        "settle_swept": bool(getattr(receipt, "settle_swept", False)),
        "settle_partial": bool(getattr(receipt, "settle_partial", False)),
    }


def _is_reparse_point(path: Path, *, allow_macos_system: bool = False) -> bool:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if allow_macos_system and is_macos_system_symlink(path):
        return False
    return is_link_reparse(info)


def worker_metadata_path(config: RuntimeInstanceConfig, name: str) -> Path:
    root = config.binding.data_directory
    if _is_reparse_point(root) or any(_is_reparse_point(path, allow_macos_system=True) for path in root.parents):
        raise ValueError("worker_metadata_reparse_path")
    target = root / name
    if _is_reparse_point(target) or (target.exists() and not target.is_file()):
        raise ValueError("worker_metadata_not_regular")
    return target


#: On Windows a file cannot be opened for the instant ``os.replace`` swaps it
#: in, and cannot be replaced while a reader holds it open; either side gets
#: ``PermissionError``.  The supervisor reads its control file beside the wake
#: that rewrites it, outside the control lock, so the refusal would end a
#: supervisor now and then.
#: The window is well under a millisecond, so both sides simply try again; a
#: file that is really forbidden still fails, a fifth of a second later.
_SHARING_RETRIES = 20
_SHARING_PAUSE_SECONDS = 0.01


def _beside_another_process(action):
    for attempt in range(_SHARING_RETRIES):
        try:
            return action()
        except PermissionError:
            if attempt + 1 == _SHARING_RETRIES:
                raise
            time.sleep(_SHARING_PAUSE_SECONDS)


def read_worker_metadata(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}

    def read() -> str:
        if path.stat().st_size > METADATA_LIMIT_BYTES:
            raise ValueError("worker_metadata_oversized")
        return path.read_text(encoding="utf-8")

    value = json.loads(_beside_another_process(read))
    if not isinstance(value, dict):
        raise ValueError("worker_metadata_invalid")
    return value


def write_worker_metadata(path: Path, value: dict[str, Any]) -> None:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if len(payload.encode("utf-8")) > METADATA_LIMIT_BYTES:
        raise ValueError("worker_metadata_oversized")
    fd, raw = tempfile.mkstemp(prefix=".worker-status-", suffix=".tmp", dir=path.parent)
    temporary = Path(raw)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(payload + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        if path.is_symlink():
            raise ValueError("worker_metadata_not_regular")
        _beside_another_process(lambda: os.replace(temporary, path))
    finally:
        temporary.unlink(missing_ok=True)


def persist_worker_status(
    config: RuntimeInstanceConfig,
    payload: dict[str, Any],
    *,
    started_at: str,
    exit_code: int,
    worker_pid: int | None = None,
) -> None:
    lock = worker_metadata_path(config, "runtime-worker-status.lock")
    with advisory_file_lock(lock, timeout_seconds=0.2):
        _persist_worker_status_unlocked(
            config, payload, started_at=started_at, exit_code=exit_code, worker_pid=worker_pid
        )


def resident_recall_result(value: object) -> str:
    """Keep the resident result bounded, including versions read from endpoint records."""
    if not isinstance(value, str):
        return "unavailable"
    if value in {
        "not_shared",
        "no_clients",
        "disabled",
        "idle",
        "off",
        "upgrading",
        "running",
        "recent",
        "failed",
        "started",
        "unavailable",
    }:
        return value
    status, separator, version = value.partition(":")
    if separator and status in {"running", "unstoppable", "replaced"}:
        return f"{status}:{version if re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9.!+_-]{0,63}', version) else 'invalid'}"
    return "unavailable"


def _persist_worker_status_unlocked(
    config: RuntimeInstanceConfig,
    payload: dict[str, Any],
    *,
    started_at: str,
    exit_code: int,
    worker_pid: int | None = None,
) -> None:
    """Bounded metadata only. Never retain model text, stderr, or credentials."""
    path = worker_metadata_path(config, "runtime-worker-status.json")
    previous = read_worker_metadata(path)
    if previous.get("installation_id") not in (None, config.binding.installation_id):
        raise ValueError("worker_status_binding_mismatch")
    if str(previous.get("started_at", "")) > started_at:
        return
    # Accept only the closed worker protocol, excluding arbitrary stderr/text.
    safe = {
        key: payload[key]
        for key in (
            "status",
            "transcript_replay",
            "processed",
            "completed",
            "failed",
            "retried",
            "skipped",
            "stale",
            "obsolete",
            "deferred",
            "recovered",
            "daily_queue_used",
            "daily_queue_reserved",
            "daily_queue_completed",
            "pending_work",
            "failed_work",
            "terminal_failed_work",
            "oldest_pending_at",
        )
        if key in payload
    }
    if "resident_recall" in payload:
        safe["resident_recall"] = resident_recall_result(payload["resident_recall"])
    safe["capability_gaps"] = [str(value)[:120] for value in payload.get("capability_gaps", ())][:16]
    # One bounded line naming why a child died, chosen by the watchdog from the
    # tail of a traceback; never the stream itself.
    if isinstance(payload.get("worker_error"), str) and payload["worker_error"].strip():
        safe["worker_error"] = payload["worker_error"].strip()[:200]
    safe["unavailable_work_types"] = [str(value)[:32] for value in payload.get("unavailable_work_types", ())][:4]
    for key in ("ingress_replayed", "ingress_cancelled", "ingress_deferred", "ingress_given_up", "source_only"):
        if type(payload.get(key)) is int:
            safe[key] = payload[key]
    safe["items"] = [
        {
            key: item[key]
            for key in ("work_id", "work_type", "disposition", "state", "error_code", "error_detail")
            if key in item
        }
        for item in payload.get("items", ())[:32]
    ]
    finished = utc_now()
    safe.update(
        installation_id=config.binding.installation_id,
        started_at=started_at,
        finished_at=finished,
        exit_code=exit_code,
        worker_pid=worker_pid if worker_pid is not None else os.getpid(),
        last_success_at=finished if int(payload.get("completed", 0)) > 0 else previous.get("last_success_at"),
    )
    safe["recall_state"] = queue_observation(config.binding)
    if len(json.dumps(safe).encode("utf-8")) > METADATA_LIMIT_BYTES:
        safe["recall_state"].update(groups=[], truncated=True)
    write_worker_metadata(path, safe)


def _reserve_daily_work(config: RuntimeInstanceConfig) -> tuple[Path, dict[str, Any], int]:
    """Reserve this pass's queue items before draining, so a crashed worker gets no free retries.

    This cap complements, and never resets or expands, the auxiliary ledger's
    call/token/currency budget.
    """
    path = worker_metadata_path(config, "runtime-worker-day.json")
    prior = read_worker_metadata(path)
    if prior.get("installation_id") not in (None, config.binding.installation_id):
        raise ValueError("worker_budget_binding_mismatch")
    day = utc_now()[:10]
    same_day = prior.get("day") == day
    used = prior.get("used", 0) if same_day else 0
    if type(used) is not int or not 0 <= used <= DAILY_COUNTER_MAX:
        raise ValueError("worker_budget_invalid")
    reserved_total = prior.get("reserved", used) if same_day else 0
    completed_total = prior.get("completed", used) if same_day else 0
    if (
        type(reserved_total) is not int
        or not 0 <= reserved_total <= DAILY_COUNTER_MAX
        or type(completed_total) is not int
        or not 0 <= completed_total <= DAILY_COUNTER_MAX
    ):
        raise ValueError("worker_budget_invalid")
    # 0 means uncapped: take a full page every pass and let the auxiliary ledger,
    # the only layer that knows what a request costs, be the limit.  The counter
    # still accumulates, so the day's volume stays observable.
    count = (
        config.max_items
        if config.daily_work_limit == 0
        else min(config.max_items, max(0, config.daily_work_limit - used))
    )
    state = dict(
        installation_id=config.binding.installation_id,
        day=day,
        used=min(DAILY_COUNTER_MAX, used + count),
        reserved=min(DAILY_COUNTER_MAX, reserved_total + count),
        completed=completed_total,
    )
    write_worker_metadata(path, state)
    return path, state, count


def _failure_label(exc: BaseException) -> str:
    """The exception class plus, for SQLite, its symbolic error name.

    ``OperationalError`` alone names a family: "database is locked" and "no
    such column" arrive as the same string.  SQLite's error name is a bounded
    enum -- no paths, no model data -- so it is safe where the message is not.
    """
    name = type(exc).__name__
    code = getattr(exc, "sqlite_errorname", None)
    if type(code) is str and code.isascii() and code.replace("_", "").isalnum():
        return f"{name}:{code}"
    return name


def _writer_busy(exc: BaseException) -> bool:
    """Another writer held the truth database: a capture, a maintenance command, another tool."""
    if isinstance(exc, TruthWriterBusyError):
        return True
    return isinstance(exc, sqlite3.OperationalError) and any(word in str(exc).lower() for word in ("locked", "busy"))


def _exception_gap(exc: BaseException) -> str:
    return f"worker_error:{_failure_label(exc)}"


def _write(output: TextIO, payload: dict[str, Any]) -> None:
    # One compact line is the process protocol.  Never include source content,
    # model output, paths outside the explicit installation identity, or a
    # traceback in worker stdout.
    output.write(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    output.flush()


def _minimal_payload(config: RuntimeInstanceConfig | None, status: str, gap: str) -> dict[str, Any]:
    return {
        "status": status,
        "owner_id": config.owner_id if config is not None else None,
        "installation_id": config.binding.installation_id if config is not None else None,
        "processed": 0,
        "items": [],
        "capability_gaps": [gap],
    }


def _report(
    sink: TextIO,
    config: RuntimeInstanceConfig | None,
    payload: dict[str, Any],
    *,
    started_at: str,
    exit_code: int,
    best_effort: bool = False,
) -> int:
    """Persist the status file, then write the one-line receipt.

    ``best_effort`` is for the failure path: a status file that cannot be
    written must not hide the receipt that names the failure.
    """
    if config is not None:
        try:
            persist_worker_status(config, payload, started_at=started_at, exit_code=exit_code)
        except (OSError, ValueError):
            if not best_effort:
                raise
    _write(sink, payload)
    return exit_code


def _drain_once(config: RuntimeInstanceConfig, instance: Any, deadline: float) -> dict[str, Any]:
    prior_day_meta = read_worker_metadata(worker_metadata_path(config, "runtime-worker-day.json"))
    budget_path, budget_state, reserved = _reserve_daily_work(config)
    prior_used = (
        prior_day_meta.get("used", 0)
        if prior_day_meta.get("day") == budget_state.get("day") and type(prior_day_meta.get("used")) is int
        else None
    )
    # Read before draining so the status file describes the pass it reports
    # on.  A refusing provider is reported, never used to cut the page:
    # core/worker already stands a rate-limited work type down for the rest of
    # the pass, and this one-hour lookback would throttle healthy models for an
    # hour after a provider switch.
    refusals = provider_refusals(getattr(instance.auxiliary, "ledger_path", None))
    # No more than the pass's own budget: with no tick of the clock since the
    # deadline was set (every 15.6 ms on Windows before Python 3.13), ``now +
    # budget - now`` can round to a hair over it, which the drain refuses.
    receipt = instance.drain(
        max_items=reserved or config.max_items,
        purge_only=reserved == 0,
        remaining_seconds=min(config.drain_seconds, max(0.001, deadline - time.monotonic())),
    )
    # Purge and a name reservation refusal do not spend the enrichment budget.
    used = sum(
        item.work_type != "purge"
        and not (
            item.work_type == "rebuild_projection"
            and item.disposition == "deferred"
            and item.error_code == ENTITY_NAME_LEASED
        )
        for item in receipt.items
    )
    if prior_used is not None and 0 <= prior_used <= DAILY_COUNTER_MAX:
        budget_state["used"] = min(DAILY_COUNTER_MAX, prior_used + used)
    else:
        budget_state["used"] = max(0, min(DAILY_COUNTER_MAX, budget_state["used"] - max(0, reserved - used)))
    budget_state["completed"] = min(DAILY_COUNTER_MAX, int(budget_state.get("completed", 0)) + used)
    write_worker_metadata(budget_path, budget_state)
    background_gaps = tuple(instance.background_gaps)
    # A held provider is the one refusal that does steer the pass: its work
    # types were not claimed at all (runtime/model_budget.py provider_holds).
    holds = sorted(
        {f"provider_hold:{model[:64]}" for model, _until in (getattr(instance, "provider_holds", None) or {}).values()}
    )
    gaps = [*(getattr(instance.auxiliary, "capability_gaps", ()) or ()), *refusals, *holds, *background_gaps]
    if reserved == 0:
        gaps.append("daily_queue_budget")
    counts, ingress_gaps = _ingress_report(instance.ingress_receipts)
    gaps.extend(ingress_gaps)
    payload = _receipt_payload(config, receipt, gaps)
    payload.update(counts)
    payload["source_only"] = sum(item.disposition == "source_only" for item in receipt.items)
    payload["daily_queue_used"] = budget_state["used"]
    payload["daily_queue_reserved"] = budget_state["reserved"]
    payload["daily_queue_completed"] = budget_state["completed"]
    # The admission counts scan every source's JSON and the queue age walks every
    # queued row; a pass reports ``source_only`` from its own items and its depth
    # from a count, and the doctor is where the age is read.
    _apply_queue_status(
        payload, gaps, instance.status(include_admission=False, include_queue_age=False), receipt, background_gaps
    )
    return payload


def _apply_queue_status(
    payload: dict[str, Any], gaps: list[str], queue: Any, receipt: Any, background_gaps: tuple[str, ...]
) -> None:
    """Fold the queue's standing into the pass status.  The terminal count is the store's
    (``StoreStatus.terminal_failed_work``), the one the doctor reads too, and a degraded status
    always carries the gap that says why."""
    terminal_failed = queue.terminal_failed_work
    actionable_failed = max(0, queue.failed_work - terminal_failed)
    payload.update(
        pending_work=queue.pending_work,
        failed_work=queue.failed_work,
        terminal_failed_work=terminal_failed,
        oldest_pending_at=queue.oldest_pending_at,
    )
    if actionable_failed or background_gaps or payload["source_only"]:
        payload["status"] = "degraded"
        if actionable_failed:
            gaps.append(f"work_failed:{actionable_failed}")
        if payload["source_only"]:
            gaps.append(f"source_only:{payload['source_only']}")
        payload["capability_gaps"] = sorted(set(gaps))
    elif terminal_failed:
        gaps.append("work_failed_terminal_only")
        payload["capability_gaps"] = sorted(set(gaps))
    elif receipt.idle and queue.pending_work:
        payload["status"] = "waiting"


def _pass_deadline(config: RuntimeInstanceConfig, deadline_epoch: float | None) -> float:
    """This pass's monotonic deadline: its own drain budget, cut to its owner's.

    A watchdog hands its deadline as wall-clock epoch seconds, because a
    monotonic reading means nothing in another process, and this pass keeps
    ``FINALIZE_MARGIN_SECONDS`` of it back for everything after the drain.
    """
    now = time.monotonic()
    deadline = now + config.drain_seconds
    if deadline_epoch is not None:
        handed = strict_float("worker_deadline_epoch", deadline_epoch, minimum=0.0, maximum=math.inf)
        deadline = min(deadline, now + (handed - time.time()) - FINALIZE_MARGIN_SECONDS)
    return deadline


def _owner_timeout(
    sink: TextIO, config: RuntimeInstanceConfig | None, *, started_at: str, resident_result: str | None = None
) -> int:
    """The receipt a watchdog writes when it kills a pass that overran its
    window, written instead by a pass that ran out of the window it was handed:
    the same exit code and gap, which a supervisor survives, with nothing killed."""
    payload = _minimal_payload(config, "degraded", "worker_watchdog_timeout")
    if resident_result is not None:
        payload["resident_recall"] = resident_result
    return _report(sink, config, payload, started_at=started_at, exit_code=124, best_effort=True)


def backup_pause_check(config: RuntimeInstanceConfig, paused: Callable[[Any], bool] | None) -> Callable[[], bool]:
    """Check the operator switch at most once a second between backup chunks."""
    next_poll = 0.0
    stopped = False

    def check() -> bool:
        nonlocal next_poll, stopped
        now = time.monotonic()
        if paused is not None and now >= next_poll:
            next_poll = now + 1.0
            stopped = paused(config)
        return stopped

    return check


def run_backup_worker(
    config_path: str | Path,
    *,
    output: TextIO | None = None,
    deadline_epoch: float | None = None,
    paused: Callable[[Any], bool] | None = None,
) -> int:
    """Run only local backup I/O, with no model runtime or queue reservation.

    The store-wide lock covers both its due-time check and publication state,
    so supervisors of separate audiences cannot publish duplicate daily jobs.
    The watchdog supplies the independent job's deadline and owns hard cleanup.
    """
    sink = sys.stdout if output is None else output
    config = None
    try:
        config = load_config(config_path)
        now = time.monotonic()
        deadline = now + BACKUP_JOB_SECONDS
        if deadline_epoch is not None:
            handed = strict_float("backup_deadline_epoch", deadline_epoch, minimum=0.0, maximum=math.inf)
            deadline = min(deadline, now + handed - time.time() - FINALIZE_MARGIN_SECONDS)
        budget = deadline - time.monotonic()
        if budget <= 0:
            raise BackupError("backup deadline exceeded")
        with (
            advisory_file_lock(config.binding.data_directory / "runtime-backup.lock", timeout_seconds=0),
            backup_deadline(deadline, cancelled=backup_pause_check(config, paused)),
        ):
            receipt = backup_if_due(SQLiteStorage(config.binding), config, available_seconds=budget)
        from ..adapters.clients.store_service import manage

        resident = resident_recall_result(manage(config.binding, minutes=config.resident_recall_minutes))
        outcome = (receipt or {}).get("outcome", "skipped_not_due")
        payload = _minimal_payload(config, "degraded" if outcome == "failed" else "ok", "backup_failed")
        payload.update(job_kind="backup", backup_outcome=outcome, resident_recall=resident)
        if outcome != "failed":
            payload["capability_gaps"] = []
        _write(sink, payload)
        return 0
    except TimeoutError:
        payload = _minimal_payload(config, "busy", "backup_already_running")
        code = 75
    except (OSError, ValueError, TypeError, sqlite3.Error, RuntimeError) as exc:
        error = str(exc) if isinstance(exc, BackupError) else f"backup job failed: {type(exc).__name__}"
        if config is not None:
            record_backup_job_failure(config.binding.data_directory, error)
        payload = _minimal_payload(config, "degraded", "backup_job_failed")
        code = 124 if error == "backup deadline exceeded" else 1
    payload["job_kind"] = "backup"
    _write(sink, payload)
    return code


def run_upgrade_worker(
    config_path: str | Path,
    *,
    output: TextIO | None = None,
    deadline_epoch: float | None = None,
    paused: Callable[[RuntimeInstanceConfig], bool] | None = None,
) -> int:
    """Run local schema maintenance with its own budget, without constructing model ports."""
    sink = sys.stdout if output is None else output
    config = load_config(config_path)
    if paused is not None and paused(config):
        _write(sink, {**_minimal_payload(config, "paused", ""), "job_kind": "upgrade", "capability_gaps": []})
        return 0
    seconds = STORE_UPGRADE_SECONDS
    if deadline_epoch is not None:
        seconds = min(seconds, deadline_epoch - time.time() - FINALIZE_MARGIN_SECONDS)
    if seconds <= 0:
        return _owner_timeout(sink, config, started_at=utc_now())
    receipt: dict[str, Any] = {}
    try:
        SQLiteStorage(config.binding, timeout_seconds=30).initialize(
            remaining_seconds=seconds, repair_header=True, receipt=receipt
        )
    except (ContractError, OSError, RuntimeError, sqlite3.Error) as exc:
        payload = _minimal_payload(config, "degraded", _exception_gap(exc))
        payload.update(job_kind="upgrade")
        _write(sink, payload)
        return 1
    payload = _minimal_payload(config, "ok", "")
    payload.update(job_kind="upgrade", capability_gaps=[], schema_upgrade=receipt)
    _write(sink, payload)
    return 0


def run_worker(
    config_path: str | Path,
    *,
    output: TextIO | None = None,
    deadline_epoch: float | None = None,
    paused: Callable[[RuntimeInstanceConfig], bool] | None = None,
) -> int:
    sink: TextIO = sys.stdout if output is None else output
    config: RuntimeInstanceConfig | None = None
    instance = None
    resident_result = None
    started_at = utc_now()
    try:
        config = load_config(config_path)
        if store_upgrade_pending(config.binding):
            return run_upgrade_worker(config_path, output=sink, deadline_epoch=deadline_epoch, paused=paused)
        deadline = _pass_deadline(config, deadline_epoch)
        instance = build_runtime_instance(config)
        instance.memory_epoch()  # Validate the bound database before writing metadata.
        lock_path = worker_metadata_path(config, "runtime-worker.lock")
        try:
            with advisory_file_lock(lock_path, timeout_seconds=max(0, deadline - time.monotonic())):
                if deadline_epoch is not None and time.monotonic() >= deadline:
                    # No window left to start in; nothing is reserved yet.
                    return _owner_timeout(sink, config, started_at=started_at)
                from ..adapters.clients.ledger import reconcile_store
                from ..adapters.clients.store_service import manage

                resident_result = resident_recall_result(manage(config.binding, minutes=config.resident_recall_minutes))
                ledger = reconcile_store(config.binding, seconds=min(2.0, max(0.001, deadline - time.monotonic())))
                payload = _drain_once(config, instance, deadline)
                payload["resident_recall"] = resident_result
                payload["transcript_replay"] = ledger
                checkpoint = worker_metadata_path(config, "transcript-replay.json")
                pending_replay = bool(ledger.get("ready") or ledger.get("deferred") or ledger.get("pending_scan"))
                if pending_replay or checkpoint.exists():
                    write_worker_metadata(
                        checkpoint,
                        {"next_at": time.time() + 60 if pending_replay else None, "states": ledger},
                    )
                return _report(sink, config, payload, started_at=started_at, exit_code=0)
        except TimeoutError:
            payload = _minimal_payload(config, "busy", "worker_wait_timeout")
            if resident_result is not None:
                payload["resident_recall"] = resident_result
            return _report(sink, config, payload, started_at=started_at, exit_code=75)
    except Exception as exc:
        if deadline_epoch is not None and isinstance(exc, ContractError) and exc.code == "DEADLINE_EXCEEDED":
            # The window ran out inside the drain, as it does for a pass that
            # starts with milliseconds left.  Like a kill, it keeps its page.
            return _owner_timeout(sink, config, started_at=started_at, resident_result=resident_result)
        if _writer_busy(exc):
            # Nothing failed: another writer held the truth database.  Busy,
            # like a held worker lock, so the supervisor tries again after a
            # pause instead of stopping until the next autostart wake.
            payload = _minimal_payload(config, "busy", "worker_writer_busy")
            if resident_result is not None:
                payload["resident_recall"] = resident_result
            return _report(sink, config, payload, started_at=started_at, exit_code=75)
        # Error classes/codes are useful to a supervisor while details may
        # contain paths or model data.  Keep the protocol bounded and safe.
        payload = _minimal_payload(config, "degraded", _exception_gap(exc))
        if resident_result is not None:
            payload["resident_recall"] = resident_result
        return _report(sink, config, payload, started_at=started_at, exit_code=1, best_effort=True)
    finally:
        if instance is not None:
            instance.close()


def _default_retry_operation(config: RuntimeInstanceConfig, work_ids: tuple[int, ...], epoch: int | None) -> str:
    material = json.dumps(
        [config.binding.installation_id, config.owner_id, tuple(sorted(work_ids)), epoch],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return "operator-retry-" + hashlib.sha256(material).hexdigest()[:32]


def _retry_payload(
    config: RuntimeInstanceConfig, retry_results: tuple[Any, ...], receipt: Any, gaps: list[str]
) -> dict[str, Any]:
    payload = _receipt_payload(config, receipt, gaps)
    payload["operator_retry"] = [
        {
            "work_id": int(item.work_id),
            "disposition": str(item.disposition),
            "state": str(item.state),
            "reason": item.reason,
            "operation_id": item.operation_id,
        }
        for item in retry_results
    ]
    payload["operator_retry_limit"] = 8
    return payload


def run_retry_failed(
    config_path: str | Path,
    work_ids: tuple[int, ...],
    *,
    operation_id: str | None = None,
    expected_memory_epoch: int | None = None,
    output: TextIO | None = None,
) -> int:
    """Explicitly requeue named failed work, then perform one bounded drain."""
    sink: TextIO = sys.stdout if output is None else output
    config: RuntimeInstanceConfig | None = None
    instance = None
    try:
        config = load_config(config_path)
        if (
            not work_ids
            or len(work_ids) > 8
            or len(set(work_ids)) != len(work_ids)
            or any(type(work_id) is not int or work_id < 1 for work_id in work_ids)
        ):
            raise ValueError("retry_work_ids")
        operation_id = operation_id or _default_retry_operation(config, work_ids, expected_memory_epoch)
        instance = build_runtime_instance(config)
        lock_path = config.binding.data_directory / "runtime-worker.lock"
        with advisory_file_lock(lock_path, timeout_seconds=0):
            # Only this explicit operator command may mint the maintenance
            # origin.  Normal worker/query contexts remain request-derived.
            maintenance_context = TrustedContext(
                binding=config.binding,
                session_id=config.session_id,
                allowed_scope_ids=config.allowed_scope_ids,
                actor_origin="host_generated",
                project_id=config.project_id,
                branch_id=config.branch_id,
            )
            retry_results = instance.retry_failed(
                work_ids,
                operation_id=operation_id,
                expected_memory_epoch=expected_memory_epoch,
                operator_context=maintenance_context,
            )
            # Reuse the ordinary worker's lease/fence path.  No retry command
            # can execute a work item outside the existing bounded drain.
            receipt = instance.drain()
        gaps: list[str] = list(getattr(instance.auxiliary, "capability_gaps", ()) or ())
        gaps.extend(provider_refusals(getattr(instance.auxiliary, "ledger_path", None)))
        gaps.extend(pre_request_refusals(instance.auxiliary))
        _write(sink, _retry_payload(config, retry_results, receipt, gaps))
        return 0
    except TimeoutError:
        _write(
            sink,
            {
                "status": "busy",
                "processed": 0,
                "items": [],
                "operator_retry": [],
                "capability_gaps": ["worker_already_running"],
            },
        )
        return 0
    except Exception as exc:
        payload = _minimal_payload(config, "degraded", _exception_gap(exc))
        payload["operator_retry"] = []
        _write(sink, payload)
        return 1
    finally:
        if instance is not None:
            instance.close()


def load_credential_environment(config_path: str | Path, env_file: str | Path, *, allowed_names=()) -> int:
    """Put the credential names this instance's config declares (plus explicit ``allowed_names``) into this process.

    Without this, a pass started by hand would reach every provider with nothing: the
    scheduled wake carries the environment, and this entry point has no other way to
    be given it.  The pass would refuse each item with ``credential_missing``, stand
    the work types down, and exit 0 -- an operator watching a receipt would see a
    success that had done nothing.

    Reads under the same contract as the autostart wake and the Codex hook: only the
    names the trusted runtime config declares (and explicitly allowed names), never an
    interpolated dotenv, and never overwriting a variable this process was already given,
    so the wake's own environment always wins.  Returns how many names were set, never their values.
    """
    added = 0
    for name, value in credential_environment(
        load_config(config_path), str(env_file), allowed_names=allowed_names
    ).items():
        if name not in os.environ:
            os.environ[name] = value
            added += 1
    return added


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="scope_recall.runtime.worker_entry")
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--env-file",
        help="Absolute file holding the credential names this "
        "instance's runtime config declares; a scheduled wake "
        "carries them in its environment instead.",
    )
    parser.add_argument(
        "--env-allow",
        action="append",
        default=None,
        help="Extra key name(s) from --env-file to load (repeatable or comma-separated).",
    )
    parser.add_argument("--retry-failed", nargs="+", type=int, metavar="WORK_ID")
    parser.add_argument("--retry-operation-id")
    parser.add_argument("--memory-epoch", type=int)
    args = parser.parse_args(argv)
    if args.env_file is not None:
        allowed: list[str] = []
        for entry in args.env_allow or ():
            parts = [part.strip() for part in entry.split(",")]
            if not parts or any(not part for part in parts):
                sys.stderr.write("worker_entry:env_file_invalid:ValueError\n")
                return 2
            allowed.extend(parts)
        try:
            load_credential_environment(args.config, args.env_file, allowed_names=allowed)
        except (OSError, ValueError) as exc:
            # Never run a pass believing it has credentials it does not: a pass that
            # cannot ask is the failure this argument exists to prevent.
            sys.stderr.write(f"worker_entry:env_file_invalid:{type(exc).__name__}\n")
            return 2
    if args.retry_failed:
        return run_retry_failed(
            args.config,
            tuple(args.retry_failed),
            operation_id=args.retry_operation_id,
            expected_memory_epoch=args.memory_epoch,
        )
    return run_worker(args.config)


if __name__ == "__main__":
    raise SystemExit(main())
