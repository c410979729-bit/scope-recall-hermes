"""Worker control of the single resident recall process belonging to a local library or standalone Hermes store."""

from __future__ import annotations

import json
import stat
import time
from pathlib import Path
from types import SimpleNamespace

from ...runtime.scheduling import read_control
from ...runtime.validation import strict_int
from ..attachment_paths import HermesIdentityError, UnverifiedAttachmentPath, local_attachment_stat, same_local_path
from ..installation_receipt import read_receipt
from .hermes_resident import resident_entries, shared_resident_entries
from .local_endpoint import configured_minutes, ensure_resident, resident_alive, stop_residents

_MAX_ENV_FILE_BYTES = 1048576


def _verified_env_path(raw: object) -> Path | None:
    """Validate a local, regular, link-free environment file on this machine."""
    if type(raw) is not str or not raw.strip():
        return None
    try:
        candidate = Path(raw.strip()).expanduser()
        info = local_attachment_stat(candidate)
    except (HermesIdentityError, UnverifiedAttachmentPath, OSError, RuntimeError, ValueError):
        return None
    if info is None or not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_ENV_FILE_BYTES:
        return None
    return candidate


def _autostart_env_file(binding) -> Path | None:
    control = read_control(SimpleNamespace(binding=binding))
    return _verified_env_path(control.get("env_file")) if isinstance(control, dict) else None


def _receipt_env_file(binding, config) -> Path | None:
    home = Path(config.home)
    receipt = read_receipt(home)
    if not isinstance(receipt, dict):
        return None
    recorded_root = receipt.get("instance_root")
    if (
        receipt.get("installation_id") != binding.installation_id
        or receipt.get("host") != config.host
        or type(recorded_root) is not str
        or not same_local_path(Path(recorded_root), home)
    ):
        return None
    return _verified_env_path(receipt.get("env_file"))


def resident_env_file(binding, config) -> Path | None:
    """Resolve library-scoped credentials for shared stores or verified single-entry credentials."""
    if binding.installation_kind == "shared":
        loaders = (
            lambda: _autostart_env_file(binding),
            lambda: _verified_env_path(str(Path(binding.data_directory) / ".env")),
        )
    else:
        loaders = (
            lambda: _receipt_env_file(binding, config),
            lambda: _autostart_env_file(binding),
            lambda: _verified_env_path(str(Path(config.home) / ".env")),
        )
    for load in loaders:
        try:
            candidate = load()
        except (HermesIdentityError, UnverifiedAttachmentPath, OSError, RuntimeError, ValueError):
            continue
        if candidate is not None:
            return candidate
    return None


_resident_env_file = resident_env_file


def library_minutes(binding, *, missing: int | None = 0) -> int | None:
    """Return the longest enabled entry idle allowance, preserving an unreadable live configuration as unknown."""
    path = binding.data_directory / "runtime-config.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw_binding = raw.get("binding") if isinstance(raw, dict) else None
        if (
            isinstance(raw_binding, dict)
            and raw_binding.get("installation_id") == binding.installation_id
            and raw_binding.get("installation_kind") == binding.installation_kind
        ):
            override = raw.get("resident_recall_minutes")
            if override is not None:
                strict_int("resident_recall_minutes", override, minimum=0, maximum=1440)
                return override
    except FileNotFoundError:
        pass
    except (OSError, ValueError, AttributeError):
        return missing
    values = [
        configured_minutes(config.home, config.host, missing=missing) for config, _stamp in resident_entries(binding)
    ]
    known = [value for value in values if value is not None]
    return max(known) if known and (max(known) > 0 or None not in values) else missing


def manage(binding, *, minutes: int | None = None) -> str:
    """Reconcile one library service during a worker pass; never prevent the durable queue from draining."""
    try:
        if binding.installation_kind == "shared":
            clients = list(shared_resident_entries(binding))
            if not clients:
                return "no_clients"
        else:
            clients = list(resident_entries(binding))
            if not clients:
                return "not_shared"
        config = clients[0][0]
        allowance = (library_minutes(binding) or 0) if minutes is None else minutes
        if allowance <= 0:
            stop_residents(config.home, config.host)
            return "disabled"
        try:
            age = time.time() - resident_alive(config.home, config.host).stat().st_mtime
        except FileNotFoundError:
            return "idle"
        if not -60 <= age < allowance * 60:
            return "idle"
        env_file = _resident_env_file(binding, config)
        return ensure_resident(config.home, config.host, minutes=allowance, env_file=env_file, replace=True)
    except (OSError, RuntimeError, ValueError, TimeoutError):
        return "unavailable"
