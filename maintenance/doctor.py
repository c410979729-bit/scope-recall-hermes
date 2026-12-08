"""Read-only installation diagnostics for v1.1 host wrappers.

``run_doctor`` drives a sequence of named checks. Each check records its own
``checks`` row and capability gaps on the report; the driver only decides how
far into the instance the checks can get. Checks leave stored data and
configuration untouched; SQLite may create coordination sidecars for reads.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import scope_recall
from scope_recall._version import __version__
from scope_recall.adapters.clients.config import (
    CodexConfigError,
    load_codex_config,
    load_shared_client,
    parse_remote_project_roots,
)
from scope_recall.adapters.hermes.audiences import LOCAL_PLATFORMS, LOCAL_USER_ID
from scope_recall.adapters.hermes.identity import unbound_session_hint
from scope_recall.adapters.hermes.shared_entries import read_attachment, read_shared_payload, shared_entry_manifest
from scope_recall.adapters.hermes.unbound_sessions import owner_sessions_unbound
from scope_recall.adapters.host_identity import HermesRuntimeScope, resolve_granted_audience
from scope_recall.adapters.host_memory import inspect_host_memory
from scope_recall.adapters.runtime_wiring import bindings_match
from scope_recall.contracts import CLIENT_HOSTS, HOOK_CLIENT_HOSTS, ContractError
from scope_recall.core.entry_control import account_pin, current_account_pin, local_account_matches
from scope_recall.core.recall_policy import RecallPolicy, embedding_space_id
from scope_recall.core.truth_connection import connect_readonly_sqlite
from scope_recall.host_registry import ENTRY_HOSTS, HOSTS
from scope_recall.runtime.budget_reservations import reservation_headroom
from scope_recall.runtime.instance_config import RuntimeInstanceConfig
from scope_recall.runtime.model_budget import (
    budget_totals,
    budget_window,
    pre_request_refusals,
    prepare_budget_totals,
    provider_refusals,
)
from scope_recall.runtime.running_code import live_records, stale_records
from scope_recall.vector.imports import legacy_lancedb_import_pending

from . import package_health
from .doctor_report import DoctorReport, HostChoice, record_check
from .doctor_store import (
    check_backlog,
    check_candidates,
    check_deletion_mirror,
    check_embedding_health,
    check_embedding_respace,
    check_footprint,
    check_index,
    check_ledger,
    check_model_output,
    check_owner_words,
    check_runtime_config_present,
    check_schema,
    check_storage,
    check_unreached,
    check_vector_store,
)
from .import_progress import read_progress
from .install import check_host_registration as check_host_registration
from .install_common import RUNTIME_CONFIG_LIMIT

#: Run as a file by the target interpreter, so an installed package that
#: predates these diagnostics is still measured. It imports no optional library.
_PACKAGE_PROBE = Path(__file__).with_name("package_health.py")
#: Largest JSON control file the doctor will read from beside the store.
_CONTROL_FILE_LIMIT = 65536
#: A runtime config may weigh what the shared commands allow it to.
_RUNTIME_CONFIG_LIMIT = RUNTIME_CONFIG_LIMIT


def _hermes_data_dir(instance_root: Path) -> Path:
    return instance_root / "scope-recall"


def _config_path(host: str, instance: Path) -> Path:
    """Use a shared pointer first, allowing a local manifest only where the host owns a store."""
    profile = HOSTS[host]
    pointer = _hermes_data_dir(instance) / "attachment.json"
    if pointer.is_file() or profile.local_manifest is None:
        return pointer
    if profile.integration == "provider":
        return pointer.with_name(Path(profile.local_manifest).name)
    return instance / profile.local_manifest


def _hermes_runtime_environment(instance_root: Path) -> Path | None:
    """The environment a Hermes that builds its own runs its plugins in, as its package manager records it
    (``installs/<id>/facts.json``); None for a Hermes that runs them in its own venv.  Read, never run: the
    environment's interpreter may be one only an elevated process can start."""
    best: tuple[bool, int, str, Path] | None = None
    for facts in (instance_root / "installs").glob("*/facts.json"):
        try:
            stat = facts.stat()
            if stat.st_size > _CONTROL_FILE_LIMIT:
                continue
            environment = json.loads(facts.read_text(encoding="utf-8"))["packages"]["venv"]["environment"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if isinstance(environment, str) and Path(environment).is_absolute():
            env_path = Path(environment)
            # Prefer an existing environment directory and the newest facts record so stale
            # historical installs cannot shadow the active runtime by sorting earlier.
            candidate = (env_path.is_dir(), stat.st_mtime_ns, str(facts), env_path)
            if best is None or candidate > best:
                best = candidate
    return best[3] if best is not None else None


def _listed(folder: Path) -> list[str]:
    """The names in ``folder``; none when it does not exist.  One that exists and cannot be listed raises: its
    contents are unknown, not absent (``Path.glob`` would have read it as empty)."""
    try:
        with os.scandir(folder) as entries:
            return [entry.name for entry in entries]
    except (FileNotFoundError, NotADirectoryError):
        return []


def _site_packages(environment: Path) -> list[str]:
    """The names in the environment's site-packages, in the Windows layout or the POSIX one."""
    names = _listed(environment / "Lib" / "site-packages")
    for version in _listed(environment / "lib"):
        if version.startswith("python3"):
            names += _listed(environment / "lib" / version / "site-packages")
    return names


def _installed_version(names: list[str], distribution: str) -> str | None:
    """A distribution's version from its metadata folder among ``names``, or None when it is not installed."""
    stem = distribution.replace("-", "_").lower() + "-"
    for name in names:
        if name.lower().startswith(stem) and name.lower().endswith(".dist-info"):
            return name[len(stem) : -len(".dist-info")]
    return None


def _check_hermes_runtime(
    report: DoctorReport,
    instance: Path,
    config: RuntimeInstanceConfig | None,
    data_directory: Path | None = None,
) -> None:
    """Check the package version and vector dependencies in the environment Hermes manages.

    The inspecting interpreter can differ from that environment. An unreadable environment is reported without
    inferring whether its packages match the installation."""
    if HOSTS[report.host].integration != "provider":
        return
    environment = _hermes_runtime_environment(instance)
    if environment is None:
        return
    try:
        names = _site_packages(environment)
    except OSError:
        # Not readable to this account: unknown, which is no finding either way.
        report.hermes_runtime = {"environment": str(environment), "readable": False}
        record_check(report, "hermes_runtime", "unreadable")
        return
    version = _installed_version(names, "hermes-scope-recall")
    vector = config.vector if config is not None else None
    needs_vectors = vector is not None
    required = ("numpy",)
    if (
        vector is not None
        and data_directory is not None
        and legacy_lancedb_import_pending(data_directory, storage_dir=vector.storage_dir)
    ):
        required = ("numpy", "lancedb", "pyarrow")
    vectors = all(_installed_version(names, name) is not None for name in required)
    report.hermes_runtime = {
        "environment": str(environment),
        "package_version": version,
        "vector_dependencies": vectors,
    }
    if version is None:
        report.capability_gaps.append("hermes_runtime_package_missing")
    elif version != report.expected_package_version:
        report.capability_gaps.append("hermes_runtime_package_mismatch")
    if needs_vectors and not vectors:
        report.capability_gaps.append("hermes_runtime_vector_dependencies_missing")
    healthy = version == report.expected_package_version and (vectors or not needs_vectors)
    record_check(report, "hermes_runtime", "ok" if healthy else "mismatch", version or "")


def _check_vector_dependencies(
    report: DoctorReport,
    probe: dict[str, Any],
    config: RuntimeInstanceConfig | None,
    data_directory: Path | None = None,
) -> None:
    """Report missing vector packages for a configured vector companion.

    Hermes-managed environments are checked separately. A probe without dependency metadata supplies no finding."""
    vector = config.vector if config is not None else None
    if report.hermes_runtime is not None or vector is None:
        return
    found = probe.get("vector_dependencies")
    if not isinstance(found, dict):
        return
    checked = dict(found)
    if data_directory is not None and legacy_lancedb_import_pending(data_directory, storage_dir=vector.storage_dir):
        legacy = probe.get("legacy_lancedb_dependencies")
        if isinstance(legacy, dict):
            checked.update(legacy)
    missing = sorted(name for name, version in checked.items() if not version)
    record_check(report, "vector_dependencies", "missing" if missing else "ok", ",".join(missing))
    if missing:
        report.capability_gaps.append("vector_dependencies_missing")


def _require_absolute(path: Path, name: str) -> Path:
    expanded = path.expanduser()
    if not expanded.is_absolute():
        raise ValueError(f"{name} must be absolute")
    return expanded.resolve()


def _read_control_file(path: Path) -> dict[str, Any] | None:
    """A small JSON object the runtime left beside the store; None when absent.

    A symlink or an oversized file is refused rather than followed: the doctor
    reads whatever sits at a well-known name inside the data directory and must
    not be steered into reading something else.
    """
    if not path.exists():
        return None
    # A shared worker's runtime config lists every scope of the store and passes 64 KB at a few hundred
    # scopes; it is bounded where the shared commands write it.
    limit = _RUNTIME_CONFIG_LIMIT if path.name == "runtime-config.json" else _CONTROL_FILE_LIMIT
    if path.is_symlink() or path.stat().st_size > limit:
        raise ValueError(f"{path.stem}_invalid")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"{path.stem}_invalid")
    return loaded


def probe_python_package(python: Path) -> dict[str, Any]:
    """What the target interpreter imports; empty when it cannot answer cleanly."""
    try:
        result = subprocess.run(
            [str(python), "-I", "-B", str(_PACKAGE_PROBE)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
        found = json.loads(result.stdout) if result.returncode == 0 and len(result.stdout) <= 65536 else None
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return {}
    if not isinstance(found, dict) or found.get("source") not in {"installed", "development"}:
        return {}
    if not all(type(found.get(key)) is str and 0 < len(found[key]) <= 4096 for key in ("version", "path")):
        return {}
    return found


def load_binding(host: HostChoice, instance_root: Path):
    """Load a binding through the same adapter and account checks the host runs.

    When a shared client entry is structurally valid and granted scopes, yet fails ``load_shared_client`` solely
    because ``local_account_id`` is unapproved or belongs to another OS account, return the read-only diagnostic
    binding so ``run_doctor`` can report the store's entry table alongside the account approval gap.
    """
    profile = HOSTS[host]
    if profile.integration == "provider":
        from scope_recall.adapters.hermes.shared_entries import load_binding_for_home

        manifest = load_binding_for_home(instance_root)
        return manifest.to_binding(), manifest.data_directory

    path = _config_path(host, instance_root)
    if profile.workspace_mapping and path.name == profile.local_manifest:
        config = load_codex_config(path)
        return config.to_binding(), config.data_directory
    try:
        config = load_shared_client(instance_root, host, require_capture=False)
        return config.to_binding(), config.data_directory
    except CodexConfigError:
        attachment = read_attachment(instance_root)
        if attachment is None or attachment.host != host:
            raise
        manifest = shared_entry_manifest(attachment.root, attachment.entry_id, hermes_home=instance_root)
        if manifest.entry_host != host or local_account_matches(manifest.local_account_id):
            raise
        scope = HermesRuntimeScope(
            platform=host,
            user_id=LOCAL_USER_ID,
            chat_type="private",
            chat_id=LOCAL_USER_ID,
            thread_id="main",
            agent_identity=manifest.agent_id,
            agent_workspace="default",
            agent_context="primary",
            entry_id=str(manifest.entry_id),
        )
        audience = resolve_granted_audience(manifest, scope)
        if not audience.allowed_scope_ids:
            raise
        if not (manifest.data_directory / "memory.sqlite3").is_file():
            raise
        return manifest.to_binding(), manifest.data_directory


def _ledger_headroom(ledger_path: Path | None, policy: Any, *, auxiliary=None) -> dict[str, Any]:
    """Selected-period usage of each auxiliary-ledger cap, as used/cap plus a ratio.

    Read-only and best-effort: a missing ledger, an unreadable file or a policy
    without caps reports nothing rather than failing the whole doctor run.
    """
    if ledger_path is None or policy is None:
        return {}
    try:
        if not Path(ledger_path).is_file():
            return {}
        period = getattr(policy, "period", "lifetime")
        window = budget_window(policy, time.time_ns()) if period == "monthly" else None
        with closing(connect_readonly_sqlite(Path(ledger_path), timeout=5.0, query_only=False)) as db:
            db.execute("BEGIN")
            prepare_budget_totals(db, policy, readonly=True)
            totals = budget_totals(db, window)
            lifetime = budget_totals(db) if window is not None else totals
            reservations = reservation_headroom(db, policy, window, totals, auxiliary=auxiliary)
    except (sqlite3.Error, OSError, ValueError):
        return {}
    calls, inputs, outputs = totals["requests"], totals["input_tokens"], totals["output_tokens"]
    caps = (
        ("calls", calls, getattr(policy, "total_call_cap", 0)),
        ("input_tokens", inputs, getattr(policy, "total_input_cap", 0)),
        ("output_tokens", outputs, getattr(policy, "total_output_cap", 0)),
    )
    if period == "monthly":
        caps += (("charge_micro_usd", totals["charge_micro_usd"], policy.cap_micro_usd),)
    headroom: dict[str, Any] = {}
    worst = 0.0
    for name, used, cap in caps:
        # None is an uncapped total; report the usage but no ratio, and never let
        # it contribute to the pressure signal. 0 is still a hard stop, and a
        # ratio against it is undefined rather than infinite.
        entry: dict[str, Any] = {"used": used, "cap": None if cap is None else int(cap)}
        if cap is not None and int(cap) > 0:
            ratio = used / int(cap)
            entry["used_ratio"] = round(ratio, 4)
            worst = max(worst, ratio)
        headroom[name] = entry
    headroom["worst_used_ratio"] = round(worst, 4)
    headroom["scope"] = period
    if window is not None:
        headroom.update(
            time_zone=policy.time_zone, window_start_ns=window[0], window_end_ns=window[1], lifetime_usage=lifetime
        )
    headroom.update(reservations)
    route = getattr(auxiliary, "consolidation", None)
    if route is not None and route.kind == "codex_cli":
        from scope_recall.runtime.subscription_budget import SubscriptionBudgetLedger

        try:
            headroom["subscription"] = SubscriptionBudgetLedger(ledger_path, route.subscription_budget).status()
        except (sqlite3.Error, OSError, ValueError):
            headroom["subscription"] = {"status": "unreadable"}
    return headroom


#: Gaps that report a standing configuration choice or a by-design terminal
#: state. They stay visible in ``capability_gaps`` and still raise "attention",
#: but they must not drive "degraded": a status that is permanently degraded
#: carries no signal when something actually breaks.
#: ``worker_capability_unavailable`` fires because the operator declined
#: external consolidation, so the work type is unavailable by configuration.
#: ``vector_threshold_unconfigured`` is vector recall wired without a threshold:
#: recall still answers lexically. Only the built-in space has a default;
#: another space needs its own calibration.
#: ``audience_owner_unverified`` is an owner grant whose user is no owner
#: principal: it grants nothing until the owner approves that user, and only
#: the owner knows whether to.
#: ``local_session_unbound`` is the owner's sessions on a local surface binding
#: no scope: approving the surface gives its memory to everyone who reaches it
#: without logging in, which only the owner can judge.
_NON_ACTIONABLE_GAPS = frozenset(
    {
        "audience_owner_unverified",
        "due_work_unreached",
        "local_session_unbound",
        "owner_words_from_host_request",
        "owner_words_unchecked",
        "owner_words_with_client_reminder",
        "storage_diagnostics_partial",
        "summary_partial",
        "vector_threshold_unconfigured",
        "work_failed_terminal_only",
        "work_needs_review",
        "worker_capability_unavailable",
    }
)


#: The receipt fields the report carries. Anything else in the file (stderr,
#: model output) is arbitrary text and must not reach the doctor's JSON.
_WORKER_STATUS_KEYS = frozenset(
    {
        "status",
        "transcript_replay",
        "installation_id",
        "started_at",
        "finished_at",
        "exit_code",
        "worker_pid",
        "last_success_at",
        "completed",
        "failed",
        "retried",
        "deferred",
        "recovered",
        "daily_queue_used",
        "daily_queue_reserved",
        "daily_queue_completed",
        "capability_gaps",
        "unavailable_work_types",
        "pending_work",
        "failed_work",
        "oldest_pending_at",
        "worker_error",
        "ingress_deferred",
        "ingress_given_up",
        "resident_recall",
    }
)


def _loaded_package_root(report: DoctorReport) -> Path | None:
    """Directory a restart would load the package from.

    With a target interpreter the probe reports ``_version.py``'s path, whose
    parent is the package root. Without one the report carries this module's
    own path instead, which is a level too deep, so the root comes from the
    imported package.
    """
    if report.python_executable and report.package_path:
        return Path(report.package_path).parent
    module_file = getattr(scope_recall, "__file__", None)
    return Path(module_file).resolve().parent if module_file else None


def _check_running_code(report: DoctorReport, data_directory: Path) -> None:
    """Report live processes that are not running the package now on disk.

    The reference version is whatever the *target* interpreter resolves, which
    is the code a restart would actually load; this checker's own version only
    stands in when no target interpreter was given. Failures are swallowed on
    purpose: this is an advisory breadcrumb reader, and a doctor that cannot
    finish because a breadcrumb was malformed would hide every other finding.
    """
    reference = report.package_version or __version__
    try:
        records = live_records(data_directory)
        stale = stale_records(data_directory, disk_version=reference, package_path=_loaded_package_root(report))
    except Exception as exc:  # noqa: BLE001 - advisory only; see docstring.
        record_check(report, "running_code", "unreadable", type(exc).__name__)
        return
    report.running_code = {
        "reference_version": reference,
        "live_processes": [
            {
                "pid": record.pid,
                "version": record.version,
                "host_adapter": record.host_adapter,
                "first_record_at": record.first_record_at,
            }
            for record in records
        ],
        "stale_processes": stale,
    }
    if stale:
        report.capability_gaps.append("stale_process")
        record_check(report, "running_code", "stale", ",".join(str(item["pid"]) for item in stale))
        return
    # An empty list is not a clean bill of health: a host registers when it binds
    # an identity for a session, so one that has started and had no conversation
    # yet is simply not here. Saying "ok" would invite the opposite reading.
    record_check(report, "running_code", "ok" if records else "no_records", str(len(records)))


def _check_host_registration(report: DoctorReport, instance: Path, python_executable: Path | None) -> None:
    report.host_registration_status = check_host_registration(report.host, instance, python_executable)
    hook_trust = HOSTS[report.host].hook_trust
    report.hook_trust_status = "pending" if hook_trust else "unknown"
    record_check(report, "host_registration", report.host_registration_status)
    if report.host_registration_status not in {"registered", "pending"}:
        report.capability_gaps.append("host_registration_incomplete")
    if hook_trust:
        record_check(report, "hook_trust", "pending")


def _check_python_package(report: DoctorReport, python: Path) -> dict[str, Any]:
    """Measure the package the target interpreter loads; returns its probe.

    The interpreter is probed as given: resolving a venv's ``bin/python``
    symlink would probe the base interpreter, which has no venv on its path
    and would report the package missing from an install that is fine.
    """
    python = python.expanduser()
    if not python.is_absolute():
        raise ValueError("python_executable must be absolute")
    if not python.is_file():
        report.capability_gaps.append("python_executable_missing")
        record_check(report, "python_executable", "missing")
        return {}
    report.python_executable = str(python)
    probe = probe_python_package(python)
    if not probe:
        report.capability_gaps.append("python_package_missing")
        record_check(report, "python_package", "missing")
        return {}
    report.package_source = probe["source"]
    report.package_version = probe["version"]
    report.package_path = probe["path"]
    report.package_ok = report.package_version == __version__
    if not report.package_ok:
        report.capability_gaps.append("python_package_version_mismatch")
    if probe.get("distribution_version") not in (None, report.package_version):
        report.package_ok = False
        report.capability_gaps.append("python_package_metadata_mismatch")
    record_check(report, "python_package", "ok" if report.package_ok else "mismatch", report.package_version)
    return probe


def _check_current_package(report: DoctorReport) -> dict[str, Any]:
    """Without a target interpreter the checker's own package is the one under test."""
    report.package_ok = True
    report.package_version = __version__
    report.package_path = str(Path(__file__).resolve())
    location = os.path.normcase(getattr(scope_recall, "__file__", "") or "").replace("\\", "/")
    report.package_source = "installed" if "site-packages" in location or "dist-packages" in location else "development"
    record_check(report, "package", "ok", report.package_source)
    return package_health.package_probe()


def _check_binding(report: DoctorReport, instance: Path):
    """The adapter binding and its data directory; None when the instance has no usable one."""
    config_path = _config_path(report.host, instance)
    if not config_path.is_file():
        report.capability_gaps.append("installation_config_missing")
        record_check(report, "adapter_config", "missing")
        return None
    try:
        binding, data_directory = load_binding(report.host, instance)
    except Exception as exc:  # noqa: BLE001 - a broken binding is a finding, not a crash.
        report.capability_gaps.append(f"binding_invalid:{type(exc).__name__}")
        record_check(report, "adapter_binding", "invalid", type(exc).__name__)
        return None
    report.binding_ok = True
    record_check(report, "adapter_binding", "ok", binding.installation_id)
    if binding.installation_kind == "shared":
        attachment = read_attachment(instance)
        if attachment is not None:
            report.shared_store = {
                "root": str(attachment.root),
                "entry_id": attachment.entry_id,
                "entry_name": attachment.display_name,
            }
        if report.host in HOOK_CLIENT_HOSTS:
            try:
                client = load_shared_client(instance, report.host, require_capture=False)
            except CodexConfigError:
                client = None
            if client is not None and client.audience.capture_scope_id is None:
                record_check(
                    report,
                    "entry_write_access",
                    "read_only",
                    "capture and write grants are revoked; read-only MCP tools remain available",
                )
    return binding, data_directory


def _check_audiences(report: DoctorReport, instance: Path) -> None:
    """Owner grants no session can use: owner_private rows whose user is no owner principal.

    Such a row binds nothing, so every session on its route captures and recalls nothing while the CLI's
    route stays healthy.  Counted by platform, never named by user.
    """
    if HOSTS[report.host].integration != "provider":
        return
    from scope_recall.adapters.hermes.shared_entries import load_binding_for_home

    try:
        manifest = load_binding_for_home(instance)
    except Exception:  # noqa: BLE001 - _check_binding already reported an unusable binding.
        return
    owners = {(item["platform"], item["user_id"]) for item in manifest.owner_principals}
    unverified: dict[str, int] = {}
    for row in manifest.audiences:
        if row.get("kind") == "owner_private" and (row["platform"], row["user_id"]) not in owners:
            unverified[row["platform"]] = unverified.get(row["platform"], 0) + 1
    if unverified:
        # An entry of a shared store keeps its grants in the store's manifest, which apply-install refuses to write.
        approve = (
            "add the owner's own login as an owner principal with scope-recall grants"
            if manifest.entry_id is not None
            else "approve the owner's own desktop or tui login (apply-install --owner-login)"
        )
        report.capability_gaps.append("audience_owner_unverified")
        record_check(
            report,
            "audiences",
            "owner_unverified",
            ",".join(f"{platform}={count}" for platform, count in sorted(unverified.items()))
            + f": owner_private rows whose user is no owner principal grant nothing; {approve} or remove the rows",
        )


_LOCAL_ROUTE_PLATFORMS = frozenset({"cli", *LOCAL_PLATFORMS, *CLIENT_HOSTS})


def _local_account_state(pin: object) -> str:
    """Compare a stored local_account_id against the current OS process without exposing either pin."""
    if pin is None:
        return "unapproved"
    checked = account_pin(pin)
    if checked is None:
        return "malformed"
    try:
        current = current_account_pin()
    except ContractError:
        return "unavailable"
    return "approved" if checked == current else "mismatched"


def _entry_account_state(pin: object, audiences: object) -> str:
    uses_local = isinstance(audiences, (list, tuple)) and any(
        isinstance(row, dict) and row.get("platform") in _LOCAL_ROUTE_PLATFORMS for row in audiences
    )
    if not uses_local and account_pin(pin) is None:
        return "not_applicable"
    return _local_account_state(pin)


def _check_remote_entry(report: DoctorReport, path: Path) -> bool:
    """Report missing project grants and return the entry's owner attestation."""
    try:
        raw = _read_control_file(path)
    except (OSError, ValueError):
        return False
    if raw is None:
        return False
    try:
        roots = parse_remote_project_roots(raw.get("project_roots", []))
    except CodexConfigError:
        roots = ()
    if not roots:
        record_check(
            report,
            "remote_project_roots",
            "unconfigured",
            "No valid project_roots in remote-server.json. "
            "Configure --project-root to verify remote working directories.",
        )
    return raw.get("owner_attested") is True


def _check_local_account(
    report: DoctorReport, instance: Path, binding, data_directory: Path
) -> tuple[dict[str, str], str | None]:
    """Read per-entry local OS account states and grade only the inspected local installation or entry."""
    entry_accounts: dict[str, str] = {}
    active_state: str | None = None
    remote_config = _hermes_data_dir(instance) / "remote-server.json"
    remote_forwarded = remote_config.is_file()
    remote_owner_attested = remote_forwarded and _check_remote_entry(report, remote_config)
    try:
        if binding.installation_kind == "shared":
            payload = read_shared_payload(data_directory)
            corrupt_entries = 0
            for record in payload["entries"]:
                try:
                    entry_accounts[record["entry_id"]] = _entry_account_state(
                        record.get("local_account_id"), record.get("audiences")
                    )
                except Exception:  # noqa: BLE001 - one malformed entry does not mask other entries' account state
                    corrupt_entries += 1
            if corrupt_entries:
                report.capability_gaps.append("shared_entry_account_unreadable")
                record_check(
                    report,
                    "shared_entry_accounts",
                    "corrupted",
                    f"{corrupt_entries} entry record(s) in shared.json have unreadable account metadata",
                )
            active_id = report.shared_store.get("entry_id")
            if active_id in entry_accounts and (not remote_forwarded or remote_owner_attested):
                active_state = entry_accounts[active_id]
        elif HOSTS[report.host].integration == "provider":
            from scope_recall.adapters.hermes.shared_entries import load_binding_for_home

            manifest = load_binding_for_home(instance)
            state = _entry_account_state(manifest.local_account_id, manifest.audiences)
            entry_accounts = {"local": state}
            if not remote_forwarded:
                active_state = state
        elif HOSTS[report.host].workspace_mapping:
            config = load_codex_config(_config_path(report.host, instance))
            state = _local_account_state(config.local_account_id)
            entry_accounts = {"local": state}
            active_state = state
    except Exception:  # noqa: BLE001 - synthetic or broken manifests do not mask store diagnostics.
        return {}, None

    if active_state == "unapproved":
        report.capability_gaps.append("local_account_unapproved")
        record_check(
            report,
            "local_account",
            "unapproved",
            f"approve this OS account with scope-recall approve-local-account --host {report.host} "
            "--instance-root <home> --yes, then start a new backend session",
        )
    elif active_state in {"mismatched", "unavailable"}:
        report.capability_gaps.append("local_account_mismatch")
        record_check(
            report,
            "local_account",
            active_state,
            "local routes are approved for another OS account; start host sessions from that account",
        )
    elif active_state == "approved":
        record_check(report, "local_account", "approved")
    return entry_accounts, active_state


def _local_session_detail(item: dict[str, Any], *, entry: str, account_state: str | None) -> str:
    gaps = item["gaps"]
    if "capability_gap:local_account_binding" in gaps and account_state == "approved":
        hint = (
            "the local account is approved on disk; start a new backend session so the running process loads "
            "the updated approval"
        )
    else:
        hint = unbound_session_hint(item["platform"], LOCAL_USER_ID, shared_entry=bool(entry), gaps=gaps)
    return (
        f"{item['platform']}: the owner's sessions there bind no memory scope since {item['since']} "
        f"({', '.join(gaps)}): {hint}"
    )


def _check_local_sessions(report: DoctorReport, data_directory: Path, *, account_state: str | None = None) -> None:
    """The owner's local sessions a live Hermes process bound to no scope (``adapters/hermes/unbound_sessions``).

    Such a session captures and recalls nothing, and the host shows no one the line the adapter writes in its log.
    Named by surface, never by who spoke.
    """
    if HOSTS[report.host].integration != "provider":
        return
    entry = report.shared_store.get("entry_id", "")
    unbound = owner_sessions_unbound(data_directory, entry_id=entry)
    if not unbound:
        return
    report.capability_gaps.append("local_session_unbound")
    record_check(
        report,
        "local_sessions",
        "unbound",
        "; ".join(_local_session_detail(item, entry=entry, account_state=account_state) for item in unbound),
    )


def _serves(worker, binding) -> bool:
    """Whether the autostart's worker is the one for this binding.

    A local store's worker binds exactly what the host does.  A shared store's
    one worker binds every scope of the store, so an entry's are among them.
    """
    if binding.installation_kind != "shared":
        return worker == binding
    return (
        worker.installation_kind,
        worker.installation_id,
        worker.agent_id,
        worker.test_mode,
        worker.data_directory.resolve(),
    ) == (
        binding.installation_kind,
        binding.installation_id,
        binding.agent_id,
        binding.test_mode,
        binding.data_directory.resolve(),
    ) and binding.scope_ids <= worker.scope_ids


def _check_transcript_replay(report: DoctorReport, states: object) -> None:
    """Show content-free ledger outcomes beside the worker's ordinary queue status."""
    if not isinstance(states, dict):
        return

    def count(name):
        return states.get(name, 0) if type(states.get(name, 0)) is int else 0

    if count("given_up") or count("stopped"):
        record_check(
            report,
            "transcript_replay",
            "blocked",
            (
                "Ledger capture stopped; retry-failures --apply reopens given-up and denied checkpoints after repair. "
                "Invalid input must be corrected at the source."
            ),
        )
    elif count("deferred") or count("ready"):
        record_check(
            report, "transcript_replay", "pending", "The worker retains the ledger checkpoint for a later pass."
        )
    else:
        record_check(report, "transcript_replay", "caught_up", "The last bounded ledger pass completed.")


def _check_worker_status(report: DoctorReport, binding, data_directory: Path) -> None:
    """The worker's last receipt, when it left one for this binding."""
    try:
        status = _read_control_file(data_directory / "runtime-worker-status.json")
        if status is None:
            return
        if status.get("installation_id") != binding.installation_id:
            raise ValueError("worker_status_binding_mismatch")
    except (OSError, ValueError):
        report.capability_gaps.append("worker_status_unreadable")
        return
    report.worker_status = {key: value for key, value in status.items() if key in _WORKER_STATUS_KEYS}
    # Exit 75 with status busy indicates contention: another writer holds the store or another pass holds the
    # worker lock.  The supervisor retries after a pause; only other nonzero exits count as worker failures.
    if status.get("exit_code", 0) != 0 and not (status.get("exit_code") == 75 and status.get("status") == "busy"):
        report.capability_gaps.append("worker_last_exit_failed")
    if report.pending_work and status.get("unavailable_work_types"):
        report.capability_gaps.append("worker_capability_unavailable")

    _check_transcript_replay(report, status.get("transcript_replay"))


#: Passes in a row that may leave a work type the config enables unavailable before the doctor says so.  One
#: pass can miss its port for a passing reason; three with the work still queued are a pattern.
UNAVAILABLE_PASSES_REPORTED = 3


def _check_unavailable_work(report: DoctorReport, path: Path, control: dict[str, Any]) -> None:
    """Each work type one audience's supervisor recorded as unavailable for ``UNAVAILABLE_PASSES_REPORTED`` passes
    in a row or more (``runtime/scheduling.py`` ``_unavailable_streaks``).

    The audience is named by its control file's key, because its scope ids carry chat and account ids.  Raises
    ``ValueError`` for a record that is not the shape the supervisor writes.
    """
    streaks = control.get("unavailable_streaks", {})
    if not isinstance(streaks, dict):
        raise ValueError("supervisor_streaks_invalid")
    key = path.stem.removeprefix("runtime-supervisor-")
    for kind, entry in streaks.items():
        if not isinstance(entry, dict) or type(entry.get("passes")) is not int:
            raise ValueError("supervisor_streak_invalid")
        if entry["passes"] < UNAVAILABLE_PASSES_REPORTED:
            continue
        detail = _unavailable_detail(entry)
        gap = f"work_type_unavailable:{kind}"
        if gap not in report.capability_gaps:
            report.capability_gaps.append(gap)
        record_check(report, "unavailable_work", "stalled", f"supervisor {key}: {kind} {detail}")


def _unavailable_detail(entry: dict[str, Any]) -> str:
    """The run of passes one entry records, in one bounded line.

    Raises ``ValueError`` for a field of another shape: the record is the supervisor's, and what else a file at its
    name holds is not reported as if the supervisor had written it.
    """
    since, last_at, worker_error = entry.get("since"), entry.get("last_at"), entry.get("worker_error", "")
    gaps, codes = entry.get("capability_gaps", []), entry.get("error_codes", [])
    lists_ok = all(isinstance(values, list) and all(isinstance(v, str) for v in values) for values in (gaps, codes))
    if not (lists_ok and isinstance(since, str) and isinstance(last_at, str) and isinstance(worker_error, str)):
        raise ValueError("supervisor_streak_invalid")
    reasons = [reason[:200] for reason in (*gaps[:16], *codes[:4], *([worker_error] if worker_error else []))]
    return (
        f"could not run in {entry['passes']} passes in a row, from {since[:40]} to {last_at[:40]}; "
        f"last pass: {', '.join(reasons) or 'no reason recorded'}"
    )


def _check_supervisor(report: DoctorReport, data_directory: Path) -> None:
    """Whether the loop that drains the queue is still accepting wakes.

    A supervisor stands down after consecutive hard worker failures, not one, and
    stays down until the next autostart wake; nothing else says so, and a stopped
    loop leaves its queue waiting.  Either state is reported here: a loop that stood down
    is a finding, and so is one that is limping.  The state is the newest supervisor's; the
    work each audience's passes kept leaving unavailable is read from every file, and one
    file that cannot be read does not hide the others.
    """
    newest: dict[str, Any] | None = None
    try:
        for path in sorted(data_directory.glob("runtime-supervisor-*.json")):
            try:
                control = _read_control_file(path)
            except (OSError, ValueError):
                if "supervisor_state_unreadable" not in report.capability_gaps:
                    report.capability_gaps.append("supervisor_state_unreadable")
                continue
            if control is not None:
                try:
                    _check_unavailable_work(report, path, control)
                except (ValueError, TypeError):
                    if "supervisor_state_unreadable" not in report.capability_gaps:
                        report.capability_gaps.append("supervisor_state_unreadable")
            if control is None or control.get("finished_at") is not None and control.get("state") == "paused":
                continue  # An operator pause is not a failure.
            if newest is None or str(control.get("started_at") or "") > str(newest.get("started_at") or ""):
                newest = control
    except (OSError, ValueError):
        report.capability_gaps.append("supervisor_state_unreadable")
        return
    if newest is None:
        return
    state = str(newest.get("state") or "")
    exit_code = newest.get("exit_code")
    failures = newest.get("worker_failures") or 0
    record_check(report, "supervisor", state or "unknown", f"drains={newest.get('drains')} failures={failures}")
    if state == "failed":
        report.capability_gaps.append(f"supervisor_stood_down:{exit_code if exit_code is not None else 'unknown'}")
    elif failures:
        report.capability_gaps.append(f"worker_failures:{int(failures)}")


def _probe_timer_python(timer_python: object) -> dict[str, Any]:
    """Inspect an operator timer's registered interpreter, using in-process metadata when it is ``sys.executable``."""
    if not (isinstance(timer_python, str) and Path(timer_python).is_absolute() and Path(timer_python).is_file()):
        return {}
    path = Path(timer_python)
    if os.path.normcase(os.path.abspath(path)) == os.path.normcase(os.path.abspath(sys.executable)):
        return package_health.package_probe()
    return probe_python_package(path)


#: Grace period (two missed 5-minute POSIX wake intervals) before flagging an enabled ``operator_timer`` with no wakes.
_AUTOSTART_NEVER_WOKEN_GRACE_SECONDS = 600.0


def _check_autostart_env(report: DoctorReport, runtime_config, control: dict[str, Any]) -> None:
    """Flag unforwarded keys in ``env_file`` by name only (never values).

    Unrelated host app keys in a shared ``.env`` stay informational in ``checks``; only ignored
    ``SCOPE_RECALL_*`` keys raise an actionable ``capability_gap`` so shared env files do not
    mark healthy stores as degraded.
    """
    from scope_recall.runtime.worker_entry import _validate_env_allow, inspect_env_file_keys

    raw_allow = control.get("env_allow")
    if raw_allow is not None:
        if not isinstance(raw_allow, list):
            report.capability_gaps.append("autostart_env_allow_invalid")
            record_check(report, "autostart_env", "invalid", "env_allow must be a list of environment variable names")
            return
        try:
            _validate_env_allow(raw_allow)
        except ValueError:
            report.capability_gaps.append("autostart_env_allow_invalid")
            record_check(report, "autostart_env", "invalid", "env_allow contains an invalid or forbidden variable name")
            return
    if not control.get("env_file"):
        return
    allowed = tuple(raw_allow or ())
    try:
        ignored = inspect_env_file_keys(runtime_config, control.get("env_file"), allowed_names=allowed)
    except (OSError, UnicodeError, ValueError) as exc:
        report.capability_gaps.append("autostart_env_unreadable")
        record_check(report, "autostart_env", "unreadable", type(exc).__name__)
        return
    if not ignored:
        return
    if any(key.startswith("SCOPE_RECALL_") for key in ignored):
        report.capability_gaps.append("autostart_env_keys_ignored")
    record_check(
        report,
        "autostart_env",
        "keys_ignored",
        f"ignored keys in env_file: {', '.join(ignored)}; pass --env-allow to forward explicit keys",
    )


def _check_posix_autostart(
    report: DoctorReport, control: dict[str, Any], control_file: Path, data_directory: Path, registration: str
) -> None:
    """Verify the registered interpreter, version, and wake activity for a POSIX autostart control file."""
    timer_probe = _probe_timer_python(control.get("python_executable"))
    expected_version = report.package_version or __version__
    if not timer_probe:
        report.autostart_status = f"{registration}_python_invalid"
        report.capability_gaps.append("autostart_python_invalid")
        record_check(
            report,
            "autostart",
            "python_invalid",
            "the operator timer's registered python_executable cannot import scope_recall; "
            "re-run scope-recall autostart plan or enable with the active environment's --python",
        )
        return
    if timer_probe["version"] != expected_version:
        report.autostart_status = f"{registration}_version_mismatch"
        report.capability_gaps.append("autostart_package_version_mismatch")
        record_check(
            report,
            "autostart",
            "version_mismatch",
            f"operator timer imports {timer_probe['version']}, expected {expected_version}",
        )
        return
    autostart_status_file = data_directory / "runtime-autostart-status.json"
    if (
        not autostart_status_file.exists()
        and (time.time() - control_file.stat().st_mtime) >= _AUTOSTART_NEVER_WOKEN_GRACE_SECONDS
    ):
        report.autostart_status = f"{registration}_never_woken"
        report.capability_gaps.append("autostart_never_woken")
        record_check(
            report,
            "autostart",
            "never_woken",
            f"autostart control is enabled under {registration}, but no wake has ever run; "
            "install a timer with scope-recall autostart enable --install or call "
            "resume_tick/resume_entry from the host",
        )
        return
    report.autostart_status = registration


def _check_autostart(report: DoctorReport, binding, data_directory: Path) -> float | None:
    """Autostart registration, plus the budget state its runtime config points at.

    Returns the configured supervisor wake interval for the stall window, or
    None when autostart is absent or its config could not be read.
    """
    from scope_recall.runtime.scheduling import read_control
    from scope_recall.runtime.worker_entry import load_config

    wake_seconds: float | None = None
    try:
        control_file = data_directory / "runtime-autostart.json"
        entry = _read_control_file(control_file)
        if entry is None:
            return None
        runtime_config = load_config(entry["config_path"])
        if not _serves(runtime_config.binding, binding):
            raise ValueError("autostart_binding")
        wake_seconds = float(getattr(runtime_config, "supervisor_seconds", 0) or 0) or None
        aux = getattr(runtime_config, "auxiliary", None)
        if aux is not None:
            ledger = getattr(aux, "ledger_path", None)
            report.ledger_headroom = _ledger_headroom(ledger, getattr(aux, "budget", None), auxiliary=aux)
            report.capability_gaps.extend(provider_refusals(ledger))
            report.capability_gaps.extend(pre_request_refusals(aux))
        control = read_control(runtime_config)
        if control is None:
            return wake_seconds
        _check_autostart_env(report, runtime_config, control)
        registration = control.get("registration")
        if not control["enabled"]:
            report.autostart_status = "paused"
        elif registration in {"operator_timer", "systemd_user", "crontab", "launchd"}:
            _check_posix_autostart(report, control, control_file, data_directory, str(registration))
        elif os.name != "nt":
            report.autostart_status = "unsupported_platform"
        else:
            query = subprocess.run(
                ["schtasks.exe", "/Query", "/TN", control["task_name"], "/XML"], capture_output=True, timeout=15
            )
            report.autostart_status = "registered" if query.returncode == 0 else "registration_missing"
            if query.returncode:
                report.capability_gaps.append("autostart_registration_missing")
    except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired):
        report.autostart_status = "invalid"
        report.capability_gaps.append("autostart_configuration_invalid")
    return wake_seconds


def _runtime_config(data_directory: Path):
    """The instance's runtime-config.json as the worker loads it, or ``None``.

    An unusable file is ``None`` here; ``_check_vector_threshold`` names it.
    """
    try:
        raw = _read_control_file(data_directory / "runtime-config.json")
        return None if raw is None else RuntimeInstanceConfig.from_mapping(raw)
    except Exception:  # noqa: BLE001 - reporting must not fail the report.
        return None


def _entry_runtime_config(instance: Path, data_directory: Path):
    """The runtime config the entry's own processes load, or ``None``: an attached entry's beside its pointer (the
    store's directory holds the shared worker's, which an entry with routes of its own, or none, does not load),
    else the one beside its store.  What the entry's interpreter needs is read against this one."""
    pointer = _hermes_data_dir(instance) / "attachment.json"
    return _runtime_config(pointer.parent if pointer.is_file() else data_directory)


def _check_vector_threshold(
    report: DoctorReport, binding, data_directory: Path, *, instance: Path | None = None
) -> None:
    """Report recall's built-in default or configured floor without changing configuration."""
    attached = instance is not None and (_hermes_data_dir(instance) / "attachment.json").is_file()
    entry_file = _hermes_data_dir(instance) / "runtime-config.json" if attached and instance is not None else None
    config_file = (
        entry_file if entry_file is not None and entry_file.exists() else data_directory / "runtime-config.json"
    )
    try:
        raw = _read_control_file(config_file)
        config = None if raw is None else RuntimeInstanceConfig.from_mapping(raw)
    except Exception as exc:  # noqa: BLE001 - an unusable config is a finding, not a crash.
        record_check(report, "vector_threshold", "invalid", type(exc).__name__)
        return
    shared_store_config = (
        attached
        and config is not None
        and config_file != entry_file
        and config.binding.installation_kind == "shared"
        and config.binding.installation_id == binding.installation_id
        and config.binding.data_directory.resolve() == data_directory.resolve()
        and config.binding.test_mode == binding.test_mode
    )
    auxiliary = getattr(config, "auxiliary", None)
    if (
        config is None
        or (not bindings_match(binding, config.binding) and not shared_store_config)
        or config.vector is None
        or auxiliary is None
        or auxiliary.external_embedding is not True
        or auxiliary.embedding is None
    ):
        return
    policy = RecallPolicy(
        vector_threshold=config.vector_threshold, embedding_space_id=embedding_space_id(config.embedding_space())
    )
    if policy.vector_threshold is not None:
        state = "default" if config.vector_threshold is None else "configured"
        record_check(report, "vector_threshold", state, str(policy.vector_threshold))
        return
    model = str(config.embedding_space()["model"])[:64]
    report.capability_gaps.append("vector_threshold_unconfigured")
    record_check(
        report,
        "vector_threshold",
        "unconfigured",
        f"runtime-config.json configures vector recall with embedding model {model} but no "
        "vector_threshold; every vector hit is refused as vector_threshold_unconfigured and recall "
        "is lexical only until a threshold calibrated for this model is set",
    )


def _classify_status(report: DoctorReport) -> None:
    """degraded: something an operator must act on; attention: worth a look; ok."""
    if report.capture_inbox_blocked:
        report.capability_gaps.append("capture_ingress_blocked")
    actionable = [gap for gap in report.capability_gaps if gap not in _NON_ACTIONABLE_GAPS]
    attention = (
        report.failed_work
        or report.capture_inbox
        or any(report.extraction_outcomes.get(k) for k in ("partial", "source_only"))
        or any(gap in _NON_ACTIONABLE_GAPS for gap in report.capability_gaps)
    )
    report.status = "degraded" if actionable else ("attention" if attention else "ok")


def _check_capture_authorization(report: DoctorReport, instance: Path, binding) -> None:
    """Report unsafe local grant metadata without changing the owner's authorization."""
    if not HOSTS[report.host].workspace_mapping or binding.installation_kind != "local":
        return
    from scope_recall.adapters.clients.ledger_state import authorization_problem

    config = load_codex_config(instance / "codex-installation.json")
    reason = authorization_problem(config)
    if reason is not None:
        report.capability_gaps.append("capture_authorization_invalid")
        record_check(
            report,
            "capture_authorization",
            "blocked",
            reason + "; automatic replay is stopped. Re-run the trusted installer for this instance to "
            "authorize only future capture from the current time, or restore valid authorization state "
            "from a trusted backup of this database. Do not infer an earlier grant.",
        )


def _check_local_reranker(report: DoctorReport, data_directory: Path) -> None:
    """Report optional reranker availability without changing the store's health classification."""
    from scope_recall.runtime.local_reranker import (
        LocalRerankerError,
        local_reranker_quick_status,
        resolve_shared_model_dir,
    )

    try:
        status = local_reranker_quick_status(resolve_shared_model_dir(data_directory))
    except LocalRerankerError as exc:
        status = exc.code
    except OSError:
        status = "local_reranker_cache_unreadable"
    record_check(report, "local_reranker", "ok" if status == "ready" else "skipped", status)


def run_doctor(
    *,
    host: str,
    instance_root: Path | str,
    python_executable: Path | str | None = None,
    recall_request_id: str | None = None,
    project_root: Path | str | None = None,
) -> DoctorReport:
    """Report host package, binding, registration and store health without applying repairs."""
    if host not in ENTRY_HOSTS:
        raise ValueError("host must be one of " + ", ".join(ENTRY_HOSTS))
    instance = _require_absolute(Path(instance_root), "instance_root")
    python = Path(python_executable) if python_executable is not None else None
    # Imported here: both read sibling packages (runtime budgets, the Codex adapter's config), and
    # importing them with the module would make ``maintenance`` unimportable as a top-level package.
    from .doctor_recall import check_recall_log
    from .setup_projects import project_suggestions
    from .setup_workload import recommended_workload

    report = DoctorReport(host=host, status="degraded")
    report.host_memory = inspect_host_memory(host, instance, project=Path(project_root or Path.cwd()))
    report.model_workload_per_100_turns = recommended_workload()
    if HOSTS[host].workspace_mapping:
        report.project_copy_suggestions = project_suggestions(instance, Path(project_root or Path.cwd()))

    _check_host_registration(report, instance, python)
    probe = _check_current_package(report) if python is None else _check_python_package(report, python)
    # Applied before the binding so an instance that cannot even be bound still
    # gets these, and again after the live breadcrumbs exist for version_mismatch.
    package_health.apply_package_health(report, instance, probe)
    bound = _check_binding(report, instance)
    if bound is None:
        return report
    binding, data_directory = bound
    _check_audiences(report, instance)
    entry_accounts, active_account_state = _check_local_account(report, instance, binding, data_directory)
    report.memory_import = read_progress(data_directory)
    _check_local_sessions(report, data_directory, account_state=active_account_state)
    _check_running_code(report, data_directory)
    package_health.apply_package_health(report, instance, probe)
    check_runtime_config_present(report, data_directory)
    _check_vector_threshold(report, binding, data_directory, instance=instance)
    _check_local_reranker(report, data_directory)

    readable = check_storage(report, binding, data_directory)
    if entry_accounts:
        for entry in report.entries:
            if entry["id"] in entry_accounts:
                entry["local_account"] = entry_accounts[entry["id"]]
    check_recall_log(report, binding, request_id=recall_request_id)
    config = _runtime_config(data_directory)
    entry_config = _entry_runtime_config(instance, data_directory)
    bound_entry_dir = (
        data_directory if entry_config is not None and bindings_match(binding, entry_config.binding) else None
    )
    _check_hermes_runtime(report, instance, entry_config, bound_entry_dir)
    _check_vector_dependencies(report, probe, entry_config, bound_entry_dir)
    check_vector_store(report, entry_config or config, binding)
    check_footprint(report, data_directory, config)
    if readable:
        _check_capture_authorization(report, instance, binding)
        _check_worker_status(report, binding, data_directory)
        wake_seconds = _check_autostart(report, binding, data_directory)
        _check_supervisor(report, data_directory)
        check_schema(report)
        check_backlog(report, wake_seconds)
        check_embedding_health(report, config)
        check_embedding_respace(report, config)
        check_unreached(report, config)
        check_candidates(report)
        check_model_output(report)
        check_ledger(report)
        check_owner_words(report, host, data_directory, report.shared_store.get("entry_id"))
        check_deletion_mirror(report, data_directory)
        _classify_status(report)
    check_index(report, data_directory, store_readable=readable, config=config)
    return report
