"""Reviewable periodic wake for one bound runtime: a Windows logon/5-minute task, or elsewhere the same wake for the
operator's own timer (systemd or cron) to run."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from datetime import UTC, datetime, timedelta
from pathlib import Path

from scope_recall.core.installation_copy import copy_task_name, installation_copy_id
from scope_recall.core.storage import SQLiteStorage
from scope_recall.runtime.scheduling import control_path, read_control
from scope_recall.runtime.worker_entry import (
    _is_reparse_point,
    _validate_env_allow,
    inspect_env_file_keys,
    load_config,
    write_worker_metadata,
)

from .windows_wake import wake_command

#: How the wake runs outside Windows: from the operator's timer unless opted in with ``--install``.
OPERATOR_TIMER = "operator_timer"
SYSTEMD_USER_TIMER = "systemd_user"
CRONTAB_TIMER = "crontab"
_POSIX_REGISTRATIONS = frozenset({OPERATOR_TIMER, SYSTEMD_USER_TIMER, CRONTAB_TIMER})
_TIMER_FIELDS = ("wake_command", "systemd_service", "systemd_timer", "cron")
_PLAN_ONLY_FIELDS = (*_TIMER_FIELDS, "ignored_env_keys")


def _windows() -> bool:
    return os.name == "nt"


def _posix_wake(name: str, config_path: Path, python: Path) -> dict:
    """The wake as a command, and as a systemd user timer and a crontab line running it every 5 minutes.  It needs
    no working directory: its paths are absolute, and the worker it launches sets its own."""
    # A line break ends a unit's line and a crontab's, and cron reads a backslash before ``%`` as its own escape: no
    # path holding either can be written so that both read it back.
    if any(character in str(path) or "\\%" in str(path) for path in (config_path, python) for character in "\r\n\x00"):
        raise ValueError("autostart_path_unsupported")
    command = [str(python), "-I", "-B", "-m", "scope_recall.runtime.resume_entry", "--config", str(config_path)]
    line = shlex.join(command)
    # The wake launches a detached worker and exits at once.  With the default ``KillMode=control-group`` systemd
    # would end the worker with the unit, and a oneshot has no start timeout of its own (the Windows task allows a
    # minute).  In ``ExecStart`` a backslash is an escape and ``%`` a specifier, and ``$`` a variable in the arguments
    # but not in the program's path; ``%`` is a line break in a crontab.
    program, *arguments = (shlex.quote(word).replace("\\", "\\\\").replace("%", "%%") for word in command)
    executed = " ".join([program, *(word.replace("$", "$$") for word in arguments)])
    service = (
        f"[Unit]\nDescription=Scope Recall wake ({name})\n\n[Service]\nType=oneshot\nKillMode=process\n"
        f"TimeoutStartSec=120\nExecStart={executed}\n"
    )
    timer = (
        f"[Unit]\nDescription=Scope Recall wake every 5 minutes ({name})\n\n[Timer]\nOnBootSec=1min\n"
        "OnUnitActiveSec=5min\n\n[Install]\nWantedBy=timers.target\n"
    )
    # The wake prints a line each run; from cron it would be mailed every 5 minutes.
    cron = f"*/5 * * * * {line} >/dev/null 2>&1".replace("%", "\\%")
    return dict(wake_command=command, systemd_service=service, systemd_timer=timer, cron=cron)


def _normalize_env_allow(raw) -> list[str]:
    """Flatten repeatable/comma-separated ``--env-allow`` values and validate every key name."""
    if not raw:
        return []
    tokens: list[str] = []
    for entry in raw:
        if type(entry) is not str:
            raise ValueError("autostart_env_allow_invalid")
        parts = [part.strip() for part in entry.split(",")]
        if not parts or any(not part for part in parts):
            raise ValueError("autostart_env_allow_invalid")
        tokens.extend(parts)
    return sorted(_validate_env_allow(tokens))


def _inherit_env_settings(
    previous: dict[str, object] | None,
    env_file: str | os.PathLike[str] | None,
    env_allow,
) -> tuple[str | os.PathLike[str] | None, object]:
    """Preserve saved ``env_file`` and ``env_allow`` across pause/re-enable when ``--env-file`` is omitted.

    An explicit empty string clears the saved env file (and its allowlist) rather than inheriting it.
    """
    if env_file is not None or previous is None:
        return env_file, env_allow
    saved_env = previous.get("env_file")
    if not isinstance(saved_env, str) or not saved_env:
        return env_file, env_allow
    if env_allow == ():
        saved_allow = previous.get("env_allow")
        if isinstance(saved_allow, list) and saved_allow:
            return saved_env, saved_allow
    return saved_env, env_allow


def plan(config_path, python_executable, *, user_id, env_file=None, env_allow=()):
    config_path, python = Path(config_path), Path(python_executable)
    if not config_path.is_absolute() or not python.is_absolute() or not python.is_file():
        raise ValueError("autostart_absolute_paths_required")
    config = load_config(config_path)
    if config_path.resolve().parent != config.binding.data_directory.resolve():
        raise ValueError("autostart_config_outside_binding")

    with SQLiteStorage(config.binding).read(config.context()) as tx:
        tx.status()
    previous = read_control(config)
    env_file, env_allow = _inherit_env_settings(previous, env_file, env_allow)
    allowed = _normalize_env_allow(env_allow)
    resolved_env: str | None = None
    ignored: list[str] = []
    if env_file:
        env_path = Path(env_file)
        if not env_path.is_absolute() or not env_path.exists():
            raise ValueError("autostart_environment_missing")
        if any(_is_reparse_point(part) for part in (env_path, *env_path.parents)) or not env_path.is_file():
            raise ValueError("autostart_environment_invalid")
        resolved_env = str(env_path.resolve())
        ignored = list(inspect_env_file_keys(config, resolved_env, allowed_names=allowed))
    copy_id = installation_copy_id(config.binding.data_directory, config.binding.installation_id)
    # Keep an already registered task's name when binding legacy control to its
    # copy identity; a fresh recovery has no registration to inherit.
    name = previous["task_name"] if previous is not None else copy_task_name(copy_id)
    recorded: dict[str, object] = dict(
        installation_id=config.binding.installation_id,
        copy_id=copy_id,
        enabled=True,
        task_name=name,
        # The interpreter is recorded as given: the task must start the
        # venv launcher, not the base interpreter its symlink points at.
        config_path=str(config_path.resolve()),
        python_executable=str(python),
        env_file=resolved_env,
    )
    if allowed:
        recorded["env_allow"] = allowed
    extra = {"ignored_env_keys": ignored} if ignored else {}
    if not _windows():
        # No task to register and no principal to run it as: the operator's timer runs the wake as its own user.
        return dict(
            recorded,
            trigger="every_5_minutes_from_the_operator_timer",
            registration=OPERATOR_TIMER,
            **_posix_wake(name, config_path.resolve(), python),
            **extra,
        )
    if not user_id or any(c in user_id for c in "\r\n\x00"):
        raise ValueError("autostart_user_required")
    namespace = "http://schemas.microsoft.com/windows/2004/02/mit/task"
    ET.register_namespace("", namespace)

    def node(parent, tag, text=None, **attrs):
        elem = ET.SubElement(parent, "{" + namespace + "}" + tag, attrs)
        elem.text = text
        return elem

    task = ET.Element("{" + namespace + "}Task", version="1.2")
    triggers = node(task, "Triggers")
    logon = node(triggers, "LogonTrigger")
    node(logon, "Enabled", "true")
    node(logon, "UserId", user_id)
    timer = node(triggers, "TimeTrigger")
    repeat = node(timer, "Repetition")
    node(repeat, "Interval", "PT5M")
    node(repeat, "StopAtDurationEnd", "false")
    node(timer, "StartBoundary", (datetime.now(UTC) + timedelta(minutes=1)).isoformat(timespec="seconds"))
    node(timer, "Enabled", "true")
    principal = node(node(task, "Principals"), "Principal", id="Author")
    node(principal, "UserId", user_id)
    node(principal, "LogonType", "InteractiveToken")
    node(principal, "RunLevel", "LeastPrivilege")
    settings = node(task, "Settings")
    for key, value in (
        ("MultipleInstancesPolicy", "IgnoreNew"),
        ("DisallowStartIfOnBatteries", "false"),
        ("StopIfGoingOnBatteries", "false"),
        ("StartWhenAvailable", "true"),
        ("Enabled", "true"),
        ("Hidden", "true"),
        ("ExecutionTimeLimit", "PT1M"),
    ):
        node(settings, key, value)
    action = node(node(task, "Actions", Context="Author"), "Exec")
    # A uv pythonw redirector can itself be a console binary. Hidden task
    # metadata does not stop that first process from allocating a window.
    executable, *arguments = wake_command(python, config_path.resolve())
    node(action, "Command", executable)
    node(action, "Arguments", subprocess.list2cmdline(arguments))
    node(action, "WorkingDirectory", str(config.binding.data_directory))
    return dict(
        recorded,
        trigger="user_logon_and_every_5_minutes",
        xml=ET.tostring(task, encoding="unicode"),
        **extra,
    )


def _systemd_user_dir() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME")
    root = Path(base) if base and Path(base).is_absolute() else Path.home() / ".config"
    return root / "systemd" / "user"


def _systemd_unit_base(task_name: str) -> str:
    return task_name.lower()


def _crontab_marker(task_name: str) -> str:
    return f"# scope-recall:{task_name}"


def _has_systemd_user() -> bool:
    if not shutil.which("systemctl"):
        return False
    try:
        probe = subprocess.run(["systemctl", "--user", "show-environment"], capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return probe.returncode == 0


def _install_systemd_user(prepared: dict) -> dict:
    unit_dir = _systemd_user_dir()
    if any(_is_reparse_point(part) for part in (unit_dir, *unit_dir.parents)):
        raise ValueError("autostart_registration_failed")
    unit_dir.mkdir(parents=True, exist_ok=True)
    unit_base = _systemd_unit_base(prepared["task_name"])
    service_path = unit_dir / f"{unit_base}.service"
    timer_path = unit_dir / f"{unit_base}.timer"
    if _is_reparse_point(service_path) or _is_reparse_point(timer_path):
        raise ValueError("autostart_registration_failed")
    service_path.write_text(prepared["systemd_service"], encoding="utf-8")
    timer_path.write_text(prepared["systemd_timer"], encoding="utf-8")
    commands = (
        ["systemctl", "--user", "daemon-reload"],
        ["systemctl", "--user", "enable", "--now", "--", f"{unit_base}.timer"],
    )
    for cmd in commands:
        try:
            result = subprocess.run(cmd, capture_output=True, timeout=15)
        except (OSError, subprocess.TimeoutExpired) as exc:
            timer_path.unlink(missing_ok=True)
            service_path.unlink(missing_ok=True)
            raise ValueError("autostart_registration_failed") from exc
        if result.returncode != 0:
            timer_path.unlink(missing_ok=True)
            service_path.unlink(missing_ok=True)
            raise ValueError("autostart_registration_failed")
    return {
        "registration": SYSTEMD_USER_TIMER,
        "systemd_unit": f"{unit_base}.timer",
        "systemd_unit_dir": str(unit_dir),
    }


def _install_crontab(prepared: dict) -> dict:
    try:
        listing = subprocess.run(["crontab", "-l"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError("autostart_registration_failed") from exc
    if listing.returncode != 0:
        stderr = (listing.stderr or "").lower()
        if "no crontab" not in stderr:
            raise ValueError("autostart_registration_failed")
        existing_lines: list[str] = []
    else:
        existing_lines = listing.stdout.splitlines()
    marker = _crontab_marker(prepared["task_name"])
    kept = [line for line in existing_lines if not line.rstrip().endswith(marker)]
    kept.append(f"{prepared['cron']}  {marker}")
    updated = "\n".join(kept).rstrip("\n") + "\n"
    try:
        written = subprocess.run(["crontab", "-"], input=updated, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError("autostart_registration_failed") from exc
    if written.returncode != 0:
        raise ValueError("autostart_registration_failed")
    return {"registration": CRONTAB_TIMER}


def _remove_crontab(task_name: str) -> None:
    if not shutil.which("crontab"):
        return
    try:
        listing = subprocess.run(["crontab", "-l"], capture_output=True, text=True, timeout=10)
        if listing.returncode != 0:
            return
        marker = _crontab_marker(task_name)
        kept = [line for line in listing.stdout.splitlines() if not line.rstrip().endswith(marker)]
        updated = ("\n".join(kept).rstrip("\n") + "\n") if kept else ""
        subprocess.run(["crontab", "-"], input=updated, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return


def _remove_systemd_user(control: dict, *, remove: bool) -> None:
    # Always derive the unit name and directory from the validated task identity and the user's
    # systemd directory; never trust arbitrary paths or flag-like unit strings stored in JSON.
    base = _systemd_unit_base(control["task_name"])
    unit = f"{base}.timer"
    if shutil.which("systemctl"):
        try:
            subprocess.run(["systemctl", "--user", "disable", "--now", "--", unit], capture_output=True, timeout=15)
        except (OSError, subprocess.TimeoutExpired):
            pass
    if remove:
        unit_dir = _systemd_user_dir()
        if not any(_is_reparse_point(part) for part in (unit_dir, *unit_dir.parents)):
            for suffix in (".timer", ".service"):
                target = unit_dir / f"{base}{suffix}"
                if not _is_reparse_point(target):
                    target.unlink(missing_ok=True)
        if shutil.which("systemctl"):
            try:
                subprocess.run(["systemctl", "--user", "daemon-reload"], capture_output=True, timeout=15)
            except (OSError, subprocess.TimeoutExpired):
                pass


def _cleanup_replaced_posix_timer(previous: dict | None, target_registration: str) -> None:
    """Unregister a previously installed POSIX timer before overwriting its registration mode."""
    if previous is None or previous.get("registration_state") == "removed":
        return
    prev_reg = previous.get("registration")
    if prev_reg == target_registration:
        return
    if prev_reg == SYSTEMD_USER_TIMER:
        _remove_systemd_user(previous, remove=True)
    elif prev_reg == CRONTAB_TIMER:
        _remove_crontab(previous["task_name"])


def apply(prepared, *, install: bool = False):
    config = load_config(prepared["config_path"])
    ignored = prepared.get("ignored_env_keys")
    extra = {"ignored_env_keys": ignored} if ignored else {}
    if not _windows():
        previous = read_control(config)
        control = {key: value for key, value in prepared.items() if key not in _PLAN_ONLY_FIELDS}
        if not install:
            # The control file is what the wake reads (``resume_entry``); the operator installs the timer that runs it.
            _cleanup_replaced_posix_timer(previous, OPERATOR_TIMER)
            write_worker_metadata(control_path(config), control)
            return dict(
                control,
                **{key: prepared[key] for key in _TIMER_FIELDS},
                **extra,
                next_step="install systemd_service and systemd_timer as user units (or the cron line), then "
                "enable the timer; this command registers nothing",
            )
        if _has_systemd_user():
            installed = _install_systemd_user(prepared)
            _cleanup_replaced_posix_timer(previous, SYSTEMD_USER_TIMER)
            control.update(installed)
            write_worker_metadata(control_path(config), control)
            return dict(control, status="installed", installed=SYSTEMD_USER_TIMER, **extra)
        if shutil.which("crontab"):
            installed = _install_crontab(prepared)
            _cleanup_replaced_posix_timer(previous, CRONTAB_TIMER)
            control.update(installed)
            write_worker_metadata(control_path(config), control)
            return dict(control, status="installed", installed=CRONTAB_TIMER, **extra)
        # Write the control file so a host process calling ``resume_entry`` / ``resume_tick`` can still wake it.
        _cleanup_replaced_posix_timer(previous, OPERATOR_TIMER)
        write_worker_metadata(control_path(config), control)
        return dict(
            control,
            status="no_scheduler_available",
            code="no_scheduler_available",
            installed=None,
            **{key: prepared[key] for key in _TIMER_FIELDS},
            wake_command_shell=shlex.join(prepared["wake_command"]),
            **extra,
            next_step="no systemd user instance or crontab is available; run wake_command periodically from a "
            "container supervisor or call scope_recall.adapters.runtime_wiring.resume_tick(config_path) from the host",
        )
    previous = read_control(config)
    found = subprocess.run(
        ["schtasks.exe", "/Query", "/TN", prepared["task_name"], "/XML"], capture_output=True, timeout=15
    )
    if found.returncode == 0 and (previous is None or previous.get("task_name") != prepared["task_name"]):
        raise ValueError("autostart_task_ownership_unverified")
    # Disabled control prevents a trigger racing registration from doing work.
    control = {k: v for k, v in prepared.items() if k not in {"xml", "ignored_env_keys"}}
    write_worker_metadata(control_path(config), dict(control, enabled=False))
    with tempfile.TemporaryDirectory(prefix="scope-recall-task-") as temp:
        path = Path(temp) / "task.xml"
        path.write_text(prepared["xml"], encoding="utf-16")
        result = subprocess.run(
            ["schtasks.exe", "/Create", "/TN", prepared["task_name"], "/XML", str(path), "/F"],
            capture_output=True,
            timeout=15,
        )
    if result.returncode:
        if previous is not None:
            write_worker_metadata(control_path(config), previous)
        raise ValueError("autostart_registration_failed")
    write_worker_metadata(control_path(config), control)
    return dict(control, **extra)


def disable(config_path, *, remove=False):
    config = load_config(config_path)
    control = read_control(config)
    if control is None:
        return dict(status="not_registered")
    if remove and control.get("registration_state") == "removed":
        return dict(status="removed", task_name=control["task_name"])
    control["enabled"] = False
    write_worker_metadata(control_path(config), control)
    registration = control.get("registration")
    if registration in _POSIX_REGISTRATIONS:
        if registration == SYSTEMD_USER_TIMER:
            _remove_systemd_user(control, remove=remove)
        elif registration == CRONTAB_TIMER and remove:
            _remove_crontab(control["task_name"])
        if remove:
            control["registration_state"] = "removed"
            write_worker_metadata(control_path(config), control)
        if registration == OPERATOR_TIMER:
            next_step = "disable or remove the timer that runs the wake"
        elif registration == CRONTAB_TIMER and not remove:
            next_step = "control paused; crontab line remains idle until re-enabled or removed"
        else:
            next_step = f"{registration} timer {'removed' if remove else 'disabled'}"
        return dict(
            status="removed" if remove else "paused",
            task_name=control["task_name"],
            next_step=next_step,
        )
    args = (
        ["/Delete", "/TN", control["task_name"], "/F"]
        if remove
        else ["/Change", "/TN", control["task_name"], "/DISABLE"]
    )
    result = subprocess.run(["schtasks.exe", *args], capture_output=True, timeout=15)
    if result.returncode:
        raise ValueError("autostart_unregister_failed")
    if remove:
        control["registration_state"] = "removed"
        write_worker_metadata(control_path(config), control)
    return dict(status="removed" if remove else "paused", task_name=control["task_name"])


def _current_user() -> str | None:
    """The interactive account the operator is running as, or None when unknown."""
    return os.environ.get("USERNAME") or os.environ.get("USER") or None


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("plan", "enable", "pause", "remove"))
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--python", default=sys.executable, help="interpreter the wake runs; defaults to the one running this command"
    )
    parser.add_argument(
        "--user-id",
        default=_current_user(),
        help="the Windows task's principal; defaults to the current account (a timer elsewhere runs "
        "as the user who installs it)",
    )
    parser.add_argument(
        "--env-file",
        help="env file for worker credentials; omitted preserves a previously saved path, empty string clears it",
    )
    parser.add_argument(
        "--env-allow",
        action="append",
        default=None,
        help="extra key name(s) from --env-file to forward to the worker (repeatable or comma-separated)",
    )
    parser.add_argument(
        "--install",
        action="store_true",
        help="on POSIX, opt in to installing a systemd user timer or crontab entry during enable",
    )
    args = parser.parse_args(argv)
    try:
        if args.command in {"pause", "remove"}:
            result = disable(args.config, remove=args.command == "remove")
        else:
            plan_kwargs: dict[str, object] = {"user_id": args.user_id, "env_file": args.env_file}
            if args.env_allow:
                plan_kwargs["env_allow"] = args.env_allow
            result = plan(args.config, args.python, **plan_kwargs)
            if args.command == "enable":
                result = apply(result, install=True) if args.install else apply(result)
    except ValueError as exc:
        # Contract failures are reported like the rest of the maintenance CLI: one JSON
        # object with the failure code, exit 2, no traceback for a missing argument.
        print(json.dumps({"status": "error", "code": str(exc)}, ensure_ascii=True, indent=2))
        return 2
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return 2 if result.get("status") == "no_scheduler_available" else 0


if __name__ == "__main__":
    raise SystemExit(main())
