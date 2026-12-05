"""MiniMax Code host: a compatible local plugin with hooks, MCP stdio server and the memory
skill, for a MiniMax Code home attached to a shared store.

MiniMax Code watches ``<data-dir>/plugins/<name>`` (default ``~/.minimax/plugins/scope-recall``)
and loads plugins placed there automatically without an external registration command. Using the
compatible ``.claude-plugin/plugin.json`` package layout enables absolute paths in ``.mcp.json``
and exec-form ``args`` in ``hooks/hooks.json`` so hook invocations bypass shell quoting on both
Windows and POSIX, while keeping hook timeouts within MiniMax Code's strict 1..10 s parser limit.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from scope_recall.host_registry import HOOK_TIMEOUTS as REMOTE_HOOK_TIMEOUTS
from scope_recall.host_registry import HOSTS

from . import install_client
from .install_client import (  # noqa: F401 -- install.py calls these on every host's module
    approve_local_platforms,
    config_path,
    data_dir,
    host_config_files,
    instance_wrapper_files,
    purge_identity,
    unapproved_local_platforms,
    unapproved_owner_logins,
    validate_local_platforms,
    validate_owner_logins,
)
from .install_common import (
    MINIMAX_CODE_DESCRIPTION,
    SKILLS,
    InstallPlan,
    json_dump,
    manifest_version,
    plugin_metadata,
)

HOST = "minimax-code"
#: The events recorded, and how long MiniMax Code waits for each (strict integer bounds: 1..10 s).
HOOK_TIMEOUTS = REMOTE_HOOK_TIMEOUTS[HOST]
#: The skills a MiniMax Code session gets.  ``scope-recall-setup`` stays out: installing and
#: upgrading are operator procedures, not something a coding session is asked to do.
MINIMAX_CODE_SKILLS = ("scope-recall-memory",)
_ENTRY = install_client.AttachedEntry(HOST, "MiniMax Code")
validate_options = _ENTRY.validate_options
foreign_instance_entries = _ENTRY.foreign_instance_entries
initialize_instance = _ENTRY.initialize_instance
installation_id = _ENTRY.installation_id
validate_reuse = _ENTRY.validate_reuse


def home_plugin_dir(instance_root: Path) -> Path:
    """The one plugin directory that may sit inside the MiniMax Code data directory."""
    return instance_root / "plugins" / "scope-recall"


def _argv(plan: InstallPlan, module: str) -> list[str]:
    argv = [
        plan.python_executable.as_posix(),
        "-I",
        "-B",
        "-m",
        f"scope_recall.adapters.codex.{module}",
        "--home",
        plan.instance_root.as_posix(),
        "--host",
        HOST,
    ]
    if plan.env_file is not None:
        argv += ["--env-file", plan.env_file.as_posix()]
    return argv


def _hooks_json(plan: InstallPlan) -> dict[str, Any]:
    """Use exec-form ``args`` supported by MiniMax Code's compatible hook parser to avoid shell quoting."""
    argv = _argv(plan, "hook_entry")
    return {
        "hooks": {
            event: [{"hooks": [{"type": "command", "command": argv[0], "args": argv[1:], "timeout": timeout}]}]
            for event, timeout in sorted(HOOK_TIMEOUTS.items())
        }
    }


def _mcp_json(plan: InstallPlan) -> dict[str, Any]:
    argv = _argv(plan, "mcp_entry")
    return {"mcpServers": {HOSTS[HOST].mcp_server_name: {"type": "stdio", "command": argv[0], "args": argv[1:]}}}


def _plugin_json(plugin_name: str) -> dict[str, Any]:
    """Render MiniMax Code's compatible plugin metadata.

    MiniMax Code's compatible reader loads root ``.mcp.json`` automatically and emits
    ``MCP_SERVER_DUPLICATE`` if ``mcpServers`` also names ``./.mcp.json``, so ``mcpServers`` is omitted here.
    """
    author, description = plugin_metadata()
    return {
        "name": plugin_name,
        "displayName": "Scope Recall",
        "version": manifest_version(),
        "description": f"{description}. {MINIMAX_CODE_DESCRIPTION}",
        "author": {"name": author},
        "hooks": "./hooks/hooks.json",
    }


def planned_files(plan: InstallPlan) -> dict[Path, str | bytes]:
    return {
        plan.target_plugin_dir / ".claude-plugin" / "plugin.json": json_dump(_plugin_json(plan.target_plugin_dir.name)),
        plan.target_plugin_dir / "hooks" / "hooks.json": json_dump(_hooks_json(plan)),
        plan.target_plugin_dir / ".mcp.json": json_dump(_mcp_json(plan)),
        **{
            plan.target_plugin_dir / "skills" / name / "SKILL.md": SKILLS[name].read_text(encoding="utf-8")
            for name in MINIMAX_CODE_SKILLS
        },
    }
