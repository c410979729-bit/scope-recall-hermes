"""The remote client's installer: the plugin that sends a client's hooks and MCP calls to its entry's server, or for
WorkBuddy/dsh those hooks and that server merged into the host's own files (``remote_client install``).  The installed
entry ``scope_recall.adapters.codex.remote_client`` sends ``install`` here and every other command to the client
(``adapters/clients/remote_client.py``)."""

from __future__ import annotations

import argparse
import json
import shlex
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scope_recall.adapters.clients.remote_client import (
    RemoteClientError,
    absolute_path,
    load_client_config,
)
from scope_recall.host_registry import HOOK_TIMEOUTS, HOSTS

from . import install_antigravity as antigravity
from . import install_dsh as dsh
from . import install_workbuddy as workbuddy
from .install_claude_code import SHELL_WORD
from .install_common import (
    CLAUDE_CODE_DESCRIPTION,
    CODEX_LONG_DESCRIPTION,
    CODEX_SHORT_DESCRIPTION,
    MINIMAX_CODE_DESCRIPTION,
    REMOTE_STORE_NOTE,
    SKILLS,
    InstallError,
    manifest_version,
    plugin_metadata,
    remote_client_argv,
)


def _hook_argv(config: dict[str, Any]) -> list[str]:
    return remote_client_argv(Path(sys.executable), config["config"])


def hermes_files(config: dict[str, Any], home: Path) -> dict[Path, str]:
    """Install the catalog's wrapper beside a transport binding, refusing to replace a local store binding.

    The wrapper is the catalog's own entry module: its ``register`` selects the remote provider when the profile
    holds a transport binding, so no second registration module exists to diverge (a ``register`` submodule beside
    it would also replace the package's ``register`` function once imported). The core declaration keeps the form
    the plugin directory already has: Hermes' package manager does not rebuild a plugin whose declaration moves
    between ``plugin.yaml``'s ``pip_dependencies`` and an authored ``pyproject.toml``, and disables it instead. A
    directory the catalog installed keeps its pin in ``plugin.yaml``; an existing authored project keeps its
    ``pyproject.toml``. Fresh wrappers use the manifest form in both local and remote installation.
    """
    from scope_recall.adapters.hermes.remote import config_path

    from .hermes_config import provider_configuration
    from .install_hermes import home_plugin_dir, wrapper_files

    if any((home / "scope-recall" / name).exists() for name in ("attachment.json", "installation.json")):
        raise RemoteClientError("Hermes profile already has a local store binding; use a separate profile")
    wrapper = home_plugin_dir(home)
    remote = {key: str(config[key]) for key in ("url", "host", "token_file", "state_dir")}
    if config.get("token_dpapi_entropy") is not None:
        remote["token_dpapi_entropy"] = config["token_dpapi_entropy"]
    try:
        configuration = provider_configuration(home / "config.yaml").decode("utf-8")
        files = wrapper_files(wrapper)
    except InstallError as exc:
        raise RemoteClientError(str(exc)) from exc
    files[home / "config.yaml"] = configuration
    files[config_path(home)] = json.dumps(remote, indent=2) + "\n"
    return files


def _remote_mcp(config: dict[str, Any]) -> dict[str, Any]:
    """Describe the shared proxy without copying credentials into host settings."""
    python, *args = remote_client_argv(Path(sys.executable), config["config"], mcp=True)
    return {"command": python, "args": args}


def plugin_files(config: dict[str, Any], plugin_dir: Path) -> dict[Path, str]:
    """The plugin that sends this client's hooks and MCP calls to its entry's server."""
    host = config["host"]
    profile = HOSTS[host]
    if profile.remote_install == "provider":
        return hermes_files(config, plugin_dir)
    if profile.remote_install != "plugin":
        raise RemoteClientError(f"{host} uses native settings, not a plugin directory")
    author, description = plugin_metadata()
    argv = _hook_argv(config)
    mcp = _remote_mcp(config)
    skill = SKILLS["scope-recall-memory"].read_text(encoding="utf-8")
    dump = lambda value: json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"  # noqa: E731
    if host == "minimax-code":
        hooks = {
            "hooks": {
                event: [{"hooks": [{"type": "command", "command": argv[0], "args": argv[1:], "timeout": timeout}]}]
                for event, timeout in sorted(HOOK_TIMEOUTS[host].items())
            }
        }
        return {
            plugin_dir / ".claude-plugin" / "plugin.json": dump(
                {
                    "name": plugin_dir.name,
                    "displayName": "Scope Recall",
                    "version": manifest_version(),
                    "author": {"name": author},
                    "description": f"{description}. {MINIMAX_CODE_DESCRIPTION}" + REMOTE_STORE_NOTE,
                    "hooks": "./hooks/hooks.json",
                }
            ),
            plugin_dir / "hooks" / "hooks.json": dump(hooks),
            plugin_dir / ".mcp.json": dump({"mcpServers": {profile.mcp_server_name: {"type": "stdio", **mcp}}}),
            plugin_dir / "skills" / "scope-recall-memory" / "SKILL.md": skill,
        }
    if host == "claude-code":
        unsafe = [part for part in argv if not SHELL_WORD.fullmatch(part)]
        if unsafe:
            raise RemoteClientError(
                "Claude Code runs a hook through a shell: keep the interpreter and client.json "
                f"on paths of ASCII letters, digits and ._-/: only (not {unsafe[0]!r})"
            )
        command = " ".join(argv)
        hooks = {
            "hooks": {
                event: [{"hooks": [{"type": "command", "command": command, "timeout": timeout}]}]
                for event, timeout in sorted(HOOK_TIMEOUTS[host].items())
            }
        }
        return {
            plugin_dir / ".claude-plugin" / "plugin.json": dump(
                {
                    "name": plugin_dir.name,
                    "version": manifest_version(),
                    "author": {"name": author},
                    "description": f"{description}. {CLAUDE_CODE_DESCRIPTION}" + REMOTE_STORE_NOTE,
                    "hooks": "./hooks/hooks.json",
                    "mcpServers": "./.mcp.json",
                }
            ),
            plugin_dir / "hooks" / "hooks.json": dump(hooks),
            plugin_dir / ".mcp.json": dump({"mcpServers": {profile.mcp_server_name: {"type": "stdio", **mcp}}}),
            plugin_dir / "skills" / "scope-recall-memory" / "SKILL.md": skill,
        }
    cmd = plugin_dir / "hooks" / "scope-recall-hook.cmd"
    cmd_text = str(cmd.resolve())
    if any(char in cmd_text for char in '"\r\n\x00%'):
        raise RemoteClientError(f"Codex Windows hook launcher path contains unsupported characters: {cmd_text!r}")
    cmd_windows = f'"{cmd_text}"' if any(char in cmd_text for char in " \t&|<>^(),;=") else cmd_text
    for part in argv:
        if any(char in part for char in '"\r\n\x00'):
            raise RemoteClientError(f"Codex Windows hook path contains unsupported characters: {part!r}")
    windows = (
        "@echo off\r\nchcp 65001 >nul\r\n"
        + " ".join('"' + part.replace("%", "%%") + '"' for part in argv)
        + "\r\nexit /b %ERRORLEVEL%\r\n"
    )
    hooks = {
        "hooks": {
            event: [
                {
                    "hooks": [
                        {
                            "type": "command",
                            "command": shlex.join(argv),
                            "commandWindows": cmd_windows,
                            "timeout": timeout,
                        }
                    ]
                }
            ]
            for event, timeout in sorted(HOOK_TIMEOUTS[host].items())
        }
    }
    return {
        plugin_dir / ".codex-plugin" / "plugin.json": dump(
            {
                "name": plugin_dir.name,
                "version": manifest_version(),
                "author": {"name": author},
                "mcpServers": "./.mcp.json",
                "description": description,
                "interface": {
                    "displayName": "Scope Recall",
                    "shortDescription": CODEX_SHORT_DESCRIPTION,
                    "longDescription": CODEX_LONG_DESCRIPTION + REMOTE_STORE_NOTE,
                    "category": "Productivity",
                    "capabilities": [],
                    "developerName": author,
                    "defaultPrompt": "Help me use Scope Recall.",
                },
            }
        ),
        plugin_dir / "hooks" / "hooks.json": dump(hooks),
        cmd: windows,
        plugin_dir / ".mcp.json": dump({"mcpServers": {profile.mcp_server_name: mcp}}),
        plugin_dir / "skills" / "scope-recall-memory" / "SKILL.md": skill,
    }


def workbuddy_files(config: dict[str, Any], home: Path, remove: bool = False) -> dict[Path, bytes]:
    """Merge or remove the remote entry in WorkBuddy's own configuration files.

    A stdio proxy identifies its client by its config path. The legacy HTTP entry has no client
    path, so it also requires exclusive ownership of the hooks as they existed before this operation.
    """
    identity = config["config"]
    settings_path = home / workbuddy.SETTINGS_FILENAME
    mcp_path = home / workbuddy.MCP_FILENAME

    def this_client(parts: list[str]) -> bool:
        return antigravity.recognizes(parts, identity, remote=True)

    def this_server(value: object) -> bool:
        if not isinstance(value, dict):
            return False
        if value.get("type") == "http":
            if value.get("url") != f"{config['url']}/mcp":
                return False
            if not workbuddy.owns_scope_recall_hooks(settings, this_client):
                raise InstallError(
                    "Cannot verify ownership of WorkBuddy's existing Scope Recall HTTP entry from its hooks"
                )
            return True
        args = value.get("args")
        return (
            value.get("type") == "stdio"
            and isinstance(args, list)
            and antigravity.recognizes(args, identity, remote=True, mcp=True)
        )

    try:
        settings, settings_raw = workbuddy.read_config(settings_path)
        mcp, mcp_raw = workbuddy.read_config(mcp_path)
        if remove:
            updated_settings = workbuddy.without_hooks(settings, this_client)
            updated_mcp = workbuddy.without_server(mcp, this_server, refuse_foreign=True)
        else:
            argv = _hook_argv(config)
            command = (
                " ".join(
                    [
                        workbuddy.quoted(Path(argv[0]), "interpreter"),
                        *argv[1:-1],
                        workbuddy.quoted(identity, "client.json"),
                    ]
                )
                + workbuddy.FAIL_OPEN
            )
            server = {"type": "stdio", **_remote_mcp(config), "description": workbuddy.SERVER_DESCRIPTION}
            updated_settings = workbuddy.with_hooks(settings, command, HOOK_TIMEOUTS["workbuddy"], this_client)
            updated_mcp = workbuddy.with_server(mcp, server, this_server)
    except InstallError as exc:
        raise RemoteClientError(str(exc)) from None
    return {
        path: workbuddy.encode_config(updated, raw)
        for path, old, raw, updated in (
            (settings_path, settings, settings_raw, updated_settings),
            (mcp_path, mcp, mcp_raw, updated_mcp),
        )
        if updated != old or (raw is None and not remove)
    }


def _write_private(path: Path, content: str | bytes) -> None:
    """Atomically replace a native file or backup using its user's private file mode."""
    from scope_recall.core.backup_primitives import atomic_write

    data = content if isinstance(content, bytes) else content.encode("utf-8")
    atomic_write(path, data, mode=0o600, access_source=path if path.is_file() else None)


def _keep_private(config: dict[str, Any], home: Path) -> None:
    """The native file that carries the entry's token, and every backup the installer kept, readable by this account
    alone whether or not this install changed them, and no temporary copy left beside it: a reinstall repairs an
    installation an older one left open."""
    token_file = home / (dsh.PATCH_FILENAME if config["host"] == "dsh" else workbuddy.MCP_FILENAME)
    if token_file.is_file():
        token_file.chmod(0o600)
    # A temporary file an interrupted install left behind may hold a token that is still valid.
    token_file.with_name(token_file.name + ".tmp").unlink(missing_ok=True)
    backups = config["state_dir"] / "backups"
    if backups.is_dir():
        backups.chmod(0o700)
        for path in backups.rglob("*"):
            path.chmod(0o700 if path.is_dir() else 0o600)


def _hermes_backups(config: dict, home: Path, files: dict[Path, str] | dict[Path, bytes]) -> list[str]:
    """Keep changed profile files in their relative locations so the wrapper and binding can be restored together."""
    kept = config["state_dir"] / "backups" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    backups = []
    for path, content in files.items():
        data = content.encode("utf-8") if isinstance(content, str) else content
        if path.is_file() and path.read_bytes() != data:
            target = kept / path.relative_to(home)
            target.parent.mkdir(parents=True, exist_ok=True)
            backups.append(shutil.copy2(path, target))
    return backups


def _antigravity_files(config: dict[str, Any], home: Path, remove: bool) -> dict[Path, bytes]:
    return antigravity.files(home, config["config"], Path(sys.executable), remote=True, remove=remove)


_MERGED_INSTALLERS = {
    "antigravity-settings": _antigravity_files,
    "dsh-patch": lambda config, home, remove: dsh.remote_files(config, home, Path(sys.executable), remove=remove),
    "workbuddy-settings": workbuddy_files,
}


def _native_backup(path: Path, layout: str) -> bytes | None:
    """Snapshot host settings once and omit a backup when the original contains inline HTTP headers."""
    if layout == "dsh-patch" and path.name == dsh.PATCH_FILENAME:
        return dsh.backup_patch(path)
    if layout == "workbuddy-settings" and path.name == workbuddy.MCP_FILENAME:
        value, raw = workbuddy.read_config(path)
        if any(
            isinstance(item, dict) and any(key in item for key in ("headers", "http_headers"))
            for item in (value.get("mcpServers") or {}).values()
        ):
            return None
        return raw
    return path.read_bytes()


def _backup_native_files(config, files, layout) -> list[str]:
    """Retain rollback copies for files whose native configuration can be stored safely."""
    backups = []
    kept = config["state_dir"] / "backups" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    for path in files:
        data = _native_backup(path, layout) if path.is_file() else None
        if data is not None:
            kept.mkdir(parents=True, exist_ok=True)
            kept.chmod(0o700)
            backup = kept / path.name
            _write_private(backup, data)
            backups.append(str(backup))
    return backups


def install(config: dict[str, Any], plugin_dir: Path, *, remove: bool = False) -> dict[str, list[str]]:
    """Write the plugin, or merge WorkBuddy/dsh's native files after copying changed files to ``backups``."""
    layout = HOSTS[config["host"]].remote_install
    merge = layout in _MERGED_INSTALLERS
    if remove and not merge:
        raise RemoteClientError("uninstall this remote plugin through its host")
    if not remove and not config["token_file"].exists():
        raise RemoteClientError("no token yet: run remote_client token first")
    files: dict[Path, str] | dict[Path, bytes]
    backups = []
    if layout is not None and merge:
        if not plugin_dir.is_dir():
            raise RemoteClientError(
                f"{plugin_dir} does not exist: name {config['host']}'s home, or start that host once"
            )
        try:
            files = _MERGED_INSTALLERS[layout](config, plugin_dir, remove)
        except InstallError as exc:
            raise RemoteClientError(str(exc)) from None
        backups = _backup_native_files(config, files, layout)
    else:
        files = plugin_files(config, plugin_dir)
    if layout == "provider":
        backups = _hermes_backups(config, plugin_dir, files)
    written = []
    for path, content in files.items():
        data = content.encode("utf-8") if isinstance(content, str) else content
        if layout == "plugin" and path.is_file() and path.read_bytes() == data:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        if merge:
            _write_private(path, content)
        else:
            from scope_recall.core.backup_primitives import atomic_write

            atomic_write(path, data)
        written.append(str(path))
    if not remove:
        if layout in {"workbuddy-settings", "dsh-patch"}:
            _keep_private(config, plugin_dir)
        config["state_dir"].mkdir(parents=True, exist_ok=True)
    return {"written": written, "backups": [str(path) for path in backups]}


def main(argv: list[str]) -> int:
    """``remote_client install --config <client.json> --plugin-dir <dir>``: write the plugin, print what was written."""
    parser = argparse.ArgumentParser(prog="scope-recall-remote-client")
    parser.add_argument("--config", required=True)
    parser.add_argument("--plugin-dir", required=True)
    parser.add_argument("--remove", action="store_true", help="remove only this remote entry's native settings")
    parsed = parser.parse_args(argv)
    try:
        config = load_client_config(absolute_path(parsed.config, "config"))
        print(
            json.dumps(
                install(config, absolute_path(parsed.plugin_dir, "plugin_dir"), remove=parsed.remove),
                ensure_ascii=False,
            )
        )
        return 0
    except RemoteClientError as exc:
        raise SystemExit(str(exc)) from None
