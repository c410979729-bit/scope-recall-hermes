"""Register the local plugin catalog while leaving host hook trust to its owner."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Any

from .install_common import InstallError, validate_write_path
from .setup_configuration import write_configuration


def codex_catalog(target: Path, user: Path) -> tuple[Path, str]:
    """Expose a plugin in the personal catalog, preserving all other entries and metadata."""
    try:
        relative = target.relative_to(user).as_posix()
    except ValueError as exc:
        raise InstallError("the Codex plugin must be inside the personal marketplace root") from exc
    path = user / ".agents" / "plugins" / "marketplace.json"
    validate_write_path(path)
    catalog: dict[str, Any] = (
        json.loads(path.read_text(encoding="utf-8")) if path.is_file() else dict(name="local", plugins=[])
    )
    if not isinstance(catalog, dict) or not isinstance(catalog.get("plugins"), list) or not catalog.get("name"):
        raise InstallError("personal marketplace is not a named catalog with a plugin list")
    entry: dict[str, Any] = dict(
        name=target.name,
        source=dict(source="local", path="./" + relative),
        policy=dict(installation="INSTALLED_BY_DEFAULT", authentication="ON_INSTALL"),
        category="Productivity",
    )
    old = [item for item in catalog["plugins"] if item.get("name") == target.name]
    if old and any(item.get("source") != entry["source"] for item in old):
        raise InstallError("personal marketplace already names another scope-recall plugin")
    if old:
        for key, value in entry.items():
            old[0].setdefault(key, value)
    else:
        catalog["plugins"].append(entry)
    return path, json.dumps(catalog, ensure_ascii=False, indent=2) + "\n"


def _refresh_enabled_cache(home: Path, target: Path, user: Path, marketplace: str) -> None:
    """Ask Codex to refresh an installed local plugin when its cached launchers differ."""
    plugin = target.name
    if not all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value) for value in (marketplace, plugin)):
        raise InstallError("invalid Codex marketplace or plugin name")
    active = home / "plugins" / "cache" / marketplace / plugin
    config = home / "config.toml"
    if not active.is_dir() or not config.is_file():
        return
    settings = tomllib.loads(config.read_text(encoding="utf-8-sig"))
    selector = f"{plugin}@{marketplace}"
    if settings.get("plugins", {}).get(selector, {}).get("enabled") is not True:
        return
    manifest = json.loads((target / ".codex-plugin/plugin.json").read_text(encoding="utf-8"))
    version = manifest.get("version")
    if (
        manifest.get("name") != plugin
        or not isinstance(version, str)
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.+_-]*", version)
    ):
        raise InstallError("the installed Codex plugin manifest does not identify its cache")
    cached = active / version
    launchers = [
        name for name in (".mcp.json", "hooks/hooks.json", "hooks/scope-recall-hook.cmd") if (target / name).is_file()
    ]

    def current() -> bool:
        return all(
            (cached / name).is_file() and (cached / name).read_bytes() == (target / name).read_bytes()
            for name in launchers
        )

    if current():
        return
    source = settings.get("marketplaces", {}).get(marketplace)
    if source is not None:
        location = Path(source.get("source") or "")
        if source.get("source_type") != "local" or not location.is_dir() or not location.samefile(user):
            raise InstallError("the active Codex marketplace is not this local catalog")
    command = shutil.which("codex")
    instruction = f"Refresh the installed local plugin in Codex with: codex plugin add {selector}"
    if command is None:
        raise InstallError(instruction)
    # Codex owns its cache and hook approvals. Reinstalling the same local selector refreshes it
    # without copying trust state or enabling a plugin the user has turned off.
    try:
        result = subprocess.run(
            [command, "plugin", "add", selector, "--json"],
            cwd=user,
            env={**os.environ, "CODEX_HOME": str(home)},
            capture_output=True,
            timeout=45,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise InstallError(instruction) from exc
    if result.returncode or not current():
        raise InstallError(instruction)


def register_codex(home: Path, target: Path, user: Path, backups: list[str]) -> None:
    """Publish the same checked catalog used by planning, without changing existing policy."""
    path, content = codex_catalog(target, user)
    write_configuration(path, content, backups)
    _refresh_enabled_cache(home, target, user, json.loads(content)["name"])
    # Codex itself records approval of the current hook definitions. A catalog entry
    # makes them discoverable; an installer cannot assert that a person reviewed them.
