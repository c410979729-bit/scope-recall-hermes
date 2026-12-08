"""Immutable Codex installation config; hooks never infer identity from cwd.

The same adapter serves a local client that is an entry of a shared store
(``SharedClientConfig``): Codex, or Claude Code, whose hooks and MCP stdio
server speak the protocol Codex's were modelled on.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path
from types import MappingProxyType
from typing import Any

from scope_recall.adapters.attachment_paths import same_local_path
from scope_recall.adapters.audiences import LOCAL_USER_ID
from scope_recall.adapters.host_identity import (
    HermesRuntimeScope,
    RuntimeAudience,
    resolve_granted_audience,
    resolve_runtime_audience,
)
from scope_recall.adapters.installation import HermesIdentityError, InstallationManifest, bounded_text
from scope_recall.adapters.shared_entries import (
    CLIENT_HOSTS,
    attachment_path,
    read_attachment,
    read_shared_payload,
    shared_entry_manifest,
)
from scope_recall.contracts import HOOK_CLIENT_HOSTS, ContractError, InstanceBinding
from scope_recall.core import CoreConfig, MemoryCore
from scope_recall.core.entry_control import account_pin, current_account_pin
from scope_recall.core.private import normalize_project_path
from scope_recall.host_registry import HOSTS, REMOTE_HOSTS
from scope_recall.runtime.worker_launch import RUNTIME_CONFIG_FILENAME

from ..installation_identity import path_identity

REMOTE_SERVER_CONFIG_FILENAME = "remote-server.json"


class CodexConfigError(RuntimeError):
    """Raised when installation config is missing, invalid, or unbound."""


SCHEMA_VERSION = "scope-recall.codex-installation.v1"
CONFIG_FILENAME = "codex-installation.json"
_MAX_FIELD_LEN = 240
_bounded_text = partial(bounded_text, error=CodexConfigError)


@dataclass(frozen=True)
class CodexInstallationConfig:
    schema_version: str
    installation_id: str
    agent_id: str
    data_directory: Path
    scope_ids: frozenset[str]
    audience_scopes: Mapping[str, str]
    allow_owner_private: bool
    project_roots: Mapping[str, str]
    test_mode: bool
    config_path: Path
    location_id: str | None = None
    local_account_id: str | None = None

    def to_binding(self) -> InstanceBinding:
        return InstanceBinding(
            agent_id=self.agent_id,
            installation_id=self.installation_id,
            data_directory=self.data_directory,
            scope_ids=self.scope_ids,
            test_mode=self.test_mode,
        )


def _strict_bool(value: object, *, field: str) -> bool:
    if type(value) is not bool:
        raise CodexConfigError(f"{field} must be boolean")
    return value


def _norm_root(path: Path) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(path.resolve())))


def _installation_id(config_path: Path) -> str:
    return path_identity("codex", config_path)


def _normalize_project_roots(raw: object, *, scope_ids: frozenset[str]) -> dict[str, str]:
    if not isinstance(raw, dict) or not raw:
        raise CodexConfigError("project_roots invalid")
    roots: dict[str, str] = {}
    for key, scope_id in raw.items():
        if type(key) is not str or type(scope_id) is not str:
            raise CodexConfigError("project_roots invalid")
        root = Path(key).expanduser()
        if not root.is_absolute():
            raise CodexConfigError("project_roots must use absolute paths")
        normalized = _norm_root(root)
        if scope_id not in scope_ids:
            raise CodexConfigError("project_roots scope binding invalid")
        roots[normalized] = scope_id
    return roots


def _checked_account_pin(raw: object) -> str | None:
    checked = account_pin(raw)
    if raw is not None and checked is None:
        raise CodexConfigError("local_account_id is malformed")
    return checked


def load_codex_config(config_path: Path | str) -> CodexInstallationConfig:
    path = Path(config_path).expanduser()
    if not path.is_absolute():
        raise CodexConfigError("config path must be absolute")
    if not path.is_file():
        raise CodexConfigError("config file is required")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise CodexConfigError("config decode failed") from exc
    if not isinstance(payload, dict):
        raise CodexConfigError("config root must be an object")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise CodexConfigError("config schema_version mismatch")
    data_directory = Path(_bounded_text(payload.get("data_directory"), field="data_directory")).expanduser()
    if not data_directory.is_absolute():
        raise CodexConfigError("data_directory must be absolute")
    scope_ids_raw = payload.get("scope_ids")
    if not isinstance(scope_ids_raw, list) or not scope_ids_raw:
        raise CodexConfigError("scope_ids invalid")
    if any(type(item) is not str or not item.strip() or len(item) > _MAX_FIELD_LEN for item in scope_ids_raw):
        raise CodexConfigError("scope_ids must contain bounded strings")
    scope_ids = frozenset(scope_ids_raw)
    audience_scopes = payload.get("audience_scopes")
    if not isinstance(audience_scopes, dict) or not audience_scopes:
        raise CodexConfigError("audience_scopes invalid")
    required = frozenset({"owner_private", "project", "shared"})
    if not required <= audience_scopes.keys():
        raise CodexConfigError("audience_scopes incomplete")
    if any(
        type(key) is not str or type(value) is not str or not key.strip() or not value.strip()
        for key, value in audience_scopes.items()
    ):
        raise CodexConfigError("audience_scopes must contain strings")
    if frozenset(audience_scopes.values()) != scope_ids:
        raise CodexConfigError("scope binding mismatch")
    config = CodexInstallationConfig(
        schema_version=SCHEMA_VERSION,
        installation_id=_bounded_text(payload.get("installation_id"), field="installation_id"),
        agent_id=_bounded_text(payload.get("agent_id"), field="agent_id"),
        data_directory=data_directory.resolve(),
        scope_ids=scope_ids,
        audience_scopes=MappingProxyType(dict(audience_scopes)),
        allow_owner_private=_strict_bool(payload.get("allow_owner_private"), field="allow_owner_private"),
        project_roots=MappingProxyType(_normalize_project_roots(payload.get("project_roots"), scope_ids=scope_ids)),
        test_mode=_strict_bool(payload.get("test_mode"), field="test_mode"),
        config_path=path.resolve(),
        location_id=payload.get("location_id"),
        local_account_id=_checked_account_pin(payload.get("local_account_id")),
    )
    if (config.location_id if config.location_id is not None else config.installation_id) != _installation_id(path):
        raise CodexConfigError("installation_id mismatch")
    db_path = config.data_directory / "memory.sqlite3"
    if not db_path.is_file():
        raise CodexConfigError("verified core database is required")
    return config


@dataclass(frozen=True)
class SharedClientConfig:
    """A local client attached to a shared store as an entry (``attach --host codex|claude-code``).

    The grants are the entry's, in the store's manifest; the home keeps the
    pointer and the entry's runtime config. The approved OS account is checked
    before granting the local owner audience, which is fixed when
    the config loads and a session's cwd plays no part in it.
    """

    host: str
    home: Path
    manifest: InstallationManifest
    audience: RuntimeAudience
    #: The route every capture records, re-checked against the entry's grants when it is replayed.
    scope: HermesRuntimeScope
    #: Remote tokens authorize an entry's grants, never the client's local witness files or OS account.
    local_account_attested: bool = True
    #: Whether human_direct turns on this entry are attested to the approved owner principal.
    owner_attested: bool = True

    @property
    def installation_id(self) -> str:
        return self.manifest.installation_id

    @property
    def agent_id(self) -> str:
        return self.manifest.agent_id

    @property
    def data_directory(self) -> Path:
        return self.manifest.data_directory

    @property
    def scope_ids(self) -> frozenset[str]:
        return self.manifest.scope_ids

    @property
    def test_mode(self) -> bool:
        return self.manifest.test_mode

    @property
    def entry_id(self) -> str:
        return str(self.manifest.entry_id)

    @property
    def entry_name(self) -> str:
        return self.manifest.entry_name

    @property
    def runtime_config_path(self) -> Path:
        """The entry's own runtime config beside its pointer; the store's directory holds the worker's."""
        return attachment_path(self.home).parent / RUNTIME_CONFIG_FILENAME

    def to_binding(self) -> InstanceBinding:
        return self.manifest.to_binding()


def remote_server_config_path(home: Path) -> Path:
    """The server-side configuration of a token-authorized remote entry."""
    return attachment_path(home).with_name(REMOTE_SERVER_CONFIG_FILENAME)


def file_stamp(*paths: Path | None) -> tuple:
    """Return a stable fingerprint for watching files replaced or edited in place."""
    stamps = []
    for path in paths:
        if path is None:
            continue
        try:
            status = path.stat()
        except OSError:
            stamps.append(None)
        else:
            stamps.append((status.st_ino, status.st_mtime_ns, status.st_size))
    return tuple(stamps)


def parse_remote_project_roots(value: object) -> tuple[str, ...]:
    """Validate a configured JSON array of absolute project roots as a whole."""
    if type(value) is not list or any(type(item) is not str for item in value):
        raise CodexConfigError("project_roots must be a list of absolute paths")
    try:
        return tuple(dict.fromkeys(normalize_project_path(item, resolve_links=False) for item in value))
    except ContractError:
        raise CodexConfigError("project_roots must contain bounded absolute paths") from None


@lru_cache(maxsize=128)
def _remote_roots_at_stamp(path: Path, host: str, _stamp: tuple) -> tuple[str, ...]:
    """Cache only normalized roots for a specific on-disk revision."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and raw.get("schema") == "scope-recall.remote-server/1" and raw.get("host") == host:
        return parse_remote_project_roots(raw.get("project_roots", []))
    return ()


def configured_remote_project_roots(home: Path, host: str, *, fallback: tuple[str, ...] = ()) -> tuple[str, ...]:
    """Read the current on-disk allowlist, with an absent-file default for in-memory servers."""
    path = remote_server_config_path(home)
    stamp = file_stamp(path)
    try:
        return _remote_roots_at_stamp(path, host, stamp)
    except FileNotFoundError:
        return fallback if stamp == (None,) else ()
    except (OSError, ValueError, CodexConfigError):
        return ()


def load_shared_client(
    home: Path | str, host: str, *, expected_store: Path | None = None, require_capture: bool = True
) -> SharedClientConfig:
    """Bind a local client, optionally confining discovery to one already verified store path."""
    return _load_shared_client(home, host, local=True, expected_store=expected_store, require_capture=require_capture)


def _remote_owner_attested(home: Path, host: str) -> bool:
    """Read explicit server-side owner speaker attestation for a remote entry."""
    try:
        raw = json.loads(remote_server_config_path(home).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        isinstance(raw, dict)
        and raw.get("schema") == "scope-recall.remote-server/1"
        and raw.get("host") == host
        and raw.get("owner_attested") is True
    )


def load_remote_client(
    home: Path | str, host: str, *, owner_attested: bool | None = None, require_capture: bool = True
) -> SharedClientConfig:
    """Bind a token-authorized entry, attesting owner speech only when explicitly configured on the server."""
    if host not in REMOTE_HOSTS or HOSTS[host].integration != "hook":
        raise CodexConfigError("this host does not support a remote hook entry")
    attested = _remote_owner_attested(Path(home).expanduser(), host) if owner_attested is None else owner_attested
    return _load_shared_client(home, host, local=False, owner_attested=attested, require_capture=require_capture)


def _load_shared_client(
    home: Path | str,
    host: str,
    *,
    local: bool,
    expected_store: Path | None = None,
    owner_attested: bool | None = None,
    require_capture: bool = True,
) -> SharedClientConfig:
    """The entry ``home`` is of a shared store, for the client ``host``."""
    if host not in CLIENT_HOSTS:
        raise CodexConfigError(f"host must be one of {', '.join(CLIENT_HOSTS)}")
    path = Path(home).expanduser()
    if not path.is_absolute():
        raise CodexConfigError("home must be absolute")
    if expected_store is None:
        path = path.resolve()
    try:
        attachment = read_attachment(path, local_only=expected_store is not None)
        if attachment is None:
            raise CodexConfigError("home is not attached to a shared store")
        if expected_store is not None and not same_local_path(attachment.root, expected_store):
            raise CodexConfigError("home points to another shared store")
        manifest = shared_entry_manifest(expected_store or attachment.root, attachment.entry_id, hermes_home=path)
    except HermesIdentityError as exc:
        raise CodexConfigError(str(exc)) from exc
    if attachment.host != host or manifest.entry_host != host:
        raise CodexConfigError(f"home is attached as a {attachment.host} entry, not {host}")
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
    audience = (resolve_runtime_audience if local else resolve_granted_audience)(manifest, scope)
    if not audience.allowed_scope_ids or (
        require_capture and host in HOOK_CLIENT_HOSTS and audience.capture_scope_id is None
    ):
        raise CodexConfigError("the entry's grants give this client nothing to read or no scope to capture into")
    if not (manifest.data_directory / "memory.sqlite3").is_file():
        raise CodexConfigError("verified core database is required")
    attested_owner = local if owner_attested is None else bool(owner_attested and audience.includes_owner_private)
    return SharedClientConfig(
        host, path, manifest, audience, scope, local_account_attested=local, owner_attested=attested_owner
    )


def load_server_entry(
    home: Path | str, host: str, *, owner_attested: bool = False, require_capture: bool = False
) -> SharedClientConfig | InstallationManifest:
    """Verify the server-local entry without treating a Hermes gateway as a fixed local-owner client."""
    if host not in REMOTE_HOSTS or HOSTS[host].integration != "provider":
        return load_remote_client(home, host, owner_attested=owner_attested, require_capture=require_capture)
    path = Path(home).expanduser()
    if not path.is_absolute():
        raise CodexConfigError("home must be absolute")
    attachment = read_attachment(path)
    if attachment is None or attachment.host != "hermes":
        raise CodexConfigError("home is not attached as a Hermes entry")
    manifest = shared_entry_manifest(attachment.root, attachment.entry_id, hermes_home=path)
    if not (manifest.data_directory / "memory.sqlite3").is_file():
        raise CodexConfigError("verified core database is required")
    return manifest


def write_codex_config(config: CodexInstallationConfig) -> None:
    config.data_directory.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": config.schema_version,
        "installation_id": config.installation_id,
        "agent_id": config.agent_id,
        "data_directory": str(config.data_directory),
        "scope_ids": sorted(config.scope_ids),
        "audience_scopes": dict(config.audience_scopes),
        "allow_owner_private": config.allow_owner_private,
        "project_roots": {path: scope for path, scope in config.project_roots.items()},
        "test_mode": config.test_mode,
        "local_account_id": config.local_account_id,
    }
    if config.location_id is not None:
        payload["location_id"] = config.location_id
    config.config_path.parent.mkdir(parents=True, exist_ok=True)
    config.config_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def install_codex_scope_recall(
    root: Path | str,
    *,
    project_root: Path | str,
    agent_id: str = "TEST-agent",
    allow_owner_private: bool = True,
    test_mode: bool = True,
    clock: Any | None = None,
) -> tuple[CodexInstallationConfig, MemoryCore]:
    """Explicit trusted install for isolated tests; production uses an installer."""

    base = Path(root).resolve()
    project = Path(project_root).resolve()
    if type(allow_owner_private) is not bool or type(test_mode) is not bool:
        raise CodexConfigError("installation boolean options must be boolean")
    config_path = base / CONFIG_FILENAME
    data_directory = base / "data"
    audience = {
        "owner_private": f"audience:owner_private:{agent_id}",
        "shared": f"audience:shared:{agent_id}",
        "project": f"audience:project:{agent_id}",
    }
    scope_ids = frozenset(audience.values())
    config = CodexInstallationConfig(
        schema_version=SCHEMA_VERSION,
        installation_id=_installation_id(config_path),
        agent_id=agent_id,
        data_directory=data_directory,
        scope_ids=scope_ids,
        audience_scopes=MappingProxyType(dict(audience)),
        allow_owner_private=allow_owner_private,
        project_roots=MappingProxyType({_norm_root(project): audience["project"]}),
        test_mode=test_mode,
        config_path=config_path,
        local_account_id=current_account_pin(),
    )
    from datetime import UTC, datetime

    from .ledger_state import local_authorized_at, record_authorization

    existing = (data_directory / "memory.sqlite3").is_file()
    since = clock.utc_now() if clock is not None else datetime.now(UTC).isoformat()
    write_codex_config(config)
    binding = config.to_binding()
    core = MemoryCore(CoreConfig(binding), clock=clock)
    core.initialize()
    if existing:
        # Preserve the old receipt's time before the installer publishes its replacement receipt.
        local_authorized_at(config, seconds=5)
    else:
        record_authorization(config, since, fresh=True)
    return config, core


def shared_clients(binding):
    """Yield attached hook clients whose ledgers and resident recall this worker maintains."""
    for entry in read_shared_payload(binding.data_directory)["entries"]:
        if entry.get("host") not in HOOK_CLIENT_HOSTS:
            continue
        try:
            config = load_shared_client(Path(entry["home"]), entry["host"])
            if (
                config.installation_id == binding.installation_id
                and config.agent_id == binding.agent_id
                and config.data_directory == binding.data_directory
                and config.test_mode == binding.test_mode
                and config.scope_ids <= binding.scope_ids
            ):
                yield config, entry["attached_at"]
        except (ContractError, OSError, RuntimeError, ValueError):
            continue
